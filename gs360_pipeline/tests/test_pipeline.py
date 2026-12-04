"""End-to-end functional and geometric verification tests for gs360_pipeline."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from gs360_pipeline.cli import main as cli_main
from gs360_pipeline.colmap_io import (
    ColmapCamera,
    ColmapImage,
    ColmapModel,
    ColmapPoint3D,
    qvec_to_rotmat,
    read_colmap_model_text,
    rotmat_to_qvec,
    write_colmap_model_text,
)
from gs360_pipeline.config import (
    CubemapConfig,
    ExtractConfig,
    MaskConfig,
    PipelineConfig,
    SfmConfig,
    TrainConfig,
)
from gs360_pipeline.cubemap import convert_colmap_to_cubemap, project_points_to_pinhole
from gs360_pipeline.extract import extract_sharpest_frames
from gs360_pipeline.masks import (
    build_overexposure_mask,
    build_seam_mask,
    generate_dual_masks,
    merge_keep_masks,
)
from gs360_pipeline.sfm import run_colmap_sfm
from gs360_pipeline.train import run_training


def _make_checkerboard(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    pat = (((xx // 12) + (yy // 12)) % 2) * 180 + 30
    noise = rng.integers(-15, 16, size=(h, w, 3))
    rgb = np.stack([pat, (pat + seed * 37) % 220, (220 - pat)], axis=-1) + noise
    return np.clip(rgb, 0, 230).astype(np.uint8)


def _render_erp_with_3d_markers(
    width: int,
    height: int,
    r_w2c: np.ndarray,
    t_w2c: np.ndarray,
    markers_world: list[tuple[np.ndarray, tuple[int, int, int]]],
    angular_radius_rad: float = 0.06,
) -> np.ndarray:
    """Synthesize a clean ERP image containing bright 3D spherical beacons at exact world positions."""
    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    v = (np.arange(height, dtype=np.float64) + 0.5) / height
    lon = (u - 0.5) * 2.0 * math.pi  # [-pi, pi]
    theta = v * math.pi  # [0, pi]
    lon_g, theta_g = np.meshgrid(lon, theta)

    rays_pano = np.stack(
        [
            np.sin(theta_g) * np.sin(lon_g),
            -np.cos(theta_g),
            np.sin(theta_g) * np.cos(lon_g),
        ],
        axis=-1,
    )  # (H, W, 3)

    img = np.full((height, width, 3), 20, dtype=np.uint8)
    for xyz_world, color in markers_world:
        p_pano = r_w2c @ xyz_world + t_w2c
        d_target = p_pano / np.linalg.norm(p_pano)
        cos_ang = np.sum(rays_pano * d_target[None, None, :], axis=-1)
        hit = cos_ang >= math.cos(angular_radius_rad)
        img[hit] = color
    return img


class TestGs360Pipeline(unittest.TestCase):
    def test_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig()
            cfg.extract.chunk_size = 15
            cfg.cubemap.yaw_offset_deg = 20.0
            cfg.cubemap.image_range = (2, 10)
            p = Path(tmp) / "cfg.json"
            cfg.save(p)
            loaded = PipelineConfig.load(p)
            self.assertEqual(loaded.extract.chunk_size, 15)
            self.assertEqual(loaded.cubemap.yaw_offset_deg, 20.0)
            self.assertEqual(loaded.cubemap.image_range, (2, 10))
            self.assertEqual(loaded.mask.seam_u_fractions, (0.25, 0.75))

    def test_stage1_extract_sharpest_metadata_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "raw_frames"
            src_dir.mkdir()

            # Chunk 0 (frames 0..2): frame 1 is sharpest
            sharp_a = _make_checkerboard(128, 256, seed=1)
            blur_a = gaussian_filter(sharp_a, sigma=(3.0, 3.0, 0)).astype(np.uint8)
            Image.fromarray(blur_a).save(src_dir / "f_00000.png")
            Image.fromarray(sharp_a).save(src_dir / "f_00001.png")
            Image.fromarray(blur_a).save(src_dir / "f_00002.png")

            # Chunk 1 (frames 3..5): near-duplicate of sharp_a (should be removed by pHash dedup)
            dup_a = np.clip(sharp_a.astype(np.int16) + 2, 0, 255).astype(np.uint8)
            for idx in (3, 4, 5):
                Image.fromarray(dup_a).save(src_dir / f"f_{idx:05d}.png")

            # Chunk 2 (frames 6..8): completely different gradient/stripes pattern, frame 7 sharpest
            yy, xx = np.mgrid[0:128, 0:256]
            sharp_b = np.stack(
                [
                    ((xx % 20) < 10).astype(np.uint8) * 200,
                    ((yy % 30) < 15).astype(np.uint8) * 180,
                    (((xx + yy) % 24) < 12).astype(np.uint8) * 160,
                ],
                axis=-1,
            )
            blur_b = gaussian_filter(sharp_b, sigma=(3.5, 3.5, 0)).astype(np.uint8)
            Image.fromarray(blur_b).save(src_dir / "f_00006.png")
            Image.fromarray(sharp_b).save(src_dir / "f_00007.png")
            Image.fromarray(blur_b).save(src_dir / "f_00008.png")

            out_dir = root / "out"
            # Step A: analysis_only writes CSV without saving frames
            res_an = extract_sharpest_frames(
                [src_dir],
                out_dir,
                ExtractConfig(chunk_size=3, analysis_only=True, remove_similar=True, phash_threshold=4),
            )
            self.assertEqual(res_an["total_analyzed"], 9)
            self.assertEqual(res_an["total_selected"], 2)
            self.assertEqual(res_an["saved_files"], [])
            self.assertTrue((out_dir / "_sharpness_metadata.csv").exists())

            # Step B: re-run using cached metadata and extract frames
            res_ext = extract_sharpest_frames(
                [src_dir],
                out_dir,
                ExtractConfig(chunk_size=3, analysis_only=False, remove_similar=True, phash_threshold=4),
            )
            saved_names = [Path(p).name for p in res_ext["saved_files"]]
            self.assertEqual(saved_names, ["frame_00001.png", "frame_00007.png"])

    def test_stage2_dual_masks_seam_overexposure_and_merge(self) -> None:
        seam = build_seam_mask(200, 100, seam_width_px=10, u_fractions=(0.25, 0.75))
        self.assertEqual(seam[50, 50], 0)  # 0.25 * 200
        self.assertEqual(seam[50, 150], 0)  # 0.75 * 200
        self.assertEqual(seam[50, 100], 255)

        rgb = np.full((64, 128, 3), 80, dtype=np.uint8)
        rgb[10:20, 55:65] = 255  # blown-out sun spot (away from 0.25/0.75 seams at x=32, 96)
        over = build_overexposure_mask(rgb, threshold=250, dilate_px=2)
        self.assertEqual(over[15, 60], 0)
        self.assertEqual(over[50, 100], 255)

        # Refine mode: keeps overlapping aux component, ignores disjoint aux noise
        base = np.full((32, 32), 255, dtype=np.uint8)
        base[4:10, 4:10] = 0
        aux = np.full((32, 32), 255, dtype=np.uint8)
        aux[8:14, 8:14] = 0  # touches base -> should be merged
        aux[22:28, 22:28] = 0  # disjoint -> should NOT be merged in refine mode
        refined = merge_keep_masks(base, aux, mode="refine")
        self.assertEqual(refined[12, 12], 0)
        self.assertEqual(refined[25, 25], 255)
        unioned = merge_keep_masks(base, aux, mode="union")
        self.assertEqual(unioned[25, 25], 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f_dir = root / "frames"
            f_dir.mkdir()
            Image.fromarray(rgb).save(f_dir / "frame_00001.png")
            res = generate_dual_masks(
                f_dir,
                root,
                MaskConfig(enable_seam_mask=True, seam_width_px=8, enable_overexposure_mask=True),
            )
            self.assertEqual(res["num_sfm_masks"], 1)
            self.assertEqual(res["num_train_masks"], 1)
            sfm_m = np.asarray(Image.open(root / "masks" / "frame_00001.png"))
            train_m = np.asarray(Image.open(root / "masks2" / "frame_00001.png"))
            # Seam mask applied to both SfM and training masks (at 0.25*128 = 32)
            self.assertEqual(sfm_m[15, 32], 0)
            self.assertEqual(train_m[15, 32], 0)
            # Overexposure only applied to training mask, not SfM mask (at x = 60)
            self.assertEqual(sfm_m[15, 60], 255)
            self.assertEqual(train_m[15, 60], 0)

    def test_stage3_colmap_io_and_sfm_dry_run(self) -> None:
        # Arbitrary orthonormal rotation
        angle = 0.73
        rot = np.array(
            [
                [math.cos(angle), 0.0, math.sin(angle)],
                [0.0, 1.0, 0.0],
                [-math.sin(angle), 0.0, math.cos(angle)],
            ]
        )
        q = rotmat_to_qvec(rot)
        np.testing.assert_allclose(qvec_to_rotmat(q), rot, atol=1e-12)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "frames"
            img_dir.mkdir()
            sfm_res = run_colmap_sfm(img_dir, root / "colmap_ws", SfmConfig(), dry_run=True)
            self.assertFalse(sfm_res["executed"])
            script = Path(str(sfm_res["script_path"])).read_text(encoding="utf-8")
            self.assertIn("EQUIRECTANGULAR", script)
            self.assertIn("16384", script)
            self.assertIn("model_converter", script)

    def test_stage4_cubemap_exact_3d_projection_overlap_and_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames"
            masks2_dir = root / "masks2"
            colmap_dir = root / "sparse_in"
            frames_dir.mkdir()
            masks2_dir.mkdir()

            # Non-trivial 360 camera pose in world space
            yaw_cam = math.radians(31.0)
            pitch_cam = math.radians(-12.0)
            ry = np.array(
                [
                    [math.cos(yaw_cam), 0.0, math.sin(yaw_cam)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(yaw_cam), 0.0, math.cos(yaw_cam)],
                ]
            )
            rx = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(pitch_cam), -math.sin(pitch_cam)],
                    [0.0, math.sin(pitch_cam), math.cos(pitch_cam)],
                ]
            )
            r_pano1 = rx @ ry
            c_pano1 = np.array([1.5, -0.4, 2.2])
            t_pano1 = -(r_pano1 @ c_pano1)

            # Second nearby 360 camera to test cubemap reduction
            r_pano2 = r_pano1.copy()
            c_pano2 = np.array([1.7, -0.4, 2.3])
            t_pano2 = -(r_pano2 @ c_pano2)

            # 6 distinct 3D world markers around camera 1
            markers = [
                (c_pano1 + np.array([0.4, 0.2, 4.0]), (255, 40, 40)),
                (c_pano1 + np.array([4.0, -0.3, 0.5]), (40, 255, 40)),
                (c_pano1 + np.array([-0.2, 0.1, -4.0]), (40, 40, 255)),
                (c_pano1 + np.array([-4.0, 0.2, -0.3]), (255, 255, 40)),
                (c_pano1 + np.array([0.3, -4.0, 0.2]), (255, 40, 255)),
                (c_pano1 + np.array([-0.2, 4.0, -0.1]), (40, 255, 255)),
            ]

            erp_w, erp_h = 512, 256
            erp1 = _render_erp_with_3d_markers(erp_w, erp_h, r_pano1, t_pano1, markers)
            erp2 = _render_erp_with_3d_markers(erp_w, erp_h, r_pano2, t_pano2, markers)
            Image.fromarray(erp1).save(frames_dir / "pano_0001.png")
            Image.fromarray(erp2).save(frames_dir / "pano_0002.png")
            Image.fromarray(np.full((erp_h, erp_w), 255, dtype=np.uint8)).save(
                masks2_dir / "pano_0001.png"
            )
            Image.fromarray(np.full((erp_h, erp_w), 255, dtype=np.uint8)).save(
                masks2_dir / "pano_0002.png"
            )

            # Build ground-truth COLMAP text model
            cameras = {
                1: ColmapCamera(1, "EQUIRECTANGULAR", erp_w, erp_h, []),
            }
            images = {
                1: ColmapImage(1, rotmat_to_qvec(r_pano1), t_pano1, 1, "pano_0001.png"),
                2: ColmapImage(2, rotmat_to_qvec(r_pano2), t_pano2, 1, "pano_0002.png"),
            }
            points3d = {
                idx: ColmapPoint3D(idx, xyz, np.array(col, dtype=np.uint8), 0.1, [])
                for idx, (xyz, col) in enumerate(markers, start=1)
            }
            write_colmap_model_text(ColmapModel(cameras, images, points3d), colmap_dir)

            # Convert with non-zero yaw_offset_deg (22.5 deg) and verify exact 3D->2D reprojection!
            out_cube = root / "cubemap_out"
            res = convert_colmap_to_cubemap(
                frames_dir,
                colmap_dir,
                out_cube,
                cfg=CubemapConfig(crop_size=256, fov_deg=90.0, yaw_offset_deg=22.5),
                mask_cfg=MaskConfig(enable_overexposure_mask=False),
                masks_dir=masks2_dir,
            )
            self.assertEqual(res["final_num_views"], 12)

            out_model = read_colmap_model_text(out_cube / "sparse" / "0")
            cam_cube = out_model.cameras[1]
            self.assertEqual(cam_cube.model, "PINHOLE")
            fx, fy, cx, cy = cam_cube.params

            # Verify camera center invariance and exact sub-pixel beacon alignment on all 12 faces!
            checked_beacons = 0
            for im in out_model.images.values():
                expected_c = c_pano1 if im.name.startswith("pano_0001") else c_pano2
                np.testing.assert_allclose(im.camera_center(), expected_c, atol=1e-9)

                face_arr = np.asarray(Image.open(out_cube / "images" / im.name))
                r_f = im.rotmat()
                t_f = im.tvec
                for pid, (xyz_w, color) in enumerate(markers, start=1):
                    idxs, xys = project_points_to_pinhole(
                        xyz_w[None, :], r_f, t_f, fx, fy, cx, cy, 256, 256
                    )
                    if len(idxs) == 0:
                        continue
                    u_proj, v_proj = xys[0]
                    # Check pixel at projected location has the beacon's exact color!
                    col_i = int(np.clip(round(u_proj - 0.5), 0, 255))
                    row_i = int(np.clip(round(v_proj - 0.5), 0, 255))
                    sampled_rgb = face_arr[row_i, col_i]
                    self.assertTrue(
                        np.all(np.abs(sampled_rgb.astype(int) - np.array(color)) < 25),
                        f"Beacon {pid} mismatch in {im.name} at ({u_proj:.1f}, {v_proj:.1f}): "
                        f"got {sampled_rgb.tolist()}, expected {color}",
                    )
                    checked_beacons += 1

            # Each of the 6 beacons must be verified across both 360 frames (>= 12 hits)
            self.assertGreaterEqual(checked_beacons, 12)

            # Verify Cubemap Reduction drops redundant faces while preserving >= 1 obs/point
            out_red = root / "cubemap_reduced"
            res_red = convert_colmap_to_cubemap(
                frames_dir,
                colmap_dir,
                out_red,
                cfg=CubemapConfig(
                    crop_size=128,
                    fov_deg=90.0,
                    yaw_offset_deg=0.0,
                    enable_reduction=True,
                    reduction_keep_ratio=0.5,
                    reduction_min_obs_per_point=1,
                ),
                mask_cfg=MaskConfig(enable_overexposure_mask=False),
            )
            self.assertGreater(res_red["reduction_dropped"], 0)
            self.assertLess(res_red["final_num_views"], 12)

            # Verify Mixed 360 + Planar Overlap Filter drops redundant 360 face covered by planar cam
            planar_img = np.full((128, 128, 3), 100, dtype=np.uint8)
            Image.fromarray(planar_img).save(frames_dir / "planar_0001.png")
            cameras[2] = ColmapCamera(2, "PINHOLE", 128, 128, [64.0, 64.0, 64.0, 64.0])
            # Planar camera looks straight at marker 1 (point3d_id=1)
            images[3] = ColmapImage(
                3,
                rotmat_to_qvec(np.eye(3)),
                -c_pano1,
                2,
                "planar_0001.png",
                xys=np.array([[64.0, 64.0]]),
                point3d_ids=np.array([1], dtype=np.int64),
            )
            write_colmap_model_text(ColmapModel(cameras, images, points3d), colmap_dir)
            out_mix = root / "cubemap_mixed"
            res_mix = convert_colmap_to_cubemap(
                frames_dir,
                colmap_dir,
                out_mix,
                cfg=CubemapConfig(
                    crop_size=128,
                    fov_deg=90.0,
                    yaw_offset_deg=0.0,
                    enable_overlap_filter=True,
                    overlap_threshold=0.5,
                ),
                mask_cfg=MaskConfig(enable_overexposure_mask=False),
            )
            self.assertEqual(res_mix["num_planar_inputs"], 1)
            self.assertGreaterEqual(res_mix["overlap_dropped"], 1)

            # Stage 5: Brush & LichtFeld trainer dry-run validation
            tr_brush = run_training(out_cube, root / "export_brush", TrainConfig(backend="brush"), dry_run=True)
            self.assertIn("--total-train-iters", tr_brush["command"])
            self.assertIn("--max-splats", tr_brush["command"])
            tr_lfs = run_training(out_cube, root / "export_lfs", TrainConfig(backend="lichtfeld"), dry_run=True)
            self.assertIn("MRNF", tr_lfs["command"])

            # CLI smoke test
            rc = cli_main(["save-config", str(root / "cli_cfg.json")])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "cli_cfg.json").exists())


if __name__ == "__main__":
    unittest.main()
