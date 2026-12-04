"""Stage 4: 360 Equirectangular -> 6-Direction COLMAP Cubemap Converter.

Implements the core algorithms of Kotohibi's 360 CCConverter / Metashape 360 to COLMAP Converter:
- Exact spherical-to-pinhole projection with configurable ``crop_size``, ``fov_deg``, and per-frame ``yaw_offset_deg``
- Seamless cylindrical horizontal wrap + vertical pole clamping
- Exact COLMAP PINHOLE camera intrinsics, extrinsics (camera-center invariant), and 3D tie-point track reprojection
- Training mask projection, Dual-pass masking (``union`` / ``refine``), and overexposure masking
- Mixed 360 + planar dataset pass-through with Overlap Filter (excludes 360 faces covered by planar views)
- Coverage-preserving Cubemap Reduction (prunes redundant faces to save VRAM & training time)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from .colmap_io import (
    ColmapCamera,
    ColmapImage,
    ColmapModel,
    ColmapPoint3D,
    read_colmap_model_text,
    rotmat_to_qvec,
    write_colmap_model_text,
)
from .config import CubemapConfig, MaskConfig
from .masks import MaskProvider, build_overexposure_mask, merge_keep_masks

# Canonical 6 faces in COLMAP camera frame (+X right, +Y down, +Z forward).
# Each matrix is R_face_from_pano with rows = [right_in_pano, down_in_pano, forward_in_pano].
FACE_ROTATIONS: dict[str, np.ndarray] = {
    "front": np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64),
    "right": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float64),
    "back": np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64),
    "left": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64),
    "up": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64),
    "down": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),
}


def yaw_rotation_matrix(yaw_deg: float) -> np.ndarray:
    """Rotation matrix around COLMAP camera +Y (down) axis turning right (+X) by yaw_deg."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def face_rotation_from_pano(face_name: str, yaw_offset_deg: float = 0.0) -> np.ndarray:
    """Return R_face_from_pano for a named cubemap face with optional yaw offset around +Y."""
    if face_name not in FACE_ROTATIONS:
        raise ValueError(f"Unknown cubemap face {face_name!r}; expected one of {tuple(FACE_ROTATIONS)}")
    r_base = FACE_ROTATIONS[face_name]
    if abs(yaw_offset_deg) < 1e-12:
        return r_base.copy()
    return r_base @ yaw_rotation_matrix(yaw_offset_deg).T


def pinhole_focal_length(crop_size: int, fov_deg: float) -> float:
    return (crop_size * 0.5) / math.tan(math.radians(fov_deg) * 0.5)


def compute_erp_sampling_grid(
    erp_width: int,
    erp_height: int,
    crop_size: int,
    fov_deg: float,
    r_face_from_pano: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (u_idx, v_idx) continuous pixel coordinates in the ERP image for every face pixel."""
    f = pinhole_focal_length(crop_size, fov_deg)
    cx = cy = crop_size * 0.5

    xs = (np.arange(crop_size, dtype=np.float64) + 0.5 - cx) / f
    ys = (np.arange(crop_size, dtype=np.float64) + 0.5 - cy) / f
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_z = np.ones_like(grid_x)

    # Map face rays into pano camera frame: d_pano = R_face_from_pano^T @ d_face
    rays_face = np.stack([grid_x, grid_y, grid_z], axis=-1)  # (S, S, 3)
    rays_pano = rays_face @ r_face_from_pano  # equivalent to (R^T @ v)
    norms = np.linalg.norm(rays_pano, axis=-1, keepdims=True)
    rays_pano = rays_pano / np.maximum(norms, 1e-12)

    rx, ry, rz = rays_pano[..., 0], rays_pano[..., 1], rays_pano[..., 2]
    lon = np.arctan2(rx, rz)  # [-pi, pi], 0 at +Z, +pi/2 at +X
    theta = np.arccos(np.clip(-ry, -1.0, 1.0))  # [0, pi], 0 at -Y (top), pi at +Y (bottom)

    u_idx = ((lon / (2.0 * math.pi)) + 0.5) * erp_width - 0.5
    v_idx = (theta / math.pi) * erp_height - 0.5
    return u_idx, v_idx


def sample_equirectangular(
    erp: np.ndarray,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """Sample an ERP image (H, W, C) or mask (H, W) with horizontal wrap and vertical clamp."""
    h, w = erp.shape[:2]
    u_wrapped = np.mod(u_idx, w) + 1.0  # +1 for 1px left wrap padding
    v_clamped = np.clip(v_idx, 0.0, h - 1.0)
    coords = np.array([v_clamped, u_wrapped])

    if erp.ndim == 2:
        padded = np.concatenate([erp[:, -1:], erp, erp[:, :1]], axis=1)
        sampled = map_coordinates(padded.astype(np.float32), coords, order=order, mode="nearest")
        if order == 0:
            return np.where(sampled >= 128.0, 255, 0).astype(np.uint8)
        return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)

    channels = erp.shape[2]
    out = np.empty((u_idx.shape[0], u_idx.shape[1], channels), dtype=np.uint8)
    for c in range(channels):
        plane = erp[..., c]
        padded = np.concatenate([plane[:, -1:], plane, plane[:, :1]], axis=1)
        sampled = map_coordinates(padded.astype(np.float32), coords, order=order, mode="nearest")
        out[..., c] = np.clip(np.rint(sampled), 0, 255).astype(np.uint8)
    return out


def project_points_to_pinhole(
    xyz: np.ndarray,
    r_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    keep_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into a PINHOLE camera, returning ``(valid_indices, xys)``."""
    if len(xyz) == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 2), dtype=np.float64)
    p_cam = (xyz @ r_w2c.T) + t_w2c[None, :]
    z = p_cam[:, 2]
    in_front = z > 1e-4
    if not np.any(in_front):
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 2), dtype=np.float64)

    idx_front = np.nonzero(in_front)[0]
    u = fx * (p_cam[idx_front, 0] / z[idx_front]) + cx
    v = fy * (p_cam[idx_front, 1] / z[idx_front]) + cy

    in_bounds = (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    idx_valid = idx_front[in_bounds]
    u = u[in_bounds]
    v = v[in_bounds]

    if keep_mask is not None and len(idx_valid) > 0:
        cols = np.clip(np.floor(u).astype(np.int64), 0, width - 1)
        rows = np.clip(np.floor(v).astype(np.int64), 0, height - 1)
        unmasked = keep_mask[rows, cols] > 0
        idx_valid = idx_valid[unmasked]
        u = u[unmasked]
        v = v[unmasked]

    return idx_valid, np.stack([u, v], axis=-1)


@dataclass
class _CandidateView:
    name: str
    is_cubemap: bool
    camera_id: int
    r_w2c: np.ndarray
    t_w2c: np.ndarray
    rgb: np.ndarray | None  # deferred copy for planar images if None
    src_image_path: Path | None
    keep_mask: np.ndarray | None
    visible_p3d_ids: np.ndarray
    visible_xys: np.ndarray


def _find_mask_file(masks_dir: Path | None, image_name: str) -> Path | None:
    if masks_dir is None or not masks_dir.exists():
        return None
    p_name = Path(image_name)
    candidates = [
        masks_dir / f"{p_name.stem}.png",
        masks_dir / f"{p_name.name}.png",
        masks_dir / p_name.name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _apply_overlap_filter(
    views: list[_CandidateView],
    overlap_threshold: float,
) -> tuple[list[_CandidateView], int]:
    """Exclude 360 cubemap faces whose observed 3D points are heavily covered by planar cameras."""
    planar_p3d: set[int] = set()
    for v in views:
        if not v.is_cubemap:
            planar_p3d.update(int(pid) for pid in v.visible_p3d_ids)
    if not planar_p3d:
        return views, 0

    kept: list[_CandidateView] = []
    dropped = 0
    for v in views:
        if not v.is_cubemap or len(v.visible_p3d_ids) == 0:
            kept.append(v)
            continue
        overlap_count = sum(1 for pid in v.visible_p3d_ids if int(pid) in planar_p3d)
        ratio = overlap_count / len(v.visible_p3d_ids)
        if ratio >= overlap_threshold:
            dropped += 1
        else:
            kept.append(v)
    return kept, dropped


def _apply_cubemap_reduction(
    views: list[_CandidateView],
    keep_ratio: float,
    min_obs_per_point: int,
) -> tuple[list[_CandidateView], int]:
    """Greedily prune redundant 360 cubemap faces while maintaining 3D point coverage."""
    cubemap_indices = [i for i, v in enumerate(views) if v.is_cubemap]
    if not cubemap_indices:
        return views, 0

    target_keep = max(1, int(math.ceil(len(cubemap_indices) * np.clip(keep_ratio, 0.05, 1.0))))
    target_drop = len(cubemap_indices) - target_keep
    if target_drop <= 0:
        return views, 0

    # Track observation count per 3D point across all currently active views
    obs_counts: dict[int, int] = {}
    for v in views:
        for pid in v.visible_p3d_ids:
            ipid = int(pid)
            obs_counts[ipid] = obs_counts.get(ipid, 0) + 1

    # Prefer dropping faces with fewest observed points (or lowest redundancy penalty)
    order = sorted(cubemap_indices, key=lambda idx: len(views[idx].visible_p3d_ids))
    dropped_set: set[int] = set()

    for idx in order:
        if len(dropped_set) >= target_drop:
            break
        v = views[idx]
        # Can we drop this face without starving any 3D point below min_obs_per_point?
        can_drop = True
        for pid in v.visible_p3d_ids:
            if obs_counts.get(int(pid), 0) <= min_obs_per_point:
                can_drop = False
                break
        if can_drop:
            dropped_set.add(idx)
            for pid in v.visible_p3d_ids:
                obs_counts[int(pid)] -= 1

    kept = [v for i, v in enumerate(views) if i not in dropped_set]
    return kept, len(dropped_set)


def convert_colmap_to_cubemap(
    images_dir: str | Path,
    colmap_model_dir: str | Path,
    output_dir: str | Path,
    cfg: CubemapConfig | None = None,
    mask_cfg: MaskConfig | None = None,
    masks_dir: str | Path | None = None,
    mask_provider: MaskProvider | None = None,
) -> dict[str, object]:
    """Convert COLMAP 360 (and optional planar) SfM output into a 3DGS-ready COLMAP dataset.

    Output layout (directly compatible with Brush, LichtFeld Studio, and Postshot):
      output_dir/
        images/
        masks/          (if masks are generated or provided)
        sparse/0/
          cameras.txt
          images.txt
          points3D.txt
    """
    cfg = cfg or CubemapConfig()
    mask_cfg = mask_cfg or MaskConfig()
    img_root = Path(images_dir)
    m_root = Path(masks_dir) if masks_dir is not None else None
    out_root = Path(output_dir)
    out_images_dir = out_root / "images"
    out_masks_dir = out_root / "masks"
    out_sparse_dir = out_root / "sparse" / "0"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_sparse_dir.mkdir(parents=True, exist_ok=True)

    model = read_colmap_model_text(colmap_model_dir)
    sorted_images = [model.images[k] for k in sorted(model.images)]

    # Apply image_range and max_images filters
    if cfg.image_range is not None:
        lo, hi = cfg.image_range
        sorted_images = sorted_images[max(0, lo) : hi + 1]
    if cfg.max_images is not None:
        sorted_images = sorted_images[: cfg.max_images]

    # Prepare 3D point arrays for fast vectorized reprojection
    p3d_ids_arr = np.array(sorted(model.points3d.keys()), dtype=np.int64)
    p3d_xyz_arr = (
        np.stack([model.points3d[int(pid)].xyz for pid in p3d_ids_arr], axis=0)
        if len(p3d_ids_arr) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )

    # Create shared PINHOLE camera for all cubemap faces
    f_cube = pinhole_focal_length(cfg.crop_size, cfg.fov_deg)
    cx_cube = cy_cube = cfg.crop_size * 0.5
    out_cameras: dict[int, ColmapCamera] = {
        1: ColmapCamera(
            camera_id=1,
            model="PINHOLE",
            width=cfg.crop_size,
            height=cfg.crop_size,
            params=[f_cube, f_cube, cx_cube, cy_cube],
        )
    }
    planar_cam_map: dict[int, int] = {}
    next_cam_id = 2

    candidates: list[_CandidateView] = []
    num_360_inputs = 0
    num_planar_inputs = 0

    # Cache sampling grids by (erp_w, erp_h, face_name, yaw_key)
    grid_cache: dict[tuple[int, int, str, float], tuple[np.ndarray, np.ndarray]] = {}

    for frame_order, im in enumerate(sorted_images):
        cam = model.cameras[im.camera_id]
        src_img_path = img_root / im.name
        if not src_img_path.is_file():
            raise FileNotFoundError(f"COLMAP references missing image: {src_img_path}")

        src_mask_path = _find_mask_file(m_root, im.name)

        if not cam.is_equirectangular:
            # Mixed workflow: pass planar camera through cleanly
            num_planar_inputs += 1
            if cam.camera_id not in planar_cam_map:
                planar_cam_map[cam.camera_id] = next_cam_id
                out_cameras[next_cam_id] = ColmapCamera(
                    camera_id=next_cam_id,
                    model=cam.model,
                    width=cam.width,
                    height=cam.height,
                    params=list(cam.params),
                )
                next_cam_id += 1
            new_cam_id = planar_cam_map[cam.camera_id]

            keep_mask = None
            if src_mask_path is not None:
                with Image.open(src_mask_path) as mim:
                    keep_mask = np.where(np.asarray(mim.convert("L")) >= 128, 255, 0).astype(np.uint8)

            valid_mask = im.point3d_ids >= 0
            vis_ids = im.point3d_ids[valid_mask].copy()
            vis_xys = im.xys[valid_mask].copy()

            candidates.append(
                _CandidateView(
                    name=Path(im.name).name,
                    is_cubemap=False,
                    camera_id=new_cam_id,
                    r_w2c=im.rotmat(),
                    t_w2c=im.tvec.copy(),
                    rgb=None,
                    src_image_path=src_img_path,
                    keep_mask=keep_mask,
                    visible_p3d_ids=vis_ids,
                    visible_xys=vis_xys,
                )
            )
            continue

        # 360 Equirectangular image -> expand into Cubemap faces
        num_360_inputs += 1
        with Image.open(src_img_path) as pil_im:
            erp_rgb = np.asarray(pil_im.convert("RGB"))
        erp_h, erp_w = erp_rgb.shape[:2]

        erp_mask: np.ndarray | None = None
        if src_mask_path is not None:
            with Image.open(src_mask_path) as mim:
                m_img = mim.convert("L")
                if m_img.size != (erp_w, erp_h):
                    m_img = m_img.resize((erp_w, erp_h), Image.Resampling.NEAREST)
                erp_mask = np.where(np.asarray(m_img) >= 128, 255, 0).astype(np.uint8)

        r_pano = im.rotmat()
        t_pano = im.tvec
        yaw_deg = (frame_order * cfg.yaw_offset_deg) % 360.0
        yaw_key = round(yaw_deg, 6)
        stem = Path(im.name).stem

        for face_name in cfg.faces:
            r_f_from_p = face_rotation_from_pano(face_name, yaw_offset_deg=yaw_deg)
            cache_key = (erp_w, erp_h, face_name, yaw_key)
            if cache_key not in grid_cache:
                grid_cache[cache_key] = compute_erp_sampling_grid(
                    erp_w, erp_h, cfg.crop_size, cfg.fov_deg, r_f_from_p
                )
            u_idx, v_idx = grid_cache[cache_key]

            face_rgb = sample_equirectangular(erp_rgb, u_idx, v_idx, order=1)

            # Build per-face training mask (projected 360 mask + optional dual pass + overexposure)
            face_mask: np.ndarray | None = None
            if erp_mask is not None:
                face_mask = sample_equirectangular(erp_mask, u_idx, v_idx, order=0)

            if mask_cfg.mask_pass_mode == "dual" and mask_provider is not None:
                cube_det_mask = mask_provider.predict_keep_mask(face_rgb, stage="train")
                if face_mask is not None:
                    # Guide: refine uses Cubemap mask as base and integrates omni mask
                    face_mask = merge_keep_masks(cube_det_mask, face_mask, mode=mask_cfg.merge_mode)
                else:
                    face_mask = cube_det_mask

            if mask_cfg.enable_overexposure_mask:
                over_mask = build_overexposure_mask(
                    face_rgb,
                    threshold=mask_cfg.overexposure_threshold,
                    dilate_px=mask_cfg.overexposure_dilate_px,
                )
                face_mask = (
                    over_mask
                    if face_mask is None
                    else merge_keep_masks(face_mask, over_mask, mode="union")
                )

            r_face_w2c = r_f_from_p @ r_pano
            t_face_w2c = r_f_from_p @ t_pano

            if cfg.reproject_points3d and len(p3d_xyz_arr) > 0:
                vis_local, vis_xys = project_points_to_pinhole(
                    p3d_xyz_arr,
                    r_face_w2c,
                    t_face_w2c,
                    f_cube,
                    f_cube,
                    cx_cube,
                    cy_cube,
                    cfg.crop_size,
                    cfg.crop_size,
                    keep_mask=face_mask,
                )
                vis_ids = p3d_ids_arr[vis_local]
            else:
                vis_ids = np.zeros((0,), dtype=np.int64)
                vis_xys = np.zeros((0, 2), dtype=np.float64)

            candidates.append(
                _CandidateView(
                    name=f"{stem}_{face_name}.png",
                    is_cubemap=True,
                    camera_id=1,
                    r_w2c=r_face_w2c,
                    t_w2c=t_face_w2c,
                    rgb=face_rgb,
                    src_image_path=None,
                    keep_mask=face_mask,
                    visible_p3d_ids=vis_ids,
                    visible_xys=vis_xys,
                )
            )

    total_generated_faces = sum(1 for v in candidates if v.is_cubemap)
    overlap_dropped = 0
    reduction_dropped = 0

    if cfg.enable_overlap_filter:
        candidates, overlap_dropped = _apply_overlap_filter(candidates, cfg.overlap_threshold)

    if cfg.enable_reduction:
        candidates, reduction_dropped = _apply_cubemap_reduction(
            candidates,
            keep_ratio=cfg.reduction_keep_ratio,
            min_obs_per_point=cfg.reduction_min_obs_per_point,
        )

    # Emit final images, masks, and COLMAP sparse/0 text model
    out_images: dict[int, ColmapImage] = {}
    out_points3d: dict[int, ColmapPoint3D] = {
        pid: ColmapPoint3D(
            point3d_id=pid,
            xyz=p.xyz.copy(),
            rgb=p.rgb.copy(),
            error=p.error,
            track=[],
        )
        for pid, p in model.points3d.items()
    }

    has_any_mask = any(v.keep_mask is not None for v in candidates)
    if has_any_mask:
        out_masks_dir.mkdir(parents=True, exist_ok=True)

    for new_img_id, v in enumerate(candidates, start=1):
        dst_img = out_images_dir / v.name
        if v.rgb is not None:
            Image.fromarray(v.rgb).save(dst_img)
        elif v.src_image_path is not None:
            shutil.copy2(v.src_image_path, dst_img)

        if has_any_mask:
            if v.keep_mask is not None:
                Image.fromarray(v.keep_mask).save(out_masks_dir / f"{Path(v.name).stem}.png")
            else:
                cam = out_cameras[v.camera_id]
                Image.fromarray(np.full((cam.height, cam.width), 255, dtype=np.uint8)).save(
                    out_masks_dir / f"{Path(v.name).stem}.png"
                )

        out_images[new_img_id] = ColmapImage(
            image_id=new_img_id,
            qvec=rotmat_to_qvec(v.r_w2c),
            tvec=v.t_w2c,
            camera_id=v.camera_id,
            name=v.name,
            xys=v.visible_xys,
            point3d_ids=v.visible_p3d_ids,
        )
        for pt2d_idx, pid in enumerate(v.visible_p3d_ids):
            ipid = int(pid)
            if ipid in out_points3d:
                out_points3d[ipid].track.append((new_img_id, pt2d_idx))

    # Drop unused camera entries (e.g., if input had 0 360 images)
    used_cam_ids = {im.camera_id for im in out_images.values()}
    final_cameras = {cid: cam for cid, cam in out_cameras.items() if cid in used_cam_ids}

    write_colmap_model_text(
        ColmapModel(cameras=final_cameras, images=out_images, points3d=out_points3d),
        out_sparse_dir,
    )

    return {
        "dataset_dir": str(out_root),
        "images_dir": str(out_images_dir),
        "masks_dir": str(out_masks_dir) if has_any_mask else None,
        "sparse_dir": str(out_sparse_dir),
        "num_360_inputs": num_360_inputs,
        "num_planar_inputs": num_planar_inputs,
        "total_generated_faces": total_generated_faces,
        "overlap_dropped": overlap_dropped,
        "reduction_dropped": reduction_dropped,
        "final_num_views": len(out_images),
        "num_points3d": len(out_points3d),
    }
