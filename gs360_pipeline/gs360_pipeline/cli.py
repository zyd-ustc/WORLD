"""Unified CLI entry point for gs360_pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import PipelineConfig
from .cubemap import convert_colmap_to_cubemap
from .extract import extract_sharpest_frames
from .masks import generate_dual_masks
from .sfm import run_colmap_sfm
from .train import run_training


def _load_or_default(config_path: str | None) -> PipelineConfig:
    if config_path:
        return PipelineConfig.load(config_path)
    return PipelineConfig()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gs360",
        description="360-degree + planar 3DGS workflow pipeline (based on Kotohibi's 3DGS Pipeline Guide).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # save-config
    p_cfg = sub.add_parser("save-config", help="Write a default pipeline JSON config file.")
    p_cfg.add_argument("output", help="Destination JSON config path.")

    # extract
    p_ext = sub.add_parser("extract", help="Stage 1: Extract sharpest frames with pHash deduplication.")
    p_ext.add_argument("--input", nargs="+", required=True, help="Video file(s) or frame directory(s).")
    p_ext.add_argument("--output", required=True, help="Output directory (creates frames/ and metadata CSV).")
    p_ext.add_argument("--config", help="Optional JSON config path.")
    p_ext.add_argument("--chunk-size", type=int, help="Frames per chunk (e.g., 30 for 1s @ 30fps).")
    p_ext.add_argument("--scale-width", type=int, help="Analysis resize width.")
    p_ext.add_argument("--start-time", help="Start timecode HH:MM:SS.")
    p_ext.add_argument("--end-time", help="End timecode HH:MM:SS.")
    p_ext.add_argument("--phash-threshold", type=int, help="pHash Hamming threshold for dedup.")
    p_ext.add_argument("--no-dedup", action="store_true", help="Disable similar-frame removal.")
    p_ext.add_argument("--analysis-only", action="store_true", help="Only compute sharpness metadata CSV.")
    p_ext.add_argument("--pattern", help="Output filename pattern (e.g., 003_frame_%%05d.png).")

    # mask
    p_msk = sub.add_parser("mask", help="Stage 2: Generate dual masks (masks/ for SfM, masks2/ for 3DGS).")
    p_msk.add_argument("--frames", required=True, help="Directory of extracted frames.")
    p_msk.add_argument("--output", required=True, help="Output root directory (writes masks/ and masks2/).")
    p_msk.add_argument("--config", help="Optional JSON config path.")
    p_msk.add_argument("--seam-mask", action="store_true", help="Enable 360 fisheye stitch seam mask.")
    p_msk.add_argument("--seam-width", type=int, help="Seam mask strip width in pixels.")
    p_msk.add_argument("--custom-mask", help="Path to fixed custom mask PNG.")
    p_msk.add_argument("--no-overexposure", action="store_true", help="Disable overexposure mask.")
    p_msk.add_argument("--yolo", action="store_true", help="Enable ultralytics YOLO dynamic-object masking.")
    p_msk.add_argument("--colmap-double-ext", action="store_true", help="Save SfM masks as <filename>.png.")

    # sfm
    p_sfm = sub.add_parser("sfm", help="Stage 3: Run COLMAP 4.2+ Equirectangular SfM.")
    p_sfm.add_argument("--images", required=True, help="Directory of input images.")
    p_sfm.add_argument("--workspace", required=True, help="COLMAP workspace directory.")
    p_sfm.add_argument("--masks", help="Optional SfM masks directory.")
    p_sfm.add_argument("--config", help="Optional JSON config path.")
    p_sfm.add_argument("--matcher", choices=["exhaustive", "sequential"], help="Feature matcher type.")
    p_sfm.add_argument("--no-gpu", action="store_true", help="Disable GPU in COLMAP.")
    p_sfm.add_argument("--dry-run", action="store_true", help="Write runnable shell script without executing.")

    # cubemap
    p_cm = sub.add_parser("cubemap", help="Stage 4: Expand COLMAP 360 model to Cubemap 3DGS dataset.")
    p_cm.add_argument("--images", required=True, help="Directory of source equirectangular (and planar) images.")
    p_cm.add_argument("--colmap-model", required=True, help="COLMAP text model dir (cameras.txt, images.txt, points3D.txt).")
    p_cm.add_argument("--output", required=True, help="Output 3DGS dataset directory.")
    p_cm.add_argument("--masks", help="Optional 3DGS training masks dir (masks2/).")
    p_cm.add_argument("--config", help="Optional JSON config path.")
    p_cm.add_argument("--crop-size", type=int, help="Cubemap face resolution (e.g., 1920).")
    p_cm.add_argument("--fov", type=float, help="Cubemap face FoV in degrees (default 90).")
    p_cm.add_argument("--yaw-offset", type=float, help="Per-frame progressive yaw offset in degrees (5-30).")
    p_cm.add_argument("--max-images", type=int, help="Limit number of source images processed.")
    p_cm.add_argument("--overlap-filter", action="store_true", help="Drop 360 faces covered by planar images.")
    p_cm.add_argument("--overlap-threshold", type=float, help="Overlap ratio threshold (default 0.6).")
    p_cm.add_argument("--reduce", action="store_true", help="Enable coverage-preserving cubemap reduction.")
    p_cm.add_argument("--keep-ratio", type=float, help="Target fraction of cubemap faces to keep (default 0.7).")

    # train
    p_tr = sub.add_parser("train", help="Stage 5: Launch 3DGS training (Brush or LichtFeld Studio).")
    p_tr.add_argument("--dataset", required=True, help="COLMAP cubemap dataset directory.")
    p_tr.add_argument("--export", required=True, help="Export directory for trained PLY/checkpoints.")
    p_tr.add_argument("--config", help="Optional JSON config path.")
    p_tr.add_argument("--backend", choices=["brush", "lichtfeld"], help="3DGS trainer backend.")
    p_tr.add_argument("--steps", type=int, help="Total training iterations.")
    p_tr.add_argument("--sh-degree", type=int, help="Spherical harmonics degree (1-3).")
    p_tr.add_argument("--max-gaussians", type=int, help="Max splat count (e.g., 6000000).")
    p_tr.add_argument("--dry-run", action="store_true", help="Write runnable training script without executing.")

    # run (full end-to-end orchestration)
    p_run = sub.add_parser("run", help="Run full 5-stage 360 3DGS pipeline end-to-end.")
    p_run.add_argument("--input", nargs="+", required=True, help="Input 360 video(s) or frame directory(s).")
    p_run.add_argument("--work-dir", required=True, help="Root workspace directory for all stages.")
    p_run.add_argument("--config", help="Optional JSON config path.")
    p_run.add_argument("--dry-run-external", action="store_true", help="Dry-run COLMAP and 3DGS trainer stages.")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "save-config":
        out = PipelineConfig().save(args.output)
        print(json.dumps({"saved_config": str(out)}, indent=2))
        return 0

    cfg = _load_or_default(getattr(args, "config", None))

    if args.command == "extract":
        if args.chunk_size is not None:
            cfg.extract.chunk_size = args.chunk_size
        if args.scale_width is not None:
            cfg.extract.scale_width = args.scale_width
        if args.start_time is not None:
            cfg.extract.start_time = args.start_time
        if args.end_time is not None:
            cfg.extract.end_time = args.end_time
        if args.phash_threshold is not None:
            cfg.extract.phash_threshold = args.phash_threshold
        if args.no_dedup:
            cfg.extract.remove_similar = False
        if args.analysis_only:
            cfg.extract.analysis_only = True
        if args.pattern is not None:
            cfg.extract.filename_pattern = args.pattern
        res = extract_sharpest_frames(args.input, args.output, cfg.extract)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "mask":
        if args.seam_mask:
            cfg.mask.enable_seam_mask = True
        if args.seam_width is not None:
            cfg.mask.seam_width_px = args.seam_width
        if args.custom_mask is not None:
            cfg.mask.custom_mask_path = args.custom_mask
        if args.no_overexposure:
            cfg.mask.enable_overexposure_mask = False
        if args.yolo:
            cfg.mask.enable_yolo_mask = True
        res = generate_dual_masks(
            args.frames, args.output, cfg.mask, colmap_double_ext=args.colmap_double_ext
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "sfm":
        if args.matcher is not None:
            cfg.sfm.matcher_type = args.matcher
        if args.no_gpu:
            cfg.sfm.use_gpu = False
        res = run_colmap_sfm(
            args.images, args.workspace, cfg.sfm, masks_dir=args.masks, dry_run=args.dry_run
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "cubemap":
        if args.crop_size is not None:
            cfg.cubemap.crop_size = args.crop_size
        if args.fov is not None:
            cfg.cubemap.fov_deg = args.fov
        if args.yaw_offset is not None:
            cfg.cubemap.yaw_offset_deg = args.yaw_offset
        if args.max_images is not None:
            cfg.cubemap.max_images = args.max_images
        if args.overlap_filter:
            cfg.cubemap.enable_overlap_filter = True
        if args.overlap_threshold is not None:
            cfg.cubemap.overlap_threshold = args.overlap_threshold
        if args.reduce:
            cfg.cubemap.enable_reduction = True
        if args.keep_ratio is not None:
            cfg.cubemap.reduction_keep_ratio = args.keep_ratio
        res = convert_colmap_to_cubemap(
            args.images,
            args.colmap_model,
            args.output,
            cfg=cfg.cubemap,
            mask_cfg=cfg.mask,
            masks_dir=args.masks,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "train":
        if args.backend is not None:
            cfg.train.backend = args.backend
        if args.steps is not None:
            cfg.train.total_steps = args.steps
        if args.sh_degree is not None:
            cfg.train.sh_degree = args.sh_degree
        if args.max_gaussians is not None:
            cfg.train.max_gaussians = args.max_gaussians
        res = run_training(args.dataset, args.export, cfg.train, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "run":
        root = Path(args.work_dir).resolve()
        stage1 = extract_sharpest_frames(args.input, root / "01_extracted", cfg.extract)
        stage2 = generate_dual_masks(
            root / "01_extracted" / "frames",
            root / "01_extracted",
            cfg.mask,
            colmap_double_ext=True,
        )
        stage3 = run_colmap_sfm(
            root / "01_extracted" / "frames",
            root / "02_colmap_sfm",
            cfg.sfm,
            masks_dir=root / "01_extracted" / "masks",
            dry_run=args.dry_run_external,
        )
        summary: dict[str, object] = {
            "stage1_extract": stage1,
            "stage2_mask": stage2,
            "stage3_sfm": stage3,
        }
        if not args.dry_run_external:
            stage4 = convert_colmap_to_cubemap(
                root / "01_extracted" / "frames",
                root / "02_colmap_sfm" / "sparse_txt",
                root / "03_cubemap_dataset",
                cfg=cfg.cubemap,
                mask_cfg=cfg.mask,
                masks_dir=root / "01_extracted" / "masks2",
            )
            stage5 = run_training(
                root / "03_cubemap_dataset",
                root / "04_3dgs_exports",
                cfg.train,
                dry_run=False,
            )
            summary["stage4_cubemap"] = stage4
            summary["stage5_train"] = stage5
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
