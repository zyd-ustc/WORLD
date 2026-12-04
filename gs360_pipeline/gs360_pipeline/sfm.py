"""Stage 3: COLMAP 4.2+ Equirectangular SfM CLI orchestration.

Reproduces the COLMAP workflow from Kotohibi's guide:
1. feature_extractor (--ImageReader.camera_model EQUIRECTANGULAR, shared camera, mask_path, high SIFT features)
2. exhaustive_matcher (or sequential_matcher, high max_num_matches)
3. mapper (sparse reconstruction)
4. model_converter (--output_type TXT -> cameras.txt, images.txt, points3D.txt)

Also supports ``dry_run=True`` to emit a runnable shell script on machines without COLMAP installed.
"""

from __future__ import annotations

from pathlib import Path
import shlex
import shutil
import subprocess

from .config import SfmConfig


def build_colmap_commands(
    images_dir: str | Path,
    workspace_dir: str | Path,
    cfg: SfmConfig | None = None,
    masks_dir: str | Path | None = None,
) -> tuple[list[list[str]], Path]:
    """Build the ordered COLMAP CLI commands and return ``(commands, sparse_txt_dir)``."""
    cfg = cfg or SfmConfig()
    img_dir = Path(images_dir).resolve()
    ws = Path(workspace_dir).resolve()
    db_path = ws / "database.db"
    sparse_dir = ws / "sparse"
    sparse_0 = sparse_dir / "0"
    sparse_txt = ws / "sparse_txt"

    gpu_flag = "1" if cfg.use_gpu else "0"
    colmap = cfg.colmap_bin

    feat_cmd = [
        colmap,
        "feature_extractor",
        "--database_path",
        str(db_path),
        "--image_path",
        str(img_dir),
        "--ImageReader.camera_model",
        cfg.camera_model,
        "--ImageReader.single_camera",
        "1" if cfg.single_camera else "0",
        "--SiftExtraction.use_gpu",
        gpu_flag,
        "--SiftExtraction.max_num_features",
        str(cfg.max_num_features),
    ]
    if masks_dir is not None:
        feat_cmd.extend(["--ImageReader.mask_path", str(Path(masks_dir).resolve())])

    if cfg.matcher_type == "sequential":
        match_cmd = [
            colmap,
            "sequential_matcher",
            "--database_path",
            str(db_path),
            "--SiftMatching.use_gpu",
            gpu_flag,
            "--SiftMatching.max_num_matches",
            str(cfg.max_num_matches),
            "--SequentialMatching.overlap",
            str(cfg.sequential_overlap),
        ]
    else:
        match_cmd = [
            colmap,
            "exhaustive_matcher",
            "--database_path",
            str(db_path),
            "--SiftMatching.use_gpu",
            gpu_flag,
            "--SiftMatching.max_num_matches",
            str(cfg.max_num_matches),
        ]

    mapper_cmd = [
        colmap,
        "mapper",
        "--database_path",
        str(db_path),
        "--image_path",
        str(img_dir),
        "--output_path",
        str(sparse_dir),
    ]

    commands = [feat_cmd, match_cmd, mapper_cmd]
    if cfg.export_text:
        convert_cmd = [
            colmap,
            "model_converter",
            "--input_path",
            str(sparse_0),
            "--output_path",
            str(sparse_txt),
            "--output_type",
            "TXT",
        ]
        commands.append(convert_cmd)

    return commands, sparse_txt


def run_colmap_sfm(
    images_dir: str | Path,
    workspace_dir: str | Path,
    cfg: SfmConfig | None = None,
    masks_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    """Execute COLMAP SfM or emit a ready-to-run shell script when ``dry_run=True``."""
    cfg = cfg or SfmConfig()
    ws = Path(workspace_dir).resolve()
    (ws / "sparse").mkdir(parents=True, exist_ok=True)
    if cfg.export_text:
        (ws / "sparse_txt").mkdir(parents=True, exist_ok=True)

    commands, sparse_txt = build_colmap_commands(images_dir, ws, cfg, masks_dir=masks_dir)
    script_path = ws / "run_colmap_sfm.sh"
    script_lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for cmd in commands:
        script_lines.append(" ".join(shlex.quote(arg) for arg in cmd))
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    script_path.chmod(0o755)

    if dry_run:
        return {
            "executed": False,
            "script_path": str(script_path),
            "sparse_txt_dir": str(sparse_txt),
            "commands": commands,
        }

    if shutil.which(cfg.colmap_bin) is None and not Path(cfg.colmap_bin).exists():
        raise FileNotFoundError(
            f"COLMAP binary {cfg.colmap_bin!r} not found in PATH. "
            f"Install COLMAP 4.2+ (with EQUIRECTANGULAR support) or run with --dry-run "
            f"(script written to {script_path})."
        )

    for cmd in commands:
        subprocess.run(cmd, check=True)

    return {
        "executed": True,
        "script_path": str(script_path),
        "sparse_txt_dir": str(sparse_txt),
        "commands": commands,
    }
