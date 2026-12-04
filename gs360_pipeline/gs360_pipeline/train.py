"""Stage 5: 3DGS Training Launcher (Brush / LichtFeld Studio).

Generates exact CLI commands for:
- **Brush** (matching ``Related Works/brush`` CLI flags: ``--total-train-iters``, ``--max-splats``,
  ``--sh-degree``, ``--max-resolution``, ``--export-path``)
- **LichtFeld Studio** (matching the guide's recommended MRNF strategy and mask mode)

Supports ``dry_run=True`` to emit a ready-to-run shell script without requiring a local GPU binary.
"""

from __future__ import annotations

from pathlib import Path
import shlex
import shutil
import subprocess

from .config import TrainConfig


def build_train_command(
    dataset_dir: str | Path,
    export_dir: str | Path,
    cfg: TrainConfig | None = None,
) -> list[str]:
    cfg = cfg or TrainConfig()
    ds = Path(dataset_dir).resolve()
    exp = Path(export_dir).resolve()

    if cfg.backend == "brush":
        exe = cfg.executable or "brush"
        cmd = [
            exe,
            str(ds),
            "--total-train-iters",
            str(cfg.total_steps),
            "--max-resolution",
            str(cfg.max_resolution),
            "--sh-degree",
            str(cfg.sh_degree),
            "--max-splats",
            str(cfg.max_gaussians),
            "--export-path",
            str(exp),
        ]
        cmd.extend(cfg.extra_args)
        return cmd

    if cfg.backend == "lichtfeld":
        exe = cfg.executable or "LichtFeld-Studio"
        cmd = [
            exe,
            "--data-path",
            str(ds),
            "--output-path",
            str(exp),
            "--iterations",
            str(cfg.total_steps),
            "--sh-degree",
            str(cfg.sh_degree),
            "--max-cap",
            str(cfg.max_gaussians),
            "--strategy",
            cfg.strategy,
        ]
        if cfg.use_masks and (ds / "masks").exists():
            cmd.extend(["--mask-mode", "ignore"])
        cmd.extend(cfg.extra_args)
        return cmd

    raise ValueError(f"Unsupported 3DGS backend: {cfg.backend!r} (expected 'brush' or 'lichtfeld')")


def run_training(
    dataset_dir: str | Path,
    export_dir: str | Path,
    cfg: TrainConfig | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    cfg = cfg or TrainConfig()
    ds = Path(dataset_dir).resolve()
    exp = Path(export_dir).resolve()
    exp.mkdir(parents=True, exist_ok=True)

    # Validate dataset layout before launching
    required = [
        ds / "images",
        ds / "sparse" / "0" / "cameras.txt",
        ds / "sparse" / "0" / "images.txt",
        ds / "sparse" / "0" / "points3D.txt",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete COLMAP 3DGS dataset; missing: {missing}")

    cmd = build_train_command(ds, exp, cfg)
    script_path = exp / f"run_train_{cfg.backend}.sh"
    script_path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        + " ".join(shlex.quote(arg) for arg in cmd)
        + "\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)

    if dry_run:
        return {
            "executed": False,
            "backend": cfg.backend,
            "script_path": str(script_path),
            "command": cmd,
        }

    exe = cmd[0]
    if shutil.which(exe) is None and not Path(exe).exists():
        raise FileNotFoundError(
            f"3DGS trainer binary {exe!r} not found in PATH. "
            f"Run with --dry-run or build Brush from `Related Works/brush` "
            f"(script written to {script_path})."
        )

    subprocess.run(cmd, check=True)
    return {
        "executed": True,
        "backend": cfg.backend,
        "script_path": str(script_path),
        "command": cmd,
    }
