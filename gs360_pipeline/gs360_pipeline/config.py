"""Typed configuration dataclasses with JSON save/load support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class ExtractConfig:
    """Frame extraction and quality filtering configuration (Extract Sharpest Frame)."""

    chunk_size: int = 30
    scale_width: int = 640
    workers: int = 4
    start_time: str | None = None  # HH:MM:SS
    end_time: str | None = None  # HH:MM:SS
    remove_similar: bool = True
    phash_threshold: int = 6
    analysis_only: bool = False
    collect_single_folder: bool = True
    filename_pattern: str = "frame_%05d.png"


@dataclass
class MaskConfig:
    """Dual masking configuration (SfM alignment mask vs 3DGS training mask)."""

    # Seam mask for 360 front/rear fisheye stitch lines (disable RockSteady / horizon leveling)
    enable_seam_mask: bool = False
    seam_width_px: int = 40
    seam_u_fractions: tuple[float, ...] = (0.25, 0.75)

    # Fixed rig / tripod / drone custom mask (single PNG matching resolution)
    custom_mask_path: str | None = None

    # Overexposure suppression (removes blown-out sky/sun pixels that cause 3DGS floaters)
    enable_overexposure_mask: bool = True
    overexposure_threshold: int = 250
    overexposure_dilate_px: int = 3

    # Optional YOLO dynamic-object masking (requires ultralytics)
    enable_yolo_mask: bool = False
    yolo_model: str = "yolo11n-seg.pt"
    yolo_confidence: float = 0.35
    # Dual mask sets: SfM masks aggressively (people, vehicles, bikes); 3DGS masks minimal
    sfm_yolo_classes: tuple[int, ...] = (0, 1, 2, 3, 5, 7)
    train_yolo_classes: tuple[int, ...] = (0,)

    # Optional SAM3 text-prompt dual masking hook (prompt lists stored for external/custom backend)
    sfm_text_prompts: tuple[str, ...] = ("sky", "cloud", "person", "vehicle", "drone")
    train_text_prompts: tuple[str, ...] = ("person", "drone")

    # Mask pass & merge mode for cubemap conversion ("single" | "dual", "union" | "refine")
    mask_pass_mode: str = "single"
    merge_mode: str = "refine"


@dataclass
class SfmConfig:
    """COLMAP 4.2+ Equirectangular / Mixed SfM configuration."""

    colmap_bin: str = "colmap"
    camera_model: str = "EQUIRECTANGULAR"
    single_camera: bool = True
    use_gpu: bool = True
    max_num_features: int = 16384  # 2x COLMAP default (8192) per guide
    matcher_type: str = "exhaustive"  # "exhaustive" | "sequential"
    max_num_matches: int = 65536  # 2x COLMAP default (32768) per guide
    sequential_overlap: int = 15
    export_text: bool = True


@dataclass
class CubemapConfig:
    """Equirectangular-to-Cubemap expansion, overlap filtering, and reduction."""

    crop_size: int = 1920
    fov_deg: float = 90.0
    yaw_offset_deg: float = 15.0  # Guide recommends 5-30 deg progressive yaw variation
    faces: tuple[str, ...] = ("front", "right", "back", "left", "up", "down")
    max_images: int | None = None
    image_range: tuple[int, int] | None = None  # inclusive 0-based [start, end]
    workers: int = 4
    reproject_points3d: bool = True

    # Mixed 360 + planar overlap filter: exclude 360 faces heavily covered by planar cameras
    enable_overlap_filter: bool = False
    overlap_threshold: float = 0.60

    # Cubemap reduction: prune redundant faces while preserving 3D point coverage
    enable_reduction: bool = False
    reduction_keep_ratio: float = 0.70
    reduction_min_obs_per_point: int = 2


@dataclass
class TrainConfig:
    """3DGS training configuration (Brush / LichtFeld Studio)."""

    backend: str = "brush"  # "brush" | "lichtfeld"
    executable: str | None = None
    total_steps: int = 30000
    max_resolution: int = 1920
    sh_degree: int = 2  # Guide suggests 1-3 (1 for low VRAM)
    max_gaussians: int = 6_000_000  # Guide suggests 3M-12M
    strategy: str = "MRNF"  # LichtFeld Studio recommended strategy
    use_masks: bool = True
    extra_args: list[str] = field(default_factory=list)


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    extract: ExtractConfig = field(default_factory=ExtractConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    sfm: SfmConfig = field(default_factory=SfmConfig)
    cubemap: CubemapConfig = field(default_factory=CubemapConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        def _build(dc_cls: type, section: dict[str, Any] | None) -> Any:
            if not section:
                return dc_cls()
            converted: dict[str, Any] = {}
            for k, v in section.items():
                if k in (
                    "seam_u_fractions",
                    "sfm_yolo_classes",
                    "train_yolo_classes",
                    "sfm_text_prompts",
                    "train_text_prompts",
                    "faces",
                ) and isinstance(v, list):
                    converted[k] = tuple(v)
                elif k == "image_range" and isinstance(v, list):
                    converted[k] = (int(v[0]), int(v[1]))
                else:
                    converted[k] = v
            return dc_cls(**converted)

        return cls(
            extract=_build(ExtractConfig, data.get("extract")),
            mask=_build(MaskConfig, data.get("mask")),
            sfm=_build(SfmConfig, data.get("sfm")),
            cubemap=_build(CubemapConfig, data.get("cubemap")),
            train=_build(TrainConfig, data.get("train")),
        )
