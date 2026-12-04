"""Stage 2: Dual masking (SfM alignment mask vs 3DGS training mask).

Convention (COLMAP / Brush / LichtFeld Studio compatible):
- Single-channel 8-bit PNG
- ``255`` = valid / keep pixel
- ``0``   = masked / excluded pixel

Supports:
- 360 fisheye stitch seam mask (with horizontal wrap-around)
- Fixed custom rig / drone mask
- Overexposure highlight mask (suppresses blown-out sky floaters)
- Optional YOLO segmentation/bbox mask provider (``ultralytics``)
- Extensible ``MaskProvider`` hook for SAM3 / Grounded-SAM2 dual masks
- Dual-pass mask merging (``union`` and ``refine``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label

from .config import MaskConfig
from .extract import IMAGE_EXTS


class MaskProvider(Protocol):
    """Protocol for pluggable semantic maskers (YOLO, SAM3, etc.)."""

    def predict_keep_mask(self, rgb: np.ndarray, stage: str) -> np.ndarray:
        """Return uint8 (H, W) keep mask where 255=keep, 0=mask out."""
        ...


def build_seam_mask(
    width: int,
    height: int,
    seam_width_px: int = 40,
    u_fractions: tuple[float, ...] = (0.25, 0.75),
) -> np.ndarray:
    """Create a keep-mask (255=keep, 0=exclude) masking 360 fisheye stitch seams."""
    mask = np.full((height, width), 255, dtype=np.uint8)
    half = max(1, seam_width_px // 2)
    xs = np.arange(width)
    for frac in u_fractions:
        center = int(round((frac % 1.0) * width))
        # Circular horizontal distance on equirectangular cylinder
        dist = np.minimum(np.abs(xs - center), width - np.abs(xs - center))
        mask[:, dist <= half] = 0
    return mask


def build_overexposure_mask(
    rgb: np.ndarray,
    threshold: int = 250,
    dilate_px: int = 3,
) -> np.ndarray:
    """Mask blown-out highlights (all channels >= threshold) to prevent 3DGS floaters."""
    blown = np.all(rgb >= threshold, axis=-1) if rgb.ndim == 3 else (rgb >= threshold)
    if dilate_px > 0 and np.any(blown):
        size = 2 * dilate_px + 1
        blown = binary_dilation(blown, structure=np.ones((size, size), dtype=bool))
    return np.where(blown, 0, 255).astype(np.uint8)


def load_custom_mask(path: str | Path, width: int, height: int) -> np.ndarray:
    """Load a fixed custom mask PNG and align to (width, height), thresholding to 0/255."""
    with Image.open(path) as im:
        gray = im.convert("L")
        if gray.size != (width, height):
            gray = gray.resize((width, height), Image.Resampling.NEAREST)
        arr = np.asarray(gray, dtype=np.uint8)
    return np.where(arr >= 128, 255, 0).astype(np.uint8)


def merge_keep_masks(
    base_keep: np.ndarray,
    aux_keep: np.ndarray,
    mode: str = "refine",
) -> np.ndarray:
    """Combine two keep-masks (255=keep, 0=excluded).

    - ``union``: exclude pixel if excluded in EITHER mask (logical AND on keep).
    - ``refine``: keep ``base_keep`` exclusions and only merge connected excluded
      components from ``aux_keep`` that touch/overlap an excluded region in ``base_keep``.
      Matches the guide's recommended Dual Mask refine strategy (cubemap base + omni refine).
    """
    base_excl = base_keep == 0
    aux_excl = aux_keep == 0
    if mode == "union":
        excl = base_excl | aux_excl
    elif mode == "refine":
        if not np.any(base_excl):
            excl = base_excl
        elif not np.any(aux_excl):
            excl = base_excl
        else:
            labeled, num = label(aux_excl)
            overlapping_ids = np.unique(labeled[base_excl & (labeled > 0)])
            if len(overlapping_ids) > 0:
                refined_aux = np.isin(labeled, overlapping_ids)
                excl = base_excl | refined_aux
            else:
                excl = base_excl
    else:
        raise ValueError(f"Unsupported merge mode: {mode!r} (expected 'union' or 'refine')")
    return np.where(excl, 0, 255).astype(np.uint8)


class YoloMaskProvider:
    """Optional ultralytics YOLO mask provider supporting separate SfM vs 3DGS class sets."""

    def __init__(self, cfg: MaskConfig) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "YOLO masking requires `ultralytics`. Install with `pip install ultralytics`."
            ) from exc
        self.cfg = cfg
        self.model = YOLO(cfg.yolo_model)

    def predict_keep_mask(self, rgb: np.ndarray, stage: str) -> np.ndarray:
        h, w = rgb.shape[:2]
        classes = list(self.cfg.sfm_yolo_classes if stage == "sfm" else self.cfg.train_yolo_classes)
        if not classes:
            return np.full((h, w), 255, dtype=np.uint8)

        results = self.model.predict(
            source=rgb,
            conf=self.cfg.yolo_confidence,
            classes=classes,
            verbose=False,
        )
        excl = np.zeros((h, w), dtype=bool)
        for res in results:
            if res.masks is not None and res.masks.data is not None:
                for m in res.masks.data.cpu().numpy():
                    if m.shape != (h, w):
                        m_img = Image.fromarray((m > 0.5).astype(np.uint8) * 255).resize(
                            (w, h), Image.Resampling.NEAREST
                        )
                        excl |= np.asarray(m_img) > 127
                    else:
                        excl |= m > 0.5
            elif res.boxes is not None and res.boxes.xyxy is not None:
                for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
                    excl[iy1:iy2, ix1:ix2] = True
        return np.where(excl, 0, 255).astype(np.uint8)


def generate_mask_for_image(
    rgb: np.ndarray,
    cfg: MaskConfig,
    stage: str = "sfm",
    provider: MaskProvider | None = None,
) -> np.ndarray:
    """Generate a single uint8 keep-mask (255=keep, 0=exclude) for ``stage`` ('sfm' | 'train')."""
    h, w = rgb.shape[:2]
    keep = np.full((h, w), 255, dtype=np.uint8)

    if cfg.enable_seam_mask:
        keep = merge_keep_masks(
            keep,
            build_seam_mask(w, h, cfg.seam_width_px, cfg.seam_u_fractions),
            mode="union",
        )

    if cfg.custom_mask_path:
        keep = merge_keep_masks(keep, load_custom_mask(cfg.custom_mask_path, w, h), mode="union")

    if cfg.enable_overexposure_mask and stage == "train":
        keep = merge_keep_masks(
            keep,
            build_overexposure_mask(rgb, cfg.overexposure_threshold, cfg.overexposure_dilate_px),
            mode="union",
        )

    if provider is not None:
        keep = merge_keep_masks(keep, provider.predict_keep_mask(rgb, stage=stage), mode="union")

    return keep


def generate_dual_masks(
    frames_dir: str | Path,
    output_dir: str | Path,
    cfg: MaskConfig | None = None,
    provider: MaskProvider | None = None,
    colmap_double_ext: bool = False,
) -> dict[str, object]:
    """Generate paired dual masks following the guide's directory structure:

    - ``output_dir/masks/``  : masks for SfM camera alignment (COLMAP / Metashape)
    - ``output_dir/masks2/`` : masks for 3DGS training (carried into Cubemap conversion)

    Set ``colmap_double_ext=True`` to also emit ``<image_filename>.png`` (COLMAP CLI convention)
    inside ``masks/``; otherwise emits ``<stem>.png`` (Metashape / Brush / LFS convention).
    """
    cfg = cfg or MaskConfig()
    f_dir = Path(frames_dir)
    out_root = Path(output_dir)
    sfm_dir = out_root / "masks"
    train_dir = out_root / "masks2"
    sfm_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    active_provider = provider
    if active_provider is None and cfg.enable_yolo_mask:
        active_provider = YoloMaskProvider(cfg)

    images = sorted(
        p for p in f_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        raise FileNotFoundError(f"No images found in {f_dir}")

    sfm_count = 0
    train_count = 0
    for img_path in images:
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))

        sfm_mask = generate_mask_for_image(rgb, cfg, stage="sfm", provider=active_provider)
        train_mask = generate_mask_for_image(rgb, cfg, stage="train", provider=active_provider)

        sfm_name = f"{img_path.name}.png" if colmap_double_ext else f"{img_path.stem}.png"
        train_name = f"{img_path.stem}.png"

        Image.fromarray(sfm_mask).save(sfm_dir / sfm_name)
        Image.fromarray(train_mask).save(train_dir / train_name)
        sfm_count += 1
        train_count += 1

    return {
        "sfm_masks_dir": str(sfm_dir),
        "train_masks_dir": str(train_dir),
        "num_sfm_masks": sfm_count,
        "num_train_masks": train_count,
    }
