"""Stage 1: Sharpest frame extraction, sharpness metadata caching, and pHash deduplication.

Implements the "Extract Sharpest Frame" stage from Kotohibi's 3DGS Pipeline Guide:
- Chunk-based sharpest-frame selection using Laplacian variance at ``scale_width``
- Analysis caching to ``_sharpness_metadata.csv`` (re-runnable with new ``chunk_size``)
- 64-bit 2D DCT perceptual hash (pHash) similar-frame removal
- Batch multi-source extraction with ``001_`` / ``002_`` prefixes
- Supports video files (via OpenCV or ffmpeg) as well as image sequence directories
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterator

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import laplace

from .config import ExtractConfig

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class FrameScore:
    frame_idx: int
    sharpness: float
    phash_hex: str


def parse_timecode(tc: str | None) -> float | None:
    """Parse HH:MM:SS (or MM:SS / SS) into seconds."""
    if not tc:
        return None
    parts = [float(p) for p in tc.strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    return parts[0]


def compute_sharpness(rgb: np.ndarray, scale_width: int = 640) -> float:
    """Compute Laplacian variance sharpness on a downscaled grayscale image."""
    h, w = rgb.shape[:2]
    if scale_width > 0 and w > scale_width:
        scale_height = max(1, int(round(h * (scale_width / w))))
        img = Image.fromarray(rgb).resize((scale_width, scale_height), Image.Resampling.BILINEAR)
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    else:
        if rgb.ndim == 3:
            gray = (
                0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            ).astype(np.float32)
        else:
            gray = rgb.astype(np.float32)
    lap = laplace(gray)
    return float(np.var(lap))


def compute_phash(rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit 2D DCT perceptual hash (pure NumPy/SciPy/Pillow)."""
    highfreq_factor = 4
    img_size = hash_size * highfreq_factor
    small = Image.fromarray(rgb).convert("L").resize(
        (img_size, img_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(small, dtype=np.float32)
    dct = dctn(pixels, type=2, norm="ortho")
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC component (0, 0) from median to be illumination invariant
    med = float(np.median(dct_low.ravel()[1:]))
    bits = (dct_low > med).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


class FrameSource:
    """Unified frame reader supporting image folders, OpenCV videos, and ffmpeg fallback."""

    def __init__(self, source: str | Path, fps_hint: float = 30.0) -> None:
        self.source = Path(source)
        self.fps = fps_hint
        self._mode: str
        self._image_paths: list[Path] = []
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

        if self.source.is_dir():
            self._mode = "dir"
            self._image_paths = sorted(
                p for p in self.source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not self._image_paths:
                raise FileNotFoundError(f"No images found in directory: {self.source}")
        elif self.source.is_file():
            try:
                import cv2  # type: ignore[import-not-found]

                cap = cv2.VideoCapture(str(self.source))
                if not cap.isOpened():
                    raise RuntimeError(f"OpenCV failed to open video: {self.source}")
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps and fps > 0:
                    self.fps = float(fps)
                cap.release()
                self._mode = "cv2"
            except ImportError:
                ffmpeg = shutil.which("ffmpeg")
                if not ffmpeg:
                    raise RuntimeError(
                        "Reading video files requires either `opencv-python-headless` or `ffmpeg` in PATH. "
                        "Alternatively, pass a directory of extracted frames."
                    )
                self._mode = "ffmpeg"
                self._temp_dir = tempfile.TemporaryDirectory(prefix="gs360_ffmpeg_")
                out_pat = str(Path(self._temp_dir.name) / "f_%06d.png")
                subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(self.source), out_pat],
                    check=True,
                )
                self._image_paths = sorted(Path(self._temp_dir.name).glob("f_*.png"))
        else:
            raise FileNotFoundError(f"Input source does not exist: {self.source}")

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *args: object) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()

    def iter_frames(
        self, start_frame: int = 0, end_frame: int | None = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        if self._mode in ("dir", "ffmpeg"):
            stop = len(self._image_paths) if end_frame is None else min(end_frame, len(self._image_paths))
            for idx in range(max(0, start_frame), stop):
                with Image.open(self._image_paths[idx]) as im:
                    yield idx, np.asarray(im.convert("RGB"))
            return

        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(self.source))
        try:
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            idx = start_frame
            while True:
                if end_frame is not None and idx >= end_frame:
                    break
                ok, bgr = cap.read()
                if not ok:
                    break
                yield idx, bgr[..., ::-1].copy()
                idx += 1
        finally:
            cap.release()

    def read_selected(self, target_indices: set[int]) -> dict[int, np.ndarray]:
        """Read only the requested frame indices at full original resolution."""
        result: dict[int, np.ndarray] = {}
        if not target_indices:
            return result

        if self._mode in ("dir", "ffmpeg"):
            for idx in sorted(target_indices):
                with Image.open(self._image_paths[idx]) as im:
                    result[idx] = np.asarray(im.convert("RGB"))
            return result

        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(self.source))
        try:
            max_idx = max(target_indices)
            min_idx = min(target_indices)
            if min_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min_idx)
            idx = min_idx
            while idx <= max_idx:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx in target_indices:
                    result[idx] = bgr[..., ::-1].copy()
                idx += 1
        finally:
            cap.release()
        return result


def _save_metadata(meta_path: Path, scores: list[FrameScore]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "sharpness", "phash_hex"])
        for s in scores:
            writer.writerow([s.frame_idx, f"{s.sharpness:.6f}", s.phash_hex])


def _load_metadata(meta_path: Path) -> list[FrameScore]:
    scores: list[FrameScore] = []
    with meta_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scores.append(
                FrameScore(
                    frame_idx=int(row["frame_idx"]),
                    sharpness=float(row["sharpness"]),
                    phash_hex=row["phash_hex"],
                )
            )
    return scores


def select_sharpest_indices(
    scores: list[FrameScore],
    chunk_size: int,
    remove_similar: bool = True,
    phash_threshold: int = 6,
) -> list[FrameScore]:
    """Select the sharpest frame per chunk and optionally filter near-duplicate frames via pHash."""
    if not scores:
        return []
    chunk_size = max(1, int(chunk_size))

    # Pick sharpest frame in each chunk
    chunk_winners: list[FrameScore] = []
    for i in range(0, len(scores), chunk_size):
        chunk = scores[i : i + chunk_size]
        winner = max(chunk, key=lambda s: s.sharpness)
        chunk_winners.append(winner)

    if not remove_similar:
        return chunk_winners

    kept: list[FrameScore] = []
    last_hash: int | None = None
    for cand in chunk_winners:
        cand_hash = int(cand.phash_hex, 16)
        if last_hash is None or hamming_distance(cand_hash, last_hash) > phash_threshold:
            kept.append(cand)
            last_hash = cand_hash
    return kept


def extract_sharpest_frames(
    sources: list[str | Path],
    output_dir: str | Path,
    cfg: ExtractConfig | None = None,
    fps_hint: float = 30.0,
) -> dict[str, object]:
    """Run sharpness analysis + extraction for one or more videos / frame folders.

    Directory structure follows the guide:
      output_dir/
        frames/
        _sharpness_metadata.csv (or _batch_metadata/<idx>_sharpness_metadata.csv)
    """
    cfg = cfg or ExtractConfig()
    out_root = Path(output_dir)
    frames_dir = out_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    multi = len(sources) > 1
    meta_dir = out_root / "_batch_metadata" if multi else out_root
    meta_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    total_analyzed = 0
    total_selected = 0

    for src_idx, src in enumerate(sources, start=1):
        src_path = Path(src)
        meta_path = (
            meta_dir / f"{src_idx:03d}_sharpness_metadata.csv"
            if multi
            else out_root / "_sharpness_metadata.csv"
        )

        with FrameSource(src_path, fps_hint=fps_hint) as reader:
            start_s = parse_timecode(cfg.start_time)
            end_s = parse_timecode(cfg.end_time)
            start_f = int(round(start_s * reader.fps)) if start_s is not None else 0
            end_f = int(round(end_s * reader.fps)) if end_s is not None else None

            if meta_path.exists():
                scores = _load_metadata(meta_path)
            else:
                scores = []
                for f_idx, rgb in reader.iter_frames(start_frame=start_f, end_frame=end_f):
                    sharp = compute_sharpness(rgb, scale_width=cfg.scale_width)
                    phash = compute_phash(rgb)
                    scores.append(FrameScore(f_idx, sharp, f"{phash:016x}"))
                _save_metadata(meta_path, scores)

            total_analyzed += len(scores)
            selected = select_sharpest_indices(
                scores,
                chunk_size=cfg.chunk_size,
                remove_similar=cfg.remove_similar,
                phash_threshold=cfg.phash_threshold,
            )
            total_selected += len(selected)

            if cfg.analysis_only:
                continue

            selected_map = reader.read_selected({s.frame_idx for s in selected})
            target_dir = frames_dir if cfg.collect_single_folder else frames_dir / f"{src_idx:03d}_{src_path.stem}"
            target_dir.mkdir(parents=True, exist_ok=True)

            for seq_num, item in enumerate(selected, start=1):
                rgb = selected_map[item.frame_idx]
                base_name = cfg.filename_pattern % item.frame_idx if "%" in cfg.filename_pattern else f"frame_{seq_num:05d}.png"
                if multi and cfg.collect_single_folder:
                    out_name = f"{src_idx:03d}_{base_name}"
                else:
                    out_name = base_name
                out_file = target_dir / out_name
                Image.fromarray(rgb).save(out_file)
                saved_paths.append(out_file)

    return {
        "frames_dir": str(frames_dir),
        "total_analyzed": total_analyzed,
        "total_selected": total_selected,
        "saved_files": [str(p) for p in saved_paths],
        "analysis_only": cfg.analysis_only,
    }
