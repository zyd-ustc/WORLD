"""Disk cache for frozen Stage 1-3 perception outputs (RGB, geometry, raw masks, 3D boxes, plan).

Enables bit-for-bit reproducible offline ablations across ``PipelineConfig`` presets without re-running
Pi3X, SAM 3, Boxer, or Stage 1 planning on NPU hardware.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .pipeline import PipelineConfig, WorldPipeline
from .proxy_state import WorldProxyState

CACHE_SCHEMA_VERSION = 1


@dataclass
class SceneCache:
    """Self-contained frozen perception bundle for one scene (with optional held-out eval views)."""

    scene_id: str
    rgbs: list[np.ndarray]
    geometry: dict[str, np.ndarray]
    scene_frame: dict[str, Any]
    floor_y: float
    plan: dict[str, Any]
    raw_masks: dict[str, Any] | None = None
    detector_boxes: list[dict[str, Any]] = field(default_factory=list)
    heldout_rgbs: list[np.ndarray] = field(default_factory=list)
    heldout_geometry: dict[str, np.ndarray] | None = None
    heldout_masks: dict[str, Any] | None = None
    gt_categories: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class _NullLLM:
    def is_configured(self, model: str | None = None) -> bool:
        return False

    def resolve_model(self, model: str | None = None) -> str:
        return "deterministic"


class _UnavailableEngine:
    def available(self) -> bool:
        return False


def _save_geometry_npz(path: Path, geo: dict[str, np.ndarray]) -> None:
    np.savez_compressed(
        path,
        K=np.asarray(geo["K"], dtype=np.float32),
        c2w=np.asarray(geo["c2w"], dtype=np.float32),
        depth=np.asarray(geo["depth"], dtype=np.float32),
        confidence=np.asarray(geo["confidence"], dtype=np.float32),
        valid=np.asarray(geo["valid"], dtype=bool),
    )


def _load_geometry_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {
            "K": np.asarray(d["K"], dtype=np.float32),
            "c2w": np.asarray(d["c2w"], dtype=np.float32),
            "depth": np.asarray(d["depth"], dtype=np.float32),
            "confidence": np.asarray(d["confidence"], dtype=np.float32),
            "valid": np.asarray(d["valid"], dtype=bool),
        }


def _save_masks_npz(path: Path, rec: dict[str, Any]) -> None:
    np.savez_compressed(
        path,
        frames=np.asarray(rec["frames"], dtype=np.int32),
        label_ids=np.asarray(rec["label_ids"], dtype=np.int32),
        scores=np.asarray(rec["scores"], dtype=np.float32),
        masks=np.asarray(rec["masks"], dtype=np.uint8),
        shape=np.asarray(rec["shape"], dtype=np.int32),
        labels=np.asarray([str(x) for x in rec["labels"]], dtype=str),
        structural=np.asarray(rec["structural"], dtype=bool),
    )


def _load_masks_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        return {
            "frames": np.asarray(d["frames"], dtype=np.int32),
            "label_ids": np.asarray(d["label_ids"], dtype=np.int32),
            "scores": np.asarray(d["scores"], dtype=np.float32),
            "masks": np.asarray(d["masks"], dtype=np.uint8),
            "shape": np.asarray(d["shape"], dtype=np.int32),
            "labels": np.asarray(d["labels"]),
            "structural": np.asarray(d["structural"], dtype=bool),
        }


def save_scene_cache(cache_dir: str | Path, cache: SceneCache) -> Path:
    """Persist a ``SceneCache`` to disk cleanly (PNG frames + compressed NPZ tensors + JSON metadata)."""
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rgb_dir = root / "rgbs"
    rgb_dir.mkdir(exist_ok=True)
    for idx, im in enumerate(cache.rgbs):
        Image.fromarray(np.asarray(im, dtype=np.uint8)).save(rgb_dir / f"frame_{idx:03d}.png")

    _save_geometry_npz(root / "geometry.npz", cache.geometry)
    if cache.raw_masks is not None:
        _save_masks_npz(root / "raw_masks.npz", cache.raw_masks)

    (root / "detector_boxes.json").write_text(
        json.dumps(cache.detector_boxes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if cache.heldout_rgbs:
        ho_dir = root / "heldout_rgbs"
        ho_dir.mkdir(exist_ok=True)
        for idx, im in enumerate(cache.heldout_rgbs):
            Image.fromarray(np.asarray(im, dtype=np.uint8)).save(ho_dir / f"frame_{idx:03d}.png")
    if cache.heldout_geometry is not None:
        _save_geometry_npz(root / "heldout_geometry.npz", cache.heldout_geometry)
    if cache.heldout_masks is not None:
        _save_masks_npz(root / "heldout_masks.npz", cache.heldout_masks)

    meta_payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "scene_id": cache.scene_id,
        "num_views": len(cache.rgbs),
        "num_heldout": len(cache.heldout_rgbs),
        "floor_y": float(cache.floor_y),
        "scene_frame": cache.scene_frame,
        "plan": cache.plan,
        "gt_categories": list(cache.gt_categories),
        "meta": dict(cache.meta),
    }
    (root / "meta.json").write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


def load_scene_cache(cache_dir: str | Path) -> SceneCache:
    """Load a persisted ``SceneCache`` from disk."""
    root = Path(cache_dir).resolve()
    meta_payload = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    rgb_paths = sorted((root / "rgbs").glob("frame_*.png"))
    rgbs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in rgb_paths]
    geometry = _load_geometry_npz(root / "geometry.npz")
    raw_masks = _load_masks_npz(root / "raw_masks.npz") if (root / "raw_masks.npz").is_file() else None
    det_path = root / "detector_boxes.json"
    detector_boxes = json.loads(det_path.read_text(encoding="utf-8")) if det_path.is_file() else []

    ho_dir = root / "heldout_rgbs"
    heldout_rgbs = (
        [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in sorted(ho_dir.glob("frame_*.png"))]
        if ho_dir.is_dir()
        else []
    )
    heldout_geo = _load_geometry_npz(root / "heldout_geometry.npz") if (root / "heldout_geometry.npz").is_file() else None
    heldout_masks = _load_masks_npz(root / "heldout_masks.npz") if (root / "heldout_masks.npz").is_file() else None

    return SceneCache(
        scene_id=str(meta_payload.get("scene_id") or root.name),
        rgbs=rgbs,
        geometry=geometry,
        scene_frame=meta_payload["scene_frame"],
        floor_y=float(meta_payload.get("floor_y", -1.2)),
        plan=meta_payload["plan"],
        raw_masks=raw_masks,
        detector_boxes=detector_boxes,
        heldout_rgbs=heldout_rgbs,
        heldout_geometry=heldout_geo,
        heldout_masks=heldout_masks,
        gt_categories=list(meta_payload.get("gt_categories") or []),
        meta=dict(meta_payload.get("meta") or {}),
    )


def export_cache_from_proxy(
    proxy: WorldProxyState,
    cache_dir: str | Path,
    *,
    scene_id: str | None = None,
    gt_categories: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Snapshot a live ``WorldProxyState``'s raw perception tensors into a reusable ``SceneCache`` on disk."""
    if proxy.scene_geometry is None or not proxy.scene_rgbs:
        raise ValueError("Proxy has no perception geometry/RGB frames to cache")
    cache = SceneCache(
        scene_id=scene_id or proxy.world_id,
        rgbs=[np.asarray(im, dtype=np.uint8) for im in proxy.scene_rgbs],
        geometry={k: np.asarray(v).copy() for k, v in proxy.scene_geometry.items()},
        scene_frame=deepcopy(
            proxy.scene_frame
            or {"up": [0.0, 0.0, 1.0], "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0}}
        ),
        floor_y=float(proxy.floor_y),
        plan=deepcopy(proxy.scene_plan or {"environment": "indoor", "categories": []}),
        raw_masks=deepcopy(proxy.scene_raw_masks if proxy.scene_raw_masks is not None else proxy.scene_masks),
        detector_boxes=deepcopy(proxy.detector_boxes or []),
        gt_categories=list(gt_categories or []),
        meta={"source_prompt": proxy.source_prompt, **(meta or {})},
    )
    return save_scene_cache(cache_dir, cache)


def discover_cached_scenes(root_dir: str | Path) -> list[Path]:
    """Return sorted scene cache directories under ``root_dir`` (accepts either a single scene dir or parent dir)."""
    root = Path(root_dir).resolve()
    if (root / "meta.json").is_file() and (root / "geometry.npz").is_file():
        return [root]
    return sorted(
        p.parent for p in root.glob("*/meta.json") if (p.parent / "geometry.npz").is_file()
    )


def run_cached_pipeline(
    cache: SceneCache,
    config: PipelineConfig,
    *,
    llm_client: Any | None = None,
    model: str | None = None,
) -> tuple[WorldProxyState, dict[str, Any]]:
    """Replay Stages 3-6 of ``WorldPipeline`` on a frozen ``SceneCache`` with the given ``PipelineConfig``."""
    pipeline = WorldPipeline(
        llm_client=llm_client or _NullLLM(),  # type: ignore[arg-type]
        geo_engine=_UnavailableEngine(),  # type: ignore[arg-type]
        seg_engine=_UnavailableEngine(),  # type: ignore[arg-type]
        box_engine=_UnavailableEngine(),  # type: ignore[arg-type]
        config=config,
    )
    proxy = WorldProxyState()
    report = asyncio.run(
        pipeline.run_from_perception(
            proxy,
            rgbs_all=[im.copy() for im in cache.rgbs],
            geometry={k: v.copy() for k, v in cache.geometry.items()},
            scene_frame=deepcopy(cache.scene_frame),
            floor_y=float(cache.floor_y),
            plan=deepcopy(cache.plan),
            raw_masks=deepcopy(cache.raw_masks),
            detector_boxes=deepcopy(cache.detector_boxes),
            user_prompt=str(cache.meta.get("source_prompt") or ""),
            supplement=False,
            model=model,
            pose_mode="cached",
        )
    )
    return proxy, report
