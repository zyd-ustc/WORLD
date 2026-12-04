"""Incremental L1 3D World Proxy Reconstruction Pipeline.

6 Stages:
1. Plan: multimodal LLM (or deterministic fallback) outputs environment, primary L1 object categories,
   and floor/level probes (no L2 sub-part inference).
2. Geometry & Canonical Frame: GeoEngine (Pi3X) + metric depth scale anchor + canonical Z-up frame (floor z=0).
   Subsequent views register via tripod detection or 6-DoF Sim(3) against locked keyframes so old frames never drift.
3. Proposals: SegEngine (SAM 3) raw masks -> L1 mask filtering (score, relative area, sliver check, per-cat Top-K,
   2D NMS) -> visibility-aware multi-view lifting + BoxEngine 3D OBB fusion.
4. Incremental Association + Scene Composition: persistent entity IDs across views, measured seed scoring
   (view_percent, looked_through_percent, crowd), deterministic or LLM scene program with preserved support targets.
5. Deterministic Refinement (0 LLM Tokens): structure depth fit -> 8^3 free-space carving -> occlusion-aware
   mask + 3D point-inside scoring -> point-cloud refit -> SAT wall/object penetration diagnostics.
6. Compilation & Camera Rigs: Three.js Y-up WorldProxyState with clean single-body L1 OBBs, 5-level confidence
   tiers (known/coarse/inferred/generated/unknown), filtered point cloud, and collision-safe camera rigs.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Awaitable, Callable

import numpy as np
from PIL import Image

from .bridge import (
    build_viewer_pointcloud,
    compile_scene_for_three,
    intrinsics_from_fov,
    plan_camera_rigs,
    three_camera_to_world_c2w,
    world_c2w_to_three_camera,
)
from .core.program.schema import safe_id
from .core.reconstruct.geometry.axis import estimate_scene_axis, snap_box_to_axes
from .core.reconstruct.geometry.frame import _marked_plane, frame_without_floor
from .core.reconstruct.geometry.transforms import (
    box_corners,
    observed_points,
    project_points,
    upright_basis,
)
from .core.reconstruct.proposals.lifting import (
    covisible_views as compute_covisible_views,
    merge_boxes,
    propose,
    unpack_masks,
)
from .deepseek_agent import DeepSeekV4FlashClient, _extract_json_object, encode_image_data_url
from .engines import (
    BoxEngine,
    GeoEngine,
    STRUCTURE_CATEGORIES,
    SegEngine,
    filter_mask_records,
    merge_mask_records,
)
from .observations import estimate_incremental_camera_pose, make_observation_thumb
from .proxy_state import ProxyEntity, WorldProxyState
from .support_graph import solve_support_graph

PIPELINE_VERSION = "3.1.0-l1"
CONFIDENCE_TIERS = ("known", "coarse", "inferred", "generated", "unknown")
ProgressCallback = Callable[[str, str, dict[str, Any] | None], Awaitable[None]]

DEFAULT_INDOOR_CATEGORIES = [
    "desk",
    "table",
    "chair",
    "sofa",
    "cabinet",
    "shelf",
    "bed",
    "monitor",
    "lamp",
    "bench",
    "potted plant",
    "door",
    "window",
]
DEFAULT_OUTDOOR_CATEGORIES = [
    "building",
    "tree",
    "bush",
    "car",
    "bench",
    "street lamp",
    "sign",
    "fence",
    "pole",
    "person",
    "table",
    "chair",
]

_PROMPTS_DIR = Path(__file__).resolve().parent / "core" / "reconstruct" / "prompts"


@dataclass
class PipelineConfig:
    """Configuration controlling L1 proxy reconstruction and A/A'/B/C/D0 ablation presets."""

    preset_name: str = "l1_p1"
    # Silent-bug fixes (disabled only in raw_baseline ablation)
    fix_measured_seeds: bool = True
    fix_carve_key: bool = True
    enable_points_scoring: bool = True
    preserve_support: bool = True
    # P0: L1 single-body blockout (no sub-parts)
    disable_parts: bool = True
    plan_max_categories: int = 12
    # P0: SAM3 mask filtering
    filter_masks: bool = True
    mask_min_score: float = 0.48
    mask_min_area_ratio: float = 0.0025
    mask_min_pixels: int = 256
    mask_max_per_category: int = 8
    mask_nms_iou: float = 0.65
    # P0: Visibility-aware multi-view lifting
    min_views: int = 2
    visibility_aware_min_views: bool = True
    # P0: 5-level confidence tiering
    strict_confidence_tiers: bool = True
    # P1: Global Scene Axis + Support Graph + 0-token Contour Alignment
    enable_global_axis: bool = True
    axis_snap_deg: float = 18.0
    axis_soft_snap_deg: float = 10.0
    axis_min_confidence: float = 0.25
    enable_support_graph: bool = True
    extend_occluded_base: bool = True
    enable_contour_fit: bool = True
    # Composition cap
    max_compose_seeds: int = 24

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def l1_p1(cls) -> "PipelineConfig":
        """Default production P0 + P1 configuration (Group D0: L1 + Global Axis + Support Graph + Contour Fit)."""
        return cls()

    @classmethod
    def l1_axis_support(cls) -> "PipelineConfig":
        """Group C: P0 + Global Scene Axis + Support Graph (no 2D contour alignment)."""
        return cls(
            preset_name="l1_axis_support",
            enable_contour_fit=False,
        )

    @classmethod
    def l1_clean(cls) -> "PipelineConfig":
        """Group B: P0 only (L1 no parts + SAM3 filtering + visibility-aware min_views + 5-level tiers)."""
        return cls(
            preset_name="l1_clean",
            enable_global_axis=False,
            enable_support_graph=False,
            extend_occluded_base=False,
            enable_contour_fit=False,
        )

    @classmethod
    def raw_baseline(cls) -> "PipelineConfig":
        """Group A: pre-refactor baseline behavior for ablation comparison."""
        return cls(
            preset_name="raw_baseline",
            fix_measured_seeds=False,
            fix_carve_key=False,
            enable_points_scoring=False,
            preserve_support=False,
            disable_parts=False,
            plan_max_categories=20,
            filter_masks=False,
            mask_min_score=0.40,
            mask_min_area_ratio=0.0,
            mask_min_pixels=64,
            mask_max_per_category=0,
            mask_nms_iou=1.0,
            min_views=1,
            visibility_aware_min_views=False,
            strict_confidence_tiers=False,
            enable_global_axis=False,
            enable_support_graph=False,
            extend_occluded_base=False,
            enable_contour_fit=False,
            max_compose_seeds=28,
        )

    @classmethod
    def bugfix_baseline(cls) -> "PipelineConfig":
        """Group A': fixes the 3 silent bugs only while keeping legacy filtering & min_views=1."""
        return cls(
            preset_name="bugfix_baseline",
            fix_measured_seeds=True,
            fix_carve_key=True,
            enable_points_scoring=True,
            preserve_support=True,
            disable_parts=False,
            plan_max_categories=20,
            filter_masks=False,
            mask_min_score=0.40,
            mask_min_area_ratio=0.0,
            mask_min_pixels=64,
            mask_max_per_category=0,
            mask_nms_iou=1.0,
            min_views=1,
            visibility_aware_min_views=False,
            strict_confidence_tiers=False,
            enable_global_axis=False,
            enable_support_graph=False,
            extend_occluded_base=False,
            enable_contour_fit=False,
            max_compose_seeds=28,
        )

    @classmethod
    def from_preset(cls, name: str) -> "PipelineConfig":
        key = str(name or "l1_p1").strip().lower()
        if key in ("l1_p1", "p1", "d0", "default", "full"):
            return cls.l1_p1()
        if key in ("l1_axis_support", "axis_support", "c"):
            return cls.l1_axis_support()
        if key in ("l1_clean", "l1", "p0", "b"):
            return cls.l1_clean()
        if key in ("raw_baseline", "raw", "a", "baseline"):
            return cls.raw_baseline()
        if key in ("bugfix_baseline", "bugfix", "a_prime", "a'"):
            return cls.bugfix_baseline()
        raise ValueError(f"Unknown pipeline preset: {name!r}")


def classify_confidence_tier(
    *,
    supporting_views: int,
    score_info: dict[str, Any] | None,
    has_wall_penetration: bool,
    is_inferred_only: bool,
    is_generated: bool = False,
    strict: bool = True,
) -> str:
    """Assign 5-level confidence tier: known | coarse | inferred | generated | unknown."""
    if not strict:
        cov = (score_info or {}).get("coverage") or 0.0
        return "exact" if cov >= 0.5 else "coarse"
    if is_generated:
        return "generated"
    if is_inferred_only:
        return "inferred"
    if supporting_views <= 0:
        return "unknown"
    if score_info is not None and supporting_views >= 2 and not has_wall_penetration:
        cov = float(score_info.get("coverage") or 0.0)
        tight = float(score_info.get("tightness") or 0.0)
        pts_in = score_info.get("points_inside")
        pts_ok = True if pts_in is None else float(pts_in) >= 0.50
        if cov >= 0.65 and tight >= 0.30 and pts_ok:
            return "known"
    return "coarse"


def _slugify_id(raw: str, fallback: str = "obj") -> str:
    """Sanitize any multi-word category or label into a valid schema safe_id."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return safe_id(cleaned[:64])


def _load_prompt(name: str) -> str:
    p = _PROMPTS_DIR / name
    return p.read_text(encoding="utf-8") if p.is_file() else ""


def _fallback_plan(
    rgb: np.ndarray,
    existing_plan: dict[str, Any] | None = None,
    max_categories: int = 12,
) -> dict[str, Any]:
    h, _w = rgb.shape[:2]
    top = rgb[: max(8, int(h * 0.16)), :, :]
    sky_ratio = float(np.mean((top[:, :, 2].astype(np.int32) - top[:, :, 0].astype(np.int32)) > 20))
    env = (existing_plan or {}).get("environment") or ("outdoor" if sky_ratio > 0.30 else "indoor")
    base_cats = DEFAULT_OUTDOOR_CATEGORIES if env == "outdoor" else DEFAULT_INDOOR_CATEGORIES
    cats = list(dict.fromkeys([*(existing_plan or {}).get("categories", []), *base_cats]))[: max(6, max_categories)]
    floor_pixels = [
        {"frame": 0, "uv": [0.25, 0.88]},
        {"frame": 0, "uv": [0.50, 0.90]},
        {"frame": 0, "uv": [0.75, 0.88]},
        {"frame": 0, "uv": [0.40, 0.82]},
        {"frame": 0, "uv": [0.60, 0.82]},
    ]
    return {
        "environment": env,
        "categories": cats,
        "floor_pixels": floor_pixels,
        "level_surface": None,
        "level_pixels": [],
        "requested_instances": [],
        "scene_style": "L1 空间骨架代理",
        "world_narrative": "基于多视角几何与 L1 单主体约束构建的可交互三维代理世界",
    }


def _apply_canonical_frame(
    geometry: dict[str, np.ndarray],
    plan: dict[str, Any],
    *,
    align_horizontal_axis: bool = True,
    axis_min_confidence: float = 0.30,
) -> tuple[dict[str, np.ndarray], dict[str, Any], float]:
    """Align geometry in-memory to canonical Z-up frame (floor at z=0) and optionally lock dominant horizontal axis."""
    floor_pixels = plan.get("floor_pixels") or []
    valid_probes = [
        p
        for p in floor_pixels
        if isinstance(p, dict)
        and isinstance(p.get("uv"), (list, tuple))
        and len(p["uv"]) == 2
        and 0 <= int(p.get("frame", 0)) < len(geometry["depth"])
    ]
    frame = _marked_plane(geometry, valid_probes) if len(valid_probes) >= 3 else None
    if frame is None:
        auto_probes = [
            {"frame": 0, "uv": [u, v]}
            for v in (0.84, 0.90, 0.94)
            for u in (0.20, 0.38, 0.50, 0.62, 0.80)
        ]
        frame = _marked_plane(geometry, auto_probes)
    if frame is None:
        frame = frame_without_floor(geometry, plan)

    R = upright_basis(frame["up"]).T
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = [0.0, 0.0, float(frame["floor_plane"]["offset"])]

    out = {k: v.copy() for k, v in geometry.items()}
    c2w = out["c2w"].astype(np.float64)
    c2w[:, :3, 3] = c2w[:, :3, 3] @ M[:3, :3].T + M[:3, 3]
    c2w[:, :3, :3] = R @ c2w[:, :3, :3]
    out["c2w"] = c2w.astype(np.float32)

    axis_conf = 0.0
    axis_aligned = False
    dominant_yaw = 0.0
    if align_horizontal_axis:
        axis_est = estimate_scene_axis(out)
        axis_conf = float(axis_est.get("confidence", 0.0))
        if axis_conf >= float(axis_min_confidence):
            theta = float(axis_est["yaw_rad"])
            cz, sz = math.cos(-theta), math.sin(-theta)
            Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            c2w_aligned = out["c2w"].astype(np.float64)
            c2w_aligned[:, :3, 3] = c2w_aligned[:, :3, 3] @ Rz.T
            c2w_aligned[:, :3, :3] = Rz @ c2w_aligned[:, :3, :3]
            out["c2w"] = c2w_aligned.astype(np.float32)
            dominant_yaw = 0.0
            axis_aligned = True
        else:
            dominant_yaw = float(axis_est.get("yaw_rad", 0.0))

    scene_frame: dict[str, Any] = {
        "up": [0.0, 0.0, 1.0],
        "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0},
        "confidence": float(frame.get("confidence", 0.5)),
        "source": "RGB_identified_floor_depth_fit",
        "dominant_yaw_rad": round(dominant_yaw, 6),
        "axis_confidence": round(axis_conf, 4),
        "axis_aligned_frame": axis_aligned,
    }
    if frame.get("floor_observed") is False:
        scene_frame["source"] = str(frame.get("source", "camera_orientation"))
        scene_frame["floor_observed"] = False

    cam0_z = float(out["c2w"][0, 2, 3])
    three_floor_y = float(np.clip(-cam0_z, -2.6, -0.55)) if cam0_z > 0.25 else -1.2
    return out, scene_frame, round(three_floor_y, 3)


def _geometry_from_depth_fallback(
    rgb: np.ndarray,
    depth: np.ndarray,
    fov_deg: float = 60.0,
) -> dict[str, np.ndarray]:
    """Construct single-view geometry when GeoEngine is unavailable (offline / CPU test fallback)."""
    h, w = depth.shape[:2]
    K = intrinsics_from_fov(w, h, fov_deg=fov_deg).astype(np.float32)
    c2w = np.eye(4, dtype=np.float32)
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.1) & (d < 40.0)
    conf = np.where(valid, 0.9, 0.0).astype(np.float32)
    return {
        "K": K[None, ...],
        "c2w": c2w[None, ...],
        "depth": d[None, ...],
        "confidence": conf[None, ...],
        "valid": valid[None, ...],
    }


def _append_geometry_frame(
    existing: dict[str, np.ndarray],
    new_frame: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "K": np.concatenate([existing["K"], new_frame["K"][None, ...]], axis=0).astype(np.float32),
        "c2w": np.concatenate([existing["c2w"], new_frame["c2w"][None, ...]], axis=0).astype(np.float32),
        "depth": np.concatenate([existing["depth"], new_frame["depth"][None, ...]], axis=0).astype(np.float32),
        "confidence": np.concatenate([existing["confidence"], new_frame["confidence"][None, ...]], axis=0).astype(np.float32),
        "valid": np.concatenate([existing["valid"], new_frame["valid"][None, ...]], axis=0).astype(bool),
    }


def _box_3d_iou_approx(box_a: dict[str, Any], box_b: dict[str, Any]) -> float:
    """Fast AABB approximation of 3D box IoU in canonical Z-up for cross-view entity association."""
    ca = box_corners(box_a)
    cb = box_corners(box_b)
    lo = np.maximum(ca.min(axis=0), cb.min(axis=0))
    hi = np.minimum(ca.max(axis=0), cb.max(axis=0))
    inter = float(np.prod(np.maximum(hi - lo, 0.0)))
    if inter <= 0.0:
        return 0.0
    va = float(np.prod(np.maximum(ca.max(axis=0) - ca.min(axis=0), 1e-4)))
    vb = float(np.prod(np.maximum(cb.max(axis=0) - cb.min(axis=0), 1e-4)))
    return inter / max(va + vb - inter, 1e-6)


def _match_seed_to_existing(
    seed_box: dict[str, Any],
    seed_cat: str,
    existing_objects: dict[str, dict[str, Any]],
    claimed_ids: set[str],
) -> str | None:
    """Associate a newly detected/fused 3D seed box with an existing persistent entity_id."""
    best_id: str | None = None
    best_score = 0.0
    sc = str(seed_cat).lower().strip()
    c_new = np.asarray(seed_box["translation"], dtype=np.float64)
    s_new = np.asarray(seed_box["scale"], dtype=np.float64)
    diag_new = float(np.linalg.norm(s_new))

    for eid, old_obj in existing_objects.items():
        if eid in claimed_ids:
            continue
        old_box = old_obj.get("box") or old_obj
        if "translation" not in old_box or "scale" not in old_box:
            continue
        iou = _box_3d_iou_approx(seed_box, old_box)
        c_old = np.asarray(old_box["translation"], dtype=np.float64)
        dist = float(np.linalg.norm(c_new - c_old))
        diag_old = float(np.linalg.norm(np.asarray(old_box["scale"], dtype=np.float64)))
        norm_dist = dist / max(0.35, 0.5 * (diag_new + diag_old))

        old_cat = str(old_obj.get("category", "")).lower().strip()
        old_lab = str(old_obj.get("label", "")).lower().strip()
        cat_match = (sc == old_cat) or (sc in old_lab) or (old_cat and old_cat in sc)

        score = iou + (0.35 if cat_match else 0.0) - 0.30 * norm_dist
        if (iou >= 0.18 or (cat_match and norm_dist < 0.75)) and score > best_score:
            best_score = score
            best_id = eid
    return best_id


def _evidence_views_for_box(
    box: dict[str, Any],
    geometry: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Project a canonical box into all views and return normalized xyxy evidence_views."""
    h, w = geometry["depth"].shape[1:]
    corners = box_corners(box)
    out: list[dict[str, Any]] = []
    for f in range(len(geometry["depth"])):
        uv, z = project_points(corners, geometry["K"][f], geometry["c2w"][f])
        if not np.any(z > 0.05):
            continue
        pos = uv[z > 0.05]
        x0 = float(np.clip(pos[:, 0].min() / w, 0.0, 1.0))
        y0 = float(np.clip(pos[:, 1].min() / h, 0.0, 1.0))
        x1 = float(np.clip(pos[:, 0].max() / w, 0.0, 1.0))
        y1 = float(np.clip(pos[:, 1].max() / h, 0.0, 1.0))
        if (x1 - x0) > 0.015 and (y1 - y0) > 0.015:
            out.append({"frame": int(f), "bbox": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]})
    if not out:
        out.append({"frame": 0, "bbox": [0.25, 0.25, 0.75, 0.75]})
    return out[:6]


def _render_bev_data_url(seed_scene: dict[str, Any], geometry: dict[str, np.ndarray]) -> str | None:
    """Render top-down BEV evidence image into a base64 data URL for multimodal composition."""
    try:
        from .core.reconstruct.composition.compose import bev_image

        with tempfile.TemporaryDirectory(prefix="world_bev_") as tmp:
            p = Path(tmp) / "bev.png"
            bev_image(seed_scene, geometry, p)
            if p.is_file():
                im = np.asarray(Image.open(p).convert("RGB"))
                return encode_image_data_url(im, max_side=640)
    except Exception:
        pass
    return None


def _build_observed_bounds_context(geometry: dict[str, np.ndarray]) -> dict[str, Any]:
    pts = observed_points(geometry)
    if len(pts) < 16:
        cams = geometry["c2w"][:, :3, 3]
        lo = cams.min(axis=0) - np.array([3.0, 3.0, 0.1])
        hi = cams.max(axis=0) + np.array([3.0, 4.0, 2.8])
    else:
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        cams = geometry["c2w"][:, :3, 3]
        lo = np.minimum(lo, cams.min(axis=0) - np.array([0.8, 0.8, 0.0]))
        hi = np.maximum(hi, cams.max(axis=0) + np.array([0.8, 0.8, 0.6]))
    lo[2] = min(float(lo[2]), 0.0)
    hi[2] = max(float(hi[2]), 2.4)
    return {
        "full_scene_observed_surfaces": {
            "bounds_world_xyz": [
                [round(float(v), 3) for v in lo],
                [round(float(v), 3) for v in hi],
            ]
        }
    }


def _deterministic_scene_state(
    seed_scene: dict[str, Any],
    geometry: dict[str, np.ndarray],
    open_air: bool,
    config: PipelineConfig,
    existing_program: dict[str, Any] | None = None,
    existing_contract: dict[str, Any] | None = None,
    existing_understanding: dict[str, Any] | None = None,
    seed_id_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a guaranteed-valid scene state ``{program, contract, understanding, bindings}`` deterministically."""
    from .core.reconstruct.composition.compose import (
        initial_scene,
        measured_seeds,
        observed_extent_room,
        open_ground,
    )

    frame_count = len(geometry["depth"])
    context = _build_observed_bounds_context(geometry)
    scene_frame = seed_scene["scene_frame"]

    omissions: list[dict[str, Any]] = []
    if config.fix_measured_seeds:
        kept_scene, too_small = measured_seeds(seed_scene, geometry, keep_all=False)
        active_seeds = kept_scene.get("objects", [])
        if too_small:
            omissions.append(
                {
                    "source_ids": [str(o["id"]) for o in too_small],
                    "reason": "Below minimum view-share threshold",
                }
            )
    else:
        active_seeds = list(seed_scene.get("objects", []))

    objects_out: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    id_map = seed_id_map or {}
    default_room_id = "site" if open_air else "room_main"
    existing_rooms = deepcopy((existing_program or {}).get("rooms", []))
    target_room_id = str(existing_rooms[0]["id"]) if existing_rooms else default_room_id

    for idx, s_obj in enumerate(active_seeds):
        sid = str(s_obj["id"])
        oid = _slugify_id(id_map.get(sid) or f"{s_obj.get('category', 'obj')}_{idx + 1:02d}")
        while oid in used_ids:
            oid = _slugify_id(f"{oid}_{idx + 1}")
        used_ids.add(oid)
        box = {
            "translation": [float(v) for v in s_obj["translation"]],
            "rotation": [float(v) for v in s_obj["rotation"]],
            "scale": [max(0.05, float(v)) for v in s_obj["scale"]],
        }
        bot_z = box["translation"][2] - box["scale"][2] * 0.5
        support_target = f"floor:{target_room_id}" if abs(bot_z) < 0.25 else None
        objects_out.append(
            {
                "id": oid,
                "label": str(s_obj.get("label") or s_obj.get("category") or oid),
                "category": str(s_obj.get("category") or "object"),
                "source_ids": [sid],
                "extent_scope": "whole",
                "box": box,
                "orientation_mode": str(s_obj.get("orientation_mode") or "upright"),
                "parent_id": None,
                "evidence_views": _evidence_views_for_box(box, geometry),
                "support": {"target": support_target},
                "yaw_relation": None,
                "reason": "Measured 3D L1 proposal",
            }
        )

    # Retain persistent entities from prior frames not matched by current seeds
    if existing_program:
        for old_obj in existing_program.get("objects", []):
            oid = str(old_obj["id"])
            if oid in used_ids:
                continue
            used_ids.add(oid)
            kept = deepcopy(old_obj)
            kept["source_ids"] = [f"rgb_retained_{oid}"]
            kept.setdefault("extent_scope", "whole")
            kept.setdefault("parent_id", None)
            kept.setdefault("yaw_relation", None)
            if not kept.get("evidence_views"):
                kept["evidence_views"] = _evidence_views_for_box(kept["box"], geometry)
            objects_out.append(kept)

    understanding_init = (
        deepcopy(existing_understanding)
        if existing_understanding
        else {
            "scene_summary": "Incremental L1 scene reconstruction.",
            "spaces": [],
            "connections": [],
            "distinctions": [],
            "uncertainties": [],
            "geometry_queries": [],
        }
    )
    understanding_init.setdefault("scene_summary", "Incremental L1 scene reconstruction.")
    understanding_init.setdefault("spaces", [])
    understanding_init.setdefault("connections", [])
    understanding_init.setdefault("distinctions", [])
    understanding_init.setdefault("uncertainties", [])
    understanding_init.setdefault("geometry_queries", [])

    response: dict[str, Any] = {
        "program": {
            "schema_version": 1,
            "rooms": existing_rooms,
            "objects": objects_out,
            "structures": deepcopy((existing_program or {}).get("structures", [])),
            "omissions": omissions,
            "unresolved": [],
        },
        "door_bindings": [],
        "understanding": understanding_init,
        "spatial_contract": deepcopy(existing_contract)
        if existing_contract
        else {"boundaries": [], "passages": [], "apertures": []},
    }

    if not response["program"]["rooms"]:
        if open_air:
            open_ground(response, context, scene_frame, frame_count)
        else:
            observed_extent_room(
                response,
                context,
                scene_frame,
                frame_count,
                "room_main",
                "Observed Room",
                "Observed interior space",
                "Observed extent room with partial unknown frontiers.",
                tops=[o["box"]["translation"][2] + o["box"]["scale"][2] * 0.5 for o in objects_out],
            )
            if response["spatial_contract"].get("boundaries"):
                for b in response["spatial_contract"]["boundaries"]:
                    b["kind"] = "unknown"

    try:
        state = initial_scene(
            response, seed_scene, geometry, open_air, preserve_support=config.preserve_support
        )
    except Exception:
        if open_air:
            open_ground(response, context, scene_frame, frame_count)
        else:
            observed_extent_room(
                response,
                context,
                scene_frame,
                frame_count,
                "room_main",
                "Observed Room",
                "Observed interior space",
                "Fallback observed extent room.",
            )
        state = initial_scene(
            response, seed_scene, geometry, open_air, preserve_support=config.preserve_support
        )

    return state


class WorldPipeline:
    """Incremental 6-stage L1 3D proxy reconstruction pipeline landing in Three.js."""

    def __init__(
        self,
        llm_client: DeepSeekV4FlashClient,
        geo_engine: GeoEngine | None = None,
        seg_engine: SegEngine | None = None,
        box_engine: BoxEngine | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.llm = llm_client
        self.geo = geo_engine or GeoEngine()
        self.seg = seg_engine or SegEngine()
        self.box = box_engine or BoxEngine()
        self.config = config or PipelineConfig.l1_p1()

    def engines_ready(self) -> dict[str, bool]:
        return {
            "geo": self.geo.available(),
            "seg": self.seg.available(),
            "box": self.box.available(),
        }

    async def _stage1_plan(
        self,
        rgb: np.ndarray,
        user_prompt: str,
        existing_plan: dict[str, Any] | None,
        existing_entities: dict[str, ProxyEntity],
        model: str | None,
    ) -> tuple[dict[str, Any], str, int]:
        """Stage 1: Multimodal L1 scene planning (categories, environment, floor probes; no parts)."""
        cfg = self.config
        if not self.llm.is_configured(model):
            return _fallback_plan(rgb, existing_plan, max_categories=cfg.plan_max_categories), "", 0

        plan_rules = _load_prompt("plan.md")
        existing_summary = ""
        if existing_entities:
            roster = [
                {
                    "entity_id": eid,
                    "label": e.label,
                    "semantic": e.semantic,
                    "confidence_tier": e.confidence_tier,
                }
                for eid, e in existing_entities.items()
            ]
            existing_summary = (
                "\nEXISTING PERSISTENT WORLD ENTITIES (preserve entity_id when visible):\n"
                + json.dumps(roster, ensure_ascii=False)
            )

        cat_guidance = (
            f"5-{cfg.plan_max_categories} primary visible physical object types "
            "(main furniture, appliances, large structures; ignore small clutter/decorations, no floor/wall/ceiling)"
            if cfg.disable_parts
            else "10-20 visible object types, no floor/wall/ceiling"
        )
        sys_prompt = (
            "You are Stage 1 (Scene Plan) of an incremental L1 3D proxy world builder.\n"
            "Return ONLY one valid JSON object matching this schema:\n"
            "{\n"
            '  "environment": "indoor" | "outdoor" | "mixed",\n'
            '  "scene_style": "short style phrase",\n'
            '  "world_narrative": "one sentence summary",\n'
            f'  "categories": ["{cat_guidance}"],\n'
            '  "floor_pixels": [{"frame": 0, "uv": [u_0_to_1, v_0_to_1]}, ... 5-8 spread points clearly on the floor/ground],\n'
            '  "level_surface": null | "ceiling" | "top" | "wall",\n'
            '  "level_pixels": [],\n'
            '  "requested_instances": []\n'
            "}\n"
            "Focus strictly on whole primary bodies (L1 blockout). Do NOT invent sub-parts or occluded legs.\n"
            + (f"\nPLAN GUIDELINES:\n{plan_rules[:1800]}\n" if plan_rules else "")
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Analyze this photo for L1 3D proxy planning. User note: {user_prompt or 'none'}."
                    f"{existing_summary}"
                ),
            },
            {"type": "image_url", "image_url": {"url": encode_image_data_url(rgb, max_side=768)}},
        ]

        try:
            reply = await self.llm.chat(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_content}],
                temperature=0.1,
                max_tokens=2048,
                model=model,
            )
            raw = _extract_json_object(reply.content)
            fb = _fallback_plan(rgb, existing_plan, max_categories=cfg.plan_max_categories)
            env = str(raw.get("environment") or fb["environment"]).lower()
            if env not in ("indoor", "outdoor", "mixed"):
                env = fb["environment"]
            cats_raw = [str(c).strip() for c in (raw.get("categories") or []) if str(c).strip()]
            cats = list(
                dict.fromkeys(
                    [
                        *(existing_plan or {}).get("categories", []),
                        *[c for c in cats_raw if c.lower() not in STRUCTURE_CATEGORIES],
                    ]
                )
            )
            if not cats:
                cats = fb["categories"]
            floor_pixels = []
            for p in raw.get("floor_pixels") or []:
                if isinstance(p, dict) and isinstance(p.get("uv"), (list, tuple)) and len(p["uv"]) == 2:
                    u, v = float(p["uv"][0]), float(p["uv"][1])
                    if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                        floor_pixels.append({"frame": 0, "uv": [u, v]})
            if len(floor_pixels) < 3:
                floor_pixels = fb["floor_pixels"]
            plan = {
                "environment": env,
                "scene_style": str(raw.get("scene_style") or fb["scene_style"]),
                "world_narrative": str(raw.get("world_narrative") or fb["world_narrative"]),
                "categories": cats[: max(cfg.plan_max_categories, len((existing_plan or {}).get("categories", [])))],
                "floor_pixels": floor_pixels,
                "level_surface": raw.get("level_surface"),
                "level_pixels": raw.get("level_pixels") or [],
                "requested_instances": [] if cfg.disable_parts else (raw.get("requested_instances") or []),
            }
            return plan, (reply.reasoning_content or ""), 1
        except Exception as exc:
            print(f"[WorldPipeline] Plan LLM fallback: {exc}", flush=True)
            return _fallback_plan(rgb, existing_plan, max_categories=cfg.plan_max_categories), f"plan_fallback: {exc}", 1

    async def _stage4_compose(
        self,
        rgb: np.ndarray,
        seed_scene: dict[str, Any],
        geometry: dict[str, np.ndarray],
        open_air: bool,
        plan: dict[str, Any],
        existing_program: dict[str, Any] | None,
        existing_contract: dict[str, Any] | None,
        existing_understanding: dict[str, Any] | None,
        seed_id_map: dict[str, str],
        model: str | None,
    ) -> tuple[dict[str, Any], str, int, str]:
        """Stage 4: Multimodal scene program composition with 1-shot repair & deterministic fallback."""
        from .core.reconstruct.composition.compose import (
            OPEN_AIR_HELP,
            PROXY_HELP,
            SCHEMA_HELP,
            initial_scene,
            measured_seeds,
            repair_response,
            seed_record,
        )

        cfg = self.config
        baseline = _deterministic_scene_state(
            seed_scene,
            geometry,
            open_air=open_air,
            config=cfg,
            existing_program=existing_program,
            existing_contract=existing_contract,
            existing_understanding=existing_understanding,
            seed_id_map=seed_id_map,
        )
        if not self.llm.is_configured(model):
            return baseline, "", 0, "deterministic"

        bev_url = await asyncio.to_thread(_render_bev_data_url, seed_scene, geometry)
        dropped_small_ids: list[str] = []
        try:
            if cfg.fix_measured_seeds:
                m_seed_scene, too_small = await asyncio.to_thread(
                    measured_seeds, seed_scene, geometry, False
                )
                dropped_small_ids = [str(o["id"]) for o in too_small]
                seed_rows = [
                    seed_record(o) for o in m_seed_scene.get("objects", [])[: cfg.max_compose_seeds]
                ]
            else:
                # Reproduces legacy raw_baseline bug for Group A ablation
                m_seeds = await asyncio.to_thread(measured_seeds, seed_scene, geometry, True)
                seed_rows = [seed_record(o) for o in m_seeds[: cfg.max_compose_seeds]]  # type: ignore[index]
        except Exception:
            seed_rows = [
                {
                    "id": o["id"],
                    "category": o.get("category", "object"),
                    "box": {k: o[k] for k in ("translation", "rotation", "scale")},
                }
                for o in seed_scene.get("objects", [])[: cfg.max_compose_seeds]
            ]

        bounds_ctx = _build_observed_bounds_context(geometry)
        cam_positions = [[round(float(x), 3) for x in c[:3, 3]] for c in geometry["c2w"]]
        frame_count = len(geometry["depth"])

        sys_prompt = (
            "You are Stage 4 (Scene Composition) of an incremental L1 3D proxy world builder.\n"
            + SCHEMA_HELP
            + "\n"
            + PROXY_HELP
            + ("\n" + OPEN_AIR_HELP if open_air else "")
            + "\nReturn ONLY one JSON object with keys: "
            '{"program": {"rooms": [...], "objects": [...], "structures": [...], "omissions": [...]}, '
            '"spatial_contract": {"boundaries": [...], "passages": [...], "apertures": [...]}, '
            '"understanding": {"spaces": [...], "connections": [...]}, '
            '"door_bindings": []}.\n'
            "CRITICAL RULES:\n"
            "1. Account for EVERY seed id in seed_candidates either in objects/structures source_ids OR in omissions.\n"
            "2. Preserve existing persistent object IDs from existing_program whenever the same physical object is present.\n"
            "3. For single-view / partial-view indoor rooms, mark unobserved behind-camera or occluded frontier edges as kind='unknown' (coverage='partial'); ONLY mark clearly observed walls as kind='solid'.\n"
            "4. Keep coordinates in canonical Z-up (floor z=0). Every object must cite valid frame indices in 0..N-1.\n"
            "5. Produce clean L1 single-body OBBs only; do NOT split one piece of furniture into sub-parts.\n"
        )

        payload_info: dict[str, Any] = {
            "frame_count": frame_count,
            "open_air": open_air,
            "camera_positions_zup": cam_positions,
            "observed_bounds_world_xyz": bounds_ctx["full_scene_observed_surfaces"]["bounds_world_xyz"],
            "seed_id_hints": seed_id_map,
            "seed_candidates": seed_rows,
        }
        if existing_program:
            payload_info["existing_rooms"] = existing_program.get("rooms", [])
            payload_info["existing_objects_summary"] = [
                {"id": o["id"], "label": o.get("label"), "category": o.get("category"), "box": o.get("box")}
                for o in existing_program.get("objects", [])
            ]

        user_blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Compose the L1 scene program from the photo, top-down BEV map, and measured 3D seeds:\n"
                    + json.dumps(payload_info, ensure_ascii=False)
                ),
            },
            {"type": "image_url", "image_url": {"url": encode_image_data_url(rgb, max_side=640)}},
        ]
        if bev_url:
            user_blocks.append({"type": "image_url", "image_url": {"url": bev_url}})

        calls = 0
        reasoning = ""
        try:
            reply = await self.llm.chat(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_blocks}],
                temperature=0.1,
                max_tokens=6144,
                model=model,
            )
            calls += 1
            reasoning = reply.reasoning_content or ""
            resp = _extract_json_object(reply.content)
            resp.setdefault("door_bindings", [])
            und = resp.setdefault("understanding", {})
            und.setdefault("scene_summary", plan.get("world_narrative") or "Composed L1 scene")
            und.setdefault("spaces", [])
            und.setdefault("connections", [])
            und.setdefault("distinctions", [])
            und.setdefault("uncertainties", [])
            und.setdefault("geometry_queries", [])
            sc = resp.setdefault("spatial_contract", {})
            sc.setdefault("boundaries", [])
            sc.setdefault("passages", [])
            sc.setdefault("apertures", [])
            if "program" not in resp:
                raise ValueError("Missing top-level 'program' key")
            prog = resp["program"]
            prog["schema_version"] = 1
            prog.setdefault("structures", [])
            prog.setdefault("omissions", [])
            prog.setdefault("unresolved", [])
            prog.setdefault("rooms", [])
            prog.setdefault("objects", [])
            for obj in prog["objects"]:
                obj.setdefault("extent_scope", "whole")
                obj.setdefault("orientation_mode", "upright")
                obj.setdefault("parent_id", None)
                obj.setdefault("yaw_relation", None)
                obj.setdefault("support", {"target": None})
                obj.setdefault("reason", "Composed L1 object")
                if not obj.get("evidence_views") and obj.get("box"):
                    obj["evidence_views"] = _evidence_views_for_box(obj["box"], geometry)

            seed_ids = {str(o["id"]) for o in seed_scene.get("objects", [])}
            used_sids = {
                str(sid)
                for o in resp["program"]["objects"] + resp["program"]["structures"] + resp["program"]["omissions"]
                for sid in (o.get("source_ids") or [])
            }
            small_left = sorted(set(dropped_small_ids) - used_sids)
            if small_left:
                resp["program"]["omissions"].append(
                    {"source_ids": small_left, "reason": "Below minimum view-share threshold"}
                )
                used_sids.update(small_left)
            leftover = sorted(seed_ids - used_sids)
            if leftover:
                resp["program"]["omissions"].append(
                    {"source_ids": leftover, "reason": "Merged or omitted by composer"}
                )

            try:
                state = initial_scene(
                    resp, seed_scene, geometry, open_air, preserve_support=cfg.preserve_support
                )
                return state, reasoning, calls, "llm"
            except Exception as err1:
                repair_prompt = (
                    f"Your scene composition failed validation:\n{err1}\n\n"
                    "Return ONLY a JSON repair object: "
                    '{"edits": [{"path": "/program/...", "value_json": "..."}], "reason": "..."}'
                )
                rep_reply = await self.llm.chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_blocks},
                        {"role": "assistant", "content": json.dumps(resp, ensure_ascii=False)},
                        {"role": "user", "content": repair_prompt},
                    ],
                    temperature=0.05,
                    max_tokens=1600,
                    model=model,
                )
                calls += 1
                rep_obj = _extract_json_object(rep_reply.content)
                fixed_resp = repair_response(resp, rep_obj)
                state = initial_scene(
                    fixed_resp, seed_scene, geometry, open_air, preserve_support=cfg.preserve_support
                )
                return state, reasoning, calls, "llm_repaired"
        except Exception as exc:
            print(f"[WorldPipeline] Composition fallback to deterministic state: {exc}", flush=True)
            return baseline, f"{reasoning}\n[compose_fallback]: {exc}".strip(), calls, "deterministic"

    def _stage5_refine(
        self,
        state: dict[str, Any],
        seed_scene: dict[str, Any],
        geometry: dict[str, np.ndarray],
        masks: dict[str, Any] | None,
        mask_rows: dict[str, list[int]],
        open_air: bool,
        scene_axes: list[float] | tuple[float, ...] = (),
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Stage 5: Zero-token deterministic geometry refinement, contour fit, support graph, and SAT diagnostics."""
        from .core.reconstruct.composition.collision import wall_penetrations
        from .core.reconstruct.composition.compose import drop_unseen_surfaces
        from .core.reconstruct.composition.evidence import depth_check
        from .core.reconstruct.composition.program import compile_program
        from .core.reconstruct.composition.spaces import check_layout
        from .core.reconstruct.composition.structure import fit_to_depth
        from .core.reconstruct.refinement.alignment import carve_objects, score_objects, triage
        from .core.reconstruct.refinement.fit_contour import fit_contours
        from .core.reconstruct.refinement.fit_points import fit_objects
        from .core.reconstruct.refinement.review import diagnostics as review_diagnostics

        cfg = self.config
        scene_frame = seed_scene["scene_frame"]
        units = seed_scene.get("units", "metres")
        scene_id = seed_scene.get("scene_id", "world")
        up = np.asarray(scene_frame.get("up", [0.0, 0.0, 1.0]), dtype=np.float64)

        diag: dict[str, Any] = {
            "structure_fit": None,
            "carving": None,
            "carved_count": 0,
            "point_fit": None,
            "contour_fit": None,
            "contour_accepted": 0,
            "support_graph": None,
            "scores": {},
            "triage": [],
            "wall_penetrations": [],
            "object_overlaps": [],
            "layout_issues": [],
            "depth_check": None,
        }

        # 5.1 Fit enclosing walls, floors, ceilings, passages, and structures to depth
        try:
            state, struct_rep = fit_to_depth(state, geometry, scene_frame)
            diag["structure_fit"] = struct_rep
        except Exception as exc:
            diag["structure_fit"] = {"error": str(exc)}

        scene = compile_program(state["program"], scene_frame, units, scene_id)

        # 5.2 Multi-view 8^3 free-space carving
        try:
            carved_state, carve_rep = carve_objects(state, scene, geometry, up, open_air=open_air)
            carved_items = carve_rep.get("objects") if cfg.fix_carve_key else carve_rep.get("carved")
            if carved_items:
                state = carved_state
                scene = compile_program(state["program"], scene_frame, units, scene_id)
                diag["carved_count"] = len(carved_items)
            diag["carving"] = carve_rep
        except Exception as exc:
            diag["carving"] = {"error": str(exc)}

        # Helper to compute mask rows per compiled object
        def _obj_mask_rows() -> dict[str, list[int]]:
            mapping: dict[str, list[int]] = {}
            for prog_obj in state["program"].get("objects", []):
                rows = [r for sid in prog_obj.get("source_ids", []) for r in mask_rows.get(sid, [])]
                if rows:
                    mapping[prog_obj["id"]] = rows
            return mapping

        # 5.3 Occlusion-aware mask + 3D point-inside scoring + automatic point-cloud refit
        if masks is not None and len(masks.get("frames", [])) > 0:
            try:
                obj_mask_rows = _obj_mask_rows()
                compiled_objs = [o for o in scene["objects"] if o["id"] in obj_mask_rows]
                scores = score_objects(
                    compiled_objs,
                    obj_mask_rows,
                    masks,
                    geometry,
                    points=cfg.enable_points_scoring,
                )
                tri = triage(scores)
                diag["scores"] = scores
                diag["triage"] = tri

                failing = (
                    [item["object_id"] for item in tri if isinstance(item, dict) and item.get("object_id")]
                    if isinstance(tri, list)
                    else list((tri or {}).get("fail") or [])
                )
                if failing:
                    fitted_state, fit_rep = fit_objects(
                        state,
                        scene,
                        mask_rows,
                        masks,
                        geometry,
                        failing,
                        mode="tight",
                        scene_axes=scene_axes if cfg.enable_global_axis else (),
                        strong_snap_deg=cfg.axis_snap_deg,
                        soft_snap_deg=cfg.axis_soft_snap_deg,
                    )
                    if fit_rep.get("accepted"):
                        state = fitted_state
                        scene = compile_program(state["program"], scene_frame, units, scene_id)
                        compiled_objs = [o for o in scene["objects"] if o["id"] in obj_mask_rows]
                        diag["scores"] = score_objects(
                            compiled_objs,
                            obj_mask_rows,
                            masks,
                            geometry,
                            points=cfg.enable_points_scoring,
                        )
                        diag["triage"] = triage(diag["scores"])
                    diag["point_fit"] = fit_rep
            except Exception as exc:
                diag["point_fit"] = {"error": str(exc)}

        # 5.4 P1: Physical Support Graph & occluded-base grounding FIRST so boxes sit at true Z/height
        if cfg.enable_support_graph:
            try:
                s_state, s_rep = solve_support_graph(
                    state,
                    extend_occluded_base=cfg.extend_occluded_base,
                )
                state = s_state
                scene = compile_program(state["program"], scene_frame, units, scene_id)
                diag["support_graph"] = s_rep
                if masks is not None and len(masks.get("frames", [])) > 0:
                    obj_mask_rows = _obj_mask_rows()
                    compiled_objs = [o for o in scene["objects"] if o["id"] in obj_mask_rows]
                    diag["scores"] = score_objects(
                        compiled_objs,
                        obj_mask_rows,
                        masks,
                        geometry,
                        points=cfg.enable_points_scoring,
                    )
                    diag["triage"] = triage(diag["scores"])
            except Exception as exc:
                diag["support_graph"] = {"error": str(exc)}

        # 5.5 P1: 0-token 2D mask + 3D depth horizontal contour alignment (preserves grounded Z/support)
        if cfg.enable_contour_fit and masks is not None and len(masks.get("frames", [])) > 0:
            try:
                c_state, c_rep = fit_contours(
                    state,
                    scene,
                    mask_rows,
                    masks,
                    geometry,
                    scores=diag.get("scores"),
                    scene_axes=scene_axes if cfg.enable_global_axis else (),
                )
                diag["contour_fit"] = c_rep
                diag["contour_accepted"] = int(c_rep.get("accepted_count", 0))
                if c_rep.get("accepted"):
                    state = c_state
                    scene = compile_program(state["program"], scene_frame, units, scene_id)
                    obj_mask_rows = _obj_mask_rows()
                    compiled_objs = [o for o in scene["objects"] if o["id"] in obj_mask_rows]
                    diag["scores"] = score_objects(
                        compiled_objs,
                        obj_mask_rows,
                        masks,
                        geometry,
                        points=cfg.enable_points_scoring,
                    )
                    diag["triage"] = triage(diag["scores"])
            except Exception as exc:
                diag["contour_fit"] = {"error": str(exc)}

        # 5.6 Drop unseen working surfaces & compute SAT collision/overlap diagnostics
        try:
            drop_unseen_surfaces(scene)
        except Exception:
            pass
        try:
            rev = review_diagnostics(scene, geometry)
            wall_rep = rev.get("walls")
            diag["wall_penetration_report"] = wall_rep
            diag["wall_penetrations"] = (
                list(wall_rep.get("violations") or []) if isinstance(wall_rep, dict) else list(wall_rep or [])
            )
            diag["object_overlaps"] = rev.get("object_overlaps") or []
            diag["depth_check"] = rev.get("depth_diagnostic")
        except Exception:
            try:
                wall_rep = wall_penetrations(scene)
                diag["wall_penetration_report"] = wall_rep
                diag["wall_penetrations"] = (
                    list(wall_rep.get("violations") or []) if isinstance(wall_rep, dict) else list(wall_rep or [])
                )
            except Exception:
                pass
            try:
                diag["depth_check"] = depth_check(scene, geometry)
            except Exception:
                pass
        try:
            diag["layout_issues"] = check_layout(scene, state["contract"], geometry)
        except Exception:
            pass

        return state, scene, diag

    def _lift_and_fuse_proposals(
        self,
        raw_masks: dict[str, Any] | None,
        detector_boxes: list[dict[str, Any]],
        geometry: dict[str, np.ndarray],
        scene_frame: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, list[int]], dict[str, Any], dict[str, Any]]:
        """Filter raw masks, estimate global scene axis, lift to 3D OBBs with yaw snap, and fuse."""
        cfg = self.config
        filter_stats: dict[str, Any] = {}
        if cfg.filter_masks and raw_masks is not None and len(raw_masks.get("frames", [])) > 0:
            active_masks, filter_stats = filter_mask_records(
                raw_masks,
                min_score=cfg.mask_min_score,
                min_area_ratio=cfg.mask_min_area_ratio,
                min_pixels=cfg.mask_min_pixels,
                max_per_category=cfg.mask_max_per_category,
                nms_iou=cfg.mask_nms_iou,
            )
        else:
            active_masks = raw_masks

        # P1: Resolve Global Scene Axis (locked from Photo 1 or estimated from depth/walls + detector boxes)
        axis_info: dict[str, Any] = {
            "enabled": bool(cfg.enable_global_axis),
            "yaw_rad": 0.0,
            "yaw_deg": 0.0,
            "axes_rad": [],
            "confidence": 0.0,
            "source": "disabled",
        }
        scene_axes: list[float] = []
        if cfg.enable_global_axis:
            if (
                scene_frame.get("axis_aligned_frame")
                and float(scene_frame.get("axis_confidence", 0.0)) >= cfg.axis_min_confidence
            ):
                dom_yaw = float(scene_frame.get("dominant_yaw_rad", 0.0))
                scene_axes = [dom_yaw, dom_yaw + math.pi / 2.0]
                axis_info = {
                    "enabled": True,
                    "yaw_rad": dom_yaw,
                    "yaw_deg": round(math.degrees(dom_yaw), 3),
                    "axes_rad": scene_axes,
                    "confidence": float(scene_frame.get("axis_confidence", 0.0)),
                    "source": "locked_canonical_frame",
                }
            else:
                est = estimate_scene_axis(geometry, masks=active_masks, boxes=detector_boxes)
                axis_info = {"enabled": True, **est}
                if float(est.get("confidence", 0.0)) >= cfg.axis_min_confidence:
                    scene_axes = list(est["axes_rad"])
                    scene_frame["dominant_yaw_rad"] = float(est["yaw_rad"])
                    scene_frame["axis_confidence"] = float(est["confidence"])

        mask_boxes: list[dict[str, Any]] = []
        lifted_rows_list: list[list[int]] = []
        if active_masks is not None and len(active_masks.get("frames", [])) > 0:
            try:
                non_struct = ~active_masks["structural"][active_masks["label_ids"]]
                if np.any(non_struct):
                    idx_keep = np.flatnonzero(non_struct)
                    unpacked = unpack_masks(active_masks["masks"][idx_keep], tuple(active_masks["shape"]))
                    raw_lifted, raw_groups = propose(
                        active_masks["frames"][idx_keep],
                        active_masks["label_ids"][idx_keep],
                        active_masks["scores"][idx_keep],
                        unpacked,
                        [str(x) for x in active_masks["labels"]],
                        geometry,
                        min_views=cfg.min_views,
                        visibility_aware=cfg.visibility_aware_min_views,
                        scene_axes=scene_axes,
                        strong_snap_deg=cfg.axis_snap_deg,
                        soft_snap_deg=cfg.axis_soft_snap_deg,
                    )
                    mask_boxes = raw_lifted
                    lifted_rows_list = [[int(idx_keep[r]) for r in grp] for grp in raw_groups]
            except Exception as exc:
                print(f"[WorldPipeline] Mask lifting warning: {exc}", flush=True)

        # Ensure detector boxes carry covisible_views and receive soft yaw snap when enabled
        det_enriched: list[dict[str, Any]] = []
        snapped_det = 0
        for db in detector_boxes:
            item = dict(db)
            if scene_axes:
                item, did_snap = snap_box_to_axes(
                    item,
                    str(item.get("category") or ""),
                    scene_axes,
                    strong_deg=cfg.axis_snap_deg,
                    soft_deg=cfg.axis_soft_snap_deg,
                )
                if did_snap:
                    snapped_det += 1
            views = list(item.get("views") or [])
            if "covisible_views" not in item:
                item["covisible_views"] = compute_covisible_views(item, geometry, views)
            item.setdefault("supporting_views", max(len(views), 1))
            det_enriched.append(item)
        axis_info["snapped_detector_boxes"] = snapped_det

        try:
            fused_boxes, fused_mask_rows = merge_boxes(det_enriched, mask_boxes, lifted_rows_list)
        except Exception:
            fused_boxes = det_enriched or mask_boxes
            fused_mask_rows = {o["id"]: grp for o, grp in zip(mask_boxes, lifted_rows_list)}

        return active_masks, fused_boxes, fused_mask_rows, filter_stats, axis_info

    async def run_from_perception(
        self,
        proxy: WorldProxyState,
        *,
        rgbs_all: list[np.ndarray],
        geometry: dict[str, np.ndarray],
        scene_frame: dict[str, Any],
        floor_y: float,
        plan: dict[str, Any],
        raw_masks: dict[str, Any] | None,
        detector_boxes: list[dict[str, Any]],
        user_prompt: str = "",
        supplement: bool = False,
        model: str | None = None,
        pose_mode: str = "cached",
        sim3_info: dict[str, Any] | None = None,
        is_same_view: bool = False,
        plan_reasoning: str = "",
        plan_calls: int = 0,
        geo_ms: float = 0.0,
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Run Stages 3 (filter/lift/fuse) -> 4 -> 5 -> 6 from frozen or live perception tensors."""
        t_start = time.perf_counter()
        cfg = self.config
        base_version = proxy.version
        active_model = self.llm.resolve_model(model)
        old_log = list((proxy.harness_report or {}).get("observation_log", [])) if supplement else []
        prior_frames = list(proxy.observation_frames) if supplement else []
        previous_entities = dict(proxy.entities) if supplement else {}
        existing_prog = deepcopy(proxy.scene_program) if supplement else None
        existing_contract = deepcopy(proxy.scene_contract) if supplement else None
        existing_understanding = deepcopy(proxy.scene_understanding) if supplement else None
        open_air = plan.get("environment") == "outdoor"
        rgb_latest = np.asarray(rgbs_all[-1], dtype=np.uint8)
        new_frame_idx = len(rgbs_all) - 1
        h_geo, w_geo = geometry["depth"].shape[1:]

        async def emit(stage: str, msg: str, extra: dict[str, Any] | None = None) -> None:
            if progress_cb is not None:
                await progress_cb(stage, msg, extra)

        # ---- STAGE 3B: FILTER + GLOBAL AXIS + LIFT + FUSE ----
        t_lift0 = time.perf_counter()
        scene_frame = deepcopy(scene_frame)
        active_masks, fused_boxes, fused_mask_rows, filter_stats, axis_info = await asyncio.to_thread(
            self._lift_and_fuse_proposals, raw_masks, detector_boxes, geometry, scene_frame
        )
        scene_axes = list(axis_info.get("axes_rad") or [])
        prop_ms = round((time.perf_counter() - t_lift0) * 1000.0, 1)

        seed_scene: dict[str, Any] = {
            "scene_id": proxy.world_id if supplement else f"world_{proxy.version + 1}",
            "units": "metres",
            "scene_frame": scene_frame,
            "objects": fused_boxes,
        }
        seed_by_id = {str(o["id"]): o for o in fused_boxes}

        # ---- STAGE 4: INCREMENTAL ASSOCIATION + SCENE COMPOSITION ----
        await emit("compose", f"4/6 · 增量实体对齐与 L1 场景程序组合（{len(fused_boxes)} 个 3D 提议）…")
        seed_id_map: dict[str, str] = {}
        existing_prog_objs = {str(o["id"]): o for o in (existing_prog or {}).get("objects", [])}
        claimed_ids: set[str] = set()
        for s_obj in fused_boxes:
            matched_eid = _match_seed_to_existing(s_obj, str(s_obj.get("category", "")), existing_prog_objs, claimed_ids)
            if matched_eid:
                seed_id_map[str(s_obj["id"])] = matched_eid
                claimed_ids.add(matched_eid)

        state, compose_reasoning, compose_calls, compose_source = await self._stage4_compose(
            rgb_latest,
            seed_scene=seed_scene,
            geometry=geometry,
            open_air=open_air,
            plan=plan,
            existing_program=existing_prog,
            existing_contract=existing_contract,
            existing_understanding=existing_understanding,
            seed_id_map=seed_id_map,
            model=active_model,
        )

        # ---- STAGE 5: DETERMINISTIC REFINEMENT ----
        await emit("refine", "5/6 · 确定性几何精修（雕刻 · 轮廓对齐 · 支撑图接地）…")
        t_ref0 = time.perf_counter()
        state, scene_graph, diagnostics = await asyncio.to_thread(
            self._stage5_refine,
            state,
            seed_scene,
            geometry,
            active_masks,
            fused_mask_rows,
            open_air,
            scene_axes,
        )
        diagnostics["scene_axis"] = axis_info
        refine_ms = round((time.perf_counter() - t_ref0) * 1000.0, 1)

        # ---- STAGE 6: COMPILE L1 ENTITIES TO THREE.JS ----
        await emit("compile", "6/6 · 编译 Three.js L1 场景骨架、点云与碰撞安全相机轨迹…")
        compiled = await asyncio.to_thread(compile_scene_for_three, scene_graph, floor_y=floor_y)
        pc_xyz, pc_rgb = await asyncio.to_thread(build_viewer_pointcloud, rgbs_all, geometry, floor_y=floor_y)

        cam0_three = world_c2w_to_three_camera(
            geometry["c2w"][0], K=geometry["K"][0], image_size=(w_geo, h_geo), floor_y=floor_y
        )
        cur_cam_three = world_c2w_to_three_camera(
            geometry["c2w"][-1], K=geometry["K"][-1], image_size=(w_geo, h_geo), floor_y=floor_y
        )

        candidate = WorldProxyState()
        candidate.reset_from_pointcloud(
            xyz=pc_xyz,
            rgb=pc_rgb,
            prompt=user_prompt or plan.get("world_narrative", ""),
            fov_deg=cam0_three["fov"],
            compositional=True,
            bg_mesh=compiled["bg_mesh"],
            source_rgb=rgb_latest,
            world_id=proxy.world_id if supplement else None,
        )
        candidate.floor_y = float(floor_y)
        candidate.camera_pitch_deg = float(cam0_three["pitch_deg"])
        candidate.default_camera = {
            "position": cam0_three["position"],
            "quaternion": cam0_three["quaternion"],
            "pitch_deg": cam0_three["pitch_deg"],
            "fov": cam0_three["fov"],
        }
        candidate.bg_edges_f32_b64 = compiled["bg_edges_f32_b64"]
        candidate.bg_num_edges = compiled["bg_num_edges"]
        candidate.collision_walls = compiled["collision_walls"]
        candidate.floor_polygons_xz = compiled["floor_polygons_xz"]

        env_type = "outdoor_open" if open_air else "indoor_room"
        candidate.room_shell_spec = {
            "environment_type": env_type,
            "yaw_deg": 0.0,
            "camera_pitch_deg": cam0_three["pitch_deg"],
            "bounds_min": compiled["bounds_min"],
            "bounds_max": compiled["bounds_max"],
            "openings": [],
            "rooms": len(state["program"].get("rooms", [])),
            "collision_walls": compiled["collision_walls"],
            "floor_polygons_xz": compiled["floor_polygons_xz"],
        }

        prog_by_id = {str(o["id"]): o for o in state["program"].get("objects", [])}
        compiled_by_id = {str(o["id"]): o for o in scene_graph.get("objects", [])}
        scores_map = diagnostics.get("scores") or {}
        wall_pen_ids = {
            str(p.get("object_id"))
            for p in (diagnostics.get("wall_penetrations") or [])
            if isinstance(p, dict) and p.get("object_id")
        }

        seen_in_latest: set[str] = set()
        revised_ids: list[str] = []
        unchanged_ids: list[str] = []

        for sem_idx, (oid, em) in enumerate(compiled["entity_meshes"].items(), start=1):
            p_obj = prog_by_id.get(oid, {})
            c_obj = compiled_by_id.get(oid, {})
            pose = em["pose"]
            prev_ent = previous_entities.get(oid) if supplement else None

            ev_views = p_obj.get("evidence_views") or []
            seen_now = any(int(v.get("frame", -1)) == new_frame_idx for v in ev_views) or (not supplement)
            if seen_now:
                seen_in_latest.add(oid)

            sup_raw = (p_obj.get("support") or {}).get("target")
            if not sup_raw or str(sup_raw).startswith("floor:"):
                sup_label = "floor"
            else:
                sup_label = str(sup_raw)

            # Aggregate supporting/covisible view counts and source type across source_ids
            src_ids = [str(s) for s in (p_obj.get("source_ids") or [])]
            matched_seeds = [seed_by_id[s] for s in src_ids if s in seed_by_id]
            view_set: set[int] = set()
            covis_set: set[int] = set()
            src_kinds: set[str] = set()
            for ms in matched_seeds:
                view_set.update(int(v) for v in (ms.get("views") or []))
                covis_set.update(int(v) for v in (ms.get("covisible_views") or []))
                src_kinds.add(str(ms.get("source") or "masks"))

            score_info = scores_map.get(oid)
            if score_info and score_info.get("frames"):
                view_set.update(int(f) for f in score_info["frames"])

            is_retained_only = bool(src_ids) and all(s.startswith("rgb_retained_") for s in src_ids)
            is_inferred_only = (not matched_seeds) and (not is_retained_only) and (score_info is None or (score_info.get("views") or 0) == 0)

            if is_retained_only and prev_ent is not None:
                sup_views = int(prev_ent.supporting_views)
                covis_views = max(int(prev_ent.covisible_views), sup_views)
                source_type = prev_ent.source_type
                tier = prev_ent.confidence_tier
            else:
                sup_views = max(
                    len(view_set),
                    max((int(ms.get("supporting_views", 0)) for ms in matched_seeds), default=0),
                )
                covis_views = max(len(covis_set), sup_views)
                if not matched_seeds:
                    source_type = "inferred"
                elif "fused" in src_kinds or ("detector" in src_kinds and "masks" in src_kinds):
                    source_type = "fused"
                elif "detector" in src_kinds:
                    source_type = "detector"
                else:
                    source_type = "masks"
                tier = classify_confidence_tier(
                    supporting_views=sup_views,
                    score_info=score_info,
                    has_wall_penetration=(oid in wall_pen_ids),
                    is_inferred_only=is_inferred_only,
                    strict=cfg.strict_confidence_tiers,
                )

            bbox_norm: list[int] | None = None
            for ev in reversed(ev_views):
                if ev.get("bbox") and len(ev["bbox"]) == 4:
                    bbox_norm = [int(round(float(c) * 1000.0)) for c in ev["bbox"]]
                    break

            world_box = (
                {k: c_obj[k] for k in ("translation", "rotation", "scale")}
                if all(k in c_obj for k in ("translation", "rotation", "scale"))
                else p_obj.get("box")
            )
            ent_desc = {
                "entity_id": oid,
                "label": em["label"],
                "semantic": em["category"],
                "center": pose["center"],
                "size": pose["size"],
                "yaw_deg": pose["yaw_deg"],
                "color": em["color"],
                "supported_by": sup_label,
                "confidence_tier": tier,
                "supporting_views": sup_views,
                "covisible_views": covis_views,
                "evidence_views": ev_views,
                "world_box": world_box,
            }
            ent = ProxyEntity(
                entity_id=oid,
                label=em["label"],
                semantic=em["category"],
                proxy_role="l1_blockout",
                shape_type="box",
                center=pose["center"],
                size=pose["size"],
                scale=[1.0, 1.0, 1.0],
                yaw_deg=pose["yaw_deg"],
                color=em["color"],
                supported_by=sup_label,
                behavior=dict(prev_ent.behavior) if prev_ent else {"type": "none"},
                visible=bool(prev_ent.visible) if prev_ent else True,
                semantic_id=sem_idx,
                bbox_norm=bbox_norm or (prev_ent.bbox_norm if prev_ent else None),
                mesh_method="l1_proxy",
                confidence_tier=tier,
                supporting_views=sup_views,
                covisible_views=covis_views,
                source_type=source_type,
                zone="zone_0_measured" if seen_now else "zone_1_adjacent",
                is_movable=True,
                evidence_refs=(list(prev_ent.evidence_refs) if prev_ent else [])
                + ([f"photo_{new_frame_idx + 1}:{oid}"] if seen_now else []),
                mesh=em["mesh"],
                description=ent_desc,
                edges_f32_b64=em["edges_f32_b64"],
                num_edges=em["num_edges"],
                world_box=world_box,
                align_score=score_info,
            )
            candidate.entities[oid] = ent

            if not supplement:
                candidate.entity_update_status[oid] = "initial"
            elif prev_ent is None:
                candidate.entity_update_status[oid] = "added"
            elif not seen_now:
                candidate.entity_update_status[oid] = "retained"
            else:
                moved = float(np.linalg.norm(np.asarray(pose["center"]) - np.asarray(prev_ent.center)))
                resized = float(np.linalg.norm(np.asarray(pose["size"]) - np.asarray(prev_ent.size)))
                if moved > 0.04 or resized > 0.04:
                    candidate.entity_update_status[oid] = "revised"
                    revised_ids.append(oid)
                else:
                    candidate.entity_update_status[oid] = "unchanged"
                    unchanged_ids.append(oid)

        candidate._next_sem_id = len(candidate.entities) + 1

        # Store persistent world state on candidate
        candidate.scene_rgbs = rgbs_all
        candidate.scene_geometry = geometry
        candidate.scene_raw_masks = raw_masks
        candidate.scene_masks = active_masks
        candidate.detector_boxes = detector_boxes
        candidate.scene_plan = plan
        candidate.scene_frame = scene_frame
        candidate.scene_program = state["program"]
        candidate.scene_contract = state["contract"]
        candidate.scene_understanding = state["understanding"]
        candidate.scene_graph = scene_graph
        candidate.scene_diagnostics = diagnostics

        # Plan collision-free C2 camera rigs
        try:
            camera_rigs = await asyncio.to_thread(
                plan_camera_rigs,
                scene_graph,
                geometry["c2w"][-1],
                geometry["K"][-1],
                floor_y=floor_y,
                image_size=(w_geo, h_geo),
            )
        except Exception as exc:
            camera_rigs = [{"rig_id": "rig_error", "error": str(exc)}]
        candidate.camera_rigs = camera_rigs

        frame_num = len(old_log) + 1
        obs_rec = {
            "photo": frame_num,
            "rgb_small": make_observation_thumb(rgb_latest),
            "fov_deg": cur_cam_three["fov"],
            "pitch_deg": cur_cam_three["pitch_deg"],
            "cam_pos": cur_cam_three["position"],
            "cam_yaw_deg": cur_cam_three["yaw_deg"],
            "pose_mode": pose_mode,
        }
        candidate.observation_frames = [*prior_frames, obs_rec] if supplement else [obs_rec]

        if proxy.version != base_version:
            raise ValueError("建模期间场景已被编辑，请重新提交")

        frontiers = [
            {
                "room_id": b.get("room_id"),
                "edge": b.get("edge"),
                "kind": "unknown_frontier",
                "reason": b.get("reason", "Unobserved boundary"),
            }
            for b in (state.get("contract") or {}).get("boundaries", [])
            if b.get("kind") == "unknown"
        ]

        tier_counts: dict[str, int] = {t: 0 for t in CONFIDENCE_TIERS}
        for e in candidate.entities.values():
            tier_counts[e.confidence_tier] = tier_counts.get(e.confidence_tier, 0) + 1

        cam_pose_summary = {
            "cam_yaw_deg": cur_cam_three["yaw_deg"],
            "cam_pos": cur_cam_three["position"],
            "pitch_deg": cur_cam_three["pitch_deg"],
            "pose_mode": pose_mode,
            **(sim3_info or {}),
        }
        report = {
            "harness_version": PIPELINE_VERSION,
            "pipeline_mode": "l1_incremental",
            "preset": cfg.preset_name,
            "config": cfg.to_dict(),
            "model_used": active_model if (plan_calls + compose_calls) > 0 else None,
            "description_source": compose_source,
            "engines_used": self.engines_ready(),
            "timings_ms": {
                "geometry": geo_ms,
                "proposals": prop_ms,
                "refine": refine_ms,
                "total": round((time.perf_counter() - t_start) * 1000.0 + geo_ms, 1),
            },
            "pose_registration": cam_pose_summary,
            "planner_reasoning": "\n".join(x for x in (plan_reasoning, compose_reasoning) if x),
            "sam_ms": prop_ms,
            "scene_plan": plan,
            "mask_filter_stats": filter_stats,
            "confidence_tiers": tier_counts,
            "scene_diagnostics": {
                "carved_count": int(diagnostics.get("carved_count", 0)),
                "contour_accepted": int(diagnostics.get("contour_accepted", 0)),
                "scene_axis": axis_info,
                "support_graph": diagnostics.get("support_graph"),
                "triage": diagnostics.get("triage") or [],
                "wall_penetrations": len(diagnostics.get("wall_penetrations") or []),
                "object_overlaps": len(diagnostics.get("object_overlaps") or []),
                "layout_issues": len(diagnostics.get("layout_issues") or []),
                "depth_check": diagnostics.get("depth_check"),
                "structure_proposals": (diagnostics.get("structure_fit") or {}).get("proposals", []),
            },
            "camera_rigs": camera_rigs,
            "environment_type": env_type,
            "scene_style": plan.get("scene_style", ""),
            "world_narrative": plan.get("world_narrative", ""),
            "frontiers": frontiers,
            "llm_calls": plan_calls + compose_calls,
            "used_llm": (plan_calls + compose_calls) > 0,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0 + geo_ms, 1),
            "observation_log": [
                *old_log,
                {
                    "photo": frame_num,
                    "mode": (
                        "same_view_supplement"
                        if (supplement and is_same_view)
                        else ("multi_angle_6dof" if supplement else "init")
                    ),
                    "camera_pose": cam_pose_summary,
                    "added": sorted(candidate.entities.keys() - previous_entities.keys())
                    if supplement
                    else sorted(candidate.entities.keys()),
                    "matched": sorted(seen_in_latest & previous_entities.keys()),
                    "revised": sorted(revised_ids),
                    "unchanged": sorted(unchanged_ids),
                    "retained": sorted(previous_entities.keys() - seen_in_latest),
                    "omitted": [o.get("reason", "") for o in state["program"].get("omissions", [])],
                },
            ],
        }
        candidate.harness_report = report
        candidate.version = proxy.version + 1
        proxy.__dict__.update(candidate.__dict__)

        await emit(
            "description_ready",
            f"L1 世界构建完成：共 {len(candidate.entities)} 个主实体 · {len(rgbs_all)} 视角 · "
            f"{len(state['program'].get('rooms', []))} 个空间",
        )
        return report

    async def build_world(
        self,
        proxy: WorldProxyState,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        user_prompt: str = "",
        fov_deg: float = 60.0,
        progress_cb: ProgressCallback | None = None,
        supplement: bool = False,
        model: str | None = None,
        npu_lock: asyncio.Lock | None = None,
    ) -> dict[str, Any]:
        """Execute the complete 6-stage incremental L1 pipeline and update ``proxy`` atomically."""
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        active_model = self.llm.resolve_model(model)
        prior_frames = list(proxy.observation_frames) if supplement else []
        previous_entities = dict(proxy.entities) if supplement else {}

        async def emit(stage: str, msg: str, extra: dict[str, Any] | None = None) -> None:
            if progress_cb is not None:
                await progress_cb(stage, msg, extra)

        # ---- STAGE 1: PLAN ----
        await emit("plan", "1/6 · 多模态 L1 场景规划与主类别提取…")
        plan, plan_reasoning, plan_calls = await self._stage1_plan(
            rgb_arr,
            user_prompt=user_prompt,
            existing_plan=proxy.scene_plan if supplement else None,
            existing_entities=previous_entities,
            model=active_model,
        )
        open_air = plan["environment"] == "outdoor"
        categories = list(plan["categories"])

        # ---- STAGE 2: GEOMETRY & INCREMENTAL 6-DoF REGISTRATION ----
        await emit(
            "geometry",
            "2/6 · 6-DoF 增量视角配准与度量尺度锁定…" if supplement else "2/6 · 几何重建与 Z-up 基准对齐…",
        )
        t_geo0 = time.perf_counter()
        pose_mode = "init"
        sim3_info: dict[str, Any] = {}
        is_same_view = False

        async def _run_npu(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
            if npu_lock is not None:
                async with npu_lock:
                    return await asyncio.to_thread(fn, *args, **kwargs)
            return await asyncio.to_thread(fn, *args, **kwargs)

        if not supplement or proxy.scene_geometry is None:
            if self.geo.available():
                raw_geo = await _run_npu(self.geo.predict_views, [rgb_arr], max_side=640)
                anchored_geo, metric_scale = self.geo.anchor_metric_scale(raw_geo, depth)
                sim3_info["metric_scale"] = round(metric_scale, 4)
            else:
                if depth is None:
                    raise ValueError("Neither GeoEngine nor metric depth map is available")
                anchored_geo = _geometry_from_depth_fallback(rgb_arr, depth, fov_deg=fov_deg)
                sim3_info["metric_scale"] = 1.0

            geometry, scene_frame, floor_y = await asyncio.to_thread(
                _apply_canonical_frame,
                anchored_geo,
                plan,
                align_horizontal_axis=self.config.enable_global_axis,
                axis_min_confidence=self.config.axis_min_confidence,
            )
            h_geo, w_geo = geometry["depth"].shape[1:]
            rgb_canon = (
                rgb_arr
                if rgb_arr.shape[:2] == (h_geo, w_geo)
                else np.asarray(Image.fromarray(rgb_arr).resize((w_geo, h_geo), Image.Resampling.BILINEAR), dtype=np.uint8)
            )
            rgbs_all = [rgb_canon]
            new_frame_idx = 0
        else:
            locked_geo = proxy.scene_geometry
            scene_frame = deepcopy(proxy.scene_frame) or {
                "up": [0.0, 0.0, 1.0],
                "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0},
                "confidence": 0.8,
                "source": "locked",
            }
            floor_y = float(proxy.floor_y)
            h_geo, w_geo = locked_geo["depth"].shape[1:]
            rgb_canon = (
                rgb_arr
                if rgb_arr.shape[:2] == (h_geo, w_geo)
                else np.asarray(Image.fromarray(rgb_arr).resize((w_geo, h_geo), Image.Resampling.BILINEAR), dtype=np.uint8)
            )

            pose_check = await asyncio.to_thread(
                estimate_incremental_camera_pose, rgb_canon, float(proxy.camera_pitch_deg), fov_deg, prior_frames
            )
            if pose_check.get("mode") == "same_view":
                is_same_view = True
                pose_mode = "same_view"
                matched_idx = max(0, min(len(locked_geo["c2w"]) - 1, int(pose_check.get("matched_photo", 1)) - 1))
                if self.geo.available():
                    single_geo = await _run_npu(self.geo.predict_views, [rgb_canon], max_side=max(h_geo, w_geo))
                    single_geo, m_scale = self.geo.anchor_metric_scale(single_geo, depth)
                    d_new = single_geo["depth"][0]
                    c_new = single_geo["confidence"][0]
                    v_new = single_geo["valid"][0]
                else:
                    d_new = (
                        np.asarray(
                            Image.fromarray(depth.astype(np.float32)).resize((w_geo, h_geo), Image.Resampling.BILINEAR),
                            dtype=np.float32,
                        )
                        if depth is not None
                        else locked_geo["depth"][matched_idx].copy()
                    )
                    v_new = np.isfinite(d_new) & (d_new > 0.1) & (d_new < 40.0)
                    c_new = np.where(v_new, 0.9, 0.0).astype(np.float32)
                    m_scale = 1.0
                new_geo_frame = {
                    "K": locked_geo["K"][matched_idx].copy(),
                    "c2w": locked_geo["c2w"][matched_idx].copy(),
                    "depth": d_new.astype(np.float32),
                    "confidence": c_new.astype(np.float32),
                    "valid": v_new.astype(bool),
                }
                sim3_info = {"mode": "same_view", "matched_photo": matched_idx + 1, "metric_scale": round(m_scale, 4)}
            elif self.geo.available():
                pose_mode = "sim3_6dof"
                reg = await _run_npu(
                    self.geo.register_incremental_view,
                    proxy.scene_rgbs,
                    locked_geo,
                    rgb_canon,
                )
                new_geo_frame = {k: reg[k] for k in ("K", "c2w", "depth", "confidence", "valid")}
                sim3_info = {
                    "mode": "sim3_6dof",
                    "sim3_scale": reg["sim3_scale"],
                    "align_rms_m": reg["align_rms_m"],
                    "anchors_used": reg["anchors_used"],
                }
            else:
                pose_mode = str(pose_check.get("mode", "incremental_fallback"))
                c2w_est = three_camera_to_world_c2w(
                    pose_check.get("cam_pos") or [0.0, 0.0, 0.0],
                    yaw_deg=float(pose_check.get("cam_yaw_deg") or 0.0),
                    pitch_deg=float(proxy.camera_pitch_deg or 0.0),
                    floor_y=floor_y,
                ).astype(np.float32)
                d_new = (
                    np.asarray(
                        Image.fromarray(depth.astype(np.float32)).resize((w_geo, h_geo), Image.Resampling.BILINEAR),
                        dtype=np.float32,
                    )
                    if depth is not None
                    else locked_geo["depth"][0].copy()
                )
                v_new = np.isfinite(d_new) & (d_new > 0.1) & (d_new < 40.0)
                new_geo_frame = {
                    "K": locked_geo["K"][0].copy(),
                    "c2w": c2w_est,
                    "depth": d_new.astype(np.float32),
                    "confidence": np.where(v_new, 0.9, 0.0).astype(np.float32),
                    "valid": v_new.astype(bool),
                }
                sim3_info = {"mode": pose_mode}

            geometry = _append_geometry_frame(locked_geo, new_geo_frame)
            rgbs_all = [*proxy.scene_rgbs, rgb_canon]
            new_frame_idx = len(rgbs_all) - 1

        geo_ms = round((time.perf_counter() - t_geo0) * 1000.0, 1)

        # ---- STAGE 3A: RAW PERCEPTION (SAM 3 + 3D DETECTOR) ----
        await emit("proposals", "3/6 · 实例/结构分割 + 3D OBB 候选提取与过滤…")
        raw_masks = deepcopy(proxy.scene_raw_masks) if supplement else None
        if self.seg.available():
            new_masks = await _run_npu(
                self.seg.segment_frame,
                rgb_canon,
                categories,
                frame_idx=new_frame_idx,
                target_hw=(h_geo, w_geo),
            )
            raw_masks = merge_mask_records(raw_masks, new_masks)

        detector_boxes: list[dict[str, Any]] = []
        if not open_air and self.box.available():
            try:
                detector_boxes = await _run_npu(
                    self.box.detect_3d_boxes,
                    rgbs_all,
                    geometry,
                    categories,
                )
            except Exception as exc:
                print(f"[WorldPipeline] BoxEngine warning (continuing with mask lifting): {exc}", flush=True)

        return await self.run_from_perception(
            proxy,
            rgbs_all=rgbs_all,
            geometry=geometry,
            scene_frame=scene_frame,
            floor_y=floor_y,
            plan=plan,
            raw_masks=raw_masks,
            detector_boxes=detector_boxes,
            user_prompt=user_prompt,
            supplement=supplement,
            model=active_model,
            pose_mode=pose_mode,
            sim3_info=sim3_info,
            is_same_view=is_same_view,
            plan_reasoning=plan_reasoning,
            plan_calls=plan_calls,
            geo_ms=geo_ms,
            progress_cb=progress_cb,
        )
