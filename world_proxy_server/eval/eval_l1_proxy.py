#!/usr/bin/env python3
"""Automated L1 3D Proxy Benchmark & Ablation Evaluator.

Evaluates ``PipelineConfig`` presets (e.g. ``raw_baseline``, ``bugfix_baseline``, ``l1_clean``)
on identical frozen ``SceneCache`` bundles (real NPU caches via ``--cache-dir`` or built-in
synthetic single-view + multi-view + outdoor benchmark suites via ``--synthetic``).

Metrics computed automatically:
- Entity count, Fragment ratio (tiny view share / volume), Duplicate pairs (3D IoU > 0.35)
- Entity Precision / Recall / F1 (when ``gt_categories`` is provided)
- Source-view occlusion-aware Mask IoU, Coverage, Tightness, 3D Points Inside
- Held-out Cross-view Reprojection Mask IoU & Depth MAE (multi-view track)
- Support Gap (median & P90 cm), Wall Penetrations, Object Overlaps, Carved Count
- Yaw Alignment Error (median & P90 deg modulo 90 deg for rigid furniture)
- 5-level Confidence Tier distribution (known / coarse / inferred / generated / unknown)
- Runtime latency (refine_ms / total_ms)

Usage:
    python3 eval/eval_l1_proxy.py --synthetic --out-dir ./eval_out
    python3 eval/eval_l1_proxy.py --cache-dir ./exports/scene_caches --presets raw_baseline,bugfix_baseline,l1_clean
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

# Allow running directly as ``python3 eval/eval_l1_proxy.py`` from world_proxy_server/
_SERVER_ROOT = Path(__file__).resolve().parent.parent
if str(_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVER_ROOT))

from world_proxy.bridge import intrinsics_from_fov, three_camera_to_world_c2w
from world_proxy.core.reconstruct.geometry.transforms import box_corners, box_rotation, project_points
from world_proxy.core.reconstruct.proposals.lifting import pack_masks, unpack_masks
from world_proxy.core.reconstruct.refinement.alignment import silhouette
from world_proxy.pipeline import PipelineConfig, _box_3d_iou_approx
from world_proxy.proxy_state import WorldProxyState
from world_proxy.scene_cache import (
    SceneCache,
    discover_cached_scenes,
    load_scene_cache,
    run_cached_pipeline,
    save_scene_cache,
)

RIGID_ALIGN_CATEGORIES = frozenset(
    {
        "desk",
        "table",
        "cabinet",
        "shelf",
        "sofa",
        "bed",
        "wardrobe",
        "monitor",
        "tv",
        "bench",
        "door",
        "window",
        "building",
        "building_structure",
    }
)


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------

def _occlusion_aware_mask_iou(
    box: dict[str, Any],
    mask: np.ndarray,
    frame: int,
    geometry: dict[str, np.ndarray],
) -> float | None:
    outline, near = silhouette(box, geometry["K"][frame], geometry["c2w"][frame], mask.shape)
    if outline is None or int(mask.sum()) < 32:
        return None
    depth = geometry["depth"][frame]
    occluded = geometry["valid"][frame] & (depth < near * 0.94) & (~mask)
    visible = outline & (~occluded)
    union = int((visible | mask).sum())
    if union <= 0:
        return None
    inter = int((visible & mask).sum())
    return float(inter / union)


def _match_entity_to_frame_masks(
    box: dict[str, Any],
    category: str,
    masks_rec: dict[str, Any],
    geometry: dict[str, np.ndarray],
) -> tuple[list[float], list[float]]:
    """Match a compiled 3D box to its best mask in each frame of ``masks_rec`` (IoU + depth MAE)."""
    if masks_rec is None or len(masks_rec.get("frames", [])) == 0:
        return [], []
    h, w = int(masks_rec["shape"][0]), int(masks_rec["shape"][1])
    unpacked = unpack_masks(masks_rec["masks"], (h, w))
    frames = np.asarray(masks_rec["frames"], dtype=np.int32)
    lids = np.asarray(masks_rec["label_ids"], dtype=np.int32)
    labels = [str(x).lower() for x in masks_rec["labels"]]
    structural = np.asarray(masks_rec["structural"], dtype=bool)
    cat_low = category.lower().strip()

    ious: list[float] = []
    depth_errs: list[float] = []
    for f in sorted({int(x) for x in frames.tolist()}):
        best_iou = -1.0
        best_mask: np.ndarray | None = None
        for idx in np.flatnonzero(frames == f):
            lid = int(lids[idx])
            if lid < len(structural) and structural[lid]:
                continue
            lab = labels[lid] if lid < len(labels) else ""
            if lab and cat_low and (lab != cat_low and lab not in cat_low and cat_low not in lab):
                continue
            iou = _occlusion_aware_mask_iou(box, unpacked[idx], f, geometry)
            if iou is not None and iou > best_iou:
                best_iou = iou
                best_mask = unpacked[idx]
        if best_iou >= 0.0 and best_mask is not None:
            ious.append(best_iou)
            # Compare median observed depth on mask vs projected box near/center depth
            d_f = geometry["depth"][f]
            v_f = geometry["valid"][f].astype(bool) & best_mask & np.isfinite(d_f) & (d_f > 0.05)
            if np.any(v_f):
                _, z_corners = project_points(box_corners(box), geometry["K"][f], geometry["c2w"][f])
                pos_z = z_corners[z_corners > 0.05]
                if len(pos_z):
                    pred_front_z = float(np.percentile(pos_z, 25))
                    obs_z = float(np.median(d_f[v_f]))
                    depth_errs.append(abs(obs_z - pred_front_z))
    return ious, depth_errs


def _entity_view_share(box: dict[str, Any], geometry: dict[str, np.ndarray]) -> float:
    h, w = geometry["depth"].shape[1:]
    best = 0.0
    for f in range(len(geometry["depth"])):
        outline, _ = silhouette(box, geometry["K"][f], geometry["c2w"][f], (h, w))
        if outline is not None:
            best = max(best, float(outline.sum()) / float(max(h * w, 1)))
    return best


def _yaw_error_mod90_deg(box: dict[str, Any], axis_yaw_rad: float = 0.0) -> float:
    R = box_rotation(box)
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    diff = ((yaw - axis_yaw_rad + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    return abs(math.degrees(diff))


def _category_prf(pred_cats: list[str], gt_cats: list[str]) -> tuple[float | None, float | None, float | None]:
    if not gt_cats:
        return None, None, None
    c_pred = Counter(c.lower().strip() for c in pred_cats)
    c_gt = Counter(c.lower().strip() for c in gt_cats)
    tp = sum(min(c_pred[k], c_gt[k]) for k in c_gt)
    p = tp / max(sum(c_pred.values()), 1) if pred_cats else 0.0
    r = tp / max(sum(c_gt.values()), 1)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def evaluate_proxy(
    proxy: WorldProxyState,
    report: dict[str, Any],
    cache: SceneCache,
) -> dict[str, Any]:
    """Compute all automated L1 proxy geometry & semantic metrics for one scene run."""
    ents = list(proxy.entities.values())
    boxes_by_id: dict[str, dict[str, Any]] = {}
    for e in ents:
        if e.world_box and all(k in e.world_box for k in ("translation", "rotation", "scale")):
            boxes_by_id[e.entity_id] = e.world_box

    # Fragments & duplicate pairs
    fragment_count = 0
    for e in ents:
        box = boxes_by_id.get(e.entity_id)
        vol = float(np.prod(e.size))
        vshare = _entity_view_share(box, cache.geometry) if box is not None else 0.0
        if vol < 0.004 or vshare < 0.005:
            fragment_count += 1
    fragment_ratio = round(fragment_count / len(ents), 4) if ents else 0.0

    dup_pairs = 0
    ent_ids = list(boxes_by_id.keys())
    for i in range(len(ent_ids)):
        for j in range(i + 1, len(ent_ids)):
            if _box_3d_iou_approx(boxes_by_id[ent_ids[i]], boxes_by_id[ent_ids[j]]) > 0.35:
                dup_pairs += 1

    # Source-view mask IoU + alignment scores
    src_ious: list[float] = []
    covs: list[float] = []
    tights: list[float] = []
    pts_in: list[float] = []
    for e in ents:
        box = boxes_by_id.get(e.entity_id)
        if box is not None and cache.raw_masks is not None:
            e_ious, _ = _match_entity_to_frame_masks(box, e.semantic, cache.raw_masks, cache.geometry)
            if e_ious:
                src_ious.append(float(np.median(e_ious)))
        sc = e.align_score or {}
        if sc.get("coverage") is not None:
            covs.append(float(sc["coverage"]))
        if sc.get("tightness") is not None:
            tights.append(float(sc["tightness"]))
        if sc.get("points_inside") is not None:
            pts_in.append(float(sc["points_inside"]))

    # Held-out cross-view reprojection IoU & depth MAE
    ho_ious: list[float] = []
    ho_depth_errs: list[float] = []
    if cache.heldout_geometry is not None and cache.heldout_masks is not None:
        for e in ents:
            box = boxes_by_id.get(e.entity_id)
            if box is None:
                continue
            e_ious, e_derrs = _match_entity_to_frame_masks(
                box, e.semantic, cache.heldout_masks, cache.heldout_geometry
            )
            if e_ious:
                ho_ious.append(float(np.median(e_ious)))
            if e_derrs:
                ho_depth_errs.append(float(np.median(e_derrs)))

    # Support gap (cm): measure real gap against assigned support OR nearest physical surface below (floor/parent)
    gaps_cm: list[float] = []
    for e in ents:
        cm = proxy._entity_contact_metrics(e)
        if cm.get("contact_gap_m") is not None:
            gaps_cm.append(abs(float(cm["contact_gap_m"])) * 100.0)
        else:
            # Unassigned support: measure gap to floor or closest supporter below
            bot_y = float(cm["bottom_y"])
            best_gap = abs(bot_y - float(proxy.floor_y))
            for other in ents:
                if other.entity_id == e.entity_id:
                    continue
                other_top = float(other.center[1] + other.size[1] * 0.5)
                if other_top <= bot_y + 0.12:
                    best_gap = min(best_gap, abs(bot_y - other_top))
            gaps_cm.append(best_gap * 100.0)

    # Yaw alignment error for rigid furniture (modulo 90 deg relative to true/estimated scene axis)
    axis_yaw = float(
        (cache.meta or {}).get(
            "gt_axis_yaw_rad",
            (cache.scene_frame or {}).get("dominant_yaw_rad", 0.0),
        )
    )
    yaw_errs: list[float] = []
    for e in ents:
        if e.semantic.lower() in RIGID_ALIGN_CATEGORIES and e.entity_id in boxes_by_id:
            yaw_errs.append(_yaw_error_mod90_deg(boxes_by_id[e.entity_id], axis_yaw))

    precision, recall, f1 = _category_prf([e.semantic for e in ents], cache.gt_categories)
    sd = report.get("scene_diagnostics") or {}
    timings = report.get("timings_ms") or {}
    tier_counts = dict(Counter(e.confidence_tier for e in ents))

    def _med(xs: list[float]) -> float | None:
        return round(float(np.median(xs)), 4) if xs else None

    def _p90(xs: list[float]) -> float | None:
        return round(float(np.percentile(xs, 90)), 4) if xs else None

    return {
        "scene_id": cache.scene_id,
        "preset": report.get("preset", "unknown"),
        "entity_count": len(ents),
        "fragment_count": fragment_count,
        "fragment_ratio": fragment_ratio,
        "duplicate_pairs": dup_pairs,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "source_mask_iou": _med(src_ious),
        "coverage": _med(covs),
        "tightness": _med(tights),
        "points_inside": _med(pts_in),
        "heldout_mask_iou": _med(ho_ious),
        "heldout_depth_mae_m": _med(ho_depth_errs),
        "support_gap_median_cm": _med(gaps_cm),
        "support_gap_p90_cm": _p90(gaps_cm),
        "wall_penetrations": int(sd.get("wall_penetrations", 0)),
        "object_overlaps": int(sd.get("object_overlaps", 0)),
        "carved_count": int(sd.get("carved_count", 0)),
        "contour_accepted": int(sd.get("contour_accepted", 0)),
        "yaw_align_median_deg": _med(yaw_errs),
        "yaw_align_p90_deg": _p90(yaw_errs),
        "tier_counts": tier_counts,
        "refine_ms": float(timings.get("refine", 0.0)),
        "total_ms": float(timings.get("total", 0.0)),
    }


# ---------------------------------------------------------------------------
# Built-in synthetic benchmark suite (no NPU required)
# ---------------------------------------------------------------------------

def _yaw_quat_wxyz(yaw_deg: float) -> list[float]:
    r = math.radians(float(yaw_deg))
    return [math.cos(r * 0.5), 0.0, 0.0, math.sin(r * 0.5)]


def _render_synthetic_view(
    c2w: np.ndarray,
    K: np.ndarray,
    hw: tuple[int, int],
    boxes: list[tuple[str, dict[str, Any], float]],
    *,
    wall_y: float = 5.5,
    wall_yaw_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[tuple[np.ndarray, float]]]]:
    """Ray-cast an analytical room floor + rotated back wall + oriented boxes into (depth, valid, masks_by_cat)."""
    h, w = hw
    yy, xx = np.mgrid[0:h, 0:w]
    K_inv = np.linalg.inv(K)
    rays_cam = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(np.float64) @ K_inv.T
    dirs_w = rays_cam @ c2w[:3, :3].T
    orig = c2w[:3, 3].astype(np.float64)

    # Start with far back wall / sky depth
    t_best = np.full((h, w), 12.0, dtype=np.float64)
    owner = np.full((h, w), -1, dtype=np.int32)

    # Floor plane z = 0
    dz = dirs_w[:, :, 2]
    floor_hit = dz < -1e-4
    t_floor = np.where(floor_hit, -orig[2] / np.where(floor_hit, dz, -1.0), np.inf)
    use_floor = floor_hit & (t_floor > 0.15) & (t_floor < t_best)
    t_best = np.where(use_floor, t_floor, t_best)

    # Back wall plane rotated by wall_yaw_deg: normal = (-sin(yaw), cos(yaw), 0), passes through (0, wall_y, 0)
    wy_rad = math.radians(float(wall_yaw_deg))
    wn = np.array([-math.sin(wy_rad), math.cos(wy_rad), 0.0], dtype=np.float64)
    w_offset = float(np.dot(wn, np.array([0.0, wall_y, 0.0])))
    denom = dirs_w @ wn
    wall_hit = denom > 1e-4
    t_wall = np.where(wall_hit, (w_offset - float(np.dot(orig, wn))) / np.where(wall_hit, denom, 1.0), np.inf)
    use_wall = wall_hit & (t_wall > 0.15) & (t_wall < t_best)
    t_best = np.where(use_wall, t_wall, t_best)

    # Ray-OBB intersection in box local space
    for b_idx, (_cat, box, _score) in enumerate(boxes):
        center = np.asarray(box["translation"], dtype=np.float64)
        half = np.asarray(box["scale"], dtype=np.float64) * 0.5
        R = box_rotation(box)
        ro = (orig - center) @ R
        rd = dirs_w @ R
        inv_d = np.where(np.abs(rd) > 1e-8, 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1.0), 1e12)
        t0 = (-half - ro) * inv_d
        t1 = (half - ro) * inv_d
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax > np.maximum(tmin, 0.15)) & (tmin < t_best)
        t_best = np.where(hit, np.maximum(tmin, 0.15), t_best)
        owner = np.where(hit, b_idx, owner)

    # Convert ray parameter t to optical depth Z along camera +Z axis (rays_cam[:, :, 2] == 1)
    depth = t_best.astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0.15) & (depth < 11.5)

    masks_by_cat: dict[str, list[tuple[np.ndarray, float]]] = {}
    for b_idx, (cat, _box, score) in enumerate(boxes):
        m = owner == b_idx
        if int(m.sum()) >= 64:
            masks_by_cat.setdefault(cat, []).append((m, float(score)))
    return depth, valid, masks_by_cat


def _pack_frame_masks(
    entries: list[tuple[int, str, float, np.ndarray]],
    hw: tuple[int, int],
) -> dict[str, Any]:
    h, w = hw
    labels = list(dict.fromkeys([c for _, c, _, _ in entries] + ["floor", "wall", "ceiling"]))
    lmap = {lab: i for i, lab in enumerate(labels)}
    frames = np.asarray([f for f, _, _, _ in entries], dtype=np.int32)
    lids = np.asarray([lmap[c] for _, c, _, _ in entries], dtype=np.int32)
    scores = np.asarray([s for _, _, s, _ in entries], dtype=np.float32)
    mlist = [m.astype(bool) for _, _, _, m in entries]
    return {
        "frames": frames,
        "label_ids": lids,
        "scores": scores,
        "masks": pack_masks(mlist) if mlist else np.zeros((0, (h * w + 7) // 8), dtype=np.uint8),
        "shape": np.asarray([h, w], dtype=np.int32),
        "labels": np.asarray(labels),
        "structural": np.asarray([l in ("floor", "wall", "ceiling") for l in labels], dtype=bool),
    }


def build_synthetic_benchmark_scenes() -> list[SceneCache]:
    """Generate 3 deterministic synthetic benchmark scenes covering single-view, multi-view, and outdoor carving."""
    hw = (240, 320)
    h, w = hw
    K = intrinsics_from_fov(w, h, 62.0).astype(np.float32)
    scene_frame = {"up": [0.0, 0.0, 1.0], "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0}, "confidence": 0.95}

    # --- Scene 1: Single-view indoor office with realistic SAM3 clutter, low-conf noise & synonym duplicates ---
    s1_boxes = [
        ("desk", {"translation": [0.0, 2.6, 0.38], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [1.4, 0.75, 0.76]}, 0.92),
        ("chair", {"translation": [1.1, 2.4, 0.45], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [0.55, 0.55, 0.90]}, 0.88),
    ]
    c2w0 = three_camera_to_world_c2w([0.0, 0.0, 0.0], yaw_deg=0.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32)
    d0, v0, m0 = _render_synthetic_view(c2w0, K, hw, s1_boxes)
    s1_entries: list[tuple[int, str, float, np.ndarray]] = []
    for cat, mlist in m0.items():
        for mask, sc in mlist:
            s1_entries.append((0, cat, sc, mask))
    # Inject synonym duplicate ("table" overlapping 95% with "desk")
    desk_mask = m0["desk"][0][0]
    s1_entries.append((0, "table", 0.71, desk_mask.copy()))
    # Inject tiny 85px clutter fragments & low-confidence 0.42 false alarms on floor/wall
    for idx, (r0, c0) in enumerate([(195, 40), (205, 80), (190, 250)]):
        frag = np.zeros(hw, dtype=bool)
        frag[r0 : r0 + 9, c0 : c0 + 10] = True  # 90 pixels (>64, <0.25% area=192px)
        s1_entries.append((0, "box", 0.62, frag))
    low_conf = np.zeros(hw, dtype=bool)
    low_conf[150:190, 20:55] = True
    s1_entries.append((0, "lamp", 0.42, low_conf))

    s1 = SceneCache(
        scene_id="synth_single_clutter",
        rgbs=[np.full((h, w, 3), 185, dtype=np.uint8)],
        geometry={
            "K": K[None, ...],
            "c2w": c2w0[None, ...],
            "depth": d0[None, ...],
            "confidence": np.where(v0, 0.95, 0.0).astype(np.float32)[None, ...],
            "valid": v0[None, ...],
        },
        scene_frame=scene_frame,
        floor_y=-1.2,
        plan={"environment": "indoor", "categories": ["desk", "table", "chair", "lamp", "box"], "floor_pixels": []},
        raw_masks=_pack_frame_masks(s1_entries, hw),
        gt_categories=["desk", "chair"],
        meta={"track": "single_view"},
    )

    # --- Scene 2: Multi-view incremental (3 train + 1 held-out) with ghost noise & newly explored cabinet ---
    s2_boxes = [
        ("desk", {"translation": [0.0, 2.8, 0.38], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [1.4, 0.75, 0.76]}, 0.93),
        ("chair", {"translation": [-1.1, 2.5, 0.45], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [0.55, 0.55, 0.90]}, 0.89),
        # Cabinet far right: strictly outside cameras 0 & 1 frustums; only seen when camera 2 pans right
        ("cabinet", {"translation": [3.1, 1.9, 0.65], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [0.80, 0.55, 1.30]}, 0.90),
    ]
    cams_train = [
        three_camera_to_world_c2w([-0.6, 0.0, 0.0], yaw_deg=18.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32),
        three_camera_to_world_c2w([-0.1, 0.1, 0.0], yaw_deg=12.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32),
        three_camera_to_world_c2w([0.9, 0.1, 0.0], yaw_deg=-42.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32),
    ]
    cam_ho = three_camera_to_world_c2w([0.4, -0.2, 0.0], yaw_deg=-24.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32)

    s2_depths, s2_valids, s2_entries = [], [], []
    for f_idx, c2w in enumerate(cams_train):
        df, vf, mf = _render_synthetic_view(c2w, K, hw, s2_boxes)
        s2_depths.append(df)
        s2_valids.append(vf)
        for cat, mlist in mf.items():
            for mask, sc in mlist:
                s2_entries.append((f_idx, cat, sc, mask))
    # Inject a single-view ghost mask on the floor in frame 1 (clearly covisible in frames 0 & 1!)
    ghost = np.zeros(hw, dtype=bool)
    ghost[180:210, 140:180] = True
    s2_entries.append((1, "box", 0.78, ghost))

    d_ho, v_ho, m_ho = _render_synthetic_view(cam_ho, K, hw, s2_boxes)
    ho_entries = [(0, cat, sc, mask) for cat, mlist in m_ho.items() for mask, sc in mlist]

    s2 = SceneCache(
        scene_id="synth_multiview_explore",
        rgbs=[np.full((h, w, 3), 180 - 5 * i, dtype=np.uint8) for i in range(3)],
        geometry={
            "K": np.stack([K] * 3, axis=0),
            "c2w": np.stack(cams_train, axis=0),
            "depth": np.stack(s2_depths, axis=0),
            "confidence": np.stack([np.where(v, 0.95, 0.0).astype(np.float32) for v in s2_valids], axis=0),
            "valid": np.stack(s2_valids, axis=0),
        },
        scene_frame=scene_frame,
        floor_y=-1.2,
        plan={"environment": "indoor", "categories": ["desk", "chair", "cabinet", "box"], "floor_pixels": []},
        raw_masks=_pack_frame_masks(s2_entries, hw),
        heldout_rgbs=[np.full((h, w, 3), 170, dtype=np.uint8)],
        heldout_geometry={
            "K": K[None, ...],
            "c2w": cam_ho[None, ...],
            "depth": d_ho[None, ...],
            "confidence": np.where(v_ho, 0.95, 0.0).astype(np.float32)[None, ...],
            "valid": v_ho[None, ...],
        },
        heldout_masks=_pack_frame_masks(ho_entries, hw),
        gt_categories=["desk", "chair", "cabinet"],
        meta={"track": "multiview_incremental"},
    )

    # --- Scene 3: Outdoor 2-view scene with an oversized building detector box that cameras see past ---
    s3_boxes = [
        ("building", {"translation": [0.0, 5.0, 1.5], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [1.6, 1.2, 3.0]}, 0.91),
    ]
    cams_out = [
        three_camera_to_world_c2w([-1.2, 0.0, 0.0], yaw_deg=-10.0, pitch_deg=0.0, floor_y=-1.4).astype(np.float32),
        three_camera_to_world_c2w([1.2, 0.0, 0.0], yaw_deg=10.0, pitch_deg=0.0, floor_y=-1.4).astype(np.float32),
    ]
    s3_depths, s3_valids, s3_entries = [], [], []
    for f_idx, c2w in enumerate(cams_out):
        df, vf, mf = _render_synthetic_view(c2w, K, hw, s3_boxes, wall_y=11.0)
        s3_depths.append(df)
        s3_valids.append(vf)
        for cat, mlist in mf.items():
            for mask, sc in mlist:
                s3_entries.append((f_idx, cat, sc, mask))
    # Supply an oversized detector seed box (width 4.0m vs true 1.6m) so free-space carving must trim it
    oversized_det = [
        {
            "id": "det_0000",
            "translation": [0.0, 5.0, 1.5],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "scale": [4.2, 1.4, 3.0],
            "confidence": 0.85,
            "category": "building",
            "label": "building",
            "representation": "box",
            "orientation_mode": "upright",
            "views": [0, 1],
            "supporting_views": 2,
        }
    ]
    s3 = SceneCache(
        scene_id="synth_outdoor_carve",
        rgbs=[np.full((h, w, 3), [135, 180, 235], dtype=np.uint8) for _ in range(2)],
        geometry={
            "K": np.stack([K] * 2, axis=0),
            "c2w": np.stack(cams_out, axis=0),
            "depth": np.stack(s3_depths, axis=0),
            "confidence": np.stack([np.where(v, 0.95, 0.0).astype(np.float32) for v in s3_valids], axis=0),
            "valid": np.stack(s3_valids, axis=0),
        },
        scene_frame=scene_frame,
        floor_y=-1.4,
        plan={"environment": "outdoor", "categories": ["building"], "floor_pixels": []},
        raw_masks=_pack_frame_masks(s3_entries, hw),
        detector_boxes=oversized_det,
        gt_categories=["building"],
        meta={"track": "outdoor_carve"},
    )

    # --- Scene 4: P1 stress test (14 deg rotated room + skewed/shifted detector boxes + floating monitor + occluded cabinet base + free-yaw plant) ---
    room_yaw = 14.0
    s4_gt_boxes = [
        ("desk", {"translation": [-0.35, 2.9, 0.38], "rotation": _yaw_quat_wxyz(room_yaw), "scale": [1.35, 0.72, 0.76]}, 0.94),
        ("monitor", {"translation": [-0.35, 2.95, 0.96], "rotation": _yaw_quat_wxyz(room_yaw), "scale": [0.55, 0.16, 0.40]}, 0.91),
        ("cabinet", {"translation": [1.15, 3.25, 0.60], "rotation": _yaw_quat_wxyz(room_yaw), "scale": [0.70, 0.50, 1.20]}, 0.92),
        ("potted plant", {"translation": [-1.35, 2.65, 0.35], "rotation": _yaw_quat_wxyz(49.0), "scale": [0.42, 0.42, 0.70]}, 0.89),
    ]
    cams_p1 = [
        three_camera_to_world_c2w([-0.4, 0.0, 0.0], yaw_deg=6.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32),
        three_camera_to_world_c2w([0.5, 0.05, 0.0], yaw_deg=-10.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32),
    ]
    cam_p1_ho = three_camera_to_world_c2w([0.05, -0.15, 0.0], yaw_deg=-2.0, pitch_deg=-8.0, floor_y=-1.2).astype(np.float32)

    s4_depths, s4_valids, s4_entries = [], [], []
    for f_idx, c2w in enumerate(cams_p1):
        df, vf, mf = _render_synthetic_view(c2w, K, hw, s4_gt_boxes, wall_y=4.8, wall_yaw_deg=room_yaw)
        s4_depths.append(df)
        s4_valids.append(vf)
        for cat, mlist in mf.items():
            for mask, sc in mlist:
                s4_entries.append((f_idx, cat, sc, mask))
    d4_ho, v4_ho, m4_ho = _render_synthetic_view(cam_p1_ho, K, hw, s4_gt_boxes, wall_y=4.8, wall_yaw_deg=room_yaw)
    ho4_entries = [(0, cat, sc, mask) for cat, mlist in m4_ho.items() for mask, sc in mlist]

    # Realistic noisy 3D detector proposals:
    # - desk: rotated +11 deg off room axis, shifted +0.16m X, 22% too wide (tests Global Axis + Contour Fit!)
    # - monitor: floating +9cm above desk top, rotated +9 deg off axis (tests Support Graph + Global Axis!)
    # - cabinet: bottom occluded 30cm above floor, rotated -10 deg off axis (tests Occluded-Base Extension + Global Axis!)
    # - potted plant: free yaw 49 deg (must NOT be forced to room axis!)
    noisy_p1_dets = [
        {
            "id": "det_0000",
            "translation": [-0.19, 2.94, 0.38],
            "rotation": _yaw_quat_wxyz(room_yaw + 11.0),
            "scale": [1.65, 0.84, 0.76],
            "confidence": 0.90,
            "category": "desk",
            "label": "desk",
            "representation": "box",
            "orientation_mode": "upright",
            "views": [0, 1],
            "supporting_views": 2,
        },
        {
            "id": "det_0001",
            "translation": [-0.35, 2.95, 1.05],  # bottom at 0.85m = 9cm above desk top 0.76m!
            "rotation": _yaw_quat_wxyz(room_yaw + 9.0),
            "scale": [0.55, 0.16, 0.40],
            "confidence": 0.87,
            "category": "monitor",
            "label": "monitor",
            "representation": "box",
            "orientation_mode": "upright",
            "views": [0, 1],
            "supporting_views": 2,
        },
        {
            "id": "det_0002",
            "translation": [1.15, 3.25, 0.75],  # bottom at 0.30m (occluded legs), top at 1.20m!
            "rotation": _yaw_quat_wxyz(room_yaw - 10.0),
            "scale": [0.70, 0.50, 0.90],
            "confidence": 0.88,
            "category": "cabinet",
            "label": "cabinet",
            "representation": "box",
            "orientation_mode": "upright",
            "views": [0, 1],
            "supporting_views": 2,
        },
        {
            "id": "det_0003",
            "translation": [-1.35, 2.65, 0.35],
            "rotation": _yaw_quat_wxyz(49.0),
            "scale": [0.42, 0.42, 0.70],
            "confidence": 0.86,
            "category": "potted plant",
            "label": "potted plant",
            "representation": "box",
            "orientation_mode": "upright",
            "views": [0, 1],
            "supporting_views": 2,
        },
    ]

    s4 = SceneCache(
        scene_id="synth_p1_axis_support",
        rgbs=[np.full((h, w, 3), 182 - 4 * i, dtype=np.uint8) for i in range(2)],
        geometry={
            "K": np.stack([K] * 2, axis=0),
            "c2w": np.stack(cams_p1, axis=0),
            "depth": np.stack(s4_depths, axis=0),
            "confidence": np.stack([np.where(v, 0.95, 0.0).astype(np.float32) for v in s4_valids], axis=0),
            "valid": np.stack(s4_valids, axis=0),
        },
        scene_frame=scene_frame,
        floor_y=-1.2,
        plan={"environment": "indoor", "categories": ["desk", "monitor", "cabinet", "potted plant"], "floor_pixels": []},
        raw_masks=_pack_frame_masks(s4_entries, hw),
        detector_boxes=noisy_p1_dets,
        heldout_rgbs=[np.full((h, w, 3), 174, dtype=np.uint8)],
        heldout_geometry={
            "K": K[None, ...],
            "c2w": cam_p1_ho[None, ...],
            "depth": d4_ho[None, ...],
            "confidence": np.where(v4_ho, 0.95, 0.0).astype(np.float32)[None, ...],
            "valid": v4_ho[None, ...],
        },
        heldout_masks=_pack_frame_masks(ho4_entries, hw),
        gt_categories=["desk", "monitor", "cabinet", "potted plant"],
        meta={"track": "p1_axis_support", "gt_axis_yaw_rad": math.radians(room_yaw)},
    )
    return [s1, s2, s3, s4]


# ---------------------------------------------------------------------------
# Report formatting & CLI
# ---------------------------------------------------------------------------

def _fmt(val: Any, digits: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def format_markdown_report(rows: list[dict[str, Any]], presets: list[str]) -> str:
    lines = [
        "# L1 Proxy Ablation Evaluation Report",
        "",
        "## Per-Scene Metrics",
        "",
        "| Scene | Preset | Ents | Frag% | Dup | P / R / F1 | Src IoU | HO IoU | Gap(cm) | WallPen | Overlaps | Carved | CntFit | Yaw(°) | Tiers | ms |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        prf = (
            f"{r['precision']:.2f}/{r['recall']:.2f}/{r['f1']:.2f}"
            if r["f1"] is not None
            else "—"
        )
        tiers = " ".join(f"{k}:{v}" for k, v in sorted((r.get("tier_counts") or {}).items()))
        lines.append(
            f"| `{r['scene_id']}` | `{r['preset']}` | {r['entity_count']} | {r['fragment_ratio']*100:.1f}% "
            f"| {r['duplicate_pairs']} | {prf} | {_fmt(r['source_mask_iou'])} | {_fmt(r['heldout_mask_iou'])} "
            f"| {_fmt(r['support_gap_median_cm'], 1)} | {r['wall_penetrations']} | {r['object_overlaps']} "
            f"| {r['carved_count']} | {r.get('contour_accepted', 0)} | {_fmt(r['yaw_align_median_deg'], 1)} | {tiers or '—'} | {r['total_ms']:.0f} |"
        )

    lines += [
        "",
        "## Aggregate Summary by Preset",
        "",
        "| Preset | Mean Ents | Mean Frag% | Mean F1 | Mean Src IoU | Mean HO IoU | Mean Gap(cm) | Mean Yaw(°) | Total Carved | Total CntFit | Total WallPen |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in presets:
        sub = [r for r in rows if r["preset"] == p]
        if not sub:
            continue

        def _mean(key: str) -> float | None:
            vals = [float(r[key]) for r in sub if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        lines.append(
            f"| `{p}` | {_fmt(_mean('entity_count'), 2)} | {_fmt((_mean('fragment_ratio') or 0.0) * 100, 1)}% "
            f"| {_fmt(_mean('f1'))} | {_fmt(_mean('source_mask_iou'))} | {_fmt(_mean('heldout_mask_iou'))} "
            f"| {_fmt(_mean('support_gap_median_cm'), 2)} | {_fmt(_mean('yaw_align_median_deg'), 2)} "
            f"| {sum(r['carved_count'] for r in sub)} | {sum(r.get('contour_accepted', 0) for r in sub)} "
            f"| {sum(r['wall_penetrations'] for r in sub)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate L1 proxy presets on cached or synthetic scenes.")
    parser.add_argument("--cache-dir", type=str, default="", help="Directory of saved SceneCache folders.")
    parser.add_argument("--synthetic", action="store_true", help="Run built-in synthetic benchmark suite.")
    parser.add_argument("--save-synthetic-to", type=str, default="", help="Optional dir to save synthetic caches.")
    parser.add_argument(
        "--presets",
        type=str,
        default="raw_baseline,bugfix_baseline,l1_clean,l1_axis_support,l1_p1",
        help="Comma-separated PipelineConfig presets to compare.",
    )
    parser.add_argument("--out-dir", type=str, default="", help="Optional output directory for report.md & metrics.json.")
    args = parser.parse_args()

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    scenes: list[SceneCache] = []
    if args.cache_dir:
        for sdir in discover_cached_scenes(args.cache_dir):
            scenes.append(load_scene_cache(sdir))
    if args.synthetic or not scenes:
        synth = build_synthetic_benchmark_scenes()
        if args.save_synthetic_to:
            base = Path(args.save_synthetic_to)
            for sc in synth:
                save_scene_cache(base / sc.scene_id, sc)
        scenes.extend(synth)

    rows: list[dict[str, Any]] = []
    for cache in scenes:
        for preset in presets:
            cfg = PipelineConfig.from_preset(preset)
            proxy, report = run_cached_pipeline(cache, cfg)
            rows.append(evaluate_proxy(proxy, report, cache))

    md = format_markdown_report(rows, presets)
    print(md)

    if args.out_dir:
        out = Path(args.out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(md, encoding="utf-8")
        (out / "metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
