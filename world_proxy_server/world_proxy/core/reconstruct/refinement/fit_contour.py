"""Zero-token 2D mask contour + 3D depth-point local box alignment.

Refines horizontal box parameters ``(dx, dy, dsx, dsy, dyaw)`` within a conservative trust region
against unoccluded SAM 3 mask boundaries, 3D lifted surface points, and optional Global Scene Axes.
Works in both single-view and multi-view modes and accepts an edit only when exact pixel-level
occlusion-aware Mask IoU improves without losing 3D point containment.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from ...program.mesh import matrix_quaternion
from ..geometry.axis import category_snap_deg, nearest_axis_delta_rad
from ..geometry.transforms import EDGES, box_corners, box_rotation, project_points
from .alignment import (
    OCCLUSION_MARGIN,
    _masks_by_frame,
    inside_share,
    object_points,
    silhouette,
)

MAX_VIEWS_PER_OBJ = 4
MIN_IOU_GAIN = 0.015
VOLUME_BOUNDS = (0.55, 1.80)


def _exact_view_iou(box: dict[str, Any], mask: np.ndarray, frame: int, geometry: dict[str, np.ndarray]) -> float | None:
    outline, near = silhouette(box, geometry["K"][frame], geometry["c2w"][frame], mask.shape)
    if outline is None or int(mask.sum()) < 32:
        return None
    depth = geometry["depth"][frame]
    occluded = geometry["valid"][frame] & (depth < near * (1.0 - OCCLUSION_MARGIN)) & (~mask)
    visible = outline & (~occluded)
    union = int((visible | mask).sum())
    if union <= 0:
        return None
    return float(int((visible & mask).sum()) / union)


def _mean_mask_iou(
    box: dict[str, Any],
    frame_masks: dict[int, np.ndarray],
    geometry: dict[str, np.ndarray],
) -> float | None:
    vals = []
    for f, m in frame_masks.items():
        iou = _exact_view_iou(box, m, f, geometry)
        if iou is not None:
            vals.append(iou)
    return float(np.mean(vals)) if vals else None


def _prepare_view_contour(
    mask: np.ndarray,
    frame: int,
    geometry: dict[str, np.ndarray],
    border_px: int = 3,
) -> dict[str, Any] | None:
    ys, xs = np.nonzero(mask)
    if len(ys) < 48:
        return None
    h, w = mask.shape
    u0, u1 = int(xs.min()), int(xs.max())
    v0, v1 = int(ys.min()), int(ys.max())
    mw = max(float(u1 - u0 + 1), 4.0)
    mh = max(float(v1 - v0 + 1), 4.0)

    depth = geometry["depth"][frame]
    valid = geometry["valid"][frame].astype(bool) & np.isfinite(depth) & (depth > 0.05)
    m_depths = depth[mask & valid]
    if len(m_depths) < 12:
        return None
    near_z = float(np.percentile(m_depths, 15))
    occluded = valid & (depth < near_z * (1.0 - OCCLUSION_MARGIN)) & (~mask)

    # Check which bbox sides are clean object boundaries (not image-clipped and not occluded)
    def _side_clear(y_a: int, y_b: int, x_a: int, x_b: int) -> bool:
        y_a, y_b = max(0, y_a), min(h, y_b)
        x_a, x_b = max(0, x_a), min(w, x_b)
        if y_b <= y_a or x_b <= x_a:
            return False
        strip = occluded[y_a:y_b, x_a:x_b]
        return float(strip.mean()) < 0.35

    clear_left = (u0 >= border_px) and _side_clear(v0, v1 + 1, u0 - 4, u0)
    clear_right = (u1 <= w - 1 - border_px) and _side_clear(v0, v1 + 1, u1 + 1, u1 + 5)
    clear_top = (v0 >= border_px) and _side_clear(v0 - 4, v0, u0, u1 + 1)
    clear_bottom = (v1 <= h - 1 - border_px) and _side_clear(v1 + 1, v1 + 5, u0, u1 + 1)

    edt_out = ndimage.distance_transform_edt(~mask).astype(np.float32)

    return {
        "frame": int(frame),
        "K": np.asarray(geometry["K"][frame], dtype=np.float64),
        "c2w": np.asarray(geometry["c2w"][frame], dtype=np.float64),
        "hw": (h, w),
        "bbox": (float(u0), float(u1), float(v0), float(v1)),
        "size": (mw, mh),
        "clear": (clear_left, clear_right, clear_top, clear_bottom),
        "occluded": occluded,
        "edt_out": edt_out,
    }


def _optimize_single_box(
    base_box: dict[str, Any],
    category: str,
    frame_masks: dict[int, np.ndarray],
    points_3d: np.ndarray,
    geometry: dict[str, np.ndarray],
    *,
    scene_axes: tuple[float, ...] | list[float] = (),
    axis_weight: float = 0.65,
    min_iou_gain: float = MIN_IOU_GAIN,
) -> tuple[dict[str, Any], dict[str, Any]]:
    views_info = []
    for f, m in list(frame_masks.items())[:MAX_VIEWS_PER_OBJ]:
        vc = _prepare_view_contour(m, f, geometry)
        if vc is not None:
            views_info.append(vc)
    if not views_info:
        return base_box, {"accepted": False, "reason": "no_usable_contour_views"}

    before_iou = _mean_mask_iou(base_box, frame_masks, geometry)
    if before_iou is None:
        return base_box, {"accepted": False, "reason": "box_not_projectable"}

    pos0 = np.asarray(base_box["translation"], dtype=np.float64)
    scale0 = np.asarray(base_box["scale"], dtype=np.float64)
    R0 = box_rotation(base_box)
    yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))

    pts_sub = points_3d
    if len(pts_sub) > 240:
        idx = np.linspace(0, len(pts_sub) - 1, 240, dtype=int)
        pts_sub = pts_sub[idx]
    before_inside = inside_share(base_box, pts_sub) if len(pts_sub) >= 20 else None

    snap_deg = category_snap_deg(category) if scene_axes else 0.0
    already_aligned = bool(
        scene_axes and snap_deg > 0.0 and abs(math.degrees(nearest_axis_delta_rad(yaw0, scene_axes))) <= 2.5
    )

    pos_lim = float(np.clip(0.30 * max(scale0[0], scale0[1]), 0.08, 0.45))
    scale_lim = 0.28
    yaw_lim = math.radians(2.0 if already_aligned else 12.0)
    bounds = np.array([pos_lim, pos_lim, scale_lim, scale_lim, yaw_lim], dtype=np.float64)

    def _make_box(x: np.ndarray) -> dict[str, Any]:
        dx, dy, dsx, dsy, dyaw = x
        new_yaw = yaw0 + dyaw
        c, s = math.cos(new_yaw), math.sin(new_yaw)
        R_new = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        new_t = pos0 + np.array([dx, dy, 0.0], dtype=np.float64)
        new_s = np.array(
            [
                max(0.04, scale0[0] * (1.0 + dsx)),
                max(0.04, scale0[1] * (1.0 + dsy)),
                scale0[2],
            ],
            dtype=np.float64,
        )
        return {
            "translation": new_t.tolist(),
            "rotation": [float(v) for v in matrix_quaternion(R_new)],
            "scale": new_s.tolist(),
        }

    def _residuals(x: np.ndarray) -> np.ndarray:
        cand = _make_box(x)
        corners = box_corners(cand)
        mids = 0.5 * (corners[EDGES[:, 0]] + corners[EDGES[:, 1]])
        sample_pts = np.vstack([corners, mids])  # 20 points
        res: list[float] = []

        for vc in views_info:
            uv, z = project_points(sample_pts, vc["K"], vc["c2w"])
            if np.any(z <= 0.05) or not np.isfinite(uv).all():
                res.extend([12.0] * 8)
                continue
            c_uv = uv[:8]
            pu0, pu1 = float(c_uv[:, 0].min()), float(c_uv[:, 0].max())
            pv0, pv1 = float(c_uv[:, 1].min()), float(c_uv[:, 1].max())
            mu0, mu1, mv0, mv1 = vc["bbox"]
            mw, mh = vc["size"]
            cl, cr, ct, cb = vc["clear"]

            # Bbox boundary residuals on verified unoccluded sides
            res.append((pu0 - mu0) / mw * 3.0 if cl else 0.0)
            res.append((pu1 - mu1) / mw * 3.0 if cr else 0.0)
            res.append((pv0 - mv0) / mh * 2.0 if ct else 0.0)
            res.append((pv1 - mv1) / mh * 2.0 if cb else 0.0)

            # Outside-mask EDT penalty on non-occluded projected corners/midpoints
            h, w = vc["hw"]
            ui = np.clip(np.rint(uv[:, 0]).astype(int), 0, w - 1)
            vi = np.clip(np.rint(uv[:, 1]).astype(int), 0, h - 1)
            occ = vc["occluded"][vi, ui]
            dists = np.where(occ, 0.0, vc["edt_out"][vi, ui])
            norm = max(mw, mh)
            res.append(float(np.mean(dists)) / norm * 2.5)
            res.append(float(np.max(dists)) / norm * 1.2)

        # 3D point containment + tightness (anchors depth ambiguity in single-view!)
        if len(pts_sub) >= 20:
            R_c = box_rotation(cand)
            local = (pts_sub - np.asarray(cand["translation"], dtype=np.float64)) @ R_c
            half_xy = np.asarray(cand["scale"][:2], dtype=np.float64) * 0.5
            outside = np.maximum(np.abs(local[:, :2]) - half_xy[None, :], 0.0)
            # Strong pull to keep 3D surface points inside box
            res.append(float(np.sqrt(np.mean(outside[:, 0] ** 2))) / max(half_xy[0], 0.05) * 4.0)
            res.append(float(np.sqrt(np.mean(outside[:, 1] ** 2))) / max(half_xy[1], 0.05) * 4.0)
            # Gentle pull against excessive unused margin on visible axes
            span96 = np.percentile(np.abs(local[:, :2]), 96, axis=0)
            excess = np.maximum(half_xy - span96 * 1.15, 0.0)
            res.append(float(excess[0] / max(half_xy[0], 0.05)) * 0.6)
            res.append(float(excess[1] / max(half_xy[1], 0.05)) * 0.6)

        # Global Scene Axis soft yaw regularization
        if scene_axes and snap_deg > 0.0:
            delta_ax = nearest_axis_delta_rad(yaw0 + float(x[4]), scene_axes)
            res.append(float(axis_weight * delta_ax / math.radians(10.0)))

        # Mild trust-region step regularization
        res.extend((0.18 * (x / np.maximum(bounds, 1e-6))).tolist())
        return np.asarray(res, dtype=np.float64)

    opt = least_squares(
        _residuals,
        np.zeros(5, dtype=np.float64),
        bounds=(-bounds, bounds),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=40,
    )
    cand_box = _make_box(opt.x)
    after_iou = _mean_mask_iou(cand_box, frame_masks, geometry)
    if after_iou is None:
        return base_box, {"accepted": False, "reason": "candidate_not_projectable"}

    after_inside = inside_share(cand_box, pts_sub) if len(pts_sub) >= 20 else None
    vol_ratio = float(np.prod(cand_box["scale"]) / max(float(np.prod(scale0)), 1e-9))

    inside_ok = (before_inside is None or after_inside is None) or (after_inside >= before_inside - 0.05)
    vol_ok = VOLUME_BOUNDS[0] <= vol_ratio <= VOLUME_BOUNDS[1]
    iou_ok = after_iou >= before_iou + min_iou_gain
    accepted = bool(iou_ok and inside_ok and vol_ok)

    reason = (
        "kept"
        if accepted
        else (
            "iou_gain_below_threshold"
            if not iou_ok
            else ("points_inside_dropped" if not inside_ok else "volume_out_of_bounds")
        )
    )
    return (cand_box if accepted else base_box), {
        "accepted": accepted,
        "reason": reason,
        "iou_before": round(before_iou, 4),
        "iou_after": round(after_iou, 4),
        "points_inside_before": None if before_inside is None else round(before_inside, 4),
        "points_inside_after": None if after_inside is None else round(after_inside, 4),
        "volume_ratio": round(vol_ratio, 3),
        "nfev": int(opt.nfev),
    }


def fit_contours(
    state: dict[str, Any],
    scene: dict[str, Any],
    mask_rows: dict[str, list[int]],
    masks: dict[str, Any] | None,
    geometry: dict[str, np.ndarray],
    *,
    scores: dict[str, dict[str, Any]] | None = None,
    scene_axes: tuple[float, ...] | list[float] = (),
    max_objects: int = 10,
    min_iou_gain: float = MIN_IOU_GAIN,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 0-token 2D mask/depth contour alignment on upright objects whose masks can be tightened.

    Returns ``(updated_state, report)``. Does not mutate ``state``.
    """
    if masks is None or len(masks.get("frames", [])) == 0:
        return state, {"accepted": False, "objects": [], "accepted_count": 0}

    shape = tuple(int(v) for v in masks["shape"])
    actual_by_id = {str(o["id"]): o for o in scene.get("objects", [])}
    candidate = deepcopy(state)
    prog_objs = candidate["program"].get("objects", [])

    # Prioritize objects with lowest mask coverage/tightness first
    ranked: list[tuple[float, dict[str, Any], list[int]]] = []
    for p_obj in prog_objs:
        oid = str(p_obj["id"])
        if p_obj.get("orientation_mode", "upright") != "upright":
            continue
        if oid not in actual_by_id:
            continue
        rows = [r for sid in p_obj.get("source_ids", []) for r in mask_rows.get(sid, [])]
        if not rows:
            continue
        sc = (scores or {}).get(oid) or {}
        cov = float(sc.get("coverage") or 0.0)
        tight = float(sc.get("tightness") or 0.0)
        # Skip boxes that already fit nearly perfectly
        if cov >= 0.90 and tight >= 0.85:
            continue
        priority = min(cov, tight)
        ranked.append((priority, p_obj, rows))

    ranked.sort(key=lambda item: item[0])
    report_items: list[dict[str, Any]] = []
    accepted_count = 0

    for _, p_obj, rows in ranked[:max_objects]:
        oid = str(p_obj["id"])
        frame_masks = _masks_by_frame(rows, masks, shape)
        if not frame_masks:
            continue
        pts_3d = object_points(rows, masks, geometry, max_masks=MAX_VIEWS_PER_OBJ, cap=400)
        current_box = {k: actual_by_id[oid][k] for k in ("translation", "rotation", "scale")}
        new_box, info = _optimize_single_box(
            current_box,
            str(p_obj.get("category") or ""),
            frame_masks,
            pts_3d,
            geometry,
            scene_axes=scene_axes,
            min_iou_gain=min_iou_gain,
        )
        if info.get("accepted"):
            p_obj["box"] = new_box
            accepted_count += 1
        report_items.append({"object_id": oid, **info})

    return candidate, {
        "accepted": accepted_count > 0,
        "accepted_count": accepted_count,
        "objects": report_items,
    }
