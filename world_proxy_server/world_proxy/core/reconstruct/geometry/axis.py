"""Global horizontal scene axis (Manhattan dominant yaw) estimation and category-aware soft yaw snapping.

Estimates the dominant horizontal structural orientation ``theta_0 in [0, pi/2)`` from:
1. Local vertical surface normals derived from depth maps (weighted 3x on SAM 3 ``wall`` pixels);
2. Optional rigid furniture / structure OBB orientations as reinforcement.

Provides soft category-aware yaw snapping so architectural furniture aligns cleanly with room walls
while free-standing/organic entities (trees, people, vehicles, plants) keep unconstrained headings.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...program.mesh import matrix_quaternion
from .transforms import box_rotation

STRONG_ALIGN_CATEGORIES = frozenset(
    {
        "desk",
        "table",
        "dining table",
        "coffee table",
        "cabinet",
        "shelf",
        "bookshelf",
        "bookcase",
        "sofa",
        "couch",
        "bed",
        "wardrobe",
        "dresser",
        "counter",
        "kitchen counter",
        "island",
        "refrigerator",
        "fridge",
        "monitor",
        "tv",
        "television",
        "whiteboard",
        "blackboard",
        "bench",
        "door",
        "window",
        "building",
        "building_structure",
        "wall",
        "column",
        "pillar",
        "pier",
        "pilaster",
    }
)

SOFT_ALIGN_CATEGORIES = frozenset(
    {
        "chair",
        "office chair",
        "armchair",
        "stool",
        "nightstand",
        "printer",
        "microwave",
        "washing machine",
        "box",
        "storage box",
        "drawer",
    }
)

FREE_YAW_CATEGORIES = frozenset(
    {
        "tree",
        "bush",
        "hedge",
        "vegetation",
        "potted plant",
        "plant",
        "flower",
        "person",
        "human",
        "animal",
        "car",
        "vehicle",
        "truck",
        "bus",
        "bicycle",
        "motorcycle",
        "bottle",
        "cup",
        "mug",
        "bowl",
        "lamp",
        "floor lamp",
        "street lamp",
        "pole",
        "trash can",
        "bag",
        "backpack",
    }
)


def category_snap_deg(
    category: str,
    *,
    strong_deg: float = 18.0,
    soft_deg: float = 10.0,
) -> float:
    """Return the maximum yaw snap tolerance (degrees) for a semantic category; 0.0 means free yaw."""
    cat = str(category or "").strip().lower()
    if not cat or cat in FREE_YAW_CATEGORIES:
        return 0.0
    if cat in STRONG_ALIGN_CATEGORIES:
        return float(strong_deg)
    if cat in SOFT_ALIGN_CATEGORIES:
        return float(soft_deg)
    # Word-level match for compound labels like "wooden desk" or "office cabinet"
    tokens = set(cat.replace("_", " ").replace("-", " ").split())
    if tokens & FREE_YAW_CATEGORIES:
        return 0.0
    if tokens & STRONG_ALIGN_CATEGORIES:
        return float(strong_deg)
    if tokens & SOFT_ALIGN_CATEGORIES:
        return float(soft_deg)
    return float(soft_deg)


def nearest_axis_delta_rad(yaw_rad: float, axes_rad: list[float] | tuple[float, ...]) -> float:
    """Shortest signed angular step (in [-pi/4, pi/4]) from ``yaw_rad`` to any axis (modulo 90 deg)."""
    if not axes_rad:
        return 0.0
    best = 0.0
    best_abs = float("inf")
    for ax in axes_rad:
        d = ((float(ax) - float(yaw_rad) + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        if abs(d) < best_abs:
            best_abs = abs(d)
            best = d
    return best


def _wall_mask_by_frame(masks: dict[str, Any] | None, shape: tuple[int, int]) -> dict[int, np.ndarray]:
    if masks is None or len(masks.get("frames", [])) == 0:
        return {}
    from ..proposals.lifting import unpack_masks

    labels = [str(x).lower() for x in masks.get("labels", [])]
    wall_lids = {i for i, lab in enumerate(labels) if lab == "wall"}
    if not wall_lids:
        return {}
    frames = np.asarray(masks["frames"], dtype=np.int32)
    lids = np.asarray(masks["label_ids"], dtype=np.int32)
    keep = np.asarray([int(l) in wall_lids for l in lids], dtype=bool)
    if not np.any(keep):
        return {}
    idx = np.flatnonzero(keep)
    unpacked = unpack_masks(masks["masks"][idx], tuple(int(v) for v in masks["shape"]))
    out: dict[int, np.ndarray] = {}
    for f, m in zip(frames[idx].tolist(), unpacked):
        if m.shape != shape:
            continue
        out[int(f)] = m if int(f) not in out else (out[int(f)] | m)
    return out


def estimate_scene_axis(
    geometry: dict[str, np.ndarray],
    masks: dict[str, Any] | None = None,
    boxes: list[dict[str, Any]] | None = None,
    *,
    stride: int = 3,
    vertical_nz_max: float = 0.22,
    depth_jump_rel: float = 0.06,
) -> dict[str, Any]:
    """Estimate dominant horizontal scene axis ``theta_0 in [0, pi/2)`` in canonical Z-up coordinates.

    Combines vertical depth-map surface normals (boosted on SAM 3 wall masks) and optional rigid OBB votes.
    """
    n_frames = len(geometry["depth"])
    h, w = geometry["depth"].shape[1:]
    wall_by_f = _wall_mask_by_frame(masks, (h, w))

    angles_all: list[np.ndarray] = []
    weights_all: list[np.ndarray] = []

    step = max(1, int(stride))
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    gh, gw = yy.shape
    if gh >= 3 and gw >= 3:
        view_indices = np.linspace(0, n_frames - 1, min(n_frames, 8), dtype=int)
        for f in view_indices:
            d_full = np.asarray(geometry["depth"][f], dtype=np.float64)
            v_full = np.asarray(geometry["valid"][f], dtype=bool)
            d = d_full[yy, xx]
            v = v_full[yy, xx] & np.isfinite(d) & (d > 0.15) & (d < 30.0)
            if int(v.sum()) < 30:
                continue

            K_inv = np.linalg.inv(np.asarray(geometry["K"][f], dtype=np.float64))
            c2w = np.asarray(geometry["c2w"][f], dtype=np.float64)
            rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(np.float64) @ K_inv.T
            pts_cam = rays * d[:, :, None]
            pts_w = pts_cam @ c2w[:3, :3].T + c2w[:3, 3]

            # Central finite differences on grid
            du = pts_w[1:-1, 2:, :] - pts_w[1:-1, :-2, :]
            dv = pts_w[2:, 1:-1, :] - pts_w[:-2, 1:-1, :]
            n = np.cross(du, dv)
            n_norm = np.linalg.norm(n, axis=-1)

            d_mid = d[1:-1, 1:-1]
            ok = (
                v[1:-1, 1:-1]
                & v[1:-1, 2:]
                & v[1:-1, :-2]
                & v[2:, 1:-1]
                & v[:-2, 1:-1]
                & (n_norm > 1e-6)
                & (np.abs(d[1:-1, 2:] - d_mid) < depth_jump_rel * d_mid)
                & (np.abs(d[1:-1, :-2] - d_mid) < depth_jump_rel * d_mid)
                & (np.abs(d[2:, 1:-1] - d_mid) < depth_jump_rel * d_mid)
                & (np.abs(d[:-2, 1:-1] - d_mid) < depth_jump_rel * d_mid)
            )
            if not np.any(ok):
                continue

            n_unit = n[ok] / n_norm[ok, None]
            vertical = np.abs(n_unit[:, 2]) < vertical_nz_max
            if not np.any(vertical):
                continue
            nv = n_unit[vertical]
            phi = np.mod(np.arctan2(nv[:, 1], nv[:, 0]), math.pi / 2.0)

            w_grid = np.ones((gh - 2, gw - 2), dtype=np.float64)
            if int(f) in wall_by_f:
                w_sub = wall_by_f[int(f)][yy[1:-1, 1:-1], xx[1:-1, 1:-1]]
                w_grid = np.where(w_sub, 3.0, 1.0)
            wv = w_grid[ok][vertical]

            angles_all.append(phi)
            weights_all.append(wv)

    # Optional rigid OBB votes (reinforce when few vertical walls are visible)
    if boxes:
        box_angles: list[float] = []
        box_weights: list[float] = []
        for b in boxes:
            cat = str(b.get("category", "")).lower()
            if category_snap_deg(cat) <= 0.0:
                continue
            try:
                R = box_rotation(b)
                sx, sy = float(b["scale"][0]), float(b["scale"][1])
                yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
                box_angles.append(yaw % (math.pi / 2.0))
                # Weight proportional to horizontal footprint (capped so walls remain primary)
                box_weights.append(min(80.0, max(10.0, 40.0 * sx * sy)))
            except Exception:
                continue
        if box_angles:
            angles_all.append(np.asarray(box_angles, dtype=np.float64))
            weights_all.append(np.asarray(box_weights, dtype=np.float64))

    if not angles_all:
        return {
            "yaw_rad": 0.0,
            "yaw_deg": 0.0,
            "axes_rad": [0.0, math.pi / 2.0],
            "confidence": 0.0,
            "samples": 0,
            "source": "fallback_zero",
        }

    phi_cat = np.concatenate(angles_all)
    w_cat = np.concatenate(weights_all)
    total_w = float(w_cat.sum())
    if total_w <= 1e-8 or len(phi_cat) < 20:
        return {
            "yaw_rad": 0.0,
            "yaw_deg": 0.0,
            "axes_rad": [0.0, math.pi / 2.0],
            "confidence": 0.0,
            "samples": int(len(phi_cat)),
            "source": "insufficient_samples",
        }

    # 1-degree circular histogram over [0, 90) degrees
    deg = np.degrees(phi_cat)
    hist, _ = np.histogram(deg, bins=90, range=(0.0, 90.0), weights=w_cat)
    # Circular Gaussian smoothing (sigma = 2.0 deg)
    k_idx = np.arange(-6, 7)
    kernel = np.exp(-0.5 * (k_idx / 2.0) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([hist[-6:], hist, hist[:6]])
    smooth = np.convolve(padded, kernel, mode="valid")
    peak_bin = int(np.argmax(smooth))
    peak_rad = math.radians(peak_bin + 0.5)

    # Local 4x circular mean within +-7 deg of peak (exact mod pi/2 mean)
    delta = ((phi_cat - peak_rad + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    in_peak = np.abs(delta) <= math.radians(7.0)
    if np.any(in_peak):
        a4 = 4.0 * phi_cat[in_peak]
        ww = w_cat[in_peak]
        theta_0 = (0.25 * math.atan2(float((ww * np.sin(a4)).sum()), float((ww * np.cos(a4)).sum()))) % (math.pi / 2.0)
    else:
        theta_0 = peak_rad % (math.pi / 2.0)

    # Confidence from weight concentration within +-10 deg vs uniform baseline (20/90 = 0.222)
    delta_final = ((phi_cat - theta_0 + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
    inlier_frac = float(w_cat[np.abs(delta_final) <= math.radians(10.0)].sum() / total_w)
    conf = float(np.clip((inlier_frac - 0.222) / (0.65 - 0.222), 0.0, 1.0))

    return {
        "yaw_rad": round(float(theta_0), 6),
        "yaw_deg": round(float(math.degrees(theta_0)), 3),
        "axes_rad": [float(theta_0), float(theta_0 + math.pi / 2.0)],
        "confidence": round(conf, 4),
        "samples": int(len(phi_cat)),
        "source": "wall_depth_normals" if wall_by_f else "depth_normals",
    }


def snap_box_to_axes(
    box: dict[str, Any],
    category: str,
    scene_axes: list[float] | tuple[float, ...],
    *,
    strong_deg: float = 18.0,
    soft_deg: float = 10.0,
) -> tuple[dict[str, Any], bool]:
    """Soft-snap an upright box's yaw to the nearest dominant scene axis when within category tolerance.

    Returns ``(updated_box, snapped_bool)``. Does not mutate ``box``.
    """
    if not scene_axes:
        return dict(box), False
    limit_deg = category_snap_deg(category, strong_deg=strong_deg, soft_deg=soft_deg)
    if limit_deg <= 0.0:
        return dict(box), False

    R = box_rotation(box)
    # Only snap boxes that are approximately upright
    if abs(float(R[2, 2])) < 0.90:
        return dict(box), False
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    delta = nearest_axis_delta_rad(yaw, scene_axes)
    if abs(math.degrees(delta)) > limit_deg:
        return dict(box), False

    new_yaw = yaw + delta
    c, s = math.cos(new_yaw), math.sin(new_yaw)
    R_new = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    out = dict(box)
    out["rotation"] = [float(v) for v in matrix_quaternion(R_new)]
    return out, True
