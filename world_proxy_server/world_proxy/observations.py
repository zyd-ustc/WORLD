"""Associate same-camera or multi-angle observations, register camera poses, and fuse 3D entities."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, sobel, uniform_filter

_SEMANTIC_GROUPS: tuple[set[str], ...] = (
    {"table", "desk", "office_desk", "office_table", "workbench", "dining_table", "coffee_table", "bar_table", "桌子", "办公桌", "书桌", "工作台", "吧台桌", "桌面"},
    {"chair", "office_chair", "swivel_chair", "armchair", "stool", "barstool", "seat", "椅子", "办公椅", "转椅", "座椅", "凳子", "高脚凳"},
    {"bench", "sofa", "couch", "loveseat", "长凳", "座椅长凳", "沙发"},
    {"planter", "flower_box", "plant_box", "pot", "花槽", "花箱", "花盆"},
    {"bottle", "water_bottle", "thermos", "flask", "水瓶", "瓶子", "矿泉水瓶", "保温杯"},
    {"cup", "mug", "glass", "水杯", "杯子", "马克杯", "玻璃杯"},
    {"partition", "glass_partition", "glass_door", "door", "folding_door", "divider", "screen_wall", "隔断", "玻璃隔断", "玻璃门", "门", "折叠门"},
    {"poster", "board", "display_board", "bulletin_board", "sign", "painting", "frame", "海报", "展示板", "宣传栏", "挂画", "指示牌"},
    {"monitor", "display", "screen", "laptop", "computer", "显示器", "屏幕", "电脑", "笔记本"},
    {"cabinet", "shelf", "bookshelf", "locker", "drawer", "counter", "柜子", "书架", "储物柜", "文件柜", "吧台"},
    {"box", "carton", "crate", "package", "箱子", "纸箱", "盒子"},
    {"lamp", "light", "desk_lamp", "floor_lamp", "台灯", "落地灯", "灯"},
    {"plant", "potted_plant", "tree", "potted_tree", "vase", "盆栽", "绿植", "植物", "花瓶"},
    {"railing", "balustrade", "handrail", "parapet", "栏杆", "护栏", "扶手", "矮墙"},
)


def _norm_token(text: str) -> str:
    return re.sub(r"[\s\-]+", "_", (text or "").strip().lower())


def _semantic_compatible(sem_a: str, lbl_a: str, sem_b: str, lbl_b: str) -> bool:
    tokens_a = {_norm_token(sem_a), _norm_token(lbl_a)} - {""}
    tokens_b = {_norm_token(sem_b), _norm_token(lbl_b)} - {""}
    if tokens_a & tokens_b:
        return True
    for grp in _SEMANTIC_GROUPS:
        if (tokens_a & grp) and (tokens_b & grp):
            return True
    return False


_GENERIC_ID_PREFIXES = {"", "obj", "object", "det", "ent", "entity", "item", "residual", "sam", "mask", "p1", "p2", "p3"}


def _id_stem(raw_id: str, semantic: str) -> str:
    sem_clean = re.sub(r"[^a-zA-Z0-9]+", "_", (semantic or "").lower()).strip("_")
    sem_clean = re.sub(r"(?:_\d+|_x)+$", "", sem_clean)
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (raw_id or semantic or "obj").lower()).strip("_")
    cleaned = re.sub(r"(?:_\d+|_x)+$", "", cleaned)
    if cleaned in _GENERIC_ID_PREFIXES and sem_clean and sem_clean[0].isalpha():
        cleaned = sem_clean
    if not cleaned or not cleaned[0].isalpha():
        cleaned = sem_clean if (sem_clean and sem_clean[0].isalpha()) else f"obj_{cleaned}"
    return cleaned[:20] or "obj"


def _mint_unique_id(stem: str, used: set[str]) -> str:
    idx = 1
    while True:
        cand = f"{stem}_{idx:02d}"
        if cand not in used:
            used.add(cand)
            return cand
        idx += 1


def check_view(previous: np.ndarray, current: np.ndarray) -> None:
    """Verify two photographs share the same static camera pose and resolution."""
    if previous.shape != current.shape:
        raise ValueError("图片比例或分辨率改变，请使用同机位、同焦距照片")

    h, w = previous.shape[:2]
    try:
        import cv2  # type: ignore[import-not-found]

        a, b = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (previous, current)]
        points = cv2.goodFeaturesToTrack(a, 400, 0.01, 8)
        if points is not None and len(points) >= 12:
            moved, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
            stable = (status.ravel() == 1) & (np.linalg.norm((moved - points)[:, 0], axis=1) < 5.0)
            xy = points[stable, 0]
            if len(xy) >= 10 and np.ptp(xy[:, 0]) > w * 0.30 and np.ptp(xy[:, 1]) > h * 0.30:
                return
    except ImportError:
        pass

    # Fallback for smooth indoor walls or environments without OpenCV:
    # verify that upper/peripheral static room background remains aligned while allowing local object edits.
    diff = np.abs(previous.astype(np.float32) - current.astype(np.float32)).mean(axis=2)
    border = np.zeros((h, w), dtype=bool)
    border[: max(8, int(h * 0.28)), :] = True
    border[:, : max(8, int(w * 0.12))] = True
    border[:, min(w - 1, int(w * 0.88)) :] = True

    border_unchanged = float(np.mean(diff[border] < 14.0))
    global_unchanged = float(np.mean(diff < 18.0))
    if border_unchanged >= 0.70 and global_unchanged >= 0.55:
        return

    raise ValueError("无法确认同机位背景，请保持相机和焦距不变；原世界未修改")


def _bbox_metrics(box_old: list[int], box_new: list[int]) -> tuple[float, float, float, float]:
    a = np.asarray(box_old, dtype=np.float32)
    b = np.asarray(box_new, dtype=np.float32)
    inter_wh = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = float(inter_wh[0] * inter_wh[1])
    area_a = float(max(1.0, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
    iou = inter / max(1.0, area_a + area_b - inter)
    old_in_new = inter / area_a
    new_in_old = inter / area_b
    cx_shift = abs(0.5 * (a[0] + a[2]) - 0.5 * (b[0] + b[2])) / 1000.0
    return iou, old_in_new, new_in_old, cx_shift


def associate(detections: list[Any], entities: dict[str, Any]) -> dict[str, str]:
    """Match new detections to persistent world entity IDs and mint clean IDs for new objects.

    Handles both symmetric overlap and occlusion-reveal / partial-occlusion cases
    (e.g., removing an occluder reveals table legs so the table's bbox/mask expands downward
    while still containing the previously visible tabletop).
    Returns a map ``{entity_id: match_reason}``.
    """
    used = set(entities.keys())
    pairs: list[tuple[float, int, str, str]] = []

    for i, det in enumerate(detections):
        for eid, ent in entities.items():
            if not ent.bbox_norm or not _semantic_compatible(ent.semantic, ent.label, det.semantic, det.label):
                continue

            b_iou, b_old_in_new, b_new_in_old, cx_shift = _bbox_metrics(ent.bbox_norm, det.bbox_norm)
            m_iou = 0.0
            m_old_in_new = 0.0
            m_new_in_old = 0.0
            if (
                det.mask is not None
                and ent.entity_mask is not None
                and det.mask.shape == ent.entity_mask.shape
                and np.any(det.mask)
                and np.any(ent.entity_mask)
            ):
                inter = float(np.count_nonzero(det.mask & ent.entity_mask))
                old_n = float(max(1, np.count_nonzero(ent.entity_mask)))
                new_n = float(max(1, np.count_nonzero(det.mask)))
                m_iou = inter / max(1.0, old_n + new_n - inter)
                m_old_in_new = inter / old_n
                m_new_in_old = inter / new_n

            best_iou = max(b_iou, m_iou)
            old_cov = max(b_old_in_new, m_old_in_new)
            new_cov = max(b_new_in_old, m_new_in_old)

            if best_iou >= 0.30:
                score = best_iou + 0.15 * max(old_cov, new_cov)
                pairs.append((score, i, eid, "overlap"))
            elif max(old_cov, new_cov) >= 0.58 and cx_shift <= 0.24 and best_iou >= 0.12:
                # Previously truncated/occluded object revealed (e.g. desk legs uncovered)
                # or existing object partially occluded by a newly placed foreground object.
                score = 0.30 + 0.45 * max(old_cov, new_cov) - 0.2 * cx_shift
                pairs.append((score, i, eid, "containment"))

    matched_det: dict[int, tuple[str, str]] = {}
    claimed_ent: set[str] = set()
    for _, i, eid, reason in sorted(pairs, key=lambda x: x[0], reverse=True):
        if i not in matched_det and eid not in claimed_ent:
            matched_det[i] = (eid, reason)
            claimed_ent.add(eid)

    reasons: dict[str, str] = {}
    for i, det in enumerate(detections):
        if i in matched_det:
            eid, reason = matched_det[i]
            det.entity_id = eid
            reasons[eid] = reason
        else:
            stem = _id_stem(det.entity_id, det.semantic)
            det.entity_id = _mint_unique_id(stem, used)
            reasons[det.entity_id] = "new"
    return reasons


def classify_entity_updates(
    detections: list[Any],
    previous_entities: dict[str, Any],
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
) -> dict[str, str]:
    """Classify each matched entity into ``unchanged``, ``part_revealed``, or ``revised``.

    Crucially excludes pixels covered by *other* foreground masks (such as a newly placed
    bottle sitting on top of an unchanged desk) so placing a second bottle on a desk does
    NOT falsely mark the desk itself as modified.
    """
    h, w = curr_rgb.shape[:2]
    pixel_diff = np.abs(curr_rgb.astype(np.float32) - prev_rgb.astype(np.float32)).mean(axis=2) > 24.0

    det_masks: dict[str, np.ndarray] = {}
    for d in detections:
        if d.mask is not None and d.mask.shape == (h, w):
            det_masks[d.entity_id] = d.mask
        else:
            x1, y1, x2, y2 = d.bbox_px
            m = np.zeros((h, w), dtype=bool)
            m[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
            det_masks[d.entity_id] = m

    status_by_id: dict[str, str] = {}
    for d in detections:
        eid = d.entity_id
        if eid not in previous_entities:
            status_by_id[eid] = "added"
            continue
        old_ent = previous_entities[eid]
        new_m = det_masks[eid]

        other_fg = np.zeros((h, w), dtype=bool)
        for other_id, om in det_masks.items():
            if other_id != eid:
                other_fg |= om
        for other_id, pe in previous_entities.items():
            if other_id != eid and pe.entity_mask is not None and pe.entity_mask.shape == (h, w):
                other_fg |= pe.entity_mask

        old_m = old_ent.entity_mask if (old_ent.entity_mask is not None and old_ent.entity_mask.shape == (h, w)) else None
        if old_m is not None and np.any(old_m):
            newly_exposed = new_m & (~old_m) & (~other_fg)
            exposed_ratio = float(np.count_nonzero(newly_exposed)) / float(max(1, np.count_nonzero(old_m)))
            if exposed_ratio >= 0.14:
                status_by_id[eid] = "part_revealed"
                continue

            comparable = (new_m | old_m) & (~other_fg)
            if np.count_nonzero(comparable) >= 20:
                inter = float(np.count_nonzero(new_m & old_m & (~other_fg)))
                union = float(max(1, np.count_nonzero(comparable)))
                clean_iou = inter / union
                own_surface = new_m & old_m & (~other_fg)
                changed_frac = (
                    float(np.mean(pixel_diff[own_surface])) if np.count_nonzero(own_surface) >= 15 else 0.0
                )
                if clean_iou >= 0.80 and changed_frac < 0.12:
                    status_by_id[eid] = "unchanged"
                else:
                    status_by_id[eid] = "revised"
                continue

        # Fallback when prior mask was absent: compare bbox excluding other foreground masks
        x1, y1, x2, y2 = d.bbox_px
        roi_mask = np.zeros((h, w), dtype=bool)
        roi_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
        roi_clean = roi_mask & (~other_fg)
        changed_frac = float(np.mean(pixel_diff[roi_clean])) if np.any(roi_clean) else 0.0
        b_iou, b_old_in_new, _, _ = _bbox_metrics(old_ent.bbox_norm or d.bbox_norm, d.bbox_norm)
        if b_old_in_new >= 0.65 and b_iou < 0.78:
            status_by_id[eid] = "part_revealed"
        elif b_iou >= 0.82 and changed_frac < 0.12:
            status_by_id[eid] = "unchanged"
        else:
            status_by_id[eid] = "revised"

    return status_by_id


def wrap_angle_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def make_observation_thumb(rgb: np.ndarray, width: int = 384, height: int = 288) -> np.ndarray:
    return np.asarray(
        Image.fromarray(rgb).convert("RGB").resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _spherical_feature_strip(
    rgb_arr: np.ndarray,
    fov_deg: float = 60.0,
    pitch_deg: float = 0.0,
    step_deg: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    rgb = rgb_arr.astype(np.float32) / 255.0
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    h, w = gray.shape
    fx = fy = (w * 0.5) / math.tan(math.radians(max(20.0, min(120.0, float(fov_deg))) * 0.5))
    cx, cy = w * 0.5, h * 0.5
    thetas = np.arange(-31.0, 31.0 + 1e-6, step_deg)  # +theta = left
    phis = np.arange(-23.0, 23.0 + 1e-6, step_deg)    # +phi = up
    tt, pp = np.meshgrid(np.radians(thetas), np.radians(phis))
    wx = -np.sin(tt) * np.cos(pp)
    wy = np.sin(pp)
    wz = -np.cos(tt) * np.cos(pp)
    pr = math.radians(float(pitch_deg))
    cp, sp = math.cos(pr), math.sin(pr)
    xc = wx
    yc = wy * cp + wz * sp
    zc = -wy * sp + wz * cp
    u = cx + fx * (xc / np.maximum(-zc, 1e-4))
    v = cy - fy * (yc / np.maximum(-zc, 1e-4))
    valid = (zc < -0.1) & (u >= 2) & (u < w - 3) & (v >= 2) & (v < h - 3)

    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    hp_r = rgb[:, :, 0] - uniform_filter(rgb[:, :, 0], size=19)
    hp_g = rgb[:, :, 1] - uniform_filter(rgb[:, :, 1], size=19)
    hp_b = rgb[:, :, 2] - uniform_filter(rgb[:, :, 2], size=19)
    feat = np.stack([hp_r * 2.0, hp_g * 2.0, hp_b * 2.0, gx * 0.6, gy * 0.6, rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]], axis=-1)
    out = np.zeros((len(phis), len(thetas), feat.shape[-1]), dtype=np.float32)
    for c in range(feat.shape[-1]):
        out[:, :, c] = map_coordinates(feat[:, :, c], [v, u], order=1, mode="nearest")
    return out, valid, step_deg


def _score_spherical_shift(
    f1: np.ndarray, m1: np.ndarray, f2: np.ndarray, m2: np.ndarray, ds_x: int, ds_y: int, min_cols: int
) -> tuple[float, float, float]:
    H, W, _ = f1.shape
    x1_0, x1_1 = max(0, -ds_x), min(W, W - ds_x)
    x2_0, x2_1 = max(0, ds_x), min(W, W + ds_x)
    if x1_1 - x1_0 < min_cols:
        return -1.0, 0.0, 1.0
    y1_0, y1_1 = max(0, -ds_y), min(H, H - ds_y)
    y2_0, y2_1 = max(0, ds_y), min(H, H + ds_y)
    ov = m1[y1_0:y1_1, x1_0:x1_1] & m2[y2_0:y2_1, x2_0:x2_1]
    if int(ov.sum()) < 200:
        return -1.0, 0.0, 1.0
    a = f1[y1_0:y1_1, x1_0:x1_1][ov]
    b = f2[y2_0:y2_1, x2_0:x2_1][ov]
    ha, hb = a[:, :5], b[:, :5]
    na, nb = float(np.linalg.norm(ha)), float(np.linalg.norm(hb))
    tex = min(na, nb) / math.sqrt(len(a))
    if tex < 0.135:
        return -1.0, 0.0, 1.0
    ncc_hp = float((ha * hb).sum() / (na * nb + 1e-6))
    l1_rgb = float(np.abs(a[:, 5:] - b[:, 5:]).mean())
    score = ncc_hp * min(1.0, tex / 0.22) - 0.55 * l1_rgb
    return score, ncc_hp, l1_rgb


def _match_spherical_pair(
    f1: np.ndarray, m1: np.ndarray, f2: np.ndarray, m2: np.ndarray, step_deg: float = 0.5
) -> tuple[float, float, float, float, float]:
    min_cols = int(round(8.0 / step_deg))
    max_sx = int(round(53.0 / step_deg))
    max_sy = int(round(10.0 / step_deg))

    best = (-1.0, 0, 0, 0.0, 1.0)
    # Coarse search every 4 steps (2.0 deg), then fine 1-step (0.5 deg) around top peak
    for ds_x in range(-max_sx, max_sx + 1, 4):
        for ds_y in range(-max_sy, max_sy + 1, 4):
            sc, ncc, l1 = _score_spherical_shift(f1, m1, f2, m2, ds_x, ds_y, min_cols)
            if sc > best[0]:
                best = (sc, ds_x, ds_y, ncc, l1)

    if best[0] > -0.5:
        cx_s, cy_s = best[1], best[2]
        for ds_x in range(max(-max_sx, cx_s - 4), min(max_sx, cx_s + 4) + 1):
            for ds_y in range(max(-max_sy, cy_s - 4), min(max_sy, cy_s + 4) + 1):
                sc, ncc, l1 = _score_spherical_shift(f1, m1, f2, m2, ds_x, ds_y, min_cols)
                if sc > best[0]:
                    best = (sc, ds_x, ds_y, ncc, l1)

    return best[0], -best[1] * step_deg, -best[2] * step_deg, best[3], best[4]


def estimate_incremental_camera_pose(
    current_rgb: np.ndarray,
    current_pitch_deg: float,
    current_fov_deg: float,
    observation_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """Register a new photograph against stored scene observation frames without rejecting multi-angle shots.

    Returns a dict with ``mode`` in ``{"duplicate", "same_view", "panoramic_overlap", "multimodal_estimate"}``.
    """
    cur_thumb = make_observation_thumb(current_rgb)
    if not observation_frames:
        return {
            "mode": "same_view",
            "matched_photo": 1,
            "cam_yaw_deg": 0.0,
            "cam_pos": [0.0, 0.0, 0.0],
            "d_yaw_deg": 0.0,
            "score": 1.0,
            "confidence": 1.0,
        }

    # 1. Exact/near-exact duplicate or static same-camera check against prior frames
    for ref in reversed(observation_frames):
        ref_thumb = ref.get("rgb_small")
        if ref_thumb is None or ref_thumb.shape != cur_thumb.shape:
            continue
        diff = np.abs(cur_thumb.astype(np.float32) - ref_thumb.astype(np.float32)).mean(axis=2)
        if float(diff.mean()) < 1.5 and float(np.percentile(diff, 99)) < 6.0:
            return {
                "mode": "duplicate",
                "matched_photo": int(ref.get("photo", 1)),
                "cam_yaw_deg": float(ref.get("cam_yaw_deg", 0.0)),
                "cam_pos": list(ref.get("cam_pos", [0.0, 0.0, 0.0])),
                "d_yaw_deg": 0.0,
                "score": 1.0,
                "confidence": 1.0,
            }
        # Static-camera check (upper & side room periphery unchanged while foreground objects change)
        th, tw = diff.shape
        border = np.zeros((th, tw), dtype=bool)
        border[: int(th * 0.28), :] = True
        border[:, : int(tw * 0.12)] = True
        border[:, int(tw * 0.88) :] = True
        if float(np.mean(diff[border] < 14.0)) >= 0.70 and float(np.mean(diff < 18.0)) >= 0.52:
            return {
                "mode": "same_view",
                "matched_photo": int(ref.get("photo", 1)),
                "cam_yaw_deg": float(ref.get("cam_yaw_deg", 0.0)),
                "cam_pos": list(ref.get("cam_pos", [0.0, 0.0, 0.0])),
                "d_yaw_deg": 0.0,
                "score": 0.95,
                "confidence": 0.95,
            }

    # 2. Multi-angle spherical textured registration against all stored observation frames
    f_cur, m_cur, step_deg = _spherical_feature_strip(cur_thumb, current_fov_deg, current_pitch_deg)
    best_match: dict[str, Any] | None = None

    for ref in observation_frames:
        ref_thumb = ref.get("rgb_small")
        if ref_thumb is None:
            continue
        f_ref, m_ref, _ = _spherical_feature_strip(
            ref_thumb,
            float(ref.get("fov_deg", current_fov_deg)),
            float(ref.get("pitch_deg", 0.0)),
            step_deg=step_deg,
        )
        score, d_yaw, d_pitch, ncc, l1 = _match_spherical_pair(f_ref, m_ref, f_cur, m_cur, step_deg)
        if best_match is None or score > best_match["score"]:
            best_match = {
                "matched_photo": int(ref.get("photo", 1)),
                "ref_yaw": float(ref.get("cam_yaw_deg", 0.0)),
                "cam_pos": list(ref.get("cam_pos", [0.0, 0.0, 0.0])),
                "d_yaw_deg": round(float(d_yaw), 1),
                "d_pitch_deg": round(float(d_pitch), 1),
                "score": round(float(score), 3),
                "ncc": round(float(ncc), 3),
                "l1": round(float(l1), 3),
            }

    if best_match is not None and best_match["score"] >= 0.042 and best_match["l1"] <= 0.175:
        est_yaw = round(wrap_angle_deg(best_match["ref_yaw"] + best_match["d_yaw_deg"]), 1)
        is_same = abs(best_match["d_yaw_deg"]) <= 3.5 and best_match["l1"] <= 0.09
        return {
            "mode": "same_view" if is_same else "panoramic_overlap",
            "matched_photo": best_match["matched_photo"],
            "cam_yaw_deg": best_match["ref_yaw"] if is_same else est_yaw,
            "cam_pos": best_match["cam_pos"],
            "d_yaw_deg": 0.0 if is_same else best_match["d_yaw_deg"],
            "score": best_match["score"],
            "confidence": round(min(0.95, 0.55 + best_match["score"] * 3.0), 2),
        }

    # 3. Wide-angle jump or translated viewpoint without direct pixel overlap -> Multimodal DeepSeek estimates pose
    return {
        "mode": "multimodal_estimate",
        "matched_photo": best_match["matched_photo"] if best_match else 1,
        "cam_yaw_deg": None,
        "cam_pos": [0.0, 0.0, 0.0],
        "d_yaw_deg": None,
        "score": best_match["score"] if best_match else -1.0,
        "confidence": 0.0,
    }


def transform_center_and_yaw_to_world(
    local_center: tuple[float, float, float] | list[float],
    local_yaw_deg: float,
    cam_pos: list[float] | tuple[float, float, float],
    cam_yaw_deg: float,
) -> tuple[tuple[float, float, float], float]:
    """Transform an entity solved in the current camera's horizontal frame into the unified world frame."""
    rad = math.radians(float(cam_yaw_deg))
    ca, sa = math.cos(rad), math.sin(rad)
    lx, ly, lz = float(local_center[0]), float(local_center[1]), float(local_center[2])
    wx = float(cam_pos[0]) + lx * ca + lz * sa
    wy = ly + float(cam_pos[1])
    wz = float(cam_pos[2]) - lx * sa + lz * ca
    wyaw = wrap_angle_deg(float(local_yaw_deg) + float(cam_yaw_deg))
    return (round(wx, 4), round(wy, 4), round(wz, 4)), round(wyaw, 2)


def find_spatial_duplicate_entity(
    world_center: tuple[float, float, float] | list[float],
    world_size: tuple[float, float, float] | list[float],
    semantic: str,
    label: str,
    existing_specs: dict[str, Any],
    already_matched: set[str],
) -> str | None:
    """Find an existing world entity representing the same physical object seen from another camera angle."""
    best_id: str | None = None
    best_dist = 1e9
    wx, wy, wz = float(world_center[0]), float(world_center[1]), float(world_center[2])
    max_span = max(float(world_size[0]), float(world_size[2]))

    for eid, prev in existing_specs.items():
        if eid in already_matched:
            continue
        if not _semantic_compatible(semantic, label, prev.semantic, prev.label):
            continue
        px, py, pz = float(prev.center[0]), float(prev.center[1]), float(prev.center[2])
        prev_span = max(float(prev.size[0]), float(prev.size[2]))
        horiz_dist = math.hypot(wx - px, wz - pz)
        vert_dist = abs(wy - py)
        # Allow generous horizontal tolerance for large benches/doors/partitions, tighter for posters/plants
        thresh_xz = max(0.65, 0.55 * (max_span + prev_span))
        if horiz_dist <= thresh_xz and vert_dist <= max(0.75, 0.65 * (float(world_size[1]) + float(prev.size[1]))):
            if horiz_dist < best_dist:
                best_dist = horiz_dist
                best_id = eid
    return best_id
