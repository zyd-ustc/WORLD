"""Masks lifted to 3D: the instance masks of the views become upright boxes in the scene frame (Z up, ground at z = 0).

A mask is lifted to the surface points it covers, masks of different views are linked when the surface of one
lands inside the other, and each group of linked masks gets one box fitted to its points. A body seen in two views
is as valid a proposal as one seen in twenty.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

MIN_VIEWS = 2  # views that must show a body (all views, when the scene has fewer)
MIN_POINTS = 60  # lifted points a body needs


def pack_masks(masks):
    """Boolean masks (n, H, W) as one row of bits per mask."""
    masks = np.asarray(masks, bool)
    return np.packbits(masks.reshape(len(masks), -1), axis=1) if len(masks) else np.zeros((0, 1), np.uint8)


def unpack_masks(packed, shape):
    """Rows of pack_masks back as boolean masks (n, H, W)."""
    h, w = int(shape[0]), int(shape[1])
    if not len(packed):
        return np.zeros((0, h, w), bool)
    return np.unpackbits(packed, axis=1)[:, : h * w].reshape(-1, h, w).astype(bool)


def reliable_depth(geometry, frame, relative_step=0.04):
    """Valid depth away from depth discontinuities, where predicted depth smears foreground into background."""
    z = geometry["depth"][frame]
    ok = geometry["valid"][frame] & np.isfinite(z) & (z > 0)
    return ok & ((ndimage.maximum_filter(z, 3) - ndimage.minimum_filter(z, 3)) < relative_step * z)


def lift_mask(mask, geometry, frame, ok, *, cap=1500, rng=None):
    """World points on the surface a mask covers, eroded so the silhouette edge does not leak background."""
    m = ndimage.binary_erosion(mask, iterations=2) & ok
    if m.sum() < 30:
        m = mask & ok
    ys, xs = np.nonzero(m)
    if len(ys) > cap:
        pick = (rng or np.random.default_rng(0)).choice(len(ys), cap, replace=False)
        ys, xs = ys[pick], xs[pick]
    z = geometry["depth"][frame][ys, xs]
    K, pose = geometry["K"][frame], geometry["c2w"][frame]
    camera = np.c_[(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z]
    return camera @ pose[:3, :3].T + pose[:3, 3]


def project(points, geometry, frame):
    """World points in a view: pixel coordinates u, v and depth z."""
    pose, K = geometry["c2w"][frame], geometry["K"][frame]
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = camera[:, 0] / z * K[0, 0] + K[0, 2]
        v = camera[:, 1] / z * K[1, 1] + K[1, 2]
    return u, v, z


def suppress_duplicates(frames, scores, masks, *, iou=0.7, containment=0.9):
    """Within one frame the same body often answers several prompts; keep its best-scoring mask."""
    keep = np.ones(len(frames), bool)
    for frame in np.unique(frames):
        index = np.nonzero(frames == frame)[0]
        index = index[np.argsort(-scores[index])]
        area = masks[index].reshape(len(index), -1).sum(1)
        for a in range(len(index)):
            if not keep[index[a]]:
                continue
            for b in range(a + 1, len(index)):
                if not keep[index[b]]:
                    continue
                inter = (masks[index[a]] & masks[index[b]]).sum()
                if (
                    inter / max(area[a] + area[b] - inter, 1) > iou
                    or inter / max(min(area[a], area[b]), 1) > containment
                ):
                    keep[index[b]] = False
    return keep


def associate(frames, masks, points, geometry, *, depth_tolerance=0.08, accept=0.5, veto=0.25):
    """Group detections of different frames that show the same surface.

    score[a, b] is the share of a's surface, among the part visible in b's frame, that falls inside b's mask.
    Pairs are merged best-first; two disjoint masks of one frame never end up in the same group.
    """
    n, frame_count = len(points), len(geometry["depth"])
    h, w = geometry["depth"].shape[1:]
    by_frame = {f: np.nonzero(frames == f)[0] for f in range(frame_count)}
    score = np.full((n, n), np.nan, np.float32)
    for a in range(n):
        P = points[a]
        if len(P) < 30:
            continue
        for f in range(frame_count):
            if f == frames[a] or not len(by_frame[f]):
                continue
            u, v, z = project(P, geometry, f)
            ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
            inside = (z > 1e-3) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            if inside.sum() < 0.2 * len(P):
                continue
            ui, vi, zi = ui[inside], vi[inside], z[inside]
            seen = geometry["valid"][f][vi, ui] & (np.abs(geometry["depth"][f][vi, ui] - zi) < depth_tolerance * zi)
            if seen.sum() < 0.15 * len(P):
                continue
            score[a, by_frame[f]] = masks[by_frame[f]][:, vi[seen], ui[seen]].mean(1)
    high, low = np.fmax(score, score.T), np.fmin(score, score.T)
    edges = sorted(
        (
            (float(high[a, b]), a, b)
            for a in range(n)
            for b in range(a + 1, n)
            if high[a, b] >= accept and not low[a, b] < veto
        ),
        reverse=True,
    )
    parent = list(range(n))
    members = {i: {int(frames[i]): [i]} for i in range(n)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        clash = any(
            f in members[rb]
            and not any(
                (masks[i] & masks[j]).sum() > 0.3 * min(masks[i].sum(), masks[j].sum())
                for i in members[ra][f]
                for j in members[rb][f]
            )
            for f in members[ra]
        )
        if clash:
            continue
        parent[rb] = ra
        for f, ids in members.pop(rb).items():
            members[ra].setdefault(f, []).extend(ids)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _footprint(xy, theta, low=1.5, high=98.5):
    """Percentile extent of ground-plane points along the axes of a rectangle turned by theta."""
    c, s = np.cos(theta), np.sin(theta)
    q = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(q, [low, high], axis=0)
    return lo, hi


def fit_box(
    points,
    *,
    floor_contact=0.06,
    scene_axes=(),
    snap_deg=0.0,
    max_area_ratio=1.18,
):
    """Upright box around a point set: the yaw with the smallest robust footprint (soft-snapped to
    ``scene_axes`` when within ``snap_deg`` and area inflation stays below ``max_area_ratio``),
    percentile extents, and a bottom snapped to the floor when the body reaches it."""
    P = np.asarray(points, float)
    if len(P) > 200:  # drop isolated points before taking extents
        distance, _ = cKDTree(P).query(P, k=min(9, len(P)))
        mean = distance[:, 1:].mean(1)
        P = P[mean < mean.mean() + 2.5 * mean.std()]
    centre = P[:, :2].mean(0)
    xy = P[:, :2] - centre
    best = None
    for theta in np.deg2rad(np.arange(0, 90, 2.0)):
        lo, hi = _footprint(xy, theta)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, theta)
    for theta in best[1] + np.deg2rad(np.arange(-2, 2.01, 0.25)):
        lo, hi = _footprint(xy, theta)
        area = float(np.prod(hi - lo))
        if area < best[0]:
            best = (area, theta)
    theta = best[1]
    if scene_axes and snap_deg > 0.0:
        from ..geometry.axis import nearest_axis_delta_rad

        delta = nearest_axis_delta_rad(theta, scene_axes)
        if abs(np.degrees(delta)) <= float(snap_deg):
            cand_theta = theta + delta
            c_lo, c_hi = _footprint(xy, cand_theta)
            cand_area = float(np.prod(c_hi - c_lo))
            if cand_area <= best[0] * float(max_area_ratio):
                theta = cand_theta
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    lo, hi = _footprint(xy, theta, 1, 99)
    z_low, z_high = np.percentile(P[:, 2], [1, 99])
    if z_low < floor_contact * max(z_high - z_low, 0.5) + 0.03:
        z_low = 0.0
    xy_centre = ((lo + hi) / 2) @ rotation.T + centre
    return dict(
        translation=[float(xy_centre[0]), float(xy_centre[1]), float((z_low + z_high) / 2)],
        scale=[float(max(hi[0] - lo[0], 0.02)), float(max(hi[1] - lo[1], 0.02)), float(max(z_high - z_low, 0.02))],
        rotation=[float(np.cos(theta / 2)), 0.0, 0.0, float(np.sin(theta / 2))],
    )


def covisible_views(box, geometry, detected_views=(), *, border_margin=0.04, occlusion_margin=0.06):
    """Frames whose camera frustum clearly observes the box center without foreground occlusion."""
    h, w = geometry["depth"].shape[1:]
    mx, my = border_margin * w, border_margin * h
    center = np.asarray(box["translation"], float).reshape(1, 3)
    scale = np.asarray(box["scale"], float)
    half_diag = 0.5 * float(np.linalg.norm(scale))
    seen = set(int(v) for v in detected_views)
    for f in range(len(geometry["depth"])):
        if f in seen:
            continue
        u, v, z = project(center, geometry, f)
        zf = float(z[0])
        uf, vf = float(u[0]), float(v[0])
        if not np.isfinite(zf) or zf <= 0.12:
            continue
        if not (mx <= uf < w - mx and my <= vf < h - my):
            continue
        ui, vi = int(round(uf)), int(round(vf))
        y0, y1 = max(0, vi - 1), min(h, vi + 2)
        x0, x1 = max(0, ui - 1), min(w, ui + 2)
        patch_valid = geometry["valid"][f, y0:y1, x0:x1].astype(bool)
        if not np.any(patch_valid):
            continue
        patch_depth = geometry["depth"][f, y0:y1, x0:x1][patch_valid]
        patch_depth = patch_depth[np.isfinite(patch_depth) & (patch_depth > 0)]
        if len(patch_depth) == 0:
            continue
        obs_z = float(np.median(patch_depth))
        near_z = max(0.05, zf - half_diag)
        if obs_z >= near_z * (1.0 - occlusion_margin):
            seen.add(f)
    return sorted(seen)


def propose(
    frames,
    label_ids,
    scores,
    masks,
    labels,
    geometry,
    *,
    min_views=MIN_VIEWS,
    visibility_aware=True,
    min_points=MIN_POINTS,
    scene_axes=(),
    strong_snap_deg=18.0,
    soft_snap_deg=10.0,
):
    """Boxes from the instance masks of all views.

    frames, label_ids, scores: (n,) view, index into `labels` and score of each mask; masks: (n, H, W) bool.
    When `visibility_aware` is True, a single-view candidate is dropped only if it was unoccluded and inside the
    frustum of at least `min_views` cameras (preventing ghost fragments while keeping newly explored areas).
    Returns (objects, groups); groups[i] lists the masks behind objects[i].
    """
    from ..geometry.axis import category_snap_deg

    kept = np.nonzero(suppress_duplicates(frames, scores, masks))[0]
    frames, scores, masks, label_ids = frames[kept], scores[kept], masks[kept], label_ids[kept]
    ok = [reliable_depth(geometry, f) for f in range(len(geometry["depth"]))]
    rng = np.random.default_rng(0)
    points = [lift_mask(masks[i], geometry, int(frames[i]), ok[int(frames[i])], rng=rng) for i in range(len(kept))]
    objects, groups = [], []
    n_frames = len(geometry["depth"])
    for members in sorted(associate(frames, masks, points, geometry), key=lambda m: -len(m)):
        views = sorted({int(frames[i]) for i in members})
        P = np.vstack([points[i] for i in members])
        if len(P) < min_points:
            continue
        votes = np.bincount(label_ids[members], weights=scores[members], minlength=len(labels))
        label = labels[int(votes.argmax())]
        snap_deg = (
            category_snap_deg(label, strong_deg=strong_snap_deg, soft_deg=soft_snap_deg)
            if scene_axes
            else 0.0
        )
        box = fit_box(P, scene_axes=scene_axes, snap_deg=snap_deg)
        covis = covisible_views(box, geometry, views) if visibility_aware else list(range(n_frames))
        required = min(min_views, len(covis)) if visibility_aware else min(min_views, n_frames)
        if len(views) < required:
            continue
        objects.append(
            dict(
                id=f"seed_{len(objects):04d}",
                **box,
                confidence=float(scores[members].mean()),
                category=label,
                label=label,
                representation="box",
                orientation_mode="upright",
                views=views,
                covisible_views=covis,
                supporting_views=len(views),
            )
        )
        groups.append([int(kept[i]) for i in members])
    return objects, groups


def quaternion_rotation(q):
    """Rotation matrix of a wxyz quaternion."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _contains(box, point, slack=1.1):
    """Whether a point lies in a box enlarged by `slack`."""
    local = (np.asarray(point, float) - box["translation"]) @ quaternion_rotation(box["rotation"])
    return bool(np.all(np.abs(local) <= np.asarray(box["scale"], float) / 2 * slack))


def merge_boxes(detected, lifted, lifted_rows):
    """The boxes of the 3D detector and the lifted masks as one list of proposals.

    The detector gives tight boxes of whole bodies with few false alarms; the masks see more objects. Every detected
    box is kept, the lifted boxes that none of them covers are added, and every proposal remembers the masks that
    belong to it. Returns (objects, rows of the mask archive by proposal id).
    """
    objects = [dict(o, source="detector") for o in detected]
    rows = {o["id"]: [] for o in objects}
    for box, masks in zip(lifted, lifted_rows):
        # Same body: each centre inside the other box, one centre inside the other of comparable size,
        # OR same-category lifted surface slab whose centre lies inside the detector's full 3D box
        # (a single-side mask lift only sees the front face, so its volume can be << detector volume).
        def same(o):
            a, b = _contains(o, box["translation"]), _contains(box, o["translation"])
            ratio = float(np.prod(box["scale"]) / max(np.prod(o["scale"]), 1e-9))
            if (a and b) or ((a or b) and 0.25 <= ratio <= 4.0):
                return True
            cat_o = str(o.get("category", "")).strip().lower()
            cat_b = str(box.get("category", "")).strip().lower()
            same_cat = bool(cat_o and cat_b and (cat_o == cat_b or cat_o in cat_b or cat_b in cat_o))
            if same_cat and _contains(o, box["translation"], slack=1.20):
                return True
            return False

        owner = next((o for o in objects[: len(detected)] if same(o)), None)
        if owner is None:
            objects.append(dict(box, source="masks"))
            rows[box["id"]] = list(masks)
        else:
            rows[owner["id"]].extend(masks)
            merged_views = sorted(set(owner.get("views", [])) | set(box.get("views", [])))
            merged_covis = sorted(set(owner.get("covisible_views", [])) | set(box.get("covisible_views", [])) | set(merged_views))
            owner["views"] = merged_views
            owner["covisible_views"] = merged_covis
            owner["supporting_views"] = len(merged_views)
            owner["source"] = "fused"
    return objects, rows
