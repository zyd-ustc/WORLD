"""Physical Support Graph inference and contact grounding for L1 3D proxy scenes.

Builds a cycle-free DAG of support relations (``floor:<room_id>`` or ``<parent_object_id>``)
so ``compile_program`` snaps every supported object's bottom flush onto its supporting surface.
For grounded furniture whose bottom legs are occluded in single/partial views, extends the L1
OBB downward to the floor while keeping the observed top surface height fixed.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from .core.reconstruct.geometry.transforms import box_corners

GROUNDED_FURNITURE = frozenset(
    {
        "desk",
        "table",
        "dining table",
        "coffee table",
        "chair",
        "office chair",
        "armchair",
        "stool",
        "sofa",
        "couch",
        "cabinet",
        "shelf",
        "bookshelf",
        "bookcase",
        "bed",
        "wardrobe",
        "dresser",
        "bench",
        "counter",
        "kitchen counter",
        "island",
        "nightstand",
        "refrigerator",
        "fridge",
        "washing machine",
        "building",
        "building_structure",
        "tree",
        "bush",
        "hedge",
        "car",
        "vehicle",
        "column",
        "pillar",
        "pier",
        "pole",
        "street lamp",
        "fence",
    }
)

SUPPORTER_CATEGORIES = frozenset(
    {
        "desk",
        "table",
        "dining table",
        "coffee table",
        "cabinet",
        "shelf",
        "bookshelf",
        "bookcase",
        "counter",
        "kitchen counter",
        "island",
        "bed",
        "sofa",
        "couch",
        "bench",
        "nightstand",
        "dresser",
        "chair",
        "stool",
        "box",
    }
)

WALL_MOUNTED_CATEGORIES = frozenset(
    {
        "window",
        "poster",
        "painting",
        "picture",
        "frame",
        "whiteboard",
        "blackboard",
        "clock",
        "mirror",
        "sign",
        "curtain",
        "blind",
        "light",
        "ceiling light",
        "chandelier",
        "air conditioner",
    }
)


def _cat_in_set(category: str, vocab: frozenset[str]) -> bool:
    c = str(category or "").strip().lower()
    if c in vocab:
        return True
    tokens = set(c.replace("_", " ").replace("-", " ").split())
    return bool(tokens & vocab)


def _box_footprint_xy(box: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    """Return 2D convex hull / corner XY coordinates, z_bottom, and z_top of a canonical Z-up box."""
    corners = box_corners(box)
    z_bot = float(corners[:, 2].min())
    z_top = float(corners[:, 2].max())
    return corners[:, :2], z_bot, z_top


def _overlap_ratio_2d(xy_child: np.ndarray, xy_parent: np.ndarray) -> tuple[float, float, float]:
    """Return ``(inter_area / child_area, child_area, parent_area)`` in the XY plane."""
    try:
        from shapely.geometry import MultiPoint

        poly_c = MultiPoint(xy_child).convex_hull
        poly_p = MultiPoint(xy_parent).convex_hull
        a_c = float(poly_c.area)
        a_p = float(poly_p.area)
        if a_c <= 1e-6 or a_p <= 1e-6:
            return 0.0, a_c, a_p
        inter = float(poly_c.intersection(poly_p).area)
        return inter / a_c, a_c, a_p
    except Exception:
        lo_c, hi_c = xy_child.min(axis=0), xy_child.max(axis=0)
        lo_p, hi_p = xy_parent.min(axis=0), xy_parent.max(axis=0)
        a_c = float(max(0.0, hi_c[0] - lo_c[0]) * max(0.0, hi_c[1] - lo_c[1]))
        a_p = float(max(0.0, hi_p[0] - lo_p[0]) * max(0.0, hi_p[1] - lo_p[1]))
        if a_c <= 1e-6 or a_p <= 1e-6:
            return 0.0, a_c, a_p
        iw = max(0.0, min(hi_c[0], hi_p[0]) - max(lo_c[0], lo_p[0]))
        ih = max(0.0, min(hi_c[1], hi_p[1]) - max(lo_c[1], lo_p[1]))
        return float((iw * ih) / a_c), a_c, a_p


def _room_for_point(rooms: list[dict[str, Any]], xy: tuple[float, float]) -> tuple[str | None, float]:
    if not rooms:
        return None, 0.0
    try:
        from shapely.geometry import Point, Polygon

        pt = Point(xy[0], xy[1])
        for r in rooms:
            outer = r.get("outer") or []
            if len(outer) >= 3 and Polygon(outer).covers(pt):
                return str(r["id"]), float(r.get("floor_height", 0.0))
    except Exception:
        pass
    r0 = rooms[0]
    return str(r0["id"]), float(r0.get("floor_height", 0.0))


def _creates_cycle(child_id: str, parent_id: str, parent_map: dict[str, str | None]) -> bool:
    cur: str | None = parent_id
    seen: set[str] = {child_id}
    while cur is not None:
        if cur in seen:
            return True
        seen.add(cur)
        nxt = parent_map.get(cur)
        if nxt is None or nxt.startswith("floor:"):
            return False
        cur = nxt
    return False


def solve_support_graph(
    state: dict[str, Any],
    *,
    floor_snap_m: float = 0.16,
    parent_gap_below_m: float = 0.14,
    parent_gap_above_m: float = 0.22,
    min_overlap_ratio: float = 0.35,
    extend_occluded_base: bool = True,
    max_base_extend_m: float = 0.65,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Infer and enforce a cycle-free Support Graph on ``state['program']['objects']``.

    Returns ``(updated_state, support_report)``. Does not mutate ``state``.
    """
    out = deepcopy(state)
    prog = out["program"]
    rooms = prog.get("rooms") or []
    room_by_id = {str(r["id"]): r for r in rooms}
    objects = prog.get("objects") or []
    if not objects:
        return out, {
            "floor_grounded": 0,
            "object_supported": 0,
            "extended_bases": [],
            "free_floating": 0,
            "edges": [],
        }

    # Precompute footprints and z bounds
    geom_info: dict[str, tuple[np.ndarray, float, float, float]] = {}
    for obj in objects:
        box = obj.get("box")
        if not box:
            continue
        xy, z_bot, z_top = _box_footprint_xy(box)
        geom_info[str(obj["id"])] = (xy, z_bot, z_top, float(z_top - z_bot))

    # Process objects bottom-up so supporters are always resolved before items resting on them
    ordered = sorted(
        objects,
        key=lambda o: (geom_info.get(str(o["id"]), (None, 0.0, 0.0, 0.0))[1], -geom_info.get(str(o["id"]), (None, 0.0, 0.0, 0.0))[3]),
    )

    parent_map: dict[str, str | None] = {}
    resolved_tops: dict[str, float] = {}
    floor_grounded = 0
    object_supported = 0
    free_floating = 0
    extended_bases: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    obj_by_id = {str(o["id"]): o for o in objects}

    for obj in ordered:
        oid = str(obj["id"])
        if oid not in geom_info:
            continue
        xy_c, z_bot, z_top, height = geom_info[oid]
        cat = str(obj.get("category") or "")
        center_xy = (float(obj["box"]["translation"][0]), float(obj["box"]["translation"][1]))
        room_id, floor_h = _room_for_point(rooms, center_xy)

        # Wall/ceiling mounted fixtures stay free unless explicitly attached
        if _cat_in_set(cat, WALL_MOUNTED_CATEGORIES):
            obj["support"] = {"target": None}
            parent_map[oid] = None
            resolved_tops[oid] = z_top
            free_floating += 1
            continue

        # 1. Check whether an already-provided support target is valid and physically plausible
        existing_target = (obj.get("support") or {}).get("target")
        if isinstance(existing_target, str) and existing_target.strip():
            et = existing_target.strip()
            if et.startswith("floor:") and et[6:] in room_by_id:
                fh = float(room_by_id[et[6:]].get("floor_height", 0.0))
                if abs(z_bot - fh) <= floor_snap_m:
                    parent_map[oid] = et
                    resolved_tops[oid] = fh + height
                    floor_grounded += 1
                    edges.append({"child": oid, "support": et, "kind": "floor", "gap_m": round(z_bot - fh, 4)})
                    continue
            elif et in obj_by_id and et != oid and et in resolved_tops and not _creates_cycle(oid, et, parent_map):
                p_top = resolved_tops[et]
                gap = z_bot - p_top
                if -parent_gap_below_m <= gap <= parent_gap_above_m:
                    parent_map[oid] = et
                    resolved_tops[oid] = p_top + height
                    object_supported += 1
                    edges.append({"child": oid, "support": et, "kind": "object", "gap_m": round(gap, 4)})
                    continue

        # 2. Try matching an already-resolved supporting object beneath this object
        best_parent: tuple[float, str, float] | None = None
        for pid, p_top in resolved_tops.items():
            if pid == oid or pid not in geom_info:
                continue
            p_obj = obj_by_id[pid]
            if not _cat_in_set(str(p_obj.get("category") or ""), SUPPORTER_CATEGORIES):
                continue
            if _creates_cycle(oid, pid, parent_map):
                continue
            gap = z_bot - p_top
            if not (-parent_gap_below_m <= gap <= parent_gap_above_m):
                continue
            xy_p = geom_info[pid][0]
            ov_ratio, a_c, a_p = _overlap_ratio_2d(xy_c, xy_p)
            if ov_ratio < min_overlap_ratio or a_p < 0.70 * a_c:
                continue
            score = abs(gap) - 0.04 * ov_ratio
            if best_parent is None or score < best_parent[0]:
                best_parent = (score, pid, gap)

        if best_parent is not None:
            _, pid, gap = best_parent
            obj["support"] = {"target": pid}
            parent_map[oid] = pid
            resolved_tops[oid] = resolved_tops[pid] + height
            object_supported += 1
            edges.append({"child": oid, "support": pid, "kind": "object", "gap_m": round(gap, 4)})
            continue

        # 3. Try grounding on room floor
        floor_gap = z_bot - floor_h
        if room_id is not None and abs(floor_gap) <= floor_snap_m:
            target = f"floor:{room_id}"
            obj["support"] = {"target": target}
            parent_map[oid] = target
            resolved_tops[oid] = floor_h + height
            floor_grounded += 1
            edges.append({"child": oid, "support": target, "kind": "floor", "gap_m": round(floor_gap, 4)})
            continue

        # 4. Occluded-base extension for grounded furniture (keep observed tabletop z_top fixed!)
        if (
            extend_occluded_base
            and room_id is not None
            and _cat_in_set(cat, GROUNDED_FURNITURE)
            and floor_snap_m < floor_gap <= max_base_extend_m
            and z_top > floor_h + 0.15
        ):
            new_sz = float(z_top - floor_h)
            new_cz = float(0.5 * (z_top + floor_h))
            box = obj["box"]
            box["scale"][2] = new_sz
            box["translation"][2] = new_cz
            target = f"floor:{room_id}"
            obj["support"] = {"target": target}
            parent_map[oid] = target
            resolved_tops[oid] = z_top
            floor_grounded += 1
            extended_bases.append(
                {
                    "object_id": oid,
                    "old_bottom_z": round(z_bot, 4),
                    "new_bottom_z": round(floor_h, 4),
                    "preserved_top_z": round(z_top, 4),
                }
            )
            edges.append({"child": oid, "support": target, "kind": "floor_extended", "gap_m": round(floor_gap, 4)})
            continue

        # Otherwise leave unconstrained
        obj["support"] = {"target": None}
        parent_map[oid] = None
        resolved_tops[oid] = z_top
        free_floating += 1

    return out, {
        "floor_grounded": floor_grounded,
        "object_supported": object_supported,
        "extended_bases": extended_bases,
        "free_floating": free_floating,
        "edges": edges,
    }
