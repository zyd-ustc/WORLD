"""Incremental Single-Image Mundo Reconstruction Pipeline (Landing in Three.js).

Unifies Mundo's open-source multi-view proxy reconstruction pipeline with our core innovation:
**sequential single-image incremental world construction** (``init`` followed by repeated ``observe``).

6 Stages:
1. Plan (Mundo ``prompts/plan.md``): multimodal LLM outputs environment, categories, floor/level probes,
   and visible physical units (with optional observed/inferred structural parts).
2. Geometry & Canonical Frame (``Pi3X`` + Metric Depth scale anchor + Mundo ``estimate_scene_frame``):
   - Photo 1 locks the upright Mundo Z-up canonical frame (floor at ``z = 0``) and Three.js ``floor_y``.
   - Subsequent photos detect tripod same-view OR solve 6-DoF Sim(3) registration via ``Pi3X`` against
     locked keyframes so old frames NEVER drift.
3. Proposals (``SAM 3`` + ``Boxer`` + Mundo ``lifting.propose`` + ``lifting.merge_boxes``):
   - Accumulates packed SAM 3 instance + structural (floor/wall/ceiling) masks across all frames.
   - Runs Boxer 3D OBB detection/fusion (indoor/mixed) and merges with multi-view mask-lifted OBBs.
4. Incremental Association + Mundo Composition:
   - Preserves persistent ``entity_id``s across frames, retains occluded/out-of-view entities, and
     upgrades newly revealed parts from ``inferred=True`` to ``inferred=False`` (``completed``).
   - Composes polygonal ``rooms`` (with ``solid|open|unknown|glass`` boundaries & cut openings),
     ``structures``, and ``objects`` via Mundo ``initial_scene`` (with BEV image + deterministic fallback).
5. Deterministic Mundo Refinement (0 LLM Tokens):
   - ``structure.fit_to_depth`` -> ``alignment.carve_objects`` (8^3 multi-view free-space carving) ->
     ``alignment.score_objects`` -> ``fit_points.fit_objects`` -> ``collision.wall_penetrations`` /
     ``spaces.check_layout`` / ``evidence.depth_check``.
6. Three.js Compilation & Trajectory Planning:
   - Compiles Mundo Z-up scene to Three.js Y-up ``WorldProxyState`` via ``mundo_bridge`` with crisp
     ``crease_edges``, polygonal ``collision_walls``, depth-step-filtered multi-view point cloud,
     observed/inferred dual-material part meshes, and C2-smooth ``mundo_vendor.trajectory.plan`` camera rigs.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Awaitable, Callable

import numpy as np
from PIL import Image

from .deepseek_agent import DeepSeekV4FlashClient, _extract_json_object, encode_image_data_url
from .mesh_builder import MeshData, compute_vertex_normals
from .mundo_bridge import (
    build_viewer_pointcloud,
    compile_mundo_scene_for_three,
    intrinsics_from_fov,
    mundo_box_to_three_pose,
    mundo_c2w_to_three_camera,
    mundo_to_three_points,
    plan_threejs_camera_rigs,
    three_camera_to_mundo_c2w,
    three_pose_to_mundo_box,
)
from .mundo_engines import (
    NpuBoxerEngine,
    NpuPi3XEngine,
    NpuSam3Engine,
    STRUCTURE_CATEGORIES,
    merge_mundo_mask_records,
)
from .mundo_vendor.program.mesh import matrix_quaternion, rotation_matrix, scene_geometry
from .mundo_vendor.program.schema import safe_id
from .mundo_vendor.proxy.renderer import category_color, crease_edges
from .mundo_vendor.reconstruct.geometry.frame import _marked_plane, frame_without_floor
from .mundo_vendor.reconstruct.geometry.transforms import (
    box_corners,
    observed_points,
    project_points,
    upright_basis,
)
from .mundo_vendor.reconstruct.proposals.lifting import merge_boxes, propose, unpack_masks
from .observations import (
    classify_entity_updates,
    estimate_incremental_camera_pose,
    make_observation_thumb,
)
from .proxy_state import ProxyEntity, WorldProxyState, _semantic_color_from_id

PIPELINE_VERSION = "2.0.0-mundo"
ProgressCallback = Callable[[str, str, dict[str, Any] | None], Awaitable[None]]


def _compile_parts_mesh(
    parts_list: list[dict[str, Any]],
    target_size: list[float],
    base_color: list[int],
) -> MeshData | None:
    """Compile structural part specs (with observed/inferred flags) into one local MeshData."""
    from .mesh_builder import build_watertight_box_mesh

    verts_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    cols_all: list[np.ndarray] = []
    parts_meta: list[dict[str, Any]] = []
    v_off = 0
    f_off = 0
    for idx, p in enumerate(parts_list):
        if not isinstance(p, dict):
            continue
        p_size = [max(0.03, float(x)) for x in (p.get("size") or [0.2, 0.2, 0.2])[:3]]
        p_center = [float(x) for x in (p.get("center") or [0.0, 0.0, 0.0])[:3]]
        p_col = [int(np.clip(int(c), 0, 255)) for c in (p.get("color") or base_color)[:3]]
        bm = build_watertight_box_mesh(p_size, p_col, subdiv=1)
        v = bm.vertices + np.asarray(p_center, dtype=np.float32)[None, :]
        verts_all.append(v)
        faces_all.append(bm.faces + v_off)
        cols_all.append(bm.colors)
        parts_meta.append(
            {
                "name": str(p.get("name") or f"part_{idx}"),
                "shape": str(p.get("shape") or "box"),
                "inferred": bool(p.get("inferred", False)),
                "local_center": [round(x, 4) for x in p_center],
                "local_size": [round(x, 4) for x in p_size],
                "face_start": int(f_off),
                "face_end": int(f_off + len(bm.faces)),
            }
        )
        v_off += len(v)
        f_off += len(bm.faces)
    if not verts_all:
        return None
    lv = np.concatenate(verts_all, axis=0).astype(np.float32)
    lf = np.concatenate(faces_all, axis=0).astype(np.uint32)
    lc = np.concatenate(cols_all, axis=0).astype(np.uint8)
    # Fit compiled part assembly neatly within target_size while preserving proportions
    span = np.maximum(lv.max(axis=0) - lv.min(axis=0), 1e-4)
    tgt = np.maximum(np.asarray(target_size, dtype=np.float32), 0.05)
    scale = tgt / span
    mid = 0.5 * (lv.max(axis=0) + lv.min(axis=0))
    lv = ((lv - mid[None, :]) * scale[None, :]).astype(np.float32)
    for pm in parts_meta:
        pm["local_center"] = [round(float((pm["local_center"][k] - mid[k]) * scale[k]), 4) for k in range(3)]
        pm["local_size"] = [round(float(pm["local_size"][k] * scale[k]), 4) for k in range(3)]
    return MeshData(
        vertices=lv,
        faces=lf,
        colors=lc,
        normals=compute_vertex_normals(lv, lf),
        parts_meta=parts_meta,
    )

DEFAULT_INDOOR_CATEGORIES = [
    "desk",
    "table",
    "chair",
    "sofa",
    "cabinet",
    "shelf",
    "monitor",
    "laptop",
    "bottle",
    "potted plant",
    "lamp",
    "bench",
    "poster",
    "door",
    "window",
    "box",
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

_PROMPTS_DIR = Path(__file__).resolve().parent / "mundo_vendor" / "reconstruct" / "prompts"


def _slugify_id(raw: str, fallback: str = "obj") -> str:
    """Sanitize any multi-word category or label into a valid Mundo safe_id."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "").strip().lower()).strip("_-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return safe_id(cleaned[:64])


def _load_mundo_prompt(name: str) -> str:
    p = _PROMPTS_DIR / name
    return p.read_text(encoding="utf-8") if p.is_file() else ""


def _fallback_plan(rgb: np.ndarray, existing_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    h, w = rgb.shape[:2]
    top = rgb[: max(8, int(h * 0.16)), :, :]
    sky_ratio = float(np.mean((top[:, :, 2].astype(np.int32) - top[:, :, 0].astype(np.int32)) > 20))
    env = (existing_plan or {}).get("environment") or ("outdoor" if sky_ratio > 0.30 else "indoor")
    base_cats = DEFAULT_OUTDOOR_CATEGORIES if env == "outdoor" else DEFAULT_INDOOR_CATEGORIES
    cats = list(dict.fromkeys([*(existing_plan or {}).get("categories", []), *base_cats]))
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
        "scene_style": "写实空间代理",
        "world_narrative": "基于 Mundo 几何与分割提议构建的可交互三维代理世界",
    }


def _apply_canonical_frame_in_memory(
    geometry: dict[str, np.ndarray],
    plan: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any], float]:
    """Run Mundo's exact canonical_geometry alignment in-memory (Z-up, floor at z=0).

    Returns ``(canonical_geo, scene_frame, three_floor_y)``.
    """
    floor_pixels = plan.get("floor_pixels") or []
    valid_probes = [
        p for p in floor_pixels
        if isinstance(p, dict)
        and isinstance(p.get("uv"), (list, tuple))
        and len(p["uv"]) == 2
        and 0 <= int(p.get("frame", 0)) < len(geometry["depth"])
    ]
    frame = _marked_plane(geometry, valid_probes) if len(valid_probes) >= 3 else None
    if frame is None:
        # Fallback: try bottom-strip floor probes automatically before giving up on floor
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

    scene_frame: dict[str, Any] = {
        "up": [0.0, 0.0, 1.0],
        "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0},
        "confidence": float(frame.get("confidence", 0.5)),
        "source": "RGB_identified_floor_depth_fit",
    }
    if frame.get("floor_observed") is False:
        scene_frame["source"] = str(frame.get("source", "camera_orientation"))
        scene_frame["floor_observed"] = False

    # Position Three.js floor_y so camera 0 stands around y ≈ 0 in Three.js Y-up
    cam0_z = float(out["c2w"][0, 2, 3])
    three_floor_y = float(np.clip(-cam0_z, -2.6, -0.55)) if cam0_z > 0.25 else -1.2
    return out, scene_frame, round(three_floor_y, 3)


def _geometry_from_depth_fallback(
    rgb: np.ndarray,
    depth: np.ndarray,
    fov_deg: float = 60.0,
) -> dict[str, np.ndarray]:
    """Construct single-view Mundo geometry when Pi3X is unavailable (offline / CPU test fallback)."""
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
    """Fast AABB approximation of 3D box IoU in Mundo Z-up for cross-view entity association."""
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
    """Project a Mundo box into all views and return normalized xyxy evidence_views."""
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
    """Render Mundo's top-down BEV evidence image into a base64 data URL for multimodal composition."""
    try:
        from .mundo_vendor.reconstruct.composition.compose import bev_image

        with tempfile.TemporaryDirectory(prefix="mundo_bev_") as tmp:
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


def _deterministic_mundo_state(
    seed_scene: dict[str, Any],
    geometry: dict[str, np.ndarray],
    open_air: bool,
    existing_program: dict[str, Any] | None = None,
    existing_contract: dict[str, Any] | None = None,
    existing_understanding: dict[str, Any] | None = None,
    seed_id_map: dict[str, str] | None = None,
    parts_hints: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build a guaranteed-valid Mundo ``{program, contract, understanding, bindings}`` deterministically.

    Used both as the clean baseline/fallback when LLM composition fails or is offline, AND to ensure
    every fused seed and retained persistent object is preserved cleanly.
    """
    from .mundo_vendor.reconstruct.composition.compose import (
        initial_scene,
        observed_extent_room,
        open_ground,
    )

    frame_count = len(geometry["depth"])
    context = _build_observed_bounds_context(geometry)
    scene_frame = seed_scene["scene_frame"]

    objects_out: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    id_map = seed_id_map or {}

    for idx, s_obj in enumerate(seed_scene.get("objects", [])):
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
        room_id = "site" if open_air else "room_main"
        support_target = f"floor:{room_id}" if abs(bot_z) < 0.25 else None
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
                "support": {"target": support_target} if support_target else {"target": None},
                "yaw_relation": None,
                "reason": "Measured 3D proposal from SAM 3 / Boxer",
            }
        )

    # Carry forward previously observed persistent objects not matched by current seeds (retained!)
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
            "scene_summary": "Incremental Mundo scene reconstruction.",
            "spaces": [],
            "connections": [],
            "distinctions": [],
            "uncertainties": [],
            "geometry_queries": [],
        }
    )
    understanding_init.setdefault("scene_summary", "Incremental Mundo scene reconstruction.")
    understanding_init.setdefault("spaces", [])
    understanding_init.setdefault("connections", [])
    understanding_init.setdefault("distinctions", [])
    understanding_init.setdefault("uncertainties", [])
    understanding_init.setdefault("geometry_queries", [])

    response: dict[str, Any] = {
        "program": {
            "schema_version": 1,
            "rooms": deepcopy((existing_program or {}).get("rooms", [])),
            "objects": objects_out,
            "structures": deepcopy((existing_program or {}).get("structures", [])),
            "omissions": [],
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
            # Mark back/side boundaries visible to camera as solid if indoor, leaving behind camera unknown
            if response["spatial_contract"].get("boundaries"):
                for b in response["spatial_contract"]["boundaries"]:
                    b["kind"] = "unknown"

    try:
        state = initial_scene(response, seed_scene, geometry, open_air)
    except Exception:
        # Ultra-safe fallback: clear contract boundaries to unknown and recompile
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
        state = initial_scene(response, seed_scene, geometry, open_air)

    return state


def _check_part_revealed_in_depth(
    part_dict: dict[str, Any],
    ent_center_t: list[float],
    ent_yaw_deg: float,
    geometry: dict[str, np.ndarray],
    floor_y: float,
) -> bool:
    """Check if a previously inferred structural part now has direct observed depth support in any frame."""
    c_loc = np.asarray(part_dict.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
    s_loc = np.asarray(part_dict.get("size", [0.2, 0.2, 0.2]), dtype=np.float64)
    yr = math.radians(float(ent_yaw_deg))
    ca, sa = math.cos(yr), math.sin(yr)
    R_y = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)

    # Sample 3x3x3 points inside the part in Three.js world space -> convert to Mundo Z-up
    g = np.linspace(-0.35, 0.35, 3)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3) * s_loc + c_loc
    pts_t = grid @ R_y.T + np.asarray(ent_center_t, dtype=np.float64)
    # Convert Three.js Y-up -> Mundo Z-up
    pts_m = np.stack([pts_t[:, 0], -pts_t[:, 2], pts_t[:, 1] - float(floor_y)], axis=-1)

    h, w = geometry["depth"].shape[1:]
    hits = 0
    for f in range(len(geometry["depth"])):
        uv, z = project_points(pts_m, geometry["K"][f], geometry["c2w"][f])
        in_view = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        if not np.any(in_view):
            continue
        xi = np.rint(uv[in_view, 0]).astype(int)
        yi = np.rint(uv[in_view, 1]).astype(int)
        d_obs = geometry["depth"][f, yi, xi]
        v_obs = geometry["valid"][f, yi, xi].astype(bool)
        z_pt = z[in_view]
        near = v_obs & np.isfinite(d_obs) & (np.abs(d_obs - z_pt) <= np.maximum(0.14, 0.08 * z_pt))
        hits += int(near.sum())
    return hits >= 4


class IncrementalMundoPipeline:
    """Full 6-stage Mundo-aligned incremental reconstruction pipeline landing in Three.js."""

    def __init__(
        self,
        llm_client: DeepSeekV4FlashClient,
        pi3x_engine: NpuPi3XEngine | None = None,
        sam3_engine: NpuSam3Engine | None = None,
        boxer_engine: NpuBoxerEngine | None = None,
    ) -> None:
        self.llm = llm_client
        self.pi3x = pi3x_engine or NpuPi3XEngine()
        self.sam3 = sam3_engine or NpuSam3Engine()
        self.boxer = boxer_engine or NpuBoxerEngine()

    def engines_ready(self) -> dict[str, bool]:
        return {
            "pi3x": self.pi3x.available(),
            "sam3": self.sam3.available(),
            "boxer": self.boxer.available(),
        }

    async def _stage1_plan(
        self,
        rgb: np.ndarray,
        user_prompt: str,
        existing_plan: dict[str, Any] | None,
        existing_entities: dict[str, ProxyEntity],
        model: str | None,
    ) -> tuple[dict[str, Any], str, int]:
        """Stage 1: Mundo-aligned multimodal planning (categories, environment, floor probes, parts hints)."""
        if not self.llm.is_configured(model):
            return _fallback_plan(rgb, existing_plan), "", 0

        plan_rules = _load_mundo_prompt("plan.md")
        existing_summary = ""
        if existing_entities:
            roster = [
                {
                    "entity_id": eid,
                    "label": e.label,
                    "semantic": e.semantic,
                    "inferred_parts": [
                        p.get("name") for p in (e.description or {}).get("parts", []) if p.get("inferred")
                    ],
                }
                for eid, e in existing_entities.items()
            ]
            existing_summary = (
                "\nEXISTING PERSISTENT WORLD ENTITIES (preserve entity_id when visible; note if previously inferred parts are now visible):\n"
                + json.dumps(roster, ensure_ascii=False)
            )

        sys_prompt = (
            "You are Stage 1 (Scene Plan) of an incremental Mundo 3D proxy reconstruction system.\n"
            "Return ONLY one valid JSON object matching this schema:\n"
            "{\n"
            '  "environment": "indoor" | "outdoor" | "mixed",\n'
            '  "scene_style": "short style phrase",\n'
            '  "world_narrative": "one sentence summary",\n'
            '  "categories": ["concise English noun phrases, 10-20 visible object types, no floor/wall/ceiling"],\n'
            '  "floor_pixels": [{"frame": 0, "uv": [u_0_to_1, v_0_to_1]}, ... 5-8 spread points clearly on the floor/ground],\n'
            '  "level_surface": null | "ceiling" | "top" | "wall",\n'
            '  "level_pixels": [],\n'
            '  "requested_instances": [\n'
            '    {\n'
            '      "entity_id": "reuse existing entity_id if matching, else snake_case_id",\n'
            '      "label": "short label",\n'
            '      "category": "one of categories",\n'
            '      "supported_by": "floor" | "<parent_entity_id>" | "wall",\n'
            '      "parts": [\n'
            '        {"name": "part_name", "shape": "box"|"cylinder", "center": [lx,ly,lz], "size": [sx,sy,sz], "inferred": false}\n'
            '      ]\n'
            '    }\n'
            '  ]\n'
            "}\n"
            "Mark structurally occluded sub-parts (e.g. desk legs hidden behind foreground or cut by frame bottom) with \"inferred\": true.\n"
            "Keep parts concise (0-5 key structural parts per furniture item; omit decorative stickers/labels).\n"
            + (f"\nMUNDO PLAN GUIDELINES:\n{plan_rules[:1800]}\n" if plan_rules else "")
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Analyze this photo for 3D proxy planning. User note: {user_prompt or 'none'}."
                    f"{existing_summary}"
                ),
            },
            {"type": "image_url", "image_url": {"url": encode_image_data_url(rgb, max_side=768)}},
        ]

        try:
            reply = await self.llm.chat(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_content}],
                temperature=0.1,
                max_tokens=4096,
                model=model,
            )
            raw = _extract_json_object(reply.content)
            fb = _fallback_plan(rgb, existing_plan)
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
                "categories": cats[:28],
                "floor_pixels": floor_pixels,
                "level_surface": raw.get("level_surface"),
                "level_pixels": raw.get("level_pixels") or [],
                "requested_instances": raw.get("requested_instances") or [],
            }
            return plan, (reply.reasoning_content or ""), 1
        except Exception as exc:
            print(f"[IncrementalMundoPipeline] Plan LLM fallback: {exc}", flush=True)
            return _fallback_plan(rgb, existing_plan), f"plan_fallback: {exc}", 1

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
        """Stage 4: Mundo multimodal composition (BEV + RGB + seeds -> initial_scene with 1-shot repair & fallback)."""
        from .mundo_vendor.reconstruct.composition.compose import (
            OPEN_AIR_HELP,
            PROXY_HELP,
            SCHEMA_HELP,
            initial_scene,
            measured_seeds,
            repair_response,
            seed_record,
        )

        # Always compute deterministic baseline first so fallback is instant & guaranteed valid
        baseline = _deterministic_mundo_state(
            seed_scene,
            geometry,
            open_air=open_air,
            existing_program=existing_program,
            existing_contract=existing_contract,
            existing_understanding=existing_understanding,
            seed_id_map=seed_id_map,
        )
        if not self.llm.is_configured(model):
            return baseline, "", 0, "mundo_deterministic"

        bev_url = await asyncio.to_thread(_render_bev_data_url, seed_scene, geometry)
        try:
            m_seeds = await asyncio.to_thread(measured_seeds, seed_scene, geometry, True)
            seed_rows = [seed_record(o) for o in m_seeds[:28]]
        except Exception:
            seed_rows = [
                {
                    "id": o["id"],
                    "category": o.get("category", "object"),
                    "box": {k: o[k] for k in ("translation", "rotation", "scale")},
                }
                for o in seed_scene.get("objects", [])[:28]
            ]

        bounds_ctx = _build_observed_bounds_context(geometry)
        cam_positions = [[round(float(x), 3) for x in c[:3, 3]] for c in geometry["c2w"]]
        frame_count = len(geometry["depth"])

        sys_prompt = (
            "You are Stage 4 (Scene Composition) of an incremental Mundo 3D proxy world builder.\n"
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
            "4. Keep coordinates in Mundo canonical Z-up (floor z=0). Every object must cite valid frame indices in 0..N-1.\n"
        )

        payload_info: dict[str, Any] = {
            "frame_count": frame_count,
            "open_air": open_air,
            "camera_positions_mundo_zup": cam_positions,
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
                    "Compose the Mundo scene program from the photo, top-down BEV map, and measured 3D seeds:\n"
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
            und.setdefault("scene_summary", plan.get("world_narrative") or "Composed Mundo scene")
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
                obj.setdefault("reason", "Composed object")
                if not obj.get("evidence_views") and obj.get("box"):
                    obj["evidence_views"] = _evidence_views_for_box(obj["box"], geometry)

            # Ensure all unaccounted seed IDs are explicitly accounted or omitted cleanly before strict check
            seed_ids = {str(o["id"]) for o in seed_scene.get("objects", [])}
            used_sids = {
                str(sid)
                for o in resp["program"]["objects"] + resp["program"]["structures"] + resp["program"]["omissions"]
                for sid in (o.get("source_ids") or [])
            }
            leftover = sorted(seed_ids - used_sids)
            if leftover:
                resp["program"]["omissions"].append(
                    {"source_ids": leftover, "reason": "Merged or left out by composer"}
                )

            try:
                state = initial_scene(resp, seed_scene, geometry, open_air)
                return state, reasoning, calls, "mundo_llm"
            except Exception as err1:
                # 1-shot Mundo JSON-pointer repair
                repair_prompt = (
                    f"Your Mundo composition failed validation:\n{err1}\n\n"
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
                state = initial_scene(fixed_resp, seed_scene, geometry, open_air)
                return state, reasoning, calls, "mundo_llm_repaired"
        except Exception as exc:
            print(f"[IncrementalMundoPipeline] Composition fallback to deterministic Mundo state: {exc}", flush=True)
            return baseline, f"{reasoning}\n[compose_fallback]: {exc}".strip(), calls, "mundo_deterministic"

    def _stage5_deterministic_refine(
        self,
        state: dict[str, Any],
        seed_scene: dict[str, Any],
        geometry: dict[str, np.ndarray],
        masks: dict[str, Any] | None,
        mask_rows: dict[str, list[int]],
        open_air: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Stage 5: Zero-token deterministic Mundo refinement (structure -> carving -> scoring -> fit_points)."""
        from .mundo_vendor.reconstruct.composition.collision import wall_penetrations
        from .mundo_vendor.reconstruct.composition.compose import drop_unseen_surfaces
        from .mundo_vendor.reconstruct.composition.evidence import depth_check
        from .mundo_vendor.reconstruct.composition.program import compile_program
        from .mundo_vendor.reconstruct.composition.spaces import check_layout
        from .mundo_vendor.reconstruct.composition.structure import fit_to_depth
        from .mundo_vendor.reconstruct.refinement.alignment import carve_objects, score_objects, triage
        from .mundo_vendor.reconstruct.refinement.fit_points import fit_objects

        scene_frame = seed_scene["scene_frame"]
        units = seed_scene.get("units", "metres")
        scene_id = seed_scene.get("scene_id", "world")
        up = np.asarray(scene_frame.get("up", [0.0, 0.0, 1.0]), dtype=np.float64)

        diag: dict[str, Any] = {
            "structure_fit": None,
            "carving": None,
            "point_fit": None,
            "scores": {},
            "triage": {},
            "wall_penetrations": [],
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

        # 5.2 Multi-view 8^3 free-space carving (trims boxes seen-through from any accumulated view!)
        try:
            carved_state, carve_rep = carve_objects(state, scene, geometry, up, open_air=open_air)
            if carve_rep.get("carved"):
                state = carved_state
                scene = compile_program(state["program"], scene_frame, units, scene_id)
            diag["carving"] = carve_rep
        except Exception as exc:
            diag["carving"] = {"error": str(exc)}

        # 5.3 Occlusion-aware mask coverage/tightness scoring + automatic point-cloud refit
        if masks is not None and len(masks.get("frames", [])) > 0:
            try:
                obj_mask_rows: dict[str, list[int]] = {}
                for prog_obj in state["program"].get("objects", []):
                    rows = [r for sid in prog_obj.get("source_ids", []) for r in mask_rows.get(sid, [])]
                    if rows:
                        obj_mask_rows[prog_obj["id"]] = rows
                compiled_objs = [o for o in scene["objects"] if o["id"] in obj_mask_rows]
                scores = score_objects(compiled_objs, obj_mask_rows, masks, geometry)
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
                        state, scene, mask_rows, masks, geometry, failing, mode="tight"
                    )
                    if fit_rep.get("accepted"):
                        state = fitted_state
                        scene = compile_program(state["program"], scene_frame, units, scene_id)
                        # Re-score after fit
                        compiled_objs = [o for o in scene["objects"] if o["id"] in obj_mask_rows]
                        diag["scores"] = score_objects(compiled_objs, obj_mask_rows, masks, geometry)
                        diag["triage"] = triage(diag["scores"])
                    diag["point_fit"] = fit_rep
            except Exception as exc:
                diag["point_fit"] = {"error": str(exc)}

        # 5.4 Drop unseen working ceilings (for observed_extent fallback) & run Mundo review diagnostics
        try:
            drop_unseen_surfaces(scene)
        except Exception:
            pass
        try:
            diag["wall_penetrations"] = wall_penetrations(scene)
        except Exception:
            pass
        try:
            diag["layout_issues"] = check_layout(scene, state["contract"], geometry)
        except Exception:
            pass
        try:
            diag["depth_check"] = depth_check(scene, geometry)
        except Exception:
            pass

        return state, scene, diag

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
        """Execute the complete 6-stage Incremental Mundo Pipeline and update ``proxy`` atomically."""
        t_start = time.perf_counter()
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        base_version = proxy.version
        active_model = self.llm.resolve_model(model)
        old_log = list((proxy.harness_report or {}).get("observation_log", [])) if supplement else []
        prior_frames = list(proxy.observation_frames) if supplement else []
        previous_entities = dict(proxy.entities) if supplement else {}
        existing_prog = deepcopy(proxy.mundo_program) if supplement else None
        existing_contract = deepcopy(proxy.mundo_contract) if supplement else None
        existing_understanding = deepcopy(proxy.mundo_understanding) if supplement else None

        async def emit(stage: str, msg: str, extra: dict[str, Any] | None = None) -> None:
            if progress_cb is not None:
                await progress_cb(stage, msg, extra)

        # ---- STAGE 1: PLAN ----
        await emit("mundo_plan", "1/6 · Mundo 多模态场景规划与品类词表提取…")
        plan, plan_reasoning, plan_calls = await self._stage1_plan(
            rgb_arr,
            user_prompt=user_prompt,
            existing_plan=proxy.mundo_plan if supplement else None,
            existing_entities=previous_entities,
            model=active_model,
        )
        open_air = plan["environment"] == "outdoor"
        categories = list(plan["categories"])

        # ---- STAGE 2: GEOMETRY & INCREMENTAL 6-DoF REGISTRATION ----
        await emit(
            "mundo_geometry",
            "2/6 · Pi3X 6-DoF 增量视角配准与度量尺度锁定…" if supplement else "2/6 · Pi3X 几何重建与 Mundo Z-up 基准对齐…",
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

        if not supplement or proxy.mundo_geometry is None:
            if self.pi3x.available():
                raw_geo = await _run_npu(self.pi3x.predict_views, [rgb_arr], max_side=640)
                anchored_geo, metric_scale = self.pi3x.anchor_metric_scale(raw_geo, depth)
                sim3_info["metric_scale"] = round(metric_scale, 4)
            else:
                if depth is None:
                    raise ValueError("Neither Pi3X engine nor metric depth map is available")
                anchored_geo = _geometry_from_depth_fallback(rgb_arr, depth, fov_deg=fov_deg)
                sim3_info["metric_scale"] = 1.0

            geometry, scene_frame, floor_y = await asyncio.to_thread(
                _apply_canonical_frame_in_memory, anchored_geo, plan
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
            locked_geo = proxy.mundo_geometry
            scene_frame = deepcopy(proxy.mundo_scene_frame) or {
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

            # Check if this photo is from the exact same tripod camera before invoking multi-view Pi3X
            pose_check = await asyncio.to_thread(
                estimate_incremental_camera_pose, rgb_canon, float(proxy.camera_pitch_deg), fov_deg, prior_frames
            )
            if pose_check.get("mode") == "same_view":
                is_same_view = True
                pose_mode = "same_view"
                matched_idx = max(0, min(len(locked_geo["c2w"]) - 1, int(pose_check.get("matched_photo", 1)) - 1))
                if self.pi3x.available():
                    single_geo = await _run_npu(self.pi3x.predict_views, [rgb_canon], max_side=max(h_geo, w_geo))
                    single_geo, m_scale = self.pi3x.anchor_metric_scale(single_geo, depth)
                    d_new = single_geo["depth"][0]
                    c_new = single_geo["confidence"][0]
                    v_new = single_geo["valid"][0]
                else:
                    d_new = (
                        np.asarray(Image.fromarray(depth.astype(np.float32), mode="F").resize((w_geo, h_geo), Image.Resampling.BILINEAR), dtype=np.float32)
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
            elif self.pi3x.available():
                pose_mode = "pi3x_6dof"
                reg = await _run_npu(
                    self.pi3x.register_incremental_view,
                    proxy.mundo_rgbs,
                    locked_geo,
                    rgb_canon,
                )
                new_geo_frame = {k: reg[k] for k in ("K", "c2w", "depth", "confidence", "valid")}
                sim3_info = {
                    "mode": "pi3x_6dof",
                    "sim3_scale": reg["sim3_scale"],
                    "align_rms_m": reg["align_rms_m"],
                    "anchors_used": reg["anchors_used"],
                }
            else:
                # Offline fallback pose registration using observations.estimate_camera_pose
                pose_mode = str(pose_check.get("mode", "incremental_fallback"))
                c2w_est = three_camera_to_mundo_c2w(
                    pose_check.get("cam_pos") or [0.0, 0.0, 0.0],
                    yaw_deg=float(pose_check.get("cam_yaw_deg") or 0.0),
                    pitch_deg=float(proxy.camera_pitch_deg or 0.0),
                    floor_y=floor_y,
                ).astype(np.float32)
                d_new = (
                    np.asarray(Image.fromarray(depth.astype(np.float32), mode="F").resize((w_geo, h_geo), Image.Resampling.BILINEAR), dtype=np.float32)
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
            rgbs_all = [*proxy.mundo_rgbs, rgb_canon]
            new_frame_idx = len(rgbs_all) - 1

        geo_ms = round((time.perf_counter() - t_geo0) * 1000.0, 1)

        # ---- STAGE 3: PROPOSALS (SAM 3 + BOXER + MUNDO LIFTING & FUSION) ----
        await emit("mundo_proposals", "3/6 · SAM 3 实例/结构分割 + Boxer 3D OBB 融合提议…")
        t_prop0 = time.perf_counter()
        masks_all = deepcopy(proxy.mundo_masks) if supplement else None
        if self.sam3.available():
            new_masks = await _run_npu(
                self.sam3.segment_frame,
                rgb_canon,
                categories,
                frame_idx=new_frame_idx,
                target_hw=(h_geo, w_geo),
            )
            masks_all = merge_mundo_mask_records(masks_all, new_masks)

        # Lift accumulated SAM 3 masks across all frames using Mundo's lifting.propose
        mask_boxes: list[dict[str, Any]] = []
        lifted_rows_list: list[list[int]] = []
        if masks_all is not None and len(masks_all.get("frames", [])) > 0:
            try:
                non_struct = ~masks_all["structural"][masks_all["label_ids"]]
                if np.any(non_struct):
                    idx_keep = np.flatnonzero(non_struct)
                    unpacked = unpack_masks(masks_all["masks"][idx_keep], tuple(masks_all["shape"]))
                    raw_lifted, raw_groups = await asyncio.to_thread(
                        propose,
                        masks_all["frames"][idx_keep],
                        masks_all["label_ids"][idx_keep],
                        masks_all["scores"][idx_keep],
                        unpacked,
                        [str(x) for x in masks_all["labels"]],
                        geometry,
                        min_views=1,
                    )
                    mask_boxes = raw_lifted
                    # Remap lifted row indices back to full masks_all indices (list aligned with mask_boxes)
                    lifted_rows_list = [[int(idx_keep[r]) for r in grp] for grp in raw_groups]
            except Exception as exc:
                print(f"[IncrementalMundoPipeline] Mask lifting warning: {exc}", flush=True)

        # Boxer 3D OBB detection (indoor/mixed, matching Mundo pipeline.py)
        boxer_boxes: list[dict[str, Any]] = []
        if not open_air and self.boxer.available():
            try:
                boxer_boxes = await _run_npu(
                    self.boxer.detect_3d_boxes,
                    rgbs_all,
                    geometry,
                    categories,
                )
            except Exception as exc:
                print(f"[IncrementalMundoPipeline] Boxer warning (continuing with SAM 3 lifted OBBs): {exc}", flush=True)

        # Fuse Boxer + SAM 3 lifted boxes using Mundo's lifting.merge_boxes
        try:
            fused_boxes, fused_mask_rows = await asyncio.to_thread(
                merge_boxes, boxer_boxes, mask_boxes, lifted_rows_list
            )
        except Exception:
            fused_boxes = boxer_boxes or mask_boxes
            fused_mask_rows = {o["id"]: grp for o, grp in zip(mask_boxes, lifted_rows_list)}

        prop_ms = round((time.perf_counter() - t_prop0) * 1000.0, 1)

        seed_scene: dict[str, Any] = {
            "scene_id": proxy.world_id if supplement else f"world_{proxy.version + 1}",
            "units": "metres",
            "scene_frame": scene_frame,
            "objects": fused_boxes,
        }

        # ---- STAGE 4: INCREMENTAL ASSOCIATION + MUNDO COMPOSITION ----
        await emit("mundo_compose", f"4/6 · 增量实体对齐与 Mundo 场景程序组合（{len(fused_boxes)} 个 3D 提议）…")
        seed_id_map: dict[str, str] = {}
        existing_prog_objs = {
            str(o["id"]): o for o in (existing_prog or {}).get("objects", [])
        }
        claimed_ids: set[str] = set()
        for s_obj in fused_boxes:
            matched_eid = _match_seed_to_existing(s_obj, str(s_obj.get("category", "")), existing_prog_objs, claimed_ids)
            if matched_eid:
                seed_id_map[str(s_obj["id"])] = matched_eid
                claimed_ids.add(matched_eid)

        state, compose_reasoning, compose_calls, compose_source = await self._stage4_compose(
            rgb_canon,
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

        # ---- STAGE 5: DETERMINISTIC MUNDO REFINEMENT (0 LLM TOKENS) ----
        await emit("mundo_refine", "5/6 · Mundo 确定性精修（深度贴合 · 8³自由空间雕刻 · 点云重拟合）…")
        t_ref0 = time.perf_counter()
        state, mundo_scene, diagnostics = await asyncio.to_thread(
            self._stage5_deterministic_refine,
            state,
            seed_scene,
            geometry,
            masks_all,
            fused_mask_rows,
            open_air,
        )
        refine_ms = round((time.perf_counter() - t_ref0) * 1000.0, 1)

        # ---- STAGE 6: COMPILE TO THREE.JS Y-UP WorldProxyState + POINT CLOUD + TRAJECTORY RIGS ----
        await emit("mundo_threejs", "6/6 · 编译 Three.js 可交互世界、多视角点云与碰撞安全相机轨迹…")
        compiled = await asyncio.to_thread(compile_mundo_scene_for_three, mundo_scene, floor_y=floor_y)
        pc_xyz, pc_rgb = await asyncio.to_thread(build_viewer_pointcloud, rgbs_all, geometry, floor_y=floor_y)

        cam0_three = mundo_c2w_to_three_camera(
            geometry["c2w"][0], K=geometry["K"][0], image_size=(w_geo, h_geo), floor_y=floor_y
        )
        cur_cam_three = mundo_c2w_to_three_camera(
            geometry["c2w"][-1], K=geometry["K"][-1], image_size=(w_geo, h_geo), floor_y=floor_y
        )

        # Build candidate WorldProxyState preserving world_id on supplement!
        candidate = WorldProxyState()
        candidate.reset_from_pointcloud(
            xyz=pc_xyz,
            rgb=pc_rgb,
            prompt=user_prompt or plan.get("world_narrative", ""),
            fov_deg=cam0_three["fov"],
            compositional=True,
            bg_mesh=compiled["bg_mesh"],
            source_rgb=rgb_canon,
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

        # Populate room_shell_spec for backward compatibility with Blender & legacy UI widgets
        env_type = "outdoor_open" if open_air else "indoor_room"
        candidate.room_shell_spec = {
            "environment_type": env_type,
            "yaw_deg": 0.0,
            "camera_pitch_deg": cam0_three["pitch_deg"],
            "bounds_min": compiled["bounds_min"],
            "bounds_max": compiled["bounds_max"],
            "openings": [],
            "mundo_rooms": len(state["program"].get("rooms", [])),
            "collision_walls": compiled["collision_walls"],
            "floor_polygons_xz": compiled["floor_polygons_xz"],
        }

        # Map plan's structural part hints by entity_id / category
        plan_parts_by_id: dict[str, list[dict[str, Any]]] = {}
        for inst in plan.get("requested_instances", []) or []:
            if isinstance(inst, dict) and inst.get("parts"):
                iid = _slugify_id(str(inst.get("entity_id") or inst.get("label") or ""))
                if iid:
                    plan_parts_by_id[iid] = inst["parts"]

        prog_by_id = {str(o["id"]): o for o in state["program"].get("objects", [])}
        scores_map = diagnostics.get("scores") or {}

        seen_in_latest: set[str] = set()
        completed_ids: list[str] = []
        revised_ids: list[str] = []
        unchanged_ids: list[str] = []

        for sem_idx, (oid, em) in enumerate(compiled["entity_meshes"].items(), start=1):
            p_obj = prog_by_id.get(oid, {})
            pose = em["pose"]
            prev_ent = previous_entities.get(oid) if supplement else None

            # Determine if visible in latest frame
            ev_views = p_obj.get("evidence_views") or []
            seen_now = any(int(v.get("frame", -1)) == new_frame_idx for v in ev_views) or (not supplement)
            if seen_now:
                seen_in_latest.add(oid)

            # Determine support label
            sup_raw = (p_obj.get("support") or {}).get("target")
            if not sup_raw or str(sup_raw).startswith("floor:"):
                sup_label = "floor"
            else:
                sup_label = str(sup_raw)

            # Structural parts & observed/inferred confidence evolution!
            old_parts = list((prev_ent.description or {}).get("parts", [])) if prev_ent else []
            parts_list = deepcopy(old_parts) if old_parts else deepcopy(plan_parts_by_id.get(oid, []))
            upgraded_inferred = False
            if parts_list:
                for pt in parts_list:
                    if pt.get("inferred"):
                        if _check_part_revealed_in_depth(pt, pose["center"], pose["yaw_deg"], geometry, floor_y):
                            pt["inferred"] = False
                            upgraded_inferred = True

            # Build mesh: if entity has multi-part structural parts (e.g. desk top + inferred legs),
            # compile parametric part mesh so Three.js dual-material (observed solid vs inferred amber wireframe) works!
            ent_mesh: MeshData = em["mesh"]
            ent_edges_b64 = em["edges_f32_b64"]
            ent_num_edges = em["num_edges"]
            if parts_list and any(isinstance(p, dict) and p.get("size") for p in parts_list):
                try:
                    pm_mesh = _compile_parts_mesh(parts_list, pose["size"], em["color"])
                    if pm_mesh is not None:
                        ent_mesh = pm_mesh
                        segs = crease_edges(ent_mesh.vertices.astype(np.float64), ent_mesh.faces)
                        if len(segs) > 0:
                            import base64

                            ent_edges_b64 = base64.b64encode(
                                np.ascontiguousarray(segs.reshape(-1, 3), dtype="<f4").tobytes()
                            ).decode("ascii")
                            ent_num_edges = int(len(segs))
                except Exception:
                    pass

            # Project bbox_norm for latest visible view
            bbox_norm: list[int] | None = None
            for ev in reversed(ev_views):
                if ev.get("bbox") and len(ev["bbox"]) == 4:
                    bbox_norm = [int(round(float(c) * 1000.0)) for c in ev["bbox"]]
                    break

            ent_desc = {
                "entity_id": oid,
                "label": em["label"],
                "semantic": em["category"],
                "center": pose["center"],
                "size": pose["size"],
                "yaw_deg": pose["yaw_deg"],
                "color": em["color"],
                "supported_by": sup_label,
                "parts": parts_list,
                "mundo_box": p_obj.get("box"),
            }
            ent = ProxyEntity(
                entity_id=oid,
                label=em["label"],
                semantic=em["category"],
                proxy_role="fine",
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
                mesh_method="mundo_proxy",
                confidence_tier="exact" if (oid in scores_map and scores_map[oid].get("coverage", 0) >= 0.5) else "coarse",
                zone="zone_0_measured" if seen_now else "zone_1_adjacent",
                is_movable=True,
                evidence_refs=(list(prev_ent.evidence_refs) if prev_ent else [])
                + ([f"photo_{new_frame_idx + 1}:{oid}"] if seen_now else []),
                mesh=ent_mesh,
                description=ent_desc,
                edges_f32_b64=ent_edges_b64,
                num_edges=ent_num_edges,
                mundo_box=p_obj.get("box"),
                mundo_score=scores_map.get(oid),
            )
            candidate.entities[oid] = ent

            if not supplement:
                candidate.entity_update_status[oid] = "initial"
            elif prev_ent is None:
                candidate.entity_update_status[oid] = "added"
            elif not seen_now:
                candidate.entity_update_status[oid] = "retained"
            elif upgraded_inferred:
                candidate.entity_update_status[oid] = "completed"
                completed_ids.append(oid)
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

        # Store persistent Mundo state on candidate
        candidate.mundo_rgbs = rgbs_all
        candidate.mundo_geometry = geometry
        candidate.mundo_masks = masks_all
        candidate.mundo_boxer_boxes = boxer_boxes
        candidate.mundo_plan = plan
        candidate.mundo_scene_frame = scene_frame
        candidate.mundo_program = state["program"]
        candidate.mundo_contract = state["contract"]
        candidate.mundo_understanding = state["understanding"]
        candidate.mundo_scene = mundo_scene
        candidate.mundo_diagnostics = diagnostics

        # Plan collision-free C2 camera rigs via Mundo's trajectory.plan
        try:
            camera_rigs = await asyncio.to_thread(
                plan_threejs_camera_rigs,
                mundo_scene,
                geometry["c2w"][-1],
                geometry["K"][-1],
                floor_y=floor_y,
                image_size=(w_geo, h_geo),
            )
        except Exception as exc:
            camera_rigs = [{"rig_id": "mundo_error", "error": str(exc)}]
        candidate.mundo_camera_rigs = camera_rigs

        # Update observation_frames with exact 6-DoF Three.js camera poses
        frame_num = len(old_log) + 1
        obs_rec = {
            "photo": frame_num,
            "rgb_small": make_observation_thumb(rgb_canon),
            "fov_deg": cur_cam_three["fov"],
            "pitch_deg": cur_cam_three["pitch_deg"],
            "cam_pos": cur_cam_three["position"],
            "cam_yaw_deg": cur_cam_three["yaw_deg"],
            "pose_mode": pose_mode,
        }
        candidate.observation_frames = [*prior_frames, obs_rec] if supplement else [obs_rec]

        if proxy.version != base_version:
            raise ValueError("建模期间场景已被编辑，请重新提交")

        # Extract unknown frontier descriptions from Mundo spatial_contract
        frontiers = []
        for b in (state.get("contract") or {}).get("boundaries", []):
            if b.get("kind") == "unknown":
                frontiers.append(
                    {
                        "room_id": b.get("room_id"),
                        "edge": b.get("edge"),
                        "kind": "unknown_frontier",
                        "reason": b.get("reason", "Unobserved boundary"),
                    }
                )

        cam_pose_summary = {
            "cam_yaw_deg": cur_cam_three["yaw_deg"],
            "cam_pos": cur_cam_three["position"],
            "pitch_deg": cur_cam_three["pitch_deg"],
            "pose_mode": pose_mode,
            **sim3_info,
        }
        report = {
            "harness_version": PIPELINE_VERSION,
            "pipeline_mode": "mundo_incremental",
            "model_used": active_model if (plan_calls + compose_calls) > 0 else None,
            "description_source": compose_source,
            "engines_used": self.engines_ready(),
            "timings_ms": {
                "geometry": geo_ms,
                "proposals": prop_ms,
                "refine": refine_ms,
                "total": round((time.perf_counter() - t_start) * 1000.0, 1),
            },
            "pose_registration": cam_pose_summary,
            "planner_reasoning": "\n".join(x for x in (plan_reasoning, compose_reasoning) if x),
            "sam_ms": prop_ms,
            "mundo_plan": plan,
            "mundo_diagnostics": {
                "carved_count": len((diagnostics.get("carving") or {}).get("carved", [])),
                "triage": diagnostics.get("triage") or {},
                "wall_penetrations": len(diagnostics.get("wall_penetrations") or []),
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
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "observation_log": [
                *old_log,
                {
                    "photo": frame_num,
                    "mode": (
                        "same_view_mundo_supplement"
                        if (supplement and is_same_view)
                        else ("multi_angle_mundo_6dof" if supplement else "mundo_init")
                    ),
                    "camera_pose": cam_pose_summary,
                    "added": sorted(candidate.entities.keys() - previous_entities.keys())
                    if supplement
                    else sorted(candidate.entities.keys()),
                    "completed": sorted(completed_ids),
                    "matched": sorted(seen_in_latest & previous_entities.keys()),
                    "revised": sorted(completed_ids + revised_ids),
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
            f"Mundo 增量构建完成：共 {len(candidate.entities)} 个持久实体 · {len(rgbs_all)} 视角 · "
            f"{len(state['program'].get('rooms', []))} 个多边形空间",
        )
        return report
