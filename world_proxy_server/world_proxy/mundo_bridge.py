"""Bridge between vendored Mundo core (Z-up, OpenCV) and Three.js WorldProxyState (Y-up, OpenGL).

Coordinate convention
---------------------
- Mundo canonical frame (``MUNDO_ZUP``):
    +X right, +Y forward, +Z up, floor at ``z = 0``.
    Cameras are OpenCV ``c2w`` (+X right, +Y down, +Z forward).
- Three.js / ``WorldProxyState`` frame (``THREE_YUP``):
    +X right, +Y up, -Z forward, floor at ``y = floor_y`` (typically negative, camera 0 near origin).
    Cameras are OpenGL (+X right, +Y up, -Z forward).

The exact proper orthogonal change of basis (det = +1, preserving triangle winding and handedness) is:
    R_M2T = [[1, 0, 0],
             [0, 0, 1],
             [0, -1, 0]]
    p_three = R_M2T @ p_mundo + [0, floor_y, 0]
    p_mundo = R_M2T.T @ (p_three - [0, floor_y, 0])
"""

from __future__ import annotations

import base64
import math
from typing import Any

import numpy as np

from .mesh_builder import MeshData, compute_vertex_normals
from .mundo_vendor.program.mesh import (
    MeshPart,
    matrix_quaternion,
    rotation_matrix,
    scene_geometry,
)
from .mundo_vendor.proxy.renderer import (
    PLAIN_SURFACES,
    category_color,
    crease_edges,
    layout_boundary_edges,
    smooth_wall_joins,
)

# Proper orthogonal basis change: Mundo Z-up -> Three.js Y-up (det = +1)
R_M2T = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
R_T2M = R_M2T.T
CV_TO_GL_CAM = np.diag([1.0, -1.0, -1.0])

LAYOUT_CATEGORIES = frozenset({"floor", "wall", "ceiling"}) | PLAIN_SURFACES
DEFAULT_DEPTH_STEP = 0.08
DEFAULT_MAX_POINTS = 100000


def mundo_to_three_points(pts_m: np.ndarray, floor_y: float = 0.0) -> np.ndarray:
    """Convert (..., 3) points from Mundo Z-up (floor z=0) to Three.js Y-up (floor y=floor_y)."""
    arr = np.asarray(pts_m, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32).reshape(-1, 3)
    shape = arr.shape
    flat = arr.reshape(-1, 3)
    out = flat @ R_M2T.T
    out[:, 1] += float(floor_y)
    return out.reshape(shape).astype(np.float32)


def three_to_mundo_points(pts_t: np.ndarray, floor_y: float = 0.0) -> np.ndarray:
    """Convert (..., 3) points from Three.js Y-up (floor y=floor_y) to Mundo Z-up (floor z=0)."""
    arr = np.asarray(pts_t, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float64).reshape(-1, 3)
    shape = arr.shape
    flat = arr.reshape(-1, 3).copy()
    flat[:, 1] -= float(floor_y)
    out = flat @ R_T2M.T
    return out.reshape(shape)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> list[float]:
    """Convert a 3x3 proper rotation matrix to Three.js quaternion [x, y, z, w]."""
    wxyz = matrix_quaternion(np.asarray(R, dtype=np.float64))
    return [float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0])]


def _euler_yxz_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Three.js FPS camera rotation Euler(pitch, yaw, 0, 'YXZ') = R_y(yaw) @ R_x(pitch)."""
    yr = math.radians(float(yaw_deg))
    pr = math.radians(float(pitch_deg))
    cy, sy = math.cos(yr), math.sin(yr)
    cp, sp = math.cos(pr), math.sin(pr)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    return ry @ rx


def mundo_c2w_to_three_camera(
    c2w_m: np.ndarray,
    K: np.ndarray | None = None,
    image_size: tuple[int, int] | None = None,
    floor_y: float = 0.0,
) -> dict[str, Any]:
    """Convert Mundo OpenCV c2w (4x4, Z-up) to a Three.js camera dict (Y-up, OpenGL)."""
    pose = np.asarray(c2w_m, dtype=np.float64)
    pos_t = (R_M2T @ pose[:3, 3]) + np.array([0.0, float(floor_y), 0.0], dtype=np.float64)
    R_three = R_M2T @ pose[:3, :3] @ CV_TO_GL_CAM
    # Forward in Three.js camera coords is local -Z -> -R_three[:, 2]
    fwd = -R_three[:, 2]
    horiz = max(1e-8, math.hypot(float(fwd[0]), float(fwd[2])))
    # In Three.js Euler('YXZ'): fwd = (-sin(yaw)*cos(pitch), sin(pitch), -cos(yaw)*cos(pitch))
    yaw_deg = math.degrees(math.atan2(float(-fwd[0]), float(-fwd[2])))
    pitch_deg = math.degrees(math.atan2(float(fwd[1]), horiz))

    fov_deg = 60.0
    if K is not None and image_size is not None:
        K_arr = np.asarray(K, dtype=np.float64)
        _, h = image_size
        fy = float(K_arr[1, 1])
        if fy > 1e-3 and h > 0:
            fov_deg = float(np.clip(2.0 * math.degrees(math.atan2(h * 0.5, fy)), 20.0, 115.0))

    return {
        "position": [round(float(v), 5) for v in pos_t],
        "quaternion": [round(float(v), 6) for v in _rotmat_to_quat_xyzw(R_three)],
        "yaw_deg": round(float(yaw_deg), 3),
        "pitch_deg": round(float(pitch_deg), 3),
        "fov": round(float(fov_deg), 2),
    }


def three_camera_to_mundo_c2w(
    position: list[float] | np.ndarray,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    floor_y: float = 0.0,
) -> np.ndarray:
    """Convert a Three.js FPS camera (position, yaw_deg, pitch_deg) to Mundo OpenCV c2w (4x4, Z-up)."""
    pos_t = np.asarray(position, dtype=np.float64).reshape(3)
    R_three = _euler_yxz_matrix(yaw_deg, pitch_deg)
    R_m = R_T2M @ R_three @ CV_TO_GL_CAM
    t_m = R_T2M @ (pos_t - np.array([0.0, float(floor_y), 0.0], dtype=np.float64))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R_m
    c2w[:3, 3] = t_m
    return c2w


def intrinsics_from_fov(width: int, height: int, fov_deg: float = 60.0) -> np.ndarray:
    """Construct an OpenCV pinhole intrinsic matrix K matching Three.js vertical FOV."""
    fy = (float(height) * 0.5) / math.tan(math.radians(float(fov_deg)) * 0.5)
    return np.array(
        [
            [fy, 0.0, (float(width) - 1.0) * 0.5],
            [0.0, fy, (float(height) - 1.0) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def mundo_box_to_three_pose(box: dict[str, Any], floor_y: float = 0.0) -> dict[str, Any]:
    """Convert a Mundo box ({translation, rotation wxyz, scale}) to Three.js pose parameters."""
    t_m = np.asarray(box["translation"], dtype=np.float64).reshape(3)
    s_m = np.asarray(box["scale"], dtype=np.float64).reshape(3)
    q_wxyz = np.asarray(box.get("rotation", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(4)
    R_m = rotation_matrix(q_wxyz)

    center_t = (R_M2T @ t_m) + np.array([0.0, float(floor_y), 0.0], dtype=np.float64)
    # Mundo local X -> Three local X, Mundo local Z -> Three local Y, Mundo local Y -> Three local -Z
    size_t = np.array([max(0.04, s_m[0]), max(0.04, s_m[2]), max(0.04, s_m[1])], dtype=np.float64)
    # Extract yaw around Mundo +Z (which equals yaw around Three +Y!)
    x_axis_m = R_m[:, 0]
    yaw_rad = math.atan2(float(x_axis_m[1]), float(x_axis_m[0]))
    yaw_deg = math.degrees(yaw_rad)

    R_three_full = R_M2T @ R_m @ R_T2M
    return {
        "center": [float(v) for v in center_t],
        "size": [float(v) for v in size_t],
        "yaw_deg": float(yaw_deg),
        "rotation_matrix_three": R_three_full,
    }


def three_pose_to_mundo_box(
    center: list[float],
    size: list[float],
    yaw_deg: float = 0.0,
    floor_y: float = 0.0,
) -> dict[str, Any]:
    """Convert Three.js entity pose (center, size, yaw_deg) to a Mundo upright box dict."""
    c_m = three_to_mundo_points(np.asarray(center, dtype=np.float64), floor_y=floor_y).reshape(3)
    # Inverse of size_t = [sx_m, sz_m, sy_m] -> s_m = [sx_t, sz_t, sy_t]
    s_m = [max(0.04, float(size[0])), max(0.04, float(size[2])), max(0.04, float(size[1]))]
    yr = math.radians(float(yaw_deg))
    q_wxyz = [math.cos(yr * 0.5), 0.0, 0.0, math.sin(yr * 0.5)]
    return {
        "translation": [float(v) for v in c_m],
        "rotation": [float(v) for v in q_wxyz],
        "scale": [float(v) for v in s_m],
    }


def _pack_segments_b64(segments_t: np.ndarray) -> str:
    """Base64-encode (E, 2, 3) float32 edge segments for Three.js LineSegments."""
    if segments_t is None or len(segments_t) == 0:
        return ""
    arr = np.ascontiguousarray(segments_t.reshape(-1, 3), dtype="<f4")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _is_layout_object(obj: dict[str, Any]) -> bool:
    cat = str(obj.get("category", "object")).lower()
    oid = str(obj.get("id", ""))
    if cat in LAYOUT_CATEGORIES:
        return True
    if oid.startswith(("layout_", "room_", "shell_", "ground_", "open_ground")):
        return True
    return False


def compile_mundo_scene_for_three(
    mundo_scene: dict[str, Any],
    floor_y: float = -1.2,
) -> dict[str, Any]:
    """Compile a Mundo scene JSON into Three.js-ready geometry, crease edges, and collision surfaces.

    Returns a dictionary containing:
    - ``bg_mesh``: ``MeshData`` (Y-up) combining all layout surfaces (floors, walls with cut openings,
      ceilings, terrain/horizon) with per-surface ``parts_meta`` (including ``layer`` & ``is_ceiling``).
    - ``bg_edges_f32_b64``: base64 float32 ``(2*E, 3)`` crisp Mundo crease/boundary line segments.
    - ``bg_num_edges``: int count of line segments.
    - ``entity_meshes``: ``dict[object_id, dict]`` with local-space ``MeshData``, ``edges_f32_b64``,
      ``num_edges``, ``pose`` (Three.js ``center``, ``size``, ``yaw_deg``), ``category``, ``label``, ``color``.
    - ``collision_walls``: list of 2D wall footprints ``{"polygon_xz": [[x,z], ...], "y_min": ..., "y_max": ...}``
      for accurate Three.js walk-mode collision across polygonal rooms and open doorways.
    - ``floor_polygons_xz``: list of walkable 2D floor polygons in Three.js XZ coordinates.
    - ``bounds_min`` / ``bounds_max``: overall Y-up bounding box for fallback/UI camera framing.
    """
    objects_by_id = {str(o["id"]): o for o in mundo_scene.get("objects", [])}
    parts: list[MeshPart] = scene_geometry(mundo_scene)
    custom_edges = {**layout_boundary_edges(parts), **smooth_wall_joins(parts)}

    bg_verts: list[np.ndarray] = []
    bg_faces: list[np.ndarray] = []
    bg_cols: list[np.ndarray] = []
    bg_parts_meta: list[dict[str, Any]] = []
    bg_edge_segs_m: list[np.ndarray] = []
    bg_v_offset = 0
    bg_f_offset = 0

    collision_walls: list[dict[str, Any]] = []
    floor_polygons_xz: list[list[list[float]]] = []

    # Group non-layout parts by object_id
    ent_parts_grouped: dict[str, list[MeshPart]] = {}

    for part in parts:
        obj = objects_by_id.get(part.object_id, {})
        cat = str(obj.get("category", part.category or "object")).lower()
        if _is_layout_object(obj) or cat in LAYOUT_CATEGORIES:
            v_m = np.asarray(part.vertices, dtype=np.float64)
            f = np.asarray(part.faces, dtype=np.uint32)
            if len(v_m) == 0 or len(f) == 0:
                continue
            v_t = mundo_to_three_points(v_m, floor_y=floor_y)
            rgb_01 = category_color(cat)
            rgb_u8 = np.clip(np.rint(rgb_01 * 255.0), 0, 255).astype(np.uint8)
            cols = np.broadcast_to(rgb_u8[None, :], (len(v_t), 3)).copy()

            bg_verts.append(v_t)
            bg_faces.append(f + bg_v_offset)
            bg_cols.append(cols)
            f_start = bg_f_offset
            f_end = bg_f_offset + len(f)
            layer = cat if cat in {"floor", "wall", "ceiling"} else "floor"
            bg_parts_meta.append(
                {
                    "name": f"{part.object_id}/{part.part_id}",
                    "object_id": part.object_id,
                    "part_id": part.part_id,
                    "category": cat,
                    "layer": layer,
                    "is_ceiling": bool(layer == "ceiling"),
                    "inferred": False,
                    "face_start": int(f_start),
                    "face_end": int(f_end),
                }
            )
            bg_v_offset += len(v_t)
            bg_f_offset = f_end

            # Crease edges (skip plain ground/water surfaces just like Mundo viewer/renderer)
            if cat not in PLAIN_SURFACES:
                key = (part.object_id, part.part_id)
                segs = custom_edges.get(key)
                if segs is None:
                    segs = crease_edges(v_m, f)
                if segs is not None and len(segs) > 0:
                    bg_edge_segs_m.append(segs)

            # Extract wall collision AABB/OBB in XZ (skip high transoms above eye height > 2.0m above floor)
            if cat == "wall":
                y_min = float(v_t[:, 1].min())
                y_max = float(v_t[:, 1].max())
                # Only block walking if the wall segment overlaps body height [floor_y + 0.1, floor_y + 1.85]
                if y_min < floor_y + 1.75 and y_max > floor_y + 0.15:
                    xz = v_t[:, [0, 2]]
                    # Project onto principal axis of wall segment in XZ for tight oriented collision rect
                    c_xz = xz.mean(axis=0)
                    rel_xz = xz - c_xz
                    cov = rel_xz.T @ rel_xz
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    # Major axis is eigvecs[:, 1], normal is eigvecs[:, 0]
                    u_ax = eigvecs[:, 1]
                    v_ax = eigvecs[:, 0]
                    proj_u = rel_xz @ u_ax
                    proj_v = rel_xz @ v_ax
                    u0, u1 = float(proj_u.min()), float(proj_u.max())
                    v0, v1 = float(proj_v.min()), float(proj_v.max())
                    corners = [
                        (c_xz + u_ax * u0 + v_ax * v0).tolist(),
                        (c_xz + u_ax * u1 + v_ax * v0).tolist(),
                        (c_xz + u_ax * u1 + v_ax * v1).tolist(),
                        (c_xz + u_ax * u0 + v_ax * v1).tolist(),
                    ]
                    collision_walls.append(
                        {
                            "object_id": part.object_id,
                            "part_id": part.part_id,
                            "center_xz": [round(float(c_xz[0]), 4), round(float(c_xz[1]), 4)],
                            "u_axis": [round(float(u_ax[0]), 5), round(float(u_ax[1]), 5)],
                            "v_axis": [round(float(v_ax[0]), 5), round(float(v_ax[1]), 5)],
                            "u_range": [round(u0, 4), round(u1, 4)],
                            "v_range": [round(v0, 4), round(v1, 4)],
                            "corners_xz": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in corners],
                            "y_min": round(y_min, 4),
                            "y_max": round(y_max, 4),
                        }
                    )
        else:
            ent_parts_grouped.setdefault(part.object_id, []).append(part)

    # Extract walkable room floor polygons from world_program if present
    wp = mundo_scene.get("world_program") or {}
    for room in wp.get("rooms", []) or []:
        outer = room.get("outer") or []
        if len(outer) >= 3:
            pts_m = np.array([[float(p[0]), float(p[1]), float(room.get("floor", 0.0))] for p in outer], dtype=np.float64)
            pts_t = mundo_to_three_points(pts_m, floor_y=floor_y)
            floor_polygons_xz.append([[round(float(p[0]), 4), round(float(p[2]), 4)] for p in pts_t])

    if bg_verts:
        all_bg_v = np.concatenate(bg_verts, axis=0).astype(np.float32)
        all_bg_f = np.concatenate(bg_faces, axis=0).astype(np.uint32)
        all_bg_c = np.concatenate(bg_cols, axis=0).astype(np.uint8)
        bg_mesh: MeshData | None = MeshData(
            vertices=all_bg_v,
            faces=all_bg_f,
            colors=all_bg_c,
            normals=compute_vertex_normals(all_bg_v, all_bg_f),
            parts_meta=bg_parts_meta,
        )
        bounds_min = [round(float(v), 4) for v in all_bg_v.min(axis=0)]
        bounds_max = [round(float(v), 4) for v in all_bg_v.max(axis=0)]
    else:
        bg_mesh = None
        bounds_min = [-3.0, float(floor_y), -4.5]
        bounds_max = [3.0, float(floor_y) + 2.8, 2.5]

    if bg_edge_segs_m:
        bg_segs_m = np.concatenate(bg_edge_segs_m, axis=0)
        bg_segs_t = mundo_to_three_points(bg_segs_m, floor_y=floor_y)
        bg_edges_b64 = _pack_segments_b64(bg_segs_t)
        bg_num_edges = int(len(bg_segs_t))
    else:
        bg_edges_b64 = ""
        bg_num_edges = 0

    # Compile each non-layout entity into local Three.js coordinates (centered at pose.center, un-yawed by pose.yaw_deg)
    entity_meshes: dict[str, dict[str, Any]] = {}
    for oid, e_parts in ent_parts_grouped.items():
        obj = objects_by_id.get(oid, {})
        cat = str(obj.get("category", "object")).lower()
        label = str(obj.get("label", oid))
        rgb_01 = category_color(cat)
        rgb_u8 = [int(np.clip(round(float(c) * 255.0), 0, 255)) for c in rgb_01]

        if "box" in obj and obj["box"]:
            pose = mundo_box_to_three_pose(obj["box"], floor_y=floor_y)
        else:
            all_v_t = np.concatenate(
                [mundo_to_three_points(p.vertices, floor_y=floor_y) for p in e_parts if len(p.vertices)],
                axis=0,
            )
            lo, hi = all_v_t.min(axis=0), all_v_t.max(axis=0)
            pose = {
                "center": ((lo + hi) * 0.5).tolist(),
                "size": np.maximum(hi - lo, 0.05).tolist(),
                "yaw_deg": 0.0,
            }

        c_t = np.asarray(pose["center"], dtype=np.float64)
        yr = math.radians(-float(pose["yaw_deg"]))
        ca, sa = math.cos(yr), math.sin(yr)
        R_inv_yaw = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)

        ev_list: list[np.ndarray] = []
        ef_list: list[np.ndarray] = []
        ec_list: list[np.ndarray] = []
        ep_meta: list[dict[str, Any]] = []
        eseg_list: list[np.ndarray] = []
        v_off = 0
        f_off = 0
        for p in e_parts:
            if len(p.vertices) == 0 or len(p.faces) == 0:
                continue
            vt_world = mundo_to_three_points(p.vertices, floor_y=floor_y).astype(np.float64)
            vt_local = ((vt_world - c_t[None, :]) @ R_inv_yaw.T).astype(np.float32)
            f_arr = np.asarray(p.faces, dtype=np.uint32)
            col_arr = np.broadcast_to(np.asarray(rgb_u8, dtype=np.uint8)[None, :], (len(vt_local), 3)).copy()
            ev_list.append(vt_local)
            ef_list.append(f_arr + v_off)
            ec_list.append(col_arr)
            ep_meta.append(
                {
                    "name": p.part_id,
                    "shape": "box",
                    "inferred": False,
                    "face_start": int(f_off),
                    "face_end": int(f_off + len(f_arr)),
                }
            )
            v_off += len(vt_local)
            f_off += len(f_arr)
            segs_local = crease_edges(vt_local.astype(np.float64), f_arr)
            if len(segs_local) > 0:
                eseg_list.append(segs_local)

        if not ev_list:
            continue
        lv = np.concatenate(ev_list, axis=0).astype(np.float32)
        lf = np.concatenate(ef_list, axis=0).astype(np.uint32)
        lc = np.concatenate(ec_list, axis=0).astype(np.uint8)
        mesh_data = MeshData(
            vertices=lv,
            faces=lf,
            colors=lc,
            normals=compute_vertex_normals(lv, lf),
            parts_meta=ep_meta,
        )
        if eseg_list:
            esegs = np.concatenate(eseg_list, axis=0)
            e_edges_b64 = _pack_segments_b64(esegs)
            e_num_edges = int(len(esegs))
        else:
            e_edges_b64 = ""
            e_num_edges = 0

        entity_meshes[oid] = {
            "object_id": oid,
            "label": label,
            "category": cat,
            "color": rgb_u8,
            "pose": {
                "center": [round(float(v), 4) for v in pose["center"]],
                "size": [round(float(v), 4) for v in pose["size"]],
                "yaw_deg": round(float(pose["yaw_deg"]), 2),
            },
            "mesh": mesh_data,
            "edges_f32_b64": e_edges_b64,
            "num_edges": e_num_edges,
        }

    return {
        "bg_mesh": bg_mesh,
        "bg_edges_f32_b64": bg_edges_b64,
        "bg_num_edges": bg_num_edges,
        "entity_meshes": entity_meshes,
        "collision_walls": collision_walls,
        "floor_polygons_xz": floor_polygons_xz,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }


def build_viewer_pointcloud(
    rgbs: list[np.ndarray],
    geometry: dict[str, np.ndarray],
    floor_y: float = -1.2,
    max_points: int = DEFAULT_MAX_POINTS,
    depth_step: float = DEFAULT_DEPTH_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Mundo-style depth-step-filtered multi-view RGB point cloud in Three.js Y-up coordinates."""
    n_views = min(len(rgbs), len(geometry["depth"]))
    if n_views == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    indices = np.linspace(0, n_views - 1, min(n_views, 16), dtype=int)
    height, width = geometry["depth"].shape[1:]
    stride = max(1, int(math.ceil(math.sqrt(len(indices) * height * width / max(1000, max_points)))))

    all_xyz_m: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []

    for f in indices:
        rgb = np.asarray(rgbs[f], dtype=np.uint8)
        if rgb.shape[:2] != (height, width):
            from PIL import Image

            rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)
        yy, xx = np.mgrid[stride // 2 : height : stride, stride // 2 : width : stride]
        depth_f = geometry["depth"][f]
        valid_f = geometry["valid"][f].astype(bool)
        z = depth_f[yy, xx]
        good = np.isfinite(z) & (z > 0.05) & (z < 60.0) & valid_f[yy, xx]
        right = depth_f[yy, np.minimum(xx + 1, width - 1)]
        down = depth_f[np.minimum(yy + 1, height - 1), xx]
        good &= np.isfinite(right) & np.isfinite(down)
        good &= (np.abs(right - z) < depth_step * z) & (np.abs(down - z) < depth_step * z)
        if not np.any(good):
            continue
        x_g, y_g, z_g = xx[good], yy[good], z[good]
        K_inv = np.linalg.inv(np.asarray(geometry["K"][f], dtype=np.float64))
        rays = np.c_[x_g, y_g, np.ones(len(x_g), dtype=np.float64)] @ K_inv.T
        pose = np.asarray(geometry["c2w"][f], dtype=np.float64)
        xyz_m = (rays * (z_g / np.maximum(rays[:, 2], 1e-6))[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        all_xyz_m.append(xyz_m)
        all_rgb.append(rgb[y_g, x_g])

    if not all_xyz_m:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    xyz_t = mundo_to_three_points(np.concatenate(all_xyz_m, axis=0), floor_y=floor_y)
    rgb_u8 = np.concatenate(all_rgb, axis=0).astype(np.uint8)
    return xyz_t, rgb_u8


def plan_threejs_camera_rigs(
    mundo_scene: dict[str, Any],
    start_c2w_m: np.ndarray,
    K: np.ndarray,
    floor_y: float = -1.2,
    image_size: tuple[int, int] = (640, 480),
    kinds: tuple[str, ...] = ("dolly_in", "orbit_left", "orbit_right", "truck_left"),
    seconds: float = 2.0,
) -> list[dict[str, Any]]:
    """Plan collision-free C2-smooth camera rigs via Mundo's trajectory planner, returned in Three.js Y-up."""
    from .mundo_vendor.trajectory.plan import plan_path

    pose0 = np.asarray(start_c2w_m, dtype=np.float64)
    p0 = pose0[:3, 3]
    right0 = pose0[:3, 0]
    fwd0 = pose0[:3, 2]
    fwd_xy = np.array([fwd0[0], fwd0[1], 0.0], dtype=np.float64)
    if np.linalg.norm(fwd_xy) < 1e-4:
        fwd_xy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd_xy /= np.linalg.norm(fwd_xy)
    right_xy = np.array([right0[0], right0[1], 0.0], dtype=np.float64)
    if np.linalg.norm(right_xy) < 1e-4:
        right_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right_xy /= np.linalg.norm(right_xy)

    look_pt = p0 + fwd_xy * 2.4
    look_pt[2] = max(0.45, p0[2] - 0.15)
    n_frames = max(12, int(round(seconds * 24)))
    w_im, h_im = image_size
    fx = float(np.asarray(K, dtype=np.float64)[0, 0])
    hfov = float(np.clip(2.0 * math.degrees(math.atan2(w_im * 0.5, max(fx, 1.0))), 30.0, 110.0))

    rigs: list[dict[str, Any]] = []
    for kind in kinds:
        try:
            if kind == "dolly_in":
                p1 = p0 + fwd_xy * 0.9
                kf = [{"c2w": pose0.tolist()}, {"position": p1.tolist(), "look_at": look_pt.tolist()}]
            elif kind == "orbit_left":
                p1 = p0 - right_xy * 0.85 + fwd_xy * 0.35
                kf = [{"c2w": pose0.tolist()}, {"position": p1.tolist(), "look_at": look_pt.tolist()}]
            elif kind == "orbit_right":
                p1 = p0 + right_xy * 0.85 + fwd_xy * 0.35
                kf = [{"c2w": pose0.tolist()}, {"position": p1.tolist(), "look_at": look_pt.tolist()}]
            else:  # truck_left / fallback
                p1 = p0 - right_xy * 0.8
                kf = [{"c2w": pose0.tolist()}, {"position": p1.tolist(), "forward": fwd_xy.tolist()}]

            traj = plan_path(mundo_scene, kf, n_frames, hfov=hfov, clearance=0.22)
            poses_m = traj.get("c2w")
            if poses_m is None or len(poses_m) == 0:
                continue
            idxs = np.linspace(0, len(poses_m) - 1, min(12, len(poses_m)), dtype=int)
            keyframes = [
                mundo_c2w_to_three_camera(np.asarray(poses_m[i]), K=K, image_size=image_size, floor_y=floor_y)
                for i in idxs
            ]
            rigs.append(
                {
                    "rig_id": f"mundo_{kind}",
                    "kind": kind,
                    "frames": int(len(poses_m)),
                    "fps": 24,
                    "collision_free": bool((traj.get("report") or {}).get("ok", True)),
                    "keyframes": keyframes,
                    "start": keyframes[0],
                    "end": keyframes[-1],
                }
            )
        except Exception as exc:
            rigs.append({"rig_id": f"mundo_{kind}", "kind": kind, "error": str(exc)})
    return rigs
