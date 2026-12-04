"""Watertight 3D Mesh Engine: Continuous Background Mesh, Room Shell, Entity Meshes, Yaw Alignment & GLB Export.

Replaces fragile sparse 2.5D point clouds with genuine watertight triangle meshes so novel views
remain solid from 360 degrees and can be exported directly as multi-object `.glb` for Blender.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import math
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import sobel


@dataclass
class MeshData:
    """Compact triangle mesh in right-handed Y-up coordinates (+X right, +Y up, -Z forward)."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray     # (F, 3) uint32
    colors: np.ndarray    # (V, 3) uint8
    normals: np.ndarray | None = None  # (V, 3) float32

    part_face_ends: np.ndarray | None = None
    parts_meta: list[dict[str, Any]] | None = None

    def ensure_normals(self) -> np.ndarray:
        if self.normals is not None and len(self.normals) == len(self.vertices):
            return self.normals
        self.normals = compute_vertex_normals(self.vertices, self.faces)
        return self.normals

    def to_frontend_dict(self) -> dict[str, Any]:
        nrm = self.ensure_normals()
        return {
            "num_vertices": int(len(self.vertices)),
            "num_faces": int(len(self.faces)),
            "vertices_f32_b64": base64.b64encode(
                np.ascontiguousarray(self.vertices, dtype="<f4").tobytes()
            ).decode("ascii"),
            "normals_f32_b64": base64.b64encode(
                np.ascontiguousarray(nrm, dtype="<f4").tobytes()
            ).decode("ascii"),
            "colors_u8_b64": base64.b64encode(
                np.ascontiguousarray(self.colors, dtype=np.uint8).tobytes()
            ).decode("ascii"),
            "faces_u32_b64": base64.b64encode(
                np.ascontiguousarray(self.faces, dtype="<u4").tobytes()
            ).decode("ascii"),
            "parts_meta": list(self.parts_meta) if self.parts_meta else [],
        }


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros_like(vertices, dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(lens, 1e-8)).astype(np.float32)


def build_depth_surface_mesh(
    rgb: np.ndarray,
    depth: np.ndarray,
    fov_deg: float = 60.0,
    grid_w: int = 144,
    grid_h: int = 96,
    max_edge_ratio: float = 0.18,
) -> MeshData:
    """Convert an inpainted background RGB + metric depth map into a smooth continuous triangle mesh.

    Unlike sparse point clouds, a continuous surface mesh has zero inter-point gaps when moving the camera.
    Triangles spanning steep depth cliffs are dropped to prevent rubber-sheet stretching.
    """
    h0, w0 = depth.shape
    img_pil = Image.fromarray(rgb).resize((grid_w, grid_h), Image.Resampling.LANCZOS)
    rgb_s = np.asarray(img_pil, dtype=np.uint8)
    d_pil = Image.fromarray(depth.astype(np.float32), mode="F").resize((grid_w, grid_h), Image.Resampling.BILINEAR)
    d_s = np.clip(np.asarray(d_pil, dtype=np.float32), 0.25, 22.0)

    fx = fy = (grid_w * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = grid_w * 0.5, grid_h * 0.5
    uu, vv = np.meshgrid(np.arange(grid_w, dtype=np.float32) + 0.5, np.arange(grid_h, dtype=np.float32) + 0.5)

    x = ((uu - cx) / fx) * d_s
    y = -((vv - cy) / fy) * d_s
    z = -d_s
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    cols = rgb_s.reshape(-1, 3).astype(np.uint8)

    # Build quad indices -> 2 triangles per cell, dropping cliff triangles
    r_idx, c_idx = np.meshgrid(np.arange(grid_h - 1), np.arange(grid_w - 1), indexing="ij")
    i00 = (r_idx * grid_w + c_idx).ravel()
    i10 = i00 + 1
    i01 = i00 + grid_w
    i11 = i01 + 1

    d_flat = d_s.ravel()

    def _valid_tri(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        da, db, dc = d_flat[a], d_flat[b], d_flat[c]
        dmax = np.maximum(np.maximum(da, db), dc)
        dmin = np.minimum(np.minimum(da, db), dc)
        return (dmax - dmin) / np.maximum(dmin, 0.25) < max_edge_ratio

    # Counter-clockwise winding facing camera (+Z)
    m1 = _valid_tri(i00, i01, i10)
    m2 = _valid_tri(i10, i01, i11)
    t1 = np.stack([i00[m1], i01[m1], i10[m1]], axis=-1)
    t2 = np.stack([i10[m2], i01[m2], i11[m2]], axis=-1)
    faces = np.concatenate([t1, t2], axis=0).astype(np.uint32)
    return MeshData(vertices=verts, faces=faces, colors=cols)


def build_watertight_box_mesh(
    size: list[float],
    color: list[int],
    subdiv: int = 8,
) -> MeshData:
    """Create a watertight subdivided 3D box mesh centered at origin (ideal for projective UV coloring)."""
    sx, sy, sz = [max(0.05, float(v)) for v in size]
    g = np.linspace(-0.5, 0.5, subdiv + 1, dtype=np.float32)
    u, v = np.meshgrid(g, g, indexing="xy")
    u_f, v_f = u.ravel(), v.ravel()
    pos = np.full_like(u_f, 0.5)
    neg = np.full_like(u_f, -0.5)

    # 6 faces with outward-facing CCW winding
    face_specs = [
        np.stack([u_f, v_f, pos], axis=-1),    # +Z (front facing camera)
        np.stack([-u_f, v_f, neg], axis=-1),   # -Z (back)
        np.stack([pos, v_f, -u_f], axis=-1),   # +X (right)
        np.stack([neg, v_f, u_f], axis=-1),    # -X (left)
        np.stack([u_f, pos, -v_f], axis=-1),   # +Y (top)
        np.stack([u_f, neg, v_f], axis=-1),    # -Y (bottom)
    ]

    r_idx, c_idx = np.meshgrid(np.arange(subdiv), np.arange(subdiv), indexing="ij")
    stride = subdiv + 1
    i00 = (r_idx * stride + c_idx).ravel()
    i10 = i00 + 1
    i01 = i00 + stride
    i11 = i01 + 1
    base_tris = np.concatenate(
        [np.stack([i00, i10, i11], axis=-1), np.stack([i00, i11, i01], axis=-1)],
        axis=0,
    ).astype(np.uint32)

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    offset = 0
    for f_verts in face_specs:
        scaled = f_verts * np.array([sx, sy, sz], dtype=np.float32)[None, :]
        all_v.append(scaled)
        all_f.append(base_tris + offset)
        offset += len(scaled)

    verts = np.concatenate(all_v, axis=0).astype(np.float32)
    faces = np.concatenate(all_f, axis=0).astype(np.uint32)
    cols = np.broadcast_to(np.asarray(color, dtype=np.uint8)[None, :], verts.shape).copy()
    return MeshData(vertices=verts, faces=faces, colors=cols)


def bake_projective_vertex_colors(
    local_mesh: MeshData,
    center: list[float],
    yaw_deg: float,
    source_rgb: np.ndarray,
    fov_deg: float = 60.0,
    entity_mask: np.ndarray | None = None,
    fallback_color: list[int] | None = None,
) -> MeshData:
    """Project real source-image RGB onto front-facing mesh vertices, and coherently shade back/sides.

    This guarantees watertight 360-degree meshes match the input photo from the original viewpoint
    AND retain plausible, cohesive albedo when viewed from the side or rear.
    """
    verts = local_mesh.vertices
    faces = local_mesh.faces
    nrm_local = local_mesh.ensure_normals()

    # Transform local vertices & normals to world space (initial camera is at origin looking -Z)
    rad = math.radians(yaw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    wx = verts[:, 0] * ca + verts[:, 2] * sa + center[0]
    wy = verts[:, 1] + center[1]
    wz = -verts[:, 0] * sa + verts[:, 2] * ca + center[2]

    nx = nrm_local[:, 0] * ca + nrm_local[:, 2] * sa
    ny = nrm_local[:, 1]
    nz = -nrm_local[:, 0] * sa + nrm_local[:, 2] * ca

    h, w = source_rgb.shape[:2]
    fx = fy = (w * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = w * 0.5, h * 0.5

    d = -wz
    in_front = d > 0.15
    u = np.where(in_front, fx * (wx / np.maximum(d, 0.15)) + cx, -1.0)
    v = np.where(in_front, -fy * (wy / np.maximum(d, 0.15)) + cy, -1.0)

    # View ray from vertex toward camera at origin is (-wx, -wy, -wz)
    vlen = np.maximum(np.sqrt(wx * wx + wy * wy + wz * wz), 1e-6)
    ndotv = (nx * (-wx) + ny * (-wy) + nz * (-wz)) / vlen

    u_i = np.clip(np.rint(u - 0.5).astype(np.int32), 0, w - 1)
    v_i = np.clip(np.rint(v - 0.5).astype(np.int32), 0, h - 1)

    in_img = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if entity_mask is not None:
        in_mask = entity_mask[v_i, u_i]
    else:
        in_mask = np.ones(len(verts), dtype=bool)

    front_hit = in_img & in_mask & (ndotv > -0.15)
    sampled_rgb = source_rgb[v_i, u_i].astype(np.float32)

    # Compute coherent base albedo for occluded back/bottom faces from front hits
    if np.any(front_hit):
        median_albedo = np.median(sampled_rgb[front_hit], axis=0)
    elif entity_mask is not None and np.any(entity_mask):
        median_albedo = np.median(source_rgb[entity_mask].astype(np.float32), axis=0)
    else:
        median_albedo = np.asarray(fallback_color or [150, 155, 165], dtype=np.float32)

    # For back/side faces, blend symmetric projected pixel (if in image) with median albedo & subtle AO
    back_ao = np.clip(0.76 + 0.16 * ny, 0.62, 0.96)[:, None]
    back_col = np.where(
        (in_img & in_mask)[:, None],
        sampled_rgb * 0.65 + median_albedo[None, :] * 0.35,
        median_albedo[None, :],
    ) * back_ao

    final_cols = np.where(front_hit[:, None], sampled_rgb, back_col)
    return MeshData(
        vertices=verts.astype(np.float32),
        faces=faces.astype(np.uint32),
        colors=np.clip(np.rint(final_cols), 0, 255).astype(np.uint8),
        normals=nrm_local,
    )


def align_generated_mesh_to_entity(
    raw_vertices: np.ndarray,
    raw_faces: np.ndarray,
    target_center: list[float],
    target_size: list[float],
    source_rgb: np.ndarray,
    entity_mask: np.ndarray | None,
    fov_deg: float = 60.0,
    fallback_color: list[int] | None = None,
) -> tuple[MeshData, float]:
    """Scale, center, and yaw-align a generated 360-degree mesh to match the NPU metric cluster & SAM mask.

    Performs a 12-angle Yaw search maximizing 2D silhouette IoU against the SAM mask from the original camera,
    then bakes crisp projective photo colors onto the aligned mesh.
    """
    verts = np.asarray(raw_vertices, dtype=np.float32)
    faces = np.asarray(raw_faces, dtype=np.uint32)

    # Center raw mesh at its bounding-box midpoint and normalize to unit extent
    v_min = verts.min(axis=0)
    v_max = verts.max(axis=0)
    raw_center = 0.5 * (v_min + v_max)
    raw_ext = np.maximum(v_max - v_min, 1e-4)
    verts_norm = verts - raw_center[None, :]

    # Preserve isotropic proportions guided primarily by height & width (depth from single view is noisy)
    t_sx, t_sy, t_sz = [max(0.08, float(x)) for x in target_size]

    best_yaw = 0.0
    best_iou = -1.0
    best_scaled = verts_norm

    h, w = source_rgb.shape[:2]
    fx = fy = (w * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = w * 0.5, h * 0.5

    # Subsample vertices for super-fast 12-angle yaw IoU search
    sample_idx = np.linspace(0, len(verts_norm) - 1, min(len(verts_norm), 1500), dtype=np.int64)
    v_sub = verts_norm[sample_idx]

    yaw_candidates = [k * 30.0 for k in range(12)] if entity_mask is not None else [0.0]
    for yaw in yaw_candidates:
        rad = math.radians(yaw)
        ca, sa = math.cos(rad), math.sin(rad)
        rx = verts_norm[:, 0] * ca + verts_norm[:, 2] * sa
        ry = verts_norm[:, 1]
        rz = -verts_norm[:, 0] * sa + verts_norm[:, 2] * ca
        rot_v = np.stack([rx, ry, rz], axis=-1)

        r_ext = np.maximum(rot_v.max(axis=0) - rot_v.min(axis=0), 1e-4)
        # Uniform scale from geometric mean of X and Y so object never squashes unnaturally
        s_iso = math.sqrt((t_sx / r_ext[0]) * (t_sy / r_ext[1]))
        scaled_v = rot_v * float(s_iso)

        if entity_mask is None:
            best_yaw, best_scaled = yaw, scaled_v
            break

        # Evaluate 2D bounding-box / pixel coverage IoU against SAM mask
        sv = scaled_v[sample_idx] + np.asarray(target_center, dtype=np.float32)[None, :]
        d = np.maximum(-sv[:, 2], 0.15)
        u = np.clip(np.rint(fx * (sv[:, 0] / d) + cx - 0.5).astype(np.int32), 0, w - 1)
        v = np.clip(np.rint(-fy * (sv[:, 1] / d) + cy - 0.5).astype(np.int32), 0, h - 1)
        hits = entity_mask[v, u]
        precision = float(np.mean(hits))
        # Also reward matching aspect ratio of the SAM mask bounding box
        ys, xs = np.nonzero(entity_mask)
        if len(xs) > 0:
            mw = max(1, int(xs.max() - xs.min()))
            mh = max(1, int(ys.max() - ys.min()))
            pw = max(1, int(u.max() - u.min()))
            ph = max(1, int(v.max() - v.min()))
            aspect_score = min(mw / mh, pw / ph) / max(mw / mh, pw / ph)
            score = 0.65 * precision + 0.35 * aspect_score
        else:
            score = precision

        if score > best_iou:
            best_iou = score
            best_yaw = yaw
            best_scaled = scaled_v

    # Snap bottom of scaled mesh cleanly to target entity's bottom Y (zero floating!)
    target_bottom_y = target_center[1] - t_sy * 0.5
    cur_bottom_y = float(best_scaled[:, 1].min()) + target_center[1]
    best_scaled = best_scaled.copy()
    best_scaled[:, 1] += (target_bottom_y - cur_bottom_y)

    mesh = MeshData(
        vertices=best_scaled.astype(np.float32),
        faces=faces,
        colors=np.full((len(best_scaled), 3), 180, dtype=np.uint8),
    )
    colored = bake_projective_vertex_colors(
        mesh,
        center=target_center,
        yaw_deg=0.0,  # yaw already baked into local vertices
        source_rgb=source_rgb,
        fov_deg=fov_deg,
        entity_mask=entity_mask,
        fallback_color=fallback_color,
    )
    return colored, best_yaw


def export_scene_glb_bytes(
    bg_mesh: MeshData | None,
    entity_meshes: list[tuple[str, MeshData, list[float], float, list[float]]],
) -> bytes:
    """Export Layer 0 background mesh + all independent 360-degree entity meshes as a multi-node GLB for Blender."""
    import trimesh  # type: ignore[import-not-found]

    scene = trimesh.Scene()
    if bg_mesh is not None and len(bg_mesh.vertices) > 0 and len(bg_mesh.faces) > 0:
        rgba = np.concatenate(
            [bg_mesh.colors, np.full((len(bg_mesh.colors), 1), 255, dtype=np.uint8)], axis=-1
        )
        tm_bg = trimesh.Trimesh(
            vertices=bg_mesh.vertices,
            faces=bg_mesh.faces,
            vertex_colors=rgba,
            process=False,
        )
        scene.add_geometry(tm_bg, node_name="layer0_background", geom_name="layer0_background")

    for eid, mesh, center, yaw_deg, scale in entity_meshes:
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        pts = mesh.vertices * np.asarray(scale, dtype=np.float32)[None, :]
        if abs(yaw_deg) > 1e-4:
            rad = math.radians(yaw_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            pts = np.stack([pts[:, 0] * ca + pts[:, 2] * sa, pts[:, 1], -pts[:, 0] * sa + pts[:, 2] * ca], axis=-1)
        pts = pts + np.asarray(center, dtype=np.float32)[None, :]
        rgba = np.concatenate(
            [mesh.colors, np.full((len(mesh.colors), 1), 255, dtype=np.uint8)], axis=-1
        )
        tm_ent = trimesh.Trimesh(vertices=pts, faces=mesh.faces, vertex_colors=rgba, process=False)
        scene.add_geometry(tm_ent, node_name=eid, geom_name=eid)

    raw = scene.export(file_type="glb")
    return raw if isinstance(raw, (bytes, bytearray)) else bytes(raw)
