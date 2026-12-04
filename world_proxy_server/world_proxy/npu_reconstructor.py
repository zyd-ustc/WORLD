"""Ascend 910 NPU 3D Reconstruction & Server-Side Compositional Proxy Condition Rasterizer.

Supports both:
- Fast whole-image metric depth lifting (``reconstruct_from_image``)
- Compositional layered reconstruction (``reconstruct_compositional``):
  1. Metric depth on original RGB (Depth-Anything-V2-Metric on Ascend 910 NPU)
  2. Per-entity 3D point cloud extraction with statistical depth-outlier trimming (eliminates halo flyaways)
  3. Background inpainting + scale-aligned background metric depth -> hole-free Layer 0 background
  4. Independent Layer 1..K entities -> pixel-accurate semantic maps & zero-hole O(1) manipulation
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, maximum_filter, sobel

from .proxy_state import WorldProxyState

DEFAULT_MODEL_DIR = "/data/zyd_workspace/models/Depth-Anything-V2-Metric-Indoor-Base-hf"
DEFAULT_HF_REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"


@dataclass
class ReconstructResult:
    xyz: np.ndarray
    rgb: np.ndarray
    confidence: np.ndarray
    depth_map: np.ndarray
    inference_ms: float
    device: str
    backend: str


def _quat_xyzw_to_rotmat(q: list[float] | np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = [float(v) for v in q]
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 1e-12:
        qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float32,
    )


def _encode_jpeg_b64(img_u8: np.ndarray, quality: int = 82) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _depth_to_colormap(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if not np.any(valid):
        return out
    d_valid = depth[valid]
    d_lo = float(np.percentile(d_valid, 2))
    d_hi = max(d_lo + 0.2, float(np.percentile(d_valid, 98)))
    t = np.clip(1.0 - (depth - d_lo) / (d_hi - d_lo), 0.0, 1.0)
    r = np.clip(255.0 * np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0), 0, 255)
    g = np.clip(255.0 * np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0), 0, 255)
    b = np.clip(255.0 * np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0), 0, 255)
    out[..., 0] = np.where(valid, r, 12).astype(np.uint8)
    out[..., 1] = np.where(valid, g, 14).astype(np.uint8)
    out[..., 2] = np.where(valid, b, 20).astype(np.uint8)
    return out


def _backproject_masked(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    fov_deg: float,
    max_points: int,
    edge_grad_thresh: float = 0.22,
    trim_depth_quantiles: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project masked pixels into Three.js camera coords (+X right, +Y up, -Z forward)."""
    h, w = depth.shape
    gx = sobel(depth, axis=1)
    gy = sobel(depth, axis=0)
    rel_grad = np.hypot(gx, gy) / np.maximum(depth, 0.25)
    edge_mask = binary_dilation(rel_grad > edge_grad_thresh, iterations=1)

    valid = mask & (~edge_mask) & np.isfinite(depth) & (depth > 0.25) & (depth < 22.0)
    if trim_depth_quantiles is not None and int(np.sum(valid)) > 80:
        d_sel = depth[valid]
        lo = float(np.percentile(d_sel, trim_depth_quantiles[0]))
        hi = float(np.percentile(d_sel, trim_depth_quantiles[1]))
        valid = valid & (depth >= lo) & (depth <= hi)

    if not np.any(valid):
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
        )

    fx = fy = (w * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = w * 0.5, h * 0.5
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)

    d_v = depth[valid]
    pts = np.stack(
        [((uu[valid] - cx) / fx) * d_v, -((vv[valid] - cy) / fy) * d_v, -d_v],
        axis=-1,
    ).astype(np.float32)
    cols = rgb[valid]
    rel_v = rel_grad[valid]

    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
        pts = pts[idx]
        cols = cols[idx]
        rel_v = rel_v[idx]

    conf = np.clip(1.0 - rel_v * 2.0, 0.2, 1.0).astype(np.float32)
    return pts, cols, conf


class Npu3DReconstructor:
    """Ascend 910 NPU Metric Depth -> 3D Point Cloud Reconstructor."""

    def __init__(
        self,
        model_path: str | None = None,
        device_str: str | None = None,
    ) -> None:
        self.model_path = model_path or os.environ.get("PROXY_DEPTH_MODEL") or DEFAULT_MODEL_DIR
        self.requested_device = device_str or os.environ.get("PROXY_NPU_DEVICE") or "auto"
        self.device: str = "cpu"
        self.backend_name: str = "uninitialized"
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._load_error: str | None = None

    def load(self) -> dict[str, Any]:
        if self._model is not None:
            return self.status()
        try:
            import torch  # type: ignore[import-not-found]

            self._torch = torch
            if self.requested_device != "cpu":
                try:
                    import torch_npu  # noqa: F401  # type: ignore[import-not-found]

                    if torch.npu.is_available():
                        if self.requested_device.startswith("npu:"):
                            self.device = self.requested_device
                        else:
                            best_idx, best_free = 0, -1
                            for idx in range(torch.npu.device_count()):
                                free_b, _ = torch.npu.mem_get_info(idx)
                                if free_b > best_free:
                                    best_free, best_idx = free_b, idx
                            self.device = f"npu:{best_idx}"
                    elif torch.cuda.is_available():
                        self.device = "cuda:0"
                except Exception:
                    self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

            from transformers import (  # type: ignore[import-not-found]
                AutoImageProcessor,
                AutoModelForDepthEstimation,
            )

            source = self.model_path if Path(self.model_path).exists() else DEFAULT_HF_REPO
            self._processor = AutoImageProcessor.from_pretrained(source)
            self._model = AutoModelForDepthEstimation.from_pretrained(source)
            self._model.eval()
            self._model.to(self.device)
            self.backend_name = f"Depth-Anything-V2-Metric ({Path(source).name})"
            self._load_error = None
        except Exception as exc:
            self._model = None
            self._processor = None
            self.backend_name = "heuristic-fallback"
            self._load_error = str(exc)

        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._model is not None,
            "device": self.device,
            "backend": self.backend_name,
            "model_path": self.model_path,
            "load_error": self._load_error,
        }

    def predict_metric_depth(self, image: Image.Image) -> tuple[np.ndarray, float]:
        if self._model is None:
            self.load()
        rgb_img = image.convert("RGB")
        w, h = rgb_img.size
        t0 = time.perf_counter()

        if self._model is not None and self._processor is not None and self._torch is not None:
            torch = self._torch
            if self.device.startswith("npu"):
                torch.npu.set_device(self.device)
            inputs = self._processor(images=rgb_img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                pred = outputs.predicted_depth
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                if self.device.startswith("npu"):
                    torch.npu.synchronize()
                depth = pred.detach().float().cpu().numpy()
            depth = np.clip(depth, 0.25, 25.0).astype(np.float32)
            return depth, round((time.perf_counter() - t0) * 1000.0, 1)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yn = yy / max(1, h - 1)
        xn = (xx / max(1, w - 1)) - 0.5
        depth = 1.5 + 3.5 * (1.0 - 0.65 * yn) + 0.8 * (xn * xn)
        return depth.astype(np.float32), round((time.perf_counter() - t0) * 1000.0, 1)

    def _prepare_working_image(self, image: Image.Image, max_side: int = 640) -> Image.Image:
        rgb_img = image.convert("RGB")
        w0, h0 = rgb_img.size
        if max(w0, h0) > max_side:
            scale = max_side / max(w0, h0)
            rgb_img = rgb_img.resize(
                (max(16, int(round(w0 * scale))), max(16, int(round(h0 * scale)))),
                Image.Resampling.LANCZOS,
            )
        return rgb_img

    def reconstruct_from_image(
        self,
        image: Image.Image,
        fov_deg: float = 60.0,
        max_points: int = 65_000,
        camera_pos: list[float] | None = None,
        camera_quat_xyzw: list[float] | None = None,
        edge_grad_thresh: float = 0.22,
    ) -> ReconstructResult:
        rgb_img = self._prepare_working_image(image)
        depth, inf_ms = self.predict_metric_depth(rgb_img)
        rgb = np.asarray(rgb_img, dtype=np.uint8)
        h, w = depth.shape
        pts_cam, rgb_v, conf = _backproject_masked(
            rgb, depth, np.ones((h, w), dtype=bool), fov_deg, max_points, edge_grad_thresh
        )
        if camera_pos is not None or camera_quat_xyzw is not None:
            r_c2w = _quat_xyzw_to_rotmat(camera_quat_xyzw or [0.0, 0.0, 0.0, 1.0])
            t_c2w = np.asarray(camera_pos or [0.0, 0.0, 0.0], dtype=np.float32)
            pts_world = (pts_cam @ r_c2w.T) + t_c2w[None, :]
        else:
            pts_world = pts_cam

        return ReconstructResult(
            xyz=pts_world,
            rgb=rgb_v,
            confidence=conf,
            depth_map=depth,
            inference_ms=inf_ms,
            device=self.device,
            backend=self.backend_name,
        )

    def fuse_new_view(
        self,
        proxy: WorldProxyState,
        image: Image.Image,
        camera_pos: list[float],
        camera_quat_xyzw: list[float],
        fov_deg: float = 60.0,
        max_new_points: int = 25_000,
    ) -> dict[str, Any]:
        cond = rasterize_proxy_conditions(
            proxy,
            camera_pos=camera_pos,
            camera_quat_xyzw=camera_quat_xyzw,
            fov_deg=fov_deg,
            width=320,
            height=180,
            encode_images=False,
        )
        known_mask = cond["known_mask_arr"]
        proxy_depth = cond["depth_arr"]

        rgb_img = image.convert("RGB").resize((320, 180), Image.Resampling.LANCZOS)
        pred_depth, inf_ms = self.predict_metric_depth(rgb_img)

        overlap = (known_mask > 0) & (proxy_depth > 0.25) & (pred_depth > 0.25)
        scale_factor = 1.0
        if int(np.sum(overlap)) >= 120:
            ratios = proxy_depth[overlap] / pred_depth[overlap]
            scale_factor = float(np.clip(np.median(ratios), 0.35, 3.0))
            pred_depth = pred_depth * scale_factor

        unknown = (known_mask == 0) & (pred_depth > 0.25) & (pred_depth < 22.0)
        if not np.any(unknown):
            return {
                "fused_points": 0,
                "scale_factor": round(scale_factor, 4),
                "inference_ms": inf_ms,
                "overlap_pixels": int(np.sum(overlap)),
            }

        h, w = pred_depth.shape
        fx = fy = (w * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
        cx, cy = w * 0.5, h * 0.5
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)

        d_u = pred_depth[unknown]
        pts_cam = np.stack(
            [((uu[unknown] - cx) / fx) * d_u, -((vv[unknown] - cy) / fy) * d_u, -d_u],
            axis=-1,
        ).astype(np.float32)
        rgb_u = np.asarray(rgb_img, dtype=np.uint8)[unknown]

        if len(pts_cam) > max_new_points:
            idx = np.linspace(0, len(pts_cam) - 1, max_new_points, dtype=np.int64)
            pts_cam = pts_cam[idx]
            rgb_u = rgb_u[idx]

        r_c2w = _quat_xyzw_to_rotmat(camera_quat_xyzw)
        t_c2w = np.asarray(camera_pos, dtype=np.float32)
        pts_world = (pts_cam @ r_c2w.T) + t_c2w[None, :]
        added = proxy.append_points(pts_world, rgb_u)
        return {
            "fused_points": added,
            "scale_factor": round(scale_factor, 4),
            "inference_ms": inf_ms,
            "overlap_pixels": int(np.sum(overlap)),
            "total_points": int(len(proxy.xyz)),
        }


def _collect_all_render_points(proxy: WorldProxyState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble Layer 0 background + Layer 1..K independent entities (real segmented points or box placeholders)."""
    xyz_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    sem_parts: list[np.ndarray] = []

    if len(proxy.xyz) > 0:
        xyz_parts.append(proxy.xyz)
        rgb_parts.append(proxy.rgb)
        sem_parts.append(np.zeros((len(proxy.xyz),), dtype=np.int32))

    # Unit box surface sample for spawned placeholder entities that don't yet have segmented points
    grid = np.linspace(-0.5, 0.5, 11, dtype=np.float32)
    g1, g2 = np.meshgrid(grid, grid)
    g1, g2 = g1.ravel(), g2.ravel()
    hp, hn = np.full_like(g1, 0.5), np.full_like(g1, -0.5)
    unit_faces = np.concatenate(
        [
            np.stack([g1, g2, hp], axis=-1),
            np.stack([g1, g2, hn], axis=-1),
            np.stack([hp, g1, g2], axis=-1),
            np.stack([hn, g1, g2], axis=-1),
            np.stack([g1, hp, g2], axis=-1),
            np.stack([g1, hn, g2], axis=-1),
        ],
        axis=0,
    )

    for ent in proxy.entities.values():
        if not ent.visible:
            continue
        if len(ent.local_xyz) > 0:
            w_xyz, w_rgb = ent.world_points()
            xyz_parts.append(w_xyz)
            rgb_parts.append(w_rgb)
            sem_parts.append(np.full((len(w_xyz),), ent.semantic_id, dtype=np.int32))
        else:
            pts = unit_faces * np.asarray(ent.size, dtype=np.float32)[None, :]
            if abs(ent.yaw_deg) > 1e-4:
                rad = math.radians(ent.yaw_deg)
                ca, sa = math.cos(rad), math.sin(rad)
                pts = np.stack([pts[:, 0] * ca + pts[:, 2] * sa, pts[:, 1], -pts[:, 0] * sa + pts[:, 2] * ca], axis=-1)
            pts = pts + np.asarray(ent.center, dtype=np.float32)[None, :]
            col = np.broadcast_to(np.asarray(ent.color, dtype=np.uint8)[None, :], pts.shape).copy()
            xyz_parts.append(pts)
            rgb_parts.append(col)
            sem_parts.append(np.full((len(pts),), ent.semantic_id, dtype=np.int32))

    if not xyz_parts:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.int32),
        )
    return (
        np.concatenate(xyz_parts, axis=0),
        np.concatenate(rgb_parts, axis=0),
        np.concatenate(sem_parts, axis=0),
    )


def _clip_tri_near(p: np.ndarray, near: float = 0.15) -> list[np.ndarray]:
    """Clip a 3D triangle (3, 3) in camera space against z <= -near (front of camera)."""
    d = -p[:, 2]
    inside = d >= near
    n_in = int(np.sum(inside))
    if n_in == 3:
        return [p]
    if n_in == 0:
        return []
    # Sutherland-Hodgman single-plane clip
    poly: list[np.ndarray] = []
    for i in range(3):
        a, b = p[i], p[(i + 1) % 3]
        da, db = float(-a[2] - near), float(-b[2] - near)
        if da >= 0:
            poly.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db + 1e-12)
            poly.append(a + t * (b - a))
    if len(poly) == 3:
        return [np.stack(poly, axis=0)]
    if len(poly) == 4:
        return [np.stack([poly[0], poly[1], poly[2]], axis=0), np.stack([poly[0], poly[2], poly[3]], axis=0)]
    return []


def rasterize_world(proxy, r_c2w, t_c2w, fov_deg, width, height):
    """One visibility pass for RGB, metric depth and lossless instance IDs (-1 unseen, 0 shell)."""
    rgb = np.full((height, width, 3), 14, np.uint8)
    ids = np.full((height, width), -1, np.int32)
    depth = np.full((height, width), np.inf, np.float32)
    focal = width * .5 / math.tan(math.radians(fov_deg) * .5)
    meshes = []
    if proxy.bg_mesh is not None:
        meshes.append((0, proxy.bg_mesh, proxy.bg_mesh.vertices))
    for ent in proxy.entities.values():
        if ent.visible and ent.mesh is not None:
            meshes.append((ent.semantic_id, ent.mesh, ent._transform_points(ent.mesh.vertices)))
    light = np.array([.45, .78, .42])
    light /= np.linalg.norm(light)
    for instance, mesh, vertices in meshes:
        triangles = ((vertices-t_c2w) @ r_c2w)[mesh.faces]
        world = vertices[mesh.faces]
        normals = np.cross(world[:, 1]-world[:, 0], world[:, 2]-world[:, 0])
        shade = .58 + .42*np.abs(normals @ light)/np.maximum(np.linalg.norm(normals, axis=1), 1e-8)
        colors = (mesh.colors[mesh.faces[:, 0]] * shade[:, None]).clip(0, 255).astype(np.uint8)
        for index in np.flatnonzero(np.any(triangles[:, :, 2] < -.15, axis=1)):
            tri = triangles[index]
            clipped = [tri] if tri[:, 2].max() < -.15 else _clip_tri_near(tri, near=.15)
            for face in clipped:
                inv = -1 / face[:, 2]
                x = width * .5 + focal * face[:, 0] * inv
                y = height * .5 - focal * face[:, 1] * inv
                left, right = max(0, math.floor(x.min())), min(width, math.ceil(x.max()))
                top, bottom = max(0, math.floor(y.min())), min(height, math.ceil(y.max()))
                if left >= right or top >= bottom:
                    continue
                den = (y[1]-y[2])*(x[0]-x[2]) + (x[2]-x[1])*(y[0]-y[2])
                if abs(den) < 1e-8:
                    continue
                yy, xx = np.ogrid[top:bottom, left:right]
                dx, dy = xx+.5-x[2], yy+.5-y[2]
                a = ((y[1]-y[2])*dx + (x[2]-x[1])*dy) / den
                b = ((y[2]-y[0])*dx + (x[0]-x[2])*dy) / den
                c = 1-a-b
                z = 1 / np.maximum(a*inv[0] + b*inv[1] + c*inv[2], 1e-9)
                roi = np.s_[top:bottom, left:right]
                update = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6) & (z < depth[roi])
                depth[roi][update] = z[update]
                rgb[roi][update] = colors[index]
                ids[roi][update] = instance
    depth[ids < 0] = 0
    return rgb, ids, depth


def _rasterize_meshes_solid(proxy, r_c2w, t_c2w, fov_deg, width, height):
    if proxy.bg_mesh is None and not any(e.visible and e.mesh is not None for e in proxy.entities.values()):
        return None
    rgb, ids, depth = rasterize_world(proxy, r_c2w, t_c2w, fov_deg, width, height)
    semantic = np.full_like(rgb, 16)
    semantic[ids == 0] = (64, 74, 92)
    for ent in proxy.entities.values():
        semantic[ids == ent.semantic_id] = ent.color
    return rgb, semantic, depth, (ids >= 0).astype(np.uint8) * 255


def _euler_yxz_to_quat_xyzw(yaw_deg: float, pitch_deg: float) -> list[float]:
    """Convert yaw (around +Y) and pitch (around +X) degrees into Three.js [x, y, z, w] quaternion."""
    hy = math.radians(yaw_deg) * 0.5
    hp = math.radians(pitch_deg) * 0.5
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    # q = q_y * q_x
    return [
        cy * sp,
        sy * cp,
        -sy * sp,
        cy * cp,
    ]


def render_audit_contact_sheet(
    proxy: WorldProxyState,
    tile_w: int = 320,
    tile_h: int = 180,
) -> tuple[Image.Image, str]:
    """Render AnyScene CRAFT.md-style 2x2 diagnostic Contact Sheet for Independent Visual Critic.

    Tiles:
      Top-Left     : 0° Original Camera View (align check vs source photo)
      Top-Right    : 180° Rear Out-of-View Room (check door/rear furniture)
      Bottom-Left  : 30cm Low-Angle Grounding View (CRAFT.md #4: exposes floating furniture immediately!)
      Bottom-Right : Top-Down Dollhouse Plan (ceiling hidden: exposes collisions, wall clips & clearances)
    """
    from PIL import ImageDraw

    rs = proxy.room_shell_spec or {}
    bmin = rs.get("bounds_min") or [-3.0, proxy.floor_y, -4.5]
    bmax = rs.get("bounds_max") or [3.0, proxy.floor_y + 3.0, 2.8]
    fy = float(bmin[1])
    cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    cz = 0.5 * (float(bmin[2]) + float(bmax[2]))
    room_span = max(float(bmax[0]) - float(bmin[0]), float(bmax[2]) - float(bmin[2]), 4.0)

    def _render_rgb(pos: list[float], quat: list[float], fov: float = 65.0, hide_ceiling: bool = False) -> np.ndarray:
        from copy import copy
        view = copy(proxy)
        saved_bg = view.bg_mesh
        if hide_ceiling and saved_bg is not None and len(saved_bg.faces) > 0:
            # Filter out indoor ceiling OR outdoor sky-canopy triangles for clear top-down Dollhouse plan!
            v = saved_bg.vertices
            f = saved_bg.faces
            tri_y = v[f, 1].mean(axis=1)
            env_type = str(rs.get("environment_type") or "indoor_room").lower()
            y_cut = (fy + 9.2) if env_type.startswith("outdoor") else (float(bmax[1]) - 0.18)
            keep = tri_y < y_cut
            from .mesh_builder import MeshData

            view.bg_mesh = MeshData(
                vertices=v,
                faces=f[keep],
                colors=saved_bg.colors,
                normals=saved_bg.normals,
            )
        solid = _rasterize_meshes_solid(view, _quat_xyzw_to_rotmat(quat), np.asarray(pos, dtype=np.float32), fov, tile_w, tile_h)
        if solid is not None:
            return solid[0]
        return np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)

    # 1. Latest observation camera view (0° for initial photo, or registered yaw/pos for multi-angle supplement!)
    obs_frames = getattr(proxy, "observation_frames", None) or []
    latest_obs = obs_frames[-1] if obs_frames else {}
    obs_pos = list(latest_obs.get("cam_pos") or [0.0, 0.0, 0.0])
    obs_yaw = float(latest_obs.get("cam_yaw_deg", 0.0) or 0.0)
    src_pitch = float(latest_obs.get("pitch_deg", getattr(proxy, "camera_pitch_deg", 0.0)) or 0.0)
    t00 = _render_rgb(obs_pos, _euler_yxz_to_quat_xyzw(obs_yaw, src_pitch), fov=proxy.fov_deg)
    # 2. Opposite 180° room view
    t01 = _render_rgb(obs_pos, _euler_yxz_to_quat_xyzw(obs_yaw + 180.0, -4.0), fov=68.0)
    # 3. 30cm Low-angle grounding camera (CRAFT.md #4): pick the clearest side-front corner looking across floor!
    cand_corners = [
        (float(bmin[0]) + 0.45, fy + 0.30, float(bmax[2]) - 0.55),
        (float(bmax[0]) - 0.45, fy + 0.30, float(bmax[2]) - 0.55),
        (float(bmin[0]) + 0.45, fy + 0.30, 0.35),
        (float(bmax[0]) - 0.45, fy + 0.30, 0.35),
    ]
    ent_centers = [e.center for e in proxy.entities.values() if e.visible]
    best_low = cand_corners[0]
    best_clear = -1.0
    for cc in cand_corners:
        if not ent_centers:
            best_low = cc
            break
        min_d = min(math.hypot(cc[0] - float(ec[0]), cc[2] - float(ec[2])) for ec in ent_centers)
        if min_d > best_clear:
            best_clear = min_d
            best_low = cc
    dx_low = cx - best_low[0]
    dz_low = (float(bmin[2]) + 1.4) - best_low[2]
    low_yaw = math.degrees(math.atan2(-dx_low, -dz_low))
    t10 = _render_rgb([best_low[0], best_low[1], best_low[2]], _euler_yxz_to_quat_xyzw(low_yaw, 2.0), fov=72.0)
    # 4. Top-down Dollhouse plan view (ceiling stripped!)
    top_y = fy + room_span * 1.08 + 1.2
    t11 = _render_rgb([cx, top_y, cz], _euler_yxz_to_quat_xyzw(0.0, -89.0), fov=68.0, hide_ceiling=True)

    grid = np.zeros((tile_h * 2, tile_w * 2, 3), dtype=np.uint8)
    grid[0:tile_h, 0:tile_w] = t00
    grid[0:tile_h, tile_w : tile_w * 2] = t01
    grid[tile_h : tile_h * 2, 0:tile_w] = t10
    grid[tile_h : tile_h * 2, tile_w : tile_w * 2] = t11

    pil = Image.fromarray(grid)
    draw = ImageDraw.Draw(pil)
    # Draw divider lines & crisp panel labels
    draw.line([(tile_w, 0), (tile_w, tile_h * 2)], fill=(56, 189, 248), width=2)
    draw.line([(0, tile_h), (tile_w * 2, tile_h)], fill=(56, 189, 248), width=2)
    labels = [
        (6, 6, f"1. {obs_yaw:+.0f} deg Current View" if abs(obs_yaw) >= 1.0 else "1. 0 deg Original View"),
        (tile_w + 6, 6, f"2. {(obs_yaw + 180.0) % 360.0:.0f} deg Opposite View"),
        (6, tile_h + 6, "3. 30cm Low-Angle Grounding"),
        (tile_w + 6, tile_h + 6, "4. Dollhouse Top-Down Plan"),
    ]
    for lx, ly, txt in labels:
        draw.rectangle([lx - 2, ly - 2, lx + len(txt) * 6 + 6, ly + 13], fill=(10, 15, 24))
        draw.text((lx + 2, ly), txt, fill=(235, 242, 252))

    return pil, _encode_jpeg_b64(np.asarray(pil), quality=85)


def export_proxy_bundle_for_rig(
    proxy: WorldProxyState,
    rig_spec: dict[str, Any],
    out_dir: str | Path,
    width: int = 640,
    height: int = 360,
) -> dict[str, Any]:
    """Export an EdenLive-5B-ready Proxy Bundle along a verified Multi-Shot camera rig.

    Outputs inside ``out_dir``:
      - ``proxy_rgb.mp4``      : Smooth solid semantic Proxy RGB video (Reference Video Stream for EdenLive-5B)
      - ``proxy_semantic.mp4`` : Per-entity consistent semantic ID video
      - ``first_frame.png``    : Original input photo resized to (width, height) as Target First Frame anchor
      - ``camera.json``        : Camera intrinsics & per-frame extrinsics (pos, yaw, pitch, quat)
      - ``prompt.json``        : Dynamic prompt, environment topology, confidence tiers, and frontiers
    """
    import json

    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    waypoints = rig_spec.get("waypoints") or [
        {"pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "pitch_deg": 0.0},
        {"pos": [0.0, 0.0, 0.0], "yaw_deg": 180.0, "pitch_deg": -2.0},
    ]
    num_frames = max(4, int(rig_spec.get("num_frames", 25)))
    fps = max(4, int(rig_spec.get("fps", 12)))
    fov = float(proxy.fov_deg)

    # Smooth piecewise cosine-eased interpolation across waypoints
    n_seg = max(1, len(waypoints) - 1)
    frame_poses: list[dict[str, Any]] = []
    for fi in range(num_frames):
        u_global = fi / max(1, num_frames - 1)
        seg_f = u_global * n_seg
        seg_idx = min(n_seg - 1, int(math.floor(seg_f)))
        t_local = seg_f - seg_idx
        # Smoothstep easing for natural cinema camera motion
        s = 0.5 - 0.5 * math.cos(math.pi * t_local)
        a = waypoints[seg_idx]
        b = waypoints[min(len(waypoints) - 1, seg_idx + 1)]
        pos = [float(a["pos"][k]) * (1.0 - s) + float(b["pos"][k]) * s for k in range(3)]
        yaw = float(a.get("yaw_deg", 0.0)) * (1.0 - s) + float(b.get("yaw_deg", 0.0)) * s
        pitch = float(a.get("pitch_deg", 0.0)) * (1.0 - s) + float(b.get("pitch_deg", 0.0)) * s
        quat = _euler_yxz_to_quat_xyzw(yaw, pitch)
        frame_poses.append(
            {
                "frame_idx": fi,
                "pos": [round(v, 4) for v in pos],
                "yaw_deg": round(yaw, 2),
                "pitch_deg": round(pitch, 2),
                "quaternion_xyzw": [round(v, 5) for v in quat],
            }
        )

    # Save first_frame.png (original photo resized to bundle resolution as appearance anchor)
    first_frame_path = out_path / "first_frame.png"
    if proxy.source_rgb is not None:
        source = Image.fromarray(proxy.source_rgb).convert("RGB")
        scaled_height = max(1,round(width * source.height / source.width))
        anchor = source.resize((width,scaled_height), Image.Resampling.LANCZOS)
        top = (scaled_height-height)//2
        anchor.crop((0,top,width,top+height)).save(first_frame_path)
    else:
        Image.new("RGB", (width, height), (30, 34, 42)).save(first_frame_path)

    # Rasterize every frame & write MP4 videos via OpenCV (with clean PNG fallback if VideoWriter unavailable)
    rgb_mp4_path = out_path / "proxy_rgb.mp4"
    sem_mp4_path = out_path / "proxy_semantic.mp4"
    known_ratios: list[float] = []
    mp4_written = False

    try:
        import cv2  # type: ignore[import-not-found]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw_rgb = cv2.VideoWriter(str(rgb_mp4_path), fourcc, float(fps), (width, height))
        vw_sem = cv2.VideoWriter(str(sem_mp4_path), fourcc, float(fps), (width, height))
        if vw_rgb.isOpened() and vw_sem.isOpened():
            for fp in frame_poses:
                r_c2w = _quat_xyzw_to_rotmat(fp["quaternion_xyzw"])
                t_c2w = np.asarray(fp["pos"], dtype=np.float32)
                solid = _rasterize_meshes_solid(proxy, r_c2w, t_c2w, fov, width, height)
                if solid is None:
                    rgb_f = np.full((height, width, 3), 20, dtype=np.uint8)
                    sem_f = np.full((height, width, 3), 20, dtype=np.uint8)
                    kr = 0.0
                else:
                    rgb_f, sem_f, _, km = solid
                    kr = float(np.mean(km > 0))
                known_ratios.append(kr)
                vw_rgb.write(rgb_f[..., ::-1])
                vw_sem.write(sem_f[..., ::-1])
            vw_rgb.release()
            vw_sem.release()
            mp4_written = rgb_mp4_path.is_file() and rgb_mp4_path.stat().st_size > 100
    except Exception:
        mp4_written = False

    if not mp4_written:
        # Pure-PIL keyframe fallback when cv2 codec is missing
        kf_dir = out_path / "frames_rgb"
        kf_dir.mkdir(exist_ok=True)
        for fp in frame_poses:
            r_c2w = _quat_xyzw_to_rotmat(fp["quaternion_xyzw"])
            t_c2w = np.asarray(fp["pos"], dtype=np.float32)
            solid = _rasterize_meshes_solid(proxy, r_c2w, t_c2w, fov, width, height)
            rgb_f = solid[0] if solid is not None else np.full((height, width, 3), 20, dtype=np.uint8)
            known_ratios.append(float(np.mean(solid[3] > 0)) if solid is not None else 0.0)
            Image.fromarray(rgb_f).save(kf_dir / f"{fp['frame_idx']:04d}.png")

    rep = proxy.harness_report or {}
    camera_payload = {
        "rig_id": rig_spec.get("rig_id", "custom_rig"),
        "label": rig_spec.get("label", ""),
        "width": width,
        "height": height,
        "fps": fps,
        "fov_deg": fov,
        "num_frames": num_frames,
        "frames": frame_poses,
    }
    (out_path / "camera.json").write_text(json.dumps(camera_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    prompt_payload = {
        "rig_id": rig_spec.get("rig_id", "custom_rig"),
        "environment_type": (proxy.room_shell_spec or {}).get("environment_type", "indoor_room"),
        "dynamic_prompt": rep.get("dynamic_prompt") or proxy.source_prompt,
        "scene_style": rep.get("scene_style", ""),
        "world_narrative": rep.get("world_narrative", ""),
        "frontiers": rep.get("frontiers") or [],
        "entities": [e.to_metadata_dict() for e in proxy.entities.values()],
    }
    (out_path / "prompt.json").write_text(json.dumps(prompt_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "rig_id": rig_spec.get("rig_id", "custom_rig"),
        "out_dir": str(out_path),
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": num_frames,
        "mp4_written": mp4_written,
        "proxy_rgb_mp4": str(rgb_mp4_path) if mp4_written else None,
        "proxy_semantic_mp4": str(sem_mp4_path) if mp4_written else None,
        "first_frame_png": str(first_frame_path),
        "camera_json": str(out_path / "camera.json"),
        "prompt_json": str(out_path / "prompt.json"),
        "mean_known_ratio": round(float(np.mean(known_ratios)) if known_ratios else 0.0, 4),
        "min_known_ratio": round(float(np.min(known_ratios)) if known_ratios else 0.0, 4),
        "export_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def rasterize_proxy_conditions(
    proxy: WorldProxyState,
    camera_pos: list[float],
    camera_quat_xyzw: list[float],
    fov_deg: float = 60.0,
    width: int = 320,
    height: int = 180,
    splat_radius: int = 1,
    encode_images: bool = True,
) -> dict[str, Any]:
    """Emit crisp 4-channel Proxy->Renderer conditions (solid triangle rasterizer with point fallback)."""
    t0 = time.perf_counter()
    r_c2w = _quat_xyzw_to_rotmat(camera_quat_xyzw)
    t_c2w = np.asarray(camera_pos, dtype=np.float32)

    solid = _rasterize_meshes_solid(proxy, r_c2w, t_c2w, fov_deg, width, height)
    if solid is not None:
        rgb_img, sem_img, depth_clean, known_mask = solid
        valid = known_mask > 0
        known_ratio = float(np.mean(valid))
        depth_vis = _depth_to_colormap(depth_clean, valid)
        render_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result: dict[str, Any] = {
            "width": width,
            "height": height,
            "known_ratio": round(known_ratio, 4),
            "render_ms": render_ms,
            "proxy_version": proxy.version,
        }
        if encode_images:
            result["proxy_rgb_b64"] = _encode_jpeg_b64(rgb_img, quality=82)
            result["proxy_depth_b64"] = _encode_jpeg_b64(depth_vis, quality=82)
            result["proxy_semantic_b64"] = _encode_jpeg_b64(sem_img, quality=82)
            result["known_mask_b64"] = _encode_jpeg_b64(known_mask, quality=75)
        else:
            result["depth_arr"] = depth_clean
            result["known_mask_arr"] = known_mask
        return result

    all_xyz, all_rgb, all_sem = _collect_all_render_points(proxy)
    rgb_img = np.full((height, width, 3), 14, dtype=np.uint8)
    sem_img = np.full((height, width, 3), 16, dtype=np.uint8)
    depth_buf = np.full((height, width), np.inf, dtype=np.float32)

    sem_colors: dict[int, np.ndarray] = {0: np.array([58, 68, 84], dtype=np.uint8)}
    for ent in proxy.entities.values():
        sem_colors[ent.semantic_id] = np.asarray(ent.color, dtype=np.uint8)

    if len(all_xyz) > 0:
        p_cam = (all_xyz - t_c2w[None, :]) @ r_c2w
        d = -p_cam[:, 2]
        in_front = d > 0.15
        if np.any(in_front):
            p_cam = p_cam[in_front]
            d = d[in_front]
            c_rgb = all_rgb[in_front]
            c_sem = all_sem[in_front]

            fx = fy = (width * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
            cx, cy = width * 0.5, height * 0.5
            u = (fx * (p_cam[:, 0] / d) + cx).astype(np.int32)
            v = (-fy * (p_cam[:, 1] / d) + cy).astype(np.int32)

            in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            if np.any(in_bounds):
                u, v, d = u[in_bounds], v[in_bounds], d[in_bounds]
                c_rgb, c_sem = c_rgb[in_bounds], c_sem[in_bounds]

                order = np.argsort(d)[::-1]
                u, v, d = u[order], v[order], d[order]
                c_rgb, c_sem = c_rgb[order], c_sem[order]

                sem_rgb_pts = np.empty_like(c_rgb)
                sem_rgb_pts[:] = sem_colors[0]
                for sid, scol in sem_colors.items():
                    if sid == 0:
                        continue
                    m = c_sem == sid
                    if np.any(m):
                        sem_rgb_pts[m] = scol

                if splat_radius > 0:
                    for dy in range(-splat_radius, splat_radius + 1):
                        vv = np.clip(v + dy, 0, height - 1)
                        for dx in range(-splat_radius, splat_radius + 1):
                            uu = np.clip(u + dx, 0, width - 1)
                            depth_buf[vv, uu] = d
                            rgb_img[vv, uu] = c_rgb
                            sem_img[vv, uu] = sem_rgb_pts
                else:
                    depth_buf[v, u] = d
                    rgb_img[v, u] = c_rgb
                    sem_img[v, u] = sem_rgb_pts

    valid = np.isfinite(depth_buf)
    depth_clean = np.where(valid, depth_buf, 0.0).astype(np.float32)
    known_mask = np.where(valid, 255, 0).astype(np.uint8)
    known_mask_vis = maximum_filter(known_mask, size=3)
    known_ratio = float(np.mean(known_mask_vis > 0))
    depth_vis = _depth_to_colormap(depth_clean, valid)
    render_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result: dict[str, Any] = {
        "width": width,
        "height": height,
        "known_ratio": round(known_ratio, 4),
        "render_ms": render_ms,
        "proxy_version": proxy.version,
    }
    if encode_images:
        result["proxy_rgb_b64"] = _encode_jpeg_b64(rgb_img, quality=80)
        result["proxy_depth_b64"] = _encode_jpeg_b64(depth_vis, quality=80)
        result["proxy_semantic_b64"] = _encode_jpeg_b64(sem_img, quality=80)
        result["known_mask_b64"] = _encode_jpeg_b64(known_mask_vis, quality=75)
    else:
        result["depth_arr"] = depth_clean
        result["known_mask_arr"] = known_mask
    return result
