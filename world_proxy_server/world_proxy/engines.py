"""Resident Ascend NPU / CUDA / CPU inference engines for incremental 3D proxy reconstruction.

- ``GeoEngine``: Multi-view / single-view 3D geometry (K, c2w, depth, confidence) + incremental 6-DoF Sim(3) registration (Pi3X).
- ``SegEngine``: Text-prompted open-vocabulary + structural (floor/wall/ceiling) instance segmentation (SAM 3).
- ``BoxEngine``: 3D OBB detection and multi-view fusion (OWLv2 + BoxerNet).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from .core.program.mesh import matrix_quaternion
from .core.reconstruct.proposals.lifting import pack_masks, unpack_masks

STRUCTURE_CATEGORIES = ("floor", "wall", "ceiling")
GEO_PATCH = 14
GEO_MIN_CONF = 0.1
GEO_HEAD_CHUNK = 4
RAW_MIN_MASK_PIXELS = 64


def _default_engine_device() -> str:
    return os.environ.get("PROXY_GEO_DEVICE") or os.environ.get("PROXY_MUNDO_DEVICE") or "npu:3"


def resolve_torch_device(preferred: str | None = None) -> str:
    """Select an available torch device (npu -> cuda -> cpu), importing torch_npu if present."""
    import torch

    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass

    if preferred:
        p = str(preferred).strip().lower()
        if p.startswith("npu"):
            if hasattr(torch, "npu") and torch.npu.is_available():
                return p
        elif p.startswith("cuda"):
            if torch.cuda.is_available():
                return p
        elif p == "cpu":
            return "cpu"

    if hasattr(torch, "npu") and torch.npu.is_available():
        return _default_engine_device()
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _device_type(device: str) -> str:
    return str(device).split(":", 1)[0].lower()


def _rigid_poses(poses: np.ndarray) -> np.ndarray:
    """Project predicted 4x4 camera poses onto exact SO(3) rotations, anchored in frame 0."""
    arr = np.asarray(poses, dtype=np.float64)
    error = float(np.abs(arr[:, :3, :3].transpose(0, 2, 1) @ arr[:, :3, :3] - np.eye(3)).max())
    if error > 0.05:
        raise ValueError(f"Pi3X camera output is substantially non-rigid: {error:.4f}")
    rigid = arr.copy()
    u, _, vt = np.linalg.svd(rigid[:, :3, :3])
    sign = np.linalg.det(u @ vt)
    u[:, :, -1] *= sign[:, None]
    rigid[:, :3, :3] = u @ vt
    return (np.linalg.inv(rigid[0]) @ rigid).astype(np.float32)


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve dst ≈ s * (R @ src) + t for 3D point correspondences (N, 3) -> (s, R, t)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    var_s = float((xc * xc).sum() / max(1, len(src)))
    if var_s < 1e-10:
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s
    cov = (yc.T @ xc) / len(src)
    u, d, vt = np.linalg.svd(cov)
    s_diag = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_diag[-1] = -1.0
    R = u @ np.diag(s_diag) @ vt
    scale = float(np.sum(d * s_diag) / var_s)
    scale = float(np.clip(scale, 0.05, 20.0))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def _resize_rgb_if_needed(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    h, w = target_hw
    if rgb.shape[:2] == (h, w):
        return np.asarray(rgb, dtype=np.uint8)
    return np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)


class GeoEngine:
    """Resident multi-view / single-view 3D geometry and 6-DoF Sim(3) registration engine."""

    def __init__(
        self,
        source_dir: str | None = None,
        checkpoint_path: str | None = None,
        device: str | None = None,
    ) -> None:
        self.source_dir = Path(
            source_dir or os.environ.get("PROXY_PI3_SOURCE", "/data/zyd_workspace/third_party/Pi3")
        )
        self.checkpoint_path = Path(
            checkpoint_path or os.environ.get("PROXY_PI3X_CKPT", "/data/zyd_workspace/models/Pi3X/model.safetensors")
        )
        self.preferred_device = device or _default_engine_device()
        self.device: str = "cpu"
        self._model: Any = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.source_dir.exists() and self.checkpoint_path.exists()

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            import torch
            from safetensors.torch import load_file

            self.device = resolve_torch_device(self.preferred_device)
            src_str = str(self.source_dir.resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
            from pi3.models.pi3x import Pi3X

            if _device_type(self.device) == "cuda" and hasattr(torch.backends, "cuda"):
                torch.backends.cuda.matmul.allow_tf32 = False

            t0 = time.perf_counter()
            model = Pi3X()
            state = load_file(str(self.checkpoint_path.resolve()), device="cpu")
            model.load_state_dict(state, strict=True)
            model.disable_multimodal()
            model = model.eval().requires_grad_(False).to(self.device)
            model._chunked_conv_head = functools.partial(model._chunked_conv_head, chunk_size=GEO_HEAD_CHUNK)
            # Ascend NPU's torch.svd on tiny (N, 3, 3) matrices in CameraHead can corrupt rotations;
            # compute the exact 3x3 SO(3) SVD on CPU float64 (<0.05ms) and return on device.
            if hasattr(model, "camera_head") and hasattr(model.camera_head, "svd_orthogonalize"):
                def _exact_svd_orthogonalize(m: Any) -> Any:
                    dev = m.device
                    mc = m.detach().to("cpu", dtype=torch.float64)
                    if mc.dim() < 3:
                        mc = mc.reshape((-1, 3, 3))
                    mt = torch.transpose(torch.nn.functional.normalize(mc, p=2, dim=-1), -1, -2)
                    u, _, vh = torch.linalg.svd(mt)
                    v = vh.transpose(-2, -1)
                    det = torch.linalg.det(torch.matmul(v, u.transpose(-2, -1)))
                    r = torch.matmul(
                        torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
                        u.transpose(-2, -1),
                    )
                    return r.to(device=dev, dtype=m.dtype)

                model.camera_head.svd_orthogonalize = _exact_svd_orthogonalize
            self._model = model
            dt = time.perf_counter() - t0
            print(f"[GeoEngine] Loaded Pi3X on {self.device} in {dt:.2f}s", flush=True)
            return self._model

    def predict_views(self, images_rgb: list[np.ndarray], max_side: int = 640) -> dict[str, np.ndarray]:
        """Run geometry prediction on 1..N RGB images and return (K, c2w, depth, confidence, valid)."""
        import torch
        import torch.nn.functional as F

        model = self._ensure_loaded()
        from pi3.utils.geometry import recover_intrinsic_from_rays_d

        if not images_rgb:
            raise ValueError("images_rgb must be non-empty")

        h0, w0 = images_rgb[0].shape[:2]
        scale0 = min(1.0, float(max_side) / float(max(h0, w0)))
        tw = max(GEO_PATCH, int(round(w0 * scale0)))
        th = max(GEO_PATCH, int(round(h0 * scale0)))
        stacked = np.stack([_resize_rgb_if_needed(im, (th, tw)) for im in images_rgb], axis=0)

        mh = max(GEO_PATCH, (th // GEO_PATCH) * GEO_PATCH)
        mw = max(GEO_PATCH, (tw // GEO_PATCH) * GEO_PATCH)

        with self._lock:
            pixels = torch.from_numpy(stacked).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 255.0
            pixels = F.interpolate(pixels, (mh, mw), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
            dev_t = _device_type(self.device)
            # Keep float32 on NPU/CPU so Pi3X's internal camera SVD head stays numerically exact;
            # on CUDA use bfloat16 (Pi3X disables cuda autocast internally inside its SVD head).
            with torch.inference_mode():
                if dev_t == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(pixels[None])
                else:
                    pred = model(pixels[None])

                K = recover_intrinsic_from_rays_d(
                    pred["rays"].float(), force_center_principal_point=True
                )[0].cpu().numpy()

                def _upsample(tensor: Any) -> np.ndarray:
                    return (
                        F.interpolate(
                            tensor[0].float().permute(0, 3, 1, 2),
                            (th, tw),
                            mode="bilinear",
                            align_corners=False,
                        )
                        .permute(0, 2, 3, 1)
                        .cpu()
                        .numpy()
                    )

                depth = _upsample(pred["local_points"])[..., 2]
                confidence = _upsample(torch.sigmoid(pred["conf"]))[..., 0]
                poses = pred["camera_poses"][0].float().cpu().numpy()

        resize = np.array(
            [
                [tw / mw, 0.0, (tw / mw - 1.0) * 0.5],
                [0.0, th / mh, (th / mh - 1.0) * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        K_out = (resize @ K).astype(np.float32)
        c2w_out = _rigid_poses(poses)
        valid = np.isfinite(depth) & (depth > 0.05) & (confidence > GEO_MIN_CONF)
        return {
            "K": K_out,
            "c2w": c2w_out,
            "depth": depth.astype(np.float32),
            "confidence": confidence.astype(np.float32),
            "valid": valid.astype(bool),
        }

    def anchor_metric_scale(
        self,
        geometry: dict[str, np.ndarray],
        metric_depth_0: np.ndarray | None,
    ) -> tuple[dict[str, np.ndarray], float]:
        """Anchor Pi3X's unitless scale to a metric depth map (e.g. Depth-Anything-V2-Metric)."""
        if metric_depth_0 is None:
            return geometry, 1.0
        d0 = geometry["depth"][0]
        v0 = geometry["valid"][0].astype(bool)
        h, w = d0.shape
        md = np.asarray(metric_depth_0, dtype=np.float32)
        if md.shape != (h, w):
            md = np.asarray(Image.fromarray(md, mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        good = v0 & np.isfinite(md) & (md > 0.15) & (md < 35.0) & (d0 > 0.05)
        if int(good.sum()) < 200:
            return geometry, 1.0
        ratio = float(np.median(md[good] / d0[good]))
        scale = float(np.clip(ratio, 0.2, 5.0))
        out = {k: v.copy() for k, v in geometry.items()}
        out["depth"] = (out["depth"] * scale).astype(np.float32)
        out["c2w"][:, :3, 3] = (out["c2w"][:, :3, 3] * scale).astype(np.float32)
        return out, scale

    def register_incremental_view(
        self,
        anchor_rgbs: list[np.ndarray],
        locked_geometry: dict[str, np.ndarray],
        new_rgb: np.ndarray,
        max_anchors: int = 4,
    ) -> dict[str, Any]:
        """Register a new single view into an existing locked canonical geometry frame via Pi3X + Sim(3).

        Existing anchor frames NEVER drift; only the new view's (K, c2w, depth, confidence, valid)
        is solved in the existing world coordinate frame.
        """
        n_locked = len(anchor_rgbs)
        if n_locked == 0:
            raise ValueError("register_incremental_view requires at least 1 locked anchor frame")

        if n_locked <= max_anchors:
            anchor_indices = list(range(n_locked))
        else:
            # Always include frame 0 and the latest frame, plus evenly spaced intermediate anchors
            mid = np.linspace(0, n_locked - 1, max_anchors, dtype=int).tolist()
            anchor_indices = sorted(set(mid))

        h_lock, w_lock = locked_geometry["depth"].shape[1:]
        views = [_resize_rgb_if_needed(anchor_rgbs[i], (h_lock, w_lock)) for i in anchor_indices]
        views.append(_resize_rgb_if_needed(new_rgb, (h_lock, w_lock)))

        joint = self.predict_views(views, max_side=max(h_lock, w_lock))
        # Ensure exact resolution match with locked_geometry
        if joint["depth"].shape[1:] != (h_lock, w_lock):
            # Re-scale depth/conf/K if rounding differed by 1px
            jh, jw = joint["depth"].shape[1:]
            sx, sy = w_lock / float(jw), h_lock / float(jh)
            joint["K"][:, 0, :] *= sx
            joint["K"][:, 1, :] *= sy
            joint["depth"] = np.stack(
                [
                    np.asarray(Image.fromarray(d, mode="F").resize((w_lock, h_lock), Image.Resampling.BILINEAR), dtype=np.float32)
                    for d in joint["depth"]
                ],
                axis=0,
            )
            joint["confidence"] = np.stack(
                [
                    np.asarray(Image.fromarray(c, mode="F").resize((w_lock, h_lock), Image.Resampling.BILINEAR), dtype=np.float32)
                    for c in joint["confidence"]
                ],
                axis=0,
            )
            joint["valid"] = np.isfinite(joint["depth"]) & (joint["depth"] > 0.05) & (joint["confidence"] > GEO_MIN_CONF)

        # Solve Sim(3) mapping joint anchor frame(s) -> locked world frame
        a0_idx = anchor_indices[0]
        c2w_lock0 = locked_geometry["c2w"][a0_idx].astype(np.float64)
        c2w_joint0 = joint["c2w"][0].astype(np.float64)

        # Gather 3D point correspondences from anchor frames for robust Sim(3) scale + pose fit
        src_pts_list: list[np.ndarray] = []
        dst_pts_list: list[np.ndarray] = []
        scale_ratios: list[np.ndarray] = []

        yy, xx = np.mgrid[8 : h_lock - 8 : 16, 8 : w_lock - 8 : 16]
        for k_pos, orig_i in enumerate(anchor_indices):
            d_l = locked_geometry["depth"][orig_i][yy, xx]
            v_l = locked_geometry["valid"][orig_i].astype(bool)[yy, xx]
            d_j = joint["depth"][k_pos][yy, xx]
            v_j = joint["valid"][k_pos].astype(bool)[yy, xx]
            ok = v_l & v_j & np.isfinite(d_l) & np.isfinite(d_j) & (d_l > 0.1) & (d_j > 0.1)
            if int(ok.sum()) < 30:
                continue
            scale_ratios.append((d_l[ok] / d_j[ok]).astype(np.float64))
            # Backproject into joint world and locked world
            x_g, y_g = xx[ok], yy[ok]
            rays_j = np.c_[x_g, y_g, np.ones(len(x_g))] @ np.linalg.inv(joint["K"][k_pos].astype(np.float64)).T
            p_j_cam = rays_j * (d_j[ok] / np.maximum(rays_j[:, 2], 1e-6))[:, None]
            T_j = joint["c2w"][k_pos].astype(np.float64)
            src_pts_list.append(p_j_cam @ T_j[:3, :3].T + T_j[:3, 3])

            rays_l = np.c_[x_g, y_g, np.ones(len(x_g))] @ np.linalg.inv(locked_geometry["K"][orig_i].astype(np.float64)).T
            p_l_cam = rays_l * (d_l[ok] / np.maximum(rays_l[:, 2], 1e-6))[:, None]
            T_l = locked_geometry["c2w"][orig_i].astype(np.float64)
            dst_pts_list.append(p_l_cam @ T_l[:3, :3].T + T_l[:3, 3])

        if len(anchor_indices) == 1 or not src_pts_list:
            # Exact single-anchor registration: lock anchor 0 pose directly and match median depth scale
            scale = float(np.median(np.concatenate(scale_ratios))) if scale_ratios else 1.0
            scale = float(np.clip(scale, 0.1, 10.0))
            rel = np.linalg.inv(c2w_joint0) @ joint["c2w"][-1].astype(np.float64)
            rel[:3, 3] *= scale
            c2w_new = c2w_lock0 @ rel
            depth_new = (joint["depth"][-1] * scale).astype(np.float32)
            align_rms = 0.0
        else:
            src_all = np.concatenate(src_pts_list, axis=0)
            dst_all = np.concatenate(dst_pts_list, axis=0)
            scale, R_sim, t_sim = _umeyama_sim3(src_all, dst_all)
            T_joint_new = joint["c2w"][-1].astype(np.float64)
            c2w_new = np.eye(4, dtype=np.float64)
            c2w_new[:3, :3] = R_sim @ T_joint_new[:3, :3]
            c2w_new[:3, 3] = scale * (R_sim @ T_joint_new[:3, 3]) + t_sim
            depth_new = (joint["depth"][-1] * scale).astype(np.float32)
            pred_dst = scale * (src_all @ R_sim.T) + t_sim
            align_rms = float(np.sqrt(np.mean(np.sum((pred_dst - dst_all) ** 2, axis=-1))))

        # Enforce exact SO(3) on c2w_new
        u, _, vt = np.linalg.svd(c2w_new[:3, :3])
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1.0
        c2w_new[:3, :3] = u @ vt

        return {
            "K": joint["K"][-1].astype(np.float32),
            "c2w": c2w_new.astype(np.float32),
            "depth": depth_new,
            "confidence": joint["confidence"][-1].astype(np.float32),
            "valid": (np.isfinite(depth_new) & (depth_new > 0.05) & (joint["confidence"][-1] > GEO_MIN_CONF)).astype(bool),
            "sim3_scale": round(float(scale), 4),
            "align_rms_m": round(float(align_rms), 4),
            "anchors_used": anchor_indices,
        }


def _expand_vision_features(value: Any, n: int) -> Any:
    import torch

    if torch.is_tensor(value):
        return value.expand(n, *value.shape[1:]) if value.shape[0] == 1 else value
    if isinstance(value, tuple):
        return tuple(_expand_vision_features(v, n) for v in value)
    if isinstance(value, list):
        return [_expand_vision_features(v, n) for v in value]
    if hasattr(value, "keys"):
        return type(value)(**{k: _expand_vision_features(value[k], n) for k in value.keys()})
    return value


class SegEngine:
    """Resident SAM 3 text-prompted instance & structural segmentation engine."""

    def __init__(
        self,
        checkpoint_dir: str | None = None,
        device: str | None = None,
        threshold: float = 0.35,
        prompt_chunk: int = 16,
    ) -> None:
        self.checkpoint_dir = Path(
            checkpoint_dir or os.environ.get("PROXY_SAM3_CKPT", "/data/zyd_workspace/models/sam3")
        )
        self.preferred_device = device or _default_engine_device()
        self.threshold = float(threshold)
        self.prompt_chunk = int(prompt_chunk)
        self.device: str = "cpu"
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return (self.checkpoint_dir / "model.safetensors").exists()

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        with self._lock:
            if self._model is not None and self._processor is not None:
                return self._model, self._processor
            from transformers import Sam3Model, Sam3Processor

            self.device = resolve_torch_device(self.preferred_device)
            ckpt = str(self.checkpoint_dir.resolve())
            t0 = time.perf_counter()
            model = Sam3Model.from_pretrained(ckpt, local_files_only=True).eval().to(self.device)
            processor = Sam3Processor.from_pretrained(ckpt, local_files_only=True)
            self._model = model
            self._processor = processor
            dt = time.perf_counter() - t0
            print(f"[SegEngine] Loaded SAM 3 on {self.device} in {dt:.2f}s", flush=True)
            return self._model, self._processor

    def segment_frame(
        self,
        rgb: np.ndarray,
        categories: list[str],
        frame_idx: int = 0,
        threshold: float | None = None,
        target_hw: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Segment all object categories + (floor, wall, ceiling) in one frame, returning packed mask record."""
        import torch

        model, processor = self._ensure_loaded()
        thr = float(self.threshold if threshold is None else threshold)

        img_arr = np.asarray(rgb, dtype=np.uint8)
        if target_hw is not None and img_arr.shape[:2] != target_hw:
            img_arr = _resize_rgb_if_needed(img_arr, target_hw)
        h, w = img_arr.shape[:2]
        pil_im = Image.fromarray(img_arr)

        # Deduplicate object categories and append structural labels
        seen_low: set[str] = set()
        obj_cats: list[str] = []
        for c in categories:
            cs = str(c).strip()
            cl = cs.lower()
            if not cs or cl in STRUCTURE_CATEGORIES or cl in seen_low:
                continue
            seen_low.add(cl)
            obj_cats.append(cs)
        labels = obj_cats + list(STRUCTURE_CATEGORIES)

        frames_out: list[int] = []
        label_ids_out: list[int] = []
        scores_out: list[float] = []
        masks_out: list[np.ndarray] = []

        dev_t = _device_type(self.device)
        with self._lock:
            pixels = processor(images=pil_im, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                if dev_t == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        features = model.get_vision_features(pixels.pixel_values)
                else:
                    features = model.get_vision_features(pixels.pixel_values)

                for start in range(0, len(labels), self.prompt_chunk):
                    chunk = labels[start : start + self.prompt_chunk]
                    text = processor(text=chunk, padding=True, return_tensors="pt").to(self.device)
                    if dev_t == "cuda":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = model(vision_embeds=_expand_vision_features(features, len(chunk)), **text)
                    else:
                        pred = model(vision_embeds=_expand_vision_features(features, len(chunk)), **text)
                    results = processor.post_process_instance_segmentation(
                        pred,
                        threshold=thr,
                        mask_threshold=0.5,
                        target_sizes=[(h, w)] * len(chunk),
                    )
                    for offset, res in enumerate(results):
                        m_tensor = res.get("masks")
                        s_tensor = res.get("scores")
                        if m_tensor is None or len(m_tensor) == 0:
                            continue
                        areas = m_tensor.flatten(1).sum(1)
                        keep = areas >= RAW_MIN_MASK_PIXELS
                        if not bool(keep.any()):
                            continue
                        sc_np = s_tensor[keep].float().cpu().numpy()
                        mk_np = m_tensor[keep].cpu().numpy().astype(bool)
                        for score, mask in zip(sc_np, mk_np):
                            frames_out.append(int(frame_idx))
                            label_ids_out.append(int(start + offset))
                            scores_out.append(float(score))
                            masks_out.append(mask)

        return {
            "frames": np.asarray(frames_out, dtype=np.int32),
            "label_ids": np.asarray(label_ids_out, dtype=np.int32),
            "scores": np.asarray(scores_out, dtype=np.float32),
            "masks": pack_masks(masks_out) if masks_out else np.zeros((0, (h * w + 7) // 8), dtype=np.uint8),
            "shape": np.asarray([h, w], dtype=np.int32),
            "labels": np.asarray(labels),
            "structural": np.asarray([l in STRUCTURE_CATEGORIES for l in labels], dtype=bool),
        }


def filter_mask_records(
    record: dict[str, Any] | None,
    *,
    min_score: float = 0.48,
    min_area_ratio: float = 0.0025,
    min_pixels: int = 256,
    max_per_category: int = 8,
    nms_iou: float = 0.65,
    nms_containment: float = 0.90,
    min_bbox_fill: float = 0.08,
    min_bbox_side: int = 4,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Filter packed object masks by confidence, relative area, geometry sanity, per-category Top-K, and 2D NMS.

    Structural masks (floor, wall, ceiling) bypass object pruning and are always retained (area >= 64px).
    Returns ``(filtered_record, stats)``.
    """
    if record is None or len(record.get("frames", [])) == 0:
        return record, {"input_total": 0, "kept_total": 0, "dropped_score": 0, "dropped_area": 0, "dropped_sliver": 0, "dropped_topk": 0, "dropped_nms": 0}

    h, w = int(record["shape"][0]), int(record["shape"][1])
    min_area = max(int(min_pixels), int(round(h * w * float(min_area_ratio))))
    frames = np.asarray(record["frames"], dtype=np.int32)
    label_ids = np.asarray(record["label_ids"], dtype=np.int32)
    scores = np.asarray(record["scores"], dtype=np.float32)
    structural = np.asarray(record["structural"], dtype=bool)
    unpacked = unpack_masks(record["masks"], (h, w))

    stats = {
        "input_total": int(len(frames)),
        "kept_total": 0,
        "dropped_score": 0,
        "dropped_area": 0,
        "dropped_sliver": 0,
        "dropped_topk": 0,
        "dropped_nms": 0,
    }

    keep_indices: list[int] = []
    # Group candidate object indices by (frame, label_id) for Top-K
    by_frame_cat: dict[tuple[int, int], list[int]] = {}
    areas_cache: dict[int, int] = {}

    for idx in range(len(frames)):
        lid = int(label_ids[idx])
        is_struct = bool(structural[lid]) if lid < len(structural) else False
        mask = unpacked[idx]
        area = int(mask.sum())
        areas_cache[idx] = area
        if is_struct:
            if area >= RAW_MIN_MASK_PIXELS:
                keep_indices.append(idx)
            continue
        if float(scores[idx]) < float(min_score):
            stats["dropped_score"] += 1
            continue
        if area < min_area:
            stats["dropped_area"] += 1
            continue
        ys, xs = np.nonzero(mask)
        bw = int(xs.max() - xs.min()) + 1
        bh = int(ys.max() - ys.min()) + 1
        if bw < min_bbox_side or bh < min_bbox_side or (area / max(bw * bh, 1)) < min_bbox_fill:
            stats["dropped_sliver"] += 1
            continue
        by_frame_cat.setdefault((int(frames[idx]), lid), []).append(idx)

    # Per-(frame, category) Top-K by score
    per_frame_candidates: dict[int, list[int]] = {}
    for (f, _lid), idxs in by_frame_cat.items():
        idxs.sort(key=lambda i: (-float(scores[i]), -areas_cache[i]))
        if max_per_category > 0 and len(idxs) > max_per_category:
            stats["dropped_topk"] += len(idxs) - max_per_category
            idxs = idxs[:max_per_category]
        per_frame_candidates.setdefault(f, []).extend(idxs)

    # Per-frame cross-category 2D mask NMS
    for _f, cand_idxs in per_frame_candidates.items():
        cand_idxs.sort(key=lambda i: (-float(scores[i]), -areas_cache[i]))
        accepted: list[int] = []
        for idx in cand_idxs:
            m_i = unpacked[idx]
            a_i = areas_cache[idx]
            suppressed = False
            for j in accepted:
                inter = int((m_i & unpacked[j]).sum())
                if inter <= 0:
                    continue
                a_j = areas_cache[j]
                iou = inter / max(a_i + a_j - inter, 1)
                contain = inter / max(min(a_i, a_j), 1)
                if iou > nms_iou or contain > nms_containment:
                    suppressed = True
                    break
            if suppressed:
                stats["dropped_nms"] += 1
            else:
                accepted.append(idx)
        keep_indices.extend(accepted)

    keep_indices.sort()
    stats["kept_total"] = len(keep_indices)
    if not keep_indices:
        return (
            {
                "frames": np.zeros((0,), dtype=np.int32),
                "label_ids": np.zeros((0,), dtype=np.int32),
                "scores": np.zeros((0,), dtype=np.float32),
                "masks": np.zeros((0, (h * w + 7) // 8), dtype=np.uint8),
                "shape": np.asarray([h, w], dtype=np.int32),
                "labels": np.asarray(record["labels"]),
                "structural": np.asarray(record["structural"], dtype=bool),
            },
            stats,
        )

    sel = np.asarray(keep_indices, dtype=np.int64)
    return (
        {
            "frames": frames[sel],
            "label_ids": label_ids[sel],
            "scores": scores[sel],
            "masks": record["masks"][sel],
            "shape": np.asarray([h, w], dtype=np.int32),
            "labels": np.asarray(record["labels"]),
            "structural": np.asarray(record["structural"], dtype=bool),
        },
        stats,
    )


def merge_mask_records(existing: dict[str, Any] | None, new_rec: dict[str, Any]) -> dict[str, Any]:
    """Incrementally merge a new frame's packed mask dict into the accumulated world mask store."""
    if existing is None or len(existing.get("labels", [])) == 0:
        return new_rec

    h, w = int(new_rec["shape"][0]), int(new_rec["shape"][1])
    ex_h, ex_w = int(existing["shape"][0]), int(existing["shape"][1])
    if (ex_h, ex_w) != (h, w):
        # Unpack and resize existing masks to match new shape if needed (rare)
        old_u = unpack_masks(existing["masks"], (ex_h, ex_w))
        resized = [
            np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)) > 127
            for m in old_u
        ]
        ex_packed = pack_masks(resized) if resized else np.zeros((0, (h * w + 7) // 8), dtype=np.uint8)
    else:
        ex_packed = existing["masks"]

    merged_labels = [str(x) for x in existing["labels"].tolist()]
    label_to_idx = {lab.lower(): idx for idx, lab in enumerate(merged_labels)}
    remap: dict[int, int] = {}
    for old_i, lab in enumerate(new_rec["labels"].tolist()):
        ls = str(lab)
        kl = ls.lower()
        if kl not in label_to_idx:
            label_to_idx[kl] = len(merged_labels)
            merged_labels.append(ls)
        remap[old_i] = label_to_idx[kl]

    new_lids = np.asarray([remap[int(i)] for i in new_rec["label_ids"].tolist()], dtype=np.int32)
    frames = np.concatenate([existing["frames"], new_rec["frames"]], axis=0).astype(np.int32)
    label_ids = np.concatenate([existing["label_ids"], new_lids], axis=0).astype(np.int32)
    scores = np.concatenate([existing["scores"], new_rec["scores"]], axis=0).astype(np.float32)

    if len(ex_packed) == 0:
        masks = new_rec["masks"]
    elif len(new_rec["masks"]) == 0:
        masks = ex_packed
    else:
        masks = np.concatenate([ex_packed, new_rec["masks"]], axis=0)

    return {
        "frames": frames,
        "label_ids": label_ids,
        "scores": scores,
        "masks": masks,
        "shape": np.asarray([h, w], dtype=np.int32),
        "labels": np.asarray(merged_labels),
        "structural": np.asarray([l.lower() in STRUCTURE_CATEGORIES for l in merged_labels], dtype=bool),
    }


class BoxEngine:
    """Resident OWLv2 + BoxerNet 3D OBB proposal engine (in-process, NPU/CUDA/CPU compatible)."""

    def __init__(
        self,
        source_dir: str | None = None,
        checkpoint_path: str | None = None,
        device: str | None = None,
        min_conf_2d: float = 0.25,
        thresh_3d: float = 0.35,
    ) -> None:
        self.source_dir = Path(
            source_dir or os.environ.get("PROXY_BOXER_SOURCE", "/data/zyd_workspace/third_party/boxer")
        )
        self.checkpoint_path = Path(
            checkpoint_path
            or os.environ.get("PROXY_BOXER_CKPT", "/data/zyd_workspace/models/boxer/boxernet_hw960in2x6d768-c88128f8.ckpt")
        )
        self.preferred_device = device or _default_engine_device()
        self.min_conf_2d = float(min_conf_2d)
        self.thresh_3d = float(thresh_3d)
        self.device: str = "cpu"
        self._detector: Any = None
        self._lifter: Any = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.source_dir.exists() and self.checkpoint_path.exists()

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._detector is not None and self._lifter is not None:
            return self._detector, self._lifter
        with self._lock:
            if self._detector is not None and self._lifter is not None:
                return self._detector, self._lifter
            src_str = str(self.source_dir.resolve())
            if src_str not in sys.path:
                sys.path.insert(0, src_str)
            from utils import demo_utils

            ckpt_dir = str(self.checkpoint_path.parent.resolve())
            demo_utils.CKPT_PATH = ckpt_dir
            from boxernet.boxernet import BoxerNet
            from owl import owl_wrapper

            owl_ckpt = self.checkpoint_path.parent / "owlv2-base-patch16-ensemble.pt"
            if owl_ckpt.is_file():
                owl_wrapper._CKPT_PATH = str(owl_ckpt.resolve())

            resolved = resolve_torch_device(self.preferred_device)
            # Boxer's TorchScript OWLv2 & PoseTW tensor wrappers only recognize CUDA/MPS/CPU;
            # on Ascend NPU hosts, run Boxer cleanly on multi-core CPU (~2-4s) while Pi3X & SAM 3 use npu:3.
            self.device = resolved if _device_type(resolved) == "cuda" else "cpu"
            t0 = time.perf_counter()
            dev_t = _device_type(self.device)
            detector = owl_wrapper.OwlWrapper(
                self.device,
                text_prompts=["object"],
                min_confidence=self.min_conf_2d,
                precision="float32",
                warmup=False,
            )

            lifter = BoxerNet.load_from_checkpoint(str(self.checkpoint_path.resolve()), device=self.device)
            lifter = lifter.to(self.device).eval()
            if hasattr(lifter, "device"):
                lifter.device = self.device
            if hasattr(lifter, "dino") and lifter.dino is not None:
                lifter.dino = lifter.dino.to(self.device).eval()
            self._detector = detector
            self._lifter = lifter
            dt = time.perf_counter() - t0
            print(f"[BoxEngine] Loaded OWLv2 + BoxerNet on {self.device} in {dt:.2f}s", flush=True)
            return self._detector, self._lifter

    def detect_3d_boxes(
        self,
        rgbs: list[np.ndarray],
        geometry: dict[str, np.ndarray],
        categories: list[str],
        thresh_3d: float | None = None,
    ) -> list[dict[str, Any]]:
        """Detect and multi-view fuse 3D OBBs across accumulated views, returning canonical box dicts."""
        import cv2
        import torch

        detector, lifter = self._ensure_loaded()
        from loaders.base_loader import BaseLoader
        from utils.file_io import ObbCsvWriter2
        from utils.fuse_3d_boxes import fuse_obbs_from_csv
        from utils.tw.obb import ObbTW
        from utils.tw.pose import PoseTW
        from utils.tw.tensor_utils import pad_string, string2tensor

        labels = [str(c).strip() for c in categories if str(c).strip() and str(c).strip().lower() not in STRUCTURE_CATEGORIES]
        if not labels or not rgbs:
            return []

        t3d = float(self.thresh_3d if thresh_3d is None else thresh_3d)
        n_views = min(len(rgbs), len(geometry["depth"]))
        h_geo, w_geo = geometry["depth"].shape[1:]
        resize_size = int(getattr(lifter, "img_size", 0) or getattr(lifter, "input_hw", 0) or 0)
        if resize_size <= 0 and hasattr(lifter, "config"):
            cfg = lifter.config
            resize_size = int(cfg.get("img_size", 960) if isinstance(cfg, dict) else getattr(cfg, "img_size", 960))
        if resize_size <= 0:
            resize_size = 960

        class _HelperLoader(BaseLoader):
            camera = "rgb_pinhole"
            device_name = "predicted_RGBD"

            def __init__(self) -> None:
                pass

        helper = _HelperLoader()
        sem_name_to_id: dict[str, int] = {lab: idx for idx, lab in enumerate(labels)}
        sem_id_to_name: dict[int, str] = {idx: lab for idx, lab in enumerate(labels)}
        per_frame_obbs: list[tuple[Any, int]] = []

        with self._lock:
            detector.set_text_prompts(labels)
            dev_t = _device_type(self.device)
            for idx in range(n_views):
                img = _resize_rgb_if_needed(rgbs[idx], (h_geo, w_geo))
                h, w = img.shape[:2]
                K = geometry["K"][idx].astype(np.float32).copy()
                T = geometry["c2w"][idx].astype(np.float32)
                depth = geometry["depth"][idx].astype(np.float32).copy()
                depth[~geometry["valid"][idx].astype(bool) | ~np.isfinite(depth) | (depth <= 0)] = 0.0
                np.random.seed(idx)
                sdp_w = helper.sdp_from_depth(depth, K[0, 0], K[1, 1], K[0, 2], K[1, 2], T[:3, :3], T[:3, 3])
                if resize_size > 0:
                    img_r = cv2.resize(img, (resize_size, resize_size))
                    K[0] *= resize_size / float(w)
                    K[1] *= resize_size / float(h)
                    rw = rh = resize_size
                else:
                    img_r, rw, rh = img, w, h
                cam = helper.pinhole_from_K(rw, rh, K[0, 0], K[1, 1], K[0, 2], K[1, 2], valid_radius=(rw, rh))
                img_t = helper.img_to_tensor(img_r)

                with torch.no_grad():
                    bb2d, scores2d, label_ints, _ = detector.forward(
                        img_t.clone() * 255.0,
                        resize_to_HW=(resize_size, resize_size),
                    )
                    if bb2d.shape[0] == 0:
                        continue
                    labels2d = [labels[int(li)] for li in label_ints]
                    datum = {
                        "img0": img_t.to(self.device),
                        "cam0": cam.float().to(self.device),
                        "T_world_rig0": PoseTW(torch.from_numpy(np.r_[T[:3, :3].ravel(), T[:3, 3]])).to(self.device),
                        "sdp_w": sdp_w.float().to(self.device),
                        "time_ns0": idx * 1_000_000_000,
                        "bb2d0": torch.zeros(0, 4, device=self.device),
                        "bb2d": bb2d.to(self.device),
                        "obbs": ObbTW(torch.zeros(0, 165)).to(self.device),
                    }
                    if dev_t == "cuda" and torch.cuda.is_bf16_supported():
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            outputs = lifter.forward(datum)
                    else:
                        outputs = lifter.forward(datum)

                obb_pr_w = outputs["obbs_pr_w"].cpu()[0].clone()
                if len(obb_pr_w) != len(labels2d) or len(obb_pr_w) == 0:
                    continue
                sem_ids = torch.tensor([sem_name_to_id[lab] for lab in labels2d], dtype=torch.int32)
                obb_pr_w.set_sem_id(sem_ids)
                scores3d = obb_pr_w.prob.squeeze(-1).clone()
                keepers = scores3d >= t3d
                if not bool(keepers.any()):
                    continue
                obb_pr_w = obb_pr_w[keepers].clone()
                scores3d = scores3d[keepers].clone()
                scores2d_cpu = scores2d.cpu()[keepers]
                labels3d = [labels2d[i] for i in range(len(labels2d)) if bool(keepers[i])]
                obb_pr_w.set_prob((scores2d_cpu + scores3d) * 0.5)
                text_data = torch.stack([string2tensor(pad_string(lab, max_len=128)) for lab in labels3d])
                obb_pr_w.set_text(text_data)
                per_frame_obbs.append((obb_pr_w, idx * 1_000_000_000))

        if not per_frame_obbs:
            return []

        objects: list[dict[str, Any]] = []
        if n_views == 1:
            # Single-view direct conversion (avoid unnecessary CSV round-trip)
            obb_all = per_frame_obbs[0][0]
            for i in range(len(obb_all)):
                obb = obb_all[i]
                cat = str(obb.text_string()).strip() or "object"
                objects.append(
                    {
                        "id": f"det_{i:04d}",
                        "translation": obb.bb3_center_world.numpy().astype(float).tolist(),
                        "rotation": [float(x) for x in matrix_quaternion(obb.T_world_object.R.numpy())],
                        "scale": obb.bb3_diagonal.numpy().astype(float).tolist(),
                        "confidence": float(obb.prob.item()),
                        "category": cat,
                        "label": cat,
                        "representation": "box",
                        "orientation_mode": "free",
                        "views": [0],
                        "supporting_views": 1,
                    }
                )
            return objects

        # Multi-view OBB fusion across frames
        min_det = 4 if n_views >= 8 else max(1, n_views // 2)
        with tempfile.TemporaryDirectory(prefix="det_fuse_") as tmpdir:
            csv_path = Path(tmpdir) / "obbs.csv"
            writer = ObbCsvWriter2(str(csv_path))
            for obb_pr_w, t_ns in per_frame_obbs:
                writer.write(obb_pr_w, t_ns, sem_id_to_name=sem_id_to_name)
            if hasattr(writer, "close"):
                writer.close()
            fused = fuse_obbs_from_csv(str(csv_path), min_detections=min_det)
            for i, inst in enumerate(fused):
                obb = inst.obb.cpu()
                cat = str(obb.text_string()).strip() or "object"
                raw_ts = getattr(inst, "timestamps", None) or getattr(inst, "frames", None) or []
                det_views = sorted({int(round(t / 1_000_000_000)) for t in raw_ts if t is not None}) if raw_ts else []
                objects.append(
                    {
                        "id": f"det_{i:04d}",
                        "translation": obb.bb3_center_world.numpy().astype(float).tolist(),
                        "rotation": [float(x) for x in matrix_quaternion(obb.T_world_object.R.numpy())],
                        "scale": obb.bb3_diagonal.numpy().astype(float).tolist(),
                        "confidence": float(obb.prob.item()),
                        "category": cat,
                        "label": cat,
                        "representation": "box",
                        "orientation_mode": "free",
                        "views": det_views,
                        "supporting_views": max(len(det_views), int(min_det)),
                    }
                )
        return objects
