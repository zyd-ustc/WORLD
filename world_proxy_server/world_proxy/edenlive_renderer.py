"""Ascend 910 NPU Native Renderer for EdenLive-5B-Diffusers (Wan2.2-TI2V-5B + DINOv3 Proxy).

Runs VAST-AI/EdenLive-5B-Diffusers directly on Huawei Ascend 910 (`npu:2`) using standard
`diffusers.WanTransformer3DModel` + `AutoencoderKLWan` + `UMT5EncoderModel` + `DINOv3ViTModel`
with PyTorch SDPA (zero CUDA-only FlashAttn4 / Triton / TensorRT dependencies).

Memory strategy for 35-64 GB Ascend 910 HBM:
- `transformer` (5B BF16, ~10 GB) + `vae` (~1.4 GB) + `proxy_encoder` (DINOv3 FP32, ~1.2 GB)
  stay resident on `npu:2` (~13 GB total).
- `text_encoder` (UMT5-XXL BF16, ~11 GB) lives on CPU and swaps onto `npu:2` ONLY during the
  ~0.4s prompt encoding call, keeping >20 GB free HBM for high-resolution video activations!
"""

from __future__ import annotations

import html
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_EDENLIVE_DIR = "/data/zyd_workspace/models/EdenLive-5B-Diffusers"
DEFAULT_NEGATIVE_PROMPT = (
    "Vibrant colors, overexposed, static, blurry details, subtitles, style, artwork, painting, "
    "still, overall grayish, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, deformed, disfigured, cluttered background"
)
DINOV3_IMAGE_MEAN = (0.485, 0.456, 0.406)
DINOV3_IMAGE_STD = (0.229, 0.224, 0.225)


def _clean_prompt_text(text: str) -> str:
    try:
        import ftfy  # type: ignore[import-not-found]

        text = ftfy.fix_text(text)
    except Exception:
        pass
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def _read_video_rgb_frames(video_path: Path) -> list[np.ndarray]:
    """Read RGB uint8 frames from an MP4 file via OpenCV or imageio."""
    frames: list[np.ndarray] = []
    try:
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(video_path))
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr[..., ::-1].copy())
        cap.release()
    except Exception:
        frames = []

    if not frames:
        import imageio.v3 as iio  # type: ignore[import-not-found]

        arr = iio.imread(str(video_path))
        frames = [np.asarray(f, dtype=np.uint8) for f in arr]
    return frames


def _write_video_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 12) -> None:
    """Write uint8 RGB frames to browser-friendly H.264/MP4 (imageio-ffmpeg preferred, cv2 fallback)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio  # type: ignore[import-not-found]

        with imageio.get_writer(
            str(out_path),
            fps=int(fps),
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        ) as writer:
            for f in frames:
                writer.append_data(np.asarray(f, dtype=np.uint8))
        if out_path.is_file() and out_path.stat().st_size > 200:
            return
    except Exception:
        pass

    import cv2  # type: ignore[import-not-found]

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    for f in frames:
        vw.write(np.asarray(f, dtype=np.uint8)[..., ::-1])
    vw.release()


def _resample_frames_to_4k_plus_1(frames: list[np.ndarray], target_frames: int | None = None) -> list[np.ndarray]:
    """Ensure output frame count satisfies EdenLive's N = 4k + 1 requirement."""
    if not frames:
        raise ValueError("Proxy video contains 0 frames")
    if target_frames is None:
        n = len(frames)
        n_valid = max(5, ((n - 1) // 4) * 4 + 1)
    else:
        n_valid = max(5, ((int(target_frames) - 1) // 4) * 4 + 1)
    idx = np.linspace(0, len(frames) - 1, n_valid).round().astype(int)
    return [frames[int(i)] for i in idx]


class EdenLive5BNpuRenderer:
    """Expert B: Generative Video Renderer powered by EdenLive-5B-Diffusers on Ascend 910."""

    def __init__(
        self,
        model_dir: str | None = None,
        device_str: str | None = None,
        text_device_str: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir or os.environ.get("EDENLIVE_MODEL_DIR") or DEFAULT_EDENLIVE_DIR)
        self.requested_device = device_str or os.environ.get("EDENLIVE_NPU_DEVICE") or "npu:2"
        # Place UMT5 (11GB) on npu:1 (34GB free) so it stays resident and encodes prompts in <0.5s!
        self.requested_text_device = text_device_str or os.environ.get("EDENLIVE_TEXT_DEVICE") or "npu:1"
        self.device: str = "cpu"
        self.text_device: str = "cpu"
        self._torch: Any = None
        self._loaded: bool = False
        self._load_error: str | None = None

        self.tokenizer: Any = None
        self.text_encoder: Any = None
        self.vae: Any = None
        self.proxy_encoder: Any = None
        self.proxy_projection: Any = None
        self.transformer: Any = None
        self.scheduler: Any = None
        self.proxy_image_size: tuple[int, int] = (480, 832)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "available": (self.model_dir / "model_index.json").is_file(),
            "device": self.device if self._loaded else self.requested_device,
            "model_dir": str(self.model_dir),
            "load_error": self._load_error,
        }

    def _sync(self) -> None:
        if self._torch is not None and self.device.startswith("npu"):
            self._torch.npu.synchronize()

    def load(self) -> dict[str, Any]:
        if self._loaded:
            return self.status()
        if not (self.model_dir / "model_index.json").is_file():
            self._load_error = f"EdenLive-5B-Diffusers 未找到: {self.model_dir}"
            return self.status()

        t0 = time.perf_counter()
        try:
            import torch  # type: ignore[import-not-found]
            from torch import nn
            from accelerate import init_empty_weights
            from safetensors import safe_open
            from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel  # type: ignore[import-not-found]
            from safetensors.torch import load_file  # type: ignore[import-not-found]
            from transformers import DINOv3ViTModel, T5Tokenizer, UMT5EncoderModel  # type: ignore[import-not-found]

            self._torch = torch
            if self.requested_device.startswith("npu"):
                import torch_npu  # noqa: F401  # type: ignore[import-not-found]

                if torch.npu.is_available():
                    self.device = self.requested_device
                    torch.npu.set_device(self.device)
                    if self.requested_text_device.startswith("npu:"):
                        t_idx = int(self.requested_text_device.split(":")[1])
                        self.text_device = self.requested_text_device if t_idx < torch.npu.device_count() else self.device
                    else:
                        self.text_device = self.device
                else:
                    self.device = "cpu"
                    self.text_device = "cpu"
            elif self.requested_device.startswith("cuda") and torch.cuda.is_available():
                self.device = self.requested_device
                self.text_device = self.requested_device
            else:
                self.device = "cpu"
                self.text_device = "cpu"

            mi = json.loads((self.model_dir / "model_index.json").read_text(encoding="utf-8"))
            self.proxy_image_size = (
                int(mi.get("proxy_image_height", 480)),
                int(mi.get("proxy_image_width", 832)),
            )

            # 1. Tokenizer + UMT5 Text Encoder (resident on npu:1 for <0.5s prompt encoding!)
            logger.info("Loading UMT5 on %s", self.text_device)
            self.tokenizer = T5Tokenizer.from_pretrained(str(self.model_dir / "tokenizer"), local_files_only=True)
            self.text_encoder = UMT5EncoderModel.from_pretrained(
                str(self.model_dir / "text_encoder"),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            ).to(self.text_device).eval()

            # 2. Wan2.2 VAE (BF16 on NPU)
            logger.info("Loading Wan VAE on %s", self.device)
            self.vae = AutoencoderKLWan.from_pretrained(
                str(self.model_dir / "vae"),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            ).to(self.device).eval()

            # 3. Proxy DINOv3 Encoder (STRICTLY FP32 per EdenLive README!) + FP32 proxy_projection
            logger.info("Loading DINOv3 on %s", self.device)
            self.proxy_encoder = DINOv3ViTModel.from_pretrained(
                str(self.model_dir / "proxy_encoder"),
                torch_dtype=torch.float32,
                local_files_only=True,
            ).to(self.device).eval()

            proj_sd = load_file(
                str(self.model_dir / "transformer" / "diffusion_pytorch_model-proxy-projection.safetensors"),
                device="cpu",
            )
            proj_w = proj_sd["proxy_projection.weight"]
            self.proxy_projection = nn.Linear(int(proj_w.shape[1]), int(proj_w.shape[0]), bias=True)
            self.proxy_projection.load_state_dict(
                {"weight": proj_w.float(), "bias": proj_sd["proxy_projection.bias"].float()},
                strict=True,
            )
            self.proxy_projection = self.proxy_projection.to(device=self.device, dtype=torch.float32).eval()

            # 4. Wan2.2-5B Transformer with widened patch_embedding (in_channels = 48 + 1024 = 1072)
            t_dir = self.model_dir / "transformer"
            t_cfg = json.loads((t_dir / "config.json").read_text(encoding="utf-8"))
            in_ch = int(t_cfg["in_channels"]) + int(t_cfg.get("proxy_channels", 1024))
            wan_cfg = {
                k: v
                for k, v in t_cfg.items()
                if k
                not in (
                    "_class_name",
                    "_diffusers_version",
                    "proxy_channels",
                    "proxy_input_channels",
                    "condition_rmsnorm",
                )
            }
            wan_cfg["in_channels"] = in_ch
            logger.info("Constructing Wan transformer without allocating CPU parameters")
            # Keep any generated buffers on CPU so they can still be moved after loading.
            with init_empty_weights(include_buffers=False):
                transformer = WanTransformer3DModel.from_config(wan_cfg)

            idx_json = json.loads((t_dir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
            shard_files = sorted({
                name for key, name in idx_json["weight_map"].items()
                if not key.startswith("proxy_projection.")
            })
            fp32_substrings = ("rope", "time_embedder", "time_proj", "scale_shift_table", "norm1", "norm2", "norm3", "norm_out")
            weights: dict[str, Any] = {}
            for shard_index, shard in enumerate(shard_files, start=1):
                logger.info("Loading transformer checkpoint shard %d/%d to %s", shard_index, len(shard_files), self.device)
                with safe_open(str(t_dir / shard), framework="pt", device="cpu") as source:
                    for key in source.keys():
                        if key.startswith("proxy_projection."):
                            continue
                        tensor = source.get_tensor(key)
                        dtype = tensor.dtype
                        if tensor.is_floating_point():
                            dtype = torch.float32 if any(token in key for token in fp32_substrings) else torch.bfloat16
                        weights[key] = tensor.to(device=self.device, dtype=dtype)
            transformer.load_state_dict(weights, strict=True, assign=True)
            del weights
            # Parameters already reside on the target device. Move remaining buffers.
            self.transformer = transformer.to(device=self.device).eval()

            # 5. Flow UniPC Scheduler
            self.scheduler = UniPCMultistepScheduler.from_pretrained(
                str(self.model_dir / "scheduler"),
                local_files_only=True,
            )
            self._sync()
            self._loaded = True
            self._load_error = None
            print(f"[EdenLive5BNpuRenderer] Loaded on {self.device} in {time.perf_counter() - t0:.1f}s")
        except Exception as exc:
            self._loaded = False
            self._load_error = str(exc)
            raise
        return self.status()

    def _encode_prompts(self, prompts: list[str], max_sequence_length: int = 512) -> Any:
        torch = self._torch
        cleaned = [_clean_prompt_text(p) for p in prompts]
        tok = self.tokenizer(
            cleaned,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        if self.text_device.startswith("npu"):
            torch.npu.set_device(self.text_device)
        with torch.no_grad():
            input_ids = tok.input_ids.to(self.text_device)
            mask = tok.attention_mask.to(self.text_device)
            seq_lens = mask.gt(0).sum(dim=1).long()
            hidden = self.text_encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state
            out = torch.zeros(
                (hidden.shape[0], max_sequence_length, hidden.shape[-1]),
                device=self.text_device,
                dtype=torch.bfloat16,
            )
            for i in range(hidden.shape[0]):
                sl = int(seq_lens[i].item())
                out[i, :sl] = hidden[i, :sl].to(torch.bfloat16)
        if self.device.startswith("npu"):
            torch.npu.set_device(self.device)
        return out.to(self.device)

    def _encode_proxy_dino(self, sampled_frames: list[np.ndarray], target_lat_hw: tuple[int, int]) -> Any:
        """Encode latent-rate proxy RGB frames [T_lat] -> [1, 1024, T_lat, H_lat, W_lat] BF16."""
        torch = self._torch
        import torch.nn.functional as F

        # [T_lat, 3, H, W] float32 in [0, 1]
        arr = np.stack(sampled_frames, axis=0).astype(np.float32) / 255.0
        imgs = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=self.device, dtype=torch.float32)
        ph, pw = self.proxy_image_size
        pixel_values = F.interpolate(imgs, size=(ph, pw), mode="bilinear", align_corners=False)
        mean = pixel_values.new_tensor(DINOV3_IMAGE_MEAN).view(1, 3, 1, 1)
        std = pixel_values.new_tensor(DINOV3_IMAGE_STD).view(1, 3, 1, 1)
        pixel_values = (pixel_values - mean) / std

        patch_sz = int(self.proxy_encoder.config.patch_size)
        n_reg = int(getattr(self.proxy_encoder.config, "num_register_tokens", 4))
        grid_h, grid_w = ph // patch_sz, pw // patch_sz
        patch_start = 1 + n_reg

        # Process in small chunks of 4 frames to keep DINOv3 FP32 peak memory tiny
        feat_chunks = []
        with torch.no_grad():
            for i in range(0, pixel_values.shape[0], 4):
                pv = pixel_values[i : i + 4]
                tokens = self.proxy_encoder(pixel_values=pv).last_hidden_state
                patch_tokens = tokens[:, patch_start : patch_start + grid_h * grid_w, :]
                grids = patch_tokens.reshape(pv.shape[0], grid_h, grid_w, -1)
                proj = F.normalize(self.proxy_projection(grids.float()), p=2, dim=-1)
                feat_chunks.append(proj)
        all_proj = torch.cat(feat_chunks, dim=0)  # [T_lat, grid_h, grid_w, 1024]
        ctrl = all_proj.permute(3, 0, 1, 2).unsqueeze(0).contiguous()  # [1, 1024, T_lat, grid_h, grid_w]
        t_lat = int(ctrl.shape[2])
        if (grid_h, grid_w) != target_lat_hw:
            # 2D spatial bilinear resize per frame (NPU-safe; avoids 5D trilinear edge cases on some CANN builds)
            c_2d = ctrl.permute(0, 2, 1, 3, 4).reshape(t_lat, 1024, grid_h, grid_w)
            c_2d = F.interpolate(c_2d, size=target_lat_hw, mode="bilinear", align_corners=False)
            ctrl = c_2d.reshape(1, t_lat, 1024, target_lat_hw[0], target_lat_hw[1]).permute(0, 2, 1, 3, 4).contiguous()
        return ctrl.to(dtype=torch.bfloat16)

    def _encode_first_frame(self, first_frame_img: Image.Image, height: int, width: int) -> Any:
        torch = self._torch
        img = first_frame_img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        arr = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0  # [-1, 1]
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=self.device, dtype=torch.bfloat16)
        with torch.no_grad():
            z = self.vae.encode(x).latent_dist.mode()
            mean = torch.tensor(self.vae.config.latents_mean, device=self.device, dtype=torch.bfloat16).view(
                1, self.vae.config.z_dim, 1, 1, 1
            )
            std = torch.tensor(self.vae.config.latents_std, device=self.device, dtype=torch.bfloat16).view(
                1, self.vae.config.z_dim, 1, 1, 1
            )
            return (z - mean) / std

    def _decode_latents(self, latents: Any) -> list[np.ndarray]:
        torch = self._torch
        with torch.no_grad():
            mean = torch.tensor(self.vae.config.latents_mean, device=self.device, dtype=torch.bfloat16).view(
                1, self.vae.config.z_dim, 1, 1, 1
            )
            std = torch.tensor(self.vae.config.latents_std, device=self.device, dtype=torch.bfloat16).view(
                1, self.vae.config.z_dim, 1, 1, 1
            )
            z = latents.to(torch.bfloat16) * std + mean
            video = self.vae.decode(z, return_dict=False)[0]  # [1, 3, T, H, W] in [-1, 1]
            video = ((video[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
            video_np = video.permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, 3]
        return [video_np[i] for i in range(video_np.shape[0])]

    def render_video(
        self,
        proxy_video_path: str | Path,
        first_frame_path: str | Path,
        prompt: str,
        out_video_path: str | Path,
        *,
        height: int = 384,
        width: int = 640,
        num_frames: int = 25,
        num_inference_steps: int = 24,
        guidance_scale: float = 3.0,
        seed: int = 42,
        fps: int = 12,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Render a photorealistic video conditioned on (proxy_rgb.mp4, first_frame.png, prompt)."""
        if not self._loaded:
            self.load()

        torch = self._torch
        if self.device.startswith("npu"):
            torch.npu.set_device(self.device)

        t_start = time.perf_counter()
        # Enforce Wan2.2-5B constraints: height & width multiples of 32, num_frames = 4k + 1
        height = max(256, (int(height) // 32) * 32)
        width = max(256, (int(width) // 32) * 32)
        num_frames = max(5, ((int(num_frames) - 1) // 4) * 4 + 1)

        raw_proxy_frames = _read_video_rgb_frames(Path(proxy_video_path))
        proxy_frames = _resample_frames_to_4k_plus_1(raw_proxy_frames, target_frames=num_frames)
        sampled_latent_frames = proxy_frames[::4]
        t_lat = len(sampled_latent_frames)
        h_lat, w_lat = height // 16, width // 16

        # 1. Encode prompts (UMT5 on NPU -> CPU offload)
        t0 = time.perf_counter()
        use_cfg = float(guidance_scale) > 1.0 + 1e-4
        prompts_batch = [prompt, negative_prompt] if use_cfg else [prompt]
        logger.info("Encoding video prompt")
        embeds = self._encode_prompts(prompts_batch)
        pos_embeds = embeds[:1]
        neg_embeds = embeds[1:2] if use_cfg else None
        text_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # 2. Encode DINOv3 Proxy Control (FP32) + First-Frame Reference Anchor (BF16)
        t0 = time.perf_counter()
        logger.info("Encoding proxy frames and reference image")
        proxy_control = self._encode_proxy_dino(sampled_latent_frames, (h_lat, w_lat))
        with Image.open(first_frame_path) as ff_im:
            cond_latent = self._encode_first_frame(ff_im, height, width)
        self._sync()
        cond_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # 3. Denoise with UniPCMultistepScheduler & per-token expand_timesteps
        t0 = time.perf_counter()
        logger.info("Starting denoising")
        self.scheduler.set_timesteps(int(num_inference_steps), device=self.device)
        timesteps = self.scheduler.timesteps

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        latents = torch.randn(
            (1, int(self.vae.config.z_dim), t_lat, h_lat, w_lat),
            generator=gen,
            dtype=torch.float32,
        ).to(device=self.device, dtype=torch.bfloat16)

        frame_seq_len = (h_lat // 2) * (w_lat // 2)
        total_tokens = t_lat * frame_seq_len

        with torch.no_grad():
            for step_idx, t in enumerate(timesteps):
                t_val = float(t.item()) if hasattr(t, "item") else float(t)
                model_in = latents.clone()
                model_in[:, :, :1] = cond_latent
                x_cat = torch.cat([model_in, proxy_control], dim=1)

                token_t = torch.full((1, total_tokens), t_val, device=self.device, dtype=torch.float32)
                token_t[:, :frame_seq_len] = 0.0

                pred_cond = self.transformer(
                    hidden_states=x_cat,
                    timestep=token_t,
                    encoder_hidden_states=pos_embeds,
                    return_dict=False,
                )[0]

                if use_cfg and neg_embeds is not None:
                    pred_uncond = self.transformer(
                        hidden_states=x_cat,
                        timestep=token_t,
                        encoder_hidden_states=neg_embeds,
                        return_dict=False,
                    )[0]
                    pred = pred_uncond + float(guidance_scale) * (pred_cond - pred_uncond)
                else:
                    pred = pred_cond

                latents = self.scheduler.step(
                    pred.float(),
                    t,
                    latents.float(),
                    return_dict=False,
                )[0].to(torch.bfloat16)

                if progress_cb is not None:
                    progress_cb(step_idx + 1, len(timesteps))

            latents[:, :, :1] = cond_latent
            self._sync()
        denoise_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # 4. Decode VAE & export rendered MP4 + side-by-side contact strip for instant visual inspection
        t0 = time.perf_counter()
        logger.info("Decoding video frames")
        out_frames = self._decode_latents(latents)
        self._sync()
        decode_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        out_path = Path(out_video_path)
        _write_video_mp4(out_frames, out_path, fps=fps)

        # Also save a crisp 4-frame filmstrip comparing Proxy (top) vs EdenLive-5B (bottom)
        strip_path = out_path.with_suffix(".strip.jpg")
        pick_idx = np.linspace(0, len(out_frames) - 1, 4).round().astype(int)
        tw, th = 320, int(round(320 * height / width))
        strip = Image.new("RGB", (tw * 4, th * 2), (12, 16, 24))
        for k, fi in enumerate(pick_idx):
            p_im = Image.fromarray(proxy_frames[int(fi)]).resize((tw, th), Image.Resampling.BILINEAR)
            r_im = Image.fromarray(out_frames[int(fi)]).resize((tw, th), Image.Resampling.LANCZOS)
            strip.paste(p_im, (k * tw, 0))
            strip.paste(r_im, (k * tw, th))
        strip.save(strip_path, format="JPEG", quality=90)

        if self.device.startswith("npu"):
            torch.npu.empty_cache()

        return {
            "ok": True,
            "device": self.device,
            "out_video_path": str(out_path),
            "strip_image_path": str(strip_path),
            "width": width,
            "height": height,
            "num_frames": len(out_frames),
            "fps": fps,
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "timing_ms": {
                "text_encode": text_ms,
                "cond_encode": cond_ms,
                "denoise": denoise_ms,
                "vae_decode": decode_ms,
                "total": round((time.perf_counter() - t_start) * 1000.0, 1),
            },
        }
