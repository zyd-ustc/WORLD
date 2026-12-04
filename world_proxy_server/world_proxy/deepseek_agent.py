"""DeepSeek V4.1 Flash (Metto API) Coding Agent for World-Ops & Scene-Graph Surgery.

API contract:
- Endpoint: POST $METTO_BASE_URL/v1/chat/completions (default https://metto-api.com)
- Auth:     Authorization: Bearer $METTO_DS_KEY
- Model:    deepseek-v4.1-flash
- Non-stream JSON response:
    - final answer: choices[0].message.content
    - reasoning:    choices[0].message.reasoning_content (kept strictly separate!)
"""

from __future__ import annotations

from dataclasses import dataclass
import base64
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

try:
    import httpx
except ImportError:  # pragma: no cover - allows offline replay/tests without httpx
    httpx = None  # type: ignore[assignment]

DEFAULT_MODEL = "deepseek-v4.1-flash"
GLM_MODEL = "glm-5.3-flash"
DEFAULT_BASE_URL = "https://metto-api.com"
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 240.0

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "deepseek-v4.1-flash": {
        "id": "deepseek-v4.1-flash",
        "label": "DeepSeek-V4.1-Flash",
        "group": "95-DeepSeek-火山 / 96-DeepSeek-腾讯",
        "key_env": "METTO_DS_KEY",
        "default_stream": True,
        "default_max_tokens": 16384,
        "multimodal": True,
    },
    "glm-5.3-flash": {
        "id": "glm-5.3-flash",
        "label": "GLM-5.3-Flash",
        "group": "97-GLM",
        "key_env": "METTO_GLM_KEY",
        "default_stream": False,
        "default_max_tokens": None,
        "multimodal": True,
    },
}


def encode_image_data_url(
    image: Image.Image | np.ndarray,
    max_side: int = 1024,
    quality: int = 88,
) -> str:
    """Encode an RGB PIL Image or uint8 ndarray into a compact JPEG data URL for multimodal DeepSeek."""
    pil = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    pil = pil.convert("RGB")
    w, h = pil.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        pil = pil.resize(
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class DeepSeekReply:
    content: str
    reasoning_content: str | None
    model: str
    latency_ms: float
    usage: dict[str, Any]


def _load_env_file_if_present() -> None:
    """Optionally load METTO_BASE_URL / METTO_DS_KEY / METTO_GLM_KEY from standard .env files if unset."""
    candidates = [
        Path.cwd() / ".env",
        Path.cwd() / ".metto_ds.env",
        Path.cwd() / ".metto_glm.env",
        Path("/data/zyd_workspace/.metto_ds.env"),
        Path("/data/zyd_workspace/.metto_glm.env"),
        Path("/data/zyd_workspace/WORLD/.metto_ds.env"),
        Path("/data/zyd_workspace/WORLD/.metto_glm.env"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key in ("METTO_BASE_URL", "METTO_DS_KEY", "METTO_GLM_KEY") and not os.environ.get(key):
                    os.environ[key] = val
        except OSError:
            continue


def _coerce_message_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "".join(str(b.get("text") or "") for b in val if isinstance(b, dict))
    return ""


class DeepSeekV4FlashClient:
    """Async multimodal Metto client supporting DeepSeek-V4.1-Flash and GLM-5.3-Flash."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        glm_api_key: str | None = None,
    ) -> None:
        _load_env_file_if_present()
        self.base_url = (base_url or os.environ.get("METTO_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = (api_key or os.environ.get("METTO_DS_KEY") or "").strip()
        self.glm_api_key = (glm_api_key or os.environ.get("METTO_GLM_KEY") or "").strip()
        self.model = model or os.environ.get("METTO_DS_MODEL") or DEFAULT_MODEL

    def resolve_model(self, model: str | None = None) -> str:
        m = (model or "").strip().lower()
        if m in ("glm", "glm-5.3", "glm-5.3-flash", "glm5.3", "glm5.3-flash"):
            return GLM_MODEL
        if m in ("deepseek", "ds", "deepseek-v4.1-flash"):
            return DEFAULT_MODEL
        return (model or self.model or DEFAULT_MODEL).strip()

    def _key_for_model(self, resolved_model: str) -> str:
        _load_env_file_if_present()
        if not self.api_key:
            self.api_key = os.environ.get("METTO_DS_KEY", "").strip()
        if not self.glm_api_key:
            self.glm_api_key = os.environ.get("METTO_GLM_KEY", "").strip()
        if resolved_model == GLM_MODEL or resolved_model.startswith("glm"):
            return self.glm_api_key
        return self.api_key

    def is_configured(self, model: str | None = None) -> bool:
        target = self.resolve_model(model)
        key = self._key_for_model(target)
        if not self.base_url:
            self.base_url = (os.environ.get("METTO_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        return bool(key and not key.startswith("REPLACE_"))

    def available_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for mid, spec in MODEL_SPECS.items():
            out.append(
                {
                    "id": mid,
                    "label": spec["label"],
                    "group": spec["group"],
                    "key_env": spec["key_env"],
                    "multimodal": spec["multimodal"],
                    "configured": self.is_configured(mid),
                }
            )
        return out

    def _validate_config(self, model: str | None = None) -> tuple[str, str, str, dict[str, Any]]:
        target = self.resolve_model(model)
        spec = MODEL_SPECS.get(target) or {
            "id": target,
            "label": target,
            "group": "97-GLM" if target.startswith("glm") else "95/96-DeepSeek",
            "key_env": "METTO_GLM_KEY" if target.startswith("glm") else "METTO_DS_KEY",
            "default_stream": not target.startswith("glm"),
            "default_max_tokens": None if target.startswith("glm") else 16384,
            "multimodal": True,
        }
        key = self._key_for_model(target)
        if not key or key.startswith("REPLACE_"):
            env_name = spec["key_env"]
            raise RuntimeError(
                f"未配置 {env_name}（模型 {target}，分组 {spec['group']}）。"
                f"请导出环境变量 {env_name} 或写入 /data/zyd_workspace/ 对应 .env 文件后重试。"
            )
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in ("https", "http") or not parsed.hostname:
            raise ValueError(f"METTO_BASE_URL 格式无效: {self.base_url!r}")
        if "\n" in key or "\r" in key:
            raise ValueError(f"{spec['key_env']} 包含非法换行字符。")
        return self.base_url, key, target, spec

    async def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int | None = -1,
        stream: bool | None = None,
        model: str | None = None,
    ) -> DeepSeekReply:
        """Send multimodal or text request to DeepSeek-V4.1-Flash or GLM-5.3-Flash via Metto API."""
        base_url, api_key, target_model, spec = self._validate_config(model)
        use_stream = spec["default_stream"] if stream is None else bool(stream)
        eff_max_tokens = spec["default_max_tokens"] if max_tokens == -1 else max_tokens
        url = f"{base_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": bool(use_stream),
            "temperature": temperature,
        }
        if eff_max_tokens is not None:
            payload["max_tokens"] = eff_max_tokens

        if httpx is None:
            raise RuntimeError("httpx is required for Metto API calls")
        timeout = httpx.Timeout(connect=CONNECT_TIMEOUT, read=READ_TIMEOUT, write=45.0, pool=15.0)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        reason_map = {
            401: f"API Key 无效 ({spec['key_env']})",
            402: "账户余额不足",
            403: f"Key 分组未获授权（需 {spec['group']}）",
            429: "限流或额度不足",
            400: "请求参数或模型未被该分组接受",
            502: "上游网关错误",
            503: "上游服务暂不可用",
            504: "上游网关超时",
        }

        t0 = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        model_used = target_model
        usage: dict[str, Any] = {}

        async with httpx.AsyncClient(timeout=timeout) as client:
            if use_stream:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        body_err = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                        detail = reason_map.get(resp.status_code, body_err)
                        raise RuntimeError(f"Metto API ({target_model}) HTTP {resp.status_code}: {detail}")
                    raw_lines: list[str] = []
                    async for line in resp.aiter_lines():
                        raw_lines.append(line)
                        s = line.strip()
                        if not s or not s.startswith("data:"):
                            continue
                        chunk_str = s[5:].strip()
                        if not chunk_str or chunk_str == "[DONE]":
                            continue
                        try:
                            ev = json.loads(chunk_str)
                        except json.JSONDecodeError:
                            continue
                        if ev.get("model"):
                            model_used = str(ev["model"])
                        if isinstance(ev.get("usage"), dict):
                            usage = dict(ev["usage"])
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}
                        c_tok = _coerce_message_text(delta.get("content"))
                        if c_tok:
                            content_parts.append(c_tok)
                        r_tok = _coerce_message_text(delta.get("reasoning_content"))
                        if r_tok:
                            reasoning_parts.append(r_tok)

                    # Handle servers that return a single non-SSE JSON body despite stream=True
                    if not content_parts and raw_lines:
                        joined = "\n".join(raw_lines).strip()
                        if joined.startswith("{"):
                            data = json.loads(joined)
                            choices = data.get("choices") or []
                            if choices:
                                msg = choices[0].get("message") or {}
                                c_txt = _coerce_message_text(msg.get("content"))
                                if c_txt:
                                    content_parts.append(c_txt)
                                r_txt = _coerce_message_text(msg.get("reasoning_content"))
                                if r_txt:
                                    reasoning_parts.append(r_txt)
                            model_used = str(data.get("model") or model_used)
                            usage = dict(data.get("usage") or usage)
            else:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    detail = reason_map.get(resp.status_code, resp.text[:300])
                    raise RuntimeError(f"Metto API ({target_model}) HTTP {resp.status_code}: {detail}")
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Metto API ({target_model}) 响应缺少 choices 字段。")
                msg = choices[0].get("message") or {}
                c_txt = _coerce_message_text(msg.get("content"))
                if c_txt:
                    content_parts.append(c_txt)
                r_txt = _coerce_message_text(msg.get("reasoning_content"))
                if r_txt:
                    reasoning_parts.append(r_txt)
                model_used = str(data.get("model") or model_used)
                usage = dict(data.get("usage") or {})

        latency_ms = (time.perf_counter() - t0) * 1000.0
        content_final = "".join(content_parts).strip()
        reasoning_final = "".join(reasoning_parts).strip() or None
        return DeepSeekReply(
            content=content_final,
            reasoning_content=reasoning_final,
            model=model_used,
            latency_ms=round(latency_ms, 1),
            usage=usage,
        )

    async def ping(self, model: str | None = None) -> DeepSeekReply:
        return await self.chat(
            [{"role": "user", "content": "请用一句话介绍你能提供的帮助。"}],
            temperature=0.0,
            max_tokens=128,
            model=model,
        )


WORLD_OPS_SYSTEM_PROMPT = """你是交互式 3D 世界模型的「Coding Agent（场景结构导演与手术师）」。
系统架构：
- 底层稠密几何由 Ascend NPU 前馈 3D 重建得到（点云坐标系：右手系，+X 向右，+Y 向上，-Z 为初始相机正前方，单位：米）。
- 你**不负责**画像素或写底层顶点，你负责输出严格、可执行的 JSON World-Ops 指令来管理世界代理（World Proxy）中的可编辑实体图谱与空间剪裁/变换。

支持的 op 类型：
1. {"op": "spawn_entity", "entity_id": "lamp_01", "label": "落地灯", "semantic": "lamp", "proxy_role": "fine"|"coarse", "center": [x, y, z], "size": [sx, sy, sz], "yaw_deg": 0, "color": [r, g, b], "supported_by": "floor"}
2. {"op": "delete_entity", "entity_id": "...", "prune_points": true}
3. {"op": "move_entity", "entity_id": "...", "delta": [dx, dy, dz]} 或 {"op": "move_entity", "entity_id": "...", "center": [x, y, z]}
4. {"op": "rotate_entity", "entity_id": "...", "yaw_delta_deg": 45} 或 {"op": "rotate_entity", "entity_id": "...", "yaw_deg": 90}
5. {"op": "scale_entity", "entity_id": "...", "factor": [fx, fy, fz]}
6. {"op": "recolor_entity", "entity_id": "...", "color": [r, g, b]}
7. {"op": "set_behavior", "entity_id": "...", "behavior": {"type": "spin"|"oscillate"|"orbit"|"none", "speed": 1.0, "amplitude": 0.25}}
8. {"op": "prune_region", "center": [x, y, z], "size": [sx, sy, sz]}  // 直接在点云中挖空某 3D 区域

严格输出格式（只返回单个 JSON 对象，不要附加额外解释）：
{
  "summary": "一句话总结你执行的结构操作",
  "route": "proxy_first" | "appearance_only" | "layout_plan",
  "ops": [ ... ]
}
坐标约束：
- 遵守场景给定的 floor_y 和 bounds，不要让落地物体悬空（落地物体 center[1] ≈ floor_y + size[1]/2）。
- 视野外扩展物体（如“身后是一扇门”）可放置在 +Z 方向（z > 0.5），并标为 "proxy_role": "coarse"。
"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"无法从 DeepSeek 回答中解析 JSON World-Ops: {raw_text[:240]}")


class WorldCodingAgent:
    """High-level Coding Agent backed by DeepSeek V4.1 Flash."""

    def __init__(self, client: DeepSeekV4FlashClient | None = None) -> None:
        self.client = client or DeepSeekV4FlashClient()

    async def plan_initial_entities(
        self,
        user_prompt: str,
        scene_stats: dict[str, Any],
    ) -> tuple[dict[str, Any], DeepSeekReply]:
        user_msg = (
            "当前已完成单图 NPU 3D 几何重建。请根据用户描述与场景三维范围，"
            "规划初始可编辑实体占位（含视野内重点物体或用户提到的视野外布局），输出 JSON World-Ops。\n"
            f"场景空间统计: {json.dumps(scene_stats, ensure_ascii=False)}\n"
            f"用户场景描述: {user_prompt}"
        )
        reply = await self.client.chat(
            [
                {"role": "system", "content": WORLD_OPS_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=None,
        )
        plan = _extract_json_object(reply.content)
        return plan, reply

    async def plan_edit(
        self,
        instruction: str,
        world_summary: dict[str, Any],
        camera_state: dict[str, Any] | None = None,
        reference_rgb: np.ndarray | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], DeepSeekReply]:
        user_text = (
            "用户在 3D 世界漫游中发起编辑指令。请结合参考照片（如有）与当前世界状态生成精确 JSON World-Ops。\n"
            f"当前相机位姿: {json.dumps(camera_state or {}, ensure_ascii=False)}\n"
            f"当前世界状态摘要: {json.dumps(world_summary, ensure_ascii=False)}\n"
            f"用户编辑指令: {instruction}"
        )
        user_content: Any = (
            [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(reference_rgb, max_side=768)}},
            ]
            if reference_rgb is not None
            else user_text
        )
        reply = await self.client.chat(
            [
                {"role": "system", "content": WORLD_OPS_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.15,
            max_tokens=None,
            model=model,
        )
        plan = _extract_json_object(reply.content)
        return plan, reply
