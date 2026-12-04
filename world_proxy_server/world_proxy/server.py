"""FastAPI + WebSocket Real-Time Incremental L1 World Proxy Bus Server.

Clean Incremental L1 Stack (Three.js Frontend):
- DeepSeek-V4.1-Flash / GLM-5.3-Flash (Multimodal) -> L1 Scene Plan, Composition & Layout Editing
- npu:3 -> Resident Perception Stack: GeoEngine (Pi3X) + SegEngine (SAM 3)
- CPU (multi-core) -> BoxEngine (OWLv2 + BoxerNet 3D OBB proposals & multi-view fusion)
- npu:1 -> Depth-Anything-V2-Metric (metric scale anchor)
- npu:2 -> EdenLive-5B-Diffusers (on-demand photoreal video renderer along collision-free camera rigs)
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel

from .deepseek_agent import DeepSeekV4FlashClient, WorldCodingAgent
from .edenlive_renderer import EdenLive5BNpuRenderer
from .engines import BoxEngine, GeoEngine, SegEngine
from .npu_reconstructor import (
    Npu3DReconstructor,
    export_proxy_bundle_for_rig,
    render_audit_contact_sheet,
)
from .pipeline import PIPELINE_VERSION, PipelineConfig, WorldPipeline
from .proxy_state import WorldProxyState
from .scene_cache import export_cache_from_proxy

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"
EXPORTS_DIR = ROOT_DIR / "exports"
VENDOR_THREE_DIR = STATIC_DIR / "vendor" / "three"

SAMPLE_IMAGES = {
    "office": ROOT_DIR / "samples" / "office-built" / "reference.jpg",
}


class EditRequest(BaseModel):
    instruction: str
    camera_state: dict[str, Any] | None = None
    model: str | None = None


class DirectOpsRequest(BaseModel):
    ops: list[dict[str, Any]]
    summary: str = "direct_ops"


class ConnectionManager:
    def __init__(self) -> None:
        self.active: set[WebSocket] = set()
        self.last_camera: dict[str, Any] = {
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "fov": 60.0,
        }

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        text = json.dumps(message, ensure_ascii=False)
        for ws in list(self.active):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.active.discard(ws)


def create_app(
    load_model_on_startup: bool = True,
    pipeline_config: PipelineConfig | None = None,
) -> FastAPI:
    proxy = WorldProxyState()
    reconstructor = Npu3DReconstructor()
    geo_engine = GeoEngine()
    seg_engine = SegEngine()
    box_engine = BoxEngine()
    ds_client = DeepSeekV4FlashClient()
    coding_agent = WorldCodingAgent(ds_client)
    world_pipeline = WorldPipeline(
        ds_client,
        geo_engine=geo_engine,
        seg_engine=seg_engine,
        box_engine=box_engine,
        config=pipeline_config or PipelineConfig.from_preset(os.environ.get("PROXY_PIPELINE_PRESET", "l1_p1")),
    )
    edenlive_renderer = EdenLive5BNpuRenderer()
    ws_manager = ConnectionManager()
    init_lock = asyncio.Lock()
    npu_lock = asyncio.Lock()
    edenlive_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if load_model_on_startup:
            await asyncio.to_thread(reconstructor.load)
            if os.environ.get("EDENLIVE_PRELOAD", "0") == "1":
                await asyncio.to_thread(edenlive_renderer.load)
        yield

    app = FastAPI(title="World Proxy Bus", version=PIPELINE_VERSION, lifespan=lifespan)
    app.state.proxy = proxy
    app.state.reconstructor = reconstructor
    app.state.geo_engine = geo_engine
    app.state.seg_engine = seg_engine
    app.state.box_engine = box_engine
    app.state.pipeline = world_pipeline
    app.state.ds_client = ds_client
    app.state.coding_agent = coding_agent
    app.state.edenlive_renderer = edenlive_renderer
    app.state.ws_manager = ws_manager

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if VENDOR_THREE_DIR.is_dir():
        app.mount("/vendor/three", StaticFiles(directory=str(VENDOR_THREE_DIR)), name="vendor_three")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        models_info = ds_client.available_models()
        engines_ready = world_pipeline.engines_ready()
        return {
            "ok": True,
            "mode": "l1_incremental",
            "version": PIPELINE_VERSION,
            "preset": world_pipeline.config.preset_name,
            "perception_brain": "deepseek-v4.1-flash / glm-5.3-flash (multimodal)",
            "default_model": ds_client.model,
            "models": models_info,
            "engines": {
                **engines_ready,
                "active": True,
                "device": os.environ.get("PROXY_GEO_DEVICE") or os.environ.get("PROXY_MUNDO_DEVICE") or "npu:3",
            },
            "npu_reconstructor": reconstructor.status(),
            "edenlive_renderer": edenlive_renderer.status(),
            "deepseek_agent": {
                "model": ds_client.model,
                "multimodal": True,
                "base_url": ds_client.base_url,
                "configured": ds_client.is_configured("deepseek-v4.1-flash"),
            },
            "glm_agent": {
                "model": "glm-5.3-flash",
                "multimodal": True,
                "group": "97-GLM",
                "base_url": ds_client.base_url,
                "configured": ds_client.is_configured("glm-5.3-flash"),
            },
            "world": proxy.scene_stats(),
            "ws_clients": len(ws_manager.active),
            "samples": [k for k, p in SAMPLE_IMAGES.items() if p.is_file()],
        }

    @app.post("/api/agent/ping")
    async def agent_ping(model: str = Form("")) -> dict[str, Any]:
        try:
            reply = await ds_client.ping(model=model.strip() or None)
            return {
                "ok": True,
                "model": reply.model,
                "latency_ms": reply.latency_ms,
                "content": reply.content,
                "reasoning_content": reply.reasoning_content,
                "usage": reply.usage,
            }
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    async def _run_world_build(
        pil_img: Image.Image,
        prompt: str,
        fov_deg: float,
        supplement: bool = False,
        model: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if supplement and proxy.source_rgb is not None:
            src_h, src_w = proxy.source_rgb.shape[:2]
            in_w, in_h = pil_img.size
            if abs((in_w / max(1, in_h)) - (src_w / max(1, src_h))) < 0.03:
                work_img = pil_img.convert("RGB").resize((src_w, src_h), Image.Resampling.LANCZOS)
            else:
                work_img = reconstructor._prepare_working_image(pil_img, max_side=640)
        else:
            work_img = reconstructor._prepare_working_image(pil_img, max_side=640)
        rgb = np.asarray(work_img, dtype=np.uint8)

        if supplement:
            if proxy.source_rgb is None and not proxy.entities:
                raise HTTPException(409, "请先从第一张照片建立初始世界")
            if proxy.source_rgb is not None and proxy.source_rgb.shape == rgb.shape and np.array_equal(proxy.source_rgb, rgb):
                return {
                    "ok": True,
                    "unchanged": True,
                    "total_ms": 0,
                    "snapshot": proxy.to_frontend_snapshot(),
                    "harness_report": proxy.harness_report,
                }
            fov_deg = proxy.fov_deg

        async def _progress(stage: str, message: str, extra: dict[str, Any] | None = None) -> None:
            await ws_manager.broadcast(
                {"type": "harness_progress", "stage": stage, "message": message, "extra": extra or {}}
            )

        await _progress("sensor_depth", "NPU 估计度量深度作为真实尺度锚点…")
        async with npu_lock:
            depth, depth_ms = await asyncio.to_thread(reconstructor.predict_metric_depth, work_img)

        report = await world_pipeline.build_world(
            proxy,
            rgb=rgb,
            depth=depth,
            user_prompt=prompt,
            fov_deg=fov_deg,
            progress_cb=_progress,
            supplement=supplement,
            model=model.strip() or None,
            npu_lock=npu_lock,
        )

        snapshot = proxy.to_frontend_snapshot()
        await ws_manager.broadcast({"type": "world_snapshot", "data": snapshot})

        return {
            "ok": True,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "sensors": {
                "depth_ms": depth_ms,
                "sam_ms": report.get("sam_ms", 0.0),
                "detected_count": len(proxy.entities),
                "pipeline_mode": report.get("pipeline_mode"),
            },
            "harness_report": report,
            "snapshot": snapshot,
        }

    @app.post("/api/world/init")
    async def world_init(
        image: UploadFile = File(...),
        prompt: str = Form(""),
        model: str = Form(""),
        fov_deg: float = Form(60.0),
    ) -> dict[str, Any]:
        raw = await image.read()
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无效图片输入: {exc}") from exc
        async with init_lock:
            return await _run_world_build(pil_img, prompt, fov_deg, supplement=False, model=model)

    @app.post("/api/world/observe")
    async def observe(
        image: UploadFile = File(...),
        prompt: str = Form(""),
        model: str = Form(""),
    ) -> dict[str, Any]:
        try:
            photo = Image.open(io.BytesIO(await image.read())).convert("RGB")
        except OSError as exc:
            raise HTTPException(400, "图片无法读取") from exc
        async with init_lock:
            try:
                return await _run_world_build(photo, prompt, proxy.fov_deg, supplement=True, model=model)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    @app.post("/api/world/init-sample")
    async def world_init_sample(
        sample: str = Form("office"),
        prompt: str = Form(""),
        model: str = Form(""),
        fov_deg: float = Form(60.0),
    ) -> dict[str, Any]:
        sample_path = SAMPLE_IMAGES.get(sample)
        if sample_path is None or not sample_path.is_file():
            raise HTTPException(status_code=404, detail=f"示例图片 {sample!r} 不存在")
        with Image.open(sample_path) as im:
            pil_img = im.convert("RGB")
        async with init_lock:
            return await _run_world_build(pil_img, prompt, fov_deg, supplement=False, model=model)

    @app.post("/api/world/edit")
    async def world_edit(req: EditRequest) -> dict[str, Any]:
        if not req.instruction.strip():
            raise HTTPException(status_code=400, detail="编辑指令不能为空")
        try:
            plan, reply = await coding_agent.plan_edit(
                req.instruction.strip(),
                proxy.world_summary_for_agent(),
                camera_state=req.camera_state or ws_manager.last_camera,
                reference_rgb=proxy.source_rgb,
                model=req.model,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        applied = proxy.apply_ops(plan.get("ops") or [])
        proxy.edit_history.append(
            {
                "ts": time.time(),
                "instruction": req.instruction,
                "summary": plan.get("summary", ""),
                "applied_ops": applied,
            }
        )
        snapshot = proxy.to_frontend_snapshot()
        await ws_manager.broadcast(
            {
                "type": "world_edited",
                "summary": plan.get("summary", ""),
                "route": plan.get("route", "proxy_first"),
                "applied_ops": applied,
                "data": snapshot,
            }
        )
        return {
            "ok": True,
            "summary": plan.get("summary", ""),
            "route": plan.get("route", "proxy_first"),
            "applied_ops": applied,
            "reasoning_content": reply.reasoning_content,
            "model": reply.model,
            "latency_ms": reply.latency_ms,
            "usage": reply.usage,
            "snapshot": snapshot,
        }

    @app.post("/api/world/ops")
    async def world_direct_ops(req: DirectOpsRequest) -> dict[str, Any]:
        applied = proxy.apply_ops(req.ops)
        snapshot = proxy.to_frontend_snapshot()
        await ws_manager.broadcast(
            {
                "type": "world_edited",
                "summary": req.summary,
                "route": "proxy_first",
                "applied_ops": applied,
                "data": snapshot,
            }
        )
        return {"ok": True, "applied_ops": applied, "snapshot": snapshot}

    @app.get("/api/world/snapshot")
    async def world_snapshot() -> JSONResponse:
        return JSONResponse(proxy.to_frontend_snapshot())

    @app.get("/api/world/reference-image")
    def world_reference_image(v: int) -> Response:
        rgb = proxy.source_rgb
        if rgb is None or v != proxy.source_revision:
            raise HTTPException(status_code=404, detail="当前场景无此参考图")
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "private, no-cache"})

    @app.get("/api/world/contact-sheet")
    async def world_contact_sheet() -> Response:
        sheet_pil, _ = await asyncio.to_thread(render_audit_contact_sheet, proxy)
        buf = io.BytesIO()
        sheet_pil.save(buf, format="JPEG", quality=88)
        return Response(content=buf.getvalue(), media_type="image/jpeg")

    @app.get("/api/world/world-spec")
    async def world_spec_endpoint() -> JSONResponse:
        rep = proxy.harness_report or {}
        return JSONResponse(
            {
                "version": rep.get("harness_version"),
                "pipeline_mode": rep.get("pipeline_mode"),
                "model_used": rep.get("model_used"),
                "description_source": rep.get("description_source"),
                "planner_reasoning": rep.get("planner_reasoning"),
                "observation_log": rep.get("observation_log", []),
                "environment": proxy.room_shell_spec or {},
                "scene_style": rep.get("scene_style", ""),
                "world_narrative": rep.get("world_narrative", ""),
                "frontiers": rep.get("frontiers") or [],
                "camera_rigs": rep.get("camera_rigs") or [],
                "entities": [e.to_metadata_dict() for e in proxy.entities.values()],
                "scene_diagnostics": proxy.scene_diagnostics,
            }
        )

    @app.get("/api/world/scene")
    async def world_scene() -> JSONResponse:
        return JSONResponse(
            {
                "active": bool(proxy.scene_graph is not None),
                "world_id": proxy.world_id,
                "version": proxy.version,
                "views": len(proxy.scene_rgbs),
                "scene": proxy.scene_graph,
                "program": proxy.scene_program,
                "contract": proxy.scene_contract,
                "understanding": proxy.scene_understanding,
                "diagnostics": proxy.scene_diagnostics,
            }
        )

    @app.post("/api/world/save-cache")
    async def world_save_cache(name: str = Form("")) -> dict[str, Any]:
        if proxy.scene_geometry is None or not proxy.scene_rgbs:
            raise HTTPException(status_code=409, detail="当前无已构建的感知缓存可导出")
        safe_name = "".join(c for c in (name.strip() or proxy.world_id) if c.isalnum() or c in ("_", "-")) or proxy.world_id
        cache_dir = EXPORTS_DIR / "scene_caches" / safe_name
        saved = await asyncio.to_thread(export_cache_from_proxy, proxy, cache_dir, scene_id=safe_name)
        return {"ok": True, "scene_id": safe_name, "cache_dir": str(saved), "views": len(proxy.scene_rgbs)}

    @app.post("/api/world/export-proxy-bundle")
    async def world_export_proxy_bundle(
        rig_id: str = Form("rig_dolly_in"),
        width: int = Form(640),
        height: int = Form(360),
    ) -> dict[str, Any]:
        rep = proxy.harness_report or {}
        rigs = rep.get("camera_rigs") or []
        chosen = next((r for r in rigs if r.get("rig_id") == rig_id), None)
        if chosen is None:
            chosen = rigs[0] if rigs else {
                "rig_id": rig_id,
                "label": "Default 180 Pan",
                "num_frames": 25,
                "fps": 12,
                "waypoints": [
                    {"pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "pitch_deg": 0.0},
                    {"pos": [0.0, 0.0, 0.0], "yaw_deg": 180.0, "pitch_deg": -2.0},
                ],
            }
        safe_rig = "".join(c for c in str(chosen.get("rig_id", "rig")) if c.isalnum() or c in ("_", "-")) or "rig"
        out_dir = EXPORTS_DIR / safe_rig
        result = await asyncio.to_thread(
            export_proxy_bundle_for_rig,
            proxy,
            chosen,
            out_dir,
            max(160, min(1280, int(width))),
            max(120, min(720, int(height))),
        )
        result["video_url"] = f"/api/world/proxy-video/{safe_rig}" if result.get("mp4_written") else None
        return result

    @app.get("/api/world/proxy-video/{rig_id}")
    async def world_proxy_video(rig_id: str) -> FileResponse:
        safe_rig = "".join(c for c in rig_id if c.isalnum() or c in ("_", "-"))
        mp4_path = EXPORTS_DIR / safe_rig / "proxy_rgb.mp4"
        if not mp4_path.is_file():
            raise HTTPException(status_code=404, detail="请先导出该多镜头轨道的 Proxy Bundle")
        return FileResponse(mp4_path, media_type="video/mp4", filename=f"{safe_rig}_proxy_rgb.mp4")

    @app.post("/api/world/render-video")
    async def world_render_video(
        rig_id: str = Form("rig_dolly_in"),
        width: int = Form(640),
        height: int = Form(384),
        num_frames: int = Form(25),
        num_inference_steps: int = Form(24),
        guidance_scale: float = Form(3.0),
        prompt: str = Form(""),
        seed: int = Form(42),
    ) -> dict[str, Any]:
        if not edenlive_renderer.status()["available"]:
            raise HTTPException(status_code=503, detail=f"EdenLive-5B 权重未就绪: {edenlive_renderer.model_dir}")

        width = max(256, min(1280, (int(width) // 32) * 32))
        height = max(256, min(704, (int(height) // 32) * 32))
        num_frames = max(9, min(49, ((int(num_frames) - 1) // 4) * 4 + 1))

        rep = proxy.harness_report or {}
        rigs = rep.get("camera_rigs") or []
        chosen = next((r for r in rigs if r.get("rig_id") == rig_id), None)
        if chosen is None:
            chosen = rigs[0] if rigs else {
                "rig_id": rig_id,
                "label": "Default Orbit",
                "num_frames": num_frames,
                "fps": 12,
                "waypoints": [
                    {"pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "pitch_deg": 0.0},
                    {"pos": [-0.5, 0.0, -0.15], "yaw_deg": -20.0, "pitch_deg": -2.0},
                    {"pos": [0.5, 0.0, -0.15], "yaw_deg": 20.0, "pitch_deg": -2.0},
                ],
            }
        rig_copy = dict(chosen)
        rig_copy["num_frames"] = num_frames
        safe_rig = "".join(c for c in str(rig_copy.get("rig_id", "rig")) if c.isalnum() or c in ("_", "-")) or "rig"
        out_dir = EXPORTS_DIR / safe_rig

        await ws_manager.broadcast(
            {
                "type": "harness_progress",
                "stage": "edenlive_export",
                "message": f"正在导出 {safe_rig} ({width}×{height}, {num_frames}帧) Proxy Bundle...",
            }
        )
        bundle = await asyncio.to_thread(export_proxy_bundle_for_rig, proxy, rig_copy, out_dir, width, height)
        if not bundle.get("proxy_rgb_mp4"):
            raise HTTPException(status_code=500, detail="Proxy MP4 导出失败")

        final_prompt = prompt.strip() or proxy.source_prompt or "Photorealistic cinematic scene, natural lighting"
        out_mp4 = out_dir / "edenlive_render.mp4"
        loop = asyncio.get_running_loop()

        def _on_step(step: int, total: int) -> None:
            if step == 1 or step == total or step % 4 == 0:
                loop.call_soon_threadsafe(
                    asyncio.create_task,
                    ws_manager.broadcast(
                        {
                            "type": "edenlive_progress",
                            "rig_id": safe_rig,
                            "step": step,
                            "total": total,
                            "message": f"EdenLive-5B (npu:2) 去噪进度 {step}/{total}...",
                        }
                    ),
                )

        async with edenlive_lock:
            if not edenlive_renderer.status()["loaded"]:
                await ws_manager.broadcast(
                    {
                        "type": "harness_progress",
                        "stage": "edenlive_load",
                        "message": "首次加载 EdenLive-5B-Diffusers 至 npu:2 + npu:1...",
                    }
                )
            render_res = await asyncio.to_thread(
                edenlive_renderer.render_video,
                bundle["proxy_rgb_mp4"],
                bundle["first_frame_png"],
                final_prompt,
                out_mp4,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=max(8, min(48, int(num_inference_steps))),
                guidance_scale=float(guidance_scale),
                seed=int(seed),
                fps=int(rig_copy.get("fps", 12)),
                progress_cb=_on_step,
            )

        ts = int(time.time())
        payload = {
            "ok": True,
            "rig_id": safe_rig,
            "video_url": f"/api/world/rendered-video/{safe_rig}?t={ts}",
            "proxy_video_url": f"/api/world/proxy-video/{safe_rig}?t={ts}",
            "strip_url": f"/api/world/rendered-strip/{safe_rig}?t={ts}",
            "prompt": final_prompt,
            "bundle": bundle,
            "render": render_res,
        }
        await ws_manager.broadcast({"type": "edenlive_ready", "data": payload})
        return payload

    @app.get("/api/world/rendered-video/{rig_id}")
    async def world_rendered_video(rig_id: str) -> FileResponse:
        safe_rig = "".join(c for c in rig_id if c.isalnum() or c in ("_", "-"))
        mp4_path = EXPORTS_DIR / safe_rig / "edenlive_render.mp4"
        if not mp4_path.is_file():
            raise HTTPException(status_code=404, detail="请先点击 EdenLive-5B 渲染该轨道视频")
        return FileResponse(mp4_path, media_type="video/mp4", filename=f"{safe_rig}_edenlive.mp4")

    @app.get("/api/world/rendered-strip/{rig_id}")
    async def world_rendered_strip(rig_id: str) -> FileResponse:
        safe_rig = "".join(c for c in rig_id if c.isalnum() or c in ("_", "-"))
        strip_path = EXPORTS_DIR / safe_rig / "edenlive_render.strip.jpg"
        if not strip_path.is_file():
            raise HTTPException(status_code=404, detail="未找到渲染对比图")
        return FileResponse(strip_path, media_type="image/jpeg")

    @app.get("/api/world/glb")
    async def world_glb() -> Response:
        try:
            data = proxy.export_glb_bytes()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"GLB 导出失败: {exc}") from exc
        return Response(
            content=data,
            media_type="model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="world_proxy_360.glb"'},
        )

    @app.get("/api/world/ply")
    async def world_ply() -> Response:
        data = proxy.export_ply_bytes()
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="world_proxy.ply"'},
        )

    @app.websocket("/ws/proxy")
    async def ws_proxy_bus(ws: WebSocket) -> None:
        await ws_manager.connect(ws)
        try:
            await ws.send_text(
                json.dumps(
                    {
                        "type": "connected",
                        "server_time": time.time(),
                        "world": proxy.to_frontend_snapshot(),
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if msg.get("type") == "camera":
                    ws_manager.last_camera = msg.get("data") or ws_manager.last_camera
                elif msg.get("type") == "ping":
                    await ws.send_text(json.dumps({"type": "pong", "ts": time.time()}))
        except WebSocketDisconnect:
            ws_manager.disconnect(ws)
        except Exception:
            ws_manager.disconnect(ws)

    return app


app = create_app(load_model_on_startup=os.environ.get("PROXY_LOAD_ON_STARTUP", "1") != "0")
