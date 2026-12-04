"""Run the real FastAPI inference routes in an isolated process on the NPU host."""
import argparse
import json
import logging
from pathlib import Path
from threading import Event, Thread
import time
import traceback


def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(args):
    from fastapi.testclient import TestClient
    from world_proxy.edenlive_renderer import _read_video_rgb_frames
    from world_proxy.server import create_app

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    app = create_app(load_model_on_startup=False)
    manager = app.state.ws_manager
    broadcast = manager.broadcast

    async def report_progress(event):
        if event["type"] == "harness_progress":
            print(f"  {event['stage']}", flush=True)
        elif event["type"] == "edenlive_progress":
            print(f"  EdenLive denoising {event['step']}/{event['total']}", flush=True)
        await broadcast(event)

    manager.broadcast = report_progress
    with TestClient(app) as client:
        def get_json(path, name, **kwargs):
            print(f"{name}: {path}", flush=True)
            finished = Event()
            started = time.monotonic()

            def heartbeat():
                while not finished.wait(30):
                    print(f"  {name}: still waiting ({time.monotonic() - started:.0f}s)", flush=True)

            monitor = Thread(target=heartbeat, daemon=True)
            monitor.start()
            try:
                response = client.post(path, **kwargs) if kwargs else client.get(path)
            finally:
                finished.set()
                monitor.join()
            if not response.is_success:
                (out / f"{name}.error.txt").write_text(response.text, encoding="utf-8")
                raise RuntimeError(f"{name}: HTTP {response.status_code}")
            return response.json()

        health = get_json("/api/health", "health")
        save_json(out / "models.json", {
            "qwen": health["vlm_detector"]["model"],
            "deepseek": health["deepseek_agent"]["model"],
            "edenlive": health["edenlive_renderer"]["device"],
        })
        require(health["deepseek_agent"]["configured"], "DeepSeek configuration is missing")
        require(health["edenlive_renderer"]["available"], "EdenLive model_index.json is missing")
        initial = get_json(
            "/api/world/init", "init",
            files={"image": (args.image.name, args.image.read_bytes(), "image/jpeg")},
            data={"auto_blender": "false", "enable_visual_critic": "true", "max_repair_rounds": "2"},
        )
        report = initial["harness_report"]
        audit = report["audit_final"]
        sensors = initial["sensors"]
        summary = {
            "sensors": sensors,
            "harness_version": report["harness_version"],
            "description_source": report["description_source"],
            "llm_calls": report["llm_calls"],
            "visual_review": audit["visual_review"],
            "world_checks_passed": audit["passed"],
            "mean_mask_iou": audit.get("mean_mask_iou"),
        }
        save_json(out / "stages.json", summary)
        save_json(out / "world.json", get_json("/api/world/world-spec", "world-spec"))
        sheet = client.get("/api/world/contact-sheet")
        sheet.raise_for_status()
        (out / "contact-sheet.jpg").write_bytes(sheet.content)
        require(report["harness_version"] == "world_description_v1", "unexpected harness version")
        require(sensors["vlm_ms"] > 0 and sensors["detected_count"] > sensors["residual_count"],
                "Qwen detection produced no foreground detections")
        require(audit["visual_review"]["status"] == "reviewed", "Qwen visual review did not complete")
        require(report["description_source"] == "planner" and report["llm_calls"] > 0,
                "DeepSeek did not supply the published description")

        rendered = get_json(
            "/api/world/render-video", "edenlive",
            data={"rig_id": "dolly_push_0deg", "width": "384", "height": "288",
                  "num_frames": "9", "num_inference_steps": "8", "seed": "42"},
        )
        save_json(out / "render.json", rendered)
        for key, name in (("proxy_video_url", "proxy.mp4"), ("video_url", "edenlive.mp4")):
            response = client.get(rendered[key])
            response.raise_for_status()
            require(response.content[4:8] == b"ftyp", f"{name} did not contain MP4 data")
            path = out / name
            path.write_bytes(response.content)
            frames = _read_video_rgb_frames(path)
            require(len(frames) == 9 and frames[0].shape[:2] == (288, 384),
                    f"{name} does not decode to 9 frames at 384×288")
        strip = client.get(rendered["strip_url"])
        strip.raise_for_status()
        (out / "video-comparison.jpg").write_bytes(strip.content)
        summary["rendered_frames"] = len(frames)
        save_json(out / "stages.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("smoke-results"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
