"""Render an existing smoke-test proxy bundle without rebuilding the world."""
import argparse
import json
import logging
from pathlib import Path
import shutil

from world_proxy.edenlive_renderer import EdenLive5BNpuRenderer, _read_video_rgb_frames


def render(bundle: Path, output: Path) -> None:
    camera = json.loads((bundle / "camera.json").read_text())
    prompt = json.loads((bundle / "prompt.json").read_text())["dynamic_prompt"]
    proxy = bundle / "proxy_rgb.mp4"
    reference = bundle / "first_frame.png"
    if not reference.is_file():
        raise FileNotFoundError(reference)
    expected = (camera["num_frames"], camera["height"], camera["width"])

    def verify_video(path):
        frames = _read_video_rgb_frames(path)
        observed = (len(frames), *frames[0].shape[:2]) if frames else (0, 0, 0)
        if observed != expected:
            raise RuntimeError(f"{path.name} has {observed}, expected {expected} (frames, height, width)")

    verify_video(proxy)
    output.mkdir(parents=True, exist_ok=True)
    renderer = EdenLive5BNpuRenderer()
    pending = output / "edenlive.pending.mp4"
    result = renderer.render_video(
        proxy, reference, prompt or "Photorealistic cinematic scene, natural lighting", pending,
        width=camera["width"], height=camera["height"], num_frames=camera["num_frames"],
        num_inference_steps=8, seed=42, fps=camera["fps"],
        progress_cb=lambda step, total: logging.info("Denoising %d/%d", step, total),
    )
    verify_video(pending)
    pending.rename(output / "edenlive.mp4")
    pending.with_suffix(".strip.jpg").rename(output / "video-comparison.jpg")
    shutil.copyfile(proxy, output / "proxy.mp4")
    result.update(out_video_path=str(output / "edenlive.mp4"), strip_image_path=str(output / "video-comparison.jpg"))
    (output / "render.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.bundle, args.output)
