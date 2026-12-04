"""Unit & integration tests for the Mundo-aligned incremental proxy pipeline."""

from __future__ import annotations

import asyncio
import math
import unittest

import numpy as np

from world_proxy.mundo_bridge import (
    build_viewer_pointcloud,
    compile_mundo_scene_for_three,
    intrinsics_from_fov,
    mundo_box_to_three_pose,
    mundo_c2w_to_three_camera,
    mundo_to_three_points,
    plan_threejs_camera_rigs,
    three_camera_to_mundo_c2w,
    three_pose_to_mundo_box,
    three_to_mundo_points,
)
from world_proxy.mundo_engines import _umeyama_sim3, merge_mundo_mask_records
from world_proxy.mundo_pipeline import IncrementalMundoPipeline, _check_part_revealed_in_depth
from world_proxy.mundo_vendor.reconstruct.proposals.lifting import pack_masks, unpack_masks
from world_proxy.proxy_state import WorldProxyState


class _OfflineLLM:
    def is_configured(self, model=None) -> bool:
        return False

    def resolve_model(self, model=None) -> str:
        return "deepseek-v4.1-flash"


class _UnavailableEngine:
    def available(self) -> bool:
        return False


class _FakeSam3Engine:
    def __init__(self, masks_by_frame: dict[int, list[tuple[str, np.ndarray]]]) -> None:
        self._masks = masks_by_frame

    def available(self) -> bool:
        return True

    def segment_frame(self, rgb, categories, frame_idx=0, threshold=0.4, target_hw=None):
        h, w = target_hw or rgb.shape[:2]
        entries = self._masks.get(int(frame_idx), [])
        labels = list(dict.fromkeys([c for c, _ in entries] + ["floor", "wall", "ceiling"]))
        lab_to_i = {l: i for i, l in enumerate(labels)}
        frames, lids, scores, mlist = [], [], [], []
        for cat, m in entries:
            frames.append(int(frame_idx))
            lids.append(lab_to_i[cat])
            scores.append(0.92)
            mlist.append(m.astype(bool))
        return {
            "frames": np.asarray(frames, dtype=np.int32),
            "label_ids": np.asarray(lids, dtype=np.int32),
            "scores": np.asarray(scores, dtype=np.float32),
            "masks": pack_masks(mlist) if mlist else np.zeros((0, (h * w + 7) // 8), dtype=np.uint8),
            "shape": np.asarray([h, w], dtype=np.int32),
            "labels": np.asarray(labels),
            "structural": np.asarray([l in ("floor", "wall", "ceiling") for l in labels], dtype=bool),
        }


class TestMundoBridgeAndPipeline(unittest.TestCase):
    def test_coordinate_roundtrips(self) -> None:
        pts = np.array([[1.5, 2.2, 0.75], [-0.8, 4.1, 2.1]], dtype=np.float64)
        pts_t = mundo_to_three_points(pts, floor_y=-1.3)
        np.testing.assert_allclose(three_to_mundo_points(pts_t, floor_y=-1.3), pts, atol=1e-5)

        c2w = three_camera_to_mundo_c2w([0.6, 0.1, -0.4], yaw_deg=-24.0, pitch_deg=9.5, floor_y=-1.3)
        cam = mundo_c2w_to_three_camera(c2w, K=intrinsics_from_fov(320, 240, 62.0), image_size=(320, 240), floor_y=-1.3)
        np.testing.assert_allclose(cam["position"], [0.6, 0.1, -0.4], atol=1e-4)
        self.assertAlmostEqual(cam["yaw_deg"], -24.0, places=2)
        self.assertAlmostEqual(cam["pitch_deg"], 9.5, places=2)
        self.assertAlmostEqual(cam["fov"], 62.0, delta=0.5)

        box_m = three_pose_to_mundo_box([0.5, -0.8, -2.5], [1.2, 0.75, 0.65], yaw_deg=32.0, floor_y=-1.3)
        pose_t = mundo_box_to_three_pose(box_m, floor_y=-1.3)
        np.testing.assert_allclose(pose_t["center"], [0.5, -0.8, -2.5], atol=1e-4)
        np.testing.assert_allclose(pose_t["size"], [1.2, 0.75, 0.65], atol=1e-4)
        self.assertAlmostEqual(pose_t["yaw_deg"], 32.0, places=2)

    def test_sim3_and_incremental_mask_merge(self) -> None:
        rng = np.random.default_rng(7)
        src = rng.normal(size=(150, 3))
        th = 0.6
        R_gt = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        dst = 1.45 * (src @ R_gt.T) + np.array([0.4, -0.9, 0.2])
        s, R, t = _umeyama_sim3(src, dst)
        self.assertAlmostEqual(s, 1.45, places=5)
        np.testing.assert_allclose(R, R_gt, atol=1e-5)
        np.testing.assert_allclose(t, [0.4, -0.9, 0.2], atol=1e-5)

        m0 = np.zeros((24, 32), dtype=bool)
        m0[4:12, 6:16] = True
        m1 = np.zeros((24, 32), dtype=bool)
        m1[8:18, 12:24] = True
        r0 = _FakeSam3Engine({0: [("desk", m0)]}).segment_frame(np.zeros((24, 32, 3), np.uint8), ["desk"], 0)
        r1 = _FakeSam3Engine({1: [("chair", m1)]}).segment_frame(np.zeros((24, 32, 3), np.uint8), ["chair"], 1)
        merged = merge_mundo_mask_records(r0, r1)
        self.assertEqual(merged["frames"].tolist(), [0, 1])
        self.assertIn("desk", merged["labels"].tolist())
        self.assertIn("chair", merged["labels"].tolist())
        unp = unpack_masks(merged["masks"], tuple(merged["shape"]))
        self.assertTrue(np.array_equal(unp[0], m0) and np.array_equal(unp[1], m1))

    def test_compile_polygonal_scene_with_doorway_and_trajectory(self) -> None:
        try:
            import shapely  # noqa: F401
        except ImportError:
            self.skipTest("shapely not installed in local venv (verified on NPU env)")

        from world_proxy.mundo_vendor.reconstruct.composition.program import compile_program

        scene_frame = {"up": [0.0, 0.0, 1.0], "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0}}
        program = {
            "schema_version": 1,
            "rooms": [
                {
                    "id": "room_1",
                    "label": "Office",
                    "floor_height": 0.0,
                    "ceiling_height": 2.7,
                    "outer": [[-2.5, -1.0], [2.5, -1.0], [2.5, 4.5], [-2.5, 4.5]],
                    "holes": [],
                    "ceiling_holes": [],
                    "thickness": 0.14,
                    "walls": [
                        {"edge": 0, "openings": []},
                        {"edge": 1, "openings": []},
                        {
                            "edge": 2,
                            "openings": [{"start": 0.35, "end": 0.65, "bottom": 0.0, "top": 2.1, "reason": "doorway", "evidence_frames": [0]}],
                        },
                        {"edge": 3, "openings": []},
                    ],
                    "evidence_frames": [0],
                    "reason": "test room",
                }
            ],
            "objects": [
                {
                    "id": "desk_01",
                    "label": "Office Desk",
                    "category": "desk",
                    "extent_scope": "whole",
                    "box": {"translation": [0.0, 2.2, 0.38], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [1.4, 0.7, 0.76]},
                    "orientation_mode": "upright",
                    "parent_id": None,
                    "source_ids": ["rgb_desk"],
                    "support": {"target": "floor:room_1"},
                    "yaw_relation": None,
                    "evidence_views": [{"frame": 0, "bbox": [0.2, 0.4, 0.8, 0.9]}],
                    "reason": "test desk",
                }
            ],
            "structures": [],
            "omissions": [],
            "unresolved": [],
        }
        scene = compile_program(program, scene_frame, "metres", "test_office")
        compiled = compile_mundo_scene_for_three(scene, floor_y=-1.2)
        self.assertIsNotNone(compiled["bg_mesh"])
        self.assertGreater(compiled["bg_num_edges"], 12)
        self.assertIn("desk_01", compiled["entity_meshes"])
        self.assertGreaterEqual(len(compiled["collision_walls"]), 4)
        self.assertEqual(len(compiled["floor_polygons_xz"]), 1)

        K = intrinsics_from_fov(640, 480, 60.0)
        start_c2w = three_camera_to_mundo_c2w([0.0, 0.0, 0.0], 0.0, 0.0, floor_y=-1.2)
        rigs = plan_threejs_camera_rigs(scene, start_c2w, K, floor_y=-1.2, kinds=("dolly_in",), seconds=1.0)
        self.assertEqual(len(rigs), 1)
        self.assertGreater(rigs[0].get("frames", 0), 5)

    def test_incremental_two_frame_pipeline_and_part_reveal(self) -> None:
        try:
            import shapely  # noqa: F401
        except ImportError:
            self.skipTest("shapely not installed in local venv (verified on NPU env)")

        h, w = 120, 160
        rgb1 = np.full((h, w, 3), 180, dtype=np.uint8)
        rgb2 = np.full((h, w, 3), 175, dtype=np.uint8)
        rgb2[:, :40] = 90  # visual difference so not identical RGB

        # Synthesize clean room depth map with floor at y=-1.2 (camera at 0,0,0 looking -Z)
        K = intrinsics_from_fov(w, h, 60.0)
        yy, xx = np.mgrid[0:h, 0:w]
        ray_y = (yy - K[1, 2]) / K[1, 1]  # +down in OpenCV
        floor_d = np.where(ray_y > 0.05, 1.2 / np.maximum(ray_y, 0.05), 5.0)
        depth1 = np.clip(np.minimum(floor_d, 4.5), 0.5, 5.0).astype(np.float32)

        # Desk mask in center of frame at depth 2.2m
        m_desk = np.zeros((h, w), dtype=bool)
        m_desk[50:90, 50:110] = True
        depth1[m_desk] = 2.2
        depth2 = depth1.copy()
        # Frame 2 adds a chair mask on the right at depth 2.4m
        m_chair = np.zeros((h, w), dtype=bool)
        m_chair[55:98, 115:148] = True
        depth2[m_chair] = 2.4

        fake_sam3 = _FakeSam3Engine({0: [("desk", m_desk)], 1: [("desk", m_desk), ("chair", m_chair)]})
        pipe = IncrementalMundoPipeline(
            _OfflineLLM(),
            pi3x_engine=_UnavailableEngine(),
            sam3_engine=fake_sam3,
            boxer_engine=_UnavailableEngine(),
        )
        proxy = WorldProxyState()
        rep1 = asyncio.run(pipe.build_world(proxy, rgb=rgb1, depth=depth1, fov_deg=60.0, supplement=False))
        self.assertEqual(rep1["pipeline_mode"], "mundo_incremental")
        wid1 = proxy.world_id
        self.assertGreaterEqual(len(proxy.entities), 1)
        self.assertGreater(proxy.bg_num_edges, 0)
        self.assertGreater(len(proxy.xyz), 100)

        # Simulate an inferred leg part on the desk, then observe Frame 2
        desk_id = next(iter(proxy.entities))
        proxy.entities[desk_id].description["parts"] = [
            {"name": "desk_top", "shape": "box", "center": [0.0, 0.25, 0.0], "size": [1.0, 0.1, 0.6], "inferred": False},
            {"name": "desk_legs", "shape": "box", "center": [0.0, 0.0, 0.0], "size": [0.9, 0.4, 0.5], "inferred": True},
        ]

        rep2 = asyncio.run(pipe.build_world(proxy, rgb=rgb2, depth=depth2, fov_deg=60.0, supplement=True))
        self.assertEqual(proxy.world_id, wid1)  # World ID persisted!
        self.assertEqual(len(proxy.mundo_rgbs), 2)
        self.assertIn(desk_id, proxy.entities)  # Entity ID persisted!
        self.assertGreaterEqual(len(proxy.entities), 2)  # New chair added!
        # Verify depth reveal check upgrades inferred part
        revealed = _check_part_revealed_in_depth(
            {"center": [0.0, 0.0, 0.0], "size": [0.9, 0.4, 0.5]},
            proxy.entities[desk_id].center,
            proxy.entities[desk_id].yaw_deg,
            proxy.mundo_geometry,
            proxy.floor_y,
        )
        self.assertTrue(revealed)
        self.assertEqual(len(rep2["observation_log"]), 2)

    def test_deepseek_glm_routing_and_proxy_ops(self) -> None:
        from world_proxy.deepseek_agent import DeepSeekV4FlashClient, _extract_json_object

        self.assertEqual(_extract_json_object('```json\n{"ok": true}\n```')["ok"], True)
        cli = DeepSeekV4FlashClient(
            base_url="https://metto-api.com",
            api_key="ds-key",
            glm_api_key="glm-key",
        )
        self.assertEqual(cli.resolve_model("glm-5.3-flash"), "glm-5.3-flash")
        self.assertEqual(cli.resolve_model(""), "deepseek-v4.1-flash")
        self.assertEqual(len(cli.available_models()), 2)

        proxy = WorldProxyState()
        applied = proxy.apply_ops(
            [
                {"op": "spawn_entity", "entity_id": "box_01", "label": "箱子", "size": [0.5, 0.5, 0.5], "center": [0, -0.95, -2.0]},
                {"op": "move_entity", "entity_id": "box_01", "delta": [0.3, 0.0, 0.0]},
            ]
        )
        self.assertEqual([a["status"] for a in applied], ["ok", "ok"])
        self.assertAlmostEqual(proxy.entities["box_01"].center[0], 0.3, places=4)
        self.assertGreater(len(proxy.export_glb_bytes()), 100)
        self.assertGreater(len(proxy.export_ply_bytes()), 40)

    def test_fastapi_endpoints_no_legacy_routes(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from world_proxy.server import create_app
        except ImportError:
            self.skipTest("fastapi not installed locally")

        app = create_app(load_model_on_startup=False)
        with TestClient(app) as client:
            h = client.get("/api/health")
            self.assertEqual(h.status_code, 200)
            hj = h.json()
            self.assertEqual(hj["mode"], "mundo_incremental")
            self.assertIn("mundo_engines", hj)
            self.assertNotIn("npu_sam", hj)
            self.assertNotIn("blender_skill", hj)

            ms = client.get("/api/world/mundo-scene")
            self.assertEqual(ms.status_code, 200)
            self.assertIn("active", ms.json())

            # Legacy routes must be completely gone (404)
            self.assertEqual(client.post("/api/world/demo-incremental").status_code, 404)
            self.assertEqual(client.get("/api/world/blender-script").status_code, 404)


if __name__ == "__main__":
    unittest.main()
