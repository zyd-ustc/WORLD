"""Unit & integration tests for the L1 incremental proxy pipeline, cache, and evaluator."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from world_proxy.bridge import (
    compile_scene_for_three,
    intrinsics_from_fov,
    plan_camera_rigs,
    three_camera_to_world_c2w,
    three_pose_to_world_box,
    three_to_world_points,
    world_box_to_three_pose,
    world_c2w_to_three_camera,
    world_to_three_points,
)
from world_proxy.core.reconstruct.composition.compose import expand_initial_program
from world_proxy.core.reconstruct.proposals.lifting import pack_masks, propose, unpack_masks
from world_proxy.engines import _umeyama_sim3, filter_mask_records, merge_mask_records
from world_proxy.pipeline import (
    PIPELINE_VERSION,
    PipelineConfig,
    WorldPipeline,
    classify_confidence_tier,
)
from world_proxy.proxy_state import WorldProxyState
from world_proxy.scene_cache import (
    discover_cached_scenes,
    export_cache_from_proxy,
    load_scene_cache,
    run_cached_pipeline,
    save_scene_cache,
)


class _OfflineLLM:
    def is_configured(self, model=None) -> bool:
        return False

    def resolve_model(self, model=None) -> str:
        return "deepseek-v4.1-flash"


class _UnavailableEngine:
    def available(self) -> bool:
        return False


class _FakeSegEngine:
    def __init__(self, masks_by_frame: dict[int, list[tuple[str, float, np.ndarray]]]) -> None:
        self._masks = masks_by_frame

    def available(self) -> bool:
        return True

    def segment_frame(self, rgb, categories, frame_idx=0, threshold=0.35, target_hw=None):
        h, w = target_hw or rgb.shape[:2]
        entries = self._masks.get(int(frame_idx), [])
        labels = list(dict.fromkeys([c for c, _, _ in entries] + ["floor", "wall", "ceiling"]))
        lab_to_i = {l: i for i, l in enumerate(labels)}
        frames, lids, scores, mlist = [], [], [], []
        for cat, sc, m in entries:
            frames.append(int(frame_idx))
            lids.append(lab_to_i[cat])
            scores.append(float(sc))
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


class TestL1Pipeline(unittest.TestCase):
    def test_coordinate_roundtrips(self) -> None:
        pts = np.array([[1.5, 2.2, 0.75], [-0.8, 4.1, 2.1]], dtype=np.float64)
        pts_t = world_to_three_points(pts, floor_y=-1.3)
        np.testing.assert_allclose(three_to_world_points(pts_t, floor_y=-1.3), pts, atol=1e-5)

        c2w = three_camera_to_world_c2w([0.6, 0.1, -0.4], yaw_deg=-24.0, pitch_deg=9.5, floor_y=-1.3)
        cam = world_c2w_to_three_camera(c2w, K=intrinsics_from_fov(320, 240, 62.0), image_size=(320, 240), floor_y=-1.3)
        np.testing.assert_allclose(cam["position"], [0.6, 0.1, -0.4], atol=1e-4)
        self.assertAlmostEqual(cam["yaw_deg"], -24.0, places=2)
        self.assertAlmostEqual(cam["pitch_deg"], 9.5, places=2)
        self.assertAlmostEqual(cam["fov"], 62.0, delta=0.5)

        box_w = three_pose_to_world_box([0.5, -0.8, -2.5], [1.2, 0.75, 0.65], yaw_deg=32.0, floor_y=-1.3)
        pose_t = world_box_to_three_pose(box_w, floor_y=-1.3)
        np.testing.assert_allclose(pose_t["center"], [0.5, -0.8, -2.5], atol=1e-4)
        np.testing.assert_allclose(pose_t["size"], [1.2, 0.75, 0.65], atol=1e-4)
        self.assertAlmostEqual(pose_t["yaw_deg"], 32.0, places=2)

    def test_sim3_and_mask_filtering(self) -> None:
        rng = np.random.default_rng(7)
        src = rng.normal(size=(150, 3))
        th = 0.6
        R_gt = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        dst = 1.45 * (src @ R_gt.T) + np.array([0.4, -0.9, 0.2])
        s, R, t = _umeyama_sim3(src, dst)
        self.assertAlmostEqual(s, 1.45, places=5)
        np.testing.assert_allclose(R, R_gt, atol=1e-5)
        np.testing.assert_allclose(t, [0.4, -0.9, 0.2], atol=1e-5)

        h, w = 100, 120
        m_desk = np.zeros((h, w), dtype=bool)
        m_desk[20:60, 20:80] = True  # 2400 px
        m_dup = m_desk.copy()  # synonym duplicate
        m_tiny = np.zeros((h, w), dtype=bool)
        m_tiny[5:13, 5:15] = True  # 80 px (dropped by area)
        m_low = np.zeros((h, w), dtype=bool)
        m_low[65:95, 10:40] = True  # 900 px (dropped by score)
        m_floor = np.zeros((h, w), dtype=bool)
        m_floor[85:100, 0:120] = True  # structural (must always be kept!)

        rec = _FakeSegEngine(
            {
                0: [
                    ("desk", 0.91, m_desk),
                    ("table", 0.72, m_dup),
                    ("box", 0.80, m_tiny),
                    ("lamp", 0.41, m_low),
                    ("floor", 0.30, m_floor),
                ]
            }
        ).segment_frame(np.zeros((h, w, 3), np.uint8), ["desk", "table", "box", "lamp"], 0)
        filtered, stats = filter_mask_records(
            rec, min_score=0.48, min_area_ratio=0.0025, min_pixels=200, max_per_category=8, nms_iou=0.65
        )
        self.assertIsNotNone(filtered)
        self.assertEqual(stats["dropped_score"], 1)
        self.assertEqual(stats["dropped_area"], 1)
        self.assertEqual(stats["dropped_nms"], 1)
        kept_labels = [str(filtered["labels"][lid]) for lid in filtered["label_ids"].tolist()]
        self.assertEqual(sorted(kept_labels), ["desk", "floor"])

        # Mask merge across frames
        rec2 = _FakeSegEngine({1: [("chair", 0.85, m_low)]}).segment_frame(np.zeros((h, w, 3), np.uint8), ["chair"], 1)
        merged = merge_mask_records(filtered, rec2)
        self.assertEqual(merged["frames"].tolist(), [0, 0, 1])
        unp = unpack_masks(merged["masks"], tuple(merged["shape"]))
        self.assertEqual(len(unp), 3)

    def test_expand_initial_program_preserves_support_bug3(self) -> None:
        K = intrinsics_from_fov(160, 120, 60.0).astype(np.float32)
        geo = {
            "K": K[None, ...],
            "c2w": three_camera_to_world_c2w([0, 0, 0], 0.0, 0.0, -1.2).astype(np.float32)[None, ...],
            "depth": np.full((1, 120, 160), 2.5, dtype=np.float32),
            "confidence": np.ones((1, 120, 160), dtype=np.float32),
            "valid": np.ones((1, 120, 160), dtype=bool),
        }
        seed = {
            "scene_frame": {"up": [0.0, 0.0, 1.0], "floor_plane": {"normal": [0.0, 0.0, 1.0], "offset": 0.0}},
            "objects": [],
        }
        prog = {
            "schema_version": 1,
            "rooms": [{"id": "room_main"}],
            "objects": [
                {
                    "id": "desk_01",
                    "label": "desk",
                    "category": "desk",
                    "source_ids": ["rgb_desk"],
                    "box": {"translation": [0.0, 2.5, 0.4], "rotation": [1.0, 0.0, 0.0, 0.0], "scale": [1.2, 0.6, 0.8]},
                    "support": {"target": "floor:room_main"},
                    "yaw_relation": None,
                    "evidence_views": [{"frame": 0, "bbox": [0.2, 0.3, 0.8, 0.9]}],
                    "reason": "desk",
                }
            ],
            "structures": [],
            "omissions": [],
            "unresolved": [],
        }
        expanded_keep = expand_initial_program(prog, seed, geo, preserve_support=True)
        self.assertEqual(expanded_keep["objects"][0]["support"]["target"], "floor:room_main")
        expanded_wipe = expand_initial_program(prog, seed, geo, preserve_support=False)
        self.assertIsNone(expanded_wipe["objects"][0]["support"]["target"])

    def test_five_level_confidence_tiers(self) -> None:
        self.assertEqual(
            classify_confidence_tier(
                supporting_views=2,
                score_info={"coverage": 0.82, "tightness": 0.55, "points_inside": 0.78},
                has_wall_penetration=False,
                is_inferred_only=False,
            ),
            "known",
        )
        # Single view is NEVER promoted to known
        self.assertEqual(
            classify_confidence_tier(
                supporting_views=1,
                score_info={"coverage": 0.95, "tightness": 0.90, "points_inside": 0.95},
                has_wall_penetration=False,
                is_inferred_only=False,
            ),
            "coarse",
        )
        self.assertEqual(
            classify_confidence_tier(
                supporting_views=0,
                score_info=None,
                has_wall_penetration=False,
                is_inferred_only=True,
            ),
            "inferred",
        )
        self.assertEqual(
            classify_confidence_tier(
                supporting_views=0,
                score_info=None,
                has_wall_penetration=False,
                is_inferred_only=False,
                is_generated=True,
            ),
            "generated",
        )
        self.assertEqual(
            classify_confidence_tier(
                supporting_views=0,
                score_info=None,
                has_wall_penetration=False,
                is_inferred_only=False,
            ),
            "unknown",
        )

    def test_visibility_aware_min_views_keeps_new_exploration_drops_ghost(self) -> None:
        from eval.eval_l1_proxy import build_synthetic_benchmark_scenes

        s2 = next(s for s in build_synthetic_benchmark_scenes() if s.scene_id == "synth_multiview_explore")
        rec = s2.raw_masks
        assert rec is not None
        non_struct = ~rec["structural"][rec["label_ids"]]
        idx = np.flatnonzero(non_struct)
        unpacked = unpack_masks(rec["masks"][idx], tuple(rec["shape"]))

        objs_vis, _ = propose(
            rec["frames"][idx],
            rec["label_ids"][idx],
            rec["scores"][idx],
            unpacked,
            [str(x) for x in rec["labels"]],
            s2.geometry,
            min_views=2,
            visibility_aware=True,
        )
        cats_vis = sorted(o["category"] for o in objs_vis)
        # Ghost "box" (covisible in frames 0 & 1, detected only in 1) MUST be dropped;
        # Newly explored "cabinet" (only in frame 2 frustum) MUST be kept!
        self.assertEqual(cats_vis, ["cabinet", "chair", "desk"])
        cab = next(o for o in objs_vis if o["category"] == "cabinet")
        self.assertEqual(cab["supporting_views"], 1)
        self.assertEqual(len(cab["covisible_views"]), 1)

    def test_scene_cache_roundtrip_and_ablation_runner(self) -> None:
        try:
            import shapely  # noqa: F401
        except ImportError:
            self.skipTest("shapely not installed in local env (verified on NPU env)")

        from eval.eval_l1_proxy import build_synthetic_benchmark_scenes, evaluate_proxy

        scenes = build_synthetic_benchmark_scenes()
        with tempfile.TemporaryDirectory(prefix="world_cache_test_") as tmp:
            base = Path(tmp)
            for sc in scenes:
                save_scene_cache(base / sc.scene_id, sc)
            found = discover_cached_scenes(base)
            self.assertEqual(len(found), len(scenes))

            loaded_s1 = load_scene_cache(base / "synth_single_clutter")
            proxy_raw, rep_raw = run_cached_pipeline(loaded_s1, PipelineConfig.raw_baseline())
            proxy_l1, rep_l1 = run_cached_pipeline(loaded_s1, PipelineConfig.l1_clean())
            m_raw = evaluate_proxy(proxy_raw, rep_raw, loaded_s1)
            m_l1 = evaluate_proxy(proxy_l1, rep_l1, loaded_s1)

            self.assertGreater(m_raw["entity_count"], m_l1["entity_count"])
            self.assertEqual(m_l1["entity_count"], 2)
            self.assertGreater(m_l1["f1"], m_raw["f1"])
            # Single-view l1_clean must NOT claim any entity is 'known'
            self.assertEqual(m_l1["tier_counts"].get("known", 0), 0)

            # Outdoor carving bug fix check (raw_baseline drops carve -> 0; l1_clean applies carve -> >= 1)
            loaded_s3 = load_scene_cache(base / "synth_outdoor_carve")
            _, rep_s3_raw = run_cached_pipeline(loaded_s3, PipelineConfig.raw_baseline())
            proxy_s3_l1, rep_s3_l1 = run_cached_pipeline(loaded_s3, PipelineConfig.l1_clean())
            self.assertEqual(rep_s3_raw["scene_diagnostics"]["carved_count"], 0)
            self.assertGreaterEqual(rep_s3_l1["scene_diagnostics"]["carved_count"], 1)

            # Export directly from WorldProxyState
            exp_dir = export_cache_from_proxy(proxy_s3_l1, base / "reexported", scene_id="reexported")
            reloaded = load_scene_cache(exp_dir)
            self.assertEqual(reloaded.scene_id, "reexported")
            self.assertEqual(len(reloaded.rgbs), 2)

    def test_p1_global_axis_support_graph_and_contour_fit(self) -> None:
        try:
            import shapely  # noqa: F401
        except ImportError:
            self.skipTest("shapely not installed in local env (verified on NPU env)")

        from eval.eval_l1_proxy import build_synthetic_benchmark_scenes, evaluate_proxy
        from world_proxy.core.reconstruct.geometry.axis import (
            category_snap_deg,
            estimate_scene_axis,
            nearest_axis_delta_rad,
            snap_box_to_axes,
        )
        from world_proxy.support_graph import solve_support_graph

        # 1. Category snap rules: furniture snaps, free-yaw categories stay free
        self.assertGreater(category_snap_deg("desk"), 0.0)
        self.assertEqual(category_snap_deg("potted plant"), 0.0)
        self.assertEqual(category_snap_deg("tree"), 0.0)
        self.assertEqual(category_snap_deg("person"), 0.0)

        # 2. Global Scene Axis estimation on 14 deg rotated room
        s4 = next(s for s in build_synthetic_benchmark_scenes() if s.scene_id == "synth_p1_axis_support")
        axis = estimate_scene_axis(s4.geometry, masks=s4.raw_masks)
        self.assertGreater(axis["confidence"], 0.4)
        err_deg = abs(math.degrees(nearest_axis_delta_rad(math.radians(14.0), axis["axes_rad"])))
        self.assertLess(err_deg, 2.0)

        # 3. Direct Support Graph check (monitor -> desk, occluded cabinet -> floor extended preserving top, poster -> free)
        raw_state = {
            "program": {
                "schema_version": 1,
                "rooms": [{"id": "room_main", "floor_height": 0.0, "outer": [[-3, -1], [3, -1], [3, 5], [-3, 5]]}],
                "objects": [
                    {
                        "id": "desk_01",
                        "category": "desk",
                        "box": {"translation": [0.0, 2.5, 0.38], "rotation": [1, 0, 0, 0], "scale": [1.4, 0.7, 0.76]},
                        "support": {"target": None},
                    },
                    {
                        "id": "monitor_01",
                        "category": "monitor",
                        "box": {"translation": [0.0, 2.5, 1.05], "rotation": [1, 0, 0, 0], "scale": [0.5, 0.16, 0.40]},
                        "support": {"target": None},
                    },
                    {
                        "id": "cabinet_01",
                        "category": "cabinet",
                        "box": {"translation": [1.5, 2.5, 0.75], "rotation": [1, 0, 0, 0], "scale": [0.7, 0.5, 0.90]},
                        "support": {"target": None},
                    },
                    {
                        "id": "poster_01",
                        "category": "poster",
                        "box": {"translation": [0.0, 4.8, 1.6], "rotation": [1, 0, 0, 0], "scale": [0.8, 0.05, 0.6]},
                        "support": {"target": None},
                    },
                ],
            }
        }
        solved, s_rep = solve_support_graph(raw_state, extend_occluded_base=True)
        objs = {o["id"]: o for o in solved["program"]["objects"]}
        self.assertEqual(objs["desk_01"]["support"]["target"], "floor:room_main")
        self.assertEqual(objs["monitor_01"]["support"]["target"], "desk_01")
        self.assertEqual(objs["cabinet_01"]["support"]["target"], "floor:room_main")
        # Cabinet top preserved at 1.20m while bottom extended to 0.0m -> scale_z = 1.20m
        self.assertAlmostEqual(objs["cabinet_01"]["box"]["scale"][2], 1.20, places=3)
        self.assertAlmostEqual(objs["cabinet_01"]["box"]["translation"][2], 0.60, places=3)
        self.assertIsNone(objs["poster_01"]["support"]["target"])
        self.assertEqual(len(s_rep["extended_bases"]), 1)

        # 4. Full B -> C -> D0 ablation on Scene 4
        p_b, rep_b = run_cached_pipeline(s4, PipelineConfig.l1_clean())
        p_c, rep_c = run_cached_pipeline(s4, PipelineConfig.l1_axis_support())
        p_d0, rep_d0 = run_cached_pipeline(s4, PipelineConfig.l1_p1())

        m_b = evaluate_proxy(p_b, rep_b, s4)
        m_c = evaluate_proxy(p_c, rep_c, s4)
        m_d0 = evaluate_proxy(p_d0, rep_d0, s4)

        # C slashes yaw alignment error & support gap vs B
        self.assertLess(m_c["yaw_align_median_deg"], 2.0)
        self.assertGreater(m_b["yaw_align_median_deg"], m_c["yaw_align_median_deg"] + 5.0)
        self.assertLess(m_c["support_gap_median_cm"], 0.5)
        self.assertGreater(m_b["support_gap_median_cm"], 5.0)

        # Free-yaw potted plant must NOT be snapped to 14 deg room axis!
        plant_c = next(e for e in p_c.entities.values() if "plant" in e.semantic)
        self.assertAlmostEqual(plant_c.yaw_deg, 49.0, delta=3.0)

        # Monitor must be physically supported by desk in C & D0
        mon_d0 = next(e for e in p_d0.entities.values() if e.semantic == "monitor")
        self.assertIn("desk", mon_d0.supported_by)

        # D0 contour alignment improves IoU over C (or accepts >= 1 contour refinement)
        self.assertGreaterEqual(m_d0["contour_accepted"], 1)
        self.assertGreater(m_d0["source_mask_iou"], m_c["source_mask_iou"])
        self.assertGreaterEqual(m_d0["heldout_mask_iou"], m_c["heldout_mask_iou"])

    def test_compile_polygonal_scene_and_incremental_l1_pipeline(self) -> None:
        try:
            import shapely  # noqa: F401
        except ImportError:
            self.skipTest("shapely not installed in local env (verified on NPU env)")

        from world_proxy.core.reconstruct.composition.program import compile_program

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
        compiled = compile_scene_for_three(scene, floor_y=-1.2)
        self.assertIsNotNone(compiled["bg_mesh"])
        self.assertGreater(compiled["bg_num_edges"], 12)
        self.assertIn("desk_01", compiled["entity_meshes"])
        self.assertGreaterEqual(len(compiled["collision_walls"]), 4)
        self.assertEqual(len(compiled["floor_polygons_xz"]), 1)

        K = intrinsics_from_fov(640, 480, 60.0)
        start_c2w = three_camera_to_world_c2w([0.0, 0.0, 0.0], 0.0, 0.0, floor_y=-1.2)
        rigs = plan_camera_rigs(scene, start_c2w, K, floor_y=-1.2, kinds=("dolly_in",), seconds=1.0)
        self.assertEqual(len(rigs), 1)
        self.assertEqual(rigs[0]["rig_id"], "rig_dolly_in")
        self.assertGreater(rigs[0].get("frames", 0), 5)

        # Two-frame incremental pipeline check (L1: no parts!)
        h, w = 120, 160
        rgb1 = np.full((h, w, 3), 180, dtype=np.uint8)
        rgb2 = np.full((h, w, 3), 175, dtype=np.uint8)
        rgb2[:, :40] = 90
        K_s = intrinsics_from_fov(w, h, 60.0)
        yy, xx = np.mgrid[0:h, 0:w]
        ray_y = (yy - K_s[1, 2]) / K_s[1, 1]
        floor_d = np.where(ray_y > 0.05, 1.2 / np.maximum(ray_y, 0.05), 5.0)
        depth1 = np.clip(np.minimum(floor_d, 4.5), 0.5, 5.0).astype(np.float32)
        m_desk = np.zeros((h, w), dtype=bool)
        m_desk[45:92, 45:115] = True
        depth1[m_desk] = 2.2
        depth2 = depth1.copy()

        fake_seg = _FakeSegEngine({0: [("desk", 0.92, m_desk)], 1: [("desk", 0.93, m_desk)]})
        pipe = WorldPipeline(
            _OfflineLLM(),
            geo_engine=_UnavailableEngine(),
            seg_engine=fake_seg,
            box_engine=_UnavailableEngine(),
            config=PipelineConfig.l1_clean(),
        )
        proxy = WorldProxyState()
        rep1 = asyncio.run(pipe.build_world(proxy, rgb=rgb1, depth=depth1, fov_deg=60.0, supplement=False))
        self.assertEqual(rep1["pipeline_mode"], "l1_incremental")
        self.assertEqual(rep1["harness_version"], PIPELINE_VERSION)
        desk_ent = next(iter(proxy.entities.values()))
        self.assertEqual(desk_ent.confidence_tier, "coarse")
        self.assertNotIn("parts", desk_ent.description or {})

        rep2 = asyncio.run(pipe.build_world(proxy, rgb=rgb2, depth=depth2, fov_deg=60.0, supplement=True))
        self.assertEqual(len(rep2["observation_log"]), 2)
        self.assertEqual(len(proxy.scene_rgbs), 2)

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
        self.assertGreater(len(proxy.export_ply_bytes()), 40)

    def test_fastapi_endpoints(self) -> None:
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
            self.assertEqual(hj["mode"], "l1_incremental")
            self.assertEqual(hj["preset"], "l1_p1")
            self.assertIn("engines", hj)

            sc = client.get("/api/world/scene")
            self.assertEqual(sc.status_code, 200)
            self.assertIn("active", sc.json())

            # Legacy routes removed
            self.assertEqual(client.get("/api/world/mundo-scene").status_code, 404)
            self.assertEqual(client.post("/api/world/demo-incremental").status_code, 404)


if __name__ == "__main__":
    unittest.main()
