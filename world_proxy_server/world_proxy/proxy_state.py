"""Unified Compositional World Proxy State (360-Degree Watertight Meshes + Point Cloud Fallback).

Architecture:
- Layer 0 (Background): Smooth continuous watertight background triangle mesh (``bg_mesh``)
  plus inpainted background point cloud (``xyz``, ``rgb``) for A/B comparison.
- Layer 1..K (Entities): Independent 3D entity layers, each owning:
  - ``mesh``: Watertight 360-degree triangle mesh (from Hunyuan3D-2mini-turbo on npu:2 or projective box mesh)
  - ``local_xyz`` / ``local_rgb``: Segmented 3D point cluster
  - Exact transform (``center``, ``yaw_deg``, ``scale``), semantic ID, and 60 FPS behavior.
- Direct multi-node ``.glb`` export for Blender + ``.ply`` export for Brush.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import math
import time
from typing import Any
import uuid

import numpy as np

from .mesh_builder import (
    MeshData,
    build_watertight_box_mesh,
    export_scene_glb_bytes,
)


@dataclass
class ProxyEntity:
    entity_id: str
    label: str
    semantic: str = "object"
    proxy_role: str = "fine"
    shape_type: str = "organic"
    center: list[float] = field(default_factory=lambda: [0.0, 0.0, -2.0])
    size: list[float] = field(default_factory=lambda: [0.6, 0.6, 0.6])
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    yaw_deg: float = 0.0
    color: list[int] = field(default_factory=lambda: [80, 180, 255])
    supported_by: str = "floor"
    behavior: dict[str, Any] = field(default_factory=lambda: {"type": "none"})
    visible: bool = True
    semantic_id: int = 1
    bbox_norm: list[int] | None = None
    mesh_method: str = "none"  # "coarse_volume" | "parametric_360" | "watertight_box" | "none"
    confidence_tier: str = "coarse"  # "exact" | "coarse" | "unknown"
    zone: str = "zone_1_adjacent"  # "zone_0_measured" | "zone_1_adjacent" | "zone_2_frontier"
    is_movable: bool = True
    evidence_refs: list[str] = field(default_factory=list)
    local_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    local_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))
    mesh: MeshData | None = None
    entity_mask: np.ndarray | None = None
    description: dict[str, Any] | None = None
    # Mundo-aligned crisp crease edges (local Three.js Y-up segments) and diagnostics
    edges_f32_b64: str = ""
    num_edges: int = 0
    mundo_box: dict[str, Any] | None = None
    mundo_score: dict[str, Any] | None = None

    def _transform_points(self, pts_local: np.ndarray) -> np.ndarray:
        if len(pts_local) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        pts = pts_local * np.asarray(self.scale, dtype=np.float32)[None, :]
        if abs(self.yaw_deg) > 1e-4:
            rad = math.radians(self.yaw_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            rx = pts[:, 0] * ca + pts[:, 2] * sa
            rz = -pts[:, 0] * sa + pts[:, 2] * ca
            pts = np.stack([rx, pts[:, 1], rz], axis=-1)
        return (pts + np.asarray(self.center, dtype=np.float32)[None, :]).astype(np.float32)

    def world_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return world-space points (preferring 360-degree mesh vertices when available)."""
        if self.mesh is not None and len(self.mesh.vertices) > 0:
            return self._transform_points(self.mesh.vertices), self.mesh.colors
        if len(self.local_xyz) > 0:
            return self._transform_points(self.local_xyz), self.local_rgb
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    def to_metadata_dict(self) -> dict[str, Any]:
        parts = (self.description or {}).get("parts") or []
        observed_parts = [str(p.get("name", "")) for p in parts if not p.get("inferred")]
        inferred_parts = [str(p.get("name", "")) for p in parts if p.get("inferred")]
        return {
            "entity_id": self.entity_id,
            "label": self.label,
            "semantic": self.semantic,
            "proxy_role": self.proxy_role,
            "shape_type": self.shape_type,
            "center": [round(float(v), 4) for v in self.center],
            "size": [round(float(v), 4) for v in self.size],
            "scale": [round(float(v), 4) for v in self.scale],
            "yaw_deg": round(float(self.yaw_deg), 2),
            "color": [int(c) for c in self.color],
            "supported_by": self.supported_by,
            "behavior": self.behavior,
            "visible": bool(self.visible),
            "semantic_id": int(self.semantic_id),
            "bbox_norm": self.bbox_norm,
            "num_points": int(len(self.local_xyz)),
            "mesh_method": self.mesh_method,
            "confidence_tier": self.confidence_tier,
            "zone": self.zone,
            "is_movable": bool(self.is_movable),
            "evidence_refs": list(self.evidence_refs),
            "description": self.description,
            "observed_parts": observed_parts,
            "inferred_parts": inferred_parts,
            "has_inferred_parts": bool(inferred_parts),
            "num_faces": int(len(self.mesh.faces)) if self.mesh is not None else 0,
            "num_edges": int(self.num_edges),
            "mundo_score": self.mundo_score,
        }

    def to_frontend_dict(self) -> dict[str, Any]:
        d = self.to_metadata_dict()
        if len(self.local_xyz) > 0:
            d["local_xyz_f32_b64"] = base64.b64encode(
                np.ascontiguousarray(self.local_xyz, dtype="<f4").tobytes()
            ).decode("ascii")
            d["local_rgb_u8_b64"] = base64.b64encode(
                np.ascontiguousarray(self.local_rgb, dtype=np.uint8).tobytes()
            ).decode("ascii")
        else:
            d["local_xyz_f32_b64"] = ""
            d["local_rgb_u8_b64"] = ""
        d["mesh"] = self.mesh.to_frontend_dict() if self.mesh is not None else None
        d["edges_f32_b64"] = self.edges_f32_b64
        return d


def _semantic_color_from_id(sem_id: int) -> list[int]:
    palette = [
        [56, 189, 248],
        [251, 113, 133],
        [52, 211, 153],
        [251, 191, 36],
        [192, 132, 252],
        [251, 146, 60],
        [45, 212, 191],
        [244, 114, 182],
    ]
    return list(palette[(sem_id - 1) % len(palette)])


def _points_in_obb(
    xyz: np.ndarray,
    center: list[float],
    size: list[float],
    yaw_deg: float,
) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((0,), dtype=bool)
    c = np.asarray(center, dtype=np.float32)
    half = np.asarray(size, dtype=np.float32) * 0.5
    rel = xyz - c[None, :]
    if abs(yaw_deg) > 1e-4:
        rad = math.radians(-yaw_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        rx = rel[:, 0] * ca - rel[:, 2] * sa
        rz = rel[:, 0] * sa + rel[:, 2] * ca
        rel = np.stack([rx, rel[:, 1], rz], axis=-1)
    return (
        (np.abs(rel[:, 0]) <= half[0])
        & (np.abs(rel[:, 1]) <= half[1])
        & (np.abs(rel[:, 2]) <= half[2])
    )


class WorldProxyState:
    """In-memory compositional World Proxy: Layer 0 Mesh/Points + Layer 1..K 360-degree Entity Meshes."""

    def __init__(self) -> None:
        self.world_id: str = uuid.uuid4().hex[:12]
        self.version: int = 0
        self.updated_at: float = time.time()
        self.source_prompt: str = ""
        self.source_rgb: np.ndarray | None = None
        self.source_revision: int = 0
        self.fov_deg: float = 60.0
        self.camera_pitch_deg: float = 0.0
        self.compositional: bool = False
        self.seg_overlay_b64: str | None = None
        # Layer 0: background point cloud + continuous watertight surface mesh
        self.xyz: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self.rgb: np.ndarray = np.zeros((0, 3), dtype=np.uint8)
        self.point_entity_ids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.confidence: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.bg_mesh: MeshData | None = None
        self.bg_edges_f32_b64: str = ""
        self.bg_num_edges: int = 0
        self.collision_walls: list[dict[str, Any]] = []
        self.floor_polygons_xz: list[list[list[float]]] = []
        self.room_shell_spec: dict[str, Any] | None = None
        self.harness_report: dict[str, Any] | None = None
        # Persistent incremental Mundo reconstruction state (Z-up canonical frame)
        self.mundo_rgbs: list[np.ndarray] = []
        self.mundo_geometry: dict[str, np.ndarray] | None = None
        self.mundo_masks: dict[str, Any] | None = None
        self.mundo_boxer_boxes: list[dict[str, Any]] = []
        self.mundo_plan: dict[str, Any] | None = None
        self.mundo_scene_frame: dict[str, Any] | None = None
        self.mundo_program: dict[str, Any] | None = None
        self.mundo_contract: dict[str, Any] | None = None
        self.mundo_understanding: dict[str, Any] | None = None
        self.mundo_scene: dict[str, Any] | None = None
        self.mundo_diagnostics: dict[str, Any] | None = None
        self.mundo_camera_rigs: list[dict[str, Any]] = []
        # Layer 1..K: independent entities
        self.entities: dict[str, ProxyEntity] = {}
        self.entity_update_status: dict[str, str] = {}
        self._next_sem_id: int = 1
        self.floor_y: float = -1.2
        self.default_camera: dict[str, Any] = {
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "fov": 60.0,
        }
        self.observation_frames: list[dict[str, Any]] = []
        self.edit_history: list[dict[str, Any]] = []

    def reset_from_pointcloud(
        self,
        xyz: np.ndarray,
        rgb: np.ndarray,
        confidence: np.ndarray | None = None,
        prompt: str = "",
        fov_deg: float = 60.0,
        compositional: bool = False,
        seg_overlay_b64: str | None = None,
        bg_mesh: MeshData | None = None,
        source_rgb: np.ndarray | None = None,
        world_id: str | None = None,
    ) -> None:
        self.world_id = world_id or uuid.uuid4().hex[:12]
        self.xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
        self.rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
        n = len(self.xyz)
        self.point_entity_ids = np.zeros((n,), dtype=np.int32)
        self.confidence = (
            np.asarray(confidence, dtype=np.float32).reshape(-1)
            if confidence is not None
            else np.ones((n,), dtype=np.float32)
        )
        self.bg_mesh = bg_mesh
        self.source_rgb = source_rgb
        self.source_revision = time.time_ns()
        self.fov_deg = float(fov_deg)
        self.entities = {}
        self.entity_update_status = {}
        self._next_sem_id = 1
        self.source_prompt = prompt
        self.compositional = compositional
        self.seg_overlay_b64 = seg_overlay_b64
        self.edit_history = []
        self.floor_y = float(np.percentile(self.xyz[:, 1], 5)) if n > 0 else -1.2
        self.camera_pitch_deg = 0.0
        self.default_camera = {
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "pitch_deg": 0.0,
            "fov": float(fov_deg),
        }
        if world_id is None:
            self.observation_frames = []
            self.mundo_rgbs = []
            self.mundo_geometry = None
            self.mundo_masks = None
            self.mundo_boxer_boxes = []
            self.mundo_plan = None
            self.mundo_scene_frame = None
            self.mundo_program = None
            self.mundo_contract = None
            self.mundo_understanding = None
            self.mundo_scene = None
            self.mundo_diagnostics = None
            self.mundo_camera_rigs = []
        self.bg_edges_f32_b64 = ""
        self.bg_num_edges = 0
        self.collision_walls = []
        self.floor_polygons_xz = []
        self.version += 1
        self.updated_at = time.time()

    def register_segmented_entity(
        self,
        entity_id: str,
        label: str,
        semantic: str,
        shape_type: str,
        supported_by: str,
        world_xyz: np.ndarray,
        world_rgb: np.ndarray,
        color: list[int] | None = None,
        bbox_norm: list[int] | None = None,
        mesh: MeshData | None = None,
        mesh_method: str = "none",
        entity_mask: np.ndarray | None = None,
    ) -> ProxyEntity:
        sem_id = self._next_sem_id
        self._next_sem_id += 1
        pts = np.asarray(world_xyz, dtype=np.float32).reshape(-1, 3)
        cols = np.asarray(world_rgb, dtype=np.uint8).reshape(-1, 3)

        if len(pts) > 0:
            p_lo = np.percentile(pts, 3, axis=0)
            p_hi = np.percentile(pts, 97, axis=0)
            center = ((p_lo + p_hi) * 0.5).astype(np.float32)
            size = np.maximum(p_hi - p_lo, 0.08).astype(np.float32)
            local_xyz = (pts - center[None, :]).astype(np.float32)
        else:
            center = np.array([0.0, self.floor_y + 0.4, -2.5], dtype=np.float32)
            size = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            local_xyz = np.zeros((0, 3), dtype=np.float32)

        ent = ProxyEntity(
            entity_id=entity_id,
            label=label,
            semantic=semantic,
            proxy_role="fine",
            shape_type=shape_type,
            center=center.tolist(),
            size=size.tolist(),
            scale=[1.0, 1.0, 1.0],
            yaw_deg=0.0,
            color=color or _semantic_color_from_id(sem_id),
            supported_by=supported_by,
            behavior={"type": "none"},
            visible=True,
            semantic_id=sem_id,
            bbox_norm=bbox_norm,
            mesh_method=mesh_method,
            local_xyz=local_xyz,
            local_rgb=cols,
            mesh=mesh,
            entity_mask=entity_mask,
        )
        self.entities[entity_id] = ent
        self.version += 1
        self.updated_at = time.time()
        return ent

    def append_points(
        self,
        xyz: np.ndarray,
        rgb: np.ndarray,
        confidence: np.ndarray | None = None,
        max_points: int = 120_000,
    ) -> int:
        new_xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
        new_rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
        n_new = len(new_xyz)
        if n_new == 0:
            return 0
        new_conf = (
            np.asarray(confidence, dtype=np.float32).reshape(-1)
            if confidence is not None
            else np.ones((n_new,), dtype=np.float32)
        )
        new_eid = np.zeros((n_new,), dtype=np.int32)
        self.xyz = np.concatenate([self.xyz, new_xyz], axis=0)
        self.rgb = np.concatenate([self.rgb, new_rgb], axis=0)
        self.confidence = np.concatenate([self.confidence, new_conf], axis=0)
        self.point_entity_ids = np.concatenate([self.point_entity_ids, new_eid], axis=0)

        if len(self.xyz) > max_points:
            idx = np.linspace(0, len(self.xyz) - 1, max_points, dtype=np.int64)
            self.xyz = self.xyz[idx]
            self.rgb = self.rgb[idx]
            self.confidence = self.confidence[idx]
            self.point_entity_ids = self.point_entity_ids[idx]

        self.version += 1
        self.updated_at = time.time()
        return n_new

    def total_entity_points(self) -> int:
        return sum(len(e.local_xyz) for e in self.entities.values() if e.visible)

    def total_mesh_faces(self) -> int:
        bg_f = len(self.bg_mesh.faces) if self.bg_mesh is not None else 0
        ent_f = sum(len(e.mesh.faces) for e in self.entities.values() if e.visible and e.mesh is not None)
        return int(bg_f + ent_f)

    def scene_stats(self) -> dict[str, Any]:
        bg_n = int(len(self.xyz))
        ent_n = self.total_entity_points()
        if bg_n == 0 and ent_n == 0:
            return {
                "num_points": 0,
                "bg_points": 0,
                "entity_points": 0,
                "total_faces": self.total_mesh_faces(),
                "compositional": self.compositional,
                "floor_y": self.floor_y,
                "bounds_min": [-2.0, -1.2, -5.0],
                "bounds_max": [2.0, 2.0, 1.0],
                "num_entities": len(self.entities),
                "source_prompt": self.source_prompt,
            }
        sample_pts = self.xyz if bg_n > 0 else np.concatenate([e.world_points()[0] for e in self.entities.values() if len(e.world_points()[0]) > 0], axis=0)
        b_min = np.percentile(sample_pts, 2, axis=0).round(3).tolist()
        b_max = np.percentile(sample_pts, 98, axis=0).round(3).tolist()
        return {
            "num_points": bg_n + ent_n,
            "bg_points": bg_n,
            "entity_points": ent_n,
            "total_faces": self.total_mesh_faces(),
            "compositional": self.compositional,
            "floor_y": round(self.floor_y, 3),
            "bounds_min": b_min,
            "bounds_max": b_max,
            "num_entities": len(self.entities),
            "source_prompt": self.source_prompt,
        }

    def world_summary_for_agent(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "scene_stats": self.scene_stats(),
            "entities": [e.to_metadata_dict() for e in self.entities.values()],
        }

    def apply_ops(self, ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
        applied: list[dict[str, Any]] = []
        for raw in ops:
            if not isinstance(raw, dict):
                continue
            op_name = str(raw.get("op", "")).strip().lower()
            try:
                if op_name == "spawn_entity":
                    eid = str(raw.get("entity_id") or f"entity_{self._next_sem_id:02d}")
                    sem_id = self.entities[eid].semantic_id if eid in self.entities else self._next_sem_id
                    if eid not in self.entities:
                        self._next_sem_id += 1
                    size = [max(0.05, float(x)) for x in (raw.get("size") or [0.6, 0.8, 0.6])[:3]]
                    center = [float(x) for x in (raw.get("center") or [0.0, self.floor_y + size[1] * 0.5, -2.5])[:3]]
                    color = [
                        int(np.clip(int(c), 0, 255))
                        for c in (raw.get("color") or _semantic_color_from_id(sem_id))[:3]
                    ]
                    archetype = str(raw.get("archetype") or raw.get("semantic") or "box")
                    ent_mesh = build_watertight_box_mesh(size, color, subdiv=2)
                    ent = ProxyEntity(
                        entity_id=eid,
                        label=str(raw.get("label") or eid),
                        semantic=str(raw.get("semantic") or "object"),
                        proxy_role=str(raw.get("proxy_role") or "fine"),
                        shape_type=archetype,
                        center=center,
                        size=size,
                        yaw_deg=float(raw.get("yaw_deg", 0.0)),
                        color=color,
                        supported_by=str(raw.get("supported_by") or "floor"),
                        behavior=dict(raw.get("behavior") or {"type": "none"}),
                        visible=True,
                        semantic_id=sem_id,
                        mesh=ent_mesh,
                        mesh_method="watertight_box",
                        local_xyz=ent_mesh.vertices.copy(),
                        local_rgb=ent_mesh.colors.copy(),
                    )
                    self.entities[eid] = ent
                    applied.append({"op": op_name, "entity_id": eid, "status": "ok"})

                elif op_name == "delete_entity":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.pop(eid, None)
                    pruned = int(len(ent.local_xyz)) if ent is not None else 0
                    if ent is not None and not self.compositional and raw.get("prune_points", True) and len(self.xyz) > 0:
                        in_box = _points_in_obb(self.xyz, ent.center, ent.size, ent.yaw_deg)
                        pruned += int(np.sum(in_box))
                        keep = ~in_box
                        self.xyz = self.xyz[keep]
                        self.rgb = self.rgb[keep]
                        self.confidence = self.confidence[keep]
                        self.point_entity_ids = self.point_entity_ids[keep]
                    applied.append({"op": op_name, "entity_id": eid, "pruned_points": pruned, "status": "ok" if ent else "not_found"})

                elif op_name == "toggle_entity":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.get(eid)
                    if ent is not None:
                        ent.visible = bool(raw["visible"]) if "visible" in raw else (not ent.visible)
                        applied.append({"op": op_name, "entity_id": eid, "visible": ent.visible, "status": "ok"})
                    else:
                        applied.append({"op": op_name, "entity_id": eid, "status": "not_found"})

                elif op_name == "move_entity":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.get(eid)
                    if ent is not None:
                        old_c = np.asarray(ent.center, dtype=np.float32)
                        if "delta" in raw and raw["delta"]:
                            delta = np.asarray([float(x) for x in raw["delta"][:3]], dtype=np.float32)
                            new_c = old_c + delta
                        elif "center" in raw and raw["center"]:
                            new_c = np.asarray([float(x) for x in raw["center"][:3]], dtype=np.float32)
                        else:
                            new_c = old_c
                        ent.center = new_c.tolist()
                        applied.append({"op": op_name, "entity_id": eid, "center": ent.center, "status": "ok"})
                    else:
                        applied.append({"op": op_name, "entity_id": eid, "status": "not_found"})

                elif op_name == "rotate_entity":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.get(eid)
                    if ent is not None:
                        if "yaw_delta_deg" in raw:
                            ent.yaw_deg = (ent.yaw_deg + float(raw["yaw_delta_deg"])) % 360.0
                        elif "yaw_deg" in raw:
                            ent.yaw_deg = float(raw["yaw_deg"]) % 360.0
                        applied.append({"op": op_name, "entity_id": eid, "yaw_deg": ent.yaw_deg, "status": "ok"})
                    else:
                        applied.append({"op": op_name, "entity_id": eid, "status": "not_found"})

                elif op_name == "scale_entity":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.get(eid)
                    if ent is not None:
                        raw_f = raw.get("factor", 1.0)
                        fac = [float(raw_f)] * 3 if isinstance(raw_f, (int, float)) else [float(x) for x in raw_f[:3]]
                        ent.scale = [max(0.1, ent.scale[i] * fac[i]) for i in range(3)]
                        ent.size = [max(0.05, ent.size[i] * fac[i]) for i in range(3)]
                        applied.append({"op": op_name, "entity_id": eid, "scale": ent.scale, "status": "ok"})
                    else:
                        applied.append({"op": op_name, "entity_id": eid, "status": "not_found"})

                elif op_name == "recolor_entity":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.get(eid)
                    if ent is not None and raw.get("color"):
                        col = [int(np.clip(int(c), 0, 255)) for c in raw["color"][:3]]
                        ent.color = col
                        if len(ent.local_rgb) > 0:
                            tinted = ent.local_rgb.astype(np.float32) * 0.45 + np.asarray(col, dtype=np.float32)[None, :] * 0.55
                            ent.local_rgb = np.clip(tinted, 0, 255).astype(np.uint8)
                        if ent.mesh is not None and len(ent.mesh.colors) > 0:
                            tinted_m = ent.mesh.colors.astype(np.float32) * 0.45 + np.asarray(col, dtype=np.float32)[None, :] * 0.55
                            ent.mesh.colors = np.clip(tinted_m, 0, 255).astype(np.uint8)
                        applied.append({"op": op_name, "entity_id": eid, "color": col, "status": "ok"})
                    else:
                        applied.append({"op": op_name, "entity_id": eid, "status": "not_found"})

                elif op_name == "set_behavior":
                    eid = str(raw.get("entity_id", ""))
                    ent = self.entities.get(eid)
                    if ent is not None:
                        ent.behavior = dict(raw.get("behavior") or {"type": "none"})
                        applied.append({"op": op_name, "entity_id": eid, "behavior": ent.behavior, "status": "ok"})
                    else:
                        applied.append({"op": op_name, "entity_id": eid, "status": "not_found"})

                elif op_name == "prune_region":
                    center = [float(x) for x in (raw.get("center") or [0, 0, -2])[:3]]
                    size = [max(0.05, float(x)) for x in (raw.get("size") or [0.5, 0.5, 0.5])[:3]]
                    yaw = float(raw.get("yaw_deg", 0.0))
                    pruned = 0
                    if len(self.xyz) > 0:
                        in_box = _points_in_obb(self.xyz, center, size, yaw)
                        pruned = int(np.sum(in_box))
                        keep = ~in_box
                        self.xyz = self.xyz[keep]
                        self.rgb = self.rgb[keep]
                        self.confidence = self.confidence[keep]
                        self.point_entity_ids = self.point_entity_ids[keep]
                    applied.append({"op": op_name, "pruned_points": pruned, "status": "ok"})

            except Exception as exc:
                applied.append({"op": op_name, "status": "error", "error": str(exc)})

        if any(op.get("status") == "ok" for op in applied):
            self.version += 1
            self.updated_at = time.time()
        return applied

    def _entity_contact_metrics(self, ent: ProxyEntity) -> dict[str, Any]:
        if ent.mesh is not None and len(ent.mesh.vertices) > 0:
            w_pts = ent._transform_points(ent.mesh.vertices)
            bot_y = float(w_pts[:, 1].min())
        else:
            bot_y = float(ent.center[1] - ent.size[1] * 0.5)

        support_y: float | None = None
        if ent.supported_by in ("floor", "water"):
            support_y = float(self.floor_y)
        elif ent.supported_by in self.entities:
            parent = self.entities[ent.supported_by]
            support_y = float(parent.center[1] + parent.size[1] * 0.5)

        gap = round(bot_y - support_y, 4) if support_y is not None else None
        return {
            "bottom_y": round(bot_y, 4),
            "support_y": round(support_y, 4) if support_y is not None else None,
            "contact_gap_m": gap,
        }

    def to_frontend_snapshot(self) -> dict[str, Any]:
        xyz_b64 = base64.b64encode(np.ascontiguousarray(self.xyz, dtype="<f4").tobytes()).decode("ascii")
        rgb_b64 = base64.b64encode(np.ascontiguousarray(self.rgb, dtype=np.uint8).tobytes()).decode("ascii")
        stats = self.scene_stats()
        entities_out: list[dict[str, Any]] = []
        for e in self.entities.values():
            ed = e.to_frontend_dict()
            ed.update(self._entity_contact_metrics(e))
            ed["update_status"] = self.entity_update_status.get(e.entity_id, "initial")
            entities_out.append(ed)
        return {
            "world_id": self.world_id,
            "version": self.version,
            "updated_at": self.updated_at,
            "fov_deg": self.fov_deg,
            "camera_pitch_deg": round(float(self.camera_pitch_deg), 2),
            "source_size": [int(self.source_rgb.shape[1]), int(self.source_rgb.shape[0])]
            if self.source_rgb is not None
            else None,
            "compositional": self.compositional,
            "seg_overlay_b64": self.seg_overlay_b64,
            "reference_image_url": f"/api/world/reference-image?v={self.source_revision}" if self.source_rgb is not None else None,
            "num_points": stats["num_points"],
            "bg_points": stats["bg_points"],
            "total_faces": stats["total_faces"],
            "xyz_f32_b64": xyz_b64,
            "rgb_u8_b64": rgb_b64,
            "bg_mesh": self.bg_mesh.to_frontend_dict() if self.bg_mesh is not None else None,
            "bg_edges_f32_b64": self.bg_edges_f32_b64,
            "bg_num_edges": int(self.bg_num_edges),
            "collision_walls": self.collision_walls,
            "floor_polygons_xz": self.floor_polygons_xz,
            "mundo_diagnostics": self.mundo_diagnostics,
            "mundo_summary": {
                "active": bool(self.mundo_scene is not None),
                "views": int(len(self.mundo_rgbs)),
                "rooms": int(len((self.mundo_program or {}).get("rooms", []))),
                "structures": int(len((self.mundo_program or {}).get("structures", []))),
                "open_air": bool(
                    any(r.get("open_sky") for r in (self.mundo_program or {}).get("rooms", []))
                ),
            },
            "camera_rigs": self.mundo_camera_rigs,
            "room_shell_spec": self.room_shell_spec,
            "harness_report": self.harness_report,
            "observation_log": (self.harness_report or {}).get("observation_log", []),
            "observation_cameras": [
                {
                    "photo": f.get("photo"),
                    "cam_pos": f.get("cam_pos", [0.0, 0.0, 0.0]),
                    "cam_yaw_deg": f.get("cam_yaw_deg", 0.0),
                    "pitch_deg": f.get("pitch_deg", 0.0),
                    "pose_mode": f.get("pose_mode", "init"),
                }
                for f in self.observation_frames
            ],
            "entity_update_status": dict(self.entity_update_status),
            "floor_y": self.floor_y,
            "default_camera": self.default_camera,
            "scene_stats": stats,
            "entities": entities_out,
        }

    def export_glb_bytes(self) -> bytes:
        ent_list = [
            (e.entity_id, e.mesh, e.center, e.yaw_deg, e.scale)
            for e in self.entities.values()
            if e.visible and e.mesh is not None
        ]
        return export_scene_glb_bytes(self.bg_mesh, ent_list)

    def export_ply_bytes(self) -> bytes:
        xyz_parts = [self.xyz] if len(self.xyz) > 0 else []
        rgb_parts = [self.rgb] if len(self.rgb) > 0 else []
        for ent in self.entities.values():
            if ent.visible:
                w_xyz, w_rgb = ent.world_points()
                if len(w_xyz) > 0:
                    xyz_parts.append(w_xyz)
                    rgb_parts.append(w_rgb)
        all_xyz = np.concatenate(xyz_parts, axis=0) if xyz_parts else np.zeros((0, 3), dtype=np.float32)
        all_rgb = np.concatenate(rgb_parts, axis=0) if rgb_parts else np.zeros((0, 3), dtype=np.uint8)

        n = len(all_xyz)
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        if n == 0:
            return header
        dtype = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
        )
        buf = np.empty(n, dtype=dtype)
        buf["x"] = all_xyz[:, 0]
        buf["y"] = all_xyz[:, 1]
        buf["z"] = all_xyz[:, 2]
        buf["r"] = all_rgb[:, 0]
        buf["g"] = all_rgb[:, 1]
        buf["b"] = all_rgb[:, 2]
        return header + buf.tobytes()
