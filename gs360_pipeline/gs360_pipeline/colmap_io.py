"""COLMAP text model I/O (cameras.txt, images.txt, points3D.txt) and SE(3) math.

Follows exact COLMAP conventions:
- Camera frame: +X right, +Y down, +Z forward
- Extrinsics: world-to-camera (R_w2c, t_w2c) such that p_cam = R_w2c @ p_world + t_w2c
- Quaternion order: [qw, qx, qy, qz] (Hamilton)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EQUIRECTANGULAR_MODELS = {"EQUIRECTANGULAR", "SPHERICAL", "PANORAMIC"}


@dataclass
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: list[float]

    @property
    def is_equirectangular(self) -> bool:
        return self.model.upper() in EQUIRECTANGULAR_MODELS


@dataclass
class ColmapImage:
    image_id: int
    qvec: np.ndarray  # shape (4,) [qw, qx, qy, qz]
    tvec: np.ndarray  # shape (3,) [tx, ty, tz]
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    point3d_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    def rotmat(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    def camera_center(self) -> np.ndarray:
        r = self.rotmat()
        return -(r.T @ self.tvec)


@dataclass
class ColmapPoint3D:
    point3d_id: int
    xyz: np.ndarray  # shape (3,)
    rgb: np.ndarray  # shape (3,) uint8
    error: float
    track: list[tuple[int, int]] = field(default_factory=list)  # (image_id, point2d_idx)


@dataclass
class ColmapModel:
    cameras: dict[int, ColmapCamera]
    images: dict[int, ColmapImage]
    points3d: dict[int, ColmapPoint3D]


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion [qw, qx, qy, qz] to 3x3 rotation matrix."""
    q = np.asarray(qvec, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm > 0:
        q = q / norm
    qw, qx, qy, qz = q
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def rotmat_to_qvec(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit COLMAP quaternion [qw, qx, qy, qz] with qw >= 0."""
    r = np.asarray(rot, dtype=np.float64)
    rxx, rxy, rxz = r[0]
    ryx, ryy, ryz = r[1]
    rzx, rzy, rzz = r[2]
    k = (
        np.array(
            [
                [rxx - ryy - rzz, 0.0, 0.0, 0.0],
                [ryx + rxy, ryy - rxx - rzz, 0.0, 0.0],
                [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0.0],
                [rzy - ryz, rxz - rzx, ryx - rxy, rxx + ryy + rzz],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(k)
    qvec = eigvecs[[3, 0, 1, 2], int(np.argmax(eigvals))]
    if qvec[0] < 0:
        qvec = -qvec
    return qvec / np.linalg.norm(qvec)


def read_cameras_text(path: str | Path) -> dict[int, ColmapCamera]:
    cameras: dict[int, ColmapCamera] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = [float(x) for x in elems[4:]]
            cameras[cam_id] = ColmapCamera(cam_id, model, width, height, params)
    return cameras


def write_cameras_text(cameras: dict[int, ColmapCamera], path: str | Path) -> None:
    header = (
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"# Number of cameras: {len(cameras)}\n"
    )
    lines = [header]
    for cam_id in sorted(cameras):
        c = cameras[cam_id]
        params_str = " ".join(f"{p:.8g}" for p in c.params)
        suffix = f" {params_str}" if params_str else ""
        lines.append(f"{c.camera_id} {c.model} {c.width} {c.height}{suffix}\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


def read_images_text(path: str | Path) -> dict[int, ColmapImage]:
    images: dict[int, ColmapImage] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            image_id = int(elems[0])
            qvec = np.array([float(x) for x in elems[1:5]], dtype=np.float64)
            tvec = np.array([float(x) for x in elems[5:8]], dtype=np.float64)
            camera_id = int(elems[8])
            name = " ".join(elems[9:])

            pts_line = f.readline().strip()
            if pts_line:
                pts_elems = pts_line.split()
                n_pts = len(pts_elems) // 3
                xys = np.empty((n_pts, 2), dtype=np.float64)
                p3d_ids = np.empty((n_pts,), dtype=np.int64)
                for i in range(n_pts):
                    xys[i, 0] = float(pts_elems[3 * i])
                    xys[i, 1] = float(pts_elems[3 * i + 1])
                    p3d_ids[i] = int(pts_elems[3 * i + 2])
            else:
                xys = np.zeros((0, 2), dtype=np.float64)
                p3d_ids = np.zeros((0,), dtype=np.int64)

            images[image_id] = ColmapImage(
                image_id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=name,
                xys=xys,
                point3d_ids=p3d_ids,
            )
    return images


def write_images_text(images: dict[int, ColmapImage], path: str | Path) -> None:
    mean_obs = (
        sum(len(img.point3d_ids) for img in images.values()) / max(1, len(images))
    )
    header = (
        "# Image list with two lines of data per image:\n"
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        f"# Number of images: {len(images)}, mean observations per image: {mean_obs:.2f}\n"
    )
    lines = [header]
    for img_id in sorted(images):
        im = images[img_id]
        q_str = " ".join(f"{v:.12g}" for v in im.qvec)
        t_str = " ".join(f"{v:.12g}" for v in im.tvec)
        lines.append(f"{im.image_id} {q_str} {t_str} {im.camera_id} {im.name}\n")
        if len(im.point3d_ids) > 0:
            pts_str = " ".join(
                f"{im.xys[i, 0]:.6g} {im.xys[i, 1]:.6g} {int(im.point3d_ids[i])}"
                for i in range(len(im.point3d_ids))
            )
            lines.append(f"{pts_str}\n")
        else:
            lines.append("\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


def read_points3d_text(path: str | Path) -> dict[int, ColmapPoint3D]:
    points: dict[int, ColmapPoint3D] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            pid = int(elems[0])
            xyz = np.array([float(x) for x in elems[1:4]], dtype=np.float64)
            rgb = np.array([int(x) for x in elems[4:7]], dtype=np.uint8)
            error = float(elems[7])
            track_elems = elems[8:]
            track = [
                (int(track_elems[i]), int(track_elems[i + 1]))
                for i in range(0, len(track_elems) - 1, 2)
            ]
            points[pid] = ColmapPoint3D(pid, xyz, rgb, error, track)
    return points


def write_points3d_text(points: dict[int, ColmapPoint3D], path: str | Path) -> None:
    mean_len = sum(len(p.track) for p in points.values()) / max(1, len(points))
    header = (
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        f"# Number of points: {len(points)}, mean track length: {mean_len:.2f}\n"
    )
    lines = [header]
    for pid in sorted(points):
        p = points[pid]
        xyz_str = " ".join(f"{v:.12g}" for v in p.xyz)
        rgb_str = " ".join(str(int(c)) for c in p.rgb)
        track_str = " ".join(f"{img_id} {pt_idx}" for img_id, pt_idx in p.track)
        suffix = f" {track_str}" if track_str else ""
        lines.append(f"{p.point3d_id} {xyz_str} {rgb_str} {p.error:.6g}{suffix}\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


def read_colmap_model_text(model_dir: str | Path) -> ColmapModel:
    d = Path(model_dir)
    return ColmapModel(
        cameras=read_cameras_text(d / "cameras.txt"),
        images=read_images_text(d / "images.txt"),
        points3d=read_points3d_text(d / "points3D.txt"),
    )


def write_colmap_model_text(model: ColmapModel, model_dir: str | Path) -> Path:
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    write_cameras_text(model.cameras, d / "cameras.txt")
    write_images_text(model.images, d / "images.txt")
    write_points3d_text(model.points3d, d / "points3D.txt")
    return d
