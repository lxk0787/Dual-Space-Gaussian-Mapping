"""KITTI-360 posed RGB/LiDAR adapter and subset manifest helpers.

Ground-truth semantic and instance labels are exposed only through explicit
evaluation paths.  The online frame iterator consumes RGB, Velodyne points,
calibration, and poses.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence, Tuple

import cv2
import numpy as np

from .semantic_map import SemanticFrame
from .lidar_geometry import OrganizedLidarConfig, OrganizedLidarProjector


KITTI360_SEQUENCE_TEMPLATE = "2013_05_28_drive_{sequence:04d}_sync"
KITTI360_URLS = {
    "calibration": "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/384509ed5413ccc81328cf8c55cc6af078b8c444/calibration.zip",
    "poses": "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/89a6bae3c8a6f789e12de4807fc1e8fdcf182cf4/data_poses.zip",
    "3d_semantics": "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/6489aabd632d115c4280b978b2dcf72cb0142ad9/data_3d_semantics.zip",
    "3d_bboxes": "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/ffa164387078f48a20f0188aa31b0384bb19ce60/data_3d_bboxes.zip",
}


@dataclass(frozen=True)
class Kitti360DatasetConfig:
    root: Path
    sequence: int = 0
    camera: int = 0
    start: int = 0
    end: Optional[int] = None
    step: int = 11
    max_depth_m: float = 80.0
    output_resolution: Optional[Tuple[int, int]] = None
    require_images: bool = True
    require_velodyne: bool = True
    organized_lidar: Optional[OrganizedLidarConfig] = None

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        if self.camera not in (0, 1):
            raise ValueError("only perspective cameras image_00/image_01 are supported")
        if self.start < 0 or self.step <= 0:
            raise ValueError("invalid frame range")
        if self.end is not None and self.end < self.start:
            raise ValueError("end must be at least start")
        if self.max_depth_m <= 0.0:
            raise ValueError("max_depth_m must be positive")
        if self.output_resolution is not None and (
            len(self.output_resolution) != 2 or min(self.output_resolution) <= 0
        ):
            raise ValueError("invalid output_resolution")


def sequence_name(sequence: int) -> str:
    return KITTI360_SEQUENCE_TEMPLATE.format(sequence=sequence)


def selected_frame_ids(start: int, end: Optional[int], step: int, available: Sequence[int]) -> Tuple[int, ...]:
    if start < 0 or step <= 0:
        raise ValueError("invalid frame range")
    available_set = set(int(frame) for frame in available)
    stop = max(available_set) + 1 if end is None and available_set else int(end)
    result = tuple(frame for frame in range(start, stop, step) if frame in available_set)
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_matrix_file(path: Path) -> Dict[str, np.ndarray]:
    matrices: Dict[str, np.ndarray] = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                key, values = line.split(":", 1)
            else:
                key, values = "__default__", line
            flat = np.fromstring(values, sep=" ", dtype=np.float64)
            if flat.size == 12:
                matrix = np.eye(4, dtype=np.float64)
                matrix[:3, :4] = flat.reshape(3, 4)
            elif flat.size == 9:
                matrix = np.eye(4, dtype=np.float64)
                matrix[:3, :3] = flat.reshape(3, 3)
            elif flat.size == 2:
                matrix = flat.astype(np.float64)
            else:
                matrix = flat.astype(np.float64)
            matrices[key] = matrix
    return matrices


def read_pose_table(path: Path) -> Dict[int, np.ndarray]:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] == 13:
        frames = values[:, 0].astype(np.int64)
        payload = values[:, 1:].reshape(-1, 3, 4)
        poses = {}
        for frame, pose_3x4 in zip(frames, payload):
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :4] = pose_3x4
            poses[int(frame)] = pose
        return poses
    if values.shape[1] == 17:
        frames = values[:, 0].astype(np.int64)
        return {
            int(frame): matrix.reshape(4, 4)
            for frame, matrix in zip(frames, values[:, 1:])
        }
    raise ValueError(f"unexpected pose table shape {values.shape} in {path}")


class Kitti360Dataset:
    """Iterate a KITTI-360 perspective camera trajectory deterministically."""

    def __init__(self, config: Kitti360DatasetConfig) -> None:
        self.config = config
        self.root = Path(config.root)
        self.sequence = sequence_name(config.sequence)
        # Left and right cameras may be extracted into different supported
        # layouts. A newly downloaded right camera must not shadow an existing
        # left camera merely because its sequence directory now exists.
        self.image_dir = self._first_existing(
            self.root / "data_2d_raw" / self.sequence / f"image_{config.camera:02d}" / "data_rect",
            self.root / self.sequence / f"image_{config.camera:02d}" / "data_rect",
            must_exist=False,
        )
        self.sequence_dir = self.image_dir.parent.parent
        self.velodyne_dir = self._first_existing(
            self.root / "data_3d_raw" / self.sequence / "velodyne_points" / "data",
            self.root / self.sequence / "velodyne_points" / "data",
            must_exist=False,
        )
        self.calibration_dir = self.root / "calibration"
        self.pose_dir = self._first_existing(
            self.root / "data_poses" / self.sequence,
            self.root / self.sequence,
            must_exist=False,
        )
        self.intrinsics, self.image_size, self._rectification = self._load_intrinsics()
        self._world_from_camera = self._load_camera_poses()
        self._velo_to_camera = self._load_velodyne_to_rectified_camera()
        self._organized_lidar = (
            OrganizedLidarProjector(config.organized_lidar)
            if config.organized_lidar is not None
            else None
        )
        available = sorted(self._world_from_camera)
        self._selected = selected_frame_ids(config.start, config.end, config.step, available)
        if not self._selected:
            raise ValueError("no KITTI-360 frames selected")

    @staticmethod
    def _first_existing(*paths: Path, must_exist: bool = True) -> Path:
        for path in paths:
            if Path(path).exists():
                return Path(path)
        if must_exist:
            raise FileNotFoundError(paths[0])
        return Path(paths[0])

    def _load_intrinsics(self) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray]:
        path = self.calibration_dir / "perspective.txt"
        if not path.is_file():
            raise FileNotFoundError(path)
        matrices = read_matrix_file(path)
        key = f"P_rect_{self.config.camera:02d}"
        size_key = f"S_rect_{self.config.camera:02d}"
        rect_key = f"R_rect_{self.config.camera:02d}"
        if key not in matrices or size_key not in matrices:
            raise ValueError(f"missing {key}/{size_key} in {path}")
        projection = matrices[key]
        intrinsics = projection[:3, :3].astype(np.float32)
        size = matrices[size_key]
        width, height = int(size[0]), int(size[1])
        rectification = matrices.get(rect_key, np.eye(4, dtype=np.float64))
        if self.config.output_resolution is not None:
            out_h, out_w = self.config.output_resolution
            intrinsics = intrinsics.copy()
            intrinsics[0] *= out_w / width
            intrinsics[1] *= out_h / height
            width, height = out_w, out_h
        return intrinsics, (height, width), rectification

    def _load_camera_poses(self) -> Dict[int, np.ndarray]:
        cam_path = self.pose_dir / f"cam{self.config.camera}_to_world.txt"
        if cam_path.is_file():
            return read_pose_table(cam_path)
        poses_path = self.pose_dir / "poses.txt"
        cam_to_pose_path = self.calibration_dir / "calib_cam_to_pose.txt"
        if not poses_path.is_file():
            raise FileNotFoundError(poses_path)
        if not cam_to_pose_path.is_file():
            raise FileNotFoundError(cam_to_pose_path)
        vehicle_from_camera = read_matrix_file(cam_to_pose_path)[f"image_{self.config.camera:02d}"]
        poses = read_pose_table(poses_path)
        rect_inv = np.linalg.inv(self._rectification)
        return {
            frame: pose @ vehicle_from_camera @ rect_inv
            for frame, pose in poses.items()
        }

    def _load_velodyne_to_rectified_camera(self) -> np.ndarray:
        path = self.calibration_dir / "calib_cam_to_velo.txt"
        if not path.is_file():
            raise FileNotFoundError(path)
        camera_to_velodyne = next(iter(read_matrix_file(path).values()))
        return self._rectification @ np.linalg.inv(camera_to_velodyne)

    def selected_indices(self) -> Tuple[int, ...]:
        return self._selected

    @property
    def geometry_image_size(self) -> Tuple[int, int]:
        if self._organized_lidar is None:
            return self.image_size
        return self._organized_lidar.image_size

    @property
    def geometry_intrinsics(self) -> np.ndarray:
        if self._organized_lidar is None:
            return self.intrinsics
        return self._organized_lidar.intrinsics

    def __len__(self) -> int:
        return len(self._selected)

    def _image_path(self, frame_id: int) -> Path:
        return self.image_dir / f"{frame_id:010d}.png"

    def _velodyne_path(self, frame_id: int) -> Path:
        return self.velodyne_dir / f"{frame_id:010d}.bin"

    @staticmethod
    def read_velodyne(path: Path) -> np.ndarray:
        data = np.fromfile(path, dtype=np.float32)
        if data.size % 4:
            raise ValueError(f"invalid Velodyne scan size in {path}")
        return data.reshape(-1, 4)

    def project_velodyne_depth(self, velodyne: np.ndarray) -> np.ndarray:
        height, width = self.image_size
        depth = np.full((height, width), np.nan, dtype=np.float32)
        if velodyne.size == 0:
            return depth
        points = np.asarray(velodyne[:, :3], dtype=np.float64)
        homogeneous = np.ones((len(points), 4), dtype=np.float64)
        homogeneous[:, :3] = points
        camera = (self._velo_to_camera @ homogeneous.T).T[:, :3]
        z = camera[:, 2]
        valid = (z > 0.0) & (z <= self.config.max_depth_m)
        if not np.any(valid):
            return depth
        camera = camera[valid]
        z = z[valid]
        intrinsics = self.intrinsics.astype(np.float64)
        u = np.rint((intrinsics[0, 0] * camera[:, 0] / z) + intrinsics[0, 2]).astype(np.int64)
        v = np.rint((intrinsics[1, 1] * camera[:, 1] / z) + intrinsics[1, 2]).astype(np.int64)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if not np.any(inside):
            return depth
        u = u[inside]
        v = v[inside]
        z = z[inside].astype(np.float32)
        order = np.argsort(z, kind="mergesort")
        u = u[order]
        v = v[order]
        z = z[order]
        flat = v * width + u
        _, first = np.unique(flat, return_index=True)
        depth.reshape(-1)[flat[first]] = z[first]
        return depth

    def __iter__(self) -> Iterator[SemanticFrame]:
        for frame_id in self._selected:
            image_path = self._image_path(frame_id)
            velodyne_path = self._velodyne_path(frame_id)
            rgb_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if rgb_bgr is None:
                if self.config.require_images:
                    raise FileNotFoundError(image_path)
                height, width = self.image_size
                rgb = np.zeros((height, width, 3), dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            scan = None
            if velodyne_path.is_file():
                scan = self.read_velodyne(velodyne_path)
                depth = self.project_velodyne_depth(scan)
            elif self.config.require_velodyne:
                raise FileNotFoundError(velodyne_path)
            else:
                height, width = self.image_size
                depth = np.full((height, width), np.nan, dtype=np.float32)
            if self.config.output_resolution is not None and rgb.shape[:2] != self.image_size:
                height, width = self.image_size
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
            geometry_views = ()
            if self._organized_lidar is not None and scan is not None:
                world_from_lidar = (
                    self._world_from_camera[frame_id] @ self._velo_to_camera
                )
                geometry_views = self._organized_lidar.project(
                    scan, world_from_lidar
                )
            yield SemanticFrame(
                frame_id=int(frame_id),
                rgb=rgb,
                depth_m=depth,
                world_from_camera=self._world_from_camera[frame_id].astype(np.float32),
                intrinsics=self.intrinsics,
                ground_truth_labels=None,
                geometry_views=geometry_views,
            )


def kitti360_remote_archives(sequence: int, camera: int = 0) -> Dict[str, str]:
    name = sequence_name(sequence)
    archives = dict(KITTI360_URLS)
    archives["image"] = (
        "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/"
        f"data_2d_raw/{name}_image_{camera:02d}.zip"
    )
    archives["velodyne"] = (
        "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/"
        f"data_3d_raw/{name}_velodyne.zip"
    )
    return archives


def kitti360_subset_members(sequence: int, frame_ids: Sequence[int], camera: int = 0) -> Dict[str, Tuple[str, ...]]:
    name = sequence_name(sequence)
    frames = tuple(int(frame) for frame in frame_ids)
    return {
        "image": tuple(
            f"{name}/image_{camera:02d}/data_rect/{frame:010d}.png"
            for frame in frames
        ),
        "velodyne": tuple(
            f"{name}/velodyne_points/data/{frame:010d}.bin"
            for frame in frames
        ),
        "poses": (
            f"{name}/poses.txt",
            f"{name}/cam{camera}_to_world.txt",
        ),
        "calibration": (
            "calibration/calib_cam_to_pose.txt",
            "calibration/calib_cam_to_velo.txt",
            "calibration/perspective.txt",
        ),
        "3d_semantics": (
            f"data_3d_semantics/train/{name}/static/",
            f"data_3d_semantics/train/{name}/dynamic/",
        ),
        "3d_bboxes": (
            f"data_3d_bboxes/train/{name}.xml",
            f"data_3d_bboxes/train_full/{name}.xml",
        ),
    }
