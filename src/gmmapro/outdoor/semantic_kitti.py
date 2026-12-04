"""SemanticKITTI posed RGB/LiDAR adapter.

The online iterator deliberately exposes only sensor input and poses. Packed
semantic/instance labels are available through explicit methods used by the
evaluation layer, preventing accidental oracle evidence in mapping code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence, Tuple

import cv2
import numpy as np

from .semantic_map import SemanticFrame
from .lidar_geometry import OrganizedLidarConfig, OrganizedLidarProjector


SEMANTICKITTI_TRAIN_SEQUENCES = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10)
SEMANTICKITTI_VALID_SEQUENCES = (8,)
SEMANTICKITTI_TEST_SEQUENCES = tuple(range(11, 22))

# Raw IDs from the official semantic-kitti.yaml. Dynamic variants are mapped
# to the corresponding static learning class by the official evaluator.
SEMANTICKITTI_THING_RAW_IDS = (10, 11, 15, 18, 20, 30, 31, 32)
SEMANTICKITTI_MOVING_RAW_IDS = tuple(range(252, 260))
SEMANTICKITTI_OTHER_RAW_IDS = (20, 49, 52, 99)


@dataclass(frozen=True)
class SemanticKittiDatasetConfig:
    root: Path
    sequence: int = 8
    camera: int = 2
    start: int = 0
    end: Optional[int] = None
    step: int = 1
    max_depth_m: float = 10.0
    output_resolution: Optional[Tuple[int, int]] = None
    depth_source: str = "lidar"
    depth_cache: Optional[Path] = None
    require_images: bool = True
    require_velodyne: bool = True
    organized_lidar: Optional[OrganizedLidarConfig] = None

    def __post_init__(self) -> None:
        if self.sequence < 0 or self.sequence > 21:
            raise ValueError("SemanticKITTI sequence must be in [0, 21]")
        if self.camera not in (2, 3):
            raise ValueError("only KITTI color cameras image_2/image_3 are supported")
        if self.start < 0 or self.step <= 0:
            raise ValueError("invalid frame range")
        if self.end is not None and self.end < self.start:
            raise ValueError("end must be at least start")
        if self.max_depth_m <= 0.0:
            raise ValueError("max_depth_m must be positive")
        if self.depth_source not in ("lidar", "cache"):
            raise ValueError("depth_source must be lidar or cache")
        if self.depth_source == "cache" and self.depth_cache is None:
            raise ValueError("depth_cache is required for cached depth")
        if self.output_resolution is not None and (
            len(self.output_resolution) != 2 or min(self.output_resolution) <= 0
        ):
            raise ValueError("invalid output_resolution")


def semantic_kitti_sequence_name(sequence: int) -> str:
    return f"{int(sequence):02d}"


def unpack_panoptic_labels(packed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    packed = np.asarray(packed, dtype=np.uint32)
    return (
        (packed & np.uint32(0xFFFF)).astype(np.uint16),
        (packed >> np.uint32(16)).astype(np.uint16),
    )


def pack_panoptic_labels(semantic: np.ndarray, instance: np.ndarray) -> np.ndarray:
    semantic = np.asarray(semantic, dtype=np.uint32)
    instance = np.asarray(instance, dtype=np.uint32)
    if semantic.shape != instance.shape:
        raise ValueError("semantic and instance arrays must align")
    if np.any(semantic > 0xFFFF) or np.any(instance > 0xFFFF):
        raise ValueError("SemanticKITTI labels must fit in 16 bits")
    return semantic | (instance << np.uint32(16))


def read_odometry_poses(path: Path) -> Dict[int, np.ndarray]:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] != 12:
        raise ValueError(f"unexpected pose table shape {values.shape} in {path}")
    poses: Dict[int, np.ndarray] = {}
    for frame_id, row in enumerate(values):
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :4] = row.reshape(3, 4)
        poses[frame_id] = pose
    return poses


def read_calibration(path: Path) -> Dict[str, np.ndarray]:
    matrices: Dict[str, np.ndarray] = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            key, payload = line.strip().split(":", 1)
            values = np.fromstring(payload, sep=" ", dtype=np.float64)
            if values.size != 12:
                raise ValueError(f"unexpected calibration row {key} in {path}")
            matrices[key] = values.reshape(3, 4)
    return matrices


class SemanticKittiDataset:
    """Deterministic sensor-only SemanticKITTI trajectory iterator."""

    def __init__(self, config: SemanticKittiDatasetConfig) -> None:
        self.config = config
        root = Path(config.root)
        self.dataset_root = root / "dataset" if (root / "dataset").is_dir() else root
        self.sequence_dir = self.dataset_root / "sequences" / semantic_kitti_sequence_name(
            config.sequence
        )
        if not self.sequence_dir.is_dir():
            raise FileNotFoundError(self.sequence_dir)
        calibration = read_calibration(self.sequence_dir / "calib.txt")
        projection = calibration[f"P{config.camera}"]
        self._velo_to_cam0 = np.eye(4, dtype=np.float64)
        self._velo_to_cam0[:3, :4] = calibration["Tr"]
        intrinsics = projection[:, :3]
        cam_from_cam0 = np.eye(4, dtype=np.float64)
        cam_from_cam0[:3, 3] = np.linalg.solve(intrinsics, projection[:, 3])
        self._velo_to_camera = cam_from_cam0 @ self._velo_to_cam0
        self._camera_from_cam0 = cam_from_cam0
        self._organized_lidar = (
            OrganizedLidarProjector(config.organized_lidar)
            if config.organized_lidar is not None
            else None
        )
        self.intrinsics = intrinsics.astype(np.float32)
        self._world_from_cam0 = read_odometry_poses(self.sequence_dir / "poses.txt")
        self._world_from_camera = {
            frame_id: pose @ np.linalg.inv(cam_from_cam0)
            for frame_id, pose in self._world_from_cam0.items()
        }
        self.image_dir = self.sequence_dir / f"image_{config.camera}"
        self.velodyne_dir = self.sequence_dir / "velodyne"
        self.label_dir = self.sequence_dir / "labels"
        available = sorted(self._world_from_camera)
        stop = max(available) + 1 if config.end is None else config.end
        self._selected = tuple(
            frame for frame in range(config.start, stop, config.step) if frame in self._world_from_camera
        )
        if not self._selected:
            raise ValueError("no SemanticKITTI frames selected")
        self.image_size = self._discover_image_size()
        if config.output_resolution is not None:
            source_h, source_w = self.image_size
            out_h, out_w = config.output_resolution
            self.intrinsics = self.intrinsics.copy()
            self.intrinsics[0] *= out_w / source_w
            self.intrinsics[1] *= out_h / source_h
            self.image_size = (out_h, out_w)

    def _discover_image_size(self) -> Tuple[int, int]:
        for frame_id in self._selected:
            image = cv2.imread(str(self.image_path(frame_id)), cv2.IMREAD_COLOR)
            if image is not None:
                return image.shape[:2]
        # KITTI odometry rectified color images have this nominal size. It is
        # used only when require_images=False (e.g. label-only evaluator tests).
        return (370, 1226)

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

    def image_path(self, frame_id: int) -> Path:
        return self.image_dir / f"{frame_id:06d}.png"

    def velodyne_path(self, frame_id: int) -> Path:
        return self.velodyne_dir / f"{frame_id:06d}.bin"

    def label_path(self, frame_id: int) -> Path:
        return self.label_dir / f"{frame_id:06d}.label"

    def read_scan(self, frame_id: int) -> np.ndarray:
        path = self.velodyne_path(frame_id)
        values = np.fromfile(path, dtype=np.float32)
        if values.size % 4:
            raise ValueError(f"invalid Velodyne scan size in {path}")
        return values.reshape(-1, 4)

    def read_packed_labels(self, frame_id: int) -> np.ndarray:
        return np.fromfile(self.label_path(frame_id), dtype=np.uint32)

    def scan_world_points(self, frame_id: int, scan: Optional[np.ndarray] = None) -> np.ndarray:
        scan = self.read_scan(frame_id) if scan is None else np.asarray(scan)
        homogeneous = np.ones((len(scan), 4), dtype=np.float64)
        homogeneous[:, :3] = scan[:, :3]
        world = (self._world_from_cam0[frame_id] @ self._velo_to_cam0 @ homogeneous.T).T
        return world[:, :3].astype(np.float32)

    def scan_camera_points(self, scan: np.ndarray) -> np.ndarray:
        scan = np.asarray(scan, dtype=np.float32).reshape(-1, 4)
        homogeneous = np.ones((len(scan), 4), dtype=np.float64)
        homogeneous[:, :3] = scan[:, :3]
        return ((self._velo_to_camera @ homogeneous.T).T[:, :3]).astype(np.float32)

    def project_scan_depth(
        self, scan: np.ndarray, *, return_indices: bool = False
    ):
        height, width = self.image_size
        depth = np.full((height, width), np.nan, dtype=np.float32)
        source = np.full((height, width), -1, dtype=np.int64)
        scan = np.asarray(scan, dtype=np.float32).reshape(-1, 4)
        if not len(scan):
            return (depth, source) if return_indices else depth
        homogeneous = np.ones((len(scan), 4), dtype=np.float64)
        homogeneous[:, :3] = scan[:, :3]
        camera = (self._velo_to_camera @ homogeneous.T).T[:, :3]
        z = camera[:, 2]
        valid_indices = np.flatnonzero((z > 0.0) & (z <= self.config.max_depth_m))
        if not len(valid_indices):
            return (depth, source) if return_indices else depth
        camera = camera[valid_indices]
        z = camera[:, 2]
        u = np.rint(self.intrinsics[0, 0] * camera[:, 0] / z + self.intrinsics[0, 2]).astype(np.int64)
        v = np.rint(self.intrinsics[1, 1] * camera[:, 1] / z + self.intrinsics[1, 2]).astype(np.int64)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v, z = u[inside], v[inside], z[inside]
        valid_indices = valid_indices[inside]
        order = np.argsort(z, kind="mergesort")
        flat = v[order] * width + u[order]
        _, first = np.unique(flat, return_index=True)
        winners = order[first]
        depth.reshape(-1)[flat[first]] = z[winners].astype(np.float32)
        source.reshape(-1)[flat[first]] = valid_indices[winners]
        return (depth, source) if return_indices else depth

    def _cached_depth(self, frame_id: int) -> np.ndarray:
        root = Path(self.config.depth_cache)
        candidates = (root / f"{frame_id:06d}.npy", root / f"{frame_id:06d}.npz")
        for path in candidates:
            if path.suffix == ".npy" and path.is_file():
                return np.asarray(np.load(path), dtype=np.float32)
            if path.suffix == ".npz" and path.is_file():
                with np.load(path) as archive:
                    key = "depth_m" if "depth_m" in archive else archive.files[0]
                    return np.asarray(archive[key], dtype=np.float32)
        raise FileNotFoundError(candidates[0])

    def __iter__(self) -> Iterator[SemanticFrame]:
        for frame_id in self._selected:
            image = cv2.imread(str(self.image_path(frame_id)), cv2.IMREAD_COLOR)
            if image is None:
                if self.config.require_images:
                    raise FileNotFoundError(self.image_path(frame_id))
                rgb = np.zeros((*self.image_size, 3), dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                if rgb.shape[:2] != self.image_size:
                    height, width = self.image_size
                    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
            scan = None
            if self.velodyne_path(frame_id).is_file():
                scan = self.read_scan(frame_id)
            if self.config.depth_source == "cache":
                depth = self._cached_depth(frame_id)
            elif scan is not None:
                depth = self.project_scan_depth(scan)
            elif self.config.require_velodyne:
                raise FileNotFoundError(self.velodyne_path(frame_id))
            else:
                depth = np.full(self.image_size, np.nan, dtype=np.float32)
            if depth.shape != self.image_size:
                raise ValueError(f"depth shape {depth.shape} does not match {self.image_size}")
            geometry_views = ()
            if self._organized_lidar is not None and scan is not None:
                world_from_lidar = (
                    self._world_from_cam0[frame_id] @ self._velo_to_cam0
                )
                geometry_views = self._organized_lidar.project(
                    scan, world_from_lidar
                )
            yield SemanticFrame(
                frame_id=frame_id,
                rgb=rgb,
                depth_m=depth,
                world_from_camera=self._world_from_camera[frame_id].astype(np.float32),
                intrinsics=self.intrinsics,
                ground_truth_labels=None,
                geometry_views=geometry_views,
            )
