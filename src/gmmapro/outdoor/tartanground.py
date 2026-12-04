"""Small, explicit TartanGround posed-RGBD adapter.

The loader follows the layout used by RayFronts.  Semantic images are exposed
only as evaluation/oracle data; callers must explicitly select how predictions
are produced.  No CUDA allocation happens in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .semantic_map import SemanticFrame


@dataclass(frozen=True)
class TartanGroundDatasetConfig:
    root: Path
    scene: str = "Downtown"
    partition: str = "Data_omni"
    sequence: str = "P0000"
    camera: str = "lcam_front"
    start: int = 0
    end: Optional[int] = None
    step: int = 11
    max_depth_m: float = 20.0
    cleaned_labels: Optional[Path] = None
    output_resolution: Optional[Tuple[int, int]] = (480, 640)

    def __post_init__(self) -> None:
        if self.start < 0 or self.step <= 0:
            raise ValueError("invalid frame range")
        if self.end is not None and self.end < self.start:
            raise ValueError("end must be at least start")
        if self.max_depth_m <= 0.0:
            raise ValueError("max_depth_m must be positive")
        if self.output_resolution is not None and (
            len(self.output_resolution) != 2
            or min(self.output_resolution) <= 0
        ):
            raise ValueError("invalid output_resolution")


class TartanGroundDataset:
    """Iterate a single forward TartanGround trajectory deterministically."""

    original_height = 640
    original_width = 640

    def __init__(self, config: TartanGroundDatasetConfig) -> None:
        self.config = config
        self.scene_dir = Path(config.root) / config.scene
        self.sequence_dir = (
            self.scene_dir / config.partition / config.sequence
        )
        self.pose_path = self.sequence_dir / f"pose_{config.camera}.txt"
        if not self.pose_path.is_file():
            raise FileNotFoundError(self.pose_path)
        self._poses = self._read_poses(self.pose_path)
        self.intrinsics = np.asarray(
            [[320.0, 0.0, 320.0], [0.0, 320.0, 320.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        if config.output_resolution is not None:
            height, width = config.output_resolution
            self.intrinsics[0] *= width / self.original_width
            self.intrinsics[1] *= height / self.original_height
        label_path = (
            Path(config.cleaned_labels)
            if config.cleaned_labels is not None
            else self.scene_dir / "seg_label_clean.json"
        )
        self.label_path = label_path
        (
            self.class_names,
            self._raw_to_class,
            self.label_mapping_paths,
        ) = self._read_label_mapping(label_path, self.scene_dir)

    @staticmethod
    def _read_poses(path: Path) -> np.ndarray:
        values = np.loadtxt(path, dtype=np.float64)
        if values.ndim == 1:
            values = values[None, :]
        if values.shape[1] != 7:
            raise ValueError(f"expected Nx7 poses in {path}")
        poses = np.repeat(np.eye(4, dtype=np.float64)[None], len(values), axis=0)
        poses[:, :3, :3] = Rotation.from_quat(values[:, 3:]).as_matrix()
        poses[:, :3, 3] = values[:, :3]
        # TartanGround camera/world coordinates are forward-right-down.  The
        # RGB-D projection interface uses right-down-forward.  Conjugating the
        # pose changes both world and camera bases and exactly matches
        # RayFronts geometry3d.transform_pose_4x4.
        rdf_from_frd = np.asarray(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        basis = np.eye(4, dtype=np.float64)
        basis[:3, :3] = rdf_from_frd
        return (basis @ poses @ np.linalg.inv(basis)).astype(np.float32)

    @staticmethod
    def _read_label_mapping(
        path: Path, auxiliary_directory: Optional[Path] = None
    ) -> Tuple[Tuple[str, ...], Dict[int, int], Dict[str, Path]]:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        name_map = payload.get("name_map")
        if not isinstance(name_map, dict):
            raise ValueError(f"{path} has no name_map")
        names = tuple(sorted(str(name) for name in name_map))
        name_to_index = {name: index + 1 for index, name in enumerate(names)}
        # The final TartanGround release stores palette values in
        # seg_label_map.json, while RayFronts' cleaned file refers to the
        # ordinal IDs in seg_label.json.  Translate ordinal -> original name ->
        # encoded pixel value.  The direct-ID fallback supports older releases
        # and compact synthetic tests.
        ordinal_to_pixel: Dict[int, int] = {}
        mapping_paths = {"cleaned": path}
        original_path = None
        palette_path = None
        candidate_directories = [path.parent]
        if auxiliary_directory is not None:
            auxiliary_directory = Path(auxiliary_directory)
            if auxiliary_directory not in candidate_directories:
                candidate_directories.append(auxiliary_directory)
        for directory in candidate_directories:
            candidate_original = directory / "seg_label.json"
            candidate_palette = directory / "seg_label_map.json"
            if candidate_original.is_file() and candidate_palette.is_file():
                original_path = candidate_original
                palette_path = candidate_palette
                break
        if original_path is not None and palette_path is not None:
            mapping_paths.update(original=original_path, palette=palette_path)
            with original_path.open("r", encoding="utf-8") as stream:
                original = json.load(stream).get("name_map", {})
            with palette_path.open("r", encoding="utf-8") as stream:
                palette = json.load(stream).get("name_map", {})
            for original_name, ordinal in original.items():
                if original_name in palette:
                    ordinal_to_pixel[int(ordinal)] = int(palette[original_name])
        raw_to_class: Dict[int, int] = {}
        for name, raw_ids in name_map.items():
            if isinstance(raw_ids, int):
                raw_ids = [raw_ids]
            for raw_id in raw_ids:
                pixel_id = ordinal_to_pixel.get(int(raw_id), int(raw_id))
                raw_to_class[pixel_id] = name_to_index[str(name)]
        return ("",) + names, raw_to_class, mapping_paths

    def __len__(self) -> int:
        stop = len(self._poses) if self.config.end is None else min(
            self.config.end, len(self._poses)
        )
        return max(0, (stop - self.config.start + self.config.step - 1) // self.config.step)

    def selected_indices(self) -> Tuple[int, ...]:
        stop = len(self._poses) if self.config.end is None else min(
            self.config.end, len(self._poses)
        )
        return tuple(range(self.config.start, stop, self.config.step))

    def _image_path(self, frame_id: int, modality: str, suffix: str) -> Path:
        camera = self.config.camera
        return (
            self.sequence_dir / f"{modality}_{camera}"
            / f"{frame_id:06d}_{camera}{suffix}"
        )

    @staticmethod
    def _decode_depth(path: Path) -> np.ndarray:
        rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            raise FileNotFoundError(path)
        if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError(f"unexpected TartanGround depth encoding: {path}")
        return np.ascontiguousarray(rgba.view("<f4")[:, :, 0], dtype=np.float32)

    def _decode_semantics(self, path: Path) -> np.ndarray:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(path)
        if raw.ndim == 3:
            if np.all(raw == raw[:, :, :1]):
                raw = raw[:, :, 0]
            else:
                raise ValueError(f"expected indexed semantic PNG: {path}")
        out = np.zeros(raw.shape, dtype=np.uint16)
        for raw_id, class_id in self._raw_to_class.items():
            out[raw == raw_id] = class_id
        return out

    def __iter__(self) -> Iterator[SemanticFrame]:
        for frame_id in self.selected_indices():
            rgb_path = self._image_path(frame_id, "image", ".png")
            depth_path = self._image_path(frame_id, "depth", "_depth.png")
            semantic_path = self._image_path(frame_id, "seg", "_seg.png")
            rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if rgb_bgr is None:
                raise FileNotFoundError(rgb_path)
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            depth = self._decode_depth(depth_path)
            depth[(depth <= 0.0) | (depth > self.config.max_depth_m)] = np.nan
            semantic = self._decode_semantics(semantic_path)
            if self.config.output_resolution is not None:
                height, width = self.config.output_resolution
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
                depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
                semantic = cv2.resize(
                    semantic, (width, height), interpolation=cv2.INTER_NEAREST
                )
            if rgb.shape[:2] != depth.shape or semantic.shape != depth.shape:
                raise ValueError(f"unaligned modalities for frame {frame_id}")
            yield SemanticFrame(
                frame_id=frame_id,
                rgb=rgb,
                depth_m=depth,
                world_from_camera=self._poses[frame_id],
                intrinsics=self.intrinsics,
                ground_truth_labels=semantic,
            )
