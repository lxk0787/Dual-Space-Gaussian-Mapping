"""Auditable TartanGround-to-OVI cache helpers.

The adapter deliberately exports RGB-D and poses only.  Semantic ground truth
is never written into the mapping cache, which prevents accidental oracle
leakage into OVI association or language-feature aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class OviOutdoorProtocol:
    """Explicit parameters that differ from OVI-MAP's indoor defaults."""

    max_depth_m: float = 100.0
    depth_units_per_m: float = 100.0
    tsdf_voxel_size_m: float = 0.20
    visible_area_threshold_pixels: int = 256
    view_bbox_voxel_m: float = 0.20

    def __post_init__(self) -> None:
        if self.max_depth_m <= 0.0:
            raise ValueError("max_depth_m must be positive")
        if self.depth_units_per_m <= 0.0:
            raise ValueError("depth_units_per_m must be positive")
        if self.max_depth_m * self.depth_units_per_m > np.iinfo(np.uint16).max:
            raise ValueError("depth protocol exceeds uint16 encoding range")
        if self.tsdf_voxel_size_m <= 0.0:
            raise ValueError("tsdf_voxel_size_m must be positive")
        if self.visible_area_threshold_pixels <= 0:
            raise ValueError("visible_area_threshold_pixels must be positive")
        if self.view_bbox_voxel_m <= 0.0:
            raise ValueError("view_bbox_voxel_m must be positive")

    @property
    def depth_resolution_m(self) -> float:
        return 1.0 / self.depth_units_per_m

    def ovi_arguments(self) -> Dict[str, object]:
        """Return the exact adapted OVI flags for a resolved manifest."""

        return {
            "depth_scale": self.depth_units_per_m,
            "raycast_max_depth_m": self.max_depth_m,
            "tsdf_max_ray_length_m": self.max_depth_m,
            "tsdf_voxel_size_m": self.tsdf_voxel_size_m,
            "visible_area_threshold_pixels": self.visible_area_threshold_pixels,
            "view_bbox_voxel_m": self.view_bbox_voxel_m,
        }


def encode_depth_uint16(depth_m: np.ndarray, protocol: OviOutdoorProtocol) -> np.ndarray:
    """Quantize metric depth while mapping invalid/out-of-range samples to zero."""

    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0) & (depth < protocol.max_depth_m)
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    values = np.rint(depth[valid] * protocol.depth_units_per_m)
    encoded[valid] = np.clip(values, 1, np.iinfo(np.uint16).max).astype(np.uint16)
    return encoded


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_ovi_colors(colors, predictions, *, label_dtype=np.uint16, instance_dtype=np.uint32):
    """Exact palette lookup in O(N log objects), not one full scan per object.

    The dictionary already defines the same last-write collision policy as the
    original object loop. Unknown colors remain zero. No spatial relabeling.
    """
    colors = np.asarray(colors)
    if colors.ndim != 2 or colors.shape[1] != 3 or colors.dtype != np.uint8:
        raise ValueError('uint8 Nx3 native palette required')
    labels = np.zeros(len(colors), dtype=label_dtype)
    instances = np.zeros(len(colors), dtype=instance_dtype)
    if not predictions or not len(colors):
        return labels, instances
    def packed(values):
        x = np.asarray(values, np.uint32)
        return (x[:,0]<<16) | (x[:,1]<<8) | x[:,2]
    keys = sorted(predictions)
    codes = packed(colors)
    palette = packed(keys)
    indices = np.searchsorted(palette, codes)
    clipped = np.minimum(indices,len(keys)-1)
    valid = (indices<len(keys)) & (palette[clipped]==codes)
    ids = np.asarray([predictions[k][0] for k in keys],dtype=instance_dtype)
    classes = np.asarray([predictions[k][1] for k in keys],dtype=label_dtype)
    labels[valid] = classes[clipped[valid]]
    instances[valid] = ids[clipped[valid]]
    return labels, instances
