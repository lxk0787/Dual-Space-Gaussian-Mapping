"""Organized outdoor LiDAR geometry for the native pinhole GMMap frontend.

GMMap's SPGF implementation consumes organized pinhole depth.  Projecting a
sparse Velodyne scan into the RGB camera destroys scanline adjacency and drops
most of the 360-degree surface.  This module instead partitions each scan into
non-overlapping virtual perspective sectors.  Every valid return is assigned
to exactly one sector, preserving angular neighbourhoods without counting
overlap twice.  The native GMMap code and its occupied/free ray model remain
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np

from .semantic_map import GeometryView


@dataclass(frozen=True)
class OrganizedLidarConfig:
    sectors: int = 4
    width: int = 512
    height: int = 64
    horizontal_fov_deg: float = 100.0
    vertical_up_deg: float = 5.0
    vertical_down_deg: float = 25.0
    min_range_m: float = 1.0
    max_range_m: float = 80.0
    near_width: Optional[int] = None
    near_max_range_m: float = 20.0

    def __post_init__(self) -> None:
        if self.sectors < 3 or self.width <= 1 or self.height <= 1:
            raise ValueError("invalid organized LiDAR atlas shape")
        sector_step = 360.0 / self.sectors
        if not sector_step <= self.horizontal_fov_deg < 180.0:
            raise ValueError(
                "horizontal FOV must cover a sector and remain below 180 degrees"
            )
        if self.vertical_up_deg <= 0.0 or self.vertical_down_deg <= 0.0:
            raise ValueError("vertical LiDAR limits must straddle the horizon")
        if not 0.0 <= self.min_range_m < self.max_range_m:
            raise ValueError("invalid LiDAR range limits")
        if self.near_width is not None:
            if not 2 <= self.near_width <= self.width:
                raise ValueError("near_width must be in [2, width]")
            if not self.min_range_m < self.near_max_range_m < self.max_range_m:
                raise ValueError(
                    "near_max_range_m must lie inside the LiDAR range limits"
                )


class OrganizedLidarProjector:
    """Convert Velodyne XYZ returns into unique organized perspective views."""

    def __init__(self, config: OrganizedLidarConfig) -> None:
        self.config = config
        half_fov = np.deg2rad(config.horizontal_fov_deg * 0.5)
        fx = (config.width - 1) / (2.0 * np.tan(half_fov))
        up = np.deg2rad(config.vertical_up_deg)
        down = np.deg2rad(config.vertical_down_deg)
        fy = (config.height - 1) / (np.tan(up) + np.tan(down))
        self.intrinsics = np.asarray(
            [
                [fx, 0.0, 0.5 * (config.width - 1)],
                [0.0, fy, fy * np.tan(up)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.image_size = (config.height, config.width)
        self._sector_step = 2.0 * np.pi / config.sectors
        self._sector_centers = tuple(
            index * self._sector_step for index in range(config.sectors)
        )

    @staticmethod
    def camera_from_lidar(yaw: float) -> np.ndarray:
        """Return camera-from-LiDAR for x-forward/y-left/z-up LiDAR axes."""
        sine, cosine = np.sin(yaw), np.cos(yaw)
        result = np.eye(4, dtype=np.float64)
        # Camera x points right, y points down and z points forward.
        result[:3, :3] = np.asarray(
            [
                [sine, -cosine, 0.0],
                [0.0, 0.0, -1.0],
                [cosine, sine, 0.0],
            ],
            dtype=np.float64,
        )
        return result

    def project(
        self, scan: np.ndarray, world_from_lidar: np.ndarray
    ) -> Tuple[GeometryView, ...]:
        scan = np.asarray(scan, dtype=np.float32).reshape(-1, 4)
        world_from_lidar = np.asarray(world_from_lidar, dtype=np.float64)
        if world_from_lidar.shape != (4, 4):
            raise ValueError("world_from_lidar must be 4x4")
        xyz = scan[:, :3].astype(np.float64, copy=False)
        radial = np.linalg.norm(xyz, axis=1)
        finite = np.all(np.isfinite(xyz), axis=1) & np.isfinite(radial)
        finite &= radial >= self.config.min_range_m
        finite &= radial <= self.config.max_range_m
        azimuth = np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2.0 * np.pi)
        # Nearest sector centre.  This is the only ownership decision, hence a
        # return can never be integrated twice even though sector FOVs overlap.
        owner = np.floor(
            np.mod(azimuth + 0.5 * self._sector_step, 2.0 * np.pi)
            / self._sector_step
        ).astype(np.int64)
        views = []
        for sector, yaw in enumerate(self._sector_centers):
            camera_from_lidar = self.camera_from_lidar(yaw)
            chosen = np.flatnonzero(finite & (owner == sector))
            depth = np.full(self.image_size, np.nan, dtype=np.float32)
            if len(chosen):
                homogeneous = np.ones((len(chosen), 4), dtype=np.float64)
                homogeneous[:, :3] = xyz[chosen]
                camera = (camera_from_lidar @ homogeneous.T).T[:, :3]
                z = camera[:, 2]
                u = np.rint(
                    self.intrinsics[0, 0] * camera[:, 0] / z
                    + self.intrinsics[0, 2]
                ).astype(np.int64)
                v = np.rint(
                    self.intrinsics[1, 1] * camera[:, 1] / z
                    + self.intrinsics[1, 2]
                ).astype(np.int64)
                inside = (
                    (z > 0.0)
                    & (u >= 0)
                    & (u < self.config.width)
                    & (v >= 0)
                    & (v < self.config.height)
                )
                if np.any(inside):
                    u, v, z = u[inside], v[inside], z[inside]
                    original = chosen[inside]
                    # Metric detail demand grows with range: nearby returns can
                    # share a coarser angular bin while distant returns retain
                    # the full atlas resolution.  The virtual camera itself is
                    # unchanged, so every view remains compatible with one
                    # native GMMap camera model and every return is still owned
                    # by exactly one sector.
                    if self.config.near_width is not None:
                        near = radial[original] < self.config.near_max_range_m
                        near_bin = np.rint(
                            u[near]
                            * (self.config.near_width - 1)
                            / (self.config.width - 1)
                        )
                        u[near] = np.rint(
                            near_bin
                            * (self.config.width - 1)
                            / (self.config.near_width - 1)
                        ).astype(np.int64)
                    # Deterministic z-buffer: depth, then original return index.
                    order = np.lexsort((original, z))
                    flat = v[order] * self.config.width + u[order]
                    _, first = np.unique(flat, return_index=True)
                    winners = order[first]
                    depth.reshape(-1)[flat[first]] = z[winners].astype(np.float32)
            views.append(
                GeometryView(
                    depth_m=depth,
                    world_from_camera=(
                        world_from_lidar @ np.linalg.inv(camera_from_lidar)
                    ).astype(np.float32),
                    intrinsics=self.intrinsics,
                )
            )
        return tuple(views)

    def camera_model(self) -> Tuple[Tuple[int, int], np.ndarray]:
        return self.image_size, self.intrinsics.copy()


def organized_lidar_config_from_mapping(
    gmmap: Mapping[str, object], *, default_max_range_m: float
) -> Optional[OrganizedLidarConfig]:
    """Resolve the auditable geometry switch from a benchmark mapping."""
    source = str(gmmap.get("geometry_source", "camera_projected_depth"))
    if source == "camera_projected_depth":
        return None
    if source != "organized_lidar_atlas":
        raise ValueError(f"unsupported GMMap outdoor geometry source: {source}")
    raw = dict(gmmap.get("organized_lidar", {}))
    accepted = set(OrganizedLidarConfig.__dataclass_fields__)
    unknown = set(raw) - accepted
    if unknown:
        raise KeyError(f"unknown organized LiDAR option(s): {sorted(unknown)}")
    raw.setdefault("max_range_m", float(default_max_range_m))
    return OrganizedLidarConfig(**raw)
