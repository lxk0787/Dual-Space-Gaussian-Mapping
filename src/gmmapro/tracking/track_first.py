"""Causal geometry-only track-first association.

Tentative identities are supported by a short history of posed RGB-D surface
observations.  This history is intentionally independent from native Gaussian
instance evidence: a provisional ID can therefore be re-observed before it is
allowed to write into the map.  All histories are bounded and deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TrackFirstConfig:
    window: int = 5
    lock_threshold: float = 0.20
    component_weight: float = 0.35
    reprojection_weight: float = 0.35
    native_weight: float = 0.20
    aabb_weight: float = 0.10
    minimum_cues: int = 2
    strong_reprojection: float = 0.50
    aabb_gap_m: float = 0.08
    minimum_confirmed_observations: int = 3
    tentative_max_age: int = 10
    commit_consensus_ratio: float = 0.60
    history_points_per_observation: int = 256
    depth_tolerance_m: float = 0.05
    depth_tolerance_relative: float = 0.02
    observation_history_enabled: bool = False
    robust_history_enabled: bool = False
    support_points_total: int = 2048
    support_voxel_m: float = 0.04
    projection_splat_radius_px: int = 2
    projection_min_support: int = 16
    tentative_max_misses: int = 10
    native_continuity_guard: bool = False
    confirmed_match_cascade: bool = False
    visibility_conditioned_affinity: bool = False
    visible_contradiction_gate: bool = False
    visible_contradiction_min_fraction: float = 0.10
    visible_contradiction_max_overlap: float = 0.02
    visible_contradiction_min_depth_consistency: float = 0.50
    retired_tentative_alias: bool = False
    sparse_transport_enabled: bool = False
    sparse_transport_temperature: float = 0.05
    sparse_transport_iterations: int = 40
    projection_cuda_enabled: bool = False

    def __post_init__(self):
        weights = (self.component_weight, self.reprojection_weight,
                   self.native_weight, self.aabb_weight)
        if self.window <= 0 or not 0.0 <= self.lock_threshold <= 1.0:
            raise ValueError("invalid track-first window/threshold")
        if any(value < 0.0 for value in weights) or not np.isclose(sum(weights), 1.0):
            raise ValueError("track-first affinity weights must sum to one")
        if self.minimum_cues <= 0 or not 0.0 <= self.strong_reprojection <= 1.0:
            raise ValueError("invalid track-first cue gate")
        if self.aabb_gap_m <= 0.0:
            raise ValueError("track-first AABB gap must be positive")
        if (
            self.observation_history_enabled
            and not 1 <= self.minimum_confirmed_observations <= self.window
        ):
            raise ValueError("confirmed observations must lie in the track window")
        if self.observation_history_enabled and self.tentative_max_age < self.window:
            raise ValueError("tentative max age must cover the track window")
        if not 0.0 <= self.commit_consensus_ratio <= 1.0:
            raise ValueError("invalid track commit consensus ratio")
        if self.history_points_per_observation <= 0:
            raise ValueError("track history point budget must be positive")
        if self.support_points_total < self.history_points_per_observation:
            raise ValueError("persistent support must cover one observation")
        if self.support_voxel_m <= 0.0:
            raise ValueError("track support voxel size must be positive")
        if self.projection_splat_radius_px < 0 or self.projection_min_support <= 0:
            raise ValueError("invalid robust projection support")
        if self.tentative_max_misses <= 0:
            raise ValueError("tentative max misses must be positive")
        if self.depth_tolerance_m < 0.0 or self.depth_tolerance_relative < 0.0:
            raise ValueError("track reprojection depth tolerance must be non-negative")
        if not 0.0 <= self.visible_contradiction_min_fraction <= 1.0:
            raise ValueError("invalid visible-contradiction visibility threshold")
        if not 0.0 <= self.visible_contradiction_max_overlap <= 1.0:
            raise ValueError("invalid visible-contradiction overlap threshold")
        if not 0.0 <= self.visible_contradiction_min_depth_consistency <= 1.0:
            raise ValueError("invalid visible-contradiction depth threshold")
        if self.sparse_transport_enabled and (
            self.sparse_transport_temperature <= 0.0
            or self.sparse_transport_iterations <= 0
        ):
            raise ValueError("invalid sparse transport configuration")


@dataclass(frozen=True)
class ProjectionContext:
    frame_id: int
    depth_m: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray


@dataclass(frozen=True)
class TrackObservation:
    frame_id: int
    entity_id: int
    native_scores: Tuple[Tuple[int, float], ...] = ()
    component_histogram: Tuple[Tuple[int, float], ...] = ()
    # Retained for backward-compatible synthetic tests.  Production v3 obtains
    # this cue from the track's own posed surface history instead.
    reprojection_scores: Tuple[Tuple[int, float], ...] = ()
    bounds_min_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds_max_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    depth_consistency: float = 1.0
    visible_fraction: float = 1.0
    occluded: bool = False
    mask: Optional[np.ndarray] = None
    surface_points_world: Optional[np.ndarray] = None
    # Structural fragments originating from one CropFormer region may share an
    # object identity.  Zero means that no reliable source grouping is known.
    source_group_id: int = 0
    structural_region_ids: Tuple[int, ...] = ()


@dataclass
class _Track:
    instance_id: int
    component_histogram: Dict[int, float] = field(default_factory=dict)
    bounds_min_xyz: np.ndarray = field(default_factory=lambda: np.full(3, np.inf))
    bounds_max_xyz: np.ndarray = field(default_factory=lambda: np.full(3, -np.inf))
    component_history: list[Tuple[int, Dict[int, float]]] = field(default_factory=list)
    bounds_history: list[Tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)
    surface_history: list[Tuple[int, np.ndarray]] = field(default_factory=list)
    observed_frames: list[int] = field(default_factory=list)
    observed_ticks: list[int] = field(default_factory=list)
    hypotheses: list[Tuple[int, int, Tuple[Tuple[int, float], ...]]] = field(default_factory=list)
    top1_agreement: list[bool] = field(default_factory=list)
    committed: bool = False
    misses: int = 0
    birth_tick: int = 0
    last_seen_tick: int = 0
    total_observations: int = 0
    support_points_world: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), np.float32)
    )
    support_component_histogram: Dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _ProjectedTrack:
    pixel_ids: np.ndarray
    footprint_pixel_ids: np.ndarray
    visible_fraction: float
    depth_consistency: float
    comparable_support: int
    bounds_rc: Tuple[int, int, int, int]


class TrackFirstAssociation:
    """Bounded-window association using component, projection and 3-D cues."""

    def __init__(
        self, window: int = 5, lock_threshold: float = 0.20,
        config: TrackFirstConfig | None = None,
    ) -> None:
        self.config = config or TrackFirstConfig(
            window=window, lock_threshold=lock_threshold,
            tentative_max_age=max(2 * window, window),
            minimum_confirmed_observations=min(3, window),
        )
        self.window = int(self.config.window)
        self.lock_threshold = float(self.config.lock_threshold)
        self._tracks: Dict[int, _Track] = {}
        self._component_to_tracks: Dict[int, set[int]] = {}
        self._tick = 0
        self._retired_ids: list[int] = []
        self._retired_aliases: list[Tuple[int, int]] = []
        self._shadow_support: Dict[Tuple[int, int], set[int]] = {}
        self._shadow_conflicts: Dict[Tuple[int, int], set[int]] = {}
        self.frames = 0
        self.births = 0
        self.retired = 0
        self.misses = 0
        self.occlusion_misses_suppressed = 0
        self.cannot_link_rejections = 0
        self.visible_contradiction_rejections = 0
        self.committed_cascade_matches = 0
        self.tentative_cascade_matches = 0
        self.retired_tentative_aliases = 0
        self.last_scores: Tuple[float, ...] = ()
        self.last_reprojection_scores: Tuple[float, ...] = ()
        self.last_depth_consistency: Tuple[float, ...] = ()
        self.last_visible_fraction: Tuple[float, ...] = ()
        self.last_candidate_cues: Tuple[Tuple[Tuple[int, Tuple[float, ...]], ...], ...] = ()
        self.transport_edges = 0
        self.transport_iterations = 0
        self.last_transport_probabilities: Tuple[float, ...] = ()

    @staticmethod
    def _normalized(values: Iterable[Tuple[int, float]]) -> Dict[int, float]:
        result = {int(key): max(0.0, float(value)) for key, value in values}
        total = sum(result.values())
        return {key: value / total for key, value in result.items()} if total > 0 else {}

    @classmethod
    def _histogram_overlap(cls, observation, track) -> float:
        left = cls._normalized(observation)
        right = cls._normalized(track.items())
        return float(sum(min(value, right.get(key, 0.0)) for key, value in left.items()))

    @staticmethod
    def _deterministic_sample(points: Optional[np.ndarray], maximum: int) -> np.ndarray:
        if points is None:
            return np.empty((0, 3), np.float32)
        values = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        values = values[np.all(np.isfinite(values), axis=1)]
        if len(values) <= maximum:
            return values.copy()
        indices = np.linspace(0, len(values) - 1, maximum, dtype=np.int64)
        return values[indices].copy()

    def _merge_persistent_support(
        self, current: np.ndarray, observation: np.ndarray,
    ) -> np.ndarray:
        """Maintain a deterministic, bounded world-space surface sketch.

        One representative is kept per metric voxel.  Unlike the short motion
        history, this sketch survives viewpoint changes and is therefore able
        to reconnect the opposite side of an already observed object without
        storing appearance or semantic features.
        """
        if len(current) == 0:
            combined = np.asarray(observation, dtype=np.float32).reshape(-1, 3)
        elif len(observation) == 0:
            combined = np.asarray(current, dtype=np.float32).reshape(-1, 3)
        else:
            combined = np.concatenate((current, observation), axis=0).astype(
                np.float32, copy=False
            )
        if len(combined) == 0:
            return np.empty((0, 3), np.float32)
        voxel = np.floor(combined / self.config.support_voxel_m).astype(np.int64)
        order = np.lexsort((
            combined[:, 2], combined[:, 1], combined[:, 0],
            voxel[:, 2], voxel[:, 1], voxel[:, 0],
        ))
        sorted_voxel = voxel[order]
        keep = np.ones(len(order), dtype=bool)
        keep[1:] = np.any(sorted_voxel[1:] != sorted_voxel[:-1], axis=1)
        representatives = combined[order[keep]]
        maximum = self.config.support_points_total
        if len(representatives) > maximum:
            indices = np.linspace(0, len(representatives) - 1, maximum, dtype=np.int64)
            representatives = representatives[indices]
        return representatives.astype(np.float32, copy=True)

    def _aabb_affinity(self, observation: TrackObservation, track: _Track) -> float:
        lower = np.asarray(observation.bounds_min_xyz, dtype=np.float64)
        upper = np.asarray(observation.bounds_max_xyz, dtype=np.float64)
        if not np.all(np.isfinite(track.bounds_min_xyz)):
            return 0.0
        intersection = np.maximum(
            0.0, np.minimum(upper, track.bounds_max_xyz) - np.maximum(lower, track.bounds_min_xyz)
        )
        intersection_volume = float(np.prod(intersection))
        observation_volume = float(np.prod(np.maximum(upper - lower, 1.0e-6)))
        track_volume = float(np.prod(np.maximum(track.bounds_max_xyz - track.bounds_min_xyz, 1.0e-6)))
        union = observation_volume + track_volume - intersection_volume
        if intersection_volume > 0.0:
            return intersection_volume / max(union, 1.0e-12)
        gap = np.maximum(np.maximum(lower - track.bounds_max_xyz, track.bounds_min_xyz - upper), 0.0)
        return float(np.exp(-np.linalg.norm(gap) / self.config.aabb_gap_m))

    def _project_tracks(
        self, context: Optional[ProjectionContext]
    ) -> Dict[int, _ProjectedTrack]:
        if context is None:
            return {}
        depth = np.asarray(context.depth_m, dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError("track projection depth must be HxW")
        height, width = depth.shape
        intrinsics = np.asarray(context.intrinsics, dtype=np.float64)
        camera_from_world = np.linalg.inv(
            np.asarray(context.world_from_camera, dtype=np.float64)
        )
        projected: Dict[int, _ProjectedTrack] = {}
        batches = []
        batch_ids = []
        for instance_id in sorted(self._tracks):
            track = self._tracks[instance_id]
            if self.config.robust_history_enabled:
                points = track.support_points_world
            elif track.surface_history:
                points = np.concatenate([item[1] for item in track.surface_history], axis=0)
            else:
                points = np.empty((0, 3), np.float32)
            if len(points) == 0:
                continue
            batches.append(np.asarray(points, dtype=np.float64).reshape(-1, 3))
            batch_ids.append(int(instance_id))
        if not batches:
            return projected
        if self.config.projection_cuda_enabled:
            accelerated = self._project_tracks_cuda(
                batches, batch_ids, context, camera_from_world
            )
            if accelerated is not None:
                return accelerated
        offsets = np.cumsum([0] + [len(values) for values in batches])
        camera_all = np.concatenate(batches, axis=0) @ camera_from_world[:3, :3].T
        camera_all += camera_from_world[:3, 3]
        for batch_index, instance_id in enumerate(batch_ids):
            camera = camera_all[offsets[batch_index]:offsets[batch_index + 1]]
            positive = camera[:, 2] > 1.0e-6
            if not np.any(positive):
                continue
            camera = camera[positive]
            columns = np.rint(
                intrinsics[0, 0] * camera[:, 0] / camera[:, 2] + intrinsics[0, 2]
            ).astype(np.int64)
            rows = np.rint(
                intrinsics[1, 1] * camera[:, 1] / camera[:, 2] + intrinsics[1, 2]
            ).astype(np.int64)
            inside = (
                (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
            )
            if not np.any(inside):
                continue
            rows, columns, z = rows[inside], columns[inside], camera[inside, 2]
            observed = depth[rows, columns]
            valid_depth = np.isfinite(observed) & (observed > 0.0)
            tolerance = (
                self.config.depth_tolerance_m
                + self.config.depth_tolerance_relative * np.maximum(observed, z)
            )
            occluded = valid_depth & (observed + tolerance < z)
            comparable = valid_depth & ~occluded
            consistent = comparable & (np.abs(observed - z) <= tolerance)
            pixel_ids = np.unique(rows[consistent] * width + columns[consistent])
            footprint_ids = pixel_ids
            if (
                self.config.robust_history_enabled
                and len(pixel_ids)
                and self.config.projection_splat_radius_px > 0
            ):
                radius = self.config.projection_splat_radius_px
                core_rows = pixel_ids // width
                core_columns = pixel_ids % width
                expanded = []
                for row_offset in range(-radius, radius + 1):
                    for column_offset in range(-radius, radius + 1):
                        expanded_rows = core_rows + row_offset
                        expanded_columns = core_columns + column_offset
                        inside_expansion = (
                            (expanded_rows >= 0) & (expanded_rows < height)
                            & (expanded_columns >= 0) & (expanded_columns < width)
                        )
                        expanded.append(
                            expanded_rows[inside_expansion] * width
                            + expanded_columns[inside_expansion]
                        )
                footprint_ids = np.unique(np.concatenate(expanded))
            projected[instance_id] = _ProjectedTrack(
                pixel_ids=pixel_ids.astype(np.int64, copy=False),
                footprint_pixel_ids=footprint_ids.astype(np.int64, copy=False),
                visible_fraction=float(np.count_nonzero(comparable) / max(len(z), 1)),
                depth_consistency=float(
                    np.count_nonzero(consistent) / max(np.count_nonzero(comparable), 1)
                ),
                comparable_support=int(np.count_nonzero(comparable)),
                bounds_rc=(
                    int(np.min(footprint_ids // width)) if len(footprint_ids) else 0,
                    int(np.max(footprint_ids // width)) + 1 if len(footprint_ids) else 0,
                    int(np.min(footprint_ids % width)) if len(footprint_ids) else 0,
                    int(np.max(footprint_ids % width)) + 1 if len(footprint_ids) else 0,
                ),
            )
        return projected

    def _project_tracks_cuda(
        self, batches, batch_ids, context, camera_from_world,
    ) -> Optional[Dict[int, _ProjectedTrack]]:
        """Batch camera projection and depth tests on the selected CUDA device."""
        try:
            import torch
        except ImportError:
            return None
        if not torch.cuda.is_available():
            return None
        depth_numpy = np.asarray(context.depth_m, dtype=np.float32)
        height, width = depth_numpy.shape
        intrinsics = np.asarray(context.intrinsics, dtype=np.float32)
        offsets = np.cumsum([0] + [len(values) for values in batches])
        with torch.inference_mode():
            device = torch.device("cuda")
            points = torch.as_tensor(
                np.concatenate(batches, axis=0), dtype=torch.float32, device=device
            )
            transform = torch.as_tensor(
                camera_from_world, dtype=torch.float32, device=device
            )
            camera = points @ transform[:3, :3].T + transform[:3, 3]
            z = camera[:, 2]
            positive = z > 1.0e-6
            safe_z = torch.where(positive, z, torch.ones_like(z))
            columns = torch.round(
                float(intrinsics[0, 0]) * camera[:, 0] / safe_z
                + float(intrinsics[0, 2])
            ).to(torch.int64)
            rows = torch.round(
                float(intrinsics[1, 1]) * camera[:, 1] / safe_z
                + float(intrinsics[1, 2])
            ).to(torch.int64)
            inside = positive & (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
            safe_rows = rows.clamp(0, height - 1)
            safe_columns = columns.clamp(0, width - 1)
            depth = torch.as_tensor(depth_numpy, dtype=torch.float32, device=device)
            observed = depth[safe_rows, safe_columns]
            valid_depth = torch.isfinite(observed) & (observed > 0.0) & inside
            tolerance = (
                self.config.depth_tolerance_m
                + self.config.depth_tolerance_relative * torch.maximum(observed, z)
            )
            occluded = valid_depth & (observed + tolerance < z)
            comparable = valid_depth & ~occluded
            consistent = comparable & (torch.abs(observed - z) <= tolerance)
            pixel_ids = torch.where(
                consistent, rows * width + columns,
                torch.full_like(rows, -1),
            ).cpu().numpy()
            inside_numpy = inside.cpu().numpy()
            comparable_numpy = comparable.cpu().numpy()
            consistent_numpy = consistent.cpu().numpy()
        projected = {}
        for index, instance_id in enumerate(batch_ids):
            start, end = int(offsets[index]), int(offsets[index + 1])
            ids = np.unique(pixel_ids[start:end][pixel_ids[start:end] >= 0])
            footprint = ids
            if (
                self.config.robust_history_enabled and len(ids)
                and self.config.projection_splat_radius_px > 0
            ):
                radius = self.config.projection_splat_radius_px
                core_rows, core_columns = ids // width, ids % width
                expanded = []
                for row_offset in range(-radius, radius + 1):
                    for column_offset in range(-radius, radius + 1):
                        expanded_rows = core_rows + row_offset
                        expanded_columns = core_columns + column_offset
                        valid = (
                            (expanded_rows >= 0) & (expanded_rows < height)
                            & (expanded_columns >= 0) & (expanded_columns < width)
                        )
                        expanded.append(
                            expanded_rows[valid] * width + expanded_columns[valid]
                        )
                footprint = np.unique(np.concatenate(expanded))
            inside_count = int(np.count_nonzero(inside_numpy[start:end]))
            comparable_count = int(np.count_nonzero(comparable_numpy[start:end]))
            consistent_count = int(np.count_nonzero(consistent_numpy[start:end]))
            if inside_count == 0:
                continue
            projected[instance_id] = _ProjectedTrack(
                pixel_ids=ids.astype(np.int64, copy=False),
                footprint_pixel_ids=footprint.astype(np.int64, copy=False),
                visible_fraction=float(comparable_count / inside_count),
                depth_consistency=float(consistent_count / max(comparable_count, 1)),
                comparable_support=comparable_count,
                bounds_rc=(
                    int(np.min(footprint // width)) if len(footprint) else 0,
                    int(np.max(footprint // width)) + 1 if len(footprint) else 0,
                    int(np.min(footprint % width)) if len(footprint) else 0,
                    int(np.max(footprint % width)) + 1 if len(footprint) else 0,
                ),
            )
        return projected

    def _mask_overlap(self, observation: TrackObservation, projection: _ProjectedTrack) -> float:
        if observation.mask is None or len(projection.pixel_ids) == 0:
            return 0.0
        mask = np.asarray(observation.mask, dtype=bool).reshape(-1)
        if not self.config.robust_history_enabled:
            valid_ids = projection.pixel_ids[projection.pixel_ids < len(mask)]
            if len(valid_ids) == 0:
                return 0.0
            return float(np.count_nonzero(mask[valid_ids]) / len(valid_ids))
        valid_ids = projection.footprint_pixel_ids[
            projection.footprint_pixel_ids < len(mask)
        ]
        if len(valid_ids) == 0:
            return 0.0
        intersection = int(np.count_nonzero(mask[valid_ids]))
        precision = intersection / len(valid_ids)
        entity_area = int(np.count_nonzero(mask))
        recall = intersection / max(entity_area, 1)
        if precision <= 0.0 or recall <= 0.0:
            return 0.0
        symmetric = 2.0 * precision * recall / (precision + recall)
        support_confidence = min(
            1.0,
            projection.comparable_support / self.config.projection_min_support,
        )
        return float(symmetric * support_confidence)

    def _candidate_scores(
        self, observation: TrackObservation,
        projected_tracks: Dict[int, _ProjectedTrack],
    ) -> Tuple[Tuple[Tuple[int, float], ...], Tuple[Tuple[int, Tuple[float, ...]], ...]]:
        native = dict(observation.native_scores)
        legacy_reprojection = dict(observation.reprojection_scores)
        candidates = set(native).union(legacy_reprojection)
        for component_id, _ in observation.component_histogram:
            candidates.update(self._component_to_tracks.get(int(component_id), ()))
        history_reprojection = {}
        observation_bounds = None
        if observation.mask is not None:
            mask_rows, mask_columns = np.nonzero(np.asarray(observation.mask, dtype=bool))
            if len(mask_rows):
                observation_bounds = (
                    int(np.min(mask_rows)), int(np.max(mask_rows)) + 1,
                    int(np.min(mask_columns)), int(np.max(mask_columns)) + 1,
                )
        for instance_id, projection in projected_tracks.items():
            if observation_bounds is not None:
                row0, row1, column0, column1 = observation_bounds
                other_row0, other_row1, other_column0, other_column1 = projection.bounds_rc
                if (
                    row1 <= other_row0 or other_row1 <= row0
                    or column1 <= other_column0 or other_column1 <= column0
                ):
                    track = self._tracks.get(instance_id)
                    if track is None or self._aabb_affinity(observation, track) < 0.10:
                        continue
            score = self._mask_overlap(observation, projection)
            track = self._tracks.get(instance_id)
            if score > 0.0 or (
                track is not None and self._aabb_affinity(observation, track) >= 0.10
            ):
                candidates.add(instance_id)
                history_reprojection[instance_id] = score

        scored = []
        cue_audit = []
        for instance_id in sorted(candidates):
            track = self._tracks.get(instance_id)
            if track is None:
                continue
            track_histogram = (
                track.support_component_histogram
                if self.config.robust_history_enabled
                else track.component_histogram
            )
            component = self._histogram_overlap(
                observation.component_histogram, track_histogram
            )
            projection = projected_tracks.get(instance_id)
            projected = max(
                float(history_reprojection.get(instance_id, 0.0)),
                max(0.0, float(legacy_reprojection.get(instance_id, 0.0))),
            )
            depth_reliability = (
                projection.depth_consistency if projection is not None
                else max(0.0, min(1.0, observation.depth_consistency))
            )
            visibility = (
                projection.visible_fraction if projection is not None
                else max(0.0, min(1.0, observation.visible_fraction))
            )
            projected *= depth_reliability
            # Native evidence is excluded from the independent cue gate below:
            # it is stored on the same GMMap components and is therefore not a
            # second observation.  Historical robust presets only expose it to
            # committed tracks.  The continuity guard additionally permits a
            # tentative track to reuse a native ID, but only when the current
            # observation independently overlaps its components or reprojection.
            base = max(0.0, float(native.get(instance_id, 0.0)))
            if (
                self.config.robust_history_enabled
                and not track.committed
                and not self.config.native_continuity_guard
            ):
                base = 0.0
            aabb = self._aabb_affinity(observation, track)
            if self.config.robust_history_enabled:
                # Projection and AABB share the same geometry; component and
                # native evidence are likewise correlated.  Count independent
                # evidence groups rather than four nominal scalar features.
                cues = int(component >= 0.10) + int(projected >= 0.10)
            else:
                cues = sum(value >= 0.10 for value in (component, projected, base, aabb))
            affinity = (
                self.config.component_weight * component
                + self.config.reprojection_weight * projected
                + self.config.native_weight * base
                + self.config.aabb_weight * aabb
            )
            # All positive cues above are conditioned on the current
            # observation.  In particular, robust projected overlap is already
            # measured only on depth-comparable support.  Multiplying the
            # affinity by the fraction of the *whole persistent object* visible
            # therefore double-penalizes large objects seen through a partial
            # view and turns valid continuations into new births.
            score = (
                affinity
                if self.config.visibility_conditioned_affinity
                else visibility * affinity
            )
            if (
                self.config.native_continuity_guard
                and (component >= 0.10 or projected >= 0.10)
            ):
                # Preserve a high-confidence causal GMMap continuation instead
                # of diluting it merely because the sparse track support covers
                # only part of the current view.  Pure native feedback remains
                # impossible because the independent support predicate above is
                # mandatory.
                score = max(
                    score,
                    base if self.config.visibility_conditioned_affinity
                    else visibility * base,
                )
            contradiction = bool(
                self.config.visible_contradiction_gate
                and projection is not None
                and projection.comparable_support
                >= self.config.projection_min_support
                and visibility >= self.config.visible_contradiction_min_fraction
                and depth_reliability
                >= self.config.visible_contradiction_min_depth_consistency
                and float(history_reprojection.get(instance_id, 0.0))
                <= self.config.visible_contradiction_max_overlap
            )
            if contradiction:
                # A depth-consistent footprint that is genuinely visible but
                # does not touch this entity is negative multi-view evidence.
                # Reject correlated native/component support from a large
                # Gaussian instead of letting it merge adjacent objects.
                score = 0.0
                self.visible_contradiction_rejections += 1
            cue_audit.append((int(instance_id), (
                float(component), float(projected), float(base), float(aabb),
                float(depth_reliability), float(visibility), float(score),
            )))
            if (
                not contradiction
                and (
                    cues >= self.config.minimum_cues
                    or projected >= self.config.strong_reprojection
                )
            ):
                scored.append((int(instance_id), float(score)))
        return (
            tuple(sorted(scored, key=lambda item: (-item[1], item[0]))),
            tuple(cue_audit),
        )

    def choose(
        self,
        frame_id: int,
        observations: Sequence[TrackObservation],
        cannot_link_entities: Iterable[Tuple[int, int]] = (),
        projection_context: Optional[ProjectionContext] = None,
    ) -> Tuple[int, ...]:
        """Globally assign current entities to bounded, geometry-only tracks."""
        frame_id = int(frame_id)
        self.frames += 1
        self._tick += 1
        if self.config.observation_history_enabled:
            self._retire_stale_tentative_tracks()
        projected_tracks = self._project_tracks(
            projection_context if self.config.observation_history_enabled else None
        )
        ordered = sorted(enumerate(observations), key=lambda item: item[1].entity_id)
        scored_and_audit = [
            self._candidate_scores(observation, projected_tracks)
            for _, observation in ordered
        ]
        candidate_rows = [item[0] for item in scored_and_audit]
        self.last_candidate_cues = tuple(item[1] for item in scored_and_audit)

        track_ids = sorted({
            instance_id for scores in candidate_rows
            for instance_id, score in scores if score >= self.lock_threshold
        })
        assigned_rows: Dict[int, int] = {}
        cannot_link = {
            tuple(sorted((int(left), int(right))))
            for left, right in cannot_link_entities
            if int(left) != int(right)
        }
        if (
            ordered and track_ids and self.config.observation_history_enabled
            and self.config.sparse_transport_enabled
        ):
            from .sparse_ot import SparseTransportConfig, SparseWindowTransport

            transport = SparseWindowTransport(SparseTransportConfig(
                temperature=self.config.sparse_transport_temperature,
                iterations=self.config.sparse_transport_iterations,
            )).solve(candidate_rows, track_ids, self.lock_threshold)
            assigned_rows.update({
                row: instance_id
                for row, instance_id in enumerate(transport.assignments)
                if instance_id
            })
            self.transport_edges += transport.edges
            self.transport_iterations += transport.iterations
            self.last_transport_probabilities = transport.probabilities
            # Multiple structural fragments of one category-agnostic source
            # are one observation and may share capacity. Explicit typed
            # cannot-links still take precedence.
            if self.config.robust_history_enabled:
                for row, (_, observation) in enumerate(ordered):
                    if row in assigned_rows or observation.source_group_id <= 0:
                        continue
                    siblings = []
                    for owner_row, owner_track in assigned_rows.items():
                        owner = ordered[owner_row][1]
                        pair = tuple(sorted((observation.entity_id, owner.entity_id)))
                        if (
                            owner.source_group_id == observation.source_group_id
                            and pair not in cannot_link
                        ):
                            gap = np.maximum(
                                np.maximum(
                                    np.asarray(observation.bounds_min_xyz)
                                    - np.asarray(owner.bounds_max_xyz),
                                    np.asarray(owner.bounds_min_xyz)
                                    - np.asarray(observation.bounds_max_xyz),
                                ), 0.0,
                            )
                            if np.linalg.norm(gap) <= self.config.aabb_gap_m:
                                siblings.append((owner_track, owner_row))
                    if siblings:
                        assigned_rows[row] = min(siblings)[0]
        elif ordered and track_ids and self.config.observation_history_enabled:
            from scipy.optimize import linear_sum_assignment

            def assign_stage(stage_track_ids, stage_rows):
                stage_track_ids = tuple(sorted(stage_track_ids))
                stage_rows = tuple(sorted(stage_rows))
                if not stage_track_ids or not stage_rows:
                    return 0
                track_column = {
                    instance_id: index
                    for index, instance_id in enumerate(stage_track_ids)
                }
                scores = np.full(
                    (len(stage_rows), len(stage_track_ids) + len(stage_rows)),
                    -1.0e6,
                )
                scores[:, len(stage_track_ids):] = 0.0
                for local_row, row in enumerate(stage_rows):
                    for instance_id, score in candidate_rows[row]:
                        column = track_column.get(instance_id)
                        if column is not None and score >= self.lock_threshold:
                            scores[local_row, column] = (
                                score
                                + (len(stage_track_ids) - column) * 1.0e-12
                            )
                rows, columns = linear_sum_assignment(-scores)
                matched = 0
                for local_row, column in zip(rows, columns):
                    row = stage_rows[int(local_row)]
                    if (
                        column < len(stage_track_ids)
                        and scores[int(local_row), int(column)]
                        >= self.lock_threshold
                    ):
                        assigned_rows[row] = stage_track_ids[int(column)]
                        matched += 1
                return matched

            all_rows = tuple(range(len(ordered)))
            if self.config.confirmed_match_cascade:
                committed_ids = tuple(
                    instance_id for instance_id in track_ids
                    if self._tracks[instance_id].committed
                )
                tentative_ids = tuple(
                    instance_id for instance_id in track_ids
                    if not self._tracks[instance_id].committed
                )
                self.committed_cascade_matches += assign_stage(
                    committed_ids, all_rows
                )
                remaining_rows = tuple(
                    row for row in all_rows if row not in assigned_rows
                )
                self.tentative_cascade_matches += assign_stage(
                    tentative_ids, remaining_rows
                )
            else:
                assign_stage(track_ids, all_rows)
            if self.config.robust_history_enabled:
                # GMMap structural refinement can split one CropFormer region
                # into several current entities.  Such sibling fragments may
                # reuse the same track, while explicitly typed cannot-links
                # remain hard constraints.
                for row, (_, observation) in enumerate(ordered):
                    if row in assigned_rows or observation.source_group_id <= 0:
                        continue
                    siblings = []
                    for owner_row, owner_track in assigned_rows.items():
                        owner = ordered[owner_row][1]
                        pair = tuple(sorted((observation.entity_id, owner.entity_id)))
                        if (
                            owner.source_group_id == observation.source_group_id
                            and pair not in cannot_link
                        ):
                            gap = np.maximum(
                                np.maximum(
                                    np.asarray(observation.bounds_min_xyz)
                                    - np.asarray(owner.bounds_max_xyz),
                                    np.asarray(owner.bounds_min_xyz)
                                    - np.asarray(observation.bounds_max_xyz),
                                ),
                                0.0,
                            )
                            if np.linalg.norm(gap) <= self.config.aabb_gap_m:
                                siblings.append((owner_track, owner_row))
                    if siblings:
                        assigned_rows[row] = min(siblings)[0]
            if self.config.retired_tentative_alias:
                self._observe_shadowed_tentative_tracks(
                    frame_id, ordered, candidate_rows, assigned_rows, cannot_link
                )
        elif ordered:
            # Exact v2 assignment path retained for frozen historical presets.
            assigned_tracks = set()
            edges = []
            for row, candidates in enumerate(candidate_rows):
                for instance_id, score in candidates[:2]:
                    if score >= self.lock_threshold:
                        edges.append((-score, int(instance_id), row))
            for _, instance_id, row in sorted(edges):
                if row in assigned_rows or instance_id in assigned_tracks:
                    continue
                assigned_rows[row] = instance_id
                assigned_tracks.add(instance_id)

        result = [0] * len(observations)
        result_scores = [0.0] * len(observations)
        result_reprojection = [0.0] * len(observations)
        result_depth = [1.0] * len(observations)
        result_visibility = [1.0] * len(observations)
        visible_tracks = set()
        for row, (original_index, observation) in enumerate(ordered):
            instance_id = assigned_rows.get(row, 0)
            result[original_index] = instance_id
            if not instance_id:
                continue
            visible_tracks.add(instance_id)
            result_scores[original_index] = dict(candidate_rows[row]).get(instance_id, 0.0)
            projection = projected_tracks.get(instance_id)
            if projection is not None:
                result_reprojection[original_index] = self._mask_overlap(observation, projection)
                result_depth[original_index] = projection.depth_consistency
                result_visibility[original_index] = projection.visible_fraction
            self._update_track(
                self._tracks[instance_id], observation, candidate_rows[row][:2]
            )
        for instance_id, track in self._tracks.items():
            if instance_id in visible_tracks:
                continue
            if not self.config.observation_history_enabled:
                track.misses += 1
                self.misses += 1
                continue
            projection = projected_tracks.get(instance_id)
            if projection is not None and projection.visible_fraction > 0.0:
                track.misses += 1
                self.misses += 1
            else:
                self.occlusion_misses_suppressed += 1
        self.last_scores = tuple(result_scores)
        self.last_reprojection_scores = tuple(result_reprojection)
        self.last_depth_consistency = tuple(result_depth)
        self.last_visible_fraction = tuple(result_visibility)
        if not self.config.sparse_transport_enabled:
            self.last_transport_probabilities = tuple(0.0 for _ in observations)
        return tuple(result)

    def _observe_shadowed_tentative_tracks(
        self, frame_id, ordered, candidate_rows, assigned_rows, cannot_link,
    ) -> None:
        """Accumulate view consensus for duplicate provisional identities.

        A tentative track that repeatedly explains the same current entity as
        a committed winner is a duplicate hypothesis, not a new object.  The
        evidence is kept causal and category agnostic.  Conversely, if the two
        tracks win distinct cannot-linked entities in any frame, that negative
        observation is permanent and prevents later coalescence.
        """
        assigned_track_to_rows: Dict[int, list[int]] = {}
        for row, instance_id in assigned_rows.items():
            assigned_track_to_rows.setdefault(int(instance_id), []).append(int(row))
        assigned_tracks = set(assigned_track_to_rows)
        for row, committed_id in sorted(assigned_rows.items()):
            committed = self._tracks.get(int(committed_id))
            if committed is None or not committed.committed:
                continue
            for tentative_id, score in candidate_rows[row]:
                tentative = self._tracks.get(int(tentative_id))
                if (
                    int(tentative_id) == int(committed_id)
                    or tentative is None
                    or tentative.committed
                    or score < self.lock_threshold
                    or int(tentative_id) in assigned_tracks
                    or int(committed_id) >= int(tentative_id)
                ):
                    continue
                pair = (int(tentative_id), int(committed_id))
                self._shadow_support.setdefault(pair, set()).add(int(frame_id))
        committed_tracks = sorted(
            instance_id for instance_id in assigned_tracks
            if self._tracks.get(instance_id) is not None
            and self._tracks[instance_id].committed
        )
        tentative_tracks = sorted(
            instance_id for instance_id in assigned_tracks
            if self._tracks.get(instance_id) is not None
            and not self._tracks[instance_id].committed
        )
        for tentative_id in tentative_tracks:
            for committed_id in committed_tracks:
                if committed_id >= tentative_id:
                    continue
                conflict = any(
                    tuple(sorted((
                        ordered[tentative_row][1].entity_id,
                        ordered[committed_row][1].entity_id,
                    ))) in cannot_link
                    for tentative_row in assigned_track_to_rows[tentative_id]
                    for committed_row in assigned_track_to_rows[committed_id]
                )
                if conflict:
                    self._shadow_conflicts.setdefault(
                        (tentative_id, committed_id), set()
                    ).add(int(frame_id))

    def register_birth(self, instance_id: int, observation: TrackObservation) -> None:
        instance_id = int(instance_id)
        if instance_id in self._tracks:
            raise ValueError("track birth reused an existing instance ID")
        track = _Track(instance_id, birth_tick=self._tick, last_seen_tick=self._tick)
        self._tracks[instance_id] = track
        self.births += 1
        self._update_track(track, observation, ((instance_id, 1.0),))
        if self.config.robust_history_enabled:
            # A birth is not independent multi-view evidence.
            track.top1_agreement.clear()

    def _update_track(self, track, observation, hypotheses) -> None:
        frame_id = int(observation.frame_id)
        histogram = self._normalized(observation.component_histogram)
        lower = np.asarray(observation.bounds_min_xyz, dtype=np.float64)
        upper = np.asarray(observation.bounds_max_xyz, dtype=np.float64)
        points = self._deterministic_sample(
            observation.surface_points_world,
            self.config.history_points_per_observation,
        )
        if not self.config.observation_history_enabled:
            if not track.observed_frames or track.observed_frames[-1] != frame_id:
                track.observed_frames.append(frame_id)
                track.total_observations += 1
            track.observed_frames[:] = track.observed_frames[-self.window:]
            for component_id, weight in histogram.items():
                track.component_histogram[component_id] = (
                    track.component_histogram.get(component_id, 0.0) + weight
                )
            track.bounds_min_xyz = np.minimum(track.bounds_min_xyz, lower)
            track.bounds_max_xyz = np.maximum(track.bounds_max_xyz, upper)
            track.hypotheses.append(
                (frame_id, int(observation.entity_id), tuple(hypotheses[:2]))
            )
            track.hypotheses[:] = track.hypotheses[-self.window:]
            track.committed = len(set(track.observed_frames)) >= self.window
            track.last_seen_tick = self._tick
            track.misses = 0
            self._rebuild_component_index()
            return
        new_frame_observation = (
            not track.observed_frames or track.observed_frames[-1] != frame_id
        )
        if new_frame_observation:
            track.observed_frames.append(frame_id)
            track.observed_ticks.append(self._tick)
            track.total_observations += 1
            track.component_history.append((frame_id, histogram))
            track.bounds_history.append((frame_id, lower, upper))
            if len(points):
                track.surface_history.append((frame_id, points))
        if self.config.robust_history_enabled:
            # Same-frame structural siblings are one observation for temporal
            # consensus but all their surface pieces belong in the object
            # support sketch.
            track.support_points_world = self._merge_persistent_support(
                track.support_points_world, points
            )
            for component_id, weight in histogram.items():
                track.support_component_histogram[component_id] = (
                    track.support_component_histogram.get(component_id, 0.0)
                    + weight
                )
        track.observed_frames[:] = track.observed_frames[-self.window:]
        track.observed_ticks[:] = track.observed_ticks[-self.window:]
        track.component_history[:] = track.component_history[-self.window:]
        track.bounds_history[:] = track.bounds_history[-self.window:]
        track.surface_history[:] = track.surface_history[-self.window:]
        track.component_histogram.clear()
        for _, values in track.component_history:
            for component_id, weight in values.items():
                track.component_histogram[component_id] = (
                    track.component_histogram.get(component_id, 0.0) + weight
                )
        if self.config.robust_history_enabled and len(track.support_points_world):
            track.bounds_min_xyz = np.min(track.support_points_world, axis=0)
            track.bounds_max_xyz = np.max(track.support_points_world, axis=0)
        elif track.bounds_history:
            track.bounds_min_xyz = np.min(
                np.stack([item[1] for item in track.bounds_history]), axis=0
            )
            track.bounds_max_xyz = np.max(
                np.stack([item[2] for item in track.bounds_history]), axis=0
            )
        if new_frame_observation:
            track.hypotheses.append(
                (frame_id, int(observation.entity_id), tuple(hypotheses[:2]))
            )
            track.hypotheses[:] = track.hypotheses[-self.window:]
            track.top1_agreement.append(
                bool(hypotheses and int(hypotheses[0][0]) == track.instance_id)
            )
            track.top1_agreement[:] = track.top1_agreement[-self.window:]
        track.last_seen_tick = self._tick
        track.misses = 0
        consensus = float(np.mean(track.top1_agreement)) if track.top1_agreement else 0.0
        if (
            not track.committed
            and (
                self.config.robust_history_enabled
                or self._tick - track.birth_tick + 1 >= self.window
            )
            and track.total_observations >= self.config.minimum_confirmed_observations
            and len(track.top1_agreement) >= (
                self.config.minimum_confirmed_observations - 1
                if self.config.robust_history_enabled else 1
            )
            and consensus >= self.config.commit_consensus_ratio
        ):
            track.committed = True
        self._rebuild_component_index()

    def _retire_stale_tentative_tracks(self) -> None:
        retired = []
        for instance_id, track in self._tracks.items():
            if self.config.robust_history_enabled:
                stale = (
                    self._tick - track.last_seen_tick
                    > self.config.tentative_max_misses
                )
            else:
                stale = (
                    self._tick - track.birth_tick + 1 > self.config.tentative_max_age
                    and self._tick - track.last_seen_tick > 0
                )
            if not track.committed and stale:
                retired.append(instance_id)
        for instance_id in sorted(retired):
            alias_target = self._retired_alias_target(instance_id)
            if alias_target:
                self._retired_aliases.append((instance_id, alias_target))
                self.retired_tentative_aliases += 1
            del self._tracks[instance_id]
            self._retired_ids.append(instance_id)
            self.retired += 1
            for table in (self._shadow_support, self._shadow_conflicts):
                for pair in tuple(table):
                    if instance_id in pair:
                        del table[pair]
        if retired:
            self._rebuild_component_index()

    def _retired_alias_target(self, instance_id: int) -> int:
        if not self.config.retired_tentative_alias:
            return 0
        candidates = []
        for (source, target), frames in self._shadow_support.items():
            target_track = self._tracks.get(target)
            if (
                source != int(instance_id)
                or target_track is None
                or not target_track.committed
                or len(frames) < self.config.minimum_confirmed_observations
                or self._shadow_conflicts.get((source, target))
            ):
                continue
            candidates.append((-len(frames), int(target)))
        return min(candidates)[1] if candidates else 0

    def consume_retired_ids(self) -> Tuple[int, ...]:
        result = tuple(self._retired_ids)
        self._retired_ids.clear()
        return result

    def consume_retired_aliases(self) -> Tuple[Tuple[int, int], ...]:
        result = tuple(self._retired_aliases)
        self._retired_aliases.clear()
        return result

    def is_committed(self, instance_id: int) -> bool:
        track = self._tracks.get(int(instance_id))
        return bool(track and track.committed)

    def migrate_components(
        self, result_component_id: int, source_component_ids: Iterable[int]
    ) -> None:
        """Transfer stable-component history after native lineage."""
        self.migrate_component_events(((result_component_id, source_component_ids),))

    def migrate_component_events(
        self,
        events: Iterable[Tuple[int, Iterable[int]]],
    ) -> None:
        """Apply one native lineage batch and rebuild indices exactly once.

        GMMap can emit thousands of fuse/remove events for one depth frame.
        Applying those events one at a time used to scan every track and rebuild
        the reverse component index after every event.  Stable component IDs are
        never reused, so the ordered event stream can be collapsed to a final
        deterministic redirect without changing the resulting histograms.
        """
        redirect: Dict[int, int] = {}

        def resolve(component_id: int) -> int:
            path = []
            current = int(component_id)
            while current in redirect:
                path.append(current)
                current = redirect[current]
            for value in path:
                redirect[value] = current
            return current

        for result_component_id, source_component_ids in events:
            target = int(result_component_id) if result_component_id else 0
            for source in sorted({int(value) for value in source_component_ids}):
                # A native cleanup remove may follow a fuse for the retired
                # source ID. Sequential migration sees no evidence under that
                # old ID, so the cleanup must not remove the live result.
                if source == target or source in redirect:
                    continue
                redirect[source] = target
        if not redirect:
            return

        def migrate_histogram(histogram: Dict[int, float]) -> None:
            migrated: Dict[int, float] = {}
            for component_id, weight in histogram.items():
                target = resolve(component_id)
                if target:
                    migrated[target] = migrated.get(target, 0.0) + weight
            histogram.clear()
            histogram.update(migrated)

        for track in self._tracks.values():
            if not self.config.observation_history_enabled:
                migrate_histogram(track.component_histogram)
                continue
            for index, (frame_id, histogram) in enumerate(track.component_history):
                migrate_histogram(histogram)
                track.component_history[index] = (frame_id, histogram)
            migrate_histogram(track.support_component_histogram)
            track.component_histogram.clear()
            for _, histogram in track.component_history:
                for component_id, weight in histogram.items():
                    track.component_histogram[component_id] = (
                        track.component_histogram.get(component_id, 0.0) + weight
                    )
        self._rebuild_component_index()

    def migrate_instance(self, source: int, target: int) -> None:
        """Deterministically transfer a provisional track during audited aliasing."""
        source, target = int(source), int(target)
        if source == target or source not in self._tracks:
            return
        absorbed = self._tracks.pop(source)
        canonical = self._tracks.setdefault(target, _Track(target))
        if not self.config.observation_history_enabled:
            for component_id, weight in absorbed.component_histogram.items():
                canonical.component_histogram[component_id] = (
                    canonical.component_histogram.get(component_id, 0.0) + weight
                )
            canonical.bounds_min_xyz = np.minimum(
                canonical.bounds_min_xyz, absorbed.bounds_min_xyz
            )
            canonical.bounds_max_xyz = np.maximum(
                canonical.bounds_max_xyz, absorbed.bounds_max_xyz
            )
            canonical.observed_frames = sorted(set(
                canonical.observed_frames + absorbed.observed_frames
            ))[-self.window:]
            canonical.hypotheses = sorted(
                canonical.hypotheses + absorbed.hypotheses,
                key=lambda value: (value[0], value[1]),
            )[-self.window:]
            canonical.committed = canonical.committed or absorbed.committed
            self._rebuild_component_index()
            return
        canonical.component_history = sorted(
            canonical.component_history + absorbed.component_history,
            key=lambda item: item[0],
        )[-self.window:]
        canonical.bounds_history = sorted(
            canonical.bounds_history + absorbed.bounds_history,
            key=lambda item: item[0],
        )[-self.window:]
        canonical.surface_history = sorted(
            canonical.surface_history + absorbed.surface_history,
            key=lambda item: item[0],
        )[-self.window:]
        canonical.observed_frames = sorted(
            set(canonical.observed_frames + absorbed.observed_frames)
        )[-self.window:]
        canonical.observed_ticks = sorted(
            set(canonical.observed_ticks + absorbed.observed_ticks)
        )[-self.window:]
        canonical.hypotheses = sorted(
            canonical.hypotheses + absorbed.hypotheses,
            key=lambda value: (value[0], value[1]),
        )[-self.window:]
        canonical.top1_agreement = (
            canonical.top1_agreement + absorbed.top1_agreement
        )[-self.window:]
        canonical.committed = canonical.committed or absorbed.committed
        canonical.birth_tick = min(canonical.birth_tick, absorbed.birth_tick)
        canonical.last_seen_tick = max(canonical.last_seen_tick, absorbed.last_seen_tick)
        canonical.total_observations += absorbed.total_observations
        if self.config.robust_history_enabled:
            canonical.support_points_world = self._merge_persistent_support(
                canonical.support_points_world, absorbed.support_points_world
            )
            for component_id, weight in absorbed.support_component_histogram.items():
                canonical.support_component_histogram[component_id] = (
                    canonical.support_component_histogram.get(component_id, 0.0)
                    + weight
                )
        self._update_derived_track_state(canonical)
        self._rebuild_component_index()

    def _update_derived_track_state(self, track: _Track) -> None:
        track.component_histogram.clear()
        for _, histogram in track.component_history:
            for component_id, weight in histogram.items():
                track.component_histogram[component_id] = (
                    track.component_histogram.get(component_id, 0.0) + weight
                )
        if self.config.robust_history_enabled and len(track.support_points_world):
            track.bounds_min_xyz = np.min(track.support_points_world, axis=0)
            track.bounds_max_xyz = np.max(track.support_points_world, axis=0)
        elif track.bounds_history:
            track.bounds_min_xyz = np.min(
                np.stack([item[1] for item in track.bounds_history]), axis=0
            )
            track.bounds_max_xyz = np.max(
                np.stack([item[2] for item in track.bounds_history]), axis=0
            )

    def _rebuild_component_index(self) -> None:
        self._component_to_tracks.clear()
        for instance_id, track in self._tracks.items():
            histogram = (
                track.support_component_histogram
                if self.config.robust_history_enabled
                else track.component_histogram
            )
            for component_id in histogram:
                self._component_to_tracks.setdefault(component_id, set()).add(instance_id)

    def statistics(self) -> Dict[str, int]:
        return {
            "track_first_tracks": len(self._tracks),
            "track_first_committed": sum(track.committed for track in self._tracks.values()),
            "track_first_tentative": sum(not track.committed for track in self._tracks.values()),
            "track_first_births": self.births,
            "track_first_retired": self.retired,
            "track_first_misses": self.misses,
            "track_first_occlusion_misses_suppressed": self.occlusion_misses_suppressed,
            "track_first_cannot_link_rejections": self.cannot_link_rejections,
            "track_first_visible_contradiction_rejections": (
                self.visible_contradiction_rejections
            ),
            "track_first_committed_cascade_matches": self.committed_cascade_matches,
            "track_first_tentative_cascade_matches": self.tentative_cascade_matches,
            "track_first_retired_tentative_aliases": (
                self.retired_tentative_aliases
            ),
            "track_first_window": self.window,
            "track_first_support_points": sum(
                len(track.support_points_world) for track in self._tracks.values()
            ),
            "track_first_transport_edges": self.transport_edges,
            "track_first_transport_iterations": self.transport_iterations,
        }
