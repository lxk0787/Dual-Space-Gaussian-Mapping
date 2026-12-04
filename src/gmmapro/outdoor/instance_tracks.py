"""Causal category-agnostic object tracks for sparse outdoor depth.

The tracker deliberately owns identity only.  It never stores a semantic or
language feature and it does not replace the native occupied/free GMMap.  A
small deterministic world-space coreset is retained for each track so a stable
identity core can later be expanded over the continuous GMMap surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class OutdoorTrackConfig:
    support_radius_m: float = 1.0
    maximum_aabb_gap_m: float = 2.5
    maximum_centroid_distance_m: float = 8.0
    minimum_support_fraction: float = 0.12
    minimum_affinity: float = 0.28
    maximum_missed_frames: int = 5
    coreset_voxel_m: float = 0.25
    maximum_coreset_points: int = 4096
    minimum_observation_points: int = 3
    geometry_affinity_weight: float = 0.7
    projection_affinity_weight: float = 0.0
    aabb_affinity_weight: float = 0.2
    centroid_affinity_weight: float = 0.1
    minimum_projection_overlap: float = 0.0
    minimum_projected_points: int = 3
    projection_radius_pixels: float = 4.0
    projection_depth_tolerance_m: float = 2.0
    projection_rescue_only: bool = False

    def __post_init__(self) -> None:
        if self.support_radius_m <= 0.0:
            raise ValueError("support radius must be positive")
        if self.maximum_aabb_gap_m < 0.0 or self.maximum_centroid_distance_m <= 0.0:
            raise ValueError("invalid spatial gate")
        if not 0.0 <= self.minimum_support_fraction <= 1.0:
            raise ValueError("invalid support fraction")
        if not 0.0 <= self.minimum_affinity <= 1.0:
            raise ValueError("invalid affinity")
        if self.maximum_missed_frames < 0:
            raise ValueError("maximum missed frames cannot be negative")
        if self.coreset_voxel_m <= 0.0 or self.maximum_coreset_points <= 0:
            raise ValueError("invalid coreset configuration")
        if self.minimum_observation_points <= 0:
            raise ValueError("minimum observation points must be positive")
        weights = (
            self.geometry_affinity_weight,
            self.projection_affinity_weight,
            self.aabb_affinity_weight,
            self.centroid_affinity_weight,
        )
        expected_weight_sum = (
            self.geometry_affinity_weight
            + self.aabb_affinity_weight
            + self.centroid_affinity_weight
            if self.projection_rescue_only
            else sum(weights)
        )
        if any(weight < 0.0 for weight in weights) or not np.isclose(
            expected_weight_sum, 1.0
        ):
            raise ValueError(
                "active track affinity weights must be non-negative and sum to one"
            )
        if self.projection_rescue_only and self.projection_affinity_weight > 1.0:
            raise ValueError("projection rescue weight cannot exceed one")
        if not 0.0 <= self.minimum_projection_overlap <= 1.0:
            raise ValueError("invalid projection overlap")
        if self.minimum_projected_points <= 0 or self.projection_radius_pixels < 0.0:
            raise ValueError("invalid projection support configuration")
        if self.projection_depth_tolerance_m < 0.0:
            raise ValueError("projection depth tolerance cannot be negative")


@dataclass
class OutdoorTrackObservation:
    entity_id: int
    points_world: np.ndarray
    mask_pixels_rc: np.ndarray | None = None
    _pixel_tree: cKDTree | None = field(default=None, init=False, repr=False)

    def nearest_mask_pixel_distance(self, pixels_rc: np.ndarray) -> np.ndarray:
        if self.mask_pixels_rc is None or not len(self.mask_pixels_rc):
            return np.full(len(pixels_rc), np.inf, np.float64)
        if self._pixel_tree is None:
            self._pixel_tree = cKDTree(np.asarray(self.mask_pixels_rc, np.float32))
        return self._pixel_tree.query(pixels_rc, k=1)[0]


@dataclass(frozen=True)
class OutdoorProjectionContext:
    intrinsics: np.ndarray
    world_from_camera: np.ndarray
    depth_m: np.ndarray

    def __post_init__(self) -> None:
        intrinsics = np.asarray(self.intrinsics)
        pose = np.asarray(self.world_from_camera)
        depth = np.asarray(self.depth_m)
        if intrinsics.shape != (3, 3) or pose.shape != (4, 4) or depth.ndim != 2:
            raise ValueError("invalid outdoor projection context")


@dataclass(frozen=True)
class OutdoorTrackAssignment:
    entity_id: int
    track_id: int
    affinity: float
    is_birth: bool
    geometry_support: float = 0.0
    projection_overlap: float = 0.0


@dataclass(frozen=True)
class _TrackGeometry:
    """Spatial reductions valid for one immutable track coreset."""

    minimum: np.ndarray
    maximum: np.ndarray
    centroid: np.ndarray


@dataclass
class _Track:
    track_id: int
    points: np.ndarray
    first_frame: int
    last_frame: int
    observation_frames: list[int] = field(default_factory=list)
    tree: cKDTree | None = field(default=None, repr=False)
    _geometry: _TrackGeometry | None = field(default=None, init=False, repr=False)

    @property
    def geometry(self) -> _TrackGeometry:
        if self._geometry is None:
            self._geometry = _TrackGeometry(
                minimum=np.min(self.points, axis=0),
                maximum=np.max(self.points, axis=0),
                centroid=np.mean(self.points, axis=0),
            )
        return self._geometry

    @property
    def centroid(self) -> np.ndarray:
        return self.geometry.centroid

    @property
    def minimum(self) -> np.ndarray:
        return self.geometry.minimum

    @property
    def maximum(self) -> np.ndarray:
        return self.geometry.maximum

    def nearest_distance(self, points: np.ndarray) -> np.ndarray:
        if self.tree is None:
            self.tree = cKDTree(self.points)
        return self.tree.query(points, k=1)[0]


def _as_points(value: np.ndarray) -> np.ndarray:
    points = np.asarray(value, np.float32).reshape(-1, 3)
    return points[np.all(np.isfinite(points), axis=1)]


def _aabb_gap(
    first_minimum: np.ndarray,
    first_maximum: np.ndarray,
    second_minimum: np.ndarray,
    second_maximum: np.ndarray,
) -> float:
    delta = np.maximum(
        np.maximum(first_minimum - second_maximum, second_minimum - first_maximum),
        0.0,
    )
    return float(np.linalg.norm(delta))


def _voxel_coreset(
    points: np.ndarray,
    voxel_m: float,
    maximum_points: int,
) -> np.ndarray:
    """Return deterministic voxel centroids with a bounded spatial sample."""

    points = _as_points(points)
    if not len(points):
        return points
    keys = np.floor(points / voxel_m).astype(np.int64)
    order = np.lexsort((np.arange(len(points)), keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    points = points[order]
    boundaries = np.r_[
        0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)), len(keys)
    ]
    starts = boundaries[:-1]
    counts = np.diff(boundaries).astype(np.float64)
    # The lexicographically sorted reduction is deterministic but avoids one
    # Python/NumPy dispatch per occupied coreset voxel.
    centroids = (
        np.add.reduceat(points.astype(np.float64), starts, axis=0)
        / counts[:, None]
    ).astype(np.float32)
    if len(centroids) <= maximum_points:
        return centroids
    # Evenly sample the sorted voxel order.  Unlike random reservoir sampling,
    # this is byte-for-byte deterministic across seeds and worker counts.
    selected = np.linspace(0, len(centroids) - 1, maximum_points, dtype=np.int64)
    return centroids[selected]


class CausalOutdoorInstanceTracker:
    """Deterministic one-to-one tracker over sparse world-space observations."""

    def __init__(self, config: OutdoorTrackConfig = OutdoorTrackConfig()) -> None:
        self.config = config
        self._tracks: Dict[int, _Track] = {}
        self._next_track_id = 1
        self._last_frame = -1
        self.births = 0
        self.matches = 0
        self.rejections = 0

    @staticmethod
    def _normalize_observations(
        observations: Iterable[OutdoorTrackObservation],
        minimum_points: int,
    ) -> Tuple[OutdoorTrackObservation, ...]:
        output = []
        seen = set()
        for observation in sorted(observations, key=lambda item: int(item.entity_id)):
            entity_id = int(observation.entity_id)
            if entity_id <= 0 or entity_id in seen:
                raise ValueError(
                    "entity IDs must be unique positive values within a frame"
                )
            seen.add(entity_id)
            points = _as_points(observation.points_world)
            if len(points) < minimum_points:
                continue
            pixels = observation.mask_pixels_rc
            if pixels is not None:
                pixels = np.asarray(pixels, np.float32).reshape(-1, 2)
                pixels = pixels[np.all(np.isfinite(pixels), axis=1)]
            output.append(OutdoorTrackObservation(entity_id, points, pixels))
        return tuple(output)

    def _projection_overlap(
        self,
        observation: OutdoorTrackObservation,
        track: _Track,
        context: OutdoorProjectionContext | None,
    ) -> float:
        if context is None or observation.mask_pixels_rc is None:
            return 0.0
        pose = np.asarray(context.world_from_camera, np.float64)
        camera = (np.asarray(track.points, np.float64) - pose[:3, 3]) @ pose[:3, :3]
        in_front = camera[:, 2] > 1.0e-4
        if not np.any(in_front):
            return 0.0
        camera = camera[in_front]
        projected = camera @ np.asarray(context.intrinsics, np.float64).T
        columns = np.rint(projected[:, 0] / projected[:, 2]).astype(np.int64)
        rows = np.rint(projected[:, 1] / projected[:, 2]).astype(np.int64)
        height, width = np.asarray(context.depth_m).shape
        inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
        if not np.any(inside):
            return 0.0
        rows, columns, camera = rows[inside], columns[inside], camera[inside]
        measured = np.asarray(context.depth_m)[rows, columns]
        visible = (measured <= 0.0) | (
            camera[:, 2] <= measured + self.config.projection_depth_tolerance_m
        )
        if int(np.count_nonzero(visible)) < self.config.minimum_projected_points:
            return 0.0
        pixels = np.column_stack((rows[visible], columns[visible])).astype(np.float32)
        distance = observation.nearest_mask_pixel_distance(pixels)
        return float(np.mean(distance <= self.config.projection_radius_pixels))

    def _affinity(
        self,
        observation: OutdoorTrackObservation,
        track: _Track,
        context: OutdoorProjectionContext | None,
        spatial_bounds=None,
    ) -> Tuple[float, float, float]:
        points = observation.points_world
        if spatial_bounds is None:
            minimum, maximum = np.min(points, axis=0), np.max(points, axis=0)
            centroid = np.mean(points, axis=0)
            track_minimum, track_maximum, track_centroid = track.minimum, track.maximum, track.centroid
        else:
            (minimum, maximum, centroid), (track_minimum, track_maximum, track_centroid) = spatial_bounds
        gap = _aabb_gap(minimum, maximum, track_minimum, track_maximum)
        if gap > self.config.maximum_aabb_gap_m:
            return 0.0, 0.0, 0.0
        centroid_distance = float(
            np.linalg.norm(centroid - track_centroid)
        )
        if centroid_distance > self.config.maximum_centroid_distance_m:
            return 0.0, 0.0, 0.0
        distance = track.nearest_distance(points)
        support = float(np.mean(distance <= self.config.support_radius_m))
        projection_can_gate = self.config.projection_affinity_weight > 0.0
        projection = (
            self._projection_overlap(observation, track, context)
            if projection_can_gate
            else 0.0
        )
        if support < self.config.minimum_support_fraction and (
            not projection_can_gate
            or projection < self.config.minimum_projection_overlap
        ):
            return 0.0, support, projection
        gap_score = float(np.exp(-gap / self.config.support_radius_m))
        centroid_score = float(
            np.exp(-centroid_distance / self.config.maximum_centroid_distance_m)
        )
        score = (
            self.config.geometry_affinity_weight * support
            + self.config.aabb_affinity_weight * gap_score
            + self.config.centroid_affinity_weight * centroid_score
        )
        if not self.config.projection_rescue_only:
            score += self.config.projection_affinity_weight * projection
        return score, support, projection

    def _rescue_affinity(
        self,
        observation: OutdoorTrackObservation,
        track: _Track,
        projection: float,
    ) -> float:
        """Score projection only after reliable geometry matches are frozen."""

        if projection < self.config.minimum_projection_overlap:
            return 0.0
        points = observation.points_world
        gap = _aabb_gap(
            np.min(points, axis=0),
            np.max(points, axis=0),
            track.minimum,
            track.maximum,
        )
        centroid_distance = float(
            np.linalg.norm(np.mean(points, axis=0) - track.centroid)
        )
        if (
            gap > self.config.maximum_aabb_gap_m
            or centroid_distance > self.config.maximum_centroid_distance_m
        ):
            return 0.0
        spatial = 0.5 * np.exp(-gap / self.config.support_radius_m) + 0.5 * np.exp(
            -centroid_distance / self.config.maximum_centroid_distance_m
        )
        weight = self.config.projection_affinity_weight
        return float(weight * projection + (1.0 - weight) * spatial)

    def _update_track(
        self, track: _Track, frame_index: int, points: np.ndarray
    ) -> None:
        track.points = _voxel_coreset(
            np.vstack((track.points, points)),
            self.config.coreset_voxel_m,
            self.config.maximum_coreset_points,
        )
        track.tree = None
        track._geometry = None
        track.last_frame = int(frame_index)
        track.observation_frames.append(int(frame_index))

    def _birth(self, frame_index: int, observation: OutdoorTrackObservation) -> int:
        track_id = self._next_track_id
        self._next_track_id += 1
        points = _voxel_coreset(
            observation.points_world,
            self.config.coreset_voxel_m,
            self.config.maximum_coreset_points,
        )
        self._tracks[track_id] = _Track(
            track_id=track_id,
            points=points,
            first_frame=int(frame_index),
            last_frame=int(frame_index),
            observation_frames=[int(frame_index)],
        )
        self.births += 1
        return track_id

    def update(
        self,
        frame_index: int,
        observations: Sequence[OutdoorTrackObservation],
        projection_context: OutdoorProjectionContext | None = None,
    ) -> Tuple[OutdoorTrackAssignment, ...]:
        frame_index = int(frame_index)
        if frame_index <= self._last_frame:
            raise ValueError("frames must be strictly increasing")
        self._last_frame = frame_index
        observations = self._normalize_observations(
            observations, self.config.minimum_observation_points
        )
        candidates = tuple(
            track
            for track in sorted(self._tracks.values(), key=lambda item: item.track_id)
            if frame_index - track.last_frame <= self.config.maximum_missed_frames + 1
        )
        affinity = np.zeros((len(observations), len(candidates)), np.float64)
        geometry_support = np.zeros_like(affinity)
        projection_overlap = np.zeros_like(affinity)
        observation_bounds = [
            (
                np.min(observation.points_world, axis=0),
                np.max(observation.points_world, axis=0),
                np.mean(observation.points_world, axis=0),
            )
            for observation in observations
        ] if candidates else []
        # Geometry is cached across missed frames and invalidated before the next
        # assignment phase whenever _update_track replaces a track's coreset.
        track_bounds = [
            (track.geometry.minimum, track.geometry.maximum, track.geometry.centroid)
            for track in candidates
        ] if observations else []
        for row, observation in enumerate(observations):
            for column, track in enumerate(candidates):
                score, support, overlap = self._affinity(
                    observation, track, projection_context,
                    spatial_bounds=(observation_bounds[row], track_bounds[column]),
                )
                affinity[row, column] = score
                geometry_support[row, column] = support
                projection_overlap[row, column] = overlap

        accepted: Dict[int, Tuple[int, float, float, float]] = {}
        if affinity.size:
            first_affinity = affinity
            if self.config.projection_rescue_only:
                first_affinity = affinity.copy()
                first_affinity[
                    geometry_support < self.config.minimum_support_fraction
                ] = 0.0
            rows, columns = linear_sum_assignment(-first_affinity)
            for row, column in zip(rows.tolist(), columns.tolist()):
                score = float(first_affinity[row, column])
                if score < self.config.minimum_affinity:
                    continue
                accepted[row] = (
                    candidates[column].track_id,
                    score,
                    float(geometry_support[row, column]),
                    float(projection_overlap[row, column]),
                )
        if self.config.projection_rescue_only and affinity.size:
            unmatched_rows = [
                row for row in range(len(observations)) if row not in accepted
            ]
            used_tracks = {value[0] for value in accepted.values()}
            unmatched_columns = [
                column
                for column, track in enumerate(candidates)
                if track.track_id not in used_tracks
            ]
            rescue = np.zeros((len(unmatched_rows), len(unmatched_columns)), np.float64)
            for local_row, row in enumerate(unmatched_rows):
                for local_column, column in enumerate(unmatched_columns):
                    rescue[local_row, local_column] = self._rescue_affinity(
                        observations[row],
                        candidates[column],
                        float(projection_overlap[row, column]),
                    )
            if rescue.size:
                rows, columns = linear_sum_assignment(-rescue)
                for local_row, local_column in zip(rows.tolist(), columns.tolist()):
                    score = float(rescue[local_row, local_column])
                    if score < self.config.minimum_affinity:
                        continue
                    row = unmatched_rows[local_row]
                    column = unmatched_columns[local_column]
                    accepted[row] = (
                        candidates[column].track_id,
                        score,
                        float(geometry_support[row, column]),
                        float(projection_overlap[row, column]),
                    )

        assignments = []
        for row, observation in enumerate(observations):
            if row in accepted:
                track_id, score, support, overlap = accepted[row]
                self._update_track(
                    self._tracks[track_id], frame_index, observation.points_world
                )
                self.matches += 1
                assignments.append(
                    OutdoorTrackAssignment(
                        observation.entity_id, track_id, score, False, support, overlap
                    )
                )
            else:
                if candidates:
                    self.rejections += 1
                track_id = self._birth(frame_index, observation)
                assignments.append(
                    OutdoorTrackAssignment(observation.entity_id, track_id, 0.0, True)
                )
        return tuple(assignments)

    def support(
        self,
        *,
        minimum_observation_frames: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        if minimum_observation_frames <= 0:
            raise ValueError("minimum observation frames must be positive")
        points = []
        ids = []
        retained = []
        for track in sorted(self._tracks.values(), key=lambda item: item.track_id):
            independent_frames = len(set(track.observation_frames))
            if independent_frames < minimum_observation_frames:
                continue
            points.append(track.points)
            ids.append(np.full(len(track.points), track.track_id, np.int64))
            retained.append(
                {
                    "track_id": track.track_id,
                    "first_frame": track.first_frame,
                    "last_frame": track.last_frame,
                    "observation_frames": independent_frames,
                    "coreset_points": len(track.points),
                }
            )
        xyz = np.concatenate(points) if points else np.empty((0, 3), np.float32)
        track_ids = np.concatenate(ids) if ids else np.empty(0, np.int64)
        return (
            xyz,
            track_ids,
            {
                "tracks_total": len(self._tracks),
                "tracks_retained": len(retained),
                "births": self.births,
                "matches": self.matches,
                "rejections": self.rejections,
                "records": retained,
            },
        )

    def statistics(self) -> Dict[str, int]:
        """Return allocation-free lifecycle counts for benchmark manifests."""

        retained = sum(
            len(set(track.observation_frames)) >= 2
            for track in self._tracks.values()
        )
        active = sum(
            self._last_frame - track.last_frame
            <= self.config.maximum_missed_frames + 1
            for track in self._tracks.values()
        )
        return {
            "tracks_total": len(self._tracks),
            "tracks_active": int(active),
            "tracks_multi_view": int(retained),
            "births": int(self.births),
            "matches": int(self.matches),
            "rejections": int(self.rejections),
        }

    def geometry_cache_bytes(self) -> int:
        """Actual extra cached array bytes; Python overhead is in peak RSS."""
        return sum(
            track._geometry.minimum.nbytes
            + track._geometry.maximum.nbytes
            + track._geometry.centroid.nbytes
            for track in self._tracks.values()
            if track._geometry is not None
        )

    def spatial_records(self):
        """Read-only bounded support for causal fragment reconciliation.

        Callers must not mutate points. No semantic data is stored by tracking.
        """
        return {i: dict(points=t.points.view(), first=t.first_frame,
                        last=t.last_frame, views=len(t.observation_frames))
                for i, t in sorted(self._tracks.items())}
