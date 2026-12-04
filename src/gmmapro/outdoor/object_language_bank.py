"""Object-level language prototypes for post-hoc open-vocabulary queries.

The bank is deliberately independent of the Gaussian map.  A track receives
only the already-computed region embedding associated with its current-frame
tracker assignment.  FP32 weighted sums are retained for correct updates and a
bounded recent-frame retraction window; normalized FP16 prototypes are the
compact query representation.  Older evidence is committed to the accumulator
and cannot be retracted by frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TrackLanguageObservation:
    track_id: int
    feature: np.ndarray
    weight: float = 1.0


@dataclass
class _Contribution:
    weighted_sum: np.ndarray
    weight: float


@dataclass
class _TrackState:
    weighted_sum: np.ndarray
    weight: float
    observation_count: int
    observation_count_is_lower_bound: bool = False


@dataclass
class _SpatialState:
    centroid: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    point_count: int


class TrackLanguageBank:
    """Maintain one language prototype per causal object track."""

    schema_version = 2

    def __init__(
        self,
        *,
        minimum_observations: int = 2,
        retraction_window_frames: int = 8,
        feature_provenance: Mapping[str, object] | None = None,
    ) -> None:
        if minimum_observations <= 0:
            raise ValueError("minimum_observations must be positive")
        if retraction_window_frames <= 0:
            raise ValueError("retraction_window_frames must be positive")
        self.minimum_observations = int(minimum_observations)
        self.retraction_window_frames = int(retraction_window_frames)
        self.feature_provenance = dict(feature_provenance or {})
        self._dimension: int | None = None
        self._journal: dict[int, dict[int, _Contribution]] = {}
        self._tracks: dict[int, _TrackState] = {}
        self._spatial: dict[int, _SpatialState] = {}
        self._processed_frames = 0
        self._latest_frame_index: int | None = None
        self._query_only_legacy_schema = False

    def _require_mutable(self, operation: str) -> None:
        if self._query_only_legacy_schema:
            raise RuntimeError(
                f"cannot {operation} a schema-1 object language bank: its "
                "empty buffered frames were not serialized, so it is query-only"
            )

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @staticmethod
    def _normalized_feature(value: np.ndarray) -> np.ndarray | None:
        feature = np.asarray(value, np.float32).reshape(-1)
        if not len(feature) or not np.all(np.isfinite(feature)):
            return None
        norm = float(np.linalg.norm(feature.astype(np.float64)))
        if not np.isfinite(norm) or norm <= 1.0e-12:
            return None
        return np.asarray(feature / norm, np.float32)

    def update_frame(
        self,
        frame_index: int,
        observations: Sequence[TrackLanguageObservation],
    ) -> dict[str, int]:
        """Add at most one observation count per track for this frame.

        Duplicate regions assigned to one track are fused within the frame.
        Non-increasing frames are rejected so a caller cannot silently
        double-count evidence.
        """

        self._require_mutable("update")
        frame_index = int(frame_index)
        if self._latest_frame_index is not None and frame_index <= self._latest_frame_index:
            raise ValueError("language evidence frames must be strictly increasing")
        grouped: dict[int, _Contribution] = {}
        ignored = 0
        accepted = 0
        for observation in observations:
            track_id = int(observation.track_id)
            weight = float(observation.weight)
            feature = self._normalized_feature(observation.feature)
            if track_id <= 0 or feature is None or not np.isfinite(weight) or weight <= 0.0:
                ignored += 1
                continue
            if self._dimension is None:
                self._dimension = int(len(feature))
            if len(feature) != self._dimension:
                raise ValueError("language feature dimensions differ")
            contribution = grouped.get(track_id)
            weighted = np.asarray(feature * weight, np.float32)
            if contribution is None:
                grouped[track_id] = _Contribution(weighted, weight)
            else:
                contribution.weighted_sum = np.asarray(
                    contribution.weighted_sum + weighted, np.float32
                )
                contribution.weight += weight
            accepted += 1
        self._journal[frame_index] = grouped
        self._processed_frames += 1
        self._latest_frame_index = frame_index
        for track_id in sorted(grouped):
            contribution = grouped[track_id]
            state = self._tracks.get(track_id)
            if state is None:
                self._tracks[track_id] = _TrackState(
                    contribution.weighted_sum.copy(), contribution.weight, 1
                )
            else:
                state.weighted_sum = np.asarray(
                    state.weighted_sum + contribution.weighted_sum, np.float32
                )
                state.weight += contribution.weight
                state.observation_count += 1
        while len(self._journal) > self.retraction_window_frames:
            del self._journal[min(self._journal)]
        return {
            "input_regions": int(len(observations)),
            "accepted_regions": int(accepted),
            "ignored_regions": int(ignored),
            "tracks_updated": int(len(grouped)),
        }

    def retract_frame(self, frame_index: int) -> None:
        self._require_mutable("retract from")
        frame_index = int(frame_index)
        if frame_index not in self._journal:
            raise ValueError(
                "frame is outside the bounded language retraction window"
            )
        contributions = self._journal.pop(frame_index)
        for track_id in sorted(contributions):
            state = self._tracks[track_id]
            contribution = contributions[track_id]
            state.weighted_sum = np.asarray(
                state.weighted_sum - contribution.weighted_sum, np.float32
            )
            state.weight -= contribution.weight
            state.observation_count -= 1
            if state.observation_count == 0:
                del self._tracks[track_id]
                self._spatial.pop(track_id, None)
        self._processed_frames -= 1

    def merge_tracks(self, target_track_id: int, source_track_ids: Sequence[int]) -> None:
        """Explicitly merge track histories; no automatic tracker merge is assumed."""

        self._require_mutable("merge tracks in")
        target = int(target_track_id)
        if target <= 0:
            raise ValueError("target_track_id must be positive")
        sources = {int(value) for value in source_track_ids}
        if any(value <= 0 for value in sources):
            raise ValueError("source track IDs must be positive")
        sources.discard(target)
        participating_ids = {
            track_id for track_id in ({target} | sources) if track_id in self._tracks
        }
        buffered_frames_by_track = {
            track_id: {
                frame_id
                for frame_id, contributions in self._journal.items()
                if track_id in contributions
            }
            for track_id in participating_ids
        }
        committed_count_lower_bounds = [
            max(
                0,
                self._tracks[track_id].observation_count
                - len(buffered_frames_by_track[track_id]),
            )
            for track_id in participating_ids
        ]
        buffered_frame_union = set().union(
            *(buffered_frames_by_track.values() or [set()])
        )
        merged_observation_count = (
            max(committed_count_lower_bounds, default=0) + len(buffered_frame_union)
        )
        target_state = self._tracks.get(target)
        merged_any_source = False
        for source in sorted(sources):
            source_state = self._tracks.pop(source, None)
            if source_state is None:
                continue
            merged_any_source = True
            if target_state is None:
                target_state = _TrackState(
                    source_state.weighted_sum.copy(),
                    source_state.weight,
                    source_state.observation_count,
                    source_state.observation_count_is_lower_bound,
                )
                self._tracks[target] = target_state
            else:
                target_state.weighted_sum = np.asarray(
                    target_state.weighted_sum + source_state.weighted_sum, np.float32
                )
                target_state.weight += source_state.weight
        if target_state is not None and merged_any_source:
            # The bounded journal cannot prove whether committed observations
            # from different pre-merge tracks came from distinct old frames.
            # Keep a conservative distinct-frame lower bound for stability.
            target_state.observation_count = int(merged_observation_count)
            target_state.observation_count_is_lower_bound = True
        for frame in self._journal.values():
            combined = frame.get(target)
            for source in sorted(sources):
                contribution = frame.pop(source, None)
                if contribution is None:
                    continue
                if combined is None:
                    combined = _Contribution(
                        contribution.weighted_sum.copy(), contribution.weight
                    )
                    frame[target] = combined
                else:
                    combined.weighted_sum = np.asarray(
                        combined.weighted_sum + contribution.weighted_sum, np.float32
                    )
                    combined.weight += contribution.weight
        spatial_parts = []
        if target in self._spatial:
            spatial_parts.append(self._spatial[target])
        for source in sorted(sources):
            part = self._spatial.pop(source, None)
            if part is not None:
                spatial_parts.append(part)
        if spatial_parts:
            point_count = sum(part.point_count for part in spatial_parts)
            self._spatial[target] = _SpatialState(
                centroid=np.asarray(
                    sum(
                        part.centroid.astype(np.float64) * part.point_count
                        for part in spatial_parts
                    ) / max(point_count, 1),
                    np.float32,
                ),
                minimum=np.minimum.reduce([part.minimum for part in spatial_parts]),
                maximum=np.maximum.reduce([part.maximum for part in spatial_parts]),
                point_count=int(point_count),
            )

    def remove_track(self, track_id: int) -> None:
        """Remove a whole object and any still-buffered retraction entries."""

        self._require_mutable("remove a track from")
        track_id = int(track_id)
        if track_id not in self._tracks:
            raise KeyError(track_id)
        del self._tracks[track_id]
        self._spatial.pop(track_id, None)
        for frame in self._journal.values():
            frame.pop(track_id, None)

    def set_track_spatial_summary(
        self,
        track_id: int,
        *,
        centroid: np.ndarray,
        minimum: np.ndarray,
        maximum: np.ndarray,
        point_count: int,
    ) -> None:
        """Attach only compact location statistics from the causal tracker."""

        self._require_mutable("set spatial state on")
        track_id = int(track_id)
        if track_id not in self._tracks:
            raise KeyError(track_id)
        values = [np.asarray(value, np.float32).reshape(-1) for value in (
            centroid, minimum, maximum
        )]
        if any(value.shape != (3,) or not np.all(np.isfinite(value)) for value in values):
            raise ValueError("spatial summary vectors must be finite xyz values")
        if point_count <= 0 or np.any(values[1] > values[2]):
            raise ValueError("invalid spatial summary")
        self._spatial[track_id] = _SpatialState(
            values[0].copy(), values[1].copy(), values[2].copy(), int(point_count)
        )

    def prototype(self, track_id: int, *, stable_only: bool = True) -> np.ndarray | None:
        state = self._tracks.get(int(track_id))
        if state is None or (stable_only and state.observation_count < self.minimum_observations):
            return None
        norm = float(np.linalg.norm(state.weighted_sum.astype(np.float64)))
        if not np.isfinite(norm) or norm <= 1.0e-12:
            return None
        return np.asarray(state.weighted_sum / norm, np.float16)

    def moment_records(self):
        """Copies of additive moments for reversible fragment alias queries."""
        return [dict(track_id=int(key), weighted_sum=value.weighted_sum.copy(),
                     weight=float(value.weight), observations=int(value.observation_count))
                for key, value in sorted(self._tracks.items())]

    def records(self, *, stable_only: bool = True) -> list[dict[str, object]]:
        records = []
        for track_id in sorted(self._tracks):
            prototype = self.prototype(track_id, stable_only=stable_only)
            if prototype is None:
                continue
            state = self._tracks[track_id]
            records.append(
                {
                    "track_id": int(track_id),
                    "prototype": prototype,
                    "weight": float(state.weight),
                    "observation_count": int(state.observation_count),
                    "observation_count_is_lower_bound": bool(
                        state.observation_count_is_lower_bound
                    ),
                    **(
                        {
                            "centroid": self._spatial[track_id].centroid.tolist(),
                            "aabb_min": self._spatial[track_id].minimum.tolist(),
                            "aabb_max": self._spatial[track_id].maximum.tolist(),
                            "coreset_points": self._spatial[track_id].point_count,
                        }
                        if track_id in self._spatial else {}
                    ),
                }
            )
        return records

    def query(self, query_feature: np.ndarray, *, top_k: int | None = None) -> list[dict[str, object]]:
        query = self._normalized_feature(query_feature)
        if query is None:
            raise ValueError("query feature must have a finite non-zero norm")
        if self._dimension is not None and len(query) != self._dimension:
            raise ValueError("query and bank feature dimensions differ")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        ranked = []
        for record in self.records(stable_only=True):
            prototype = np.asarray(record["prototype"], np.float32)
            prototype /= max(float(np.linalg.norm(prototype)), 1.0e-12)
            ranked.append(
                {
                    "track_id": record["track_id"],
                    "score": float(np.dot(prototype, query)),
                    "weight": record["weight"],
                    "observation_count": record["observation_count"],
                    "observation_count_is_lower_bound": record[
                        "observation_count_is_lower_bound"
                    ],
                    **{
                        key: record[key]
                        for key in ("centroid", "aabb_min", "aabb_max", "coreset_points")
                        if key in record
                    },
                }
            )
        ranked.sort(key=lambda row: (-float(row["score"]), int(row["track_id"])))
        return ranked if top_k is None else ranked[: int(top_k)]

    def statistics(self) -> dict[str, object]:
        stable = sum(
            state.observation_count >= self.minimum_observations
            for state in self._tracks.values()
        )
        dimension = int(self._dimension or 0)
        journal_rows = sum(len(frame) for frame in self._journal.values())
        return {
            "tracks_total": int(len(self._tracks)),
            "tracks_stable": int(stable),
            "feature_dimension": dimension,
            "processed_frames": int(self._processed_frames),
            "retraction_window_frames": int(self.retraction_window_frames),
            "buffered_retraction_frames": int(len(self._journal)),
            "buffered_track_frame_observations": int(journal_rows),
            "fp32_moment_bytes": int(len(self._tracks) * dimension * 4),
            "bounded_retraction_feature_bytes": int(journal_rows * dimension * 4),
            "compact_fp16_prototype_bytes": int(stable * dimension * 2),
            "scalar_state_bytes": int(len(self._tracks) * (8 + 8)),
            "tracks_with_spatial_summary": int(len(self._spatial)),
            "tracks_with_lower_bound_observation_count": int(sum(
                state.observation_count_is_lower_bound
                for state in self._tracks.values()
            )),
            "spatial_summary_bytes": int(len(self._spatial) * (9 * 4 + 8)),
            "automatic_split_or_merge_connected": False,
            "committed_frame_retraction_supported": False,
            "resume_supported": not self._query_only_legacy_schema,
            "query_only_legacy_schema": bool(self._query_only_legacy_schema),
            "resume_limitation": (
                "schema 1 omitted empty buffered frame IDs and is safe only for query"
                if self._query_only_legacy_schema else None
            ),
            "merge_observation_count_policy": (
                "maximum per-track committed distinct-frame lower bound plus the "
                "union of buffered frame IDs; weighted feature moments remain additive"
            ),
            "feature_provenance": dict(self.feature_provenance),
        }

    def save(self, path: Path) -> dict[str, object]:
        self._require_mutable("save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        dimension = int(self._dimension or 0)
        track_ids = np.asarray(sorted(self._tracks), np.int64)
        weighted_sums = np.stack(
            [self._tracks[int(track_id)].weighted_sum for track_id in track_ids]
        ) if len(track_ids) else np.empty((0, dimension), np.float32)
        weights = np.asarray(
            [self._tracks[int(track_id)].weight for track_id in track_ids], np.float64
        )
        counts = np.asarray(
            [self._tracks[int(track_id)].observation_count for track_id in track_ids],
            np.int64,
        )
        count_lower_bound_flags = np.asarray(
            [
                self._tracks[int(track_id)].observation_count_is_lower_bound
                for track_id in track_ids
            ],
            np.bool_,
        )
        journal_keys = [
            (frame_id, track_id)
            for frame_id in sorted(self._journal)
            for track_id in sorted(self._journal[frame_id])
        ]
        buffered_frame_ids = np.asarray(sorted(self._journal), np.int64)
        journal_frame_ids = np.asarray([key[0] for key in journal_keys], np.int64)
        journal_track_ids = np.asarray([key[1] for key in journal_keys], np.int64)
        journal_sums = np.stack(
            [self._journal[frame][track].weighted_sum for frame, track in journal_keys]
        ) if journal_keys else np.empty((0, dimension), np.float32)
        journal_weights = np.asarray(
            [self._journal[frame][track].weight for frame, track in journal_keys],
            np.float64,
        )
        published = self.records(stable_only=True)
        published_track_ids = np.asarray(
            [record["track_id"] for record in published], np.int64
        )
        published_prototypes = np.stack(
            [record["prototype"] for record in published]
        ) if published else np.empty((0, dimension), np.float16)
        spatial_centroids = np.full((len(track_ids), 3), np.nan, np.float32)
        spatial_minimum = np.full((len(track_ids), 3), np.nan, np.float32)
        spatial_maximum = np.full((len(track_ids), 3), np.nan, np.float32)
        spatial_point_counts = np.zeros(len(track_ids), np.int64)
        for row, track_id in enumerate(track_ids):
            spatial = self._spatial.get(int(track_id))
            if spatial is None:
                continue
            spatial_centroids[row] = spatial.centroid
            spatial_minimum[row] = spatial.minimum
            spatial_maximum[row] = spatial.maximum
            spatial_point_counts[row] = spatial.point_count
        np.savez_compressed(
            path,
            schema_version=np.asarray(self.schema_version, np.int64),
            minimum_observations=np.asarray(self.minimum_observations, np.int64),
            retraction_window_frames=np.asarray(
                self.retraction_window_frames, np.int64
            ),
            processed_frames=np.asarray(self._processed_frames, np.int64),
            latest_frame_index=np.asarray(
                -1 if self._latest_frame_index is None else self._latest_frame_index,
                np.int64,
            ),
            dimension=np.asarray(dimension, np.int64),
            track_ids=track_ids,
            weighted_sums=np.asarray(weighted_sums, np.float32),
            weights=weights,
            observation_counts=counts,
            observation_count_is_lower_bound=count_lower_bound_flags,
            spatial_centroids=spatial_centroids,
            spatial_aabb_min=spatial_minimum,
            spatial_aabb_max=spatial_maximum,
            spatial_point_counts=spatial_point_counts,
            published_track_ids=published_track_ids,
            published_prototypes_fp16=np.asarray(
                published_prototypes, np.float16
            ),
            buffered_frame_ids=buffered_frame_ids,
            journal_frame_ids=journal_frame_ids,
            journal_track_ids=journal_track_ids,
            journal_weighted_sums=np.asarray(journal_sums, np.float32),
            journal_weights=journal_weights,
            feature_provenance_json=np.asarray(
                json.dumps(self.feature_provenance, sort_keys=True)
            ),
        )
        result = self.statistics()
        result.update({"path": str(path.resolve()), "serialized_bytes": path.stat().st_size})
        return result

    @classmethod
    def load(cls, path: Path) -> "TrackLanguageBank":
        with np.load(Path(path), allow_pickle=False) as payload:
            loaded_schema = int(payload["schema_version"])
            if loaded_schema not in (1, cls.schema_version):
                raise ValueError("unsupported object language bank schema")
            bank = cls(
                minimum_observations=int(payload["minimum_observations"]),
                retraction_window_frames=int(payload["retraction_window_frames"]),
                feature_provenance=json.loads(str(payload["feature_provenance_json"])),
            )
            dimension = int(payload["dimension"])
            bank._dimension = dimension or None
            frame_ids = np.asarray(payload["journal_frame_ids"], np.int64)
            track_ids = np.asarray(payload["journal_track_ids"], np.int64)
            sums = np.asarray(payload["journal_weighted_sums"], np.float32)
            weights = np.asarray(payload["journal_weights"], np.float64)
            if not (len(frame_ids) == len(track_ids) == len(sums) == len(weights)):
                raise ValueError("corrupt object language journal")
            if loaded_schema == cls.schema_version:
                buffered_frame_ids = np.asarray(
                    payload["buffered_frame_ids"], np.int64
                ).reshape(-1)
                if len(np.unique(buffered_frame_ids)) != len(buffered_frame_ids):
                    raise ValueError("duplicate buffered frame IDs")
                bank._journal = {
                    int(frame_id): {} for frame_id in buffered_frame_ids
                }
            for frame_id, track_id, weighted_sum, weight in zip(
                frame_ids, track_ids, sums, weights
            ):
                frame_id = int(frame_id)
                track_id = int(track_id)
                if loaded_schema == cls.schema_version and frame_id not in bank._journal:
                    raise ValueError("journal row references an unbuffered frame")
                frame = bank._journal.setdefault(frame_id, {})
                if track_id in frame:
                    raise ValueError("duplicate track contribution in buffered frame")
                frame[track_id] = _Contribution(weighted_sum.copy(), float(weight))
            expected_ids = np.asarray(payload["track_ids"], np.int64)
            expected_sums = np.asarray(payload["weighted_sums"], np.float32)
            expected_weights = np.asarray(payload["weights"], np.float64)
            expected_counts = np.asarray(payload["observation_counts"], np.int64)
            expected_count_lower_bounds = np.asarray(
                payload["observation_count_is_lower_bound"], np.bool_
            )
            spatial_centroids = np.asarray(payload["spatial_centroids"], np.float32)
            spatial_minimum = np.asarray(payload["spatial_aabb_min"], np.float32)
            spatial_maximum = np.asarray(payload["spatial_aabb_max"], np.float32)
            spatial_point_counts = np.asarray(payload["spatial_point_counts"], np.int64)
            if not (
                len(expected_ids) == len(expected_sums)
                == len(expected_weights) == len(expected_counts)
                == len(expected_count_lower_bounds)
                == len(spatial_centroids) == len(spatial_minimum)
                == len(spatial_maximum) == len(spatial_point_counts)
            ):
                raise ValueError("corrupt object language track state")
            for row, track_id in enumerate(expected_ids):
                bank._tracks[int(track_id)] = _TrackState(
                    expected_sums[row].copy(),
                    float(expected_weights[row]),
                    int(expected_counts[row]),
                    bool(expected_count_lower_bounds[row]),
                )
                if spatial_point_counts[row] > 0:
                    bank._spatial[int(track_id)] = _SpatialState(
                        spatial_centroids[row].copy(),
                        spatial_minimum[row].copy(),
                        spatial_maximum[row].copy(),
                        int(spatial_point_counts[row]),
                    )
            bank._processed_frames = int(payload["processed_frames"])
            latest = int(payload["latest_frame_index"])
            bank._latest_frame_index = None if latest < 0 else latest
            if len(bank._journal) > bank.retraction_window_frames:
                raise ValueError("saved retraction journal exceeds configured window")
            if bank._latest_frame_index is not None and any(
                frame_id > bank._latest_frame_index for frame_id in bank._journal
            ):
                raise ValueError("buffered frame is newer than latest frame")
            published_ids = np.asarray(payload["published_track_ids"], np.int64)
            published_prototypes = np.asarray(
                payload["published_prototypes_fp16"], np.float16
            )
            regenerated = bank.records(stable_only=True)
            if not (
                np.array_equal(
                    published_ids,
                    np.asarray([row["track_id"] for row in regenerated], np.int64),
                )
                and np.array_equal(
                    published_prototypes,
                    np.stack([row["prototype"] for row in regenerated])
                    if regenerated else np.empty((0, dimension), np.float16),
                )
            ):
                raise ValueError("published FP16 prototypes do not match resume state")
            bank._query_only_legacy_schema = loaded_schema == 1
        return bank
