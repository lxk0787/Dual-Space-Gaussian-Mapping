"""Deterministic category-agnostic stabilization of fragmented instance tracks.

The graph consumes only frozen 2-D entity masks and the instance map reprojected
by the map backend.  It deliberately has no semantic-feature input.  Two tracks
receive positive evidence when the same 2-D entity covers both of them, and a
cannot-link observation when they are confidently assigned to different entities
in the same frame.  A constrained union-find prevents transitive merging across
those observed object boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple

import numpy as np


Pair = Tuple[int, int]


def _pair(first: int, second: int) -> Pair:
    first, second = int(first), int(second)
    if first == second:
        raise ValueError("a track pair requires two different IDs")
    return (first, second) if first < second else (second, first)


@dataclass(frozen=True)
class ObservationGraphConfig:
    min_intersection_pixels: int = 64
    min_predicted_coverage: float = 0.25
    reliable_intersection_pixels: int = 100
    reliable_predicted_coverage: float = 0.50
    min_positive_frames: int = 3
    min_consensus_ratio: float = 0.75
    min_shared_track_fraction: float = 0.05
    min_mean_coverage: float = 0.30
    hard_conflict_frames: int = 2
    max_aabb_gap_m: float = 0.20

    def __post_init__(self) -> None:
        if self.min_intersection_pixels <= 0:
            raise ValueError("min_intersection_pixels must be positive")
        if self.reliable_intersection_pixels < self.min_intersection_pixels:
            raise ValueError("reliable pixel threshold cannot be smaller")
        for name in (
            "min_predicted_coverage",
            "reliable_predicted_coverage",
            "min_consensus_ratio",
            "min_shared_track_fraction",
            "min_mean_coverage",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError("{} must be in [0, 1]".format(name))
        if self.min_positive_frames <= 0 or self.hard_conflict_frames <= 0:
            raise ValueError("frame thresholds must be positive")
        if self.max_aabb_gap_m < 0.0:
            raise ValueError("max_aabb_gap_m must be non-negative")


@dataclass(frozen=True)
class TrackGeometry:
    centroid_xyz: np.ndarray
    bounds_min_xyz: np.ndarray
    bounds_max_xyz: np.ndarray
    vertices: int


@dataclass(frozen=True)
class TrackOptimization:
    aliases: Dict[int, int]
    groups: Dict[int, Tuple[int, ...]]
    accepted_edges: Tuple[dict, ...]
    rejected_edges: Tuple[dict, ...]
    pair_records: Tuple[dict, ...]
    statistics: Dict[str, int]


class _ConstrainedUnionFind:
    def __init__(self, track_ids: Iterable[int], conflicts: Mapping[Pair, int]) -> None:
        self.parent = {int(value): int(value) for value in track_ids}
        self.members = {int(value): {int(value)} for value in track_ids}
        self.conflicts = conflicts

    def find(self, value: int) -> int:
        value = int(value)
        parent = self.parent[value]
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while self.parent[value] != parent:
            following = self.parent[value]
            self.parent[value] = parent
            value = following
        return parent

    def cross_conflict(self, first: int, second: int, threshold: int) -> Optional[dict]:
        first_root, second_root = self.find(first), self.find(second)
        for left in sorted(self.members[first_root]):
            for right in sorted(self.members[second_root]):
                count = int(self.conflicts.get(_pair(left, right), 0))
                if count >= threshold:
                    return {"pair": [left, right], "frames": count}
        return None

    def union(self, first: int, second: int) -> int:
        first_root, second_root = self.find(first), self.find(second)
        if first_root == second_root:
            return first_root
        canonical, absorbed = sorted((first_root, second_root))
        self.parent[absorbed] = canonical
        self.members[canonical].update(self.members.pop(absorbed))
        return canonical


class TrackObservationGraph:
    """Compact sequence graph with frame-counted positive and negative edges."""

    def __init__(self, config: ObservationGraphConfig = ObservationGraphConfig()) -> None:
        self.config = config
        self.track_visible_frames: Dict[int, int] = {}
        self.positive_frames: Dict[Pair, int] = {}
        self.positive_coverage_sum: Dict[Pair, float] = {}
        self.conflict_frames: Dict[Pair, int] = {}
        self.frames = 0
        self.matched_intersections = 0

    def observe_frame(
        self,
        frame_id: int,
        predicted_instances: np.ndarray,
        entity_labels: np.ndarray,
        constraint_labels: Optional[np.ndarray] = None,
    ) -> None:
        del frame_id  # Counts are sufficient; callers retain the ordered raw masks.
        predicted = np.asarray(predicted_instances)
        entities = np.asarray(entity_labels)
        if predicted.ndim != 2 or entities.shape != predicted.shape:
            raise ValueError("predicted instance and entity maps must be equal HxW arrays")
        if np.any(predicted < 0) or np.any(entities < 0):
            raise ValueError("instance/entity labels must be non-negative")
        constraints = entities if constraint_labels is None else np.asarray(constraint_labels)
        if constraints.shape != predicted.shape or constraints.ndim != 2:
            raise ValueError("constraint labels must be an equal HxW array")
        if np.any(constraints < 0):
            raise ValueError("constraint labels must be non-negative")
        self.frames += 1

        visible_tracks, predicted_counts = np.unique(
            predicted[predicted > 0].astype(np.int64, copy=False), return_counts=True
        )
        if not len(visible_tracks):
            return
        for track_id in visible_tracks:
            track_id = int(track_id)
            self.track_visible_frames[track_id] = (
                self.track_visible_frames.get(track_id, 0) + 1
            )
        valid = (predicted > 0) & (entities > 0)
        if not np.any(valid):
            return

        predicted_totals = {
            int(track): int(count)
            for track, count in zip(visible_tracks, predicted_counts)
        }
        maximum_entity = int(np.max(entities[valid]))
        base = maximum_entity + 1
        encoded = (
            predicted[valid].astype(np.int64, copy=False) * base
            + entities[valid].astype(np.int64, copy=False)
        )
        codes, counts = np.unique(encoded, return_counts=True)
        by_entity: Dict[int, List[Tuple[int, float, int]]] = {}
        primary: Dict[int, Tuple[float, int, int]] = {}
        for code, count in zip(codes, counts):
            track_id = int(code // base)
            entity_id = int(code % base)
            count = int(count)
            coverage = count / predicted_totals[track_id]
            candidate = (float(coverage), count, entity_id)
            if candidate > primary.get(track_id, (-1.0, -1, -1)):
                primary[track_id] = candidate
            if (
                count >= self.config.min_intersection_pixels
                and coverage >= self.config.min_predicted_coverage
            ):
                by_entity.setdefault(entity_id, []).append(
                    (track_id, float(coverage), count)
                )
                self.matched_intersections += 1

        frame_positive: Dict[Pair, float] = {}
        for entries in by_entity.values():
            entries.sort(key=lambda item: item[0])
            for left, right in combinations(entries, 2):
                pair = _pair(left[0], right[0])
                frame_positive[pair] = max(
                    frame_positive.get(pair, 0.0), min(left[1], right[1])
                )
        for pair, coverage in frame_positive.items():
            self.positive_frames[pair] = self.positive_frames.get(pair, 0) + 1
            self.positive_coverage_sum[pair] = (
                self.positive_coverage_sum.get(pair, 0.0) + float(coverage)
            )

        constraint_primary = primary
        if constraint_labels is not None:
            constraint_primary = {}
            constraint_valid = (predicted > 0) & (constraints > 0)
            if np.any(constraint_valid):
                constraint_base = int(np.max(constraints[constraint_valid])) + 1
                constraint_encoded = (
                    predicted[constraint_valid].astype(np.int64, copy=False)
                    * constraint_base
                    + constraints[constraint_valid].astype(np.int64, copy=False)
                )
                constraint_codes, constraint_counts = np.unique(
                    constraint_encoded, return_counts=True
                )
                for code, count in zip(constraint_codes, constraint_counts):
                    track_id = int(code // constraint_base)
                    entity_id = int(code % constraint_base)
                    count = int(count)
                    coverage = count / predicted_totals[track_id]
                    candidate = (float(coverage), count, entity_id)
                    if candidate > constraint_primary.get(track_id, (-1.0, -1, -1)):
                        constraint_primary[track_id] = candidate
        reliable = {
            track_id: entity_id
            for track_id, (coverage, count, entity_id) in constraint_primary.items()
            if count >= self.config.reliable_intersection_pixels
            and coverage >= self.config.reliable_predicted_coverage
        }
        reliable_ids = sorted(reliable)
        for first, second in combinations(reliable_ids, 2):
            if reliable[first] == reliable[second]:
                continue
            pair = (first, second)
            self.conflict_frames[pair] = self.conflict_frames.get(pair, 0) + 1

    @staticmethod
    def geometry_from_surface(
        points_xyz: np.ndarray, labels: np.ndarray
    ) -> Dict[int, TrackGeometry]:
        points = np.asarray(points_xyz, dtype=np.float64)
        labels = np.asarray(labels).reshape(-1)
        if points.shape != (len(labels), 3):
            raise ValueError("surface points and labels differ in shape")
        result = {}
        for track_id in sorted(int(value) for value in np.unique(labels) if int(value)):
            selected = points[labels == track_id]
            result[track_id] = TrackGeometry(
                centroid_xyz=np.mean(selected, axis=0),
                bounds_min_xyz=np.min(selected, axis=0),
                bounds_max_xyz=np.max(selected, axis=0),
                vertices=int(len(selected)),
            )
        return result

    @staticmethod
    def _aabb_gap(first: TrackGeometry, second: TrackGeometry) -> float:
        gap = np.maximum(
            np.maximum(
                first.bounds_min_xyz - second.bounds_max_xyz,
                second.bounds_min_xyz - first.bounds_max_xyz,
            ),
            0.0,
        )
        return float(np.linalg.norm(gap))

    def optimize(
        self,
        track_ids: Iterable[int],
        geometry: Optional[Mapping[int, TrackGeometry]] = None,
    ) -> TrackOptimization:
        all_ids = sorted(set(int(value) for value in track_ids if int(value)))
        union = _ConstrainedUnionFind(all_ids, self.conflict_frames)
        records: List[dict] = []
        candidates: List[Tuple[Tuple[float, ...], dict]] = []
        for pair in sorted(self.positive_frames):
            if pair[0] not in union.parent or pair[1] not in union.parent:
                continue
            positive = int(self.positive_frames[pair])
            negative = int(self.conflict_frames.get(pair, 0))
            consensus = positive / max(1, positive + negative)
            shared = positive / max(
                1,
                min(
                    self.track_visible_frames.get(pair[0], 0),
                    self.track_visible_frames.get(pair[1], 0),
                ),
            )
            mean_coverage = self.positive_coverage_sum[pair] / max(1, positive)
            aabb_gap = None
            if geometry is not None and pair[0] in geometry and pair[1] in geometry:
                aabb_gap = self._aabb_gap(geometry[pair[0]], geometry[pair[1]])
            record = {
                "first": pair[0],
                "second": pair[1],
                "positive_frames": positive,
                "conflict_frames": negative,
                "consensus_ratio": float(consensus),
                "shared_track_fraction": float(shared),
                "mean_predicted_coverage": float(mean_coverage),
                "aabb_gap_m": aabb_gap,
            }
            reasons = []
            if positive < self.config.min_positive_frames:
                reasons.append("positive_frames")
            if consensus < self.config.min_consensus_ratio:
                reasons.append("consensus")
            if shared < self.config.min_shared_track_fraction:
                reasons.append("shared_track_fraction")
            if mean_coverage < self.config.min_mean_coverage:
                reasons.append("mean_coverage")
            if aabb_gap is not None and aabb_gap > self.config.max_aabb_gap_m:
                reasons.append("aabb_gap")
            record["prefilter_reasons"] = reasons
            records.append(record)
            if not reasons:
                priority = (
                    float(consensus),
                    float(shared),
                    float(mean_coverage),
                    float(positive),
                    -float(aabb_gap or 0.0),
                    -float(pair[0]),
                    -float(pair[1]),
                )
                candidates.append((priority, record))

        accepted, rejected = [], []
        for _, record in sorted(candidates, key=lambda item: item[0], reverse=True):
            first, second = record["first"], record["second"]
            if union.find(first) == union.find(second):
                duplicate = dict(record)
                duplicate["reason"] = "already_connected"
                rejected.append(duplicate)
                continue
            conflict = union.cross_conflict(
                first, second, self.config.hard_conflict_frames
            )
            if conflict is not None:
                blocked = dict(record)
                blocked["reason"] = "cluster_cannot_link"
                blocked["blocking_conflict"] = conflict
                rejected.append(blocked)
                continue
            canonical = union.union(first, second)
            merged = dict(record)
            merged["canonical"] = canonical
            accepted.append(merged)

        aliases = {track_id: union.find(track_id) for track_id in all_ids}
        groups: Dict[int, Tuple[int, ...]] = {}
        for canonical in sorted(set(aliases.values())):
            groups[canonical] = tuple(
                track_id for track_id in all_ids if aliases[track_id] == canonical
            )
        rejected_prefilter = [
            {**record, "reason": "prefilter"}
            for record in records
            if record["prefilter_reasons"]
        ]
        statistics = {
            "frames": int(self.frames),
            "input_tracks": len(all_ids),
            "output_tracks": len(groups),
            "merged_tracks": len(all_ids) - len(groups),
            "positive_pairs": len(self.positive_frames),
            "conflict_pairs": len(self.conflict_frames),
            "eligible_edges": len(candidates),
            "accepted_edges": len(accepted),
            "rejected_edges": len(rejected) + len(rejected_prefilter),
            "matched_intersections": int(self.matched_intersections),
        }
        return TrackOptimization(
            aliases=aliases,
            groups=groups,
            accepted_edges=tuple(accepted),
            rejected_edges=tuple(rejected_prefilter + rejected),
            pair_records=tuple(records),
            statistics=statistics,
        )


def merge_instance_semantics(
    instance_semantics: Mapping[int, Mapping],
    aliases: Mapping[int, int],
    max_views: int = 10,
    active_instance_ids: Optional[Iterable[int]] = None,
) -> Tuple[Dict[int, dict], dict]:
    """Merge object-level OVI view buffers without creating new VLM queries.

    At most one crop is retained per frame for a stabilized object, then OVI's
    original top-visible-view rule is reapplied.  Language features remain on
    the object records and never enter Gaussian storage.
    """
    if max_views <= 0:
        raise ValueError("max_views must be positive")
    active = (
        None
        if active_instance_ids is None
        else {int(value) for value in active_instance_ids if int(value)}
    )
    grouped: Dict[int, List[Tuple[int, Mapping]]] = {}
    all_input_observations = sum(
        len(record.get("frame_id", [])) for record in instance_semantics.values()
    )
    for instance_id, record in instance_semantics.items():
        instance_id = int(instance_id)
        canonical = int(aliases.get(instance_id, instance_id))
        if active is not None and canonical not in active:
            continue
        grouped.setdefault(canonical, []).append((instance_id, record))

    output: Dict[int, dict] = {}
    input_observations = 0
    deduplicated_observations = 0
    for canonical, sources in sorted(grouped.items()):
        per_frame: MutableMapping[int, Tuple[float, int, dict]] = {}
        template = max(
            sources,
            key=lambda item: (len(item[1].get("frame_id", [])), -item[0]),
        )[1]
        for source_id, record in sources:
            fields = (
                list(record.get("frame_id", [])),
                list(record.get("feat", [])),
                list(record.get("pose", [])),
                list(record.get("vis_area", [])),
                list(record.get("box_2d", [])),
            )
            lengths = {len(value) for value in fields}
            if len(lengths) != 1:
                raise ValueError("OVI semantic view arrays differ in length")
            input_observations += len(fields[0])
            for frame_id, feature, pose, visibility, box in zip(*fields):
                item = {
                    "frame_id": int(frame_id),
                    "feat": np.asarray(feature),
                    "pose": np.asarray(pose),
                    "vis_area": float(visibility),
                    "box_2d": tuple(box),
                }
                key = (float(visibility), -int(source_id))
                previous = per_frame.get(int(frame_id))
                if previous is None or key > previous[:2]:
                    per_frame[int(frame_id)] = (key[0], key[1], item)
        observations = [value[2] for value in per_frame.values()]
        deduplicated_observations += len(observations)
        observations.sort(
            key=lambda item: (item["vis_area"], item["frame_id"], item["box_2d"])
        )
        observations = observations[-max_views:]
        merged = {
            "frame_id": [item["frame_id"] for item in observations],
            "feat": [item["feat"] for item in observations],
            "pose": [item["pose"] for item in observations],
            "vis_area": [item["vis_area"] for item in observations],
            "box_2d": [item["box_2d"] for item in observations],
            "color": np.asarray(
                [
                    ((canonical * 2654435761) & 0xFFFFFF) >> 16,
                    (((canonical * 2654435761) & 0xFFFFFF) >> 8) & 255,
                    (canonical * 2654435761) & 255,
                ],
                dtype=np.uint8,
            ),
        }
        for key in ("bbox_c", "bbox_s", "bbox_rot", "view_map"):
            if key in template:
                merged[key] = template[key]
        output[canonical] = merged
    audit = {
        "input_instances": len(instance_semantics),
        "output_instances": len(output),
        "inactive_instances_pruned": len(instance_semantics) - sum(
            len(values) for values in grouped.values()
        ),
        "input_selected_view_records": int(all_input_observations),
        "active_input_selected_view_records": int(input_observations),
        "deduplicated_view_records": int(deduplicated_observations),
        "output_selected_view_records": int(
            sum(len(record["frame_id"]) for record in output.values())
        ),
        "new_vlm_queries": 0,
        "max_views_per_instance": int(max_views),
    }
    return output, audit
