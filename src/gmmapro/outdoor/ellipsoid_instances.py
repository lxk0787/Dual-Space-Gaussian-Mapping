"""Deterministic hierarchical instance decoding over occupied GMMap support.

The module deliberately separates *geometry support* from *object identity*.
An instance may contain many occupied Gaussian components, while no free-space
component is ever assigned an instance or semantic label.  Dense local edges
first form conservative cores.  Disconnected structure cores may then be
joined by a small number of mutually-best ellipsoid bridges.  This avoids the
single-linkage failure in which a chain of weak point edges merges adjacent
buildings.

The decoder is also usable as a frozen-surface representation diagnostic.  Its
state-free entry point does not claim online tracking; the online graph uses
the same node and bridge tests but additionally accumulates view/lineage
evidence before committing an edge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class HierarchicalEllipsoidInstanceConfig:
    """Geometry-only controls for the frozen-surface diagnostic.

    KITTI-360 IDs 11/26 are building/car.  The values are intentionally class
    generic at the API boundary: another protocol can provide its own structure
    and compact-thing labels without changing the algorithm.
    """

    core_radius_m: float = 2.0
    core_radius_by_label: tuple[tuple[int, float], ...] = ((11, 2.0), (26, 1.0))
    minimum_core_points: int = 20
    structure_labels: tuple[int, ...] = (11,)
    maximum_bridge_aabb_gap_m: float = 6.0
    maximum_bridge_centroid_distance_m: float = 24.0
    minimum_normal_cosine: float = 0.92
    maximum_bidirectional_plane_gap_m: float = 0.8
    minimum_bridge_score: float = 0.30
    minimum_best_margin: float = 0.06
    maximum_bridge_rounds: int = 1
    support_query_radius_m: float = 3.0
    minimum_support_components: int = 3
    maximum_appearance_distance: float = float("inf")
    maximum_appearance_hellinger: float = float("inf")
    minimum_appearance_weight: float = 0.0
    require_appearance_support: bool = False

    def __post_init__(self) -> None:
        if self.core_radius_m <= 0.0 or self.minimum_core_points <= 0:
            raise ValueError("invalid core configuration")
        radii = dict(self.core_radius_by_label)
        if any(float(value) <= 0.0 for value in radii.values()):
            raise ValueError("core radii must be positive")
        if (
            self.maximum_bridge_aabb_gap_m < 0.0
            or self.maximum_bridge_centroid_distance_m <= 0.0
            or not 0.0 <= self.minimum_normal_cosine <= 1.0
            or self.maximum_bidirectional_plane_gap_m < 0.0
            or not 0.0 <= self.minimum_bridge_score <= 1.0
            or not 0.0 <= self.minimum_best_margin <= 1.0
            or self.maximum_bridge_rounds <= 0
            or self.support_query_radius_m <= 0.0
            or self.minimum_support_components <= 0
            or self.maximum_appearance_distance < 0.0
            or self.maximum_appearance_hellinger < 0.0
            or self.minimum_appearance_weight < 0.0
        ):
            raise ValueError("invalid ellipsoid bridge configuration")


@dataclass(frozen=True)
class EllipsoidCore:
    core_id: int
    label_id: int
    point_indices: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    normal: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    appearance_mean: np.ndarray
    appearance_variance: np.ndarray
    appearance_weight: float


@dataclass(frozen=True)
class EllipsoidBridge:
    first_core_id: int
    second_core_id: int
    score: float
    aabb_gap_m: float
    plane_gap_m: float
    normal_cosine: float
    appearance_distance: float = float("nan")
    appearance_hellinger: float = float("nan")
    round_index: int = 1


@dataclass(frozen=True)
class ComponentEntityEvidence:
    """Sparse category-agnostic evidence lifted from one visible 2-D entity."""

    entity_id: int
    component_weights: tuple[tuple[int, float], ...]
    quality: float = 1.0

    def __post_init__(self) -> None:
        if self.entity_id <= 0 or not 0.0 <= self.quality <= 1.0:
            raise ValueError("invalid entity evidence")
        component_ids = [int(item[0]) for item in self.component_weights]
        if (
            any(component_id <= 0 for component_id in component_ids)
            or len(component_ids) != len(set(component_ids))
            or any(float(item[1]) <= 0.0 for item in self.component_weights)
        ):
            raise ValueError("component evidence must be unique and positive")


@dataclass(frozen=True)
class OnlineEllipsoidInstanceGraphConfig:
    top_k_instances_per_component: int = 4
    minimum_component_weight: float = 0.05
    minimum_committed_views: int = 2
    minimum_dominant_fraction: float = 0.60
    minimum_dominant_margin: float = 0.10
    negative_evidence_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.top_k_instances_per_component <= 0:
            raise ValueError("top-k component evidence must be positive")
        if self.minimum_component_weight <= 0.0:
            raise ValueError("minimum component weight must be positive")
        if self.minimum_committed_views <= 0:
            raise ValueError("minimum committed views must be positive")
        if not 0.0 <= self.minimum_dominant_fraction <= 1.0:
            raise ValueError("invalid dominant fraction")
        if not 0.0 <= self.minimum_dominant_margin <= 1.0:
            raise ValueError("invalid dominant margin")
        if self.negative_evidence_scale < 0.0:
            raise ValueError("negative evidence scale cannot be negative")


class OnlineEllipsoidInstanceGraph:
    """Reversible sparse instance evidence keyed by stable occupied IDs.

    This first online implementation accepts a stable category-agnostic entity
    ID supplied by the frontend (for example an OVI online track).  It does not
    store semantics or language features.  Same-frame competing entities add
    negative evidence to shared components, preventing a broad Gaussian from
    acquiring both identities merely because both masks touch it.

    Every frame delta is journaled and can be withdrawn.  Native fusion/removal
    is handled by :meth:`migrate_lineage`; this is evidence migration, not
    pointer identity.  Only callers holding occupied component IDs may update
    the graph, so free Gaussians have no storage path.
    """

    def __init__(
        self,
        config: OnlineEllipsoidInstanceGraphConfig = OnlineEllipsoidInstanceGraphConfig(),
    ) -> None:
        self.config = config
        self._positive: dict[int, dict[int, float]] = {}
        self._negative: dict[int, dict[int, float]] = {}
        self._views: dict[tuple[int, int], set[int]] = {}
        self._journal: dict[
            int,
            dict[
                int,
                tuple[dict[int, float], dict[int, float], dict[int, set[int]]],
            ],
        ] = {}
        self.updates = 0
        self.rollbacks = 0
        self.lineage_migrations = 0
        self.lineage_removals = 0
        self.lineage_commit_barriers = 0

    @staticmethod
    def _add(
        table: dict[int, dict[int, float]],
        component_id: int,
        entity_id: int,
        delta: float,
    ) -> None:
        row = table.setdefault(int(component_id), {})
        value = row.get(int(entity_id), 0.0) + float(delta)
        if value <= 1.0e-12:
            row.pop(int(entity_id), None)
        else:
            row[int(entity_id)] = value
        if not row:
            table.pop(int(component_id), None)

    def update(
        self,
        frame_index: int,
        observations: Sequence[ComponentEntityEvidence],
        *,
        occupied_component_ids: Sequence[int],
    ) -> None:
        frame_index = int(frame_index)
        if frame_index in self._journal:
            raise ValueError("frame evidence already exists; rollback before replay")
        occupied = {int(value) for value in occupied_component_ids}
        normalized = sorted(observations, key=lambda item: item.entity_id)
        touched = {
            int(component_id)
            for observation in normalized
            for component_id, raw_weight in observation.component_weights
            if int(component_id) in occupied
            and float(raw_weight) * observation.quality
            >= self.config.minimum_component_weight
        }
        snapshot = {
            component_id: (
                dict(self._positive.get(component_id, {})),
                dict(self._negative.get(component_id, {})),
                {
                    entity_id: set(self._views.get((component_id, entity_id), set()))
                    for entity_id in set(self._positive.get(component_id, {}))
                    | set(self._negative.get(component_id, {}))
                },
            )
            for component_id in sorted(touched)
        }
        seen_by_component: dict[int, list[tuple[int, float]]] = {}
        for observation in normalized:
            for component_id, raw_weight in sorted(observation.component_weights):
                component_id = int(component_id)
                if component_id not in occupied:
                    continue
                weight = float(raw_weight) * observation.quality
                if weight < self.config.minimum_component_weight:
                    continue
                self._add(self._positive, component_id, observation.entity_id, weight)
                view_key = (component_id, observation.entity_id)
                self._views.setdefault(view_key, set()).add(frame_index)
                seen_by_component.setdefault(component_id, []).append(
                    (observation.entity_id, weight)
                )
        # A component touched by two different same-frame entities is
        # ambiguous.  Each identity receives negative evidence proportional to
        # the competitor, rather than an irreversible winner-takes-all write.
        for component_id, values in sorted(seen_by_component.items()):
            if len(values) < 2:
                continue
            for entity_id, weight in values:
                competitor = max(
                    candidate_weight
                    for candidate_id, candidate_weight in values
                    if candidate_id != entity_id
                )
                penalty = min(weight, competitor) * self.config.negative_evidence_scale
                self._add(self._negative, component_id, entity_id, penalty)
        self._journal[frame_index] = snapshot
        self._prune(touched)
        self.updates += 1

    def _prune(self, component_ids: Sequence[int] | None = None) -> None:
        """Enforce top-K only where the preceding operation changed a row.

        Passing ``None`` retains the original full-table reference behavior.
        Every mutating caller supplies its exact touched set; all other rows
        were already pruned after their most recent mutation.
        """

        top_k = self.config.top_k_instances_per_component
        candidates = (
            set(self._positive) | set(self._negative)
            if component_ids is None
            else {int(value) for value in component_ids}
        )
        for component_id in sorted(candidates):
            entity_ids = set(self._positive.get(component_id, {})) | set(
                self._negative.get(component_id, {})
            )
            ordered = sorted(
                entity_ids,
                key=lambda entity_id: (
                    -self.score(component_id, entity_id),
                    entity_id,
                ),
            )
            for entity_id in ordered[top_k:]:
                self._positive.get(component_id, {}).pop(entity_id, None)
                self._negative.get(component_id, {}).pop(entity_id, None)
                self._views.pop((component_id, entity_id), None)

    def rollback(self, frame_index: int) -> None:
        frame_index = int(frame_index)
        if frame_index not in self._journal:
            raise KeyError(frame_index)
        if frame_index != max(self._journal):
            raise ValueError("online graph rollback must follow reverse frame order")
        snapshot = self._journal.pop(frame_index)
        for component_id, (positive, negative, views) in snapshot.items():
            current_entities = set(self._positive.get(component_id, {})) | set(
                self._negative.get(component_id, {})
            )
            self._positive.pop(component_id, None)
            self._negative.pop(component_id, None)
            for entity_id in current_entities:
                self._views.pop((component_id, entity_id), None)
            if positive:
                self._positive[component_id] = dict(positive)
            if negative:
                self._negative[component_id] = dict(negative)
            for entity_id, frame_ids in views.items():
                if frame_ids:
                    self._views[(component_id, entity_id)] = set(frame_ids)
        self.rollbacks += 1

    def migrate_lineage(
        self,
        result_component_id: int,
        source_component_ids: Sequence[int],
        *,
        removed: bool = False,
    ) -> None:
        # Native component replacement changes the key space of every pending
        # snapshot.  Treat it as a deterministic commit barrier; restoring a
        # pre-fusion component after the native map deleted it would be stale.
        if self._journal:
            self._journal.clear()
            self.lineage_commit_barriers += 1
        self._migrate_lineage_event(
            result_component_id, source_component_ids, removed=removed
        )
        if not removed:
            self._prune((result_component_id,))

    def migrate_lineage_events(self, events: Sequence[tuple]) -> None:
        """Apply one native frame's ordered lineage with a single top-K prune."""

        ordered = tuple(events)
        if not ordered:
            return
        if self._journal:
            self._journal.clear()
            self.lineage_commit_barriers += 1
        touched = set()
        for operation, result_component_id, source_component_ids in ordered:
            if operation in (0, "add", "Add"):
                continue
            removed = operation in (2, "remove", "Remove")
            if operation not in (1, "fuse", "Fuse", 2, "remove", "Remove"):
                raise ValueError(f"unsupported lineage operation: {operation}")
            self._migrate_lineage_event(
                result_component_id, source_component_ids, removed=removed
            )
            if not removed:
                touched.add(int(result_component_id))
        self._prune(touched)

    def _migrate_lineage_event(
        self,
        result_component_id: int,
        source_component_ids: Sequence[int],
        *,
        removed: bool,
    ) -> None:
        result = int(result_component_id)
        sources = sorted(
            {int(value) for value in source_component_ids if int(value) > 0}
        )
        if removed:
            for source in sources:
                entity_ids = set(self._positive.get(source, {})) | set(
                    self._negative.get(source, {})
                )
                self._positive.pop(source, None)
                self._negative.pop(source, None)
                for entity_id in entity_ids:
                    self._views.pop((source, entity_id), None)
            self.lineage_removals += len(sources)
            return
        if result <= 0:
            raise ValueError("fused lineage requires a positive result ID")
        for source in sources:
            if source == result:
                continue
            source_positive = self._positive.pop(source, {})
            source_negative = self._negative.pop(source, {})
            entity_ids = set(source_positive) | set(source_negative)
            for entity_id, value in source_positive.items():
                self._add(self._positive, result, entity_id, value)
            for entity_id, value in source_negative.items():
                self._add(self._negative, result, entity_id, value)
            for entity_id in entity_ids:
                key = (source, entity_id)
                target = (result, entity_id)
                source_views = self._views.pop(key, set())
                if source_views:
                    self._views.setdefault(target, set()).update(source_views)
            self.lineage_migrations += 1

    def score(self, component_id: int, entity_id: int) -> float:
        return self._positive.get(int(component_id), {}).get(
            int(entity_id), 0.0
        ) - self._negative.get(int(component_id), {}).get(int(entity_id), 0.0)

    def component_entity(self, component_id: int) -> int:
        component_id = int(component_id)
        candidates = sorted(
            self._positive.get(component_id, {}),
            key=lambda entity_id: (-self.score(component_id, entity_id), entity_id),
        )
        if not candidates:
            return 0
        best = candidates[0]
        best_score = max(self.score(component_id, best), 0.0)
        runner_up = (
            max(self.score(component_id, candidates[1]), 0.0)
            if len(candidates) > 1
            else 0.0
        )
        positive_total = sum(
            max(self.score(component_id, entity_id), 0.0) for entity_id in candidates
        )
        if (
            len(self._views.get((component_id, best), set()))
            < self.config.minimum_committed_views
            or best_score / max(positive_total, 1.0e-12)
            < self.config.minimum_dominant_fraction
            or (best_score - runner_up) / max(best_score, 1.0e-12)
            < self.config.minimum_dominant_margin
        ):
            return 0
        return int(best)

    def decode(self, component_ids: np.ndarray) -> np.ndarray:
        values = np.asarray(component_ids, np.uint64).reshape(-1)
        # Frame-local memoization: a large Gaussian may explain thousands of
        # pixels, but its current sparse evidence is identical for all of them.
        # Never persist the result across fusion, rollback or evidence updates.
        unique, inverse = np.unique(values, return_inverse=True)
        labels = np.asarray([self.component_entity(int(value)) for value in unique], np.int64)
        return labels[inverse]

    def committed_support_rows(
        self, occupied_component_ids: Sequence[int], stable_track_ids: Sequence[int]
    ) -> list[tuple[int, int, float]]:
        """Read-only sparse query support, retaining competing track hypotheses.

        Weights use ALL positive net evidence in the denominator, not just
        published tracks: excluding an uncommitted competitor must not inflate
        a track's confidence. The occupied allow-list is mandatory.
        """
        tracks = {int(value) for value in stable_track_ids if int(value) > 0}
        rows = []
        for component in sorted({int(v) for v in occupied_component_ids if int(v) > 0}):
            scores = {track: max(self.score(component, track), 0.0)
                      for track in self._positive.get(component, {})}
            total = sum(scores.values())
            if total <= 0:
                continue
            for track in sorted(tracks.intersection(scores)):
                if (scores[track] > 0 and len(self._views.get((component, track), ()))
                        >= self.config.minimum_committed_views):
                    rows.append((component, track, scores[track] / total))
        return rows

    def spatial_support_rows(
        self, occupied_component_ids: Sequence[int], stable_track_ids: Sequence[int]
    ) -> list[tuple[int, int, float]]:
        """Observed hypotheses for a LOCAL spatial decoder, not object merging.

        Two real objects touching one broad Gaussian must not annihilate each
        other's existence. Use positive evidence here, retaining competitors in
        the denominator. The caller must gate by each track's observed spatial
        support; these rows must never be treated as a whole-parent top-1 label
        or as evidence that the tracks should merge. Legacy net-score decoding
        and all rollback/lineage behavior remain unchanged.
        """
        tracks = {int(t) for t in stable_track_ids if int(t) > 0}
        result = []
        for component in sorted({int(c) for c in occupied_component_ids if int(c) > 0}):
            positive = self._positive.get(component, {})
            total = sum(positive.values())
            if total <= 0:
                continue
            for track in sorted(tracks.intersection(positive)):
                if len(self._views.get((component, track), ())) >= self.config.minimum_committed_views:
                    result.append((component, track, positive[track]/total))
        return result

    def statistics(self) -> dict[str, int | float]:
        assignments = {
            component_id: self.component_entity(component_id)
            for component_id in sorted(self._positive)
        }
        return {
            "updates": self.updates,
            "rollbacks": self.rollbacks,
            "lineage_migrations": self.lineage_migrations,
            "lineage_removals": self.lineage_removals,
            "lineage_commit_barriers": self.lineage_commit_barriers,
            "components_with_evidence": len(self._positive),
            "committed_components": sum(value > 0 for value in assignments.values()),
            "entities": len({value for value in assignments.values() if value > 0}),
            "positive_entries": sum(len(row) for row in self._positive.values()),
            "negative_entries": sum(len(row) for row in self._negative.values()),
        }


def _aabb_gap(first: EllipsoidCore, second: EllipsoidCore) -> float:
    delta = np.maximum(
        np.maximum(first.minimum - second.maximum, second.minimum - first.maximum),
        0.0,
    )
    return float(np.linalg.norm(delta))


def _fit_core(
    core_id: int,
    label_id: int,
    point_indices: np.ndarray,
    xyz: np.ndarray,
    support_means: np.ndarray,
    support_covariances: np.ndarray,
    support_tree: cKDTree | None,
    support_query_radius_m: float,
    minimum_support_components: int,
    support_appearance_mean: np.ndarray,
    support_appearance_variance: np.ndarray,
    support_appearance_weight: np.ndarray,
) -> EllipsoidCore:
    points = xyz[point_indices].astype(np.float64, copy=False)
    selected_means = np.empty((0, 3), np.float64)
    selected_covariances = np.empty((0, 3, 3), np.float64)
    selected = np.empty(0, np.int64)
    if support_tree is not None:
        candidates = set()
        # Query a bounded deterministic sample.  The native Gaussian moments
        # carry the anisotropy; the surface points retain the exact evaluation
        # support and AABB.
        stride = max(1, len(points) // 128)
        for values in support_tree.query_ball_point(
            points[::stride], r=support_query_radius_m
        ):
            candidates.update(int(value) for value in values)
        if len(candidates) >= minimum_support_components:
            selected = np.asarray(sorted(candidates), np.int64)
            selected_means = support_means[selected].astype(np.float64, copy=False)
            selected_covariances = support_covariances[selected].astype(
                np.float64, copy=False
            )
    if len(selected_means):
        mean = np.mean(selected_means, axis=0)
        delta = selected_means - mean
        covariance = np.mean(
            selected_covariances + delta[:, :, None] * delta[:, None, :], axis=0
        )
    else:
        mean = np.mean(points, axis=0)
        delta = points - mean
        covariance = delta.T @ delta / max(len(points), 1)
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, int(np.argmin(values))]
    dominant = int(np.argmax(np.abs(normal)))
    if normal[dominant] < 0.0:
        normal = -normal
    appearance_mean = np.zeros(3, np.float64)
    appearance_variance = np.zeros(3, np.float64)
    appearance_weight = 0.0
    if len(selected):
        local_weights = np.asarray(support_appearance_weight[selected], np.float64)
        valid_appearance = local_weights > 0.0
        if np.any(valid_appearance):
            local_weights = local_weights[valid_appearance]
            local_means = np.asarray(
                support_appearance_mean[selected][valid_appearance], np.float64
            )
            local_variance = np.asarray(
                support_appearance_variance[selected][valid_appearance], np.float64
            )
            appearance_weight = float(np.sum(local_weights))
            appearance_mean = (
                np.sum(local_means * local_weights[:, None], axis=0) / appearance_weight
            )
            appearance_delta = local_means - appearance_mean
            appearance_variance = (
                np.sum(
                    (local_variance + appearance_delta * appearance_delta)
                    * local_weights[:, None],
                    axis=0,
                )
                / appearance_weight
            )
    return EllipsoidCore(
        core_id=int(core_id),
        label_id=int(label_id),
        point_indices=np.asarray(point_indices, np.int64),
        mean=mean,
        covariance=covariance,
        normal=normal,
        minimum=np.min(points, axis=0),
        maximum=np.max(points, axis=0),
        appearance_mean=appearance_mean,
        appearance_variance=appearance_variance,
        appearance_weight=appearance_weight,
    )


def _radius_cores(
    xyz: np.ndarray,
    labels: np.ndarray,
    instance_label_ids: Sequence[int],
    radius_m: float,
    radius_by_label: Mapping[int, float],
    minimum_points: int,
    support_means: np.ndarray,
    support_covariances: np.ndarray,
    support_labels: np.ndarray,
    support_appearance_mean: np.ndarray,
    support_appearance_variance: np.ndarray,
    support_appearance_weight: np.ndarray,
    config: HierarchicalEllipsoidInstanceConfig,
) -> list[EllipsoidCore]:
    cores: list[EllipsoidCore] = []
    next_core_id = 1
    for label_id in sorted(int(value) for value in instance_label_ids):
        indices = np.flatnonzero(labels == label_id)
        if not len(indices):
            continue
        points = xyz[indices]
        tree = cKDTree(points)
        visited = np.zeros(len(points), bool)
        support_mask = support_labels == label_id
        class_support_means = support_means[support_mask]
        class_support_covariances = support_covariances[support_mask]
        class_support_appearance_mean = support_appearance_mean[support_mask]
        class_support_appearance_variance = support_appearance_variance[support_mask]
        class_support_appearance_weight = support_appearance_weight[support_mask]
        support_tree = (
            cKDTree(class_support_means) if len(class_support_means) else None
        )
        local_radius = float(radius_by_label.get(label_id, radius_m))
        for seed in range(len(points)):
            if visited[seed]:
                continue
            queue = [seed]
            visited[seed] = True
            component: list[int] = []
            while queue:
                current = queue.pop()
                component.append(current)
                for neighbor in sorted(
                    int(value)
                    for value in tree.query_ball_point(points[current], local_radius)
                ):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            if len(component) < minimum_points:
                continue
            point_indices = indices[np.asarray(component, np.int64)]
            cores.append(
                _fit_core(
                    next_core_id,
                    label_id,
                    point_indices,
                    xyz,
                    class_support_means,
                    class_support_covariances,
                    support_tree,
                    config.support_query_radius_m,
                    config.minimum_support_components,
                    class_support_appearance_mean,
                    class_support_appearance_variance,
                    class_support_appearance_weight,
                )
            )
            next_core_id += 1
    return cores


def _bridge(first: EllipsoidCore, second: EllipsoidCore, config):
    centroid_distance = float(np.linalg.norm(second.mean - first.mean))
    if centroid_distance > config.maximum_bridge_centroid_distance_m:
        return None
    gap = _aabb_gap(first, second)
    if gap > config.maximum_bridge_aabb_gap_m:
        return None
    cosine = abs(float(np.dot(first.normal, second.normal)))
    if cosine < config.minimum_normal_cosine:
        return None
    delta = second.mean - first.mean
    plane_gap = max(
        abs(float(np.dot(delta, first.normal))),
        abs(float(np.dot(delta, second.normal))),
    )
    if plane_gap > config.maximum_bidirectional_plane_gap_m:
        return None
    appearance_distance = float("nan")
    appearance_hellinger = float("nan")
    appearance_gate_enabled = np.isfinite(
        config.maximum_appearance_distance
    ) or np.isfinite(config.maximum_appearance_hellinger)
    if appearance_gate_enabled:
        has_appearance = (
            first.appearance_weight >= config.minimum_appearance_weight
            and second.appearance_weight >= config.minimum_appearance_weight
        )
        if config.require_appearance_support and not has_appearance:
            return None
        if has_appearance:
            appearance_distance = float(
                np.linalg.norm(first.appearance_mean - second.appearance_mean)
            )
            if appearance_distance > config.maximum_appearance_distance:
                return None
            first_variance = np.maximum(first.appearance_variance, 1.0e-4)
            second_variance = np.maximum(second.appearance_variance, 1.0e-4)
            variance_sum = first_variance + second_variance
            coefficient = float(
                np.prod(
                    np.power(first_variance * second_variance, 0.25)
                    / np.sqrt(0.5 * variance_sum)
                )
                * np.exp(
                    -0.25
                    * np.sum(
                        (first.appearance_mean - second.appearance_mean) ** 2
                        / variance_sum
                    )
                )
            )
            appearance_hellinger = float(
                np.sqrt(max(0.0, 1.0 - np.clip(coefficient, 0.0, 1.0)))
            )
            if appearance_hellinger > config.maximum_appearance_hellinger:
                return None
    gap_score = np.exp(-gap / max(config.maximum_bridge_aabb_gap_m, 1.0e-6))
    plane_score = np.exp(
        -plane_gap / max(config.maximum_bidirectional_plane_gap_m, 1.0e-6)
    )
    # Normal agreement is deliberately squared: an apparently short gap must
    # not bridge differently oriented facades merely because their AABBs touch.
    score = float(gap_score * plane_score * cosine * cosine)
    if score < config.minimum_bridge_score:
        return None
    return EllipsoidBridge(
        first_core_id=first.core_id,
        second_core_id=second.core_id,
        score=score,
        aabb_gap_m=gap,
        plane_gap_m=plane_gap,
        normal_cosine=cosine,
        appearance_distance=appearance_distance,
        appearance_hellinger=appearance_hellinger,
    )


def _mutually_best_bridges(
    cores: Sequence[EllipsoidCore], config: HierarchicalEllipsoidInstanceConfig
) -> list[EllipsoidBridge]:
    structure = set(int(value) for value in config.structure_labels)
    candidates: list[EllipsoidBridge] = []
    for first_index, first in enumerate(cores):
        if first.label_id not in structure:
            continue
        for second in cores[first_index + 1 :]:
            if second.label_id != first.label_id:
                continue
            edge = _bridge(first, second, config)
            if edge is not None:
                candidates.append(edge)
    by_core: dict[int, list[EllipsoidBridge]] = {}
    for edge in candidates:
        by_core.setdefault(edge.first_core_id, []).append(edge)
        by_core.setdefault(edge.second_core_id, []).append(edge)
    accepted = []
    for edge in sorted(
        candidates,
        key=lambda item: (-item.score, item.first_core_id, item.second_core_id),
    ):
        valid = True
        for core_id in (edge.first_core_id, edge.second_core_id):
            ordered = sorted(
                by_core[core_id],
                key=lambda item: (
                    -item.score,
                    item.first_core_id,
                    item.second_core_id,
                ),
            )
            if ordered[0] != edge:
                valid = False
                break
            runner_up = ordered[1].score if len(ordered) > 1 else 0.0
            if edge.score - runner_up < config.minimum_best_margin:
                valid = False
                break
        if valid:
            accepted.append(edge)
    return sorted(accepted, key=lambda item: (item.first_core_id, item.second_core_id))


def _aggregate_cores(cores: Sequence[EllipsoidCore], core_id: int) -> EllipsoidCore:
    """Moment-match a committed core group before the next bridge round.

    Re-fitting is the important difference from transitive single linkage: a
    newly formed group may continue to grow only if its *aggregate* tangent
    plane and covariance still agree with the next candidate.  The operation
    uses no semantics beyond the shared class label and introduces no dense
    per-Gaussian feature storage.
    """

    if not cores:
        raise ValueError("cannot aggregate an empty core group")
    label_id = int(cores[0].label_id)
    if any(int(core.label_id) != label_id for core in cores):
        raise ValueError("an aggregate core cannot cross semantic labels")
    weights = np.asarray([len(core.point_indices) for core in cores], np.float64)
    weights /= np.sum(weights)
    means = np.asarray([core.mean for core in cores], np.float64)
    mean = np.sum(means * weights[:, None], axis=0)
    covariance = np.zeros((3, 3), np.float64)
    for weight, core, core_mean in zip(weights, cores, means):
        delta = core_mean - mean
        covariance += weight * (
            np.asarray(core.covariance, np.float64) + np.outer(delta, delta)
        )
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, int(np.argmin(values))]
    dominant = int(np.argmax(np.abs(normal)))
    if normal[dominant] < 0.0:
        normal = -normal
    appearance_weights = np.asarray(
        [core.appearance_weight for core in cores], np.float64
    )
    appearance_weight = float(np.sum(appearance_weights))
    appearance_mean = np.zeros(3, np.float64)
    appearance_variance = np.zeros(3, np.float64)
    if appearance_weight > 0.0:
        appearance_means = np.asarray(
            [core.appearance_mean for core in cores], np.float64
        )
        appearance_mean = (
            np.sum(appearance_means * appearance_weights[:, None], axis=0)
            / appearance_weight
        )
        appearance_delta = appearance_means - appearance_mean
        appearance_variance = (
            np.sum(
                (
                    np.asarray([core.appearance_variance for core in cores])
                    + appearance_delta * appearance_delta
                )
                * appearance_weights[:, None],
                axis=0,
            )
            / appearance_weight
        )
    return EllipsoidCore(
        core_id=int(core_id),
        label_id=label_id,
        point_indices=np.concatenate(
            [np.asarray(core.point_indices, np.int64) for core in cores]
        ),
        mean=mean,
        covariance=covariance,
        normal=normal,
        minimum=np.min(np.asarray([core.minimum for core in cores]), axis=0),
        maximum=np.max(np.asarray([core.maximum for core in cores]), axis=0),
        appearance_mean=appearance_mean,
        appearance_variance=appearance_variance,
        appearance_weight=appearance_weight,
    )


def cluster_surface_instances_hierarchical_ellipsoid(
    surface_xyz: np.ndarray,
    surface_semantic_labels: np.ndarray,
    support_means: np.ndarray,
    support_covariances: np.ndarray,
    support_semantic_labels: np.ndarray,
    support_appearance_mean: np.ndarray | None = None,
    support_appearance_variance: np.ndarray | None = None,
    support_appearance_weight: np.ndarray | None = None,
    *,
    instance_label_ids: Sequence[int] = (11, 26),
    config: HierarchicalEllipsoidInstanceConfig = HierarchicalEllipsoidInstanceConfig(),
    return_diagnostics: bool = False,
):
    """Form strong local cores and join only unambiguous structure fragments.

    ``support_*`` must contain occupied components only.  Keeping the occupied
    contract explicit makes it impossible for this function to attach an
    object identity to a free Gaussian by accident.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    labels = np.asarray(surface_semantic_labels, np.int64).reshape(-1)
    means = np.asarray(support_means, np.float32).reshape(-1, 3)
    covariances = np.asarray(support_covariances, np.float32).reshape(-1, 3, 3)
    support_labels = np.asarray(support_semantic_labels, np.int64).reshape(-1)
    appearance_mean = (
        np.zeros((len(means), 3), np.float32)
        if support_appearance_mean is None
        else np.asarray(support_appearance_mean, np.float32).reshape(-1, 3)
    )
    appearance_variance = (
        np.zeros((len(means), 3), np.float32)
        if support_appearance_variance is None
        else np.asarray(support_appearance_variance, np.float32).reshape(-1, 3)
    )
    appearance_weight = (
        np.zeros(len(means), np.float32)
        if support_appearance_weight is None
        else np.asarray(support_appearance_weight, np.float32).reshape(-1)
    )
    if len(xyz) != len(labels):
        raise ValueError("surface xyz and labels must align")
    if len(means) != len(covariances) or len(means) != len(support_labels):
        raise ValueError("occupied support arrays must align")
    if (
        len(appearance_mean) != len(means)
        or len(appearance_variance) != len(means)
        or len(appearance_weight) != len(means)
    ):
        raise ValueError("occupied appearance arrays must align")
    radii = {int(key): float(value) for key, value in config.core_radius_by_label}
    cores = _radius_cores(
        xyz,
        labels,
        instance_label_ids,
        config.core_radius_m,
        radii,
        config.minimum_core_points,
        means,
        covariances,
        support_labels,
        appearance_mean,
        appearance_variance,
        appearance_weight,
        config,
    )
    parent = {core.core_id: core.core_id for core in cores}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    accepted: list[EllipsoidBridge] = []
    for round_index in range(1, config.maximum_bridge_rounds + 1):
        groups: dict[int, list[EllipsoidCore]] = {}
        for core in cores:
            groups.setdefault(find(core.core_id), []).append(core)
        round_cores = [
            _aggregate_cores(group, root) for root, group in sorted(groups.items())
        ]
        round_edges = _mutually_best_bridges(round_cores, config)
        if not round_edges:
            break
        committed = 0
        for edge in round_edges:
            first, second = find(edge.first_core_id), find(edge.second_core_id)
            if first == second:
                continue
            parent[max(first, second)] = min(first, second)
            accepted.append(
                EllipsoidBridge(
                    first_core_id=edge.first_core_id,
                    second_core_id=edge.second_core_id,
                    score=edge.score,
                    aabb_gap_m=edge.aabb_gap_m,
                    plane_gap_m=edge.plane_gap_m,
                    normal_cosine=edge.normal_cosine,
                    appearance_distance=edge.appearance_distance,
                    appearance_hellinger=edge.appearance_hellinger,
                    round_index=round_index,
                )
            )
            committed += 1
        if committed == 0:
            break
    output = np.zeros(len(xyz), np.int64)
    roots = sorted({find(core.core_id) for core in cores})
    output_id = {root: index + 1 for index, root in enumerate(roots)}
    for core in cores:
        output[core.point_indices] = (
            core.label_id * 100000 + output_id[find(core.core_id)]
        )
    diagnostics = {
        "cores": len(cores),
        "accepted_bridges": len(accepted),
        "instances": len(roots),
        "bridges": [
            {
                "first_core_id": edge.first_core_id,
                "second_core_id": edge.second_core_id,
                "score": edge.score,
                "aabb_gap_m": edge.aabb_gap_m,
                "plane_gap_m": edge.plane_gap_m,
                "normal_cosine": edge.normal_cosine,
                "appearance_distance": edge.appearance_distance,
                "appearance_hellinger": edge.appearance_hellinger,
                "round_index": edge.round_index,
            }
            for edge in accepted
        ],
    }
    return (output, diagnostics) if return_diagnostics else output


def aggregate_entity_ids_to_protocol_surface(
    raw_xyz: np.ndarray,
    raw_entity_ids: np.ndarray,
    protocol_xyz: np.ndarray,
    voxel_m: float,
) -> np.ndarray:
    """Transfer sparse identity votes through the exact protocol voxel key.

    This is not a nearest-neighbour expansion.  A protocol point receives an
    entity only from raw continuous-support samples in the same evaluation
    voxel, preventing an identity from crossing a one-voxel boundary.
    """

    raw_xyz = np.asarray(raw_xyz, np.float64).reshape(-1, 3)
    entity_ids = np.asarray(raw_entity_ids, np.int64).reshape(-1)
    protocol_xyz = np.asarray(protocol_xyz, np.float64).reshape(-1, 3)
    if len(raw_xyz) != len(entity_ids):
        raise ValueError("raw points and entity IDs must align")
    if voxel_m <= 0.0:
        raise ValueError("protocol voxel size must be positive")
    output = np.zeros(len(protocol_xyz), np.int64)
    positive = entity_ids > 0
    if not np.any(positive) or not len(protocol_xyz):
        return output
    raw_keys = np.floor(raw_xyz[positive] / voxel_m).astype(np.int64)
    raw_entities = entity_ids[positive]
    protocol_keys = np.floor(protocol_xyz / voxel_m).astype(np.int64)
    votes: dict[tuple[int, int, int], dict[int, int]] = {}
    for key, entity_id in zip(raw_keys, raw_entities):
        tuple_key = tuple(int(value) for value in key)
        row = votes.setdefault(tuple_key, {})
        row[int(entity_id)] = row.get(int(entity_id), 0) + 1
    for index, key in enumerate(protocol_keys):
        row = votes.get(tuple(int(value) for value in key), {})
        if row:
            output[index] = min(row, key=lambda value: (-row[value], value))
    return output


def merge_instance_cores_by_entity_evidence(
    instance_ids: np.ndarray,
    semantic_labels: np.ndarray,
    entity_ids: np.ndarray,
    *,
    minimum_core_support_fraction: float = 0.05,
    minimum_entity_purity: float = 0.70,
    minimum_entity_margin: float = 0.15,
    minimum_cores_per_merge: int = 2,
    require_same_semantic_label: bool = True,
    allowed_core_pairs: Sequence[tuple[int, int]] | None = None,
    return_diagnostics: bool = False,
    core_entity_mass: Mapping[int, Mapping[int, float]] | None = None,
):
    """Merge complete geometry cores using conservative persistent identity.

    The operation can never split a baseline core or change its semantic
    label. With require_same_semantic_label=False, a committed entity may join
    differently classified cores without changing their per-point semantics.
    This is not permission to merge by semantic similarity: persistent entity
    support, purity, margin and any allowed_core_pairs gate remain mandatory.
    An entity must be both sufficiently supported relative to the full
    core and unambiguous among the core's positive identity votes.  Singleton
    assignments retain the original core ID; therefore sparse evidence alone
    cannot perturb the reference decoder.

    Optional core_entity_mass supplies summed soft object probabilities instead
    of per-point winners. Unknown is excluded from purity but remains in total
    core support. This candidate path does not change any default threshold.
    """

    instances = np.asarray(instance_ids, np.int64).reshape(-1)
    labels = np.asarray(semantic_labels, np.int64).reshape(-1)
    entities = np.asarray(entity_ids, np.int64).reshape(-1)
    if len(instances) != len(labels) or len(instances) != len(entities):
        raise ValueError("instance, semantic and entity arrays must align")
    if (
        not 0.0 <= minimum_core_support_fraction <= 1.0
        or not 0.0 <= minimum_entity_purity <= 1.0
        or not 0.0 <= minimum_entity_margin <= 1.0
        or minimum_cores_per_merge < 2
    ):
        raise ValueError("invalid core merge configuration")
    output = instances.copy()
    if core_entity_mass is not None:
        known=set(map(int,np.unique(instances[instances>0])))
        if set(core_entity_mass)-known:
            raise ValueError('soft evidence for nonexistent core')
        for core, row in core_entity_mass.items():
            if any(int(e)<=0 or not np.isfinite(v) or v<0 for e,v in row.items()):
                raise ValueError('invalid soft core evidence')
            if sum(row.values())>np.count_nonzero(instances==core)+1e-8:
                raise ValueError('soft core evidence duplicates physical mass')
    assignments: dict[int, tuple[int, int, float, float]] = {}
    rejected_sparse = 0
    rejected_ambiguous = 0
    for instance_id in sorted(
        int(value) for value in np.unique(instances) if value > 0
    ):
        selected = instances == instance_id
        class_values = labels[selected]
        class_values = class_values[class_values > 0]
        if not len(class_values):
            continue
        values, counts = np.unique(class_values, return_counts=True)
        label_id = int(values[np.lexsort((values, -counts))[0]])
        positive = entities[selected]
        positive = positive[positive > 0]
        if core_entity_mass is not None:
            row=core_entity_mass.get(instance_id,{})
            entity_values=np.asarray(sorted(e for e in row if row[e]>0),np.int64)
            entity_counts=np.asarray([row[e] for e in entity_values],np.float64)
            positive_mass=float(entity_counts.sum())
        else:
            entity_values, entity_counts = np.unique(positive, return_counts=True)
            positive_mass=len(positive)
        if not len(entity_values):
            rejected_sparse += 1
            continue
        order = np.lexsort((entity_values, -entity_counts))
        best_id = int(entity_values[order[0]])
        best_count = float(entity_counts[order[0]])
        second_count = float(entity_counts[order[1]]) if len(order) > 1 else 0
        support = best_count / max(int(np.count_nonzero(selected)), 1)
        purity = best_count / max(positive_mass, 1e-12)
        margin = (best_count - second_count) / max(best_count, 1 if core_entity_mass is None else 1e-12)
        if support < minimum_core_support_fraction:
            rejected_sparse += 1
            continue
        if purity < minimum_entity_purity or margin < minimum_entity_margin:
            rejected_ambiguous += 1
            continue
        assignments[instance_id] = (label_id, best_id, support, purity)
    grouped: dict[tuple[int, int], list[int]] = {}
    for instance_id, (label_id, entity_id, _, _) in assignments.items():
        grouped.setdefault((label_id if require_same_semantic_label else 0, entity_id), []).append(instance_id)
    allowed = (
        None
        if allowed_core_pairs is None
        else {
            (min(int(first), int(second)), max(int(first), int(second)))
            for first, second in allowed_core_pairs
        }
    )
    merged_groups = []
    for key, core_ids in sorted(grouped.items()):
        core_ids = sorted(core_ids)
        if len(core_ids) < minimum_cores_per_merge:
            continue
        parent = {core_id: core_id for core_id in core_ids}

        def find(value):
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        candidate_pairs = [
            (first, second)
            for index, first in enumerate(core_ids)
            for second in core_ids[index + 1 :]
            if allowed is None or (first, second) in allowed
        ]
        for first, second in candidate_pairs:
            first_root, second_root = find(first), find(second)
            if first_root != second_root:
                parent[max(first_root, second_root)] = min(first_root, second_root)
        components: dict[int, list[int]] = {}
        for core_id in core_ids:
            components.setdefault(find(core_id), []).append(core_id)
        for retained, component_core_ids in sorted(components.items()):
            if len(component_core_ids) < minimum_cores_per_merge:
                continue
            for core_id in component_core_ids[1:]:
                output[instances == core_id] = retained
            merged_groups.append(
                {
                    "semantic_label": key[0],
                    "entity_id": key[1],
                    "core_ids": component_core_ids,
                    "retained_id": retained,
                }
            )
    diagnostics = {
        "input_cores": int(np.unique(instances[instances > 0]).size),
        "eligible_cores": len(assignments),
        "merged_groups": len(merged_groups),
        "merged_cores": sum(len(item["core_ids"]) - 1 for item in merged_groups),
        "output_cores": int(np.unique(output[output > 0]).size),
        "rejected_sparse": rejected_sparse,
        "rejected_ambiguous": rejected_ambiguous,
        "groups": merged_groups,
        "geometry_pair_gate": allowed is not None,
    }
    return (output, diagnostics) if return_diagnostics else output
