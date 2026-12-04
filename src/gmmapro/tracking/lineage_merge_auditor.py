"""Causal, reversible audit of OVI many-superpoint instance merges.

OVI remains the proposal tracker.  This module only rejects a proposed merge
after the same pair of stable category-agnostic lineages is separated by a
repeatable visual/depth boundary in several selected views.  Decisions are
resolver-only: raw lineage sufficient statistics are never rewritten, so an
expired or contradicted split can be rolled back deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class LineageMergeAuditConfig:
    enabled: bool = False
    minimum_confirmations: int = 3
    rollback_contradictions: int = 3
    window: int = 10
    minimum_points: int = 16
    minimum_bhattacharyya: float = 0.15
    minimum_rgb_contrast: float = 0.08
    minimum_depth_jump_m: float = 0.03
    minimum_aabb_gap_m: float = 0.03
    minimum_trace_overlap: float = 0.02
    maximum_children: int = 256
    maximum_pairs: int = 4096
    maximum_points_per_observation: int = 512
    require_explicit_rgb_depth_or_gap: bool = True
    minimum_reconnect_support: float = 0.0
    minimum_reconnect_margin: float = 0.0

    def __post_init__(self) -> None:
        if min(
            self.minimum_confirmations, self.rollback_contradictions,
            self.window, self.minimum_points, self.maximum_children,
            self.maximum_pairs, self.maximum_points_per_observation,
        ) <= 0:
            raise ValueError("lineage merge-audit counts must be positive")
        if self.minimum_bhattacharyya < 0.0:
            raise ValueError("Bhattacharyya gate cannot be negative")
        if not 0.0 <= self.minimum_rgb_contrast <= 1.0:
            raise ValueError("RGB boundary contrast must be in [0, 1]")
        if min(
            self.minimum_depth_jump_m, self.minimum_aabb_gap_m,
            self.minimum_trace_overlap, self.minimum_reconnect_support,
            self.minimum_reconnect_margin,
        ) < 0.0:
            raise ValueError("merge-audit spatial gates cannot be negative")


@dataclass(frozen=True)
class LineageAuditObservation:
    lineage_id: int
    proposed_instance_id: int
    source_group_id: int
    points_world: np.ndarray
    mask: np.ndarray
    component_signature: Mapping[int, float] | None = None


class ReversibleLineageMergeAuditor:
    """Multi-view cannot-link graph over stable OVI superpoint lineages."""

    def __init__(self, config: LineageMergeAuditConfig = LineageMergeAuditConfig()) -> None:
        self.config = config
        self._pairs: Dict[Tuple[int, int], dict] = {}
        # Stable lineage -> opaque audited object.  The allocation is not keyed
        # by OVI's proposed object because that proposal may itself redirect;
        # raw lineage identity is the reversible unit.
        self._children: Dict[int, int] = {}
        self._child_parents: Dict[int, int] = {}
        self._pending_split_events: list[Tuple[int, int]] = []
        self._ordinal = 0
        self.created = 0
        self.activated = 0
        self.rolled_back = 0
        self.overrides = 0
        self.reconnect_activations = 0
        self.reconnect_overrides = 0
        self._reconnect_targets: Dict[Tuple[int, ...], int] = {}
        self.dropped_pairs = 0

    @staticmethod
    def _aabb_gap(left: np.ndarray, right: np.ndarray) -> float:
        left_min, left_max = np.min(left, axis=0), np.max(left, axis=0)
        right_min, right_max = np.min(right, axis=0), np.max(right, axis=0)
        gap = np.maximum(0.0, np.maximum(left_min - right_max, right_min - left_max))
        return float(np.linalg.norm(gap))

    @staticmethod
    def _bounds_gap(
        left_min: np.ndarray,
        left_max: np.ndarray,
        right_min: np.ndarray,
        right_max: np.ndarray,
    ) -> float:
        gap = np.maximum(
            0.0, np.maximum(left_min - right_max, right_min - left_max)
        )
        return float(np.linalg.norm(gap))

    @staticmethod
    def _moments(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        values = np.asarray(points, np.float64).reshape(-1, 3)
        mean = np.mean(values, axis=0)
        centered = values - mean
        covariance = centered.T @ centered / max(len(values) - 1, 1)
        covariance += np.eye(3, dtype=np.float64) * 1.0e-4
        return mean, 0.5 * (covariance + covariance.T)

    @classmethod
    def _bhattacharyya(cls, left: np.ndarray, right: np.ndarray) -> float:
        left_mean, left_covariance = cls._moments(left)
        right_mean, right_covariance = cls._moments(right)
        return cls._bhattacharyya_moments(
            left_mean, left_covariance, right_mean, right_covariance
        )

    @staticmethod
    def _bhattacharyya_moments(
        left_mean: np.ndarray,
        left_covariance: np.ndarray,
        right_mean: np.ndarray,
        right_covariance: np.ndarray,
    ) -> float:
        pooled = 0.5 * (left_covariance + right_covariance)
        delta = left_mean - right_mean
        try:
            first = 0.125 * float(delta @ np.linalg.solve(pooled, delta))
            sign_p, log_p = np.linalg.slogdet(pooled)
            sign_l, log_l = np.linalg.slogdet(left_covariance)
            sign_r, log_r = np.linalg.slogdet(right_covariance)
        except np.linalg.LinAlgError:
            return 0.0
        if min(sign_p, sign_l, sign_r) <= 0:
            return 0.0
        second = 0.5 * (log_p - 0.5 * (log_l + log_r))
        return float(max(0.0, first + second))

    @staticmethod
    def _signature_overlap(
        left: Mapping[int, float] | None,
        right: Mapping[int, float] | None,
    ) -> float:
        left = left or {}; right = right or {}
        keys = set(left).union(right)
        if not keys:
            return 0.0
        intersection = sum(min(float(left.get(key, 0.0)), float(right.get(key, 0.0))) for key in keys)
        union = sum(max(float(left.get(key, 0.0)), float(right.get(key, 0.0))) for key in keys)
        return float(intersection / max(union, 1.0e-12))

    @staticmethod
    def _boundary_measurements(
        left_mask: np.ndarray,
        right_mask: np.ndarray,
        rgb: np.ndarray,
        depth_m: np.ndarray,
    ) -> Tuple[float, float, int]:
        left = np.asarray(left_mask, bool); right = np.asarray(right_mask, bool)
        if left.shape != right.shape or left.shape != np.asarray(depth_m).shape:
            raise ValueError("merge-audit mask/depth shapes differ")
        image = np.asarray(rgb, np.float32)
        if image.ndim != 3 or image.shape[:2] != left.shape:
            raise ValueError("merge-audit RGB/mask shapes differ")
        left_pixels = np.argwhere(left)
        right_pixels = np.argwhere(right)
        if not len(left_pixels) or not len(right_pixels):
            return 0.0, 0.0, 0
        left_min, left_max = left_pixels.min(0), left_pixels.max(0)
        right_min, right_max = right_pixels.min(0), right_pixels.max(0)
        pixel_gap = np.maximum(
            0, np.maximum(left_min - right_max, right_min - left_max) - 1
        )
        if np.any(pixel_gap > 0):
            return 0.0, 0.0, 0
        lower = np.maximum(0, np.minimum(left_min, right_min) - 1)
        upper = np.minimum(
            np.asarray(left.shape), np.maximum(left_max, right_max) + 2
        )
        row_slice = slice(int(lower[0]), int(upper[0]))
        column_slice = slice(int(lower[1]), int(upper[1]))
        left = left[row_slice, column_slice]
        right = right[row_slice, column_slice]
        if float(np.nanmax(image)) > 1.5:
            image = image / 255.0
        image = image[row_slice, column_slice]
        depth = np.asarray(depth_m, np.float32)[row_slice, column_slice]
        color_values = []
        depth_values = []
        count = 0
        # Each undirected 4-neighbour boundary edge is measured exactly once.
        # Explicit offsets avoid the error-prone slice introspection that was
        # previously used here and keep this path vectorized.
        tests = (
            ((left[:-1] & right[1:]) | (right[:-1] & left[1:]), 1, 0),
            ((left[:, :-1] & right[:, 1:]) | (right[:, :-1] & left[:, 1:]), 0, 1),
        )
        for boundary, row_offset, column_offset in tests:
            rows, columns = np.nonzero(boundary)
            if not len(rows):
                continue
            first_rows, first_columns = rows, columns
            second_rows = rows + row_offset
            second_columns = columns + column_offset
            color_values.extend(np.linalg.norm(
                image[first_rows, first_columns] - image[second_rows, second_columns], axis=1
            ).tolist())
            first_depth = depth[first_rows, first_columns]
            second_depth = depth[second_rows, second_columns]
            valid = np.isfinite(first_depth) & np.isfinite(second_depth) & (first_depth > 0) & (second_depth > 0)
            depth_values.extend(np.abs(first_depth[valid] - second_depth[valid]).tolist())
            count += len(rows)
        rgb_contrast = float(np.median(color_values) / np.sqrt(3.0)) if color_values else 0.0
        depth_jump = float(np.median(depth_values)) if depth_values else 0.0
        return rgb_contrast, depth_jump, int(count)

    def observe(
        self,
        frame_id: int,
        observations: Sequence[LineageAuditObservation],
        rgb: np.ndarray,
        depth_m: np.ndarray,
    ) -> None:
        if not self.config.enabled:
            return
        self._ordinal += 1
        by_instance: Dict[int, list[LineageAuditObservation]] = {}
        for observation in observations:
            if observation.lineage_id > 0 and observation.proposed_instance_id > 0:
                by_instance.setdefault(observation.proposed_instance_id, []).append(observation)
        summaries = {}
        for values in by_instance.values():
            for observation in values:
                points = np.asarray(
                    observation.points_world, np.float64
                ).reshape(-1, 3)
                if not len(points):
                    continue
                if len(points) > self.config.maximum_points_per_observation:
                    indices = np.linspace(
                        0, len(points) - 1,
                        self.config.maximum_points_per_observation,
                        dtype=np.int64,
                    )
                    moment_points = points[indices]
                else:
                    moment_points = points
                mean, covariance = self._moments(moment_points)
                summaries[id(observation)] = (
                    len(points), np.min(points, axis=0), np.max(points, axis=0),
                    mean, covariance,
                )
        for values in by_instance.values():
            values = sorted(values, key=lambda item: item.lineage_id)
            for offset, left in enumerate(values):
                for right in values[offset + 1:]:
                    if left.lineage_id == right.lineage_id:
                        continue
                    pair = tuple(sorted((left.lineage_id, right.lineage_id)))
                    trace_overlap = self._signature_overlap(
                        left.component_signature, right.component_signature
                    )
                    shared_gaussian = (
                        trace_overlap >= self.config.minimum_trace_overlap
                    )
                    # Never materialize the O(n^2) set of unrelated pairs.
                    # Once a pair is being audited, loss of shared support is
                    # meaningful co-visible contradictory evidence.
                    if not shared_gaussian and pair not in self._pairs:
                        continue
                    if pair not in self._pairs and len(self._pairs) >= self.config.maximum_pairs:
                        self.dropped_pairs += 1
                        continue
                    state = self._pairs.setdefault(pair, {
                        "positive_views": [], "contradictions": 0,
                        "active": False, "last": self._ordinal,
                        "rgb": 0.0, "depth": 0.0, "separation": 0.0,
                        "trace_overlap": 0.0,
                    })
                    left_summary = summaries.get(id(left))
                    right_summary = summaries.get(id(right))
                    if left_summary is None or right_summary is None:
                        continue
                    if min(left_summary[0], right_summary[0]) < self.config.minimum_points:
                        continue
                    rgb_contrast, depth_jump, boundary_pixels = self._boundary_measurements(
                        left.mask, right.mask, rgb, depth_m
                    )
                    gap = self._bounds_gap(
                        left_summary[1], left_summary[2],
                        right_summary[1], right_summary[2],
                    )
                    separation = self._bhattacharyya_moments(
                        left_summary[3], left_summary[4],
                        right_summary[3], right_summary[4],
                    )
                    distinct_source = (
                        left.source_group_id > 0 and right.source_group_id > 0
                        and left.source_group_id != right.source_group_id
                    )
                    visual_boundary = (
                        boundary_pixels > 0 and (
                            rgb_contrast >= self.config.minimum_rgb_contrast
                            or depth_jump >= self.config.minimum_depth_jump_m
                        )
                    )
                    disconnected = gap >= self.config.minimum_aabb_gap_m
                    # A 2-D/3-D boundary by itself is not enough to revise OVI.
                    # The pair must also compete for at least one occupied
                    # Gaussian in the bounded reverse-responsibility trace.
                    positive = (
                        distinct_source
                        and separation >= self.config.minimum_bhattacharyya
                        and (
                            not self.config.require_explicit_rgb_depth_or_gap
                            or visual_boundary or disconnected
                        )
                        and shared_gaussian
                    )
                    if positive:
                        state["positive_views"].append(self._ordinal)
                        state["positive_views"] = sorted(set(state["positive_views"]))[-self.config.window:]
                        state["contradictions"] = 0
                    else:
                        state["contradictions"] += 1
                    state.update({
                        "last": self._ordinal, "last_frame_id": int(frame_id),
                        "rgb": rgb_contrast,
                        "depth": depth_jump, "separation": separation,
                        "trace_overlap": trace_overlap,
                    })
                    if not state["active"] and len(state["positive_views"]) >= self.config.minimum_confirmations:
                        state["active"] = True; self.activated += 1
                    if state["active"] and state["contradictions"] >= self.config.rollback_contradictions:
                        state["active"] = False; self.rolled_back += 1
        for _, state in sorted(self._pairs.items()):
            state["positive_views"] = [
                view for view in state["positive_views"]
                if self._ordinal - view < self.config.window
            ]
            # Absence is not negative evidence: an object can be occluded for
            # longer than the audit window.  Only co-visible contradiction can
            # roll an active cannot-link back.

    def resolve(
        self,
        label_to_proposed_instance: Mapping[int, int],
        allocate_instance: Callable[[], int],
        lineage_roots: Mapping[int, int] | None = None,
        reconnect_scores: Callable[
            [Tuple[int, ...], int], Mapping[int, float]
        ] | None = None,
    ) -> Dict[int, int]:
        """Resolve current lineage roots into exclusive object partitions.

        ``lineage_roots`` maps every retained historical lineage to its current
        OVI superpoint root.  Audit evidence deliberately remains keyed by the
        historical lineage: applying the mapping only while resolving makes a
        merge reversible when OVI later detaches a root.  This also prevents a
        stale historical child from surviving beside the larger successor
        lineage as a duplicate fragment.

        Graph colours are object partitions, not individual parts.  All
        compatible lineages assigned the same non-zero colour therefore share
        one child identity.  Earlier versions allocated a different child per
        lineage and unintentionally turned an object made of several parts into
        several predicted instances.
        """
        resolved = {int(label): int(instance) for label, instance in label_to_proposed_instance.items()}
        if not self.config.enabled:
            return dict(sorted(resolved.items()))
        roots = {
            int(label): int(root)
            for label, root in (lineage_roots or {}).items()
            if int(label) > 0 and int(root) > 0
        }

        def root(label: int) -> int:
            return int(roots.get(int(label), int(label)))

        by_instance: Dict[int, list[int]] = {}
        for label, instance in resolved.items():
            by_instance.setdefault(instance, []).append(label)
        active = set()
        for pair, state in sorted(self._pairs.items()):
            if not state["active"]:
                continue
            mapped = tuple(sorted((root(pair[0]), root(pair[1]))))
            if mapped[0] != mapped[1]:
                active.add(mapped)
        aliases_by_root: Dict[int, set[int]] = {}
        for label, mapped_root in roots.items():
            aliases_by_root.setdefault(mapped_root, set()).add(label)
        for proposed, labels in sorted(by_instance.items()):
            labels = sorted(labels)
            colors: Dict[int, int] = {}
            for label in labels:
                forbidden = {
                    colors[other] for other in colors
                    if tuple(sorted((label, other))) in active
                }
                color = 0
                while color in forbidden:
                    color += 1
                colors[label] = color
            groups: Dict[int, list[int]] = {}
            for label, color in colors.items():
                if color > 0:
                    groups.setdefault(color, []).append(label)
            used_children = set()
            for color, group in sorted(groups.items()):
                del color  # colour value has no identity outside this resolve
                group = sorted(group)
                members = set(group)
                for label in group:
                    members.update(aliases_by_root.get(int(label), set()))
                reconnect_target = 0
                if (
                    reconnect_scores is not None
                    and self.config.minimum_reconnect_support > 0.0
                ):
                    candidate_scores = {
                        int(instance): float(score)
                        for instance, score in reconnect_scores(
                            tuple(sorted(members)), int(proposed)
                        ).items()
                        if int(instance) > 0
                        and int(instance) != int(proposed)
                        and np.isfinite(score)
                    }
                    # A candidate object involved in another active cannot-link
                    # with this partition is never a legal reconnect target.
                    candidate_labels: Dict[int, list[int]] = {}
                    for label, instance in resolved.items():
                        candidate_labels.setdefault(int(instance), []).append(
                            int(label)
                        )
                    for instance in list(candidate_scores):
                        if any(
                            tuple(sorted((left, right))) in active
                            for left in group
                            for right in candidate_labels.get(instance, ())
                        ):
                            candidate_scores.pop(instance, None)
                    ranked = sorted(
                        candidate_scores.items(),
                        key=lambda item: (-item[1], item[0]),
                    )
                    if ranked:
                        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
                        if (
                            ranked[0][1]
                            >= self.config.minimum_reconnect_support
                            and ranked[0][1] - runner_up
                            >= self.config.minimum_reconnect_margin
                        ):
                            reconnect_target = int(ranked[0][0])
                if reconnect_target > 0:
                    key = tuple(sorted(members))
                    if self._reconnect_targets.get(key) != reconnect_target:
                        self._reconnect_targets[key] = reconnect_target
                        self.reconnect_activations += 1
                    for label in group:
                        resolved[int(label)] = reconnect_target
                        self.overrides += 1
                        self.reconnect_overrides += 1
                    continue
                candidates = sorted({
                    self._children[member]
                    for member in members
                    if member in self._children
                    and self._children[member] not in used_children
                })
                if candidates:
                    child = int(candidates[0])
                else:
                    if len(set(self._children.values())) >= self.config.maximum_children:
                        continue
                    child = int(allocate_instance())
                    self._pending_split_events.append((int(proposed), child))
                    self.created += 1
                used_children.add(child)
                for member in sorted(members):
                    self._children[int(member)] = child
                    self._child_parents[int(member)] = int(proposed)
                for label in group:
                    resolved[int(label)] = child
                    self.overrides += 1
        return dict(sorted(resolved.items()))

    def drain_split_events(self) -> Tuple[Tuple[int, int], ...]:
        """Return newly allocated parent->child object-state seed events."""
        events = tuple(self._pending_split_events)
        self._pending_split_events.clear()
        return events

    def statistics(self) -> Dict[str, int]:
        return {
            "pairs": len(self._pairs),
            "active_pairs": sum(bool(state["active"]) for state in self._pairs.values()),
            "children": len(set(self._children.values())),
            "created": self.created,
            "activated": self.activated,
            "rolled_back": self.rolled_back,
            "overrides": self.overrides,
            "reconnect_activations": self.reconnect_activations,
            "reconnect_overrides": self.reconnect_overrides,
            "dropped_pairs": self.dropped_pairs,
            "split_events_emitted": self.created,
        }

    def audit_records(self) -> Tuple[dict, ...]:
        return tuple(
            {"lineages": list(pair), **{
                key: (list(value) if isinstance(value, list) else value)
                for key, value in state.items()
            }}
            for pair, state in sorted(self._pairs.items())
        )

    def reconnect_records(self) -> Tuple[dict, ...]:
        """Return deterministic identity-only reconnect decisions."""
        return tuple(
            {"lineages": list(lineages), "target_instance": int(target)}
            for lineages, target in sorted(self._reconnect_targets.items())
        )
