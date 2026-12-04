"""Reversible spatial support for category-agnostic outdoor instance tracks.

This module deliberately stores neither semantic labels nor language features.
It supplements the component-level identity graph with bounded samples of the
actual 3-D proposal support, allowing two committed identities that share one
large native Gaussian to remain spatially distinguishable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ComponentEntitySpatialEvidence:
    """One frame's real 3-D proposal support for a component/entity pair."""

    component_id: int
    entity_id: int
    points_world: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points_world)
        if self.component_id <= 0 or self.entity_id <= 0:
            raise ValueError("component and entity IDs must be positive")
        if points.ndim != 2 or points.shape[1:] != (3,) or not len(points):
            raise ValueError("spatial evidence must contain 3-D points")
        if not np.all(np.isfinite(points)):
            raise ValueError("spatial evidence points must be finite")


@dataclass(frozen=True)
class InstanceSpatialModeConfig:
    support_radius_m: float = 0.75
    coreset_voxel_m: float = 0.20
    maximum_points_per_mode: int = 128
    maximum_entities_per_component: int = 4
    minimum_committed_views: int = 2
    rollback_horizon_frames: int = 5
    evidence_gate_enabled: bool = False

    def __post_init__(self) -> None:
        if self.support_radius_m <= 0.0 or self.coreset_voxel_m <= 0.0:
            raise ValueError("spatial scales must be positive")
        if self.maximum_points_per_mode <= 0:
            raise ValueError("mode point budget must be positive")
        if self.maximum_entities_per_component <= 1:
            raise ValueError("at least two entities per component are required")
        if self.minimum_committed_views <= 0:
            raise ValueError("minimum committed views must be positive")
        if self.rollback_horizon_frames <= 0:
            raise ValueError("rollback horizon must be positive")


@dataclass
class _Mode:
    points: np.ndarray
    count: int
    sum_xyz: np.ndarray
    views: set[int]

    def copy(self) -> "_Mode":
        return _Mode(
            self.points.copy(), int(self.count), self.sum_xyz.copy(), set(self.views)
        )


def _coreset(points: np.ndarray, voxel_m: float, maximum_points: int) -> np.ndarray:
    points = np.asarray(points, np.float64).reshape(-1, 3)
    keys = np.floor(points / voxel_m).astype(np.int64)
    order = np.lexsort((np.arange(len(points)), keys[:, 2], keys[:, 1], keys[:, 0]))
    keys, points = keys[order], points[order]
    starts = np.r_[
        0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)), len(keys)
    ]
    counts = np.diff(starts).astype(np.float64)
    output = np.add.reduceat(points, starts[:-1], axis=0) / counts[:, None]
    if len(output) > maximum_points:
        selected = np.linspace(0, len(output) - 1, maximum_points, dtype=np.int64)
        output = output[selected]
    return output


class ReversibleInstanceSpatialModes:
    """Online bounded spatial modes keyed by occupied component and track.

    Frame updates are journaled exactly. Native lineage is a commit barrier,
    matching :class:`OnlineEllipsoidInstanceGraph`: fuse migrates support and
    remove deletes it, while free component IDs can never enter via the required
    occupied allow-list.
    """

    def __init__(self, config: InstanceSpatialModeConfig = InstanceSpatialModeConfig()):
        self.config = config
        self._modes: dict[tuple[int, int], _Mode] = {}
        self._entities_by_component: dict[int, set[int]] = {}
        self._journal: dict[int, dict[int, dict[int, _Mode]]] = {}
        self.updates = 0
        self.rollbacks = 0
        self.lineage_migrations = 0
        self.lineage_removals = 0
        self.lineage_commit_barriers = 0

    def _component_snapshot(self, component_id: int) -> dict[int, _Mode]:
        return {
            entity: self._modes[(component_id, entity)].copy()
            for entity in sorted(self._entities_by_component.get(component_id, ()))
        }

    def _set_mode(self, component: int, entity: int, mode: _Mode) -> None:
        self._modes[(component, entity)] = mode
        self._entities_by_component.setdefault(component, set()).add(entity)

    def _pop_mode(self, component: int, entity: int) -> Optional[_Mode]:
        mode = self._modes.pop((component, entity), None)
        if mode is not None:
            entities = self._entities_by_component[component]
            entities.discard(entity)
            if not entities:
                self._entities_by_component.pop(component)
        return mode

    def _clear_component(self, component: int) -> None:
        for entity in tuple(self._entities_by_component.get(component, ())):
            self._modes.pop((component, entity), None)
        self._entities_by_component.pop(component, None)

    def update(
        self,
        frame_index: int,
        observations: Sequence[ComponentEntitySpatialEvidence],
        *,
        occupied_component_ids: Sequence[int],
    ) -> None:
        frame_index = int(frame_index)
        if frame_index in self._journal:
            raise ValueError("frame evidence already exists; rollback before replay")
        occupied = {int(value) for value in occupied_component_ids if int(value) > 0}
        normalized = sorted(
            observations, key=lambda item: (item.component_id, item.entity_id)
        )
        touched = sorted(
            {item.component_id for item in normalized if item.component_id in occupied}
        )
        self._journal[frame_index] = {
            component: self._component_snapshot(component) for component in touched
        }
        for item in normalized:
            component, entity = int(item.component_id), int(item.entity_id)
            if component not in occupied:
                continue
            points = np.asarray(item.points_world, np.float64).reshape(-1, 3)
            key = (component, entity)
            previous = self._modes.get(key)
            merged_points = points if previous is None else np.vstack((previous.points, points))
            count = len(points) + (0 if previous is None else previous.count)
            sum_xyz = np.sum(points, axis=0) + (
                np.zeros(3, np.float64) if previous is None else previous.sum_xyz
            )
            views = {frame_index} if previous is None else set(previous.views) | {frame_index}
            self._set_mode(component, entity, _Mode(
                _coreset(
                    merged_points,
                    self.config.coreset_voxel_m,
                    self.config.maximum_points_per_mode,
                ),
                count,
                sum_xyz,
                views,
            ))
        self._prune(touched)
        while len(self._journal) > self.config.rollback_horizon_frames:
            self._journal.pop(min(self._journal))
        self.updates += 1

    def _prune(self, component_ids: Sequence[int]) -> None:
        for component in sorted(set(int(value) for value in component_ids)):
            entities = self._entities_by_component.get(component, ())
            ordered = sorted(
                entities,
                key=lambda entity: (-self._modes[(component, entity)].count, entity),
            )
            for entity in ordered[self.config.maximum_entities_per_component :]:
                self._pop_mode(component, entity)

    def rollback(self, frame_index: int) -> None:
        frame_index = int(frame_index)
        if frame_index not in self._journal:
            raise KeyError(frame_index)
        if frame_index != max(self._journal):
            raise ValueError("spatial mode rollback must follow reverse frame order")
        snapshot = self._journal.pop(frame_index)
        for component, modes in snapshot.items():
            self._clear_component(component)
            for entity, mode in modes.items():
                self._set_mode(component, entity, mode.copy())
        self.rollbacks += 1

    def migrate_lineage_events(self, events: Sequence[tuple]) -> None:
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
            sources = sorted({int(value) for value in source_component_ids if int(value) > 0})
            if operation in (2, "remove", "Remove"):
                for source in sources:
                    self._clear_component(source)
                    self.lineage_removals += 1
                continue
            if operation not in (1, "fuse", "Fuse"):
                raise ValueError(f"unsupported lineage operation: {operation}")
            result = int(result_component_id)
            if result <= 0:
                raise ValueError("fused lineage requires a positive result ID")
            touched.add(result)
            for source in sources:
                if source == result:
                    continue
                entities = sorted(self._entities_by_component.get(source, ()))
                for entity in entities:
                    source_mode = self._pop_mode(source, entity)
                    assert source_mode is not None
                    target = self._modes.get((result, entity))
                    points = source_mode.points if target is None else np.vstack(
                        (target.points, source_mode.points)
                    )
                    self._set_mode(result, entity, _Mode(
                        _coreset(points, self.config.coreset_voxel_m,
                                 self.config.maximum_points_per_mode),
                        source_mode.count + (0 if target is None else target.count),
                        source_mode.sum_xyz + (
                            np.zeros(3, np.float64) if target is None else target.sum_xyz
                        ),
                        set(source_mode.views) | (set() if target is None else target.views),
                    ))
                self.lineage_migrations += 1
        self._prune(touched)

    def entity_ids(self) -> tuple[int, ...]:
        return tuple(sorted({entity for _, entity in self._modes}))

    def save(self, path: Path) -> dict[str, int | str]:
        """Serialize all state needed by final spatial decode deterministically.

        The bounded rollback journal is transient integration state; final
        decoding depends only on modes, their accumulated moments, and views,
        all of which are stored here.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._modes)
        point_offsets = [0]
        view_offsets = [0]
        points = []
        views = []
        for key in keys:
            mode = self._modes[key]
            points.append(np.asarray(mode.points, np.float64))
            views.extend(sorted(mode.views))
            point_offsets.append(point_offsets[-1] + len(mode.points))
            view_offsets.append(view_offsets[-1] + len(mode.views))
        payload = {
            "schema_version": np.asarray([1], np.uint32),
            "component_ids": np.asarray([key[0] for key in keys], np.uint64),
            "entity_ids": np.asarray([key[1] for key in keys], np.int64),
            "counts": np.asarray([self._modes[key].count for key in keys], np.uint64),
            "sum_xyz": np.asarray(
                [self._modes[key].sum_xyz for key in keys], np.float64
            ).reshape(-1, 3),
            "point_offsets": np.asarray(point_offsets, np.uint64),
            "points_world": (
                np.vstack(points) if points else np.empty((0, 3), np.float64)
            ),
            "view_offsets": np.asarray(view_offsets, np.uint64),
            "view_ids": np.asarray(views, np.int64),
            "updates": np.asarray([self.updates], np.uint64),
            "rollbacks": np.asarray([self.rollbacks], np.uint64),
            "lineage_migrations": np.asarray([self.lineage_migrations], np.uint64),
            "lineage_removals": np.asarray([self.lineage_removals], np.uint64),
            "lineage_commit_barriers": np.asarray(
                [self.lineage_commit_barriers], np.uint64
            ),
        }
        np.savez_compressed(path, **payload)
        return {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "modes": len(keys),
            "stored_points": int(point_offsets[-1]),
            "rollback_journal_serialized": "no; bounded transient integration state",
        }

    @classmethod
    def load(
        cls,
        path: Path,
        config: InstanceSpatialModeConfig = InstanceSpatialModeConfig(),
    ) -> "ReversibleInstanceSpatialModes":
        result = cls(config)
        with np.load(Path(path), allow_pickle=False) as payload:
            if int(payload["schema_version"][0]) != 1:
                raise ValueError("unsupported spatial mode schema")
            components = payload["component_ids"]
            entities = payload["entity_ids"]
            counts = payload["counts"]
            sums = payload["sum_xyz"]
            point_offsets = payload["point_offsets"]
            points = payload["points_world"]
            view_offsets = payload["view_offsets"]
            views = payload["view_ids"]
            for index, (component, entity) in enumerate(zip(components, entities)):
                result._set_mode(int(component), int(entity), _Mode(
                    np.asarray(
                        points[point_offsets[index] : point_offsets[index + 1]],
                        np.float64,
                    ).copy(),
                    int(counts[index]),
                    np.asarray(sums[index], np.float64).copy(),
                    set(
                        int(value)
                        for value in views[
                            view_offsets[index] : view_offsets[index + 1]
                        ]
                    ),
                ))
            for name in (
                "updates", "rollbacks", "lineage_migrations",
                "lineage_removals", "lineage_commit_barriers",
            ):
                setattr(result, name, int(payload[name][0]))
        return result

    def partition(
        self,
        xyz: np.ndarray,
        baseline_instance_ids: np.ndarray,
        component_ids: np.ndarray,
        committed_support_rows: Sequence[tuple[int, int, float]],
        *,
        return_diagnostics: bool = False,
    ):
        """Split cores only where multiple modes have nearby real support."""

        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        baseline = np.asarray(baseline_instance_ids, np.int64).reshape(-1)
        components = np.asarray(component_ids, np.uint64).reshape(-1)
        if not (len(xyz) == len(baseline) == len(components)):
            raise ValueError("surface arrays must align")
        output = baseline.copy()
        allowed = {
            (int(component), int(entity))
            for component, entity, weight in committed_support_rows
            if int(component) > 0 and int(entity) > 0 and float(weight) > 0.0
        }
        next_id = int(np.max(baseline, initial=0)) + 1
        split_cores = 0
        supported_points = 0
        rejected_joint_views = 0
        rejected_support_gap = 0
        for core in sorted(int(value) for value in np.unique(baseline) if value > 0):
            indices = np.flatnonzero(baseline == core)
            assignments = np.zeros(len(indices), np.int64)
            distances = np.full(len(indices), np.inf, np.float64)
            for component in sorted(int(value) for value in np.unique(components[indices]) if value > 0):
                local = np.flatnonzero(components[indices] == component)
                candidates = sorted(
                    entity for candidate, entity in allowed
                    if candidate == component
                    and (candidate, entity) in self._modes
                    and len(self._modes[(candidate, entity)].views)
                    >= self.config.minimum_committed_views
                )
                if len(candidates) < 2:
                    continue
                if self.config.evidence_gate_enabled:
                    all_pairs_compatible = True
                    for first_index, first in enumerate(candidates):
                        first_mode = self._modes[(component, first)]
                        for second in candidates[first_index + 1 :]:
                            second_mode = self._modes[(component, second)]
                            if (
                                len(first_mode.views & second_mode.views)
                                < self.config.minimum_committed_views
                            ):
                                rejected_joint_views += 1
                                all_pairs_compatible = False
                                continue
                            # Two identities must have a real empty spatial gap,
                            # not merely different nearest-centre ownership of
                            # overlapping proposal support.
                            minimum_gap = float(
                                np.min(
                                    cKDTree(first_mode.points).query(
                                        second_mode.points, k=1
                                    )[0]
                                )
                            )
                            if minimum_gap <= 2.0 * self.config.coreset_voxel_m:
                                rejected_support_gap += 1
                                all_pairs_compatible = False
                                continue
                    # Fail closed for top-K<=4: a union of individually valid
                    # pairs is not transitive (A-B and A-C do not establish
                    # B-C). Publishing all three would reintroduce overlapping
                    # fragments, so every candidate pair must be compatible.
                    if not all_pairs_compatible:
                        continue
                points = xyz[indices[local]]
                for entity in candidates:
                    distance = cKDTree(self._modes[(component, entity)].points).query(
                        points, k=1
                    )[0]
                    better = (distance < distances[local]) | (
                        (distance == distances[local])
                        & ((assignments[local] == 0) | (entity < assignments[local]))
                    )
                    eligible = better & (distance <= self.config.support_radius_m)
                    assignments[local[eligible]] = entity
                    distances[local[eligible]] = distance[eligible]
            entities = sorted(int(value) for value in np.unique(assignments) if value > 0)
            if len(entities) < 2:
                continue
            split_cores += 1
            baseline_entity = None
            if self.config.evidence_gate_enabled:
                # Keep the strongest local mode on the stable geometry ID. A
                # k-way split therefore creates at most k-1 new IDs and leaves
                # unsupported surface support attached to its original core.
                baseline_entity = min(
                    entities,
                    key=lambda entity: (
                        -int(np.count_nonzero(assignments == entity)), entity
                    ),
                )
            for entity in entities:
                selected = indices[assignments == entity]
                supported_points += len(selected)
                if entity == baseline_entity:
                    continue
                output[selected] = next_id
                next_id += 1
        diagnostics = {
            "enabled": True,
            "input_instances": int(np.unique(baseline[baseline > 0]).size),
            "output_instances": int(np.unique(output[output > 0]).size),
            "split_cores": split_cores,
            "supported_points": supported_points,
            "modes": len(self._modes),
            "evidence_gate_enabled": self.config.evidence_gate_enabled,
            "gate_minimum_joint_views": self.config.minimum_committed_views,
            "gate_minimum_support_gap_m": 2.0 * self.config.coreset_voxel_m,
            "gate_rejected_joint_view_pairs": rejected_joint_views,
            "gate_rejected_support_gap_pairs": rejected_support_gap,
        }
        return (output, diagnostics) if return_diagnostics else output

    def statistics(self) -> dict[str, int]:
        journal_modes = sum(
            len(modes)
            for snapshot in self._journal.values()
            for modes in snapshot.values()
        )
        persistent_bytes = sum(
            mode.points.nbytes + mode.sum_xyz.nbytes
            + 8 * (3 + len(mode.views))
            for mode in self._modes.values()
        )
        journal_bytes = sum(
            mode.points.nbytes + mode.sum_xyz.nbytes
            + 8 * (3 + len(mode.views))
            for snapshot in self._journal.values()
            for modes in snapshot.values()
            for mode in modes.values()
        )
        return {
            "updates": self.updates,
            "rollbacks": self.rollbacks,
            "lineage_migrations": self.lineage_migrations,
            "lineage_removals": self.lineage_removals,
            "lineage_commit_barriers": self.lineage_commit_barriers,
            "modes": len(self._modes),
            "components": len(self._entities_by_component),
            "entities": len(self.entity_ids()),
            "stored_points": sum(len(mode.points) for mode in self._modes.values()),
            "rollback_horizon_frames": self.config.rollback_horizon_frames,
            "journal_frames": len(self._journal),
            "journal_modes": journal_modes,
            "persistent_payload_lower_bound_bytes": persistent_bytes,
            "journal_payload_lower_bound_bytes": journal_bytes,
            "accounted_payload_lower_bound_bytes": persistent_bytes + journal_bytes,
        }
