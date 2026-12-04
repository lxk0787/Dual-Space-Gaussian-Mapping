"""Identity-conditioned online GMM support for the OVI representation control.

The bank stores a deterministic, spatially deduplicated surface coreset per
stable OVI superpoint lineage.  At decode time lineages are resolved to the
current OVI object identities and every object is fitted independently.  A
Gaussian can therefore never fuse observations from two current objects.

This layer stores only low-dimensional geometry and integer identity.  It has
no free-space or semantic API; free-space remains exclusively in native GMMap
and language embeddings remain in the object table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Mapping, Optional, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from gmmapro.evaluation.gmm_compression import (
    MODEL_RECORD_DTYPE,
    GaussianModel,
    allocate_component_budget,
    allocations_for_budgets,
    fit_per_instance_hierarchies,
    model_for_budget,
    save_model,
)
from gmmapro.core.instance_decode import decode_model
from gmmapro.representation.incremental_instance_gmm import (
    IncrementalObjectMixture,
    WeightedSurfaceCell,
)


@dataclass(frozen=True)
class LineageGMMConfig:
    enabled: bool = False
    coreset_voxel_m: float = 0.01
    incremental_model_voxel_m: float = 0.0
    component_budget: int = 2048
    covariance_floor_m: float = 0.01
    support_sigma: float = 3.0
    minimum_points_per_component: int = 8
    split_refinement_steps: int = 3
    size_exponent: float = 0.5
    candidate_components: int = 2048
    chunk_size: int = 2048
    workers: int = -1
    device: str = "cpu"
    deduplicate_resolved_cells: bool = False
    weighted_cells: bool = False
    effective_view_cap: int = 8
    incremental: bool = False
    budget_rebalance_interval: int = 10
    budget_maintenance_operations: int = 16
    # Optional causal deadline, measured in published selected frames, for
    # reaching the currently feasible component allocation.  Zero preserves
    # the legacy fixed-work scheduler.  This is a scheduling constraint, not
    # an additional representation budget.
    budget_fill_updates: int = 0
    conflict_consensus_ratio: float = 0.0
    # A model cell contested by several current object identities represents
    # one unit of surface, not one unit per claimant.  When enabled, retain a
    # sparse Dirichlet-style posterior over the contenders and divide the
    # cell's mixture mass accordingly.  This is low-dimensional identity
    # evidence only; it never stores appearance/language features.
    conflict_fractional_responsibility: bool = False
    conflict_responsibility_power: float = 1.0
    conflict_minimum_probability: float = 0.0
    # ``object_mixture`` preserves the representation-oracle decoder.
    # ``responsibility_confidence`` publishes each component's mean
    # p(instance|observations).  ``occupancy_support`` retains the historical
    # per-instance log-sum-exp; ``max_occupancy_support`` implements a strictly
    # component-local comparison that is invariant to duplicate modes.
    component_weight_mode: str = "object_mixture"
    decode_score_mode: str = "mahalanobis_support"
    minimum_cell_views: int = 1
    minimum_cell_views_conflicts_only: bool = False
    retain_raw_cells: bool = True
    # CropFormer contributes only a sparse negative topology coreset.  Native
    # GMMap still integrates the complete RGB-D frame, while instance-local
    # mixtures reject shortcuts through persistent positive-positive mask
    # boundaries.  This lets a union of Gaussians represent holes/non-convex
    # support without assigning semantics to free Gaussians.
    boundary_topology: bool = False
    boundary_voxel_m: float = 0.04
    boundary_radius_m: float = 0.06
    boundary_minimum_views: int = 2
    boundary_window_frames: int = 10
    boundary_oriented_planes: bool = False
    boundary_orientation_consistency: float = 0.70
    boundary_plane_side_epsilon_m: float = 0.01
    boundary_crossing_penalty: float = 0.0
    boundary_oriented_splits: bool = False
    boundary_soft_assignments: bool = True
    shape_merge_weight: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.shape_merge_weight) or self.shape_merge_weight < 0.0:
            raise ValueError("shape merge weight must be finite and nonnegative")
        if self.shape_merge_weight and not self.incremental:
            raise ValueError("shape merge requires the incremental object mixture")
        if self.coreset_voxel_m <= 0.0:
            raise ValueError("lineage GMM coreset voxel must be positive")
        model_voxel = (
            self.incremental_model_voxel_m
            if self.incremental_model_voxel_m > 0.0
            else self.coreset_voxel_m
        )
        ratio = model_voxel / self.coreset_voxel_m
        if ratio < 1.0 or not np.isclose(ratio, round(ratio)):
            raise ValueError(
                "incremental model voxel must be an integer multiple of coreset voxel"
            )
        if self.component_budget <= 0:
            raise ValueError("lineage GMM component budget must be positive")
        if self.covariance_floor_m <= 0.0 or self.support_sigma <= 0.0:
            raise ValueError("invalid lineage GMM covariance/support")
        if self.minimum_points_per_component < 2:
            raise ValueError("lineage GMM minimum points must be at least two")
        if self.split_refinement_steps < 0:
            raise ValueError("lineage GMM refinement steps cannot be negative")
        if not 0.0 <= self.size_exponent <= 1.0:
            raise ValueError("lineage GMM size exponent must be in [0, 1]")
        if self.candidate_components <= 0 or self.chunk_size <= 0:
            raise ValueError("invalid lineage GMM decode configuration")
        if self.effective_view_cap <= 0:
            raise ValueError("lineage GMM effective view cap must be positive")
        if self.budget_rebalance_interval <= 0:
            raise ValueError("lineage GMM rebalance interval must be positive")
        if self.budget_maintenance_operations <= 0:
            raise ValueError("lineage GMM maintenance operations must be positive")
        if self.budget_fill_updates < 0:
            raise ValueError("lineage GMM budget fill updates cannot be negative")
        if not 0.0 <= self.conflict_consensus_ratio <= 1.0:
            raise ValueError("lineage GMM conflict consensus must be in [0, 1]")
        if self.conflict_responsibility_power <= 0.0:
            raise ValueError("lineage GMM conflict responsibility power must be positive")
        if not 0.0 <= self.conflict_minimum_probability < 1.0:
            raise ValueError(
                "lineage GMM conflict minimum probability must be in [0, 1)"
            )
        if self.component_weight_mode not in {
            "object_mixture", "responsibility_confidence"
        }:
            raise ValueError("invalid lineage GMM component weight mode")
        if self.decode_score_mode not in {
            "normalized_likelihood", "occupancy_support", "max_occupancy_support",
            "mahalanobis_support", "max_mahalanobis_support", "unified_responsibility",
        }:
            raise ValueError("invalid lineage GMM decode score mode")
        if (
            self.component_weight_mode == "responsibility_confidence"
            and self.decode_score_mode not in {
                "occupancy_support", "max_occupancy_support", "unified_responsibility"
            }
        ):
            raise ValueError(
                "responsibility confidence requires occupancy-support decoding"
            )
        if self.decode_score_mode == 'unified_responsibility' and self.component_weight_mode != 'responsibility_confidence':
            raise ValueError('unified readout requires categorical responsibility weights')
        if self.minimum_cell_views <= 0:
            raise ValueError("lineage GMM minimum cell views must be positive")
        if not self.retain_raw_cells and not self.incremental:
            raise ValueError("raw lineage cells are required for batch fitting")
        if self.boundary_voxel_m <= 0.0 or self.boundary_radius_m < 0.0:
            raise ValueError("invalid lineage GMM boundary topology scale")
        if self.boundary_minimum_views <= 0 or self.boundary_window_frames <= 0:
            raise ValueError("invalid lineage GMM boundary topology lifetime")
        if not 0.0 <= self.boundary_orientation_consistency <= 1.0:
            raise ValueError("boundary orientation consistency must be in [0, 1]")
        if (
            self.boundary_plane_side_epsilon_m < 0.0
            or self.boundary_crossing_penalty < 0.0
        ):
            raise ValueError("invalid oriented boundary plane configuration")
        if self.boundary_oriented_planes and not self.boundary_topology:
            raise ValueError("oriented boundary planes require boundary topology")
        if self.boundary_oriented_splits and not self.boundary_oriented_planes:
            raise ValueError("oriented boundary splits require oriented planes")
        if self.boundary_topology and not self.incremental:
            raise ValueError("boundary topology requires incremental lineage GMM")


class LineageGaussianBank:
    """Causal lineage coreset with independently fitted per-object GMMs."""

    def __init__(self, config: LineageGMMConfig = LineageGMMConfig()) -> None:
        self.config = config
        from gmmapro.core.readout_cache import RevisionedReadout
        self._shared_readout = RevisionedReadout()
        # (lineage, ix, iy, iz) -> [sum_x, sum_y, sum_z, count].  The sum keeps
        # ingestion independent of point ordering while one centroid per cell
        # avoids repeatedly observed views dominating the final surface model.
        self._cells: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        # Parallel sufficient statistics keep the v1 fixed-width arrays
        # backward compatible while enabling weighted, reversible online
        # moments.  Upper order is xx,xy,xz,yy,yz,zz.
        self._cell_outer: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        self._cell_views: Dict[Tuple[int, int, int, int], int] = {}
        self._cell_last_view: Dict[Tuple[int, int, int, int], int] = {}
        # Derived, coarser cells drive the incremental mixture.  Keeping them
        # lineage-local preserves reversible identity while avoiding a Python
        # update for every raw 1 cm cell visible in every frame.
        self._model_cells: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        self._model_outer: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        self._model_views: Dict[Tuple[int, int, int, int], int] = {}
        self._model_last_view: Dict[Tuple[int, int, int, int], int] = {}
        self._lineage_coordinates: Dict[int, Set[Tuple[int, int, int]]] = {}
        self._coordinate_lineages: Dict[Tuple[int, int, int], Set[int]] = {}
        self._dirty_coordinates: Set[Tuple[int, int, int]] = set()
        self._resolver: Dict[int, int] = {}
        # A frozen final-surface control must use the exact source vertices
        # used by the representation oracle.  Causal observations still use
        # the compact lineage coreset above.  This transient/resume state is
        # never part of the fixed-width compact GMM model.
        self._resolved_surface_points: Optional[np.ndarray] = None
        self._resolved_surface_labels: Optional[np.ndarray] = None
        self._model: Optional[GaussianModel] = None
        self._model_revision = -1
        self._revision = 0
        self._fit_count = 0
        self._decode_count = 0
        self._observed_points = 0
        self._resolver_updates = 0
        self._resolver_reassignments = 0
        self._final_surface_compactions = 0
        self._last_decode_diagnostics: Dict[str, object] = {}
        self._incremental_objects: Dict[int, IncrementalObjectMixture] = {}
        self._resolved_cell_state: Dict[
            Tuple[int, int, int, int], WeightedSurfaceCell
        ] = {}
        self._resolved_objects_by_coordinate: Dict[
            Tuple[int, int, int], Set[int]
        ] = {}
        self._incremental_frame = 0
        self._incremental_updates = 0
        self._incremental_publishes = 0
        self._incremental_rebalances = 0
        self._incremental_maintenance_operations = 0
        self._incremental_budget_catchup_operations = 0
        self._incremental_budget_target_deficit = 0
        self._incremental_full_rebuilds = 0
        self._incremental_cells_touched = 0
        self._incremental_update_us = 0
        self._incremental_max_update_us = 0
        self._incremental_conflict_coordinates = 0
        self._incremental_conflict_suppressions = 0
        self._incremental_conflict_view_suppressions = 0
        self._incremental_fractional_conflict_cells = 0
        self._incremental_fractional_assignments = 0
        self._incremental_fractional_mass = 0.0
        self._last_allocation: Dict[int, int] = {}
        # Quantized world-space CropFormer boundary cells retain only recent,
        # distinct selected-frame IDs.  Expiration makes a transient 2-D edge
        # reversible instead of permanently cutting the object surface.
        self._boundary_observations: Dict[
            Tuple[int, int, int], list[int]
        ] = {}
        # Per-view sign-invariant normal projectors.  A 2-D entity seam has no
        # canonical left/right direction, so storing n*n^T lets independent
        # views vote for one local cut-plane normal without an arbitrary sign.
        self._boundary_view_projectors: Dict[
            Tuple[Tuple[int, int, int], int], np.ndarray
        ] = {}
        self._active_boundary_points = np.empty((0, 3), np.float64)
        self._active_boundary_normals = np.empty((0, 3), np.float64)
        self._active_boundary_strengths = np.empty(0, np.float64)
        self._active_boundary_tree: Optional[cKDTree] = None
        self._boundary_observed_points = 0
        self._boundary_active_peak = 0
        self._boundary_expirations = 0

    @staticmethod
    def _projector_upper(normals: np.ndarray) -> np.ndarray:
        normals = np.asarray(normals, np.float64).reshape(-1, 3)
        return np.column_stack((
            normals[:, 0] * normals[:, 0],
            normals[:, 0] * normals[:, 1],
            normals[:, 0] * normals[:, 2],
            normals[:, 1] * normals[:, 1],
            normals[:, 1] * normals[:, 2],
            normals[:, 2] * normals[:, 2],
        ))

    def _refresh_active_boundaries(self) -> None:
        points = []
        normals = []
        strengths = []
        for key, views in sorted(self._boundary_observations.items()):
            if len(views) < int(self.config.boundary_minimum_views):
                continue
            if self.config.boundary_oriented_planes:
                projectors = [
                    self._boundary_view_projectors.get((key, int(view)))
                    for view in views
                ]
                projectors = [value for value in projectors if value is not None]
                if len(projectors) < int(self.config.boundary_minimum_views):
                    continue
                matrix = self._upper_to_matrix(np.add.reduce(projectors))
                values, vectors = np.linalg.eigh(matrix)
                maximum = int(np.argmax(values))
                trace = max(float(np.trace(matrix)), 1.0e-12)
                # A sum of normal projectors is PSD, so lambda_max/trace is
                # mathematically in [0, 1].  Eigh roundoff for a rank-one
                # non-axis-aligned projector can otherwise produce 1+ulp and
                # fail the downstream barrier-confidence validator.
                consistency = min(1.0, max(0.0, float(values[maximum] / trace)))
                if consistency < self.config.boundary_orientation_consistency:
                    continue
                normal = vectors[:, maximum]
                dominant = int(np.argmax(np.abs(normal)))
                if normal[dominant] < 0.0:
                    normal = -normal
                normals.append(normal)
                strengths.append(consistency)
            points.append(
                (np.asarray(key, np.float64) + 0.5)
                * float(self.config.boundary_voxel_m)
            )
        self._active_boundary_points = (
            np.asarray(points, np.float64).reshape(-1, 3)
            if points else np.empty((0, 3), np.float64)
        )
        self._active_boundary_normals = (
            np.asarray(normals, np.float64).reshape(-1, 3)
            if self.config.boundary_oriented_planes and normals
            else np.empty((0, 3), np.float64)
        )
        self._active_boundary_strengths = (
            np.asarray(strengths, np.float64)
            if self.config.boundary_oriented_planes and strengths
            else np.empty(0, np.float64)
        )
        self._active_boundary_tree = (
            cKDTree(self._active_boundary_points)
            if len(self._active_boundary_points) else None
        )
        self._boundary_active_peak = max(
            self._boundary_active_peak, len(self._active_boundary_points)
        )
        for mixture in self._incremental_objects.values():
            mixture.set_boundary_barriers(
                self._active_boundary_points,
                self._active_boundary_tree,
                self._active_boundary_normals
                if self.config.boundary_oriented_planes else None,
                self._active_boundary_strengths
                if self.config.boundary_oriented_planes else None,
            )

    def observe_boundary_points(
        self,
        points_xyz: np.ndarray,
        view_key: int,
        normals_xyz: Optional[np.ndarray] = None,
    ) -> int:
        """Update the reversible negative topology coreset for one view."""
        if not self.config.boundary_topology:
            return 0
        points = np.asarray(points_xyz, np.float64).reshape(-1, 3)
        finite = np.all(np.isfinite(points), axis=1)
        normals = None
        if normals_xyz is not None:
            normals = np.asarray(normals_xyz, np.float64).reshape(-1, 3)
            if len(normals) != len(points):
                raise ValueError("boundary points and normals differ in length")
            lengths = np.linalg.norm(normals, axis=1)
            finite &= np.all(np.isfinite(normals), axis=1) & (lengths > 1.0e-12)
            normals = normals[finite] / lengths[finite, None]
        elif self.config.boundary_oriented_planes and len(points):
            raise ValueError("oriented boundary topology requires normals")
        points = points[finite]
        frame = int(view_key)
        oldest = frame - int(self.config.boundary_window_frames) + 1
        for key in list(self._boundary_observations):
            previous_views = list(self._boundary_observations[key])
            retained = [
                value for value in previous_views
                if int(value) >= oldest
            ]
            if retained:
                self._boundary_observations[key] = retained
            else:
                self._boundary_observations.pop(key, None)
                self._boundary_expirations += 1
            removed = set(previous_views).difference(retained)
            for value in removed:
                self._boundary_view_projectors.pop((key, int(value)), None)
        if len(points):
            raw_coordinates = np.floor(
                points / float(self.config.boundary_voxel_m)
            ).astype(np.int64)
            coordinates, inverse = np.unique(
                raw_coordinates, axis=0, return_inverse=True
            )
            for coordinate in coordinates:
                key = tuple(int(value) for value in coordinate)
                views = self._boundary_observations.setdefault(key, [])
                if not views or views[-1] != frame:
                    views.append(frame)
            if normals is not None:
                upper = self._projector_upper(normals)
                for index, coordinate in enumerate(coordinates):
                    key = tuple(int(value) for value in coordinate)
                    values = upper[inverse == index]
                    projector = np.mean(values, axis=0)
                    projector /= max(
                        float(projector[0] + projector[3] + projector[5]),
                        1.0e-12,
                    )
                    self._boundary_view_projectors[(key, frame)] = projector
            self._boundary_observed_points += int(len(coordinates))
        self._refresh_active_boundaries()
        return int(len(self._active_boundary_points))

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def set_label_resolver(self, label_to_instance: Mapping[int, int]) -> None:
        normalized = {
            int(label): int(instance)
            for label, instance in label_to_instance.items()
            if int(label) > 0 and int(instance) > 0
        }
        normalized = dict(sorted(normalized.items()))
        if normalized == self._resolver:
            return
        previous = self._resolver
        self._resolver_reassignments += sum(
            label in previous and previous[label] != instance
            for label, instance in normalized.items()
        )
        self._resolver = normalized
        self._resolver_updates += 1
        if self.config.incremental:
            changed = {
                label for label in set(previous).union(normalized)
                if previous.get(label) != normalized.get(label)
            }
            for label in changed:
                self._dirty_coordinates.update(
                    self._lineage_coordinates.get(int(label), set())
                )
        self._invalidate()

    def spatial_reconnect_scores(
        self,
        target_lineages: Tuple[int, ...],
        label_to_instance: Mapping[int, int],
        neighbor_cells: float = 1.01,
    ) -> Dict[int, float]:
        """Score existing objects as destinations for a detached part.

        The score is directed: it asks how much of the small lineage partition
        is supported by an existing object's coreset, rather than penalising a
        large object for having much more surface.  Exact cell overlap gets
        full weight and one-cell adjacency gets half weight.  This is an
        identity-only query over 3-D sufficient statistics; no language feature
        or free-space Gaussian enters the calculation.
        """
        if not self.enabled or not self.config.incremental:
            return {}
        targets = {int(value) for value in target_lineages if int(value) > 0}
        if not targets:
            return {}
        target_chunks = [
            np.asarray(sorted(self._lineage_coordinates.get(label, set())), np.int64)
            for label in sorted(targets)
            if self._lineage_coordinates.get(label)
        ]
        if not target_chunks:
            return {}
        target = np.unique(np.concatenate(target_chunks, axis=0), axis=0)
        by_instance: Dict[int, list[np.ndarray]] = {}
        for label, instance in sorted(label_to_instance.items()):
            label = int(label); instance = int(instance)
            if label in targets or label <= 0 or instance <= 0:
                continue
            coordinates = self._lineage_coordinates.get(label)
            if coordinates:
                by_instance.setdefault(instance, []).append(
                    np.asarray(sorted(coordinates), np.int64)
                )
        scores = {}
        for instance, chunks in sorted(by_instance.items()):
            candidate = np.unique(np.concatenate(chunks, axis=0), axis=0)
            # Cheap expanded-AABB rejection avoids building a tree for nearly
            # every unrelated object in a room.
            if np.any(np.min(target, axis=0) > np.max(candidate, axis=0) + 1):
                continue
            if np.any(np.min(candidate, axis=0) > np.max(target, axis=0) + 1):
                continue
            distance, _ = cKDTree(candidate).query(target, k=1, workers=1)
            exact = float(np.mean(distance <= 1.0e-9))
            adjacent = float(np.mean(distance <= float(neighbor_cells)))
            score = exact + 0.5 * max(0.0, adjacent - exact)
            if score > 0.0:
                scores[int(instance)] = float(score)
        return dict(sorted(scores.items()))

    def observe(
        self,
        lineage_label: int,
        points_xyz: np.ndarray,
        view_key: Optional[int] = None,
    ) -> int:
        if not self.enabled:
            return 0
        if self._resolved_surface_points is not None:
            raise RuntimeError("cannot append causal observations after final surface compaction")
        lineage_label = int(lineage_label)
        if lineage_label <= 0:
            raise ValueError("lineage GMM observations require a positive label")
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        points = points[np.all(np.isfinite(points), axis=1)]
        if len(points) == 0:
            return 0
        cells = np.floor(points / float(self.config.coreset_voxel_m)).astype(np.int64)
        unique, inverse = np.unique(cells, axis=0, return_inverse=True)
        counts = np.bincount(inverse).astype(np.float64)
        sums = np.column_stack(
            [np.bincount(inverse, weights=points[:, axis]) for axis in range(3)]
        )
        outer_values = np.column_stack((
            points[:, 0] * points[:, 0], points[:, 0] * points[:, 1],
            points[:, 0] * points[:, 2], points[:, 1] * points[:, 1],
            points[:, 1] * points[:, 2], points[:, 2] * points[:, 2],
        ))
        outer_sums = np.column_stack([
            np.bincount(inverse, weights=outer_values[:, axis])
            for axis in range(6)
        ])
        labels = np.full(len(unique), lineage_label, np.uint32)
        return self.observe_cells(
            labels, unique, sums, outer_sums, counts, view_key=view_key
        )

    def observe_cells(
        self,
        lineage_labels: np.ndarray,
        raw_coordinates: np.ndarray,
        sums_xyz: np.ndarray,
        outer_sums: np.ndarray,
        counts: np.ndarray,
        view_key: Optional[int] = None,
    ) -> int:
        """Append pre-aggregated exact coreset-cell sufficient statistics.

        This is mathematically equivalent to :meth:`observe`, but permits the
        runtime to query one LabelVoxel per 1 cm spatial cell instead of one
        query per depth pixel.  No centroid approximation enters the moments:
        point multiplicity, first moments and second moments are retained.
        """
        if not self.enabled:
            return 0
        if self._resolved_surface_points is not None:
            raise RuntimeError(
                "cannot append causal observations after final surface compaction"
            )
        labels = np.asarray(lineage_labels, np.uint32).reshape(-1)
        coordinates = np.asarray(raw_coordinates, np.int64).reshape(-1, 3)
        sums = np.asarray(sums_xyz, np.float64).reshape(-1, 3)
        outers = np.asarray(outer_sums, np.float64).reshape(-1, 6)
        cell_counts = np.asarray(counts, np.float64).reshape(-1)
        length = len(labels)
        if not (
            len(coordinates) == length
            and len(sums) == length
            and len(outers) == length
            and len(cell_counts) == length
        ):
            raise ValueError("lineage cell sufficient-statistic lengths differ")
        if length == 0:
            return 0
        if (
            np.any(labels == 0)
            or np.any(~np.isfinite(sums))
            or np.any(~np.isfinite(outers))
            or np.any(~np.isfinite(cell_counts))
            or np.any(cell_counts <= 0.0)
        ):
            raise ValueError("invalid lineage cell sufficient statistics")
        order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0], labels))
        labels = labels[order]
        coordinates = coordinates[order]
        sums = sums[order]
        outers = outers[order]
        cell_counts = cell_counts[order]
        if length > 1:
            duplicate = (
                (labels[1:] == labels[:-1])
                & np.all(coordinates[1:] == coordinates[:-1], axis=1)
            )
            if np.any(duplicate):
                raise ValueError(
                    "lineage cell keys must be unique within one observation"
                )
        normalized_view = (
            int(view_key) if view_key is not None else int(self._incremental_frame)
        )
        if self.config.retain_raw_cells:
            for lineage, cell, total, outer, count in zip(
                labels, coordinates, sums, outers, cell_counts
            ):
                lineage_label = int(lineage)
                key = (lineage_label, int(cell[0]), int(cell[1]), int(cell[2]))
                accumulator = self._cells.get(key)
                if accumulator is None:
                    self._cells[key] = np.asarray(
                        [total[0], total[1], total[2], count], dtype=np.float64
                    )
                    self._cell_outer[key] = np.asarray(outer, dtype=np.float64)
                    self._cell_views[key] = 1
                    self._cell_last_view[key] = normalized_view
                else:
                    accumulator[:3] += total
                    accumulator[3] += count
                    self._cell_outer[key] += outer
                    if self._cell_last_view.get(key) != normalized_view:
                        self._cell_views[key] = self._cell_views.get(key, 1) + 1
                        self._cell_last_view[key] = normalized_view
        if self.config.incremental:
            factor = int(round(
                (
                    self.config.incremental_model_voxel_m
                    if self.config.incremental_model_voxel_m > 0.0
                    else self.config.coreset_voxel_m
                ) / self.config.coreset_voxel_m
            ))
            model_coordinates = coordinates // factor
            same_group = np.zeros(length, dtype=bool)
            same_group[1:] = (
                (labels[1:] == labels[:-1])
                & np.all(model_coordinates[1:] == model_coordinates[:-1], axis=1)
            )
            starts = np.flatnonzero(~same_group)
            model_unique = np.column_stack((
                labels[starts].astype(np.int64), model_coordinates[starts]
            ))
            model_counts = np.add.reduceat(cell_counts, starts)
            model_sums = np.add.reduceat(sums, starts, axis=0)
            model_outer = np.add.reduceat(outers, starts, axis=0)
            for model_key, total, outer, count in zip(
                model_unique, model_sums, model_outer, model_counts
            ):
                lineage_label = int(model_key[0])
                cell = model_key[1:]
                coordinate = (int(cell[0]), int(cell[1]), int(cell[2]))
                key = (lineage_label, *coordinate)
                accumulator = self._model_cells.get(key)
                if accumulator is None:
                    self._model_cells[key] = np.asarray(
                        [total[0], total[1], total[2], count], np.float64
                    )
                    self._model_outer[key] = np.asarray(outer, np.float64)
                    self._model_views[key] = 1
                    self._model_last_view[key] = normalized_view
                    self._lineage_coordinates.setdefault(
                        lineage_label, set()
                    ).add(coordinate)
                    self._coordinate_lineages.setdefault(
                        coordinate, set()
                    ).add(lineage_label)
                else:
                    accumulator[:3] += total
                    accumulator[3] += count
                    self._model_outer[key] += outer
                    if self._model_last_view.get(key) != normalized_view:
                        self._model_views[key] = self._model_views.get(key, 1) + 1
                        self._model_last_view[key] = normalized_view
                self._dirty_coordinates.add(coordinate)
        self._observed_points += int(round(float(np.sum(cell_counts))))
        self._invalidate()
        return int(length)

    def replace_with_resolved_surface(
        self, points_xyz: np.ndarray, instance_labels: np.ndarray
    ) -> None:
        """Atomically compact a frozen OVI surface into per-object GMM input.

        This controlled-replacement API intentionally accepts resolved OVI IDs
        and must not be used by autonomous GMMap association.  It removes
        transient historical tracks and depth-to-mesh noise before the final
        independent per-object fit.
        """
        if not self.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        points = np.asarray(points_xyz, np.float32).reshape(-1, 3)
        labels = np.asarray(instance_labels, np.uint32).reshape(-1)
        if len(points) != len(labels):
            raise ValueError("surface points and instance labels differ in length")
        if not np.all(np.isfinite(points)):
            raise ValueError("surface compaction points must be finite")
        foreground = labels != 0
        self._cells = {}
        self._cell_outer = {}
        self._cell_views = {}
        self._cell_last_view = {}
        self._model_cells = {}
        self._model_outer = {}
        self._model_views = {}
        self._model_last_view = {}
        self._lineage_coordinates = {}
        self._coordinate_lineages = {}
        self._dirty_coordinates = set()
        self._resolver = {
            instance: instance
            for instance in sorted(int(value) for value in np.unique(labels) if int(value))
        }
        # Preserve the exact vertex sequence and multiplicity.  The previous
        # 1 cm unweighted cell centroids changed instance size apportionment
        # relative to the frozen OVI-label GMM oracle.
        self._resolved_surface_points = np.ascontiguousarray(points[foreground])
        self._resolved_surface_labels = np.ascontiguousarray(labels[foreground])
        self._observed_points = int(np.count_nonzero(foreground))
        self._final_surface_compactions += 1
        self._model = None
        self._model_revision = -1
        self._invalidate()

    def _invalidate(self) -> None:
        self._revision += 1
        self._shared_readout.invalidate()

    def _resolved_coreset(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._resolved_surface_points is not None:
            return self._resolved_surface_points, self._resolved_surface_labels
        if self.config.deduplicate_resolved_cells:
            # Keep lineage-local cells reversible while observations arrive,
            # then collapse coincident cells only after the current OVI
            # lineage->object resolver is applied.  Without this step, an OVI
            # object made from several historical superpoints contributes the
            # same physical 1 cm cell several times and biases the fit toward
            # lineage churn rather than surface area.
            resolved_cells: Dict[Tuple[int, int, int, int], np.ndarray] = {}
            for key in sorted(self._cells):
                instance = int(self._resolver.get(int(key[0]), 0))
                if instance <= 0:
                    continue
                resolved_key = (instance, int(key[1]), int(key[2]), int(key[3]))
                accumulator = self._cells[key]
                target = resolved_cells.get(resolved_key)
                if target is None:
                    resolved_cells[resolved_key] = accumulator.copy()
                else:
                    target += accumulator
            points = []
            labels = []
            for key in sorted(resolved_cells):
                accumulator = resolved_cells[key]
                if accumulator[3] <= 0.0:
                    continue
                points.append(accumulator[:3] / accumulator[3])
                labels.append(int(key[0]))
            if not points:
                return np.empty((0, 3), np.float32), np.empty(0, np.uint32)
            return (
                np.asarray(points, dtype=np.float32).reshape(-1, 3),
                np.asarray(labels, dtype=np.uint32),
            )
        points = []
        labels = []
        for key in sorted(self._cells):
            lineage = int(key[0])
            instance = int(self._resolver.get(lineage, 0))
            if instance <= 0:
                continue
            accumulator = self._cells[key]
            if accumulator[3] <= 0.0:
                continue
            points.append(accumulator[:3] / accumulator[3])
            labels.append(instance)
        if not points:
            return np.empty((0, 3), np.float32), np.empty(0, np.uint32)
        return (
            np.asarray(points, dtype=np.float32).reshape(-1, 3),
            np.asarray(labels, dtype=np.uint32),
        )

    @staticmethod
    def _upper_to_matrix(upper: np.ndarray) -> np.ndarray:
        upper = np.asarray(upper, np.float64).reshape(6)
        return np.asarray([
            [upper[0], upper[1], upper[2]],
            [upper[1], upper[3], upper[4]],
            [upper[2], upper[4], upper[5]],
        ], np.float64)

    def _model_coordinate(
        self, raw_coordinate: Tuple[int, int, int]
    ) -> Tuple[int, int, int]:
        factor = int(round(
            (
                self.config.incremental_model_voxel_m
                if self.config.incremental_model_voxel_m > 0.0
                else self.config.coreset_voxel_m
            ) / self.config.coreset_voxel_m
        ))
        return tuple(int(value) // factor for value in raw_coordinate)

    def _resolved_coordinate_cells(
        self, coordinate: Tuple[int, int, int]
    ) -> Dict[int, WeightedSurfaceCell]:
        grouped: Dict[int, list] = {}
        for lineage in sorted(self._coordinate_lineages.get(coordinate, set())):
            key = (int(lineage), *coordinate)
            instance = int(self._resolver.get(lineage, 0))
            accumulator = self._model_cells.get(key)
            if instance <= 0 or accumulator is None or accumulator[3] <= 0.0:
                continue
            if (
                not self.config.minimum_cell_views_conflicts_only
                and self._model_views.get(key, 0) < self.config.minimum_cell_views
            ):
                continue
            grouped.setdefault(instance, []).append(key)
        if len(grouped) > 1:
            self._incremental_conflict_coordinates += 1
            if (
                self.config.minimum_cell_views_conflicts_only
                and self.config.minimum_cell_views > 1
            ):
                persistent = {
                    instance: keys for instance, keys in grouped.items()
                    if max(self._model_views.get(key, 1) for key in keys)
                    >= self.config.minimum_cell_views
                }
                # Preserve coverage when every hypothesis is still tentative.
                # Once one hypothesis has independent-view support, however,
                # single-view competitors at this exact spatial cell are
                # rejected.  Unique cells are never subjected to this gate.
                if persistent and len(persistent) < len(grouped):
                    removed = len(grouped) - len(persistent)
                    self._incremental_conflict_view_suppressions += removed
                    self._incremental_conflict_suppressions += removed
                    grouped = persistent
        responsibilities = {instance: 1.0 for instance in grouped}
        fractional_conflict_view_mass = None
        if len(grouped) > 1:
            evidence = {
                instance: max(self._model_views.get(key, 1) for key in keys)
                for instance, keys in grouped.items()
            }
            ranked = sorted(
                evidence.items(), key=lambda item: (-item[1], item[0])
            )
            total = float(sum(evidence.values()))
            ratio = float(self.config.conflict_consensus_ratio)
            if (
                ratio > 0.0
                and ranked[0][1] > ranked[1][1]
                and ranked[0][1] / total >= ratio
            ):
                winner = int(ranked[0][0])
                self._incremental_conflict_suppressions += len(grouped) - 1
                grouped = {winner: grouped[winner]}
                responsibilities = {winner: 1.0}
            elif self.config.conflict_fractional_responsibility:
                # The evidence is a reversible, sparse categorical posterior
                # over current identities.  Power > 1 sharpens decisive
                # multi-view evidence without manufacturing extra mass.
                powered = {
                    instance: float(value) ** float(
                        self.config.conflict_responsibility_power
                    )
                    for instance, value in evidence.items()
                }
                total_powered = max(float(sum(powered.values())), 1.0e-12)
                posterior = {
                    instance: value / total_powered
                    for instance, value in powered.items()
                }
                retained = {
                    instance: grouped[instance]
                    for instance, probability in posterior.items()
                    if probability >= self.config.conflict_minimum_probability
                }
                # Never turn a finite observation into an unlabeled cell.
                if not retained:
                    retained = {int(ranked[0][0]): grouped[int(ranked[0][0])]}
                normalizer = max(
                    float(sum(posterior[instance] for instance in retained)),
                    1.0e-12,
                )
                responsibilities = {
                    instance: posterior[instance] / normalizer
                    for instance in retained
                }
                grouped = retained
                fractional_conflict_view_mass = min(
                    int(self.config.effective_view_cap),
                    max(int(value) for value in evidence.values()),
                )
                self._incremental_fractional_conflict_cells += 1
                self._incremental_fractional_assignments += len(grouped)
                self._incremental_fractional_mass += float(
                    sum(responsibilities.values())
                )
        result = {}
        for instance, keys in sorted(grouped.items()):
            if len(keys) == 1:
                accumulator = self._model_cells[keys[0]]
                total_sum = accumulator[:3]
                total_count = float(accumulator[3])
                total_outer = self._upper_to_matrix(
                    self._model_outer[keys[0]]
                )
            else:
                total_sum = np.add.reduce(
                    [self._model_cells[key][:3] for key in keys]
                )
                total_count = float(sum(
                    self._model_cells[key][3] for key in keys
                ))
                total_outer = np.add.reduce([
                    self._upper_to_matrix(self._model_outer[key]) for key in keys
                ])
            mean = total_sum / total_count
            covariance = total_outer / total_count - np.outer(mean, mean)
            covariance = 0.5 * (covariance + covariance.T)
            # The cell represents fixed surface area.  Independent repeated
            # views only increase confidence up to a fixed cap; raw point
            # multiplicity can therefore never let a frequently viewed wall
            # consume the complete mixture budget.
            if self.config.weighted_cells:
                if fractional_conflict_view_mass is not None:
                    # A contested physical cell has one shared confidence
                    # budget (the strongest independent-view count), divided
                    # by its categorical posterior.  Using each claimant's
                    # count as a second multiplier would double-count both
                    # identity probability and observation confidence.
                    weight = int(fractional_conflict_view_mass)
                else:
                    independent_views = max(
                        self._model_views.get(key, 1) for key in keys
                    )
                    weight = min(
                        int(self.config.effective_view_cap), int(independent_views)
                    )
            else:
                weight = 1.0
            responsibility = float(responsibilities.get(int(instance), 1.0))
            reference_weight = float(weight)
            weight *= responsibility
            result[int(instance)] = WeightedSurfaceCell(
                mean,
                covariance,
                weight,
                reference_weight=reference_weight,
            )
        return result

    def _process_dirty_coordinate(
        self, coordinate: Tuple[int, int, int]
    ) -> int:
        previous_objects = set(
            self._resolved_objects_by_coordinate.get(coordinate, set())
        )
        current = self._resolved_coordinate_cells(coordinate)
        current_objects = set(current)
        for instance in sorted(previous_objects.difference(current_objects)):
            state_key = (int(instance), *coordinate)
            mixture = self._incremental_objects.get(int(instance))
            if mixture is not None:
                mixture.remove(coordinate)
                if mixture.cell_count == 0:
                    self._incremental_objects.pop(int(instance), None)
            self._resolved_cell_state.pop(state_key, None)
        for instance in sorted(current_objects):
            state_key = (int(instance), *coordinate)
            mixture = self._incremental_objects.get(int(instance))
            if mixture is None:
                # dict.setdefault eagerly evaluated this constructor for every
                # dirty cell, even when the object already existed.  Object
                # allocation is a birth operation, not a per-cell operation.
                mixture = IncrementalObjectMixture(
                    minimum_cells=self.config.minimum_points_per_component,
                    shape_merge_weight=self.config.shape_merge_weight,
                    split_refinement_steps=self.config.split_refinement_steps,
                    boundary_barrier_radius_m=(
                        self.config.boundary_radius_m
                        if self.config.boundary_topology else 0.0
                    ),
                    boundary_plane_side_epsilon_m=(
                        self.config.boundary_plane_side_epsilon_m
                        if self.config.boundary_oriented_planes else 0.0
                    ),
                    boundary_crossing_penalty=(
                        self.config.boundary_crossing_penalty
                        if self.config.boundary_oriented_planes else 0.0
                    ),
                    boundary_oriented_splits=(
                        self.config.boundary_oriented_splits
                    ),
                    boundary_soft_assignments=(
                        self.config.boundary_soft_assignments
                    ),
                )
                self._incremental_objects[int(instance)] = mixture
                if self.config.boundary_topology:
                    # Existing objects already receive the current coreset in
                    # _refresh_active_boundaries(), including expiration and
                    # rollback. Revalidating all normals for every dirty cell
                    # made the shared-boundary path O(cells * boundaries).
                    # Only an object born since the refresh needs this bind.
                    mixture.set_boundary_barriers(
                        self._active_boundary_points,
                        self._active_boundary_tree,
                        self._active_boundary_normals
                        if self.config.boundary_oriented_planes else None,
                        self._active_boundary_strengths
                        if self.config.boundary_oriented_planes else None,
                    )
            mixture.upsert(coordinate, current[instance])
            self._resolved_cell_state[state_key] = current[instance]
        if current_objects:
            self._resolved_objects_by_coordinate[coordinate] = current_objects
        else:
            self._resolved_objects_by_coordinate.pop(coordinate, None)
        return len(previous_objects.union(current_objects))

    def _rebalance_incremental_budget(self) -> None:
        mixtures = {
            label: mixture for label, mixture in self._incremental_objects.items()
            if mixture.cell_count
        }
        if not mixtures:
            self._last_allocation = {}
            return
        allocation = allocate_component_budget(
            {label: mixture.cell_count for label, mixture in mixtures.items()},
            max(len(mixtures), int(self.config.component_budget)),
            minimum_points_per_component=self.config.minimum_points_per_component,
            size_exponent=self.config.size_exponent,
        )
        for label in sorted(mixtures):
            mixtures[label].set_target(
                allocation.get(label, 1), maximum_operations=0
            )
        self._last_allocation = dict(sorted(allocation.items()))
        self._incremental_rebalances += 1

    def _advance_incremental_targets(self) -> int:
        operation_budget = int(self.config.budget_maintenance_operations)
        deficit = sum(
            max(0, mixture.target_component_count - mixture.component_count)
            for mixture in self._incremental_objects.values()
        )
        fill_updates = int(self.config.budget_fill_updates)
        if fill_updates > 0 and self._incremental_updates < fill_updates:
            remaining_updates = fill_updates - self._incremental_updates
            scheduled = int(np.ceil(deficit / max(1, remaining_updates)))
            if scheduled > operation_budget:
                self._incremental_budget_catchup_operations += (
                    scheduled - operation_budget
                )
                operation_budget = scheduled
        self._incremental_budget_target_deficit = int(deficit)
        remaining = operation_budget
        total_operations = 0
        # Round-robin one operation per object avoids a large wall or floor
        # monopolizing a frame while small objects remain at one component.
        while remaining > 0:
            progressed = False
            for label in sorted(self._incremental_objects):
                if remaining <= 0:
                    break
                mixture = self._incremental_objects[label]
                operations = mixture.advance_target(maximum_operations=1)
                if operations:
                    progressed = True
                    remaining -= operations
                    total_operations += operations
                    self._incremental_maintenance_operations += operations
            if not progressed:
                break
        return total_operations

    def _enforce_incremental_budget(self) -> int:
        total = sum(
            mixture.component_count
            for mixture in self._incremental_objects.values()
        )
        operations = 0
        while total > int(self.config.component_budget):
            donors = sorted([
                (mixture.component_count, label, mixture)
                for label, mixture in self._incremental_objects.items()
                if mixture.component_count > 1
            ], key=lambda item: (-item[0], item[1]))
            if not donors:
                raise RuntimeError(
                    "incremental GMM has more objects than component budget"
                )
            merged = False
            for _, _, mixture in donors:
                completed = mixture.set_target(
                    mixture.component_count - 1, maximum_operations=1
                )
                if completed:
                    total -= 1
                    operations += 1
                    self._incremental_maintenance_operations += 1
                    merged = True
                    break
            if not merged:
                raise RuntimeError(
                    "boundary topology minimum exceeds global component budget"
                )
        return operations

    def _publish_incremental_model(self) -> None:
        chunks = []
        for label in sorted(self._incremental_objects):
            records = self._incremental_objects[label].records(
                label,
                self.config.covariance_floor_m,
                weight_mode=self.config.component_weight_mode,
            )
            if len(records):
                chunks.append(records)
        if not chunks:
            next_model = None
        else:
            records = np.concatenate(chunks)
            if len(records) > self.config.component_budget:
                raise RuntimeError("incremental GMM exceeded the global component budget")
            next_model = GaussianModel(
                records=np.ascontiguousarray(records),
                requested_budget=int(self.config.component_budget),
                source_instance_count=len(chunks),
                covariance_floor_m=float(self.config.covariance_floor_m),
                support_sigma=float(self.config.support_sigma),
            )
        # Immutable double buffer: construct fully, then replace the published
        # reference in one assignment. Readers never observe partial records.
        self._model = next_model
        self._model_revision = self._revision
        self._incremental_publishes += 1

    def update_incremental_model(
        self, frame_index: Optional[int] = None, force_rebalance: bool = False
    ) -> int:
        if not self.config.incremental:
            raise RuntimeError("incremental lineage GMM is disabled")
        started = time.perf_counter()
        if frame_index is None:
            frame_index = self._incremental_frame + 1
        self._incremental_frame = max(self._incremental_frame, int(frame_index))
        # A mixture keeps an approximate, frozen nearest-component shortlist
        # within one update batch.  Refresh any index dirtied by the preceding
        # frame before applying this frame's first cell; the rebuild itself is
        # lazy, so mixtures without a nearest-neighbor query pay no tree cost.
        # Dirty state is recorded at each moment mutation, so a prior exception
        # cannot leave the index stale indefinitely.
        for label in sorted(self._incremental_objects):
            self._incremental_objects[label].begin_update_batch()
        dirty = sorted(self._dirty_coordinates)
        self._dirty_coordinates.clear()
        touched = 0
        for coordinate in dirty:
            touched += self._process_dirty_coordinate(coordinate)
        rebalance = bool(
            force_rebalance
            or not self._last_allocation
            or self._incremental_frame % self.config.budget_rebalance_interval == 0
        )
        if rebalance:
            self._rebalance_incremental_budget()
        maintenance_operations = self._advance_incremental_targets()
        maintenance_operations += self._enforce_incremental_budget()
        # Upserts update moments even when component targets stay fixed.
        if (
            dirty or rebalance or maintenance_operations
            or self._model_revision != self._revision
        ):
            self._publish_incremental_model()
        elapsed_us = int((time.perf_counter() - started) * 1.0e6)
        self._incremental_updates += 1
        self._incremental_cells_touched += int(touched)
        self._incremental_update_us += elapsed_us
        self._incremental_max_update_us = max(
            self._incremental_max_update_us, elapsed_us
        )
        return 0 if self._model is None else int(self._model.component_count)

    def model(self) -> Optional[GaussianModel]:
        if not self.enabled:
            return None
        if self.config.incremental:
            if self._dirty_coordinates or self._model_revision != self._revision:
                self.update_incremental_model()
            return self._model
        if self._model is not None and self._model_revision == self._revision:
            return self._model
        points, labels = self._resolved_coreset()
        if len(points) == 0:
            self._model = None
            self._model_revision = self._revision
            return None
        unique_labels = np.unique(labels)
        budget = max(len(unique_labels), int(self.config.component_budget))
        allocation = allocations_for_budgets(
            labels,
            [budget],
            minimum_points_per_component=self.config.minimum_points_per_component,
            size_exponent=self.config.size_exponent,
        )[budget]
        hierarchies = fit_per_instance_hierarchies(
            points,
            labels,
            {budget: allocation},
            covariance_floor_m=self.config.covariance_floor_m,
            minimum_points_per_component=self.config.minimum_points_per_component,
            split_refinement_steps=self.config.split_refinement_steps,
        )
        self._model = model_for_budget(
            hierarchies,
            allocation,
            requested_budget=self.config.component_budget,
            covariance_floor_m=self.config.covariance_floor_m,
            support_sigma=self.config.support_sigma,
        )
        self._model_revision = self._revision
        self._fit_count += 1
        return self._model

    def decode(self, points_xyz: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
        if len(points) == 0:
            return np.empty(0, np.uint32)
        if not np.all(np.isfinite(points)):
            raise ValueError("lineage GMM decode points must be finite")
        model = self.model()
        if model is None:
            return np.zeros(len(points), np.uint32)
        if self.config.decode_score_mode == 'unified_responsibility':
            from gmmapro.core.gaussian_object_query import from_object_model
            revision=(self._model_revision,self._incremental_publishes,self._fit_count)
            query=self._shared_readout.get(revision,lambda:from_object_model(model))
            labels,_,_=query.decode(points)
            self._decode_count += 1
            self._last_decode_diagnostics=dict(mode='unified_responsibility',
                support_engine='native_cpu',query_builds=self._shared_readout.builds,
                points=len(points),component_count=model.component_count)
            return labels.astype(np.uint32)
        labels, diagnostics = decode_model(
            model,
            points,
            candidate_components=self.config.candidate_components,
            chunk_size=self.config.chunk_size,
            workers=self.config.workers,
            device=self.config.device,
            score_mode=self.config.decode_score_mode,
        )
        self._decode_count += 1
        self._last_decode_diagnostics = diagnostics
        return labels

    def object_geometry(self) -> Dict[int, Dict[str, np.ndarray]]:
        model = self.model()
        if model is None:
            return {}
        records = model.records
        result = {}
        for label in sorted(int(value) for value in np.unique(records["label"])):
            selected = records[records["label"] == label]
            means = np.asarray(selected["mean"], dtype=np.float64)
            upper = np.asarray(selected["covariance_upper"], dtype=np.float64)
            diagonal = upper[:, (0, 3, 5)]
            radii = float(self.config.support_sigma) * np.sqrt(
                np.maximum(diagonal, 0.0)
            )
            weights = np.maximum(np.asarray(selected["count"], np.float64), 1.0)
            result[label] = {
                "component_ids": (
                    (np.uint64(label) << np.uint64(32))
                    | np.arange(len(selected), dtype=np.uint64)
                ),
                "centroid": np.average(means, axis=0, weights=weights).astype(np.float32),
                "bounds_min": np.min(means - radii, axis=0).astype(np.float32),
                "bounds_max": np.max(means + radii, axis=0).astype(np.float32),
            }
        return result

    def to_arrays(self) -> Dict[str, np.ndarray]:
        keys = sorted(self._cells)
        model_keys = sorted(self._model_cells)
        resolver_labels = sorted(self._resolver)
        result = {
            "lineage_gmm_cell_keys": np.asarray(keys, dtype=np.int64).reshape(-1, 4),
            "lineage_gmm_cell_sums": np.asarray(
                [self._cells[key][:3] for key in keys], dtype=np.float64
            ).reshape(-1, 3),
            "lineage_gmm_cell_counts": np.asarray(
                [self._cells[key][3] for key in keys], dtype=np.uint32
            ),
            "lineage_gmm_cell_outer_sums": np.asarray(
                [self._cell_outer.get(key, np.zeros(6)) for key in keys],
                dtype=np.float64,
            ).reshape(-1, 6),
            "lineage_gmm_cell_view_counts": np.asarray(
                [self._cell_views.get(key, 1) for key in keys], dtype=np.uint16
            ),
            "lineage_gmm_cell_last_views": np.asarray(
                [self._cell_last_view.get(key, -1) for key in keys], dtype=np.int64
            ),
            "lineage_gmm_model_cell_keys": np.asarray(
                model_keys, dtype=np.int64
            ).reshape(-1, 4),
            "lineage_gmm_model_cell_sums": np.asarray(
                [self._model_cells[key][:3] for key in model_keys], np.float64
            ).reshape(-1, 3),
            "lineage_gmm_model_cell_counts": np.asarray(
                [self._model_cells[key][3] for key in model_keys], np.uint32
            ),
            "lineage_gmm_model_cell_outer_sums": np.asarray(
                [self._model_outer[key] for key in model_keys], np.float64
            ).reshape(-1, 6),
            "lineage_gmm_model_cell_view_counts": np.asarray(
                [self._model_views.get(key, 1) for key in model_keys], np.uint16
            ),
            "lineage_gmm_model_cell_last_views": np.asarray(
                [self._model_last_view.get(key, -1) for key in model_keys],
                np.int64,
            ),
            "lineage_gmm_resolver_labels": np.asarray(
                resolver_labels, dtype=np.uint64
            ),
            "lineage_gmm_resolver_instances": np.asarray(
                [self._resolver[label] for label in resolver_labels],
                dtype=np.uint32,
            ),
        }
        boundary_keys = sorted(self._boundary_observations)
        boundary_offsets = [0]
        boundary_views = []
        boundary_projectors = []
        for key in boundary_keys:
            for view in self._boundary_observations[key]:
                boundary_views.append(view)
                boundary_projectors.append(
                    self._boundary_view_projectors.get(
                        (key, int(view)), np.zeros(6, np.float64)
                    )
                )
            boundary_offsets.append(len(boundary_views))
        result.update({
            "lineage_gmm_boundary_keys": np.asarray(
                boundary_keys, dtype=np.int64
            ).reshape(-1, 3),
            "lineage_gmm_boundary_view_offsets": np.asarray(
                boundary_offsets, dtype=np.int64
            ),
            "lineage_gmm_boundary_views": np.asarray(
                boundary_views, dtype=np.int64
            ),
            "lineage_gmm_boundary_view_projectors": np.asarray(
                boundary_projectors, dtype=np.float64
            ).reshape(-1, 6),
        })
        if self._resolved_surface_points is not None:
            result["lineage_gmm_surface_points"] = self._resolved_surface_points
            result["lineage_gmm_surface_labels"] = self._resolved_surface_labels
        return result

    def load_arrays(self, arrays: Mapping[str, np.ndarray]) -> None:
        self._shared_readout.invalidate()
        required = {
            "lineage_gmm_cell_keys",
            "lineage_gmm_cell_sums",
            "lineage_gmm_cell_counts",
        }
        if not required.issubset(arrays):
            return
        keys = np.asarray(arrays["lineage_gmm_cell_keys"], np.int64).reshape(-1, 4)
        sums = np.asarray(arrays["lineage_gmm_cell_sums"], np.float64).reshape(-1, 3)
        counts = np.asarray(arrays["lineage_gmm_cell_counts"], np.uint32).reshape(-1)
        if not (len(keys) == len(sums) == len(counts)):
            raise ValueError("serialized lineage GMM arrays differ in length")
        self._cells = {
            tuple(int(value) for value in key): np.asarray(
                [total[0], total[1], total[2], float(count)], dtype=np.float64
            )
            for key, total, count in zip(keys, sums, counts)
            if int(key[0]) > 0 and int(count) > 0
        }
        outer = arrays.get("lineage_gmm_cell_outer_sums")
        if outer is None:
            # Old v1 state had no second moments.  A zero within-cell variance
            # is the only deterministic reconstruction available.
            outer_values = []
            for total, count in zip(sums, counts):
                mean = total / max(1, int(count))
                matrix = float(count) * np.outer(mean, mean)
                outer_values.append([
                    matrix[0, 0], matrix[0, 1], matrix[0, 2],
                    matrix[1, 1], matrix[1, 2], matrix[2, 2],
                ])
            outer = np.asarray(outer_values, np.float64).reshape(-1, 6)
        else:
            outer = np.asarray(outer, np.float64).reshape(-1, 6)
        views = np.asarray(
            arrays.get("lineage_gmm_cell_view_counts", np.ones(len(keys))),
            np.uint16,
        ).reshape(-1)
        last_views = np.asarray(
            arrays.get("lineage_gmm_cell_last_views", np.full(len(keys), -1)),
            np.int64,
        ).reshape(-1)
        if not (len(outer) == len(views) == len(last_views) == len(keys)):
            raise ValueError("serialized lineage GMM weighted arrays differ in length")
        self._cell_outer = {}
        self._cell_views = {}
        self._cell_last_view = {}
        self._lineage_coordinates = {}
        self._coordinate_lineages = {}
        self._model_cells = {}
        self._model_outer = {}
        self._model_views = {}
        self._model_last_view = {}
        for key_array, outer_value, view_count, last_view in zip(
            keys, outer, views, last_views
        ):
            key = tuple(int(value) for value in key_array)
            if key not in self._cells:
                continue
            self._cell_outer[key] = np.asarray(outer_value, np.float64)
            self._cell_views[key] = max(1, int(view_count))
            self._cell_last_view[key] = int(last_view)
        model_required = {
            "lineage_gmm_model_cell_keys",
            "lineage_gmm_model_cell_sums",
            "lineage_gmm_model_cell_counts",
            "lineage_gmm_model_cell_outer_sums",
        }
        if model_required.issubset(arrays):
            model_keys = np.asarray(
                arrays["lineage_gmm_model_cell_keys"], np.int64
            ).reshape(-1, 4)
            model_sums = np.asarray(
                arrays["lineage_gmm_model_cell_sums"], np.float64
            ).reshape(-1, 3)
            model_counts = np.asarray(
                arrays["lineage_gmm_model_cell_counts"], np.uint32
            ).reshape(-1)
            model_outer = np.asarray(
                arrays["lineage_gmm_model_cell_outer_sums"], np.float64
            ).reshape(-1, 6)
            model_views = np.asarray(
                arrays.get(
                    "lineage_gmm_model_cell_view_counts",
                    np.ones(len(model_keys)),
                ), np.uint16,
            ).reshape(-1)
            model_last = np.asarray(
                arrays.get(
                    "lineage_gmm_model_cell_last_views",
                    np.full(len(model_keys), -1),
                ), np.int64,
            ).reshape(-1)
            if not (
                len(model_keys) == len(model_sums) == len(model_counts)
                == len(model_outer) == len(model_views) == len(model_last)
            ):
                raise ValueError("serialized model-cell arrays differ in length")
            for key_array, total, count, outer_value, views_value, last_value in zip(
                model_keys, model_sums, model_counts, model_outer,
                model_views, model_last,
            ):
                key = tuple(int(value) for value in key_array)
                if key[0] <= 0 or int(count) <= 0:
                    continue
                self._model_cells[key] = np.asarray(
                    [total[0], total[1], total[2], float(count)], np.float64
                )
                self._model_outer[key] = np.asarray(outer_value, np.float64)
                self._model_views[key] = max(1, int(views_value))
                self._model_last_view[key] = int(last_value)
        else:
            # Backward-compatible one-time reconstruction from raw 1 cm cells.
            for key in sorted(self._cells):
                coordinate = self._model_coordinate((key[1], key[2], key[3]))
                model_key = (key[0], *coordinate)
                target = self._model_cells.get(model_key)
                if target is None:
                    self._model_cells[model_key] = self._cells[key].copy()
                    self._model_outer[model_key] = self._cell_outer[key].copy()
                    self._model_views[model_key] = self._cell_views.get(key, 1)
                    self._model_last_view[model_key] = self._cell_last_view.get(
                        key, -1
                    )
                else:
                    target += self._cells[key]
                    self._model_outer[model_key] += self._cell_outer[key]
                    self._model_views[model_key] = max(
                        self._model_views[model_key], self._cell_views.get(key, 1)
                    )
                    self._model_last_view[model_key] = max(
                        self._model_last_view[model_key],
                        self._cell_last_view.get(key, -1),
                    )
        for key in self._model_cells:
            coordinate = (key[1], key[2], key[3])
            self._lineage_coordinates.setdefault(key[0], set()).add(coordinate)
            self._coordinate_lineages.setdefault(coordinate, set()).add(key[0])
        self._observed_points = int(np.sum(counts, dtype=np.uint64))
        self._resolved_surface_points = None
        self._resolved_surface_labels = None
        if {
            "lineage_gmm_surface_points",
            "lineage_gmm_surface_labels",
        }.issubset(arrays):
            surface_points = np.asarray(
                arrays["lineage_gmm_surface_points"], np.float32
            ).reshape(-1, 3)
            surface_labels = np.asarray(
                arrays["lineage_gmm_surface_labels"], np.uint32
            ).reshape(-1)
            if len(surface_points) != len(surface_labels):
                raise ValueError("serialized lineage GMM surface arrays differ")
            if np.any(surface_labels == 0) or not np.all(np.isfinite(surface_points)):
                raise ValueError("serialized lineage GMM surface state is invalid")
            self._resolved_surface_points = np.ascontiguousarray(surface_points)
            self._resolved_surface_labels = np.ascontiguousarray(surface_labels)
            self._observed_points = int(len(surface_points))
        if {
            "lineage_gmm_resolver_labels",
            "lineage_gmm_resolver_instances",
        }.issubset(arrays):
            resolver_labels = np.asarray(
                arrays["lineage_gmm_resolver_labels"], np.uint64
            ).reshape(-1)
            resolver_instances = np.asarray(
                arrays["lineage_gmm_resolver_instances"], np.uint32
            ).reshape(-1)
            if len(resolver_labels) != len(resolver_instances):
                raise ValueError("serialized lineage GMM resolver arrays differ")
            self._resolver = {
                int(label): int(instance)
                for label, instance in zip(resolver_labels, resolver_instances)
                if int(label) > 0 and int(instance) > 0
            }
        self._boundary_observations = {}
        self._boundary_view_projectors = {}
        boundary_required = {
            "lineage_gmm_boundary_keys",
            "lineage_gmm_boundary_view_offsets",
            "lineage_gmm_boundary_views",
        }
        if boundary_required.issubset(arrays):
            boundary_keys = np.asarray(
                arrays["lineage_gmm_boundary_keys"], np.int64
            ).reshape(-1, 3)
            offsets = np.asarray(
                arrays["lineage_gmm_boundary_view_offsets"], np.int64
            ).reshape(-1)
            boundary_views = np.asarray(
                arrays["lineage_gmm_boundary_views"], np.int64
            ).reshape(-1)
            boundary_projectors = arrays.get(
                "lineage_gmm_boundary_view_projectors"
            )
            if boundary_projectors is not None:
                boundary_projectors = np.asarray(
                    boundary_projectors, np.float64
                ).reshape(-1, 6)
                if len(boundary_projectors) != len(boundary_views):
                    raise ValueError(
                        "serialized boundary projectors differ in length"
                    )
            if (
                len(offsets) != len(boundary_keys) + 1
                or len(offsets) == 0
                or int(offsets[0]) != 0
                or int(offsets[-1]) != len(boundary_views)
                or np.any(offsets[1:] < offsets[:-1])
            ):
                raise ValueError("serialized boundary topology offsets are invalid")
            for index, coordinate in enumerate(boundary_keys):
                views_for_key = boundary_views[
                    int(offsets[index]):int(offsets[index + 1])
                ]
                if len(views_for_key):
                    key = tuple(int(value) for value in coordinate)
                    unique_views = sorted(set(int(value) for value in views_for_key))
                    self._boundary_observations[key] = unique_views
                    if boundary_projectors is not None:
                        begin = int(offsets[index])
                        end = int(offsets[index + 1])
                        for view, projector in zip(
                            boundary_views[begin:end],
                            boundary_projectors[begin:end],
                        ):
                            if float(projector[0] + projector[3] + projector[5]) > 0.0:
                                self._boundary_view_projectors[
                                    (key, int(view))
                                ] = np.asarray(projector, np.float64)
            self._refresh_active_boundaries()
        self._model = None
        self._model_revision = -1
        self._incremental_objects = {}
        self._resolved_cell_state = {}
        self._resolved_objects_by_coordinate = {}
        self._last_allocation = {}
        if self.config.incremental:
            self._dirty_coordinates = set(self._coordinate_lineages)
            self._incremental_full_rebuilds += 1
        else:
            self._dirty_coordinates = set()
        self._invalidate()

    def byte_accounting(self) -> int:
        # Keys, first/second moments, point count, view count and last view.
        record_bytes = 4 * 8 + 3 * 8 + 6 * 8 + 4 + 2 + 8
        cell_bytes = int(
            (len(self._cells) + len(self._model_cells)) * record_bytes
        )
        surface_bytes = 0
        if self._resolved_surface_points is not None:
            surface_bytes = int(
                self._resolved_surface_points.nbytes
                + self._resolved_surface_labels.nbytes
            )
        boundary_bytes = int(
            len(self._boundary_observations) * 3 * 8
            + sum(len(values) for values in self._boundary_observations.values()) * 8
            + len(self._boundary_view_projectors) * 6 * 8
        )
        return cell_bytes + surface_bytes + boundary_bytes

    def save_compact_model(self, path: Path) -> Dict[str, object]:
        model = self.model()
        if model is None:
            raise ValueError("cannot serialize an empty lineage GMM")
        return save_model(model, Path(path))

    def statistics(self) -> Dict[str, int]:
        model = self._model if (
            self.config.incremental or self._model_revision == self._revision
        ) else None
        lineage_cells = (
            self._cells if self.config.retain_raw_cells else self._model_cells
        )
        resolved = sum(int(key[0]) in self._resolver for key in lineage_cells)
        boundary_rejected_assignments = 0
        boundary_rejected_merges = 0
        boundary_oriented = 0
        boundary_soft_assignment_avoids = 0
        boundary_soft_assignment_crossings = 0
        boundary_soft_merge_avoids = 0
        boundary_soft_merge_crossings = 0
        boundary_oriented_splits = 0
        for mixture in self._incremental_objects.values():
            boundary = mixture.boundary_statistics()
            boundary_rejected_assignments += boundary["rejected_assignments"]
            boundary_rejected_merges += boundary["rejected_merges"]
            boundary_oriented = max(
                boundary_oriented, boundary["oriented_barriers"]
            )
            boundary_soft_assignment_avoids += boundary[
                "soft_assignment_avoids"
            ]
            boundary_soft_assignment_crossings += boundary[
                "soft_assignment_crossings"
            ]
            boundary_soft_merge_avoids += boundary["soft_merge_avoids"]
            boundary_soft_merge_crossings += boundary["soft_merge_crossings"]
            boundary_oriented_splits += boundary["oriented_splits"]
        return {
            "lineage_gmm_enabled": int(self.enabled),
            "lineage_gmm_cells": int(len(self._cells)),
            "lineage_gmm_incremental_model_cells": int(
                len(self._model_cells)
            ),
            "lineage_gmm_surface_points": int(
                0 if self._resolved_surface_points is None
                else len(self._resolved_surface_points)
            ),
            "lineage_gmm_resolved_cells": int(resolved),
            "lineage_gmm_lineages": int(len({key[0] for key in lineage_cells})),
            "lineage_gmm_objects": int(len(set(self._resolver.values()))),
            "lineage_gmm_observed_points": int(self._observed_points),
            "lineage_gmm_components": int(0 if model is None else model.component_count),
            "lineage_gmm_fits": int(self._fit_count),
            "lineage_gmm_decodes": int(self._decode_count),
            "lineage_gmm_resolver_updates": int(self._resolver_updates),
            "lineage_gmm_resolver_reassignments": int(self._resolver_reassignments),
            "lineage_gmm_final_surface_compactions": int(
                self._final_surface_compactions
            ),
            "lineage_gmm_record_bytes": int(
                0 if model is None else model.records.nbytes
            ),
            "lineage_gmm_bytes_per_component": int(MODEL_RECORD_DTYPE.itemsize),
            "lineage_gmm_weighted_cells": int(self.config.weighted_cells),
            "lineage_gmm_incremental": int(self.config.incremental),
            "lineage_gmm_retain_raw_cells": int(self.config.retain_raw_cells),
            "lineage_gmm_boundary_topology": int(self.config.boundary_topology),
            "lineage_gmm_boundary_oriented_planes": int(
                self.config.boundary_oriented_planes
            ),
            "lineage_gmm_boundary_cells": int(len(self._boundary_observations)),
            "lineage_gmm_boundary_active": int(len(self._active_boundary_points)),
            "lineage_gmm_boundary_active_peak": int(self._boundary_active_peak),
            "lineage_gmm_boundary_observed_points": int(
                self._boundary_observed_points
            ),
            "lineage_gmm_boundary_expirations": int(self._boundary_expirations),
            "lineage_gmm_boundary_rejected_assignments": int(
                boundary_rejected_assignments
            ),
            "lineage_gmm_boundary_rejected_merges": int(
                boundary_rejected_merges
            ),
            "lineage_gmm_boundary_oriented_active": int(boundary_oriented),
            "lineage_gmm_boundary_soft_assignment_avoids": int(
                boundary_soft_assignment_avoids
            ),
            "lineage_gmm_boundary_soft_assignment_crossings": int(
                boundary_soft_assignment_crossings
            ),
            "lineage_gmm_boundary_soft_merge_avoids": int(
                boundary_soft_merge_avoids
            ),
            "lineage_gmm_boundary_soft_merge_crossings": int(
                boundary_soft_merge_crossings
            ),
            "lineage_gmm_boundary_oriented_splits": int(
                boundary_oriented_splits
            ),
            "lineage_gmm_minimum_cell_views_conflicts_only": int(
                self.config.minimum_cell_views_conflicts_only
            ),
            "lineage_gmm_incremental_updates": int(self._incremental_updates),
            "lineage_gmm_incremental_publishes": int(self._incremental_publishes),
            "lineage_gmm_incremental_rebalances": int(self._incremental_rebalances),
            "lineage_gmm_incremental_maintenance_operations": int(
                self._incremental_maintenance_operations
            ),
            "lineage_gmm_incremental_budget_fill_updates": int(
                self.config.budget_fill_updates
            ),
            "lineage_gmm_incremental_budget_catchup_operations": int(
                self._incremental_budget_catchup_operations
            ),
            "lineage_gmm_incremental_budget_target_deficit": int(
                self._incremental_budget_target_deficit
            ),
            "lineage_gmm_incremental_full_rebuilds": int(
                self._incremental_full_rebuilds
            ),
            "lineage_gmm_incremental_cells_touched": int(
                self._incremental_cells_touched
            ),
            "lineage_gmm_incremental_update_us": int(self._incremental_update_us),
            "lineage_gmm_incremental_max_update_us": int(
                self._incremental_max_update_us
            ),
            "lineage_gmm_incremental_conflict_coordinates": int(
                self._incremental_conflict_coordinates
            ),
            "lineage_gmm_incremental_conflict_suppressions": int(
                self._incremental_conflict_suppressions
            ),
            "lineage_gmm_incremental_conflict_view_suppressions": int(
                self._incremental_conflict_view_suppressions
            ),
            "lineage_gmm_incremental_fractional_conflict_cells": int(
                self._incremental_fractional_conflict_cells
            ),
            "lineage_gmm_incremental_fractional_assignments": int(
                self._incremental_fractional_assignments
            ),
            "lineage_gmm_incremental_fractional_mass": float(
                self._incremental_fractional_mass
            ),
        }
