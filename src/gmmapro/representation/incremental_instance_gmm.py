"""Deterministic object-local incremental Gaussian mixtures.

The online representation is updated from weighted surface-cell deltas.  It
never replays the complete scene coreset: a changed cell updates one component
and a validity/identity change touches only the affected object-local cells.
Global component apportionment is deliberately low frequency; publishing is an
O(K) immutable buffer swap and is safe for concurrent readers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from gmmapro.evaluation.gmm_compression import MODEL_RECORD_DTYPE


@dataclass(frozen=True)
class WeightedSurfaceCell:
    mean: np.ndarray
    covariance: np.ndarray
    weight: float
    # Geometric confidence before multiplying by the categorical identity
    # responsibility.  Keeping this scalar separate lets the decoder recover
    # E[p(instance | observations)] for a component without storing a dense
    # feature or language vector per Gaussian.
    reference_weight: Optional[float] = None

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, np.float64).reshape(3)
        covariance = np.asarray(self.covariance, np.float64).reshape(3, 3)
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
            raise ValueError("surface-cell statistics must be finite")
        if float(self.weight) <= 0.0:
            raise ValueError("surface-cell weight must be positive")
        reference_weight = (
            float(self.weight)
            if self.reference_weight is None
            else float(self.reference_weight)
        )
        if not np.isfinite(reference_weight) or reference_weight <= 0.0:
            raise ValueError("surface-cell reference weight must be positive")
        if float(self.weight) > reference_weight + 1.0e-12:
            raise ValueError(
                "surface-cell identity weight cannot exceed its reference weight"
            )
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", 0.5 * (covariance + covariance.T))
        object.__setattr__(self, "weight", float(self.weight))
        object.__setattr__(self, "reference_weight", reference_weight)


class _OnlineComponent:
    def __init__(self, component_id: int) -> None:
        self.component_id = int(component_id)
        self.members: Dict[Hashable, WeightedSurfaceCell] = {}
        self.mass = 0.0
        self.reference_mass = 0.0
        self.sum_xyz = np.zeros(3, np.float64)
        self.sum_outer = np.zeros((3, 3), np.float64)

    def add(self, key: Hashable, cell: WeightedSurfaceCell) -> None:
        if key in self.members:
            raise KeyError("cell already belongs to component")
        self.members[key] = cell
        self.mass += cell.weight
        self.reference_mass += float(cell.reference_weight)
        self.sum_xyz += cell.weight * cell.mean
        self.sum_outer += cell.weight * (
            cell.covariance + np.outer(cell.mean, cell.mean)
        )

    def remove(self, key: Hashable) -> None:
        cell = self.members.pop(key)
        self.mass -= cell.weight
        self.reference_mass -= float(cell.reference_weight)
        self.sum_xyz -= cell.weight * cell.mean
        self.sum_outer -= cell.weight * (
            cell.covariance + np.outer(cell.mean, cell.mean)
        )
        if not self.members:
            self.mass = 0.0
            self.reference_mass = 0.0
            self.sum_xyz.fill(0.0)
            self.sum_outer.fill(0.0)

    def replace(self, key: Hashable, cell: WeightedSurfaceCell) -> None:
        previous = self.members[key]
        self.members[key] = cell
        self.mass += cell.weight - previous.weight
        self.reference_mass += (
            float(cell.reference_weight) - float(previous.reference_weight)
        )
        self.sum_xyz += cell.weight * cell.mean - previous.weight * previous.mean
        self.sum_outer += cell.weight * (
            cell.covariance + np.outer(cell.mean, cell.mean)
        ) - previous.weight * (
            previous.covariance + np.outer(previous.mean, previous.mean)
        )

    @property
    def mean(self) -> np.ndarray:
        if self.mass <= 0.0:
            return np.zeros(3, np.float64)
        return self.sum_xyz / self.mass

    @property
    def raw_covariance(self) -> np.ndarray:
        if self.mass <= 0.0:
            return np.zeros((3, 3), np.float64)
        mean = self.mean
        covariance = self.sum_outer / self.mass - np.outer(mean, mean)
        return 0.5 * (covariance + covariance.T)

    @property
    def distortion(self) -> float:
        return float(self.mass * max(0.0, np.trace(self.raw_covariance)))


class IncrementalObjectMixture:
    """Fixed-target online moment mixture for one immutable object identity."""

    def __init__(
        self,
        minimum_cells: int = 8,
        split_refinement_steps: int = 0,
        boundary_barrier_radius_m: float = 0.0,
        boundary_plane_side_epsilon_m: float = 0.0,
        boundary_crossing_penalty: float = 0.0,
        boundary_oriented_splits: bool = False,
        boundary_soft_assignments: bool = True,
        shape_merge_weight: float = 0.0,
    ) -> None:
        if minimum_cells < 2:
            raise ValueError("minimum_cells must be at least two")
        if split_refinement_steps < 0:
            raise ValueError("split_refinement_steps cannot be negative")
        if boundary_barrier_radius_m < 0.0:
            raise ValueError("boundary barrier radius cannot be negative")
        if boundary_plane_side_epsilon_m < 0.0:
            raise ValueError("boundary plane side epsilon cannot be negative")
        if boundary_crossing_penalty < 0.0:
            raise ValueError("boundary crossing penalty cannot be negative")
        if not np.isfinite(shape_merge_weight) or shape_merge_weight < 0.0:
            raise ValueError("shape merge weight must be finite and nonnegative")
        self.shape_merge_weight = float(shape_merge_weight)
        self.minimum_cells = int(minimum_cells)
        self.split_refinement_steps = int(split_refinement_steps)
        self._components: List[_OnlineComponent] = []
        self._component_index: Dict[int, _OnlineComponent] = {}
        self._membership: Dict[Hashable, int] = {}
        self._next_component_id = 1
        self._target = 1
        self._component_tree: Optional[cKDTree] = None
        self._component_tree_ids = np.empty(0, np.int64)
        # Component means change when members are added, replaced, or removed.
        # We intentionally keep one frozen nearest-neighbor shortlist within an
        # update batch, but it must not leak into the next frame.  This flag is
        # set immediately after a moment mutation and consumed at the next
        # explicit batch boundary, including after an interrupted update.
        self._component_tree_moments_dirty = False
        # Persistent CropFormer boundaries are negative topology evidence, not
        # geometry.  They stop an object-local Gaussian merge from taking a
        # shortcut through a different 2-D entity (for example, a sofa around
        # a backpack) while the positive surface remains a union of ordinary
        # adaptive Gaussians.  No appearance or language feature is stored.
        self._boundary_barrier_radius_m = float(boundary_barrier_radius_m)
        self._boundary_plane_side_epsilon_m = float(
            boundary_plane_side_epsilon_m
        )
        self._boundary_crossing_penalty = float(boundary_crossing_penalty)
        self._boundary_oriented_splits = bool(boundary_oriented_splits)
        self._boundary_soft_assignments = bool(boundary_soft_assignments)
        self._boundary_barriers = np.empty((0, 3), np.float64)
        self._boundary_normals = np.empty((0, 3), np.float64)
        self._boundary_strengths = np.empty(0, np.float64)
        self._boundary_tree: Optional[cKDTree] = None
        self._boundary_rejected_assignments = 0
        self._boundary_rejected_merges = 0
        self._boundary_soft_assignment_avoids = 0
        self._boundary_soft_assignment_crossings = 0
        self._boundary_soft_merge_avoids = 0
        self._boundary_soft_merge_crossings = 0
        self._boundary_oriented_split_count = 0

    def set_boundary_barriers(
        self,
        points_xyz: np.ndarray,
        shared_tree: Optional[cKDTree] = None,
        normals_xyz: Optional[np.ndarray] = None,
        strengths: Optional[np.ndarray] = None,
    ) -> None:
        """Replace the active, world-frame negative topology coreset.

        The caller owns cross-view activation and rollback.  Sorting and
        deduplication make the geometric decisions independent of ingestion
        order and keep the short segment queries deterministic.
        """
        points = np.asarray(points_xyz, np.float64).reshape(-1, 3)
        if shared_tree is None:
            finite = np.all(np.isfinite(points), axis=1)
            points = points[finite]
            if len(points):
                points = np.unique(points, axis=0)
        # The lineage bank owns the shared array/tree and already constructs
        # both from finite sorted unique voxel keys.  Revalidating/re-running
        # np.unique once per dirty cell made the same negative coreset
        # O(dirty cells * barriers), despite every call sharing one tree.
        self._boundary_barriers = np.ascontiguousarray(points)
        if normals_xyz is None:
            self._boundary_normals = np.empty((0, 3), np.float64)
            self._boundary_strengths = np.empty(0, np.float64)
        else:
            normals = np.asarray(normals_xyz, np.float64).reshape(-1, 3)
            if len(normals) != len(points):
                raise ValueError("boundary points and normals differ in length")
            lengths = np.linalg.norm(normals, axis=1)
            if np.any(~np.isfinite(normals)) or np.any(lengths <= 1.0e-12):
                raise ValueError("boundary normals must be finite and nonzero")
            self._boundary_normals = np.ascontiguousarray(
                normals / lengths[:, None]
            )
            if strengths is None:
                values = np.ones(len(points), np.float64)
            else:
                values = np.asarray(strengths, np.float64).reshape(-1)
                if len(values) != len(points):
                    raise ValueError(
                        "boundary points and strengths differ in length"
                    )
                if np.any(~np.isfinite(values)) or np.any(
                    (values < 0.0) | (values > 1.0)
                ):
                    raise ValueError("boundary strengths must be in [0, 1]")
            self._boundary_strengths = np.ascontiguousarray(values)
        self._boundary_tree = (
            shared_tree if shared_tree is not None
            else cKDTree(points) if len(points) else None
        )

    def _segment_boundary_score(
        self, left: np.ndarray, right: np.ndarray
    ) -> float:
        if self._boundary_tree is None or self._boundary_barrier_radius_m <= 0.0:
            return 0.0
        left = np.asarray(left, np.float64).reshape(3)
        right = np.asarray(right, np.float64).reshape(3)
        distance = float(np.linalg.norm(right - left))
        if distance <= self._boundary_barrier_radius_m:
            return 0.0
        # Sampling at half the barrier radius bounds the maximum distance from
        # any point on the segment to a tested point by radius/4.  Endpoints
        # are excluded: a component may touch a visual boundary, but may not
        # bridge across it.
        samples = max(
            3,
            int(np.ceil(2.0 * distance / self._boundary_barrier_radius_m)) + 1,
        )
        fractions = np.linspace(0.0, 1.0, samples, dtype=np.float64)[1:-1]
        query = left[None, :] + fractions[:, None] * (right - left)[None, :]
        if len(self._boundary_normals) != len(self._boundary_barriers):
            distances, _ = self._boundary_tree.query(query, k=1)
            return float(bool(np.any(
                np.asarray(distances) <= self._boundary_barrier_radius_m
            )))

        # A radial point barrier mistakes a segment running alongside a seam
        # for a crossing.  The oriented version first obtains the short local
        # candidate set, then requires the two endpoints to lie on opposite
        # sides of the observed cut plane.  The intersection must also fall
        # inside the local support disc around the boundary sample.
        neighborhoods = self._boundary_tree.query_ball_point(
            query, r=self._boundary_barrier_radius_m
        )
        candidates = sorted({
            int(index) for neighborhood in neighborhoods for index in neighborhood
        })
        if not candidates:
            return 0.0
        epsilon = self._boundary_plane_side_epsilon_m
        best = 0.0
        direction = right - left
        for index in candidates:
            center = self._boundary_barriers[index]
            normal = self._boundary_normals[index]
            left_side = float(np.dot(left - center, normal))
            right_side = float(np.dot(right - center, normal))
            if not (
                (left_side < -epsilon and right_side > epsilon)
                or (right_side < -epsilon and left_side > epsilon)
            ):
                continue
            denominator = left_side - right_side
            if abs(denominator) <= 1.0e-12:
                continue
            fraction = left_side / denominator
            if not 0.0 < fraction < 1.0:
                continue
            intersection = left + fraction * direction
            lateral = intersection - center
            lateral -= float(np.dot(lateral, normal)) * normal
            if float(np.linalg.norm(lateral)) > self._boundary_barrier_radius_m:
                continue
            best = max(best, float(self._boundary_strengths[index]))
        return best

    def _segment_crosses_boundary(
        self, left: np.ndarray, right: np.ndarray
    ) -> bool:
        return self._segment_boundary_score(left, right) > 0.0

    def _invalidate_component_tree(self) -> None:
        self._component_tree = None
        self._component_tree_ids = np.empty(0, np.int64)
        self._component_tree_moments_dirty = False

    def _mark_component_tree_moments_dirty(self) -> None:
        # No work is needed when there is no materialized index: the next query
        # will already build from current means.
        if self._component_tree is not None:
            self._component_tree_moments_dirty = True

    def begin_update_batch(self) -> bool:
        """Refresh a mean-stale index once at the next frame boundary.

        Assignments inside one batch deliberately share a frozen KD-tree
        shortlist and are therefore approximate as component moments move.  A
        mutation marks that shortlist dirty immediately; beginning the next
        batch drops it and the first subsequent query rebuilds lazily from the
        current means.  Calling this at batch start, rather than only after a
        successful batch, also recovers safely from interrupted callers.
        """
        refresh = bool(self._component_tree_moments_dirty)
        if refresh:
            self._invalidate_component_tree()
        return refresh

    @property
    def cell_count(self) -> int:
        return len(self._membership)

    @property
    def component_count(self) -> int:
        return len(self._components)

    @property
    def target_component_count(self) -> int:
        return int(self._target)

    @property
    def effective_mass(self) -> float:
        return float(sum(component.mass for component in self._components))

    def _new_component(self) -> _OnlineComponent:
        component = _OnlineComponent(self._next_component_id)
        self._next_component_id += 1
        self._component_index[component.component_id] = component
        self._invalidate_component_tree()
        return component

    def _component_by_id(self, component_id: int) -> _OnlineComponent:
        return self._component_index[int(component_id)]

    def _discard_component(self, component: _OnlineComponent) -> None:
        self._components.remove(component)
        self._component_index.pop(component.component_id, None)
        self._invalidate_component_tree()

    def _nearest_component_id(self, mean: np.ndarray) -> Optional[int]:
        if self._component_tree is None:
            ordered = sorted(self._components, key=lambda item: item.component_id)
            self._component_tree_ids = np.asarray(
                [item.component_id for item in ordered], np.int64
            )
            self._component_tree = cKDTree(np.asarray([
                item.mean for item in ordered
            ], np.float64))
        candidates = min(8, len(self._component_tree_ids))
        _, indices = self._component_tree.query(mean, k=candidates)
        indices = np.asarray(indices, np.int64).reshape(-1)
        ids = self._component_tree_ids[indices]
        # Re-evaluate the short list against current online means.  The tree is
        # intentionally retained across moment-only updates within a frame;
        # component structure changes invalidate it.
        scored = [
            (
                float(np.sum((mean - self._component_by_id(int(value)).mean) ** 2)),
                int(value),
            )
            for value in ids
        ]
        boundary_scored = [
            (
                distance_squared,
                component_id,
                self._segment_boundary_score(
                    mean, self._component_by_id(component_id).mean
                ),
            )
            for distance_squared, component_id in scored
        ]
        if (
            self._boundary_crossing_penalty > 0.0
            and self._boundary_soft_assignments
        ):
            native = min(boundary_scored)
            selected = min(
                boundary_scored,
                key=lambda item: (
                    item[0] * (
                        1.0 + self._boundary_crossing_penalty * item[2]
                    ),
                    item[1],
                ),
            )
            if native[2] > 0.0 and selected[2] == 0.0:
                self._boundary_soft_assignment_avoids += 1
            if selected[2] > 0.0:
                self._boundary_soft_assignment_crossings += 1
            return int(selected[1])
        compatible = [item[:2] for item in boundary_scored if item[2] == 0.0]
        if not compatible:
            self._boundary_rejected_assignments += 1
            return None
        return min(compatible)[1]

    def upsert(self, key: Hashable, cell: WeightedSurfaceCell) -> None:
        previous_id = self._membership.get(key)
        if previous_id is not None:
            previous = self._component_by_id(previous_id)
            # Stable membership prevents small centroid changes from producing
            # frame-to-frame component oscillation.  Moment deltas avoid a
            # remove/reinsert path for every repeatedly visible surface cell.
            previous.replace(key, cell)
            self._mark_component_tree_moments_dirty()
            return
        if not self._components:
            selected = self._new_component()
            self._components.append(selected)
            selected.add(key, cell)
            self._membership[key] = selected.component_id
            return
        selected_id = self._nearest_component_id(cell.mean)
        if selected_id is None:
            selected = self._new_component()
            self._components.append(selected)
            selected.add(key, cell)
            self._membership[key] = selected.component_id
            return
        selected = self._component_by_id(selected_id)
        selected.add(key, cell)
        self._membership[key] = selected.component_id
        self._mark_component_tree_moments_dirty()

    def remove(self, key: Hashable) -> None:
        component_id = self._membership.pop(key, None)
        if component_id is None:
            return
        component = self._component_by_id(component_id)
        component.remove(key)
        if not component.members:
            self._discard_component(component)
        else:
            self._mark_component_tree_moments_dirty()

    @staticmethod
    def _stable_weighted_split(
        component: _OnlineComponent, minimum_cells: int
    ) -> Optional[Tuple[List[Hashable], List[Hashable]]]:
        if len(component.members) < 2 * minimum_cells:
            return None
        covariance = component.raw_covariance
        values, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, int(np.argmax(values))]
        dominant = int(np.argmax(np.abs(axis)))
        if axis[dominant] < 0.0:
            axis = -axis
        ordered = sorted(
            component.members,
            key=lambda key: (
                float(component.members[key].mean @ axis),
                repr(key),
            ),
        )
        weights = np.asarray(
            [component.members[key].weight for key in ordered], np.float64
        )
        cumulative = np.cumsum(weights)
        candidates = np.arange(minimum_cells, len(ordered) - minimum_cells + 1)
        objective = np.abs(cumulative[candidates - 1] - 0.5 * cumulative[-1])
        split = int(candidates[int(np.argmin(objective))])
        return ordered[:split], ordered[split:]

    @staticmethod
    def _refine_weighted_split(
        members: Dict[Hashable, WeightedSurfaceCell],
        left_keys: List[Hashable],
        right_keys: List[Hashable],
        steps: int,
    ) -> Tuple[List[Hashable], List[Hashable]]:
        """Run bounded deterministic weighted two-means after PCA seeding.

        The number of cells on each side remains fixed, so refinement cannot
        violate the minimum-cell capacity used by the global budget allocator.
        Cell weights affect the centers but not the deterministic tie break.
        This is the streaming counterpart of the balanced two-means refinement
        used by the frozen per-instance compression oracle.
        """
        left_size = len(left_keys)
        all_keys = sorted(members, key=repr)
        left = list(left_keys)
        right = list(right_keys)

        def weighted_center(keys: List[Hashable]) -> np.ndarray:
            weights = np.asarray([members[key].weight for key in keys], np.float64)
            means = np.asarray([members[key].mean for key in keys], np.float64)
            return np.average(means, axis=0, weights=weights)

        for _ in range(int(steps)):
            left_center = weighted_center(left)
            right_center = weighted_center(right)
            ranked = sorted(
                all_keys,
                key=lambda key: (
                    float(np.sum((members[key].mean - left_center) ** 2)
                          - np.sum((members[key].mean - right_center) ** 2)),
                    repr(key),
                ),
            )
            next_left = ranked[:left_size]
            next_right = ranked[left_size:]
            if set(next_left) == set(left):
                break
            left, right = next_left, next_right
        return left, right

    def _split_once(self) -> bool:
        candidates = sorted(
            self._components,
            key=lambda component: (-component.distortion, component.component_id),
        )
        for component in candidates:
            partition = self._stable_oriented_boundary_split(component)
            used_boundary = partition is not None
            if partition is None:
                partition = self._stable_weighted_split(
                    component, self.minimum_cells
                )
            if partition is None:
                continue
            left_keys, right_keys = partition
            original = dict(component.members)
            # Refining a cut-plane partition with unconstrained two-means can
            # immediately move members back across the visual seam.  PCA
            # fallback splits retain the existing bounded refinement.
            if not used_boundary:
                left_keys, right_keys = self._refine_weighted_split(
                    original,
                    left_keys,
                    right_keys,
                    self.split_refinement_steps,
                )
            left = self._new_component(); right = self._new_component()
            for key in left_keys:
                left.add(key, original[key]); self._membership[key] = left.component_id
            for key in right_keys:
                right.add(key, original[key]); self._membership[key] = right.component_id
            self._discard_component(component)
            self._components.extend((left, right))
            if used_boundary:
                self._boundary_oriented_split_count += 1
            return True
        return False

    def _stable_oriented_boundary_split(
        self, component: _OnlineComponent
    ) -> Optional[Tuple[List[Hashable], List[Hashable]]]:
        """Split one broad mode along the strongest supported local seam.

        The boundary primitive is finite: a plane is considered only when its
        observed center lies inside the component's spatial extent and its
        support disc touches member cells near the plane.  This prevents a
        remote infinite plane from cutting an unrelated object.  The chosen
        objective is the exact weighted between-group variance reduction,
        scaled by cross-view orientation confidence.
        """
        if (
            not self._boundary_oriented_splits
            or self._boundary_tree is None
            or len(self._boundary_normals) != len(self._boundary_barriers)
            or len(component.members) < 2 * self.minimum_cells
        ):
            return None
        ordered_keys = sorted(component.members, key=repr)
        means = np.asarray(
            [component.members[key].mean for key in ordered_keys], np.float64
        )
        weights = np.asarray(
            [component.members[key].weight for key in ordered_keys], np.float64
        )
        extent = float(np.max(np.linalg.norm(means - component.mean, axis=1)))
        candidates = self._boundary_tree.query_ball_point(
            component.mean, r=extent + self._boundary_barrier_radius_m
        )
        if not candidates:
            return None
        # Bound work for large wall modes while retaining deterministic order:
        # prefer confidence, then proximity, then stable barrier index.
        ranked = sorted(
            (int(index) for index in candidates),
            key=lambda index: (
                -float(self._boundary_strengths[index]),
                float(np.sum(
                    (self._boundary_barriers[index] - component.mean) ** 2
                )),
                index,
            ),
        )[:64]
        epsilon = max(
            self._boundary_plane_side_epsilon_m,
            np.finfo(np.float64).eps,
        )
        best = None
        for index in ranked:
            center = self._boundary_barriers[index]
            normal = self._boundary_normals[index]
            relative = means - center
            signed = relative @ normal
            lateral = relative - signed[:, None] * normal[None, :]
            near_support = (
                (np.abs(signed) <= 2.0 * epsilon)
                & (np.linalg.norm(lateral, axis=1)
                   <= self._boundary_barrier_radius_m)
            )
            if not np.any(near_support):
                continue
            # Points exactly in the uncertainty band are assigned by sign;
            # deterministic zero ties go left.  No cell is dropped.
            left_mask = signed <= 0.0
            right_mask = ~left_mask
            if (
                int(np.count_nonzero(left_mask)) < self.minimum_cells
                or int(np.count_nonzero(right_mask)) < self.minimum_cells
            ):
                continue
            left_weight = float(np.sum(weights[left_mask]))
            right_weight = float(np.sum(weights[right_mask]))
            left_mean = np.average(
                means[left_mask], axis=0, weights=weights[left_mask]
            )
            right_mean = np.average(
                means[right_mask], axis=0, weights=weights[right_mask]
            )
            gain = (
                left_weight * right_weight
                / max(left_weight + right_weight, 1.0e-12)
                * float(np.sum((left_mean - right_mean) ** 2))
            )
            score = gain * float(self._boundary_strengths[index])
            candidate = (-score, index, left_mask)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        if best is None:
            return None
        left_mask = best[2]
        return (
            [key for key, selected in zip(ordered_keys, left_mask) if selected],
            [key for key, selected in zip(ordered_keys, left_mask) if not selected],
        )

    def _ordered_ward_pairs(self):
        """Same scalar arithmetic/tie order, without O(K^2) Python reductions.

        Cache each moment mean once within this immutable ranking call. The
        three-coordinate row reduction and separate multiply/divide operations
        reproduce the original cost, not an approximate nearest-pair shortlist.
        No pair, boundary check, shape term, or merge mutation is removed.
        """
        n=len(self._components)
        if n<2:return []
        means=np.asarray([c.mean for c in self._components],np.float64)
        masses=np.asarray([c.mass for c in self._components],np.float64)
        canonical_ids=[c.component_id for c in self._components]
        ids=np.asarray(canonical_ids,np.int64)
        left,right=np.triu_indices(n,1)
        delta=means[left]-means[right]
        distance=np.sum(delta**2,axis=1)
        cost=(masses[left]*masses[right]/np.maximum(masses[left]+masses[right],1.0e-12))*distance
        low=np.minimum(ids[left],ids[right]);high=np.maximum(ids[left],ids[right])
        # Creation-ordered IDs already make triu enumeration lexicographic.
        # Stable cost sorting then has the exact same ID tie order, with one
        # sort rather than three. Retain the general path for restored states.
        order=np.argsort(cost,kind='stable') if np.all(ids[1:]>ids[:-1]) else np.lexsort((high,low,cost))
        smaller=ids[left]<ids[right]
        low_slot=np.where(smaller,left,right);high_slot=np.where(smaller,right,left)
        # Keep the canonical Python ID objects instead of allocating O(K^2)
        # new PyLongs through int64.tolist(). This matters for thousand-mode
        # wall instances and does not change values, order, or persistent IDs.
        objects=np.asarray(canonical_ids,dtype=object)
        return list(zip(cost[order].tolist(),objects[low_slot[order]].tolist(),objects[high_slot[order]].tolist()))

    def _merge_once(self) -> bool:
        if len(self._components) < 2:
            return False
        ordered_pairs = self._ordered_ward_pairs()
        if self.shape_merge_weight > 0.0:
            # Ward is a lower bound: add the nonnegative covariance term of
            # Gaussian W2. This ranks merges only; moment pooling remains the
            # exact reversible W/S/Q sum, NOT an OT barycenter of sensor errors.
            from gmmapro.core.gaussian_shape import bures_squared, psd_root
            shapes = {}
            best = None
            native_boundary_score = 0.0
            for pair_index, (ward_cost, left_id, right_id) in enumerate(ordered_pairs):
                if best is not None and ward_cost > best[0]:
                    break
                left, right = self._component_by_id(left_id), self._component_by_id(right_id)
                boundary_score = self._segment_boundary_score(left.mean, right.mean)
                if pair_index == 0:
                    native_boundary_score = boundary_score
                if boundary_score and self._boundary_crossing_penalty == 0.0:
                    self._boundary_rejected_merges += 1
                    continue
                for component in (left, right):
                    if component.component_id not in shapes:
                        cov = component.raw_covariance
                        # Raw online moments can have roundoff-sized negative
                        # eigenvalues after subtraction at large coordinates.
                        # Bound cancellation by the operands, not local extent;
                        # A retracted far-away cell can leave cancellation even
                        # after current operands become tiny. Recompute only
                        # this ranking covariance from retained centered cells.
                        values, vectors = np.linalg.eigh(cov)
                        scale = max(np.linalg.norm(component.sum_outer / component.mass),
                                    np.dot(component.mean, component.mean), 1e-12)
                        if values[0] < -64 * np.finfo(float).eps * scale:
                            cells = [component.members[k] for k in sorted(component.members, key=repr)]
                            origin = cells[0].mean
                            total = sum(c.weight for c in cells)
                            center = origin + sum((c.weight*(c.mean-origin) for c in cells), np.zeros(3))/total
                            cov = sum((c.weight*(c.covariance + np.outer(c.mean-center, c.mean-center))
                                       for c in cells), np.zeros((3, 3)))/total
                            # Invalid retained covariance still fails PSD check;
                            # only subtraction error gets the centered fallback.
                            psd_root(cov)
                            values, vectors = np.linalg.eigh(cov)
                        cov = (vectors * np.maximum(values, 0.)) @ vectors.T
                        root = psd_root(cov)
                        shapes[component.component_id] = (root @ root.T, root)
                a, a_root = shapes[left_id]; b, _ = shapes[right_id]
                mass = left.mass * right.mass / max(left.mass + right.mass, 1e-12)
                cost = ward_cost * (1. + self._boundary_crossing_penalty * boundary_score)
                cost += self.shape_merge_weight * mass * bures_squared(a, b, first_root=a_root)
                candidate = (cost, left_id, right_id, boundary_score)
                if best is None or candidate < best:
                    best = candidate
            if best is None:
                return False
            selected = (best[1], best[2])
            if native_boundary_score > 0.0 and best[3] == 0.0:
                self._boundary_soft_merge_avoids += 1
            if best[3] > 0.0:
                self._boundary_soft_merge_crossings += 1
        elif self._boundary_crossing_penalty > 0.0:
            # Exact branch-and-bound: remaining Ward costs lower-bound their
            # non-negative boundary-regularized costs.  Once that bound is no
            # better than the selected candidate, no further plane query can
            # change the optimum.  This normally checks only a handful of
            # pairs rather than O(number_of_components^2) barrier queries.
            best = None
            native_score = 0.0
            for pair_index, (ward_cost, left_id, right_id) in enumerate(
                ordered_pairs
            ):
                if best is not None and ward_cost > best[0]:
                    break
                left = self._component_by_id(left_id)
                right = self._component_by_id(right_id)
                boundary_score = self._segment_boundary_score(
                    left.mean, right.mean
                )
                if pair_index == 0:
                    native_score = boundary_score
                adjusted = ward_cost * (
                    1.0 + self._boundary_crossing_penalty * boundary_score
                )
                candidate = (adjusted, left_id, right_id, boundary_score)
                if best is None or candidate < best:
                    best = candidate
            if best is None:
                return False
            if native_score > 0.0 and best[3] == 0.0:
                self._boundary_soft_merge_avoids += 1
            if best[3] > 0.0:
                self._boundary_soft_merge_crossings += 1
            selected = (best[1], best[2])
        else:
            selected = None
        # Testing every pair against the same KD-tree is unnecessary.  The
        # exact constrained Ward optimum is the first non-crossing candidate
        # in deterministic Ward order, so query barriers lazily in that order.
        if selected is None:
            for _, left_id, right_id in ordered_pairs:
                left = self._component_by_id(left_id)
                right = self._component_by_id(right_id)
                if self._segment_crosses_boundary(left.mean, right.mean):
                    self._boundary_rejected_merges += 1
                    continue
                selected = (left_id, right_id)
                break
        if selected is None:
            return False
        left_id, right_id = selected
        left = self._component_by_id(left_id); right = self._component_by_id(right_id)
        for key in sorted(right.members, key=repr):
            left.add(key, right.members[key]); self._membership[key] = left.component_id
        self._discard_component(right)
        return True

    def set_target(
        self, requested: int, maximum_operations: Optional[int] = None
    ) -> int:
        capacity = max(1, self.cell_count // self.minimum_cells) if self.cell_count else 0
        self._target = min(max(0, int(requested)), capacity)
        return self.advance_target(maximum_operations)

    def advance_target(self, maximum_operations: Optional[int] = None) -> int:
        remaining = (
            None if maximum_operations is None
            else max(0, int(maximum_operations))
        )
        operations = 0
        while (
            len(self._components) < self._target
            and (remaining is None or operations < remaining)
            and self._split_once()
        ):
            operations += 1
        while (
            len(self._components) > self._target
            and (remaining is None or operations < remaining)
            and self._merge_once()
        ):
            operations += 1
        return operations

    def records(
        self,
        label: int,
        covariance_floor_m: float,
        weight_mode: str = "object_mixture",
    ) -> np.ndarray:
        if weight_mode not in {"object_mixture", "responsibility_confidence"}:
            raise ValueError("unknown incremental component weight mode")
        components = sorted(
            self._components,
            key=lambda component: tuple(component.mean.tolist()) + (component.component_id,),
        )
        records = np.empty(len(components), dtype=MODEL_RECORD_DTYPE)
        total_mass = max(self.effective_mass, np.finfo(np.float64).eps)
        floor = float(covariance_floor_m) ** 2
        for index, component in enumerate(components):
            covariance = component.raw_covariance + np.eye(3) * floor
            covariance = 0.5 * (covariance + covariance.T)
            records[index]["label"] = int(label)
            records[index]["count"] = max(1, int(round(component.mass)))
            if weight_mode == "responsibility_confidence":
                # This is an average categorical responsibility, not an object
                # size prior.  Hence a large wall does not automatically beat
                # a small foreground object in a local overlap, while a mode
                # repeatedly claimed by another identity is down-weighted.
                records[index]["weight"] = float(
                    component.mass
                    / max(component.reference_mass, np.finfo(np.float64).eps)
                )
            else:
                records[index]["weight"] = float(component.mass / total_mass)
            records[index]["mean"] = component.mean
            records[index]["covariance_upper"] = np.asarray([
                covariance[0, 0], covariance[0, 1], covariance[0, 2],
                covariance[1, 1], covariance[1, 2], covariance[2, 2],
            ])
        return records

    def keys(self) -> Iterable[Hashable]:
        return self._membership.keys()

    def boundary_statistics(self) -> Dict[str, int]:
        return {
            "active_barriers": int(len(self._boundary_barriers)),
            "oriented_barriers": int(len(self._boundary_normals)),
            "rejected_assignments": int(self._boundary_rejected_assignments),
            "rejected_merges": int(self._boundary_rejected_merges),
            "soft_assignment_avoids": int(
                self._boundary_soft_assignment_avoids
            ),
            "soft_assignment_crossings": int(
                self._boundary_soft_assignment_crossings
            ),
            "soft_merge_avoids": int(self._boundary_soft_merge_avoids),
            "soft_merge_crossings": int(self._boundary_soft_merge_crossings),
            "oriented_splits": int(self._boundary_oriented_split_count),
        }
