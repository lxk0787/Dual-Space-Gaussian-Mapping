"""Low-dimensional RADSeg evidence compressed into local semantic ellipsoids.

RADSeg's dense language-aligned feature map is consumed at the frame boundary.
Only top-k class IDs, scalar confidence, spatial moments and view counts survive
in the map.  The bank is intentionally separate from object identity: local
semantics can repair a merged object's class surface but cannot merge/split a
track, and free-space support is rejected at the API boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np

from gmmapro.representation.incremental_instance_gmm import (
    IncrementalObjectMixture,
    WeightedSurfaceCell,
)


@dataclass(frozen=True)
class SparseRADSegModeConfig:
    enabled: bool = False
    voxel_m: float = 0.04
    minimum_confidence: float = 0.25
    minimum_views: int = 2
    effective_view_cap: int = 8
    minimum_cells_per_mode: int = 4
    maximum_modes_per_object_class: int = 8
    covariance_floor_m: float = 0.01
    support_sigma: float = 2.5
    override_minimum_score: float = 0.55
    override_margin: float = 0.15
    decode_policy: str = "legacy_max"
    override_minimum_posterior: float = 0.50
    override_bayes_factor: float = 5.0

    def __post_init__(self) -> None:
        if self.voxel_m <= 0.0 or self.covariance_floor_m <= 0.0:
            raise ValueError("semantic mode spatial scales must be positive")
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("semantic confidence must be in [0, 1]")
        if self.minimum_views <= 0 or self.effective_view_cap <= 0:
            raise ValueError("semantic mode view counts must be positive")
        if self.minimum_cells_per_mode < 2:
            raise ValueError("semantic mode needs at least two cells")
        if self.maximum_modes_per_object_class <= 0 or self.support_sigma <= 0.0:
            raise ValueError("invalid semantic mode budget/support")
        if self.override_minimum_score < 0.0 or self.override_margin < 0.0:
            raise ValueError("invalid semantic override gate")
        if self.decode_policy not in ("legacy_max", "confidence_bayes"):
            raise ValueError("unknown sparse semantic decode policy")
        if not 0.0 <= self.override_minimum_posterior <= 1.0:
            raise ValueError("semantic posterior gate must be in [0, 1]")
        if self.override_bayes_factor < 1.0:
            raise ValueError("semantic Bayes factor must be at least one")


class SparseRADSegModeBank:
    """Causal top-k class evidence represented by object-local ellipsoids."""

    def __init__(
        self, config: SparseRADSegModeConfig = SparseRADSegModeConfig()
    ) -> None:
        self.config = config
        # (object, class, ix, iy, iz) -> weight, sum xyz, sum outer, views,last
        self._cells: Dict[Tuple[int, int, int, int, int], dict] = {}
        self._mixtures: Dict[Tuple[int, int], IncrementalObjectMixture] = {}
        self._published_cells: set[Tuple[int, int, int, int, int]] = set()
        self._observations = 0
        self._free_rejections = 0
        self._overrides = 0
        self._prior_preservations = 0

    def observe(
        self,
        points_xyz: np.ndarray,
        object_ids: np.ndarray,
        class_ids: np.ndarray,
        confidences: np.ndarray,
        occupied_support: np.ndarray,
        view_key: int,
        detail_mask: np.ndarray | None = None,
    ) -> int:
        """Consume one RADSeg top-k cache without retaining dense features."""
        if not self.config.enabled:
            return 0
        points = np.asarray(points_xyz, np.float64).reshape(-1, 3)
        objects = np.asarray(object_ids, np.uint32).reshape(-1)
        classes = np.asarray(class_ids, np.uint16)
        scores = np.asarray(confidences, np.float64)
        occupied = np.asarray(occupied_support, bool).reshape(-1)
        if classes.ndim == 1:
            classes = classes[:, None]
        if scores.ndim == 1:
            scores = scores[:, None]
        if not (
            len(points) == len(objects) == len(classes) == len(scores)
            == len(occupied)
            and classes.shape == scores.shape
        ):
            raise ValueError("sparse semantic observation shapes differ")
        detail = (
            np.ones(len(points), bool) if detail_mask is None
            else np.asarray(detail_mask, bool).reshape(-1)
        )
        if len(detail) != len(points):
            raise ValueError("semantic detail mask differs in length")
        self._free_rejections += int(np.count_nonzero(~occupied))
        coordinates = np.floor(points / self.config.voxel_m).astype(np.int64)
        frame_groups: Dict[Tuple[int, int, int, int, int], list] = {}
        for row in range(len(points)):
            if (
                not occupied[row] or not detail[row] or objects[row] == 0
                or not np.all(np.isfinite(points[row]))
            ):
                continue
            for rank in range(classes.shape[1]):
                class_id = int(classes[row, rank])
                score = float(scores[row, rank])
                if class_id <= 0 or score < self.config.minimum_confidence:
                    continue
                coordinate = coordinates[row]
                key = (
                    int(objects[row]), class_id,
                    int(coordinate[0]), int(coordinate[1]), int(coordinate[2]),
                )
                frame_groups.setdefault(key, []).append((points[row], score))
        touched = 0
        frame = int(view_key)
        for key in sorted(frame_groups):
            samples = frame_groups[key]
            weights = np.asarray([item[1] for item in samples], np.float64)
            xyz = np.asarray([item[0] for item in samples], np.float64)
            mass = float(np.mean(weights))
            mean = np.average(xyz, axis=0, weights=weights)
            delta = xyz - mean
            covariance = (
                (delta * weights[:, None]).T @ delta / max(np.sum(weights), 1e-12)
            )
            state = self._cells.get(key)
            if state is None:
                state = {"mass": 0.0, "sum": np.zeros(3), "outer": np.zeros((3, 3)),
                         "views": 0, "last": None}
                self._cells[key] = state
            if state["last"] == frame:
                continue
            state["mass"] += mass
            state["sum"] += mass * mean
            state["outer"] += mass * (covariance + np.outer(mean, mean))
            state["views"] += 1
            state["last"] = frame
            self._observations += 1
            if state["views"] < self.config.minimum_views:
                continue
            object_class = (key[0], key[1])
            mixture = self._mixtures.setdefault(
                object_class,
                IncrementalObjectMixture(
                    minimum_cells=self.config.minimum_cells_per_mode,
                    split_refinement_steps=2,
                ),
            )
            total = max(float(state["mass"]), 1e-12)
            cell_mean = state["sum"] / total
            cell_covariance = state["outer"] / total - np.outer(cell_mean, cell_mean)
            cell_covariance = 0.5 * (cell_covariance + cell_covariance.T)
            confidence = min(
                self.config.effective_view_cap, int(state["views"])
            ) * total / max(1, int(state["views"]))
            coordinate_key = key[2:]
            mixture.upsert(
                coordinate_key,
                WeightedSurfaceCell(cell_mean, cell_covariance, confidence),
            )
            self._published_cells.add(key)
            capacity = max(
                1, mixture.cell_count // self.config.minimum_cells_per_mode
            )
            mixture.set_target(min(
                self.config.maximum_modes_per_object_class, capacity
            ))
            touched += 1
        return touched

    @staticmethod
    def _covariance(record) -> np.ndarray:
        upper = np.asarray(record["covariance_upper"], np.float64)
        covariance = np.asarray([
            [upper[0], upper[1], upper[2]],
            [upper[1], upper[3], upper[4]],
            [upper[2], upper[4], upper[5]],
        ])
        # ``IncrementalObjectMixture.records`` already applies the configured
        # floor; adding it again would make local modes artificially broad.
        return covariance

    def decode(
        self,
        points_xyz: np.ndarray,
        object_ids: np.ndarray,
        object_class_labels: Mapping[int, int],
    ) -> np.ndarray:
        points = np.asarray(points_xyz, np.float64).reshape(-1, 3)
        objects = np.asarray(object_ids, np.uint32).reshape(-1)
        if len(points) != len(objects):
            raise ValueError("semantic decode points and objects differ")
        output = np.asarray([
            int(object_class_labels.get(int(value), 0)) for value in objects
        ], np.uint16)
        reliability_samples: Dict[Tuple[int, int], list[float]] = {}
        for key, state in sorted(self._cells.items()):
            views = int(state["views"])
            if views < self.config.minimum_views:
                continue
            # Confidence averaged inside one spatial cell, multiplied by a
            # capped independent-view count.  Averaging these values over the
            # class keeps a thin class from losing merely because it covers
            # fewer cells, while persistent evidence remains stronger than a
            # one-view false positive.
            reliability_samples.setdefault((key[0], key[1]), []).append(
                min(self.config.effective_view_cap, views)
                * float(state["mass"]) / max(views, 1)
            )
        class_reliability = {
            key: float(np.mean(values))
            for key, values in reliability_samples.items() if values
        }
        modes_by_object: Dict[int, list] = {}
        for (object_id, class_id), mixture in sorted(self._mixtures.items()):
            for record in mixture.records(class_id, self.config.covariance_floor_m):
                covariance = self._covariance(record)
                modes_by_object.setdefault(object_id, []).append((
                    class_id,
                    np.asarray(record["mean"], np.float64),
                    np.linalg.inv(covariance),
                    float(record["weight"])
                    * class_reliability.get((object_id, class_id), 0.0),
                ))
        support2 = float(self.config.support_sigma) ** 2
        # The common evaluation surface contains hundreds of thousands of
        # points.  Scalar Python point×mode loops made this offline decode take
        # minutes.  Group once by object and evaluate each small local mode bank
        # in bounded NumPy chunks; this is the identical top-class/max-mode rule.
        order = np.argsort(objects, kind="stable")
        ordered_objects = objects[order]
        chunk_size = 16384
        overrides = 0
        for object_id, candidates in sorted(modes_by_object.items()):
            first = int(np.searchsorted(ordered_objects, object_id, side="left"))
            last = int(np.searchsorted(ordered_objects, object_id, side="right"))
            if first == last:
                continue
            indices = order[first:last]
            class_values = np.asarray(sorted({item[0] for item in candidates}), np.uint16)
            mode_classes = np.asarray([item[0] for item in candidates], np.uint16)
            means = np.asarray([item[1] for item in candidates], np.float64)
            inverses = np.asarray([item[2] for item in candidates], np.float64)
            weights = np.asarray([item[3] for item in candidates], np.float64)
            weights /= max(float(np.sum(weights)), 1.0e-12)
            base_class = int(object_class_labels.get(int(object_id), 0))
            for chunk_start in range(0, len(indices), chunk_size):
                selected = indices[chunk_start:chunk_start + chunk_size]
                delta = points[selected, None, :] - means[None, :, :]
                mahalanobis2 = np.einsum(
                    "nki,kij,nkj->nk", delta, inverses, delta, optimize=True
                )
                mode_scores = np.where(
                    mahalanobis2 <= support2,
                    np.exp(-0.5 * mahalanobis2),
                    0.0,
                )
                if self.config.decode_policy == "legacy_max":
                    class_scores = np.column_stack([
                        np.max(mode_scores[:, mode_classes == class_id], axis=1)
                        for class_id in class_values
                    ])
                else:
                    # Confidence-weighted object-local mixture evidence.  The
                    # normalization makes the posterior invariant to how many
                    # times an object was visible while retaining the relative
                    # confidence and spatial support of its class modes.
                    weighted = mode_scores * weights[None, :]
                    class_scores = np.column_stack([
                        np.sum(weighted[:, mode_classes == class_id], axis=1)
                        for class_id in class_values
                    ])
                winner_columns = np.argmax(class_scores, axis=1)
                winner_scores = class_scores[
                    np.arange(len(selected)), winner_columns
                ]
                winners = class_values[winner_columns]
                if self.config.decode_policy == "legacy_max":
                    runner_up = (
                        np.partition(class_scores, -2, axis=1)[:, -2]
                        if len(class_values) > 1 else np.zeros(len(selected))
                    )
                    update = (
                        (winner_scores >= self.config.override_minimum_score)
                        & (winner_scores - runner_up >= self.config.override_margin)
                        & (winners != output[selected])
                    )
                else:
                    total_scores = np.sum(class_scores, axis=1)
                    posterior = winner_scores / np.maximum(total_scores, 1.0e-12)
                    base_column = int(np.searchsorted(class_values, base_class))
                    base_present = (
                        base_column < len(class_values)
                        and int(class_values[base_column]) == base_class
                    )
                    base_scores = (
                        class_scores[:, base_column]
                        if base_present else np.zeros(len(selected), np.float64)
                    )
                    # Spatial support is kept separate from semantic evidence:
                    # a tiny, high-confidence mode cannot affect remote points,
                    # and a broad low-confidence mode cannot beat the OVI prior.
                    peak_support = np.max(mode_scores, axis=1)
                    update = (
                        (peak_support >= self.config.override_minimum_score)
                        & (posterior >= self.config.override_minimum_posterior)
                        & (
                            winner_scores
                            >= self.config.override_bayes_factor
                            * np.maximum(base_scores, 1.0e-12)
                        )
                        & (winners != output[selected])
                    )
                    self._prior_preservations += int(np.count_nonzero(
                        (winners != output[selected]) & ~update
                    ))
                output[selected[update]] = winners[update]
                overrides += int(np.count_nonzero(update))
        self._overrides += overrides
        return output

    def to_arrays(self) -> Dict[str, np.ndarray]:
        """Serialize sufficient statistics; dense language features never enter."""
        keys = sorted(self._cells)
        return {
            "semantic_mode_enabled": np.asarray([self.config.enabled], np.uint8),
            "semantic_mode_config_floats": np.asarray([
                self.config.voxel_m,
                self.config.minimum_confidence,
                self.config.covariance_floor_m,
                self.config.support_sigma,
                self.config.override_minimum_score,
                self.config.override_margin,
                self.config.override_minimum_posterior,
                self.config.override_bayes_factor,
            ], np.float64),
            "semantic_mode_config_ints": np.asarray([
                self.config.minimum_views,
                self.config.effective_view_cap,
                self.config.minimum_cells_per_mode,
                self.config.maximum_modes_per_object_class,
                int(self.config.decode_policy == "confidence_bayes"),
            ], np.int64),
            "semantic_mode_cell_keys": np.asarray(keys, np.int64).reshape(-1, 5),
            "semantic_mode_cell_mass": np.asarray(
                [self._cells[key]["mass"] for key in keys], np.float64
            ),
            "semantic_mode_cell_sums": np.asarray(
                [self._cells[key]["sum"] for key in keys], np.float64
            ).reshape(-1, 3),
            "semantic_mode_cell_outers": np.asarray(
                [self._cells[key]["outer"] for key in keys], np.float64
            ).reshape(-1, 3, 3),
            "semantic_mode_cell_views": np.asarray(
                [self._cells[key]["views"] for key in keys], np.uint32
            ),
            "semantic_mode_cell_last_views": np.asarray(
                [self._cells[key]["last"] for key in keys], np.int64
            ),
            "semantic_mode_observation_count": np.asarray(
                [self._observations], np.uint64
            ),
            "semantic_mode_free_rejection_count": np.asarray(
                [self._free_rejections], np.uint64
            ),
        }

    def load_arrays(self, arrays: Mapping[str, np.ndarray]) -> None:
        required = {
            "semantic_mode_cell_keys", "semantic_mode_cell_mass",
            "semantic_mode_cell_sums", "semantic_mode_cell_outers",
            "semantic_mode_cell_views", "semantic_mode_cell_last_views",
        }
        if not required.issubset(arrays):
            return
        keys = np.asarray(arrays["semantic_mode_cell_keys"], np.int64).reshape(-1, 5)
        masses = np.asarray(arrays["semantic_mode_cell_mass"], np.float64)
        sums = np.asarray(arrays["semantic_mode_cell_sums"], np.float64).reshape(-1, 3)
        outers = np.asarray(
            arrays["semantic_mode_cell_outers"], np.float64
        ).reshape(-1, 3, 3)
        views = np.asarray(arrays["semantic_mode_cell_views"], np.uint32)
        last = np.asarray(arrays["semantic_mode_cell_last_views"], np.int64)
        if len({len(keys), len(masses), len(sums), len(outers), len(views), len(last)}) != 1:
            raise ValueError("serialized semantic-mode arrays differ in length")
        if len(keys) and (
            np.any(keys[:, :2] <= 0) or np.any(masses <= 0.0)
            or np.any(~np.isfinite(sums)) or np.any(~np.isfinite(outers))
        ):
            raise ValueError("invalid serialized semantic-mode state")
        self._cells = {}
        self._mixtures = {}
        self._published_cells = set()
        for key_array, mass, total, outer, view_count, last_view in zip(
            keys, masses, sums, outers, views, last
        ):
            key = tuple(int(value) for value in key_array)
            self._cells[key] = {
                "mass": float(mass), "sum": total.copy(), "outer": outer.copy(),
                "views": int(view_count), "last": int(last_view),
            }
            if int(view_count) < self.config.minimum_views:
                continue
            object_class = (key[0], key[1])
            mixture = self._mixtures.setdefault(
                object_class,
                IncrementalObjectMixture(
                    minimum_cells=self.config.minimum_cells_per_mode,
                    split_refinement_steps=2,
                ),
            )
            mean = total / float(mass)
            covariance = outer / float(mass) - np.outer(mean, mean)
            covariance = 0.5 * (covariance + covariance.T)
            confidence = min(
                self.config.effective_view_cap, int(view_count)
            ) * float(mass) / max(1, int(view_count))
            mixture.upsert(
                key[2:], WeightedSurfaceCell(mean, covariance, confidence)
            )
            self._published_cells.add(key)
        for mixture in self._mixtures.values():
            capacity = max(1, mixture.cell_count // self.config.minimum_cells_per_mode)
            mixture.set_target(min(self.config.maximum_modes_per_object_class, capacity))
        self._observations = int(np.asarray(
            arrays.get("semantic_mode_observation_count", [len(keys)])
        ).reshape(-1)[0])
        self._free_rejections = int(np.asarray(
            arrays.get("semantic_mode_free_rejection_count", [0])
        ).reshape(-1)[0])
        self._overrides = 0
        self._prior_preservations = 0

    def byte_accounting(self) -> int:
        return int(sum(value.nbytes for value in self.to_arrays().values()))

    def statistics(self) -> Dict[str, int]:
        return {
            "semantic_mode_cells": len(self._cells),
            "semantic_mode_published_cells": len(self._published_cells),
            "semantic_mode_object_classes": len(self._mixtures),
            "semantic_mode_components": sum(
                mixture.component_count for mixture in self._mixtures.values()
            ),
            "semantic_mode_observations": self._observations,
            "semantic_mode_free_rejections": self._free_rejections,
            "semantic_mode_overrides": self._overrides,
            "semantic_mode_prior_preservations": self._prior_preservations,
        }
