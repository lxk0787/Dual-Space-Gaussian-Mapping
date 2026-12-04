"""Deterministic occupied-ellipsoid support queries for outdoor mapping.

The index is intentionally batch-local.  A native GMMap lineage update may
replace component IDs, so retaining an index across snapshots would risk
returning stale IDs.  Query points are indexed once per batch; each occupied
parent then performs a conservative enclosing-sphere broad phase followed by
an exact ellipsoid AABB and Mahalanobis test.

"Exact" here is deliberately snapshot-scoped: the caller remains responsible
for supplying all relevant occupied components.  In particular, this helper
cannot recover a parent omitted by an upstream native R-tree query whose
stored bounds are tighter than the requested support sigma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SupportQueryDiagnostics:
    query_points: int
    input_components: int
    occupied_components: int
    broad_phase_candidates: int
    aabb_candidates: int
    exact_tests: int
    accepted_candidates: int
    assigned_points: int


@dataclass(frozen=True)
class SupportQueryResult:
    component_ids: np.ndarray
    likelihoods: np.ndarray
    second_component_ids: np.ndarray
    second_likelihoods: np.ndarray
    diagnostics: SupportQueryDiagnostics


def _empty_result(point_count: int, input_components: int) -> SupportQueryResult:
    ids = np.zeros(point_count, np.uint64)
    scores = np.zeros(point_count, np.float64)
    return SupportQueryResult(
        component_ids=ids,
        likelihoods=scores,
        second_component_ids=ids.copy(),
        second_likelihoods=scores.copy(),
        diagnostics=SupportQueryDiagnostics(
            query_points=point_count,
            input_components=input_components,
            occupied_components=0,
            broad_phase_candidates=0,
            aabb_candidates=0,
            exact_tests=0,
            accepted_candidates=0,
            assigned_points=0,
        ),
    )


def query_occupied_ellipsoid_support(
    points: np.ndarray,
    components: Sequence[Mapping[str, object]],
    *,
    support_sigma: float,
    covariance_regularizer: float,
    minimum_likelihood: float,
) -> SupportQueryResult:
    """Return deterministic best and distinct runner-up occupied support.

    The query is exact within the configured Mahalanobis support among the
    supplied occupied snapshot.  The broad sphere radius is
    ``support_sigma * sqrt(max_eigenvalue)`` and therefore encloses the
    anisotropic ellipsoid; its axis-aligned bounding box is
    ``mean +/- support_sigma * sqrt(diag(covariance))``.  Both use the same
    regularized covariance as the final Mahalanobis likelihood.

    Missing ``is_free`` is treated as occupied for compatibility with value
    snapshots already filtered by ``query_components(..., occupied=True)``.
    Explicit free records are always excluded.  Duplicate stable IDs are
    rejected because a lineage snapshot must contain exactly one live record
    per ID.
    """

    points = np.asarray(points, np.float64).reshape(-1, 3)
    if support_sigma <= 0.0 or covariance_regularizer <= 0.0:
        raise ValueError("invalid ellipsoid support configuration")
    if minimum_likelihood < 0.0:
        raise ValueError("minimum likelihood must be non-negative")
    if not np.all(np.isfinite(points)):
        raise ValueError("support query points must be finite")

    ordered = sorted(
        (item for item in components if not bool(item.get("is_free", False))),
        key=lambda item: int(item["component_id"]),
    )
    if not len(points) or not ordered:
        return _empty_result(len(points), len(components))

    raw_ids = [int(item["component_id"]) for item in ordered]
    if any(component_id <= 0 for component_id in raw_ids) or len(set(raw_ids)) != len(
        raw_ids
    ):
        raise ValueError("occupied lineage snapshot must have unique positive IDs")
    ids = np.asarray(raw_ids, np.uint64)
    means = np.asarray([item["mean"] for item in ordered], np.float64).reshape(-1, 3)
    covariance = np.asarray(
        [item["covariance"] for item in ordered], np.float64
    ).reshape(-1, 3, 3)
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariance)):
        raise ValueError("occupied component geometry must be finite")

    covariance = 0.5 * (covariance + covariance.transpose(0, 2, 1))
    covariance += np.eye(3, dtype=np.float64)[None] * covariance_regularizer
    eigenvalues = np.linalg.eigvalsh(covariance)
    if np.any(eigenvalues <= 0.0):
        raise ValueError("regularized occupied covariance must be positive definite")
    inverse_covariance = np.linalg.inv(covariance)
    radii = support_sigma * np.sqrt(eigenvalues[:, -1])
    half_extent = support_sigma * np.sqrt(
        np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0.0)
    )

    best_ids = np.zeros(len(points), np.uint64)
    best_scores = np.zeros(len(points), np.float64)
    second_ids = np.zeros(len(points), np.uint64)
    second_scores = np.zeros(len(points), np.float64)
    broad_count = 0
    aabb_count = 0
    exact_count = 0
    accepted_count = 0
    gate = float(support_sigma) ** 2

    # One point index per batch.  Processing parents in stable-ID order makes
    # equal-score selection independent of native snapshot order.
    point_tree = cKDTree(points)
    for component_index, component_id in enumerate(ids):
        radius = np.nextafter(radii[component_index], np.inf)
        rows = np.asarray(
            point_tree.query_ball_point(means[component_index], radius), np.int64
        )
        broad_count += len(rows)
        if not len(rows):
            continue
        lower = np.nextafter(
            means[component_index] - half_extent[component_index], -np.inf
        )
        upper = np.nextafter(
            means[component_index] + half_extent[component_index], np.inf
        )
        inside = np.all(points[rows] >= lower, axis=1)
        inside &= np.all(points[rows] <= upper, axis=1)
        rows = rows[inside]
        aabb_count += len(rows)
        exact_count += len(rows)
        if not len(rows):
            continue

        delta = points[rows] - means[component_index]
        mahalanobis = np.einsum(
            "ni,ij,nj->n", delta, inverse_covariance[component_index], delta
        )
        score = np.exp(-0.5 * mahalanobis)
        accepted = (mahalanobis <= gate) & (score >= minimum_likelihood)
        rows = rows[accepted]
        score = score[accepted]
        accepted_count += len(rows)
        if not len(rows):
            continue

        current_best_ids = best_ids[rows]
        current_best_scores = best_scores[rows]
        better = (score > current_best_scores) | (
            (score == current_best_scores)
            & ((current_best_ids == 0) | (component_id < current_best_ids))
        )

        # Demote the old winner only when it exists.  Each parent ID appears
        # once in the validated snapshot, so the runner-up can never duplicate
        # the current winner.
        demoted_rows = rows[better & (current_best_ids != 0)]
        if len(demoted_rows):
            demoted = better & (current_best_ids != 0)
            second_ids[demoted_rows] = current_best_ids[demoted]
            second_scores[demoted_rows] = current_best_scores[demoted]

        winner_rows = rows[better]
        best_ids[winner_rows] = component_id
        best_scores[winner_rows] = score[better]

        runner = ~better
        if np.any(runner):
            runner_rows = rows[runner]
            runner_scores = score[runner]
            old_second_ids = second_ids[runner_rows]
            old_second_scores = second_scores[runner_rows]
            improve_second = (runner_scores > old_second_scores) | (
                (runner_scores == old_second_scores)
                & ((old_second_ids == 0) | (component_id < old_second_ids))
            )
            update_rows = runner_rows[improve_second]
            second_ids[update_rows] = component_id
            second_scores[update_rows] = runner_scores[improve_second]

    return SupportQueryResult(
        component_ids=best_ids,
        likelihoods=best_scores,
        second_component_ids=second_ids,
        second_likelihoods=second_scores,
        diagnostics=SupportQueryDiagnostics(
            query_points=len(points),
            input_components=len(components),
            occupied_components=len(ordered),
            broad_phase_candidates=broad_count,
            aabb_candidates=aabb_count,
            exact_tests=exact_count,
            accepted_candidates=accepted_count,
            assigned_points=int(np.count_nonzero(best_ids)),
        ),
    )
