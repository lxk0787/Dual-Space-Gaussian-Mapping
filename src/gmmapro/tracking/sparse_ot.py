"""Deterministic sparse entropic transport for entity-to-track assignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SparseTransportConfig:
    temperature: float = 0.05
    iterations: int = 40
    convergence_tolerance: float = 1.0e-7
    birth_score: float = 0.0

    def __post_init__(self) -> None:
        if self.temperature <= 0.0 or self.iterations <= 0:
            raise ValueError("invalid sparse transport solver configuration")
        if self.convergence_tolerance <= 0.0:
            raise ValueError("transport convergence tolerance must be positive")


@dataclass(frozen=True)
class SparseTransportResult:
    assignments: Tuple[int, ...]
    probabilities: Tuple[float, ...]
    edges: int
    iterations: int


class SparseWindowTransport:
    """Transport current entities to tracks summarized over the last K views.

    Only supplied candidate edges are materialized. Private birth columns absorb
    unexplained observations; hardening enforces track capacity one and is
    deterministic under ties.
    """

    def __init__(self, config: SparseTransportConfig = SparseTransportConfig()) -> None:
        self.config = config

    def solve(
        self, candidate_rows: Sequence[Iterable[Tuple[int, float]]],
        track_ids: Sequence[int], lock_threshold: float,
    ) -> SparseTransportResult:
        from scipy.optimize import linear_sum_assignment

        track_ids = tuple(sorted({int(value) for value in track_ids}))
        row_count = len(candidate_rows)
        if row_count == 0:
            return SparseTransportResult((), (), 0, 0)
        track_column = {value: index for index, value in enumerate(track_ids)}
        column_count = len(track_ids) + row_count
        allowed = np.zeros((row_count, column_count), dtype=bool)
        scores = np.full((row_count, column_count), -np.inf, dtype=np.float64)
        edges = 0
        for row, candidates in enumerate(candidate_rows):
            for instance_id, score in sorted(candidates):
                column = track_column.get(int(instance_id))
                if column is None or float(score) < lock_threshold:
                    continue
                allowed[row, column] = True
                scores[row, column] = float(score)
                edges += 1
            birth = len(track_ids) + row
            allowed[row, birth] = True
            scores[row, birth] = float(self.config.birth_score)

        finite_scores = scores[allowed]
        maximum_score = float(np.max(finite_scores)) if len(finite_scores) else 0.0
        plan = np.zeros_like(scores)
        plan[allowed] = np.exp(
            (scores[allowed] - maximum_score) / self.config.temperature
        )
        completed = 0
        for iteration in range(self.config.iterations):
            previous = plan.copy()
            plan /= np.maximum(np.sum(plan, axis=1, keepdims=True), 1.0e-300)
            # Track columns have capacity one. Private birth columns are
            # unbalanced sinks and therefore are never forced to absorb mass.
            track_mass = np.sum(plan[:, :len(track_ids)], axis=0)
            overloaded = track_mass > 1.0
            if np.any(overloaded):
                columns_overloaded = np.flatnonzero(overloaded)
                plan[:, columns_overloaded] /= track_mass[columns_overloaded]
            completed = iteration + 1
            if np.max(np.abs(plan - previous)) < self.config.convergence_tolerance:
                break
        plan /= np.maximum(np.sum(plan, axis=1, keepdims=True), 1.0e-300)
        utility = np.full_like(plan, -1.0e9)
        utility[allowed] = np.log(np.maximum(plan[allowed], 1.0e-300))
        for column in range(len(track_ids)):
            utility[:, column] += (len(track_ids) - column) * 1.0e-12
        selected_rows, selected_columns = linear_sum_assignment(-utility)
        assignments = [0] * row_count
        probabilities = [0.0] * row_count
        for row, column in zip(selected_rows, selected_columns):
            if column < len(track_ids) and allowed[row, column]:
                assignments[int(row)] = track_ids[int(column)]
                probabilities[int(row)] = float(plan[int(row), int(column)])
        return SparseTransportResult(
            tuple(assignments), tuple(probabilities), edges, completed
        )
