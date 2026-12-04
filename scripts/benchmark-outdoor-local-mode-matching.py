#!/usr/bin/env python3
"""Deterministic CPU microbenchmarks for outdoor local-mode hot paths."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap


class _NativeMap:
    def __init__(self):
        self.events = []

    def drain_lineage_events(self):
        events, self.events = self.events, []
        return events

    def component_statistics(self):
        return {"occupied_components": 0, "free_components": 0}


class _ScalarReferenceMap(GaussianSemanticMap):
    """Executable reference matching loop from before batched solves."""

    def _best_local_mode_match(
        self,
        parent_component_id,
        class_id,
        weight,
        coordinate_sum,
        outer_sum,
        center,
        mode_moment_cache=None,
    ):
        candidates = self._candidate_local_modes(
            parent_component_id,
            class_id,
            center,
            mode_moment_cache=mode_moment_cache,
        )
        incoming_moments = None
        if candidates:
            incoming_moments = self._incoming_mode_moments(
                weight, coordinate_sum, outer_sum, center
            )
        matches = []
        for mode in candidates:
            mahalanobis, distance = self._mode_match_distance(
                mode,
                weight,
                coordinate_sum,
                outer_sum,
                incoming_moments=incoming_moments,
                mode_moment_cache=mode_moment_cache,
            )
            if (
                mahalanobis <= self.config.mode_match_sigma**2
                and distance <= self.config.mode_match_max_distance_m
            ):
                matches.append((mahalanobis, distance, mode.mode_id, mode))
        return min(matches, key=lambda item: item[:3])[3] if matches else None


class _LegacyReparentMap(GaussianSemanticMap):
    """Executable reference for the old deindex/recompute/reindex path."""

    def _reparent_local_mode(self, mode, parent_component_id):
        self._deindex_mode(mode.mode_id)
        mode.parent_component_id = int(parent_component_id)
        mode.revision += 1
        self._index_mode(mode)


def _statistics(points, weights):
    points = np.asarray(points, np.float64)
    weights = np.asarray(weights, np.float64)
    return (
        float(np.sum(weights)),
        np.sum(points * weights[:, None], axis=0),
        np.einsum("ni,nj,n->ij", points, points, weights),
    )


def _new_match_map(map_type, candidate_count):
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_match_max_distance_m=4.0,
        mode_max_per_component_class=max(128, candidate_count),
    )
    mapper = map_type(_NativeMap(), config)
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    for index in range(candidate_count):
        x = 0.02 * index
        statistics = _statistics(
            [[x, 0.0, 2.0], [x + 0.05, 0.03, 2.01]], [0.8, 1.2]
        )
        mapper._create_local_mode(10, 1, *statistics, index, camera)
    return mapper


def _time_matching(mapper, incoming, center, repetitions, trials):
    selected = []
    elapsed = []
    for _ in range(trials):
        start = time.perf_counter()
        for _ in range(repetitions):
            mode = mapper._best_local_mode_match(10, 1, *incoming, center, {})
            selected.append(None if mode is None else mode.mode_id)
        elapsed.append(time.perf_counter() - start)
    return selected, elapsed


def _matching_benchmark(candidate_counts, target_candidates, trials):
    incoming = _statistics(
        [[0.55, 0.02, 2.0], [0.62, -0.01, 2.02]], [0.9, 1.1]
    )
    center = incoming[1] / incoming[0]
    results = []
    for candidate_count in candidate_counts:
        repetitions = max(100, target_candidates // candidate_count)
        optimized = _new_match_map(GaussianSemanticMap, candidate_count)
        reference = _new_match_map(_ScalarReferenceMap, candidate_count)
        optimized._best_local_mode_match(10, 1, *incoming, center, {})
        reference._best_local_mode_match(10, 1, *incoming, center, {})
        reference_ids, reference_times = _time_matching(
            reference, incoming, center, repetitions, trials
        )
        optimized_ids, optimized_times = _time_matching(
            optimized, incoming, center, repetitions, trials
        )
        if reference_ids != optimized_ids:
            raise AssertionError("optimized matching changed the selected mode")
        reference_median = float(np.median(reference_times))
        optimized_median = float(np.median(optimized_times))
        results.append(
            {
                "candidate_count": candidate_count,
                "repetitions_per_trial": repetitions,
                "trials": trials,
                "scalar_seconds": reference_times,
                "batched_seconds": optimized_times,
                "scalar_median_seconds": reference_median,
                "batched_median_seconds": optimized_median,
                "speed_ratio": reference_median / optimized_median,
                "selected_mode_id": optimized_ids[0],
            }
        )
    return results


def _new_lineage_map(map_type, mode_count):
    native = _NativeMap()
    mapper = map_type(
        native,
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
        ),
    )
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    for index in range(mode_count):
        x = 0.01 * (index % 100)
        y = 0.01 * ((index // 100) % 100)
        statistics = _statistics(
            [[x, y, 2.0], [x + 0.01, y + 0.01, 2.01]], [0.8, 1.2]
        )
        mapper._create_local_mode(10, 1, *statistics, index, camera)
    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 30,
            "sources": ({"component_id": 10},),
        }
    )
    return mapper


def _lineage_snapshot(mapper):
    return (
        tuple(
            (mode_id, mode.parent_component_id, mode.revision)
            for mode_id, mode in sorted(mapper._local_modes.items())
        ),
        tuple(sorted(mapper._mode_index_key_by_id.items())),
        tuple(
            (key, tuple(sorted(mode_ids)))
            for key, mode_ids in sorted(mapper._mode_spatial_index.items())
        ),
    )


def _lineage_benchmark(mode_count, trials):
    optimized_times = []
    reference_times = []
    for _ in range(trials):
        reference = _new_lineage_map(_LegacyReparentMap, mode_count)
        start = time.perf_counter()
        reference._consume_lineage()
        reference_times.append(time.perf_counter() - start)
        optimized = _new_lineage_map(GaussianSemanticMap, mode_count)
        start = time.perf_counter()
        optimized._consume_lineage()
        optimized_times.append(time.perf_counter() - start)
        if _lineage_snapshot(reference) != _lineage_snapshot(optimized):
            raise AssertionError("optimized lineage reparenting changed map state")
    reference_median = float(np.median(reference_times))
    optimized_median = float(np.median(optimized_times))
    return {
        "mode_count": mode_count,
        "trials": trials,
        "legacy_seconds": reference_times,
        "direct_seconds": optimized_times,
        "legacy_median_seconds": reference_median,
        "direct_median_seconds": optimized_median,
        "speed_ratio": reference_median / optimized_median,
    }


def _git_head():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-counts", default="1,2,3,4,8,16,32,64")
    parser.add_argument("--target-candidates", type=int, default=4000)
    parser.add_argument("--lineage-modes", type=int, default=10000)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    candidate_counts = tuple(
        int(value) for value in args.candidate_counts.split(",") if value
    )
    if not candidate_counts or min(candidate_counts) <= 0:
        raise ValueError("candidate counts must be positive")
    if args.target_candidates <= 0 or args.lineage_modes <= 0 or args.trials <= 0:
        raise ValueError("benchmark sizes and trials must be positive")
    source = Path(__file__).resolve().parents[1] / "src/gmmapro/outdoor/semantic_map.py"
    payload = {
        "schema": "outdoor_local_mode_microbenchmark_v1",
        "git_head": _git_head(),
        "semantic_map_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "matching": _matching_benchmark(
            candidate_counts, args.target_candidates, args.trials
        ),
        "lineage": _lineage_benchmark(args.lineage_modes, args.trials),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
