#!/usr/bin/env python3
"""Deterministic microbenchmark for the outdoor local-mode spatial index."""

import argparse
import json
import time

import numpy as np

from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap, SemanticFrame


class _NativeMap:
    def drain_lineage_events(self):
        return ()

    def component_statistics(self):
        return {"occupied_components": 0, "free_components": 0}


def frame() -> SemanticFrame:
    return SemanticFrame(
        frame_id=1,
        rgb=np.zeros((1, 1, 3), np.uint8),
        depth_m=np.ones((1, 1), np.float32),
        world_from_camera=np.eye(4, dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", type=int, default=1100)
    parser.add_argument("--points", type=int, default=300000)
    parser.add_argument("--parents", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if min(args.modes, args.points, args.parents) <= 0:
        raise ValueError("benchmark sizes must be positive")

    rng = np.random.default_rng(args.seed)
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        mode_batch_cell_m=0.5,
        mode_index_cell_m=1.25,
        mode_match_max_distance_m=1.25,
        mode_min_per_component_class=16,
        mode_max_per_component_class=max(64, args.modes),
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_retain_rolled_back=False,
    )
    mapper = GaussianSemanticMap(_NativeMap(), config)
    camera = np.zeros(3, np.float64)
    centers = np.empty((args.modes, 3), np.float64)
    parents = np.empty(args.modes, np.uint64)
    classes = np.empty(args.modes, np.uint16)
    for index in range(args.modes):
        parent = index % args.parents + 1
        local = index // args.parents
        center = np.asarray(
            [
                8.0 * (parent % 10) + 0.6 * (local % 4),
                8.0 * (parent // 10) + 0.6 * ((local // 4) % 4),
                0.6 * (local // 16),
            ],
            np.float64,
        )
        class_id = local % 4 + 1
        mapper._create_local_mode(
            parent,
            class_id,
            1.0,
            center,
            np.outer(center, center),
            0,
            camera,
        )
        centers[index] = center
        parents[index] = parent
        classes[index] = class_id

    selected = rng.integers(0, args.modes, size=args.points)
    points = centers[selected] + rng.normal(0.0, 0.08, size=(args.points, 3))
    point_parents = parents[selected]
    point_classes = classes[selected]
    weights = rng.uniform(0.5, 1.0, size=args.points)

    # Check exact candidate equivalence before mutating the map.  A bounded
    # deterministic subset keeps the reference computation inexpensive.
    checks = min(1000, args.points)
    for query_index in np.linspace(0, args.points - 1, checks, dtype=np.int64):
        query = points[query_index]
        parent = int(point_parents[query_index])
        class_id = int(point_classes[query_index])
        indexed = mapper._candidate_local_modes(parent, class_id, query)
        brute = [
            mode
            for mode in mapper._local_modes.values()
            if mode.parent_component_id == parent
            and mode.class_id == class_id
            and mode.state != "rolled_back"
            and np.linalg.norm(mode.center - query)
            <= config.mode_match_max_distance_m
        ]
        if [mode.mode_id for mode in indexed] != sorted(
            mode.mode_id for mode in brute
        ):
            raise AssertionError("spatial index differs from brute-force reference")

    started = time.perf_counter()
    mapper._integrate_local_modes(
        frame(), points, point_parents, point_classes, weights
    )
    elapsed = time.perf_counter() - started
    stats = mapper.statistics()
    print(
        json.dumps(
            {
                "modes_before": args.modes,
                "points": args.points,
                "parents": args.parents,
                "elapsed_s": elapsed,
                "points_per_s": args.points / max(elapsed, 1.0e-12),
                "candidate_equivalence_checks": checks,
                "modes_after": stats["semantic_local_modes"],
                "index_queries": stats["semantic_local_mode_index_queries"],
                "index_candidates": stats[
                    "semantic_local_mode_index_candidates"
                ],
                "mahalanobis_tests": stats[
                    "semantic_local_mode_mahalanobis_tests"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
