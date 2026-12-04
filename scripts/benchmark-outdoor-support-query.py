#!/usr/bin/env python3
"""Microbenchmark the deterministic outdoor support-ellipsoid query.

The default workload contains 10k occupied components, 30k query points, a
severe long-needle/thin-plate tail, and 75% points sampled inside occupied
3-sigma support.  Broad-phase result rows are consumed one parent at a time by
the implementation, so a large enclosing sphere never materializes a
component-by-point candidate matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from gmmapro.outdoor.support_query import query_occupied_ellipsoid_support


def _dataset(
    component_count: int,
    point_count: int,
    seed: int,
    on_support_fraction: float,
):
    rng = np.random.default_rng(seed)
    means = rng.uniform(-100.0, 100.0, size=(component_count, 3))
    components = []
    severe_count = max(1, component_count // 20)
    needle_count = severe_count // 2
    plate_count = severe_count - needle_count
    for index in range(component_count):
        if index < needle_count:
            # 3-sigma enclosing radius ~= 18 m but minor-axis support is only
            # 0.45 m: deliberately stressful for a spherical broad phase.
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            helper = np.asarray([1.0, 0.0, 0.0])
            if abs(float(direction @ helper)) > 0.9:
                helper = np.asarray([0.0, 1.0, 0.0])
            second = np.cross(direction, helper)
            second /= np.linalg.norm(second)
            third = np.cross(direction, second)
            rotation = np.column_stack((direction, second, third))
            covariance = rotation @ np.diag([36.0, 0.0225, 0.0225]) @ rotation.T
        elif index < severe_count:
            # Thin plate: the same enclosing-sphere weakness with two long
            # tangent axes and a 3-sigma thickness of only 0.30 m.
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            covariance = rotation @ np.diag([16.0, 16.0, 0.01]) @ rotation.T
        else:
            scales = rng.uniform(0.12, 0.60, size=3)
            covariance = np.diag(scales**2)
        components.append(
            {
                "component_id": index + 1,
                "mean": means[index],
                "covariance": covariance,
                "is_free": False,
            }
        )
    support_count = int(round(point_count * on_support_fraction))
    points = rng.uniform(-100.0, 100.0, size=(point_count, 3))
    if support_count:
        # Cycle through parents before shuffling so both severe families are
        # represented even in small diagnostic workloads.  Cube-root radius
        # produces uniform volume density within the 3-sigma ellipsoid.
        parent_indices = np.arange(support_count, dtype=np.int64) % component_count
        rng.shuffle(parent_indices)
        direction = rng.normal(size=(support_count, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = 3.0 * np.cbrt(rng.uniform(size=support_count))
        for row, parent_index in enumerate(parent_indices):
            covariance = components[int(parent_index)]["covariance"]
            transform = np.linalg.cholesky(covariance)
            points[row] = (
                means[int(parent_index)] + transform @ (direction[row] * radius[row])
            )
        rng.shuffle(points)
    return points, components, needle_count, plate_count, support_count


def _brute_subset(points, components, sigma, regularizer):
    output = []
    eye = np.eye(3) * regularizer
    ordered = sorted(components, key=lambda item: item["component_id"])
    inverse = [np.linalg.inv(item["covariance"] + eye) for item in ordered]
    for point in points:
        accepted = []
        for item, inverse_covariance in zip(ordered, inverse):
            delta = point - item["mean"]
            mahalanobis = float(delta @ inverse_covariance @ delta)
            if mahalanobis <= sigma**2:
                accepted.append((np.exp(-0.5 * mahalanobis), item["component_id"]))
        accepted.sort(key=lambda item: (-item[0], item[1]))
        output.append(tuple(item[1] for item in accepted[:2]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", type=int, default=10_000)
    parser.add_argument("--queries", type=int, default=30_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--brute-subset", type=int, default=64)
    parser.add_argument("--on-support-fraction", type=float, default=0.75)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.components <= 0 or args.queries <= 0 or args.repeats <= 0:
        raise ValueError("components, queries, and repeats must be positive")
    if not 0.0 <= args.on_support_fraction <= 1.0:
        raise ValueError("on-support fraction must be in [0, 1]")

    points, components, needle_count, plate_count, support_count = _dataset(
        args.components,
        args.queries,
        args.seed,
        args.on_support_fraction,
    )
    sigma = 3.0
    regularizer = 1.0e-5
    durations = []
    result = None
    for _ in range(args.repeats):
        started = time.perf_counter()
        result = query_occupied_ellipsoid_support(
            points,
            components,
            support_sigma=sigma,
            covariance_regularizer=regularizer,
            minimum_likelihood=1.0e-4,
        )
        durations.append(time.perf_counter() - started)

    subset_count = min(args.brute_subset, len(points))
    expected = _brute_subset(
        points[:subset_count], components, sigma, regularizer
    )
    actual = []
    for row in range(subset_count):
        ids = [int(result.component_ids[row]), int(result.second_component_ids[row])]
        actual.append(tuple(component_id for component_id in ids if component_id))
    if actual != expected:
        raise RuntimeError("support query does not match brute-force subset")

    diagnostics = result.diagnostics
    brute_pairs = args.components * args.queries
    report = {
        "correctness_scope": "exact within supplied occupied snapshot",
        "components": args.components,
        "long_needle_components": needle_count,
        "thin_plate_components": plate_count,
        "query_points": args.queries,
        "queries_sampled_in_occupied_support": support_count,
        "on_support_fraction": args.on_support_fraction,
        "repeats": args.repeats,
        "elapsed_mean_s": float(np.mean(durations)),
        "elapsed_p95_s": float(np.percentile(durations, 95)),
        "queries_per_second": float(args.queries / np.mean(durations)),
        "broad_phase_candidates": diagnostics.broad_phase_candidates,
        "aabb_candidates": diagnostics.aabb_candidates,
        "exact_tests": diagnostics.exact_tests,
        "accepted_candidates": diagnostics.accepted_candidates,
        "broad_candidate_fraction_of_brute": (
            diagnostics.broad_phase_candidates / brute_pairs
        ),
        "exact_test_fraction_of_brute": diagnostics.exact_tests / brute_pairs,
        "assigned_points": diagnostics.assigned_points,
        "brute_force_subset": subset_count,
        "brute_force_subset_match": True,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "best_id_checksum": int(np.bitwise_xor.reduce(result.component_ids)),
    }
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
