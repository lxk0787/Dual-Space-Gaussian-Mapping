#!/usr/bin/env python3
"""CPU microbenchmark for transient outdoor local-mode moment caching."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap


class _NativeMap:
    pass


def _statistics(points, weights):
    points = np.asarray(points, np.float64)
    weights = np.asarray(weights, np.float64)
    return (
        float(np.sum(weights)),
        np.sum(points * weights[:, None], axis=0),
        np.einsum("ni,nj,n->ij", points, points, weights),
    )


def _digest(values):
    return hashlib.sha256(np.asarray(values, np.float64).tobytes()).hexdigest()


def benchmark(mode_count, repetitions):
    mapper = GaussianSemanticMap(
        _NativeMap(),
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
            mode_match_max_distance_m=20.0,
            mode_max_per_component_class=max(16, mode_count),
        ),
    )
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    modes = []
    for index in range(mode_count):
        x = 0.005 * index
        weight, coordinate_sum, outer_sum = _statistics(
            [[x, 0.0, 2.0], [x + 0.05, 0.03, 2.01]], [0.8, 1.2]
        )
        modes.append(
            mapper._create_local_mode(
                10, 1, weight, coordinate_sum, outer_sum, index, camera
            )
        )
    incoming = _statistics([[0.55, 0.02, 2.0], [0.62, -0.01, 2.02]], [0.9, 1.1])

    start = time.perf_counter()
    uncached = []
    for _ in range(repetitions):
        for mode in modes:
            uncached.append(mapper._mode_match_distance(mode, *incoming))
    uncached_seconds = time.perf_counter() - start

    cache = {}
    incoming_moments = mapper._incoming_mode_moments(*incoming)
    start = time.perf_counter()
    cached = []
    for _ in range(repetitions):
        for mode in modes:
            cached.append(
                mapper._mode_match_distance(
                    mode,
                    *incoming,
                    incoming_moments=incoming_moments,
                    mode_moment_cache=cache,
                )
            )
    cached_seconds = time.perf_counter() - start

    uncached_digest = _digest(uncached)
    cached_digest = _digest(cached)
    if cached_digest != uncached_digest:
        raise RuntimeError("cached mode-match output differs from uncached output")
    return {
        "mode_count": mode_count,
        "repetitions": repetitions,
        "distance_evaluations": mode_count * repetitions,
        "uncached_seconds": uncached_seconds,
        "cached_seconds": cached_seconds,
        "speedup": uncached_seconds / max(cached_seconds, 1.0e-12),
        "cached_entries": len(cache),
        "result_sha256": cached_digest,
        "thread_environment": {
            name: os.environ[name]
            for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, default=256)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.modes <= 0 or args.repetitions <= 0:
        parser.error("--modes and --repetitions must be positive")
    result = benchmark(args.modes, args.repetitions)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
