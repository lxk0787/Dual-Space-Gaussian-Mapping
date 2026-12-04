#!/usr/bin/env python3
"""Measure scalar versus atomic batch sparse-evidence writes.

Run with the CPU binding on ``PYTHONPATH`` so the result is independent of GPU
load.  The benchmark checks the final evidence table before reporting speedup.
"""

import argparse
import json
import time

import numpy as np

import gmmap_cpp


def make_map():
    config = gmmap_cpp.MapConfig()
    config.width = 64
    config.height = 48
    config.fx = 50.0
    config.fy = 50.0
    config.cx = 31.5
    config.cy = 23.5
    config.max_depth = 5.0
    config.num_threads = 2
    config.minimum_lines = 2
    config.minimum_pixels = 20
    config.fit_check_points = 8
    config.sparse_points = 2
    config.min_gaussian_length = 0.2
    native_map = gmmap_cpp.InstanceMap(config)
    depth = np.full((config.height, config.width), 2.0, dtype=np.float32)
    depth[:2] = 0.0
    native_map.integrate_depth(depth, np.eye(4, dtype=np.float32))
    component = native_map.query_components(
        np.array([-10.0, -10.0, -1.0], dtype=np.float32),
        np.array([10.0, 10.0, 10.0], dtype=np.float32),
        True,
    )[0]
    return native_map, int(component["component_id"])


def evidence(native_map, component_id):
    components = native_map.query_components(
        np.array([-10.0, -10.0, -1.0], dtype=np.float32),
        np.array([10.0, 10.0, 10.0], dtype=np.float32),
        True,
    )
    return next(
        item["instance_evidence"]
        for item in components
        if int(item["component_id"]) == component_id
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=50000)
    args = parser.parse_args()
    if args.records <= 0:
        parser.error("--records must be positive")

    instance_ids = (np.arange(args.records, dtype=np.uint64) % 4) + 1
    weights = np.full(args.records, 0.01, dtype=np.float64)
    observations = np.ones(args.records, dtype=np.uint64)

    scalar_map, scalar_component = make_map()
    started = time.perf_counter()
    for instance_id, weight, count in zip(instance_ids, weights, observations):
        scalar_map.add_instance_evidence(
            scalar_component, int(instance_id), float(weight), int(count), 4
        )
    scalar_s = time.perf_counter() - started

    batch_map, batch_component = make_map()
    started = time.perf_counter()
    batch_map.add_instance_evidence_batch(
        np.full(args.records, batch_component, dtype=np.uint64),
        instance_ids,
        weights,
        observations,
        4,
    )
    batch_s = time.perf_counter() - started
    equivalent = evidence(scalar_map, scalar_component) == evidence(
        batch_map, batch_component
    )
    if not equivalent:
        raise RuntimeError("batch and scalar evidence tables differ")
    print(json.dumps({
        "records": args.records,
        "scalar_s": scalar_s,
        "batch_s": batch_s,
        "speedup": scalar_s / batch_s,
        "equivalent": equivalent,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
