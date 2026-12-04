#!/usr/bin/env python3
"""CPU microbenchmark for the v10 decode and sparse assignment hot paths."""

import argparse
import json
import time

import numpy as np

from gmmapro.representation import ResponsibilityConfig, ResponsibilityField
from gmmapro.tracking import SparseTransportConfig, SparseWindowTransport


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", type=int, default=500)
    parser.add_argument("--points", type=int, default=300000)
    parser.add_argument("--entities", type=int, default=80)
    parser.add_argument("--assert-seconds", type=float, default=.5)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    field = ResponsibilityField(ResponsibilityConfig(
        enabled=True, minimum_points_per_instance=4,
        minimum_independent_views=1, activation_log_bayes_factor=0.,
        split_log_bayes_factor=1.0e9, minimum_mode_separation=.1,
    ))
    covariance = np.eye(3) * .04
    for component_id in range(1, args.components + 1):
        center = np.array([component_id * .01, 0., 2.])
        for instance_id, offset in ((2 * component_id, -.12), (2 * component_id + 1, .12)):
            local = np.tile(center + [offset, 0., 0.], (4, 1))
            field.observe(
                component_id=component_id, mean_xyz=center,
                covariance_xyz=covariance, instance_id=instance_id,
                points_xyz=local, view_key=0, weight=8.,
            )
    points_per_component = args.points // args.components
    decode_start = time.perf_counter()
    checksum = 0
    decoded_points = 0
    for component_id in range(1, args.components + 1):
        center = np.array([component_id * .01, 0., 2.])
        points = center + rng.normal(0., .1, (points_per_component, 3))
        labels, _ = field.decode(
            component_id, points,
            {2 * component_id: 1., 2 * component_id + 1: 1.},
        )
        checksum += int(np.sum(labels, dtype=np.uint64))
        decoded_points += len(points)
    decode_seconds = time.perf_counter() - decode_start

    rows = []
    track_ids = tuple(range(1, args.entities * 4 + 1))
    for entity in range(args.entities):
        candidates = rng.choice(track_ids, size=5, replace=False)
        rows.append(tuple(
            (int(instance_id), float(.2 + .7 * rng.random()))
            for instance_id in candidates
        ))
    transport_start = time.perf_counter()
    transport = SparseWindowTransport(SparseTransportConfig()).solve(
        rows, track_ids, .18
    )
    transport_seconds = time.perf_counter() - transport_start
    total_seconds = decode_seconds + transport_seconds
    result = {
        "schema_version": 1,
        "components": args.components,
        "decoded_points": decoded_points,
        "entities": args.entities,
        "decode_seconds": decode_seconds,
        "transport_seconds": transport_seconds,
        "association_decode_seconds": total_seconds,
        "transport_edges": transport.edges,
        "checksum": checksum,
        "target_seconds": args.assert_seconds,
        "passed": total_seconds < args.assert_seconds,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
