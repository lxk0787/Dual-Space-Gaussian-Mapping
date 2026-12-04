#!/usr/bin/env python3
"""Paired CPU microbenchmark of dirty-cell work against a pinned pre-fix module.

This synthetic repeated-cell benchmark is not an end-to-end mapping FPS test.
It verifies published records and decoded labels bitwise after every update.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "44037b2"
SOURCE = "src/gmmapro/representation/lineage_gmm.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=10000)
    parser.add_argument("--boundaries", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.cells, args.boundaries, args.repeats) < 1:
        raise ValueError("positive workload sizes required")
    if args.output.exists():
        raise FileExistsError("refusing to overwrite a previous benchmark")
    source = subprocess.check_output(["git", "show", f"{REFERENCE}:{SOURCE}"], cwd=ROOT)
    reference = types.ModuleType("lineage_boundary_pinned_reference")
    sys.modules[reference.__name__] = reference
    exec(compile(source, f"{REFERENCE}:{SOURCE}", "exec"), reference.__dict__)
    from gmmapro.representation.lineage_gmm import LineageGaussianBank, LineageGMMConfig
    parameters = dict(enabled=True, incremental=True, weighted_cells=True,
                      coreset_voxel_m=.01, incremental_model_voxel_m=.02,
                      component_budget=32, minimum_points_per_component=4,
                      split_refinement_steps=1, boundary_topology=True,
                      boundary_oriented_planes=True, boundary_minimum_views=1,
                      boundary_window_frames=10, boundary_crossing_penalty=3.,
                      boundary_soft_assignments=False,
                      component_weight_mode="responsibility_confidence",
                      decode_score_mode="occupancy_support")
    banks = [reference.LineageGaussianBank(reference.LineageGMMConfig(**parameters)),
             LineageGaussianBank(LineageGMMConfig(**parameters))]
    i = np.arange(args.cells)
    points = np.column_stack((.021 * (i % 100), .021 * (i // 100), np.ones(len(i))))
    j = np.arange(args.boundaries)
    # Realistic boundary-array size; intentionally outside the observed cells
    # so this measures redundant validation, not a new boundary decision.
    boundary = np.column_stack((10 + .041 * (j % 100), .041 * (j // 100), np.ones(len(j))))
    # An axis-aligned normal also avoids an unrelated legacy eigensolver edge
    # case (roundoff can make the leading-eigenvalue/trace ratio exceed 1).
    normals = np.tile([1., 0., 0.], (len(j), 1))
    for bank in banks:
        bank.set_label_resolver({101: 7})
        bank.observe_boundary_points(boundary, view_key=1, normals_xyz=normals)
        bank.observe(101, points, view_key=1)
        bank.update_incremental_model(frame_index=1)
    np.testing.assert_array_equal(banks[0].model().records, banks[1].model().records)
    rows = []
    for index in range(args.repeats):
        timings = {}
        # Alternate execution order to reduce systematic warm-cache bias.
        order = (0, 1) if index % 2 == 0 else (1, 0)
        for which in order:
            bank = banks[which]
            bank.observe_boundary_points(boundary, view_key=index + 2, normals_xyz=normals)
            bank.observe(101, points, view_key=index + 2)
            start = time.perf_counter()
            bank.update_incremental_model(frame_index=index + 2)
            timings["reference" if which == 0 else "optimized"] = time.perf_counter() - start
        np.testing.assert_array_equal(banks[0].model().records, banks[1].model().records)
        np.testing.assert_array_equal(banks[0].decode(points), banks[1].decode(points))
        rows.append({"update": index + 2, "seconds": timings,
                     "model_sha256": hashlib.sha256(banks[1].model().records.tobytes()).hexdigest(),
                     "records_and_labels_bitwise_equal": True})
    reference_mean = float(np.mean([r["seconds"]["reference"] for r in rows]))
    optimized_mean = float(np.mean([r["seconds"]["optimized"] for r in rows]))
    payload = {"scope": "CPU synthetic repeated dirty-cell updates; no mapping, network or IO in timed region",
               "parameters": parameters, "cells": args.cells, "boundaries": args.boundaries,
               "repeats": args.repeats, "paired": rows,
               "reference_mean_s": reference_mean, "optimized_mean_s": optimized_mean,
               "microbenchmark_speedup": reference_mean / optimized_mean,
               "source": {"reference_commit": REFERENCE, "reference_sha256": hashlib.sha256(source).hexdigest(),
                          "optimized_sha256": hashlib.sha256((ROOT / SOURCE).read_bytes()).hexdigest(),
                          "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
               "failures": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("parameters", "paired")}, indent=2))


if __name__ == "__main__":
    main()
