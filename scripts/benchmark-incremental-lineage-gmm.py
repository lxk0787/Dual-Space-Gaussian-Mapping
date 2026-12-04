#!/usr/bin/env python3
"""Deterministic microbenchmark for continuously updated instance GMMs."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from gmmapro.representation import LineageGaussianBank, LineageGMMConfig


def points_for_frame(objects: int, cells_per_object: int, frame: int):
    labels = []
    clouds = []
    side = int(np.ceil(np.sqrt(cells_per_object)))
    grid = np.indices((side, side)).reshape(2, -1).T[:cells_per_object]
    for label in range(1, objects + 1):
        points = np.column_stack((
            label * 0.5 + grid[:, 0] * 0.0101,
            grid[:, 1] * 0.0101,
            np.full(len(grid), frame * 1.0e-5),
        )).astype(np.float32)
        labels.append(label)
        clouds.append(points)
    return labels, clouds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", type=int, default=32)
    parser.add_argument("--cells-per-object", type=int, default=512)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--model-voxel-m", type=float, default=0.04)
    parser.add_argument("--maximum-update-ms", type=float, default=750.0)
    args = parser.parse_args()

    bank = LineageGaussianBank(LineageGMMConfig(
        enabled=True,
        incremental=True,
        weighted_cells=True,
        component_budget=args.budget,
        coreset_voxel_m=0.01,
        incremental_model_voxel_m=args.model_voxel_m,
        covariance_floor_m=0.01,
        support_sigma=3.0,
        minimum_points_per_component=8,
        effective_view_cap=8,
        budget_rebalance_interval=10,
    ))
    bank.set_label_resolver({label: label for label in range(1, args.objects + 1)})
    timings = []
    for frame in range(args.frames):
        labels, clouds = points_for_frame(
            args.objects, args.cells_per_object, frame
        )
        started = time.perf_counter()
        for label, points in zip(labels, clouds):
            bank.observe(label, points, view_key=frame)
        bank.update_incremental_model(frame_index=frame + 1)
        timings.append((time.perf_counter() - started) * 1000.0)
    stats = bank.statistics()
    steady = timings[1:] if len(timings) > 1 else timings
    result = {
        "objects": args.objects,
        "source_cells": stats["lineage_gmm_cells"],
        "model_voxel_m": args.model_voxel_m,
        "components": stats["lineage_gmm_components"],
        "frames": args.frames,
        "update_ms_mean": float(np.mean(timings)),
        "update_ms_p50": float(np.percentile(timings, 50)),
        "update_ms_p95": float(np.percentile(timings, 95)),
        "update_ms_max": float(np.max(timings)),
        "steady_update_ms_mean": float(np.mean(steady)),
        "steady_update_ms_p95": float(np.percentile(steady, 95)),
        "full_hierarchy_fits": stats["lineage_gmm_fits"],
        "full_rebuilds": stats["lineage_gmm_incremental_full_rebuilds"],
        "publishes": stats["lineage_gmm_incremental_publishes"],
        "pass": bool(
            np.percentile(steady, 95) < args.maximum_update_ms
            and stats["lineage_gmm_fits"] == 0
            and stats["lineage_gmm_incremental_full_rebuilds"] == 0
            and stats["lineage_gmm_components"] <= args.budget
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
