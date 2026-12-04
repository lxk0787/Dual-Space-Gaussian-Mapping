#!/usr/bin/env python3
"""Range-stratified KITTI-360 surface semantics and instance diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
CLASS_IDS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
THING_IDS = (11, 26)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--method", default="gmmap")
    parser.add_argument("--kitti360-scripts-root", type=Path, default=Path("/data/external/kitti360Scripts"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-distance-m", type=float, default=2.0)
    return parser.parse_args()


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> None:
    args = arguments()
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(args.kitti360_scripts_root))
    from gmmapro.evaluation.instance_partition import instance_partition_diagnostics
    from gmmapro.evaluation.kitti360 import (
        align_surface_instances_to_window,
        align_surface_to_window,
        discover_windows,
        read_window_points,
    )
    from gmmapro.evaluation.outdoor_continuous import (
        DEFAULT_RANGE_BINS_M,
        range_bin_masks,
        range_curve_summary,
        semantic_metrics_for_ids,
    )
    from gmmapro.outdoor import Kitti360Dataset, Kitti360DatasetConfig

    resolved = json.loads((args.run / "resolved_config.json").read_text())
    manifest = json.loads((args.run / "manifest.json").read_text())
    selected = tuple(int(value) for value in manifest["selected_frames"])
    dataset = Kitti360Dataset(Kitti360DatasetConfig(
        root=args.dataset_root, sequence=args.sequence,
        camera=int(resolved["dataset"].get("camera", 0)),
        start=min(selected), end=max(selected) + 1,
        step=int(resolved["dataset"]["frame_range"].get("step", 1)),
        max_depth_m=float(resolved["dataset"].get("max_depth_m", 80.0)),
    ))
    raw_path = args.run / "raw_predictions" / f"{args.method}.npz"
    with np.load(raw_path) as payload:
        xyz = np.asarray(payload["xyz"], np.float32)
        labels = np.asarray(payload["labels"], np.uint8)
        instance = np.asarray(payload["instance_ids"], np.int64)

    windows = [
        window for window in discover_windows(args.dataset_root, args.sequence)
        if window.kind == "static"
        and any(window.start_frame <= frame <= window.end_frame for frame in selected)
    ]
    range_names = tuple(name for name, _ in range_bin_masks(np.empty(0)))
    semantic_payload = {name: {"prediction": [], "target": []} for name in range_names}
    instance_payload = {name: [] for name in range_names}
    window_records = []
    for window in windows:
        gt = read_window_points(window.path)
        predicted_semantic = align_surface_to_window(
            xyz, labels, gt["xyz"], k=args.k, max_distance_m=args.max_distance_m
        )
        predicted_instance, _ = align_surface_instances_to_window(
            xyz, instance, labels, gt["xyz"], k=args.k,
            max_distance_m=args.max_distance_m,
        )
        frame_ids = [
            frame for frame in selected
            if window.start_frame <= frame <= window.end_frame
        ]
        origins = np.asarray(
            [dataset._world_from_camera[frame][:3, 3] for frame in frame_ids],
            np.float32,
        )
        distance = cKDTree(origins).query(gt["xyz"], k=1)[0]
        per_range = {}
        for range_name, range_mask in range_bin_masks(distance):
            valid_semantic = range_mask & np.isin(gt["semantic"], CLASS_IDS)
            semantic_payload[range_name]["prediction"].append(
                predicted_semantic[valid_semantic]
            )
            semantic_payload[range_name]["target"].append(gt["semantic"][valid_semantic])
            thing = range_mask & np.isin(gt["semantic"], THING_IDS)
            gt_identity = np.where(thing, gt["instance"], 0).astype(np.uint32)
            predicted_identity = np.where(
                thing & np.isin(predicted_semantic, THING_IDS),
                predicted_instance.astype(np.uint32)
                + predicted_semantic.astype(np.uint32) * np.uint32(65536),
                0,
            )
            diagnostic = instance_partition_diagnostics(
                gt_identity, predicted_identity,
                minimum_region_vertices=20,
            )
            instance_payload[range_name].append(diagnostic)
            per_range[range_name] = {
                "points": int(np.count_nonzero(valid_semantic)),
                "gt_instances": diagnostic["num_gt_instances"],
                "predicted_instances": diagnostic["num_predicted_instances"],
            }
        window_records.append({"window": window.relative_path, "ranges": per_range})

    summary = {}
    for name in range_names:
        prediction = (
            np.concatenate(semantic_payload[name]["prediction"])
            if semantic_payload[name]["prediction"] else np.empty(0, np.uint8)
        )
        target = (
            np.concatenate(semantic_payload[name]["target"])
            if semantic_payload[name]["target"] else np.empty(0, np.uint8)
        )
        semantic = semantic_metrics_for_ids(prediction, target, CLASS_IDS)
        rows = instance_payload[name]
        instance_metrics = {}
        for key in ("one_to_one_f1_25", "one_to_one_f1_50", "one_to_one_f1_75"):
            instance_metrics[key] = float(np.mean([row["metrics"][key] for row in rows])) if rows else 0.0
        instance_metrics["gt_instances"] = int(sum(row["num_gt_instances"] for row in rows))
        instance_metrics["predicted_instances"] = int(sum(row["num_predicted_instances"] for row in rows))
        summary[name] = {"semantic": semantic, "instance": instance_metrics}
    summary["curve"] = {
        "semantic_miou": range_curve_summary([summary[name]["semantic"]["miou"] for name in range_names], DEFAULT_RANGE_BINS_M),
        "semantic_fmiou": range_curve_summary([summary[name]["semantic"]["frequency_weighted_iou"] for name in range_names], DEFAULT_RANGE_BINS_M),
        "instance_ap25": range_curve_summary([summary[name]["instance"]["one_to_one_f1_25"] for name in range_names], DEFAULT_RANGE_BINS_M),
        "instance_ap50": range_curve_summary([summary[name]["instance"]["one_to_one_f1_50"] for name in range_names], DEFAULT_RANGE_BINS_M),
    }
    result = {
        "protocol": "distance to nearest selected camera; official static GT surface; common kNN projection",
        "method": args.method,
        "sequence": args.sequence,
        "range_bins_m": list(DEFAULT_RANGE_BINS_M),
        "summary": summary,
        "windows": window_records,
    }
    path = args.run / "multiscale_kitti360.json"
    result = json_ready(result)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
