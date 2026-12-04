#!/usr/bin/env python3
"""Development-only sweep of the geometry-only KITTI-360 instance decoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    cluster_surface_instances,
    discover_windows,
    write_ground_truth_list,
    write_instance_predictions,
)


def csv_values(text, cast):
    values = tuple(cast(item.strip()) for item in text.split(",") if item.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive values")
    return values


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--radius-m", type=lambda x: csv_values(x, float), required=True)
    parser.add_argument("--min-points", type=lambda x: csv_values(x, int), required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-distance-m", type=float, default=2.0)
    return parser.parse_args()


def evaluate(args, prediction_dir: Path, gt_list: Path) -> Path:
    command = [
        sys.executable,
        str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
        "--dataset-root",
        str(args.dataset_root),
        "--predictions-root",
        str(prediction_dir),
        "--ground-truth-list",
        str(gt_list),
        "--export-dir",
        str(prediction_dir / "eval"),
        "--quiet",
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return prediction_dir / "eval/resultInstanceLevelSemanticLabeling.json"


def main() -> None:
    args = parse_args()
    payload = np.load(args.surface)
    xyz = np.asarray(payload["xyz"], np.float32)
    labels = np.asarray(payload["labels"], np.uint8)
    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, args.sequence, "train")
        if window.kind == "static"
        and window.end_frame >= args.start
        and window.start_frame < args.end
    )
    if not windows:
        raise RuntimeError("no static GT windows overlap the development interval")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for radius in args.radius_m:
        for minimum in args.min_points:
            started = time.perf_counter()
            instance_ids = cluster_surface_instances(
                xyz, labels, radius_m=radius, min_points=minimum
            )
            name = f"radius-{radius:g}_min-{minimum}"
            output = args.output_dir / name
            projection = write_instance_predictions(
                windows,
                xyz,
                instance_ids,
                labels,
                output,
                k=args.k,
                max_distance_m=args.max_distance_m,
            )
            gt_list = write_ground_truth_list(
                windows, output / "ground_truth_windows.txt"
            )
            result_path = evaluate(args, output, gt_list)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            averages = result["averages"]
            records.append(
                {
                    "radius_m": radius,
                    "min_points": minimum,
                    "predicted_instances": int(
                        len(set(int(value) for value in instance_ids if value > 0))
                    ),
                    "ap": averages["allAp"],
                    "ap25": averages["allAp25%"],
                    "ap50": averages["allAp50%"],
                    "classes": averages["classes"],
                    "projection": projection,
                    "result": str(result_path),
                    "elapsed_s": time.perf_counter() - started,
                }
            )
    summary = {
        "condition": "KITTI-360 geometry-only instance decoder development sweep",
        "surface": str(args.surface),
        "sequence": args.sequence,
        "interval": {"start": args.start, "end": args.end},
        "windows": [window.relative_path for window in windows],
        "records": records,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
