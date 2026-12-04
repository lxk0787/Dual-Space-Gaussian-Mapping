#!/usr/bin/env python3
"""Project a semantic surface to KITTI-360 3D window prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    discover_windows,
    write_ground_truth_list,
    write_instance_predictions,
    write_semantic_predictions,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--split", default="train")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-distance-m", type=float, default=2.0)
    parser.add_argument("--allow-incomplete-gt", action="store_true")
    parser.add_argument("--write-instances", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = np.load(args.surface)
    xyz_key = "xyz" if "xyz" in payload else "surface_xyz"
    label_key = "labels" if "labels" in payload else "surface_labels"
    if xyz_key not in payload or label_key not in payload:
        raise ValueError("surface npz must contain xyz/labels or surface_xyz/surface_labels")
    windows = discover_windows(args.dataset_root, args.sequence, args.split)
    if not windows:
        raise FileNotFoundError("no KITTI-360 3D semantic windows found")
    if not args.allow_incomplete_gt and len(windows) < 88 and args.sequence == 0:
        raise RuntimeError(
            f"sequence 0000 has only {len(windows)}/88 GT windows; pass --allow-incomplete-gt for smoke only"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gt_list = write_ground_truth_list(windows, args.output_dir / "ground_truth_windows.txt")
    summary = write_semantic_predictions(
        windows,
        payload[xyz_key],
        payload[label_key],
        args.output_dir,
        k=args.k,
        max_distance_m=args.max_distance_m,
    )
    if args.write_instances:
        instance_key = "instance_ids" if "instance_ids" in payload else "surface_instance_ids"
        if instance_key not in payload:
            raise ValueError("--write-instances requires instance_ids or surface_instance_ids in surface npz")
        summary["instance_predictions"] = write_instance_predictions(
            windows,
            payload[xyz_key],
            payload[instance_key],
            payload[label_key],
            args.output_dir,
            k=args.k,
            max_distance_m=args.max_distance_m,
        )
    summary.update(
        {
            "dataset_root": str(args.dataset_root),
            "surface": str(args.surface),
            "ground_truth_list": str(gt_list),
            "sequence": args.sequence,
            "split": args.split,
            "k": args.k,
            "max_distance_m": args.max_distance_m,
        }
    )
    (args.output_dir / "projection_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
