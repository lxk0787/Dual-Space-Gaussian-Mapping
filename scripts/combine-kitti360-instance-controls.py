#!/usr/bin/env python3
"""Combine projected KITTI-360 architecture-control instance predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    discover_windows,
    merge_projected_instance_predictions,
    read_window_points,
    write_ground_truth_list,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--secondary-labels", default="26")
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--first-frame", type=int, default=22)
    parser.add_argument("--last-frame", type=int, default=1056)
    return parser.parse_args()


def read_labels(path: Path) -> list[int]:
    return [
        int(line.split()[0])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    args = parse_args()
    override = tuple(
        int(item) for item in args.secondary_labels.split(",") if item.strip()
    )
    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, args.sequence, "train")
        if window.kind == "static"
        and window.end_frame >= args.first_frame
        and window.start_frame <= args.last_frame
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for window in windows:
        stem = window.prediction_stem
        primary = np.load(args.primary / f"{stem}.npy")
        secondary = np.load(args.secondary / f"{stem}.npy")
        merged, labels = merge_projected_instance_predictions(
            primary,
            read_labels(args.primary / f"{stem}.txt"),
            secondary,
            read_labels(args.secondary / f"{stem}.txt"),
            secondary_override_labels=override,
        )
        np.save(args.output / f"{stem}.npy", merged.astype(np.uint16))
        (args.output / f"{stem}.txt").write_text(
            "".join(f"{label} 1.000000\n" for label in labels), encoding="utf-8"
        )
        records.append(
            {"window": window.relative_path, "instances": len(labels), "unassigned": int(np.count_nonzero(merged == 0))}
        )
    gt = write_ground_truth_list(windows, args.output / "ground_truth_windows.txt")
    evaluation = args.output / "eval"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
            "--dataset-root", str(args.dataset_root),
            "--predictions-root", str(args.output),
            "--ground-truth-list", str(gt),
            "--export-dir", str(evaluation),
            "--quiet",
        ],
        check=True,
    )
    result = json.loads(
        (evaluation / "resultInstanceLevelSemanticLabeling.json").read_text(encoding="utf-8")
    )["averages"]
    summary = {
        "schema_version": 1,
        "condition": "disclosed projected-surface architecture control; primary non-overridden classes plus secondary thing identity",
        "primary": str(args.primary),
        "secondary": str(args.secondary),
        "secondary_override_labels": override,
        "ground_truth_use": "official evaluator only; merge consumes prediction IDs/classes",
        "records": records,
        "official": result,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
