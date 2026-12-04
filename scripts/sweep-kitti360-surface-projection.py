#!/usr/bin/env python3
"""Sweep KITTI-360 export-only projection settings on a frozen GMMap surface.

This command never reruns the semantic network or GMMap integration.  It is
intended for the registered sequence-0000 development interval only; every
candidate is projected to the same official KITTI-360 windows and evaluated by
the pinned official script.  The chosen setting must subsequently be frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    discover_windows,
    write_ground_truth_list,
    write_semantic_predictions,
)
from gmmapro.outdoor import aggregate_rayfronts_voxel_labels  # noqa: E402


def parse_csv_floats(value: str):
    output = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not output or any(item <= 0.0 for item in output):
        raise argparse.ArgumentTypeError("expected comma-separated positive values")
    return output


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--voxel-m", type=parse_csv_floats, default=(0.5, 1.0))
    parser.add_argument(
        "--confidence-power", type=parse_csv_floats, default=(1.0, 2.0)
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-distance-m", type=float, default=2.0)
    parser.add_argument(
        "--kitti360-scripts-root",
        type=Path,
        default=Path("/data/external/kitti360Scripts"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_official(args, prediction_dir: Path, gt_list: Path):
    command = [
        sys.executable,
        str(ROOT / "scripts/run-kitti360-official-semantic-eval.py"),
        "--kitti360-scripts-root",
        str(args.kitti360_scripts_root),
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
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return {
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "result": str(
            prediction_dir / "eval/resultPixelLevelSemanticLabeling.json"
        ),
    }


def main() -> None:
    args = parse_args()
    if args.end <= args.start:
        raise ValueError("--end must be greater than --start")
    payload = np.load(args.surface)
    required = ("xyz", "labels", "confidence")
    missing = [name for name in required if name not in payload]
    if missing:
        raise ValueError(f"surface is missing {missing}")
    xyz = np.asarray(payload["xyz"], np.float32)
    labels = np.asarray(payload["labels"], np.uint16)
    confidence = np.asarray(payload["confidence"], np.float64)
    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, args.sequence, "train")
        if window.kind == "static"
        and window.end_frame >= args.start
        and window.start_frame < args.end
    )
    if not windows:
        raise RuntimeError("no static KITTI-360 GT window overlaps the interval")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for voxel_m in args.voxel_m:
        for power in args.confidence_power:
            name = f"voxel-{voxel_m:g}_confidence-power-{power:g}"
            candidate_dir = args.output_dir / name
            candidate_dir.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            weights = np.maximum(confidence, 1.0e-6) ** power
            out_xyz, out_labels, out_confidence = aggregate_rayfronts_voxel_labels(
                xyz, labels, weights, voxel_m
            )
            surface_path = candidate_dir / "surface.npz"
            np.savez_compressed(
                surface_path,
                xyz=out_xyz,
                labels=out_labels.astype(np.uint8, copy=False),
                confidence=out_confidence,
            )
            projection = write_semantic_predictions(
                windows,
                out_xyz,
                out_labels.astype(np.uint8, copy=False),
                candidate_dir,
                k=args.k,
                max_distance_m=args.max_distance_m,
            )
            gt_list = write_ground_truth_list(
                windows, candidate_dir / "ground_truth_windows.txt"
            )
            official = run_official(args, candidate_dir, gt_list)
            records.append(
                {
                    "name": name,
                    "voxel_m": voxel_m,
                    "confidence_power": power,
                    "surface_points": int(len(out_xyz)),
                    "surface_sha256": sha256(surface_path),
                    "projection": projection,
                    "official": official,
                    "elapsed_s": time.perf_counter() - started,
                }
            )
            (candidate_dir / "candidate.json").write_text(
                json.dumps(records[-1], indent=2, sort_keys=True),
                encoding="utf-8",
            )

    summary = {
        "condition": "KITTI-360 frozen-surface export projection development sweep",
        "surface": str(args.surface),
        "surface_sha256": sha256(args.surface),
        "dataset_root": str(args.dataset_root),
        "sequence": args.sequence,
        "interval": {"start": args.start, "end": args.end},
        "windows": [window.relative_path for window in windows],
        "k": args.k,
        "max_distance_m": args.max_distance_m,
        "records": records,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
