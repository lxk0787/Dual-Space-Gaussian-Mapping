#!/usr/bin/env python3
"""Sweep conservative stable-track merges over a frozen KITTI-360 surface."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    cluster_surface_instances,
    discover_windows,
    merge_surface_fragments_with_track_consensus,
    read_window_points,
    write_ground_truth_list,
    write_instance_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--track-cores", type=Path, required=True)
    parser.add_argument("--track-summary", type=Path, required=True)
    parser.add_argument("--track-row-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/kitti360")
    )
    parser.add_argument("--support-radii", default="0.25,0.5,0.75")
    parser.add_argument("--component-fractions", default="0.02,0.05")
    parser.add_argument("--minimum-independent-cores", type=int, default=2)
    parser.add_argument("--minimum-track-frames", type=int, default=3)
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    args = parse_args()
    if args.minimum_track_frames < 2:
        raise ValueError("stable fragment merges require at least two views")
    payload = np.load(args.surface)
    xyz = np.asarray(payload["xyz"], np.float32)
    labels = np.asarray(payload["labels"], np.int64)
    fallback = cluster_surface_instances(
        xyz,
        labels,
        radius_m=1.5,
        radius_by_label={11: 2.0, 26: 1.0},
        min_points=5,
    )
    cores = np.load(args.track_cores)
    track_xyz = np.asarray(cores["xyz"], np.float32)
    track_ids = np.asarray(cores["track_ids"], np.int64)
    track_summary = json.loads(args.track_summary.read_text(encoding="utf-8"))
    track_row = track_summary["rows"][args.track_row_index]
    eligible = sorted(
        int(record["track_id"])
        for record in track_row["track_stats"]["records"]
        if int(record["observation_frames"]) >= args.minimum_track_frames
    )
    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, 0, "train")
        if window.kind == "static"
        and window.end_frame >= 22
        and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    radii = tuple(float(value) for value in args.support_radii.split(","))
    fractions = tuple(float(value) for value in args.component_fractions.split(","))
    car = labels == 26
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for radius, fraction in product(radii, fractions):
        decoded = fallback.copy()
        decoded[car] = merge_surface_fragments_with_track_consensus(
            xyz[car],
            fallback[car],
            track_xyz,
            track_ids,
            support_radius_m=radius,
            minimum_component_fraction=fraction,
            minimum_independent_cores=args.minimum_independent_cores,
            eligible_track_ids=eligible,
        )
        changed = int(np.count_nonzero(decoded != fallback))
        removed_components = int(
            len(set(fallback[car][fallback[car] > 0]))
            - len(set(decoded[car][decoded[car] > 0]))
        )
        output = args.output / f"radius-{radius:g}_fraction-{fraction:g}"
        projection = write_instance_predictions(
            windows, xyz, decoded, labels, output, k=5, max_distance_m=2.0
        )
        ground_truth = write_ground_truth_list(
            windows, output / "ground_truth_windows.txt"
        )
        evaluation = output / "eval"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
                "--dataset-root",
                str(args.dataset_root),
                "--predictions-root",
                str(output),
                "--ground-truth-list",
                str(ground_truth),
                "--export-dir",
                str(evaluation),
                "--quiet",
            ],
            check=True,
        )
        result = json.loads(
            (evaluation / "resultInstanceLevelSemanticLabeling.json").read_text()
        )["averages"]
        row = {
            "support_radius_m": radius,
            "minimum_component_fraction": fraction,
            "minimum_independent_cores": args.minimum_independent_cores,
            "minimum_track_frames": args.minimum_track_frames,
            "eligible_tracks": len(eligible),
            "changed_surface_points": changed,
            "merged_fallback_components": removed_components,
            "ap": result["allAp"],
            "ap25": result["allAp25%"],
            "ap50": result["allAp50%"],
            "classes": result["classes"],
            "projection": projection,
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True))
    summary = {
        "schema_version": 1,
        "condition": "stable causal track consensus merges v17 GMMap fragments only",
        "development_scope": "KITTI-360 sequence 0000 seed 0 four static windows",
        "identity_boundary": "category-agnostic CropFormer+sparse-depth track; semantics select car only after identity freeze",
        "surface": str(args.surface),
        "surface_sha256": digest(args.surface),
        "track_cores": str(args.track_cores),
        "track_cores_sha256": digest(args.track_cores),
        "track_summary": str(args.track_summary),
        "track_summary_sha256": digest(args.track_summary),
        "track_row_index": args.track_row_index,
        "rows": rows,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
