#!/usr/bin/env python3
"""Evaluate sparse online track cores expanded over a frozen GMMap surface."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    cluster_surface_instances,
    discover_windows,
    decode_track_cores_locally,
    propagate_track_cores_to_surface_instances,
    partition_surface_components_with_track_cores,
    read_window_points,
    write_ground_truth_list,
    write_instance_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--track-predictions", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--support-radii", default="0.5,0.75,1.0")
    parser.add_argument("--component-fractions", default="0.1,0.25,0.5")
    parser.add_argument("--minimum-votes", type=int, default=2)
    parser.add_argument("--minimum-track-frames", type=int, default=2)
    parser.add_argument("--track-voxel-m", type=float, default=0.25)
    parser.add_argument("--propagation", choices=("component", "local", "partition"), default="component")
    parser.add_argument(
        "--track-semantic-surface",
        type=Path,
        help="optional frozen NPZ containing xyz/instance_ids/labels for post-track class selection",
    )
    parser.add_argument(
        "--track-core-surface",
        type=Path,
        help="optional frozen NPZ xyz/instance_ids used instead of sparse lifted cores",
    )
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def lift_track_support(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, dict]:
    manifest = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    intrinsic = np.asarray(manifest["intrinsics"], np.float64)
    inverse = np.linalg.inv(intrinsic)
    frame_count: dict[int, int] = {}
    chunks = []
    id_chunks = []
    for index in manifest["dense_ovi_indices"]:
        depth = cv2.imread(str(args.cache / "depth" / f"{index}.png"), -1).astype(np.float32) / 100.0
        identity = np.load(args.track_predictions / f"{index:06d}.npy").astype(np.int64)
        pose = np.loadtxt(args.cache / "pose" / f"{index}.txt").reshape(4, 4)
        valid = (depth > 0.0) & (identity > 0)
        rows, columns = np.nonzero(valid)
        if not len(rows):
            continue
        z = depth[rows, columns].astype(np.float64)
        rays = inverse @ np.vstack((columns, rows, np.ones(len(rows))))
        camera = (rays * z).T
        world = camera @ pose[:3, :3].T + pose[:3, 3]
        ids = identity[rows, columns]
        for track_id in np.unique(ids):
            frame_count[int(track_id)] = frame_count.get(int(track_id), 0) + 1
        chunks.append(world.astype(np.float32)); id_chunks.append(ids)
    xyz = np.concatenate(chunks); ids = np.concatenate(id_chunks)
    keep_ids = np.asarray(
        sorted(track_id for track_id, count in frame_count.items() if count >= args.minimum_track_frames),
        np.int64,
    )
    keep = np.isin(ids, keep_ids)
    xyz, ids = xyz[keep], ids[keep]
    keys = np.floor(xyz / args.track_voxel_m).astype(np.int64)
    order = np.lexsort((np.arange(len(ids)), keys[:, 2], keys[:, 1], keys[:, 0], ids))
    ids, xyz, keys = ids[order], xyz[order], keys[order]
    unique = np.ones(len(ids), bool)
    unique[1:] = (ids[1:] != ids[:-1]) | np.any(keys[1:] != keys[:-1], axis=1)
    return xyz[unique], ids[unique], {"track_frame_counts": frame_count, "retained_track_ids": keep_ids.tolist()}


def main() -> None:
    args = parse_args()
    radii = tuple(float(item) for item in args.support_radii.split(",") if item.strip())
    fractions = tuple(float(item) for item in args.component_fractions.split(",") if item.strip())
    payload = np.load(args.surface)
    xyz = np.asarray(payload["xyz"], np.float32)
    labels = np.asarray(payload["labels"], np.uint8)
    # Fallback uses the selected sequence-0000 query-scale decoder. Track cores
    # are category agnostic; semantics enter only here to select evaluated
    # building/car surface support and never participate in identity matching.
    fallback = cluster_surface_instances(
        xyz, labels, radius_m=1.5, radius_by_label={11: 2.0, 26: 1.0}, min_points=5
    )
    if args.track_core_surface is None:
        track_xyz, track_ids, track_info = lift_track_support(args)
    else:
        core_surface = np.load(args.track_core_surface)
        track_xyz = np.asarray(core_surface["xyz"], np.float32)
        track_ids = np.asarray(core_surface["instance_ids"], np.int64)
        keep = track_ids > 0
        track_xyz, track_ids = track_xyz[keep], track_ids[keep]
        track_info = {
            "source": "frozen published track surface",
            "points": len(track_xyz),
            "track_frame_counts": {},
        }
    retained_track_labels = {}
    if args.track_semantic_surface is not None:
        semantic = np.load(args.track_semantic_surface)
        semantic_instances = np.asarray(semantic["instance_ids"], np.int64)
        semantic_labels = np.asarray(semantic["labels"], np.int64)
        for track_id in sorted(int(value) for value in np.unique(track_ids)):
            values = semantic_labels[semantic_instances == track_id]
            values = values[values > 0]
            if len(values):
                ids, counts = np.unique(values, return_counts=True)
                retained_track_labels[track_id] = int(ids[np.lexsort((ids, -counts))[0]])
        keep = np.asarray(
            [retained_track_labels.get(int(track_id), 0) == 26 for track_id in track_ids], bool
        )
        track_xyz, track_ids = track_xyz[keep], track_ids[keep]
    windows = tuple(
        window for window in discover_windows(args.dataset_root, 0, "train")
        if window.kind == "static" and window.end_frame >= 22 and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for radius in radii:
        for fraction in fractions:
            car = labels == 26
            decoded = fallback.copy()
            if args.propagation == "local":
                decoded[car] = decode_track_cores_locally(
                    xyz[car], fallback[car], track_xyz, track_ids,
                    support_radius_m=radius,
                )
            elif args.propagation == "component":
                decoded[car] = propagate_track_cores_to_surface_instances(
                    xyz[car], fallback[car], track_xyz, track_ids,
                    support_radius_m=radius,
                    minimum_component_fraction=fraction,
                    minimum_component_votes=args.minimum_votes,
                )
            else:
                decoded[car] = partition_surface_components_with_track_cores(
                    xyz[car], fallback[car], track_xyz, track_ids,
                    support_radius_m=radius,
                    minimum_component_fraction=fraction,
                    minimum_independent_cores=args.minimum_votes,
                )
            output = args.output / f"radius-{radius:g}_fraction-{fraction:g}"
            confidence = {}
            fallback_offset = int(np.max(fallback[car], initial=0)) + 1
            frame_counts = track_info["track_frame_counts"]
            for track_id in np.unique(track_ids):
                views = int(
                    frame_counts.get(int(track_id), frame_counts.get(str(int(track_id)), 0))
                )
                confidence[fallback_offset + int(track_id)] = float(
                    0.5 + 0.5 * (1.0 - np.exp(-views / 3.0))
                )
            projection = write_instance_predictions(
                windows, xyz, decoded, labels, output, k=5, max_distance_m=2.0,
                instance_confidences=confidence,
            )
            gt = write_ground_truth_list(windows, output / "ground_truth_windows.txt")
            evaluation = output / "eval"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
                 "--dataset-root", str(args.dataset_root), "--predictions-root", str(output),
                 "--ground-truth-list", str(gt), "--export-dir", str(evaluation), "--quiet"],
                check=True,
            )
            result = json.loads((evaluation / "resultInstanceLevelSemanticLabeling.json").read_text())["averages"]
            row = {
                "support_radius_m": radius, "minimum_component_fraction": fraction,
                "minimum_component_votes": args.minimum_votes,
                "ap": result["allAp"], "ap25": result["allAp25%"], "ap50": result["allAp50%"],
                "classes": result["classes"], "projection": projection,
            }
            rows.append(row); print(json.dumps(row, sort_keys=True))
    summary = {
        "schema_version": 1,
        "condition": "OVI online category-agnostic identity cores expanded over frozen v17 GMMap support; architecture control, not main method",
        "propagation": args.propagation,
        "surface": str(args.surface), "surface_sha256": digest(args.surface),
        "track_predictions": str(args.track_predictions), "track_info": track_info,
        "track_core_surface": (
            None if args.track_core_surface is None else str(args.track_core_surface)
        ),
        "track_semantic_surface": (
            None if args.track_semantic_surface is None else str(args.track_semantic_surface)
        ),
        "retained_track_labels": retained_track_labels,
        "semantic_identity_boundary": "tracking is category agnostic; v17 labels select car only after identities are frozen",
        "rows": rows,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
