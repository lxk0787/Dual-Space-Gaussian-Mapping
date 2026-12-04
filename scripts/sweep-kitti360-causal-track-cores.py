#!/usr/bin/env python3
"""Develop category-agnostic causal track cores on KITTI-360 sequence 0000.

The sweep reuses frozen RGB, CropFormer masks, sparse depth, poses, v17 GMMap
surface/semantics and the official evaluator.  Neither semantic labels nor GT
instances enter tracking; KITTI query labels are consulted only after tracks
are frozen to format the official building/car predictions.
"""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    cluster_surface_instances,
    discover_windows,
    propagate_track_cores_to_surface_instances,
    read_window_points,
    write_ground_truth_list,
    write_instance_predictions,
)
from gmmapro.outdoor.instance_tracks import (  # noqa: E402
    CausalOutdoorInstanceTracker,
    OutdoorTrackConfig,
    OutdoorTrackObservation,
    OutdoorProjectionContext,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cropformer", type=Path, required=True)
    parser.add_argument("--entity-provider", default="CropFormer")
    parser.add_argument("--entity-manifest", type=Path)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/kitti360")
    )
    parser.add_argument("--tracker-support-radii", default="0.75,1.25")
    parser.add_argument("--tracker-min-affinities", default="0.25,0.4")
    parser.add_argument("--projection-affinity-weights", default="0.0")
    parser.add_argument("--minimum-projection-overlaps", default="0.0")
    parser.add_argument("--maximum-aabb-gap-m", type=float, default=2.5)
    parser.add_argument("--maximum-centroid-distance-m", type=float, default=8.0)
    parser.add_argument("--minimum-support-fraction", type=float, default=0.12)
    parser.add_argument("--maximum-missed-frames", type=int, default=5)
    parser.add_argument("--coreset-voxel-m", type=float, default=0.25)
    parser.add_argument("--maximum-coreset-points", type=int, default=4096)
    parser.add_argument("--minimum-mask-pixels", type=int, default=100)
    parser.add_argument("--minimum-depth-points", type=int, default=3)
    parser.add_argument("--minimum-track-frames", type=int, default=2)
    parser.add_argument("--decode-support-radius-m", type=float, default=0.75)
    parser.add_argument("--decode-component-fraction", type=float, default=0.1)
    parser.add_argument("--decode-minimum-votes", type=int, default=2)
    parser.add_argument("--postfreeze-track-class-filter", action="store_true")
    parser.add_argument("--projection-rescue-only", action="store_true")
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def lift_observations(
    args: argparse.Namespace,
) -> tuple[list[tuple[int, tuple, OutdoorProjectionContext]], dict]:
    manifest = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    intrinsic = np.asarray(manifest["intrinsics"], np.float64)
    inverse = np.linalg.inv(intrinsic)
    frames = []
    total_entities = 0
    total_points = 0
    mask_digests = {}
    for frame_index in manifest["dense_ovi_indices"]:
        depth_path = args.cache / "depth" / f"{frame_index}.png"
        pose_path = args.cache / "pose" / f"{frame_index}.txt"
        mask_path = args.cropformer / f"{frame_index}.png"
        depth = cv2.imread(str(depth_path), -1)
        mask = cv2.imread(str(mask_path), -1)
        if depth is None or mask is None:
            raise FileNotFoundError(f"missing frozen frame input {frame_index}")
        if depth.shape != mask.shape:
            raise ValueError(f"depth/mask shape mismatch in frame {frame_index}")
        depth = depth.astype(np.float32) / float(manifest["protocol"]["depth_scale"])
        pose = np.loadtxt(pose_path).reshape(4, 4)
        observations = []
        for entity_id in sorted(int(value) for value in np.unique(mask) if value > 0):
            entity = mask == entity_id
            if int(np.count_nonzero(entity)) < args.minimum_mask_pixels:
                continue
            valid = entity & (depth > 0.0)
            rows, columns = np.nonzero(valid)
            if len(rows) < args.minimum_depth_points:
                continue
            z = depth[rows, columns].astype(np.float64)
            rays = inverse @ np.vstack((columns, rows, np.ones(len(rows))))
            camera = (rays * z).T
            world = camera @ pose[:3, :3].T + pose[:3, 3]
            observations.append(
                OutdoorTrackObservation(
                    entity_id,
                    world.astype(np.float32),
                    np.column_stack(np.nonzero(entity)).astype(np.float32),
                )
            )
            total_points += len(world)
        frames.append(
            (
                int(frame_index),
                tuple(observations),
                OutdoorProjectionContext(intrinsic, pose, depth),
            )
        )
        total_entities += len(observations)
        mask_digests[str(frame_index)] = digest(mask_path)
    return frames, {
        "frames": len(frames),
        "entities": total_entities,
        "lifted_points": total_points,
        "mask_sha256": mask_digests,
        "cache_manifest_sha256": digest(args.cache_manifest),
        "semantic_or_instance_ground_truth_used": False,
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tracker_radii = tuple(
        float(item) for item in args.tracker_support_radii.split(",") if item.strip()
    )
    affinities = tuple(
        float(item) for item in args.tracker_min_affinities.split(",") if item.strip()
    )
    projection_weights = tuple(
        float(item)
        for item in args.projection_affinity_weights.split(",")
        if item.strip()
    )
    projection_overlaps = tuple(
        float(item)
        for item in args.minimum_projection_overlaps.split(",")
        if item.strip()
    )
    frames, input_manifest = lift_observations(args)
    payload = np.load(args.surface)
    xyz = np.asarray(payload["xyz"], np.float32)
    labels = np.asarray(payload["labels"], np.uint8)
    fallback = cluster_surface_instances(
        xyz, labels, radius_m=1.5, radius_by_label={11: 2.0, 26: 1.0}, min_points=5
    )
    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, 0, "train")
        if window.kind == "static"
        and window.end_frame >= 22
        and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    rows = []
    for (
        tracker_radius,
        minimum_affinity,
        projection_weight,
        minimum_projection_overlap,
    ) in product(tracker_radii, affinities, projection_weights, projection_overlaps):
        geometry_weight = (
            0.7 if args.projection_rescue_only else 0.8 - projection_weight
        )
        if geometry_weight < 0.0:
            raise ValueError("projection affinity weight must not exceed 0.8")
        tracker = CausalOutdoorInstanceTracker(
            OutdoorTrackConfig(
                support_radius_m=tracker_radius,
                maximum_aabb_gap_m=args.maximum_aabb_gap_m,
                maximum_centroid_distance_m=args.maximum_centroid_distance_m,
                minimum_support_fraction=args.minimum_support_fraction,
                minimum_affinity=minimum_affinity,
                maximum_missed_frames=args.maximum_missed_frames,
                coreset_voxel_m=args.coreset_voxel_m,
                maximum_coreset_points=args.maximum_coreset_points,
                minimum_observation_points=args.minimum_depth_points,
                geometry_affinity_weight=geometry_weight,
                projection_affinity_weight=projection_weight,
                aabb_affinity_weight=0.2 if args.projection_rescue_only else 0.1,
                centroid_affinity_weight=0.1,
                minimum_projection_overlap=minimum_projection_overlap,
                projection_rescue_only=args.projection_rescue_only,
            )
        )
        started = time.perf_counter()
        frame_assignments = []
        for frame_index, observations, context in frames:
            assignments = tracker.update(
                frame_index, observations, projection_context=context
            )
            frame_assignments.append(
                {
                    "frame_index": frame_index,
                    "assignments": [
                        {
                            "entity_id": item.entity_id,
                            "track_id": item.track_id,
                            "affinity": item.affinity,
                            "is_birth": item.is_birth,
                            "geometry_support": item.geometry_support,
                            "projection_overlap": item.projection_overlap,
                        }
                        for item in assignments
                    ],
                }
            )
        track_xyz, track_ids, track_stats = tracker.support(
            minimum_observation_frames=args.minimum_track_frames
        )
        # Identity is already frozen.  Assign an object class only now by
        # majority query label on the nearest v17 GMMap surface support;
        # no semantic signal influenced association or cannot-link.
        track_labels = {}
        if len(track_xyz) and args.postfreeze_track_class_filter:
            distance, nearest = cKDTree(xyz).query(track_xyz, k=1)
            for track_id in sorted(int(value) for value in np.unique(track_ids)):
                values = labels[nearest[(track_ids == track_id) & (distance <= 2.0)]]
                values = values[values > 0]
                if len(values):
                    ids, counts = np.unique(values, return_counts=True)
                    track_labels[track_id] = int(ids[np.lexsort((ids, -counts))[0]])
            keep = np.asarray(
                [track_labels.get(int(track_id), 0) == 26 for track_id in track_ids],
                bool,
            )
            track_xyz, track_ids = track_xyz[keep], track_ids[keep]
        tracking_s = time.perf_counter() - started
        car = labels == 26
        decoded = fallback.copy()
        decoded[car] = propagate_track_cores_to_surface_instances(
            xyz[car],
            fallback[car],
            track_xyz,
            track_ids,
            support_radius_m=args.decode_support_radius_m,
            minimum_component_fraction=args.decode_component_fraction,
            minimum_component_votes=args.decode_minimum_votes,
        )
        name = (
            f"track-r{tracker_radius:g}_a{minimum_affinity:g}"
            f"_p{projection_weight:g}_o{minimum_projection_overlap:g}"
        )
        output = args.output / name
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "track_cores.npz", xyz=track_xyz, track_ids=track_ids
        )
        (output / "track_assignments.json").write_text(
            json.dumps(frame_assignments, indent=2, sort_keys=True), encoding="utf-8"
        )
        confidence = {}
        fallback_offset = int(np.max(fallback[car], initial=0)) + 1
        for record in track_stats["records"]:
            views = int(record["observation_frames"])
            confidence[fallback_offset + int(record["track_id"])] = float(
                0.5 + 0.5 * (1.0 - np.exp(-views / 3.0))
            )
        projection = write_instance_predictions(
            windows,
            xyz,
            decoded,
            labels,
            output,
            k=5,
            max_distance_m=2.0,
            instance_confidences=confidence,
        )
        gt = write_ground_truth_list(windows, output / "ground_truth_windows.txt")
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
                str(gt),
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
            "tracker_support_radius_m": tracker_radius,
            "tracker_minimum_affinity": minimum_affinity,
            "projection_affinity_weight": projection_weight,
            "minimum_projection_overlap": minimum_projection_overlap,
            "ap": result["allAp"],
            "ap25": result["allAp25%"],
            "ap50": result["allAp50%"],
            "classes": result["classes"],
            "tracking_s": tracking_s,
            "track_stats": track_stats,
            "track_labels_after_identity_freeze": track_labels,
            "projection": projection,
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True))
    summary = {
        "schema_version": 1,
        "condition": "causal category-agnostic CropFormer+sparse-depth tracks expanded over frozen v17 GMMap support",
        "development_scope": "KITTI-360 sequence 0000 only; seed 0; four non-empty static windows",
        "identity_inputs": "CropFormer entity IDs, sparse depth and pose only; no semantics, language or GT",
        "surface": str(args.surface),
        "surface_sha256": digest(args.surface),
        "input_manifest": input_manifest,
        "entity_provider": args.entity_provider,
        "entity_manifest": (
            None if args.entity_manifest is None else str(args.entity_manifest)
        ),
        "entity_manifest_sha256": (
            None if args.entity_manifest is None else digest(args.entity_manifest)
        ),
        "decode": {
            "support_radius_m": args.decode_support_radius_m,
            "minimum_component_fraction": args.decode_component_fraction,
            "minimum_component_votes": args.decode_minimum_votes,
            "semantic_boundary": "labels select official car surface only after track identities are frozen",
            "postfreeze_track_class_filter": args.postfreeze_track_class_filter,
            "projection_rescue_only": args.projection_rescue_only,
        },
        "rows": rows,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
