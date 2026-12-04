#!/usr/bin/env python3
"""Sweep only the KITTI-360 geometry-only instance decoder on a frozen surface."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    cluster_surface_instances,
    cluster_surface_instances_adaptive,
    cluster_surface_instances_plane_aware,
    discover_windows,
    read_window_points,
    write_ground_truth_list,
    write_instance_predictions,
)
from gmmapro.outdoor.ellipsoid_instances import (  # noqa: E402
    HierarchicalEllipsoidInstanceConfig,
    cluster_surface_instances_hierarchical_ellipsoid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/kitti360")
    )
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument(
        "--decoder",
        choices=("uniform", "adaptive", "plane_aware", "hierarchical_ellipsoid"),
        default="uniform",
    )
    parser.add_argument("--ellipsoids", type=Path)
    parser.add_argument("--radii", default="1.0,1.25,1.5,1.75,2.0")
    parser.add_argument("--adaptive-base-radii", default="0.5,0.75,1.0")
    parser.add_argument("--adaptive-covariance-gains", default="2.0,4.0,6.0")
    parser.add_argument("--adaptive-minimum-radius", type=float, default=0.75)
    parser.add_argument("--adaptive-maximum-radius", type=float, default=2.0)
    parser.add_argument("--plane-tangent-gains", default="2.0,4.0")
    parser.add_argument("--plane-gaps-m", default="0.2,0.35")
    parser.add_argument("--plane-normal-cosine", type=float, default=0.8)
    parser.add_argument("--plane-normal-sigma-gain", type=float, default=2.0)
    parser.add_argument("--plane-isotropic-labels", default="26")
    parser.add_argument("--bridge-aabb-gaps-m", default="3.0,6.0")
    parser.add_argument("--bridge-plane-gaps-m", default="0.4,0.8")
    parser.add_argument("--bridge-normal-cosines", default="0.92,0.97")
    parser.add_argument("--bridge-minimum-scores", default="0.3")
    parser.add_argument("--bridge-best-margins", default="0.06")
    parser.add_argument(
        "--bridge-rounds",
        default="1",
        help="comma-separated aggregate/refit rounds; 1 exactly reproduces v21",
    )
    parser.add_argument("--bridge-appearance-distances", default="inf")
    parser.add_argument("--bridge-appearance-hellingers", default="inf")
    parser.add_argument("--bridge-minimum-appearance-weight", type=float, default=0.0)
    parser.add_argument("--minimum-points", type=int, default=5)
    parser.add_argument(
        "--class-radii",
        default="",
        help="optional label:radius pairs, e.g. 11:2.0,26:1.0",
    )
    parser.add_argument("--first-frame", type=int, default=22)
    parser.add_argument("--last-frame", type=int, default=1056)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-distance-m", type=float, default=2.0)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    radii = tuple(float(item) for item in args.radii.split(",") if item.strip())
    class_radii = {
        int(item.split(":", 1)[0]): float(item.split(":", 1)[1])
        for item in args.class_radii.split(",")
        if item.strip()
    }
    if not radii or any(radius <= 0.0 for radius in radii):
        raise ValueError("all radii must be positive")
    payload = np.load(args.surface)
    xyz = np.asarray(payload["xyz"], np.float32)
    labels = np.asarray(payload["labels"], np.uint8)
    ellipsoids = None
    if args.decoder in {"adaptive", "plane_aware", "hierarchical_ellipsoid"}:
        if args.ellipsoids is None:
            raise ValueError("--ellipsoids is required for the adaptive decoder")
        ellipsoids = np.load(args.ellipsoids)
    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, args.sequence, "train")
        if window.kind == "static"
        and window.end_frame >= args.first_frame
        and window.start_frame <= args.last_frame
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.decoder == "uniform":
        conditions = [
            {"radius_m": radius, "base_radius_m": None, "covariance_gain": None}
            for radius in radii
        ]
    elif args.decoder == "adaptive":
        bases = tuple(
            float(item) for item in args.adaptive_base_radii.split(",") if item.strip()
        )
        gains = tuple(
            float(item)
            for item in args.adaptive_covariance_gains.split(",")
            if item.strip()
        )
        conditions = [
            {"radius_m": None, "base_radius_m": base, "covariance_gain": gain}
            for base in bases
            for gain in gains
        ]
    elif args.decoder == "plane_aware":
        gains = tuple(
            float(item) for item in args.plane_tangent_gains.split(",") if item.strip()
        )
        gaps = tuple(
            float(item) for item in args.plane_gaps_m.split(",") if item.strip()
        )
        conditions = [
            {
                "radius_m": None,
                "base_radius_m": args.adaptive_base_radii.split(",")[0],
                "covariance_gain": gain,
                "plane_gap_m": gap,
            }
            for gain in gains
            for gap in gaps
        ]
    else:
        bridge_gaps = tuple(
            float(item) for item in args.bridge_aabb_gaps_m.split(",") if item.strip()
        )
        plane_gaps = tuple(
            float(item) for item in args.bridge_plane_gaps_m.split(",") if item.strip()
        )
        normal_cosines = tuple(
            float(item)
            for item in args.bridge_normal_cosines.split(",")
            if item.strip()
        )
        scores = tuple(
            float(item)
            for item in args.bridge_minimum_scores.split(",")
            if item.strip()
        )
        margins = tuple(
            float(item) for item in args.bridge_best_margins.split(",") if item.strip()
        )
        rounds = tuple(
            int(item) for item in args.bridge_rounds.split(",") if item.strip()
        )
        appearance_distances = tuple(
            float(item)
            for item in args.bridge_appearance_distances.split(",")
            if item.strip()
        )
        appearance_hellingers = tuple(
            float(item)
            for item in args.bridge_appearance_hellingers.split(",")
            if item.strip()
        )
        if not rounds or any(value <= 0 for value in rounds):
            raise ValueError("bridge rounds must be positive")
        conditions = [
            {
                "radius_m": None,
                "base_radius_m": None,
                "covariance_gain": None,
                "bridge_gap_m": bridge_gap,
                "plane_gap_m": plane_gap,
                "normal_cosine": normal_cosine,
                "minimum_score": score,
                "best_margin": margin,
                "bridge_rounds": bridge_rounds,
                "appearance_distance": appearance_distance,
                "appearance_hellinger": appearance_hellinger,
            }
            for bridge_gap in bridge_gaps
            for plane_gap in plane_gaps
            for normal_cosine in normal_cosines
            for score in scores
            for margin in margins
            for bridge_rounds in rounds
            for appearance_distance in appearance_distances
            for appearance_hellinger in appearance_hellingers
        ]
    for condition in conditions:
        radius = condition["radius_m"]
        suffix = "".join(
            f"_class-{label}-{value:g}" for label, value in sorted(class_radii.items())
        )
        if args.decoder == "uniform":
            name = f"radius-{radius:g}_min-{args.minimum_points}{suffix}"
            instance_ids = cluster_surface_instances(
                xyz,
                labels,
                radius_m=radius,
                min_points=args.minimum_points,
                radius_by_label=class_radii,
            )
        elif args.decoder == "adaptive":
            base = condition["base_radius_m"]
            gain = condition["covariance_gain"]
            name = f"adaptive-base-{base:g}_gain-{gain:g}_min-{args.minimum_points}"
            occupied = ~np.asarray(ellipsoids["is_free"], bool)
            instance_ids = cluster_surface_instances_adaptive(
                xyz,
                labels,
                ellipsoids["means"][occupied],
                ellipsoids["covariances"][occupied],
                ellipsoids["semantic_labels"][occupied],
                base_radius_m=base,
                covariance_gain=gain,
                minimum_radius_m=args.adaptive_minimum_radius,
                maximum_radius_m=args.adaptive_maximum_radius,
                min_points=args.minimum_points,
            )
        elif args.decoder == "plane_aware":
            base = float(condition["base_radius_m"])
            gain = float(condition["covariance_gain"])
            gap = float(condition["plane_gap_m"])
            name = (
                f"plane-base-{base:g}_gain-{gain:g}_gap-{gap:g}"
                f"_min-{args.minimum_points}"
            )
            occupied = ~np.asarray(ellipsoids["is_free"], bool)
            isotropic_labels = tuple(
                int(item)
                for item in args.plane_isotropic_labels.split(",")
                if item.strip()
            )
            instance_ids = cluster_surface_instances_plane_aware(
                xyz,
                labels,
                ellipsoids["means"][occupied],
                ellipsoids["covariances"][occupied],
                ellipsoids["semantic_labels"][occupied],
                base_tangent_radius_m=base,
                tangent_sigma_gain=gain,
                minimum_tangent_radius_m=args.adaptive_minimum_radius,
                maximum_tangent_radius_m=args.adaptive_maximum_radius,
                normal_sigma_gain=args.plane_normal_sigma_gain,
                maximum_plane_gap_m=gap,
                minimum_normal_cosine=args.plane_normal_cosine,
                isotropic_labels=isotropic_labels,
                isotropic_radius_by_label=class_radii,
                min_points=args.minimum_points,
            )
        else:
            bridge_gap = float(condition["bridge_gap_m"])
            plane_gap = float(condition["plane_gap_m"])
            normal_cosine = float(condition["normal_cosine"])
            minimum_score = float(condition["minimum_score"])
            best_margin = float(condition["best_margin"])
            bridge_rounds = int(condition["bridge_rounds"])
            appearance_distance = float(condition["appearance_distance"])
            appearance_hellinger = float(condition["appearance_hellinger"])
            name = (
                f"hierarchical-bridge-{bridge_gap:g}-plane-{plane_gap:g}"
                f"-normal-{normal_cosine:g}-score-{minimum_score:g}"
                f"-margin-{best_margin:g}-min-{args.minimum_points}"
                f"-rounds-{bridge_rounds}"
                f"-appearance-{appearance_distance:g}"
                f"-hellinger-{appearance_hellinger:g}"
            )
            occupied = ~np.asarray(ellipsoids["is_free"], bool)
            appearance_mean = (
                ellipsoids["appearance_mean"][occupied]
                if "appearance_mean" in ellipsoids.files
                else np.zeros((np.count_nonzero(occupied), 3), np.float32)
            )
            appearance_variance = (
                ellipsoids["appearance_variance"][occupied]
                if "appearance_variance" in ellipsoids.files
                else np.zeros((np.count_nonzero(occupied), 3), np.float32)
            )
            appearance_weight = (
                ellipsoids["appearance_weight"][occupied]
                if "appearance_weight" in ellipsoids.files
                else np.zeros(np.count_nonzero(occupied), np.float32)
            )
            instance_ids, decoder_diagnostics = (
                cluster_surface_instances_hierarchical_ellipsoid(
                    xyz,
                    labels,
                    ellipsoids["means"][occupied],
                    ellipsoids["covariances"][occupied],
                    ellipsoids["semantic_labels"][occupied],
                    appearance_mean,
                    appearance_variance,
                    appearance_weight,
                    config=HierarchicalEllipsoidInstanceConfig(
                        core_radius_by_label=tuple(sorted(class_radii.items()))
                        or ((11, 2.0), (26, 1.0)),
                        minimum_core_points=args.minimum_points,
                        maximum_bridge_aabb_gap_m=bridge_gap,
                        minimum_normal_cosine=normal_cosine,
                        maximum_bidirectional_plane_gap_m=plane_gap,
                        minimum_bridge_score=minimum_score,
                        minimum_best_margin=best_margin,
                        maximum_bridge_rounds=bridge_rounds,
                        maximum_appearance_distance=appearance_distance,
                        maximum_appearance_hellinger=appearance_hellinger,
                        minimum_appearance_weight=(
                            args.bridge_minimum_appearance_weight
                        ),
                    ),
                    return_diagnostics=True,
                )
            )
        output = args.output / name
        projection = write_instance_predictions(
            windows,
            xyz,
            instance_ids,
            labels,
            output,
            k=args.k,
            max_distance_m=args.max_distance_m,
        )
        gt_list = write_ground_truth_list(windows, output / "ground_truth_windows.txt")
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
                str(gt_list),
                "--export-dir",
                str(evaluation),
                "--quiet",
            ],
            check=True,
        )
        result = json.loads(
            (evaluation / "resultInstanceLevelSemanticLabeling.json").read_text(
                encoding="utf-8"
            )
        )["averages"]
        rows.append(
            {
                "radius_m": radius,
                "decoder": args.decoder,
                "base_radius_m": condition["base_radius_m"],
                "covariance_gain": condition["covariance_gain"],
                "adaptive_minimum_radius_m": args.adaptive_minimum_radius,
                "adaptive_maximum_radius_m": args.adaptive_maximum_radius,
                "plane_gap_m": condition.get("plane_gap_m"),
                "plane_normal_cosine": condition.get(
                    "normal_cosine", args.plane_normal_cosine
                ),
                "plane_normal_sigma_gain": args.plane_normal_sigma_gain,
                "minimum_points": args.minimum_points,
                "bridge_gap_m": condition.get("bridge_gap_m"),
                "bridge_best_margin": condition.get("best_margin"),
                "bridge_minimum_score": condition.get("minimum_score"),
                "bridge_rounds": condition.get("bridge_rounds"),
                "bridge_appearance_distance": condition.get("appearance_distance"),
                "bridge_appearance_hellinger": condition.get("appearance_hellinger"),
                "bridge_minimum_appearance_weight": (
                    args.bridge_minimum_appearance_weight
                ),
                "radius_by_label": class_radii,
                "surface_instances": int(
                    np.unique(instance_ids[instance_ids > 0]).size
                ),
                "projection": projection,
                "ap": result["allAp"],
                "ap25": result["allAp25%"],
                "ap50": result["allAp50%"],
                "classes": result["classes"],
                "decoder_diagnostics": (
                    decoder_diagnostics
                    if args.decoder == "hierarchical_ellipsoid"
                    else None
                ),
            }
        )
        print(json.dumps(rows[-1], sort_keys=True))
    summary = {
        "schema_version": 1,
        "condition": f"frozen semantic/GMM surface; {args.decoder} instance decoder development sweep",
        "surface": str(args.surface),
        "surface_sha256": sha256(args.surface),
        "ellipsoids": str(args.ellipsoids) if args.ellipsoids else None,
        "ellipsoids_sha256": sha256(args.ellipsoids) if args.ellipsoids else None,
        "sequence": args.sequence,
        "static_windows": [window.relative_path for window in windows],
        "rows": rows,
        "selection_rule": "sequence 0000 development: prioritize AP25/AP50, then lower radius at ties",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
