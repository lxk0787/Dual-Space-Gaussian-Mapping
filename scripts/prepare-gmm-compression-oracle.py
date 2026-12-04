#!/usr/bin/env python3
"""Prepare three label sources on one frozen OVI common TSDF surface."""

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend  # noqa: E402
from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    surface_labels,
    surface_positions,
    write_labeled_surface,
)


POSTPROCESS_PATH = PROJECT_ROOT / "scripts" / "postprocess-ovi-run.py"
SPEC = importlib.util.spec_from_file_location("postprocess_ovi_run", POSTPROCESS_PATH)
POSTPROCESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POSTPROCESS)


def write_json(path, value):
    with Path(path).open("w") as destination:
        json.dump(value, destination, indent=2, sort_keys=True)


def describe(labels):
    foreground = labels[labels != 0]
    return {
        "vertices": int(len(labels)),
        "labeled_vertices": int(len(foreground)),
        "labeled_fraction": float(np.mean(labels != 0)),
        "instances": int(len(np.unique(foreground))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--common-surface", required=True)
    parser.add_argument("--ovi-instance-semantics", required=True)
    parser.add_argument("--gt-instance")
    parser.add_argument(
        "--only-ovi-label",
        action="store_true",
        help=(
            "Write only the frozen OVI-label source. This avoids an unused GT "
            "transfer and causal-map decode when completing the representation "
            "oracle across seeds."
        ),
    )
    parser.add_argument(
        "--current-native-map",
        help=(
            "Optional saved causal GMMap used to prepare the historical lower "
            "bound. Omit it when only the OVI-label and GT-instance oracle "
            "sources are required."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--distance-threshold-m", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--max-mahalanobis-squared", type=float, default=4.0)
    parser.add_argument("--boundary-large-sigma-m", type=float, default=0.12)
    parser.add_argument("--association-boundary-scale", type=float, default=0.75)
    parser.add_argument("--surface-boundary-scale", type=float, default=0.75)
    args = parser.parse_args()
    if args.distance_threshold_m <= 0.0:
        raise ValueError("distance threshold must be positive")
    if not args.only_ovi_label and not args.gt_instance:
        parser.error("--gt-instance is required unless --only-ovi-label is set")
    if args.only_ovi_label and args.current_native_map:
        parser.error("--current-native-map is incompatible with --only-ovi-label")

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    common_path = Path(args.common_surface).resolve()
    common = PlyData.read(str(common_path))
    points = surface_positions(common)
    with Path(args.ovi_instance_semantics).open("rb") as source:
        instance_semantics = pickle.load(source)
    ovi_labels, encoding = POSTPROCESS.decode_source_instance_labels(
        common, instance_semantics
    )
    paths = {
        "ovi_label_oracle": output / "ovi_label_oracle.common.ply",
    }
    if not args.only_ovi_label:
        paths["gt_instance_upper"] = output / "gt_instance_upper.common.ply"
    if args.current_native_map:
        paths["current_association_lower"] = (
            output / "current_association_lower.common.ply"
        )
    write_labeled_surface(
        common,
        ovi_labels,
        paths["ovi_label_oracle"],
        "Frozen OVI final IDs decoded from official triangle colors",
    )
    print("prepared OVI labels {}".format(describe(ovi_labels)), flush=True)

    gt_transfer = None
    gt_description = None
    if not args.only_ovi_label:
        gt = PlyData.read(str(Path(args.gt_instance).resolve()))
        gt_points = surface_positions(gt)
        distances, indices = cKDTree(gt_points).query(
            points, k=1, workers=args.workers
        )
        matched = distances < args.distance_threshold_m
        gt_labels = np.zeros(len(points), dtype=np.uint32)
        gt_labels[matched] = surface_labels(gt)[indices[matched]]
        write_labeled_surface(
            common,
            gt_labels,
            paths["gt_instance_upper"],
            "GT-instance oracle transferred to frozen common surface at 5 cm",
        )
        gt_transfer = {
            "matched_vertices": int(np.count_nonzero(matched)),
            "matched_fraction": float(np.mean(matched)),
            "maximum_matched_distance_m": (
                float(np.max(distances[matched])) if np.any(matched) else None
            ),
        }
        gt_description = describe(gt_labels)
        print("prepared GT labels {}".format(gt_description), flush=True)
        del distances, indices, matched, gt_labels, gt, gt_points
        gc.collect()

    current_labels = None
    if args.current_native_map:
        backend = GMMapInstanceBackend.from_saved_native_map(
            str(Path(args.current_native_map).resolve()),
            config=AssociationConfig(
                max_mahalanobis_squared=args.max_mahalanobis_squared,
                boundary_large_sigma_m=args.boundary_large_sigma_m,
                boundary_support_sigma_scale=args.association_boundary_scale,
                surface_label_boundary_support_sigma_scale=args.surface_boundary_scale,
            ),
        )
        current_labels = backend.label_points(points)
        write_labeled_surface(
            common,
            current_labels,
            paths["current_association_lower"],
            "Current online association decoded on the frozen OVI common surface",
        )
        print("prepared current labels {}".format(describe(current_labels)), flush=True)

    summary = {
        "schema_version": 1,
        "common_surface": str(common_path),
        "ovi_instance_semantics": str(
            Path(args.ovi_instance_semantics).resolve()
        ),
        "gt_instance": (
            str(Path(args.gt_instance).resolve()) if args.gt_instance else None
        ),
        "current_native_map": (
            str(Path(args.current_native_map).resolve())
            if args.current_native_map
            else None
        ),
        "source_label_encoding": encoding,
        "distance_threshold_m": args.distance_threshold_m,
        "gt_transfer": gt_transfer,
        "sources": {
            "ovi_label_oracle": {
                "path": str(paths["ovi_label_oracle"]),
                **describe(ovi_labels),
            },
        },
        "current_decode": {
            "max_mahalanobis_squared": args.max_mahalanobis_squared,
            "boundary_large_sigma_m": args.boundary_large_sigma_m,
            "association_boundary_scale": args.association_boundary_scale,
            "surface_boundary_scale": args.surface_boundary_scale,
        },
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    if gt_description is not None:
        summary["sources"]["gt_instance_upper"] = {
            "path": str(paths["gt_instance_upper"]),
            **gt_description,
        }
    if current_labels is not None:
        summary["sources"]["current_association_lower"] = {
            "path": str(paths["current_association_lower"]),
            **describe(current_labels),
        }
    write_json(output / "prepare.summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
