#!/usr/bin/env python3
"""Evaluate a causal entity-conditioned GMM on frozen KITTI-360 inputs.

The control keeps the v21 GMMap structure decoder for buildings and uses a
continuously updated per-entity Gaussian mixture only for compact thing labels.
It consumes online category-agnostic entity IDs and sparse posed depth; no GT,
semantic class or language embedding participates in the GMM update.
"""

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
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    discover_windows,
    read_window_points,
    write_ground_truth_list,
    write_instance_predictions,
)
from gmmapro.outdoor import Kitti360Dataset, Kitti360DatasetConfig  # noqa: E402
from gmmapro.outdoor.ellipsoid_instances import (  # noqa: E402
    HierarchicalEllipsoidInstanceConfig,
    cluster_surface_instances_hierarchical_ellipsoid,
    merge_instance_cores_by_entity_evidence,
)
from gmmapro.outdoor.semantic_map import depth_to_world  # noqa: E402
from gmmapro.representation.lineage_gmm import (  # noqa: E402
    LineageGaussianBank,
    LineageGMMConfig,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/kitti360")
    )
    parser.add_argument("--entity-cache", type=Path, required=True)
    parser.add_argument("--gmmap-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--start", type=int, default=22)
    parser.add_argument("--end", type=int, default=1057)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--coreset-voxel-m", type=float, default=0.25)
    parser.add_argument("--model-voxel-m", type=float, default=0.5)
    parser.add_argument("--component-budget", type=int, default=4096)
    parser.add_argument("--covariance-floor-m", type=float, default=0.2)
    parser.add_argument("--support-sigma", type=float, default=3.0)
    parser.add_argument("--compact-labels", default="26")
    parser.add_argument(
        "--decode-strategy",
        choices=("point_override", "core_merge"),
        default="core_merge",
    )
    parser.add_argument(
        "--ovi-raw-predictions",
        type=Path,
        help="optional OVI object-level semantics used to select compact tracks",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.perf_counter()
    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(
            root=args.dataset_root,
            sequence=args.sequence,
            camera=0,
            start=args.start,
            end=args.end,
            step=args.step,
            max_depth_m=80.0,
        )
    )
    config = LineageGMMConfig(
        enabled=True,
        coreset_voxel_m=args.coreset_voxel_m,
        incremental_model_voxel_m=args.model_voxel_m,
        component_budget=args.component_budget,
        covariance_floor_m=args.covariance_floor_m,
        support_sigma=args.support_sigma,
        minimum_points_per_component=2,
        candidate_components=64,
        chunk_size=4096,
        workers=-1,
        weighted_cells=True,
        effective_view_cap=8,
        incremental=True,
        budget_rebalance_interval=10,
        budget_maintenance_operations=64,
        retain_raw_cells=False,
    )
    bank = LineageGaussianBank(config)
    compact_labels = {
        int(value) for value in args.compact_labels.split(",") if value.strip()
    }
    retained_entities = None
    object_semantic_labels = {}
    if args.ovi_raw_predictions is not None:
        with np.load(args.ovi_raw_predictions) as prediction:
            predicted_instances = np.asarray(prediction["instance_ids"], np.int64)
            predicted_labels = np.asarray(prediction["labels"], np.int64)
        retained_entities = set()
        for entity_id in sorted(
            int(value) for value in np.unique(predicted_instances) if value > 0
        ):
            labels = predicted_labels[predicted_instances == entity_id]
            labels = labels[labels > 0]
            if not len(labels):
                continue
            values, counts = np.unique(labels, return_counts=True)
            label_id = int(values[np.lexsort((values, -counts))[0]])
            object_semantic_labels[entity_id] = label_id
            if label_id in compact_labels:
                retained_entities.add(entity_id)
    entity_ids = set()
    observations = 0
    frame_timings = []
    for selected_index, frame in enumerate(dataset):
        frame_started = time.perf_counter()
        mask_path = args.entity_cache / f"{selected_index:06d}.npy"
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        entity_mask = np.load(mask_path)
        if entity_mask.shape != frame.depth_m.shape:
            raise ValueError(f"entity/depth shape mismatch in {mask_path}")
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
        valid &= entity_mask > 0
        points = depth_to_world(frame)[valid]
        labels = entity_mask[valid]
        for entity_id in sorted(int(value) for value in np.unique(labels) if value > 0):
            if retained_entities is not None and entity_id not in retained_entities:
                continue
            selected = points[labels == entity_id]
            if len(selected):
                bank.observe(entity_id, selected, view_key=selected_index)
                entity_ids.add(entity_id)
                observations += len(selected)
        bank.set_label_resolver({entity_id: entity_id for entity_id in entity_ids})
        bank.update_incremental_model(selected_index + 1)
        frame_timings.append(time.perf_counter() - frame_started)

    surface = np.load(args.gmmap_run / "raw_predictions/gmmap_official_surface.npz")
    ellipsoids = np.load(args.gmmap_run / "raw_predictions/gmmap_ellipsoids.npz")
    occupied = ~np.asarray(ellipsoids["is_free"], bool)
    instance_ids, structure = cluster_surface_instances_hierarchical_ellipsoid(
        surface["xyz"],
        surface["labels"],
        ellipsoids["means"][occupied],
        ellipsoids["covariances"][occupied],
        ellipsoids["semantic_labels"][occupied],
        config=HierarchicalEllipsoidInstanceConfig(
            core_radius_by_label=((11, 2.0), (26, 1.0)),
            minimum_core_points=5,
            maximum_bridge_aabb_gap_m=6.0,
            minimum_normal_cosine=0.97,
            maximum_bidirectional_plane_gap_m=0.8,
            minimum_bridge_score=0.3,
            minimum_best_margin=0.06,
        ),
        return_diagnostics=True,
    )
    gmm_ids = bank.decode(surface["xyz"]).astype(np.int64)
    compact = np.isin(surface["labels"], tuple(sorted(compact_labels)))
    compact &= gmm_ids > 0
    core_merge_diagnostics = None
    if args.decode_strategy == "point_override":
        instance_ids[compact] = (
            surface["labels"][compact].astype(np.int64) * 10_000_000 + gmm_ids[compact]
        )
    else:
        # Geometry establishes complete cores.  Online identity may merge two
        # cores but can never split one or relabel its boundary.
        instance_ids, core_merge_diagnostics = merge_instance_cores_by_entity_evidence(
            instance_ids,
            surface["labels"],
            np.where(np.isin(surface["labels"], tuple(compact_labels)), gmm_ids, 0),
            minimum_core_support_fraction=0.05,
            minimum_entity_purity=0.70,
            minimum_entity_margin=0.15,
            return_diagnostics=True,
        )

    windows = tuple(
        window
        for window in discover_windows(args.dataset_root, args.sequence, "train")
        if window.kind == "static"
        and window.end_frame >= args.start
        and window.start_frame < args.end
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "decoded_surface.npz",
        xyz=surface["xyz"],
        semantic_labels=surface["labels"],
        entity_gmm_ids=gmm_ids,
        instance_ids=instance_ids,
    )
    bank.save_compact_model(args.output / "online_entity_gmm.bin")
    projection = write_instance_predictions(
        windows,
        surface["xyz"],
        instance_ids,
        surface["labels"],
        args.output,
        k=5,
        max_distance_m=2.0,
    )
    gt_list = write_ground_truth_list(windows, args.output / "ground_truth_windows.txt")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
            "--dataset-root",
            str(args.dataset_root),
            "--predictions-root",
            str(args.output),
            "--ground-truth-list",
            str(gt_list),
            "--export-dir",
            str(args.output / "eval"),
            "--quiet",
        ],
        check=True,
    )
    averages = json.loads(
        (args.output / "eval/resultInstanceLevelSemanticLabeling.json").read_text()
    )["averages"]
    summary = {
        "schema_version": 1,
        "condition": "causal OVI entity -> incremental GMM for compact things; GMMap structure graph for buildings",
        "online_frames": len(dataset),
        "observed_depth_points": observations,
        "entities": len(entity_ids),
        "object_semantic_source": (
            str(args.ovi_raw_predictions)
            if args.ovi_raw_predictions is not None
            else None
        ),
        "object_semantic_labels": object_semantic_labels,
        "retained_compact_entities": (
            len(retained_entities) if retained_entities is not None else None
        ),
        "lineage_gmm_config": vars(config),
        "lineage_gmm_statistics": bank.statistics(),
        "decode_strategy": args.decode_strategy,
        "core_merge_diagnostics": core_merge_diagnostics,
        "structure_diagnostics": structure,
        "surface_gmm_coverage": float(np.mean(gmm_ids > 0)),
        "compact_gmm_coverage": float(
            np.mean(gmm_ids[np.isin(surface["labels"], tuple(compact_labels))] > 0)
        ),
        "projection": projection,
        "averages": averages,
        "timing_s": {
            "mean_per_frame": float(np.mean(frame_timings)),
            "p50_per_frame": float(np.percentile(frame_timings, 50)),
            "p95_per_frame": float(np.percentile(frame_timings, 95)),
            "total": time.perf_counter() - started,
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
