#!/usr/bin/env python3
"""Stabilize GMMap tracks from frozen multi-view masks and re-evaluate them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import cv2
import numpy as np
from plyfile import PlyData
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    surface_labels,
    surface_positions,
    write_labeled_surface,
)
from gmmapro.tracking import (  # noqa: E402
    ObservationGraphConfig,
    TrackObservationGraph,
    merge_instance_semantics,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_one(folder: Path, pattern: str) -> Path:
    candidates = sorted(folder.glob(pattern))
    if len(candidates) != 1:
        raise RuntimeError(
            "expected one {} in {}, found {}".format(pattern, folder, len(candidates))
        )
    return candidates[0].resolve()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as destination:
        json.dump(value, destination, indent=2, sort_keys=True)


def run_logged(command, log_path: Path, environment=None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def relabel(labels: np.ndarray, aliases) -> np.ndarray:
    source = np.asarray(labels)
    output = source.copy()
    for instance_id in sorted(int(value) for value in np.unique(source) if int(value)):
        output[source == instance_id] = int(aliases.get(instance_id, instance_id))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cropformer-dir", required=True)
    parser.add_argument("--gt-instance", required=True)
    parser.add_argument("--gt-semantic", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-intersection-pixels", type=int, default=64)
    parser.add_argument("--min-predicted-coverage", type=float, default=0.25)
    parser.add_argument("--reliable-intersection-pixels", type=int, default=100)
    parser.add_argument("--reliable-predicted-coverage", type=float, default=0.50)
    parser.add_argument("--min-positive-frames", type=int, default=3)
    parser.add_argument("--min-consensus-ratio", type=float, default=0.75)
    parser.add_argument("--min-shared-track-fraction", type=float, default=0.05)
    parser.add_argument("--min-mean-coverage", type=float, default=0.30)
    parser.add_argument("--hard-conflict-frames", type=int, default=2)
    parser.add_argument("--max-aabb-gap-m", type=float, default=0.20)
    parser.add_argument("--max-views", type=int, default=10)
    parser.add_argument("--expected-frames", type=int, default=200)
    parser.add_argument("--postprocess-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    started = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    cropformer_dir = Path(args.cropformer_dir).resolve()
    gt_instance = Path(args.gt_instance).resolve()
    gt_semantic = Path(args.gt_semantic).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    surface = locate_one(
        run_dir / "cropformer_inst", "instance_mesh_gmmap_common_surface_*.ply"
    )
    semantics = locate_one(
        run_dir / "cropformer_inst", "inst_sem_siglip-l-16-384_*.pkl"
    )
    predictions = sorted((run_dir / "predictions").glob("*.npy"))
    if len(predictions) != args.expected_frames:
        raise RuntimeError(
            "expected {} frozen prediction masks, found {}".format(
                args.expected_frames, len(predictions)
            )
        )
    missing_masks = [
        int(path.stem)
        for path in predictions
        if not (cropformer_dir / "frame{:06d}.png".format(int(path.stem))).is_file()
    ]
    if missing_masks:
        raise FileNotFoundError("missing CropFormer frames: {}".format(missing_masks))

    config = ObservationGraphConfig(
        min_intersection_pixels=args.min_intersection_pixels,
        min_predicted_coverage=args.min_predicted_coverage,
        reliable_intersection_pixels=args.reliable_intersection_pixels,
        reliable_predicted_coverage=args.reliable_predicted_coverage,
        min_positive_frames=args.min_positive_frames,
        min_consensus_ratio=args.min_consensus_ratio,
        min_shared_track_fraction=args.min_shared_track_fraction,
        min_mean_coverage=args.min_mean_coverage,
        hard_conflict_frames=args.hard_conflict_frames,
        max_aabb_gap_m=args.max_aabb_gap_m,
    )
    graph = TrackObservationGraph(config)
    graph_started = time.perf_counter()
    for prediction_path in predictions:
        frame_id = int(prediction_path.stem)
        prediction = np.load(prediction_path, mmap_mode="r")
        mask_path = cropformer_dir / "frame{:06d}.png".format(frame_id)
        entity_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if entity_mask is None:
            raise RuntimeError("failed to read {}".format(mask_path))
        graph.observe_frame(frame_id, prediction, entity_mask)
    graph_seconds = float(time.perf_counter() - graph_started)

    source_surface = PlyData.read(str(surface))
    source_labels = surface_labels(source_surface)
    points = surface_positions(source_surface)
    geometry = graph.geometry_from_surface(points, source_labels)
    optimization = graph.optimize(geometry, geometry)
    optimized_labels = relabel(source_labels, optimization.aliases)
    optimized_surface = output / "predictions" / "stable_tracks_common_surface.ply"
    optimized_surface.parent.mkdir(parents=True, exist_ok=True)
    write_labeled_surface(
        source_surface,
        optimized_labels,
        optimized_surface,
        "Category-agnostic constrained multi-view track stabilization",
    )

    with semantics.open("rb") as source:
        source_semantics = pickle.load(source)
    optimized_semantics, semantic_audit = merge_instance_semantics(
        source_semantics,
        optimization.aliases,
        max_views=args.max_views,
        active_instance_ids=np.unique(optimized_labels),
    )
    optimized_semantic_path = output / "predictions" / "stable_tracks_semantics.pkl"
    with optimized_semantic_path.open("wb") as destination:
        pickle.dump(optimized_semantics, destination, protocol=pickle.HIGHEST_PROTOCOL)

    aliases_payload = {
        "aliases": {str(key): value for key, value in sorted(optimization.aliases.items())},
        "groups": {str(key): list(value) for key, value in optimization.groups.items()},
        "accepted_edges": optimization.accepted_edges,
        "rejected_edges": optimization.rejected_edges,
        "statistics": optimization.statistics,
    }
    write_json(output / "observation_graph.json", aliases_payload)
    with (output / "pair_evidence.csv").open("w", newline="") as destination:
        fields = [
            "first", "second", "positive_frames", "conflict_frames",
            "consensus_ratio", "shared_track_fraction",
            "mean_predicted_coverage", "aabb_gap_m", "prefilter_reasons",
        ]
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in optimization.pair_records:
            row = dict(record)
            row["prefilter_reasons"] = ",".join(row["prefilter_reasons"])
            writer.writerow(row)

    resolved = {
        "schema_version": 1,
        "condition": "sequence_global_category_agnostic_track_stabilization",
        "scope": (
            "Frozen GMMap raycast masks and frozen CropFormer entities; aliases are "
            "decoded on the same common TSDF surface. TSDF labels and GT are not "
            "inputs to graph construction."
        ),
        "scene": args.scene,
        "seed": args.seed,
        "config": vars(config),
        "max_views": args.max_views,
        "source_run": str(run_dir),
        "source_surface": str(surface),
        "source_surface_sha256": sha256(surface),
        "source_semantics": str(semantics),
        "source_semantics_sha256": sha256(semantics),
        "source_manifest_hashes": str(run_dir / "manifest" / "root-source.sha256"),
        "cropformer_dir": str(cropformer_dir),
        "prediction_frames": len(predictions),
        "gt_instance_evaluation_only": str(gt_instance),
        "gt_semantic_evaluation_only": str(gt_semantic),
        "semantic_audit": semantic_audit,
        "graph_seconds": graph_seconds,
    }
    with (output / "config.resolved.yaml").open("w") as destination:
        yaml.safe_dump(resolved, destination, sort_keys=False)
    subprocess.run(
        [
            str(PROJECT_ROOT / "scripts" / "capture-run-manifest.sh"),
            str(output / "manifest"),
        ],
        cwd=str(PROJECT_ROOT),
        check=True,
    )

    environment = os.environ.copy()
    environment.update(
        {
            "OVI_CHECKPOINT_ROOT": "/checkpoints/huggingface",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    if args.postprocess_device == "cuda":
        if environment.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise RuntimeError("CUDA postprocess requires CUDA_DEVICE_ORDER=PCI_BUS_ID")
        if "CUDA_VISIBLE_DEVICES" not in environment:
            raise RuntimeError("CUDA postprocess requires explicit CUDA_VISIBLE_DEVICES")
    postprocessed = output / "postprocessed"
    run_logged(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "postprocess-ovi-run.py"),
            "--surface", str(optimized_surface),
            "--instance-semantics", str(optimized_semantic_path),
            "--gt-instance", str(gt_instance),
            "--output-dir", str(postprocessed),
            "--device", args.postprocess_device,
        ],
        output / "logs" / "postprocess.log",
        environment,
    )
    scene_metrics = output / "scene_metrics.json"
    run_logged(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "evaluate-ovi-scene.py"),
            "--scene", args.scene,
            "--seed", str(args.seed),
            "--gt-instance", str(gt_instance),
            "--gt-semantic", str(gt_semantic),
            "--pred-instance", str(postprocessed / "instance_map_gt.ply"),
            "--pred-semantic", str(postprocessed / "semantic_map_gt.ply"),
            "--work-dir", str(output / "evaluation"),
            "--output", str(scene_metrics),
        ],
        output / "logs" / "evaluation.log",
        environment,
    )
    with scene_metrics.open() as source:
        evaluated = json.load(source)
    evaluated.update(
        {
            "method": "gmmap_track_stable_common",
            "status": "success",
            "completed_stage": "evaluate",
            "run_dir": str(output),
            "track_graph": optimization.statistics,
            "semantic_audit": semantic_audit,
        }
    )
    write_json(output / "metrics_per_scene.json", {"records": [evaluated]})
    summary = {
        "schema_version": 1,
        "status": "success",
        "scene": args.scene,
        "seed": args.seed,
        "statistics": optimization.statistics,
        "semantic_audit": semantic_audit,
        "metrics": evaluated["metrics"],
        "outputs": {
            "surface": str(optimized_surface),
            "semantics": str(optimized_semantic_path),
            "instance_prediction": str(postprocessed / "instance_map_gt.ply"),
            "semantic_prediction": str(postprocessed / "semantic_map_gt.ply"),
        },
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
