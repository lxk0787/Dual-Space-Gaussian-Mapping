#!/usr/bin/env python3
"""Build the complete indoor v25 report from frozen OVI-protocol leaves.

The script never maps a frame or invokes a vision/language model.  It validates
and aggregates existing scene/seed leaves, supplements legacy Replica/ScanNet
leaves with the exact RayFronts-style frequency-weighted IoU, and keeps adapted
RayFronts class-set results in a separate table.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path("/runs/indoor-v25-full-ovi-protocol/report-cache-v2")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party" / "OVI-MAP")]
from gmmapro.evaluation.aggregate import (  # noqa: E402
    aggregate_scene_metrics,
    paired_scene_comparison,
)
from gmmapro.evaluation.instance_partition import instance_partition_diagnostics  # noqa: E402
from gmmapro.evaluation.semantic_metrics import ovi_semantic_summary  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402


REPLICA_SCENES = (
    "office0", "office1", "office2", "office3", "office4",
    "room0", "room1", "room2",
)
SCANNET_SCENES = (
    "scene0011_00", "scene0011_01", "scene0050_00", "scene0050_01",
    "scene0050_02", "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02", "scene0231_00",
    "scene0231_01", "scene0231_02", "scene0378_00", "scene0378_01",
    "scene0378_02", "scene0518_00",
)
SEEDS = (0, 1, 2)
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_fmiou", "semantic_macc", "semantic_accuracy",
    "semantic_instance_ap25", "semantic_instance_ap50",
    "semantic_instance_ap_all",
)
REPLICA_METHODS = (
    "ovi_tsdf", "ovo_slam", "old_causal_gmmap", "indoor_online_v7",
    "ovi_label_gmm_oracle", "indoor_online_v25",
)
DISPLAY = {
    "ovi_tsdf": "OVI-MAP (TSDF)",
    "ovo_slam": "OVO-SLAM",
    "old_causal_gmmap": "old causal GMMap",
    "indoor_online_v7": "online instance GMM v7",
    "ovi_label_gmm_oracle": "OVI-label GMM-2048 oracle",
    "indoor_online_v25": "online instance GMM v25",
    "rayfronts_naradio": "RayFronts/NARADIO adapted",
}
V25_REPLICA_ROOTS = (
    Path("/runs/indoor-v25-responsibility-decoder-full200-dev"),
    Path("/runs/indoor-v25-responsibility-decoder-full200-heldout"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-shard-a-seed0"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-shard-b-seed0"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-shard-c-seed0"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-determinism-office0"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-seed12-shard-a"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-seed12-shard-b"),
    Path("/runs/indoor-v25-full-ovi-protocol/replica-seed12-shard-c"),
)
V25_SCANNET_ROOTS = (
    Path("/runs/indoor-v25-full-ovi-protocol/scannet-shard-a"),
    Path("/runs/indoor-v25-full-ovi-protocol/scannet-shard-b"),
    Path("/runs/indoor-v25-full-ovi-protocol/scannet-seed12-shard-a"),
    Path("/runs/indoor-v25-full-ovi-protocol/scannet-seed12-shard-b"),
    Path("/runs/indoor-v25-full-ovi-protocol/scannet-seed12-shard-c"),
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_path(run: Path) -> Path:
    for name in ("scene_metrics.json", "metrics.json"):
        candidate = run / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no metric JSON in {run}")


def prediction_paths(payload: dict, source: Path) -> tuple[Path, Path, Path, Path]:
    inputs, outputs = payload.get("inputs", {}), payload.get("outputs", {})
    gt_instance = Path(inputs["gt_instance"])
    gt_semantic = Path(inputs["gt_semantic"])
    pred_instance = Path(inputs.get("pred_instance") or outputs["predicted_instance"])
    pred_semantic = Path(inputs.get("pred_semantic") or outputs["predicted_semantic"])
    # One recovered office1 oracle retained pre-move absolute provenance while
    # the actual, byte-complete predictions were moved together with metrics.
    # Prefer declared paths, but make this relocation explicit and local.
    if not pred_instance.is_file():
        relocated = source.parent / "predictions" / "instance_map_gt.ply"
        if relocated.is_file():
            pred_instance = relocated
    if not pred_semantic.is_file():
        relocated = source.parent / "predictions" / "semantic_map_gt.ply"
        if relocated.is_file():
            pred_semantic = relocated
    return gt_instance, gt_semantic, pred_instance, pred_semantic


def supplemented_record(path: Path, method: str, dataset: str) -> dict:
    payload = read_json(path)
    metrics = dict(payload.get("metrics", {}))
    gt_i, gt_s, pred_i, pred_s = prediction_paths(payload, path)
    for item in (gt_i, gt_s, pred_i, pred_s):
        if not item.is_file():
            raise FileNotFoundError(f"missing declared/relocated surface: {item}")
    source_digest = sha256(path)
    cache_key = hashlib.sha256(
        f"v2\0{dataset}\0{method}\0{path.resolve()}\0{source_digest}".encode()
    ).hexdigest()
    cache_path = CACHE_ROOT / f"{cache_key}.json"
    if cache_path.is_file():
        cached = read_json(cache_path)
        execution = cached.get("execution")
        if execution is not None and "skipped_invalid_pose_frames" not in execution:
            execution["skipped_invalid_pose_frames"] = (
                int(execution["attempted_frames"]) - int(execution["completed_frames"])
            )
            cache_path.write_text(json.dumps(cached, sort_keys=True), encoding="utf-8")
        return cached
    task = "Replica" if dataset == "replica" else "NYU40"
    _, _, _, valid_ids = init_label_colormap(task)
    if "semantic_fmiou" not in metrics:
        gt = np.asarray(PlyData.read(str(gt_s), mmap=True)["vertex"].data["label"])
        pred = np.asarray(PlyData.read(str(pred_s), mmap=True)["vertex"].data["label"])
        metrics.update(ovi_semantic_summary(gt, pred, valid_ids))
    diagnostics = payload.get("instance_partition_diagnostics", {}).get(
        "fragmentation_merge"
    )
    if diagnostics is None and all(
        key in payload.get("diagnostics", {})
        for key in ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error")
    ):
        diagnostics = payload["diagnostics"]
    if diagnostics is None:
        gt = np.asarray(PlyData.read(str(gt_i), mmap=True)["vertex"].data["label"])
        pred = np.asarray(PlyData.read(str(pred_i), mmap=True)["vertex"].data["label"])
        diagnostics = instance_partition_diagnostics(gt, pred)["fragmentation_merge"]
    selected = {
        name: float(metrics[name]) for name in METRICS if metrics.get(name) is not None
    }
    selected.update({
        "foreground_unlabeled_fraction": float(
            diagnostics["foreground_unlabeled_fraction"]
        ),
        "fragmentation_error": float(diagnostics["fragmentation_error"]),
        "merge_error": float(diagnostics["merge_error"]),
    })
    record = {
        "dataset": dataset,
        "method": method,
        "scene": str(payload["scene"]),
        "seed": int(payload["seed"]),
        "status": str(payload.get("status", "success")),
        "metrics": selected,
        "source": str(path.resolve()),
        "source_sha256": source_digest,
        "inputs": {
            "gt_instance": str(gt_i), "gt_semantic": str(gt_s),
            "pred_instance": str(pred_i), "pred_semantic": str(pred_s),
        },
    }
    if method == "indoor_online_v25":
        run = path.parent
        required = (
            "scene_metrics.json", "performance.json", "config.resolved.yaml",
            "launcher.resolved.json", "timing_per_frame.csv",
            "serialized_map/map.gmmap", "serialized_map/object_table.npz",
            "serialized_map/lineage_instance_gmm.bin",
            "serialized_map/lineage_gmm_observation_state.npz",
        )
        missing = [name for name in required if not (run / name).is_file()]
        if missing:
            raise FileNotFoundError(f"incomplete v25 leaf {run}: {missing}")
        performance = read_json(run / "performance.json")
        attempted = int(performance.get("attempted_frames", 0))
        completed = int(performance.get("completed_frames", 0))
        if completed <= 0 or completed > attempted:
            raise RuntimeError(f"invalid frame count in {run}: {completed}/{attempted}")
        if dataset == "replica" and (attempted, completed) != (200, 200):
            raise RuntimeError(f"incomplete Replica frame count in {run}")
        statistics = performance.get("map_statistics", {})
        memory = performance.get("map_memory", {})
        record["artifact_audit"] = {
            "status": "complete",
            "required_files": {
                name: {"bytes": (run / name).stat().st_size,
                       "sha256": sha256(run / name)} for name in required
            },
        }
        record["execution"] = {
            "attempted_frames": attempted,
            "completed_frames": completed,
            "skipped_invalid_pose_frames": attempted - completed,
            "elapsed_s": float(performance["elapsed_s"]),
            "end_to_end_fps": float(performance["end_to_end_fps"]),
            "latency_p50_s": float(performance["latency_p50_s"]),
            "latency_p95_s": float(performance["latency_p95_s"]),
            "peak_rss_bytes": int(performance.get("peak_rss_bytes", 0)),
            "peak_vram_bytes": int(performance.get("peak_vram_bytes", 0)),
            "vlm_queries": int(performance.get("vlm_queries", 0)),
            "serialization": performance.get("serialization", {}),
            "map_memory": {
                key: memory.get(key) for key in (
                    "total_accounted", "total_system_with_surface_control",
                    "identity_conditioned_lineage_gmm", "object_table", "serialized",
                )
            },
            "map_statistics": {
                key: statistics.get(key) for key in (
                    "occupied_components", "free_components", "objects",
                    "lineage_gmm_components", "lineage_gmm_objects",
                    "lineage_gmm_incremental_updates", "lineage_gmm_fits",
                    "occupied_evidence_entries",
                )
            },
        }
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    temporary.replace(cache_path)
    return record


def supplement_task(task: tuple[Path, str, str]) -> dict:
    return supplemented_record(*task)


def unique_v25(root_paths: tuple[Path, ...], scene: str, seed: int) -> tuple[Path, list[str]]:
    candidates = []
    for root in root_paths:
        candidate = root / "gmmap_ovi_instance_gmm" / scene / f"seed-{seed}"
        if (candidate / "scene_metrics.json").is_file():
            candidates.append(candidate / "scene_metrics.json")
    if not candidates:
        raise FileNotFoundError(f"missing v25 {scene}/seed-{seed}")
    candidates.sort(key=lambda item: str(item))
    fingerprints = {sha256(item) for item in candidates}
    if len(fingerprints) > 1:
        # CUDA reductions are allowed to differ numerically across independent
        # reruns.  Prefer the first declared root and retain every duplicate in
        # the manifest rather than silently averaging duplicate cells.
        duplicates = [str(item.resolve()) for item in candidates[1:]]
    else:
        duplicates = [str(item.resolve()) for item in candidates[1:]]
    return candidates[0], duplicates


def load_v25(dataset: str) -> tuple[list[dict], list[dict]]:
    scenes = REPLICA_SCENES if dataset == "replica" else SCANNET_SCENES
    roots = V25_REPLICA_ROOTS if dataset == "replica" else V25_SCANNET_ROOTS
    records, duplicates = [], []
    for scene in scenes:
        for seed in SEEDS:
            path, extra = unique_v25(roots, scene, seed)
            records.append(supplemented_record(path, "indoor_online_v25", dataset))
            if extra:
                duplicates.append({
                    "scene": scene, "seed": seed, "selected": str(path.resolve()),
                    "excluded_duplicate_leaves": extra,
                })
    return records, duplicates


def load_replica_baselines() -> dict[str, list[dict]]:
    coverage = read_json(ROOT / "reports/latest/unified_baseline_matrix/coverage.json")
    result = {method: [] for method in REPLICA_METHODS if method != "indoor_online_v25"}
    tasks = []
    for cell in coverage["cells"]["replica"]:
        method = cell["method"]
        if method not in result or cell["status"] != "success":
            continue
        tasks.append((Path(cell["artifact"]), method, "replica"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = pool.map(supplement_task, tasks)
        for row in rows:
            result[row["method"]].append(row)
    return result


def load_scannet_baselines() -> dict[str, list[dict]]:
    payload = read_json(ROOT / "reports/latest/scannet_dual_protocol_v1/scene_wise.json")
    result = {"ovi_tsdf": [], "indoor_online_v7": []}
    tasks = []
    for row in payload["ovi18"]:
        method = row.get("method")
        if method == "gmmap_ovi_instance_gmm":
            method = "indoor_online_v7"
        if method not in result or row.get("status") != "success":
            continue
        tasks.append((Path(row["_source"]), method, "scannet"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = pool.map(supplement_task, tasks)
        for row in rows:
            result[row["method"]].append(row)
    return result


def aggregate(records: list[dict], scenes: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    return aggregate_scene_metrics(
        records, scenes, expected_seeds=seeds,
        bootstrap_samples=20000, bootstrap_seed=20260908,
    )


def paired(candidate: dict, baseline: dict) -> dict:
    common = sorted(set(candidate.get("aggregate", {})) & set(baseline.get("aggregate", {})))
    return {
        metric: paired_scene_comparison(
            candidate, baseline, metric, bootstrap_samples=20000,
            bootstrap_seed=20260908 + index,
        )
        for index, metric in enumerate(common)
    }


def execution_aggregate(records: list[dict], scenes: tuple[str, ...]) -> dict:
    rows = []
    for record in records:
        execution = record["execution"]
        serialization = execution["serialization"]
        memory = execution["map_memory"]
        statistics = execution["map_statistics"]
        rows.append({
            "scene": record["scene"], "seed": record["seed"], "status": "success",
            "metrics": {
                "end_to_end_fps": execution["end_to_end_fps"],
                "latency_p50_s": execution["latency_p50_s"],
                "latency_p95_s": execution["latency_p95_s"],
                "peak_rss_bytes": execution["peak_rss_bytes"],
                "peak_vram_bytes": execution["peak_vram_bytes"],
                "vlm_queries": execution["vlm_queries"],
                "compact_total_serialized_bytes": serialization.get("total_serialized", 0),
                "native_map_serialized_bytes": serialization.get("native_map_serialized", 0),
                "lineage_gmm_serialized_bytes": serialization.get(
                    "lineage_gmm_model_serialized", 0
                ),
                "system_with_surface_control_serialized_bytes": serialization.get(
                    "total_system_with_surface_control", 0
                ),
                "compact_map_accounted_bytes": memory.get("total_accounted", 0),
                "occupied_gaussians": statistics.get("occupied_components", 0),
                "free_gaussians": statistics.get("free_components", 0),
                "instance_gmm_components": statistics.get("lineage_gmm_components", 0),
                "objects": statistics.get("objects", 0),
                "skipped_invalid_pose_frames": execution["skipped_invalid_pose_frames"],
            },
        })
    return aggregate(rows, scenes, SEEDS)


def write_csv(records: list[dict], path: Path) -> None:
    names = sorted({name for row in records for name in row.get("metrics", {})})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dataset", "method", "scene", "seed", "status", "source"] + names)
        for row in records:
            writer.writerow([
                row["dataset"], row["method"], row["scene"], row["seed"],
                row["status"], row["source"],
            ] + [row.get("metrics", {}).get(name) for name in names])


def save(figure, output: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def aggregate_figure(aggregates: dict, methods: tuple[str, ...], output: Path,
                     dataset: str) -> None:
    keys = ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou",
            "semantic_fmiou", "semantic_macc", "semantic_instance_ap50")
    x = np.arange(len(keys)); width = .82 / len(methods)
    figure, axis = plt.subplots(figsize=(15, 6.4))
    for index, method in enumerate(methods):
        values = [aggregates[method]["aggregate"].get(key, {}).get("macro_mean", np.nan)
                  for key in keys]
        coverage = (f"{aggregates[method]['successful_cells']}/"
                    f"{aggregates[method]['expected_cells']}")
        axis.bar(x + (index - (len(methods)-1)/2)*width, values, width,
                 label=f"{DISPLAY[method]} ({coverage})")
    axis.set_xticks(x, [key.replace("instance_", "inst-").replace("semantic_", "sem-")
                        for key in keys], rotation=18, ha="right")
    axis.set_ylim(0, .85); axis.grid(axis="y", alpha=.2)
    axis.set_ylabel("scene-macro score"); axis.set_title(f"{dataset}: frozen OVI protocol")
    axis.legend(fontsize=7.5, ncols=2)
    slug = dataset.lower().replace(" ", "_").replace("-", "_")
    save(figure, output, f"01_{slug}_aggregate")


def delta_heatmap(candidate: dict, baseline: dict, scenes: tuple[str, ...],
                  output: Path, dataset: str) -> None:
    keys = ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou",
            "semantic_fmiou", "semantic_macc", "semantic_instance_ap50")
    values = np.asarray([
        [candidate["per_scene"][scene]["metrics"][key]["mean"]
         - baseline["per_scene"][scene]["metrics"][key]["mean"] for key in keys]
        for scene in scenes
    ])
    limit = max(.02, float(np.max(np.abs(values))))
    figure, axis = plt.subplots(figsize=(13, max(5, .43*len(scenes))))
    image = axis.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for row in range(len(scenes)):
        for col in range(len(keys)):
            axis.text(col, row, f"{values[row,col]:+.3f}", ha="center", va="center",
                      fontsize=7, color="white" if abs(values[row,col]) > .55*limit else "black")
    axis.set_yticks(np.arange(len(scenes)), scenes)
    axis.set_xticks(np.arange(len(keys)), [key.replace("instance_", "inst-").replace("semantic_", "sem-") for key in keys], rotation=25, ha="right")
    axis.set_title(f"{dataset}: v25 − OVI (seed-mean within scene)")
    figure.colorbar(image, ax=axis, label="score difference")
    slug = dataset.lower().replace(" ", "_").replace("-", "_")
    save(figure, output, f"02_{slug}_v25_minus_ovi")


def scene_plot(aggregates: dict, scenes: tuple[str, ...], output: Path,
               dataset: str) -> None:
    keys = ("instance_miou", "instance_ap50", "semantic_miou", "semantic_fmiou")
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
    x = np.arange(len(scenes))
    for axis, key in zip(axes.ravel(), keys):
        for method, marker in (("ovi_tsdf", "o"), ("indoor_online_v7", "s"),
                               ("indoor_online_v25", "^")):
            if method not in aggregates:
                continue
            values = [aggregates[method]["per_scene"][scene]["metrics"][key]["mean"]
                      for scene in scenes]
            axis.plot(x, values, marker=marker, linewidth=1.2, label=DISPLAY[method])
        axis.set_title(key); axis.grid(alpha=.2); axis.set_ylim(bottom=0)
    for axis in axes[-1]:
        axis.set_xticks(x, scenes, rotation=50, ha="right", fontsize=8)
    axes[0,0].legend(fontsize=8)
    figure.suptitle(f"{dataset}: scene-wise OVI-protocol scores")
    slug = dataset.lower().replace(" ", "_").replace("-", "_")
    save(figure, output, f"03_{slug}_scene_wise")


def table(aggregates: dict, methods: tuple[str, ...]) -> list[str]:
    keys = ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
            "semantic_miou", "semantic_fmiou", "semantic_macc",
            "semantic_instance_ap50")
    lines = [
        "| method | coverage | inst mIoU | AP25 | AP50 | AP75 | sem mIoU | f-mIoU | mAcc | SI-AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        aggregate = aggregates[method]
        values = []
        for key in keys:
            item = aggregate["aggregate"].get(key)
            values.append("—" if item is None else f"{item['macro_mean']:.4f}")
        lines.append(
            f"| {DISPLAY[method]} | {aggregate['successful_cells']}/{aggregate['expected_cells']} | "
            + " | ".join(values) + " |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/latest/indoor_ovi_protocol_v25")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    replica = load_replica_baselines()
    replica["indoor_online_v25"], replica_duplicates = load_v25("replica")
    replica_aggregates = {}
    for method, rows in replica.items():
        seeds = (0,) if method == "ovo_slam" else SEEDS
        replica_aggregates[method] = aggregate(rows, REPLICA_SCENES, seeds)

    scannet = load_scannet_baselines()
    scannet["indoor_online_v25"], scannet_duplicates = load_v25("scannet")
    scannet_aggregates = {
        method: aggregate(rows, SCANNET_SCENES, SEEDS) for method, rows in scannet.items()
    }
    paired_results = {
        "replica_v25_minus_ovi": paired(
            replica_aggregates["indoor_online_v25"], replica_aggregates["ovi_tsdf"]
        ),
        "replica_v25_minus_v7": paired(
            replica_aggregates["indoor_online_v25"], replica_aggregates["indoor_online_v7"]
        ),
        "scannet_v25_minus_ovi": paired(
            scannet_aggregates["indoor_online_v25"], scannet_aggregates["ovi_tsdf"]
        ),
        "scannet_v25_minus_v7": paired(
            scannet_aggregates["indoor_online_v25"], scannet_aggregates["indoor_online_v7"]
        ),
    }
    execution = {
        "replica_v25": execution_aggregate(replica["indoor_online_v25"], REPLICA_SCENES),
        "scannet_v25": execution_aggregate(scannet["indoor_online_v25"], SCANNET_SCENES),
    }
    records = [row for rows in replica.values() for row in rows]
    records += [row for rows in scannet.values() for row in rows]
    write_csv(records, args.output / "scene_seed_metrics.csv")
    (args.output / "scene_wise.json").write_text(
        json.dumps({"replica": replica, "scannet_ovi18_nyu40": scannet}, indent=2,
                   sort_keys=True) + "\n", encoding="utf-8"
    )
    class_sets = read_json(
        ROOT / "reports/latest/scannet_protocol_class_sets_v1/aggregate.json"
    )
    aggregate_payload = {
        "schema_version": 1,
        "replica_ovi8": replica_aggregates,
        "scannet_ovi18_nyu40": scannet_aggregates,
        "scannet_ovi18_adapted_class_sets_existing": class_sets,
        "paired": paired_results,
        "execution": execution,
        "duplicates_excluded": {
            "replica": replica_duplicates, "scannet": scannet_duplicates,
        },
        "failures": [
            {"dataset": dataset, "method": method, **failure}
            for dataset, groups in (("replica", replica_aggregates),
                                    ("scannet", scannet_aggregates))
            for method, aggregate_payload_item in groups.items()
            for failure in aggregate_payload_item["failures"]
        ],
        "non_cell_execution_attempts": [
            {
                "status": "failed_preflight",
                "device": 5,
                "reason": "installed PyTorch build does not support Blackwell sm_120; failed before frame 1",
                "included_in_metrics": False,
            },
            {
                "status": "aborted_duplicate",
                "path": "/runs/indoor-v25-full-ovi-protocol/replica-shard-b-seed12/gmmap_ovi_instance_gmm/office4/seed-1",
                "reason": "superseded partial duplicate; formal shard-c leaf is used",
                "included_in_metrics": False,
            },
            {
                "status": "aborted_duplicate",
                "path": "/runs/indoor-v25-full-ovi-protocol/replica-seed12-shard-a/gmmap_ovi_instance_gmm/office3/seed-1",
                "reason": "queue entered a duplicate scene before safe-boundary termination; formal shard-c leaf is used",
                "included_in_metrics": False,
            },
            {
                "status": "interrupted_then_recovered",
                "cells": [
                    "scene0050_02/seed-2 (209 frame artifacts observed)",
                    "scene0168_01/seed-1 (1 frame artifact observed)",
                    "scene0378_01/seed-2 (42 frame artifacts observed)",
                ],
                "reason": "foreground runner lifetime ended at a conversation boundary; same frozen cells were rerun to successful completion",
                "included_in_metrics": True,
            },
        ],
    }
    (args.output / "aggregate.json").write_text(
        json.dumps(aggregate_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "generated_at_utc": subprocess.check_output(
            ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True
        ).strip(),
        "integration_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "ovi_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "third_party/OVI-MAP", text=True
        ).strip(),
        "gmmap_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "third_party/GMMap", text=True
        ).strip(),
        "preset": "indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder",
        "replica": {"scenes": REPLICA_SCENES, "seeds": SEEDS,
                    "selected_frames": "0:2000:10"},
        "scannet": {"scenes": SCANNET_SCENES, "seeds": SEEDS,
                    "selected_frames": "official per-scene OVI ranges"},
        "bootstrap": {"samples": 20000, "seed": 20260908},
        "v25_replica_roots": [str(path) for path in V25_REPLICA_ROOTS],
        "v25_scannet_roots": [str(path) for path in V25_SCANNET_ROOTS],
        "legacy_baseline_index": "reports/latest/unified_baseline_matrix/coverage.json",
        "scannet_baseline_index": "reports/latest/scannet_dual_protocol_v1/scene_wise.json",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    replica_methods = REPLICA_METHODS
    scannet_methods = ("ovi_tsdf", "indoor_online_v7", "indoor_online_v25")
    aggregate_figure(replica_aggregates, replica_methods, args.output, "Replica OVI-8")
    aggregate_figure(scannet_aggregates, scannet_methods, args.output, "ScanNet OVI-18 NYU40")
    delta_heatmap(replica_aggregates["indoor_online_v25"], replica_aggregates["ovi_tsdf"],
                  REPLICA_SCENES, args.output, "Replica OVI-8")
    delta_heatmap(scannet_aggregates["indoor_online_v25"], scannet_aggregates["ovi_tsdf"],
                  SCANNET_SCENES, args.output, "ScanNet OVI-18 NYU40")
    scene_plot(replica_aggregates, REPLICA_SCENES, args.output, "Replica OVI-8")
    scene_plot(scannet_aggregates, SCANNET_SCENES, args.output, "ScanNet OVI-18 NYU40")

    adapted_lines = [
        "## Existing ScanNet semantic-only class-set adaptations", "",
        "These rows reuse the already completed OVI-18 projection under the two RayFronts-style "
        "NYU40 class filters. They are semantic-only and are intentionally separate from the "
        "all-NYU40 instance table. The GMMap row here is v7; v25 has not been selectively "
        "reclassified on these filtered sets.", "",
        "| class set | method | coverage | sem mIoU | f-mIoU | mAcc | accuracy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    adapted_display = {
        "ovi_tsdf": "OVI-MAP", "gmmap_ovi_instance_gmm": "online GMM v7",
        "rayfronts_naradio": "RayFronts/NARADIO",
    }
    for condition in ("without_structure", "with_structure"):
        for method in ("rayfronts_naradio", "ovi_tsdf", "gmmap_ovi_instance_gmm"):
            record = class_sets["ovi18_nyu40"][condition][method]
            values = record["aggregate"]
            adapted_lines.append(
                f"| {condition.replace('_', ' ')} | {adapted_display[method]} | "
                f"{record['successful_cells']}/54 | "
                f"{values['semantic_miou']['macro_mean']:.4f} | "
                f"{values['semantic_fmiou']['macro_mean']:.4f} | "
                f"{values['semantic_macc']['macro_mean']:.4f} | "
                f"{values['semantic_accuracy']['macro_mean']:.4f} |"
            )
    adapted_lines += [
        "", "## Published reference values (not pooled with local runs)", "",
        "| publication/protocol | inst mIoU | AP25 | AP50 | AP75 | sem mIoU | f-mIoU | mAcc/accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    paper = class_sets["paper_reported"]
    ovi_paper = paper["ovi_map_scannet200"]
    adapted_lines.append(
        f"| OVI-MAP paper · ScanNet200 | {ovi_paper['instance_miou']:.4f} | "
        f"{ovi_paper['instance_ap25']:.4f} | {ovi_paper['instance_ap50']:.4f} | "
        f"{ovi_paper['instance_ap75']:.4f} | {ovi_paper['semantic_miou']:.4f} | — | "
        f"{ovi_paper['semantic_macc']:.4f} mAcc |"
    )
    for key, label in (
        ("rayfronts_scannet12_without_structure", "RayFronts paper · ScanNet12 without structure"),
        ("rayfronts_scannet12_with_structure", "RayFronts paper · ScanNet12 with structure"),
    ):
        item = paper[key]
        adapted_lines.append(
            f"| {label} | — | — | — | — | {item['semantic_miou']:.4f} | "
            f"{item['semantic_fmiou']:.4f} | {item['semantic_accuracy']:.4f} accuracy |"
        )
    adapted_lines.append("")

    lines = [
        "# Indoor v25 — complete frozen OVI-protocol evaluation", "",
        "This is the complete local indoor evaluation of the frozen v25 responsibility decoder. "
        "Every stochastic method uses seed-mean within scene, then an unweighted scene macro; "
        "the machine-readable aggregate contains scene standard deviations and 20,000-resample "
        "scene-bootstrap 95% confidence intervals. OVO-SLAM is deterministic and has one applicable "
        "seed. Missing and failed cells are never removed.", "",
        "## Replica OVI-8", "",
        *table(replica_aggregates, replica_methods), "",
        "## ScanNet OVI-18 — local NYU40 adaptation", "",
        "These are local OVI-18 executions on the same NYU40-labelled GT surface and evaluation "
        "code. They must not be presented as a reproduction of OVI's published ScanNet200 table.", "",
        *table(scannet_aggregates, scannet_methods), "",
        *adapted_lines,
        "## Paired findings", "",
        f"On Replica, v25−OVI changes instance mIoU/AP25/AP50 and semantic mIoU/f-mIoU by "
        f"`{paired_results['replica_v25_minus_ovi']['instance_miou']['candidate_minus_baseline']['mean']:+.4f}`/"
        f"`{paired_results['replica_v25_minus_ovi']['instance_ap25']['candidate_minus_baseline']['mean']:+.4f}`/"
        f"`{paired_results['replica_v25_minus_ovi']['instance_ap50']['candidate_minus_baseline']['mean']:+.4f}` and "
        f"`{paired_results['replica_v25_minus_ovi']['semantic_miou']['candidate_minus_baseline']['mean']:+.4f}`/"
        f"`{paired_results['replica_v25_minus_ovi']['semantic_fmiou']['candidate_minus_baseline']['mean']:+.4f}`. "
        "The largest AP50 regression is office2; room scenes retain semantic gains but lower instance mIoU.", "",
        f"On ScanNet, v25−OVI changes instance mIoU/AP25/AP50 and semantic mIoU/f-mIoU by "
        f"`{paired_results['scannet_v25_minus_ovi']['instance_miou']['candidate_minus_baseline']['mean']:+.4f}`/"
        f"`{paired_results['scannet_v25_minus_ovi']['instance_ap25']['candidate_minus_baseline']['mean']:+.4f}`/"
        f"`{paired_results['scannet_v25_minus_ovi']['instance_ap50']['candidate_minus_baseline']['mean']:+.4f}` and "
        f"`{paired_results['scannet_v25_minus_ovi']['semantic_miou']['candidate_minus_baseline']['mean']:+.4f}`/"
        f"`{paired_results['scannet_v25_minus_ovi']['semantic_fmiou']['candidate_minus_baseline']['mean']:+.4f}`. "
        "scene0050_01 and scene0231_00 dominate the semantic regression; scene0378_02 and scene0518_00 exceed OVI instance mIoU.", "",
        "All paired per-scene differences and 20,000-resample scene-bootstrap CIs are in "
        "`aggregate.json.paired`; no thresholds were changed after observing these scenes.", "",
        "## Runtime and representation accounting", "",
        f"Replica v25 scene-macro end-to-end FPS is "
        f"`{execution['replica_v25']['aggregate']['end_to_end_fps']['macro_mean']:.4f}`; "
        f"compact serialization is "
        f"`{execution['replica_v25']['aggregate']['compact_total_serialized_bytes']['macro_mean']/2**20:.2f} MiB` "
        "per scene on average. The separately reported `system_with_surface_control` includes the OVI TSDF association shadow used by this common-surface condition and must not be claimed as a full-GMMap memory result.", "",
        f"ScanNet v25 scene-macro end-to-end FPS is "
        f"`{execution['scannet_v25']['aggregate']['end_to_end_fps']['macro_mean']:.4f}` and compact serialization is "
        f"`{execution['scannet_v25']['aggregate']['compact_total_serialized_bytes']['macro_mean']/2**20:.2f} MiB`. "
        "Per-scene/seed peak RSS, VRAM, Gaussian counts, object counts, skipped invalid poses and serialization fields are retained in `scene_wise.json`.", "",
        "## Metric definitions", "",
        "- `f-mIoU` exactly follows the RayFronts implementation: per-class IoU weighted by GT "
        "frequency; class 0/background contributes when it is present in the protocol class set.",
        "- `AP25/AP50/AP75` retain OVI's released evaluator aliases. `SI-AP50` is semantic-instance AP50.",
        "- The OVI-label GMM-2048 row is an offline representation oracle, not an online method.",
        "- Adapted RayFronts semantic-only results with/without structural classes remain in "
        "`aggregate.json.scannet_ovi18_adapted_class_sets_existing`; they are not pooled with the "
        "all-NYU40 instance table above.", "",
        "## Artifacts", "",
        "- `scene_wise.json` and `scene_seed_metrics.csv`: every raw scene/seed metric and source path.",
        "- `aggregate.json`: strict aggregation, failures, excluded duplicate attempts and class-set references.",
        "- `01_*`: complete aggregate comparison; `02_*`: v25−OVI per-scene delta heatmaps; "
        "`03_*`: scene-wise trajectories.", "",
    ]
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
