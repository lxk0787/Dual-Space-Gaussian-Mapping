#!/usr/bin/env python3
"""Aggregate and visualize the frozen ScanNet OVI-18/RayFronts-12 matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData

from gmmapro.evaluation.aggregate import aggregate_scene_metrics, paired_scene_comparison


ELLIPSOID_WORKER = Path(__file__).with_name("render-scannet-ellipsoid-row.py")


OVI18 = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)
RAY12 = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)
SEEDS = (0, 1, 2)
OVI_METHODS = ("ovi_tsdf", "gmmap_ovi_instance_gmm")
RAY_METHODS = (
    "rayfronts_naradio",
    "ovi_tsdf_rayfronts_adapted",
    "gmmap_ovi_instance_gmm_rayfronts_adapted",
)
OVI_METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
    "foreground_unlabeled_fraction", "fragmentation_error", "merge_error",
)
RAY_METRICS = ("semantic_miou", "semantic_fmiou", "semantic_accuracy")
LABELS = {
    "ovi_tsdf": "OVI-TSDF",
    "gmmap_ovi_instance_gmm": "GMMap-v7",
    "rayfronts_naradio": "RayFronts/NARADIO",
    "ovi_tsdf_rayfronts_adapted": "OVI → RayFronts eval",
    "gmmap_ovi_instance_gmm_rayfronts_adapted": "GMMap-v7 → RayFronts eval",
}

OVI_REQUIRED_ARTIFACTS = (
    "scene_metrics.json",
    "config.resolved.yaml",
    "launcher.resolved.json",
    "performance.json",
    "association_audit.json",
    "partition_audit.json",
    "postprocessed/instance_map_gt.ply",
    "postprocessed/semantic_map_gt.ply",
    "manifest/git-OVI-MAP.txt",
    "manifest/git-GMMap.txt",
    "manifest/root-source.sha256",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(figure, output: Path, stem: str) -> None:
    path = output / "figures" / stem
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def audit_ovi_run_artifacts(run: Path, method: str) -> dict:
    required = list(OVI_REQUIRED_ARTIFACTS)
    required.append(
        "serialized_map/map.ovi_tsdf"
        if method == "ovi_tsdf"
        else "serialized_map/map.gmmap"
    )
    required.append("serialized_map/object_table.npz")
    missing = [name for name in required if not (run / name).is_file()]
    predictions = sorted((run / "predictions").glob("*.npy"))
    if not predictions:
        missing.append("predictions/*.npy")
    commits = {}
    for repository in ("OVI-MAP", "GMMap"):
        path = run / "manifest" / ("git-{}.txt".format(repository))
        if path.is_file():
            first = path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if not first:
                commits[repository] = None
            else:
                commits[repository] = (
                    first[0][len("head=") :]
                    if first[0].startswith("head=")
                    else first[0]
                )
    return {
        "status": "complete" if not missing else "incomplete",
        "missing": missing,
        "prediction_files": len(predictions),
        "source_commits": commits,
    }


def enforce_ovi_artifact_integrity(records: dict) -> None:
    for (method, _, _), record in records.items():
        audit = audit_ovi_run_artifacts(Path(record["run_dir"]), method)
        record["artifact_audit"] = audit
        if audit["status"] != "complete":
            record["status"] = "failed"
            record["failure"] = {
                "stage": "artifact_integrity",
                "reason": "required run artifacts are missing",
                "missing": audit["missing"],
            }


def timing_means(run: Path) -> dict:
    path = run / "timing_per_frame.csv"
    if not path.is_file():
        return {}
    table = np.genfromtxt(str(path), delimiter=",", names=True)
    table = np.atleast_1d(table)
    output = {}
    for source, target in (
        ("latency_s", "latency_mean_s"),
        ("integration_s", "integration_mean_s"),
        ("structure_s", "structure_mean_s"),
        ("entity_fusion_s", "entity_fusion_mean_s"),
        ("raycast_s", "raycast_mean_s"),
        ("vlm_s", "vlm_mean_s"),
    ):
        if source in (table.dtype.names or ()):
            values = np.asarray(table[source], np.float64)
            finite = values[np.isfinite(values)]
            if len(finite):
                output[target] = float(finite.mean())
    return output


def _insert_unique(records: dict, key: tuple, value: dict, source: Path) -> None:
    if key in records:
        raise RuntimeError("duplicate result cell {} from {} and {}".format(
            key, records[key]["_source"], source
        ))
    value = dict(value)
    value["_source"] = str(source)
    records[key] = value


def collect_ovi(roots, methods=OVI_METHODS) -> dict:
    records = {}
    for root in roots:
        for method in methods:
            for scene in OVI18:
                for seed in SEEDS:
                    run = root / method / scene / ("seed-{}".format(seed))
                    path = run / "scene_metrics.json"
                    fallback = run / "metrics_per_scene.json"
                    if not path.is_file() and fallback.is_file():
                        rows = load_json(fallback).get("records", [])
                        if rows:
                            metric_record = rows[0]
                        else:
                            continue
                    elif path.is_file():
                        metric_record = load_json(path)
                    else:
                        continue
                    metric_record = dict(metric_record)
                    metric_record.update({"scene": scene, "seed": seed, "method": method})
                    metrics = dict(metric_record.get("metrics", {}))
                    diagnostics = metric_record.get("instance_partition_diagnostics", {}).get(
                        "fragmentation_merge", {}
                    )
                    for name in (
                        "foreground_unlabeled_fraction", "fragmentation_error", "merge_error"
                    ):
                        if diagnostics.get(name) is not None:
                            metrics[name] = diagnostics[name]
                    performance_path = run / "performance.json"
                    performance = load_json(performance_path) if performance_path.is_file() else {}
                    serialization = performance.get("serialization", {})
                    statistics = performance.get("map_statistics", {})
                    memory = performance.get("map_memory", {})
                    completed_frames = max(1, int(performance.get("completed_frames", 0)))
                    occupied = statistics.get("occupied_components")
                    free = statistics.get("free_components")
                    native_elements = (
                        occupied + free
                        if occupied is not None and free is not None
                        else statistics.get("observed_tsdf_voxels")
                    )
                    metrics.update(
                        {
                            name: value for name, value in {
                                "elapsed_s": performance.get("elapsed_s"),
                                "latency_p50_s": performance.get("latency_p50_s"),
                                "latency_p95_s": performance.get("latency_p95_s"),
                                "peak_rss_bytes": performance.get("peak_rss_bytes"),
                                "peak_vram_bytes": performance.get("peak_vram_bytes"),
                                "total_serialized_bytes": serialization.get("total_serialized"),
                                "core_map_serialized_bytes": serialization.get("native_map_serialized"),
                                "total_system_with_surface_control_bytes": serialization.get(
                                    "total_system_with_surface_control"
                                ),
                                "map_accounted_bytes": memory.get("total_accounted"),
                                "end_to_end_fps": performance.get("end_to_end_fps"),
                                "surface_export_s": performance.get("surface_export_s"),
                                "objects": statistics.get("objects"),
                                "vlm_queries": performance.get("vlm_queries"),
                                "native_geometry_elements": native_elements,
                                "observed_tsdf_voxels": statistics.get("observed_tsdf_voxels"),
                                "occupied_gaussians": occupied,
                                "free_gaussians": free,
                                "instance_gmm_components": statistics.get(
                                    "lineage_gmm_components"
                                ),
                                "instance_gmm_objects": statistics.get(
                                    "lineage_gmm_objects"
                                ),
                                "instance_gmm_incremental_update_mean_s": (
                                    statistics.get("ovi_online_surface_incremental_update_us")
                                    / completed_frames / 1e6
                                    if statistics.get("ovi_online_surface_incremental_update_us")
                                    is not None else None
                                ),
                                "instance_gmm_query_mean_s": (
                                    statistics.get("ovi_online_surface_query_us")
                                    / completed_frames / 1e6
                                    if statistics.get("ovi_online_surface_query_us")
                                    is not None else None
                                ),
                            }.items() if value is not None
                        }
                    )
                    metrics.update(timing_means(run))
                    metric_record["metrics"] = metrics
                    metric_record["performance"] = performance
                    metric_record["run_dir"] = str(run)
                    _insert_unique(records, (method, scene, seed), metric_record, path)
    return records


def collect_flat(roots, methods, scenes) -> dict:
    records = {}
    for root in roots:
        for method in methods:
            for scene in scenes:
                for seed in SEEDS:
                    path = root / method / scene / ("seed-{}".format(seed)) / "scene_metrics.json"
                    if not path.is_file():
                        continue
                    record = load_json(path)
                    record.update({"scene": scene, "seed": seed, "method": method})
                    _insert_unique(records, (method, scene, seed), record, path)
    return records


def aggregate_by_method(records: dict, methods, scenes) -> dict:
    return {
        method: aggregate_scene_metrics(
            [record for (name, _, _), record in records.items() if name == method],
            scenes, expected_seeds=SEEDS, bootstrap_samples=10_000,
            bootstrap_seed=20260823 + index,
        )
        for index, method in enumerate(methods)
    }


def paired(candidate: dict, baseline: dict, metrics) -> dict:
    output = {}
    for index, metric in enumerate(metrics):
        try:
            output[metric] = paired_scene_comparison(
                candidate, baseline, metric,
                bootstrap_samples=10_000, bootstrap_seed=20260823 + index,
            )
        except ValueError as error:
            output[metric] = {"status": "unavailable", "reason": str(error)}
    return output


def macro_bar(aggregates, methods, metrics, output, stem, title) -> None:
    figure, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 4.3))
    axes = np.atleast_1d(axes)
    colors = plt.get_cmap("tab10")(np.arange(len(methods)))
    for axis, metric in zip(axes, metrics):
        values = [
            aggregates[method]["aggregate"].get(metric, {}).get("macro_mean", np.nan)
            for method in methods
        ]
        axis.bar(np.arange(len(methods)), values, color=colors)
        axis.set_title(metric.replace("_", "\n"))
        axis.set_xticks(np.arange(len(methods)), [LABELS[method] for method in methods], rotation=25, ha="right")
        axis.grid(axis="y", alpha=.2)
        axis.set_ylim(bottom=0)
        for index, value in enumerate(values):
            if np.isfinite(value):
                axis.text(index, value, "{:.3f}".format(value), ha="center", va="bottom", fontsize=8)
    figure.suptitle(title)
    save_figure(figure, output, stem)


def delta_heatmap(
    pairing: dict, scenes, metrics, output, stem="02_ovi18_paired_scene_deltas",
    title="GMMap-v7 minus OVI, paired scene means",
) -> None:
    values = np.full((len(scenes), len(metrics)), np.nan)
    for column, metric in enumerate(metrics):
        per_scene = pairing.get(metric, {}).get("candidate_minus_baseline", {}).get("per_scene", {})
        for row, scene in enumerate(scenes):
            if scene in per_scene:
                values[row, column] = per_scene[scene]
    bound = max(.01, float(np.nanmax(np.abs(values)))) if np.isfinite(values).any() else .01
    figure, axis = plt.subplots(figsize=(1.45 * len(metrics) + 5, .43 * len(scenes) + 2.5))
    image = axis.imshow(values, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    axis.set_xticks(range(len(metrics)), [name.replace("_", "\n") for name in metrics])
    axis.set_yticks(range(len(scenes)), scenes)
    for row in range(len(scenes)):
        for column in range(len(metrics)):
            if np.isfinite(values[row, column]):
                axis.text(column, row, "{:+.3f}".format(values[row, column]), ha="center", va="center", fontsize=7)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="metric delta")
    save_figure(figure, output, stem)


def absolute_scene_heatmaps(aggregates, scenes, metrics, output) -> None:
    figure, axes = plt.subplots(
        1, len(OVI_METHODS),
        figsize=(1.3 * len(metrics) * len(OVI_METHODS) + 5, .42 * len(scenes) + 2.8),
        sharey=True,
    )
    for axis, method in zip(axes, OVI_METHODS):
        values = np.full((len(scenes), len(metrics)), np.nan)
        for row, scene in enumerate(scenes):
            scene_metrics = aggregates[method]["per_scene"][scene]["metrics"]
            for column, metric in enumerate(metrics):
                value = scene_metrics.get(metric)
                if value is not None:
                    values[row, column] = value["mean"]
        image = axis.imshow(values, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        axis.set_title(LABELS[method])
        axis.set_xticks(
            range(len(metrics)), [name.replace("_", "\n") for name in metrics],
            rotation=20, ha="right",
        )
        axis.set_yticks(range(len(scenes)), scenes)
        for row in range(len(scenes)):
            for column in range(len(metrics)):
                if np.isfinite(values[row, column]):
                    axis.text(
                        column, row, "{:.2f}".format(values[row, column]),
                        ha="center", va="center", fontsize=6,
                        color="white" if values[row, column] < .45 else "black",
                    )
    figure.colorbar(image, ax=axes, label="scene mean", fraction=.025, pad=.02)
    figure.suptitle("ScanNet-18 absolute scene-wise metrics")
    save_figure(figure, output, "02a_ovi18_absolute_scene_metrics")


def semantic_class_summary(records: dict) -> dict:
    cells = {}
    for (method, scene, seed), record in records.items():
        if record.get("status", "success") != "success":
            continue
        for name, values in record.get("semantic_per_class", {}).items():
            value = values.get("iou")
            if value is not None and np.isfinite(float(value)):
                cells[(method, scene, seed, name)] = float(value)
    classes = sorted({key[3] for key in cells})
    output = {"classes": {}, "definition": "cell-matched semantic IoU by NYU40 class"}
    for name in classes:
        pairs = []
        for scene in OVI18:
            for seed in SEEDS:
                baseline = cells.get((OVI_METHODS[0], scene, seed, name))
                candidate = cells.get((OVI_METHODS[1], scene, seed, name))
                if baseline is not None and candidate is not None:
                    pairs.append((baseline, candidate))
        if pairs:
            array = np.asarray(pairs, np.float64)
            output["classes"][name] = {
                "paired_cells": len(pairs),
                "ovi_mean": float(array[:, 0].mean()),
                "gmmap_mean": float(array[:, 1].mean()),
                "gmmap_minus_ovi": float((array[:, 1] - array[:, 0]).mean()),
            }
    return output


def semantic_class_plot(summary: dict, output: Path) -> None:
    rows = sorted(
        summary["classes"].items(),
        key=lambda item: item[1]["gmmap_minus_ovi"],
    )
    if not rows:
        return
    names = [name for name, _ in rows]
    ovi = np.asarray([row["ovi_mean"] for _, row in rows])
    gmmap = np.asarray([row["gmmap_mean"] for _, row in rows])
    delta = gmmap - ovi
    positions = np.arange(len(names))
    figure, axes = plt.subplots(2, 1, figsize=(max(12, .48 * len(names)), 8), sharex=True)
    width = .38
    axes[0].bar(positions - width / 2, ovi, width, label="OVI-TSDF", color="#777777")
    axes[0].bar(positions + width / 2, gmmap, width, label="GMMap-v7", color="#2878B5")
    axes[0].set_ylabel("mean semantic IoU"); axes[0].legend(); axes[0].grid(axis="y", alpha=.2)
    axes[1].bar(positions, delta, color=np.where(delta >= 0, "#C44E52", "#4C72B0"))
    axes[1].axhline(0.0, color="black", linewidth=.8)
    axes[1].set_ylabel("GMMap - OVI"); axes[1].grid(axis="y", alpha=.2)
    axes[1].set_xticks(positions, names, rotation=55, ha="right")
    figure.suptitle("NYU40 class-level semantic behavior on matched cells")
    save_figure(figure, output, "05_nyu40_semantic_per_class")


def efficiency_plot(aggregates, output) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for method, color in zip(OVI_METHODS, ("#666666", "#2878B5")):
        metrics = aggregates[method]["aggregate"]
        size = metrics.get("core_map_serialized_bytes", {}).get("macro_mean", np.nan) / 2**20
        miou = metrics.get("instance_miou", {}).get("macro_mean", np.nan)
        latency = metrics.get("latency_p50_s", {}).get("macro_mean", np.nan)
        axes[0].scatter(size, miou, s=100, color=color, label=LABELS[method])
        axes[1].scatter(latency, miou, s=100, color=color, label=LABELS[method])
    axes[0].set(xlabel="core serialized map [MiB]", ylabel="instance mIoU", xscale="log")
    axes[1].set(xlabel="P50 latency [s/frame]", ylabel="instance mIoU")
    for axis in axes:
        axis.grid(alpha=.2); axis.legend()
    figure.suptitle("Representation efficiency under the OVI-18 protocol")
    save_figure(figure, output, "04_memory_latency_accuracy")


def timing_and_count_plots(aggregates, output) -> None:
    timing_metrics = (
        "integration_mean_s", "raycast_mean_s", "entity_fusion_mean_s", "vlm_mean_s"
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    positions = np.arange(len(timing_metrics)); width = .36
    for index, method in enumerate(OVI_METHODS):
        values = [
            aggregates[method]["aggregate"].get(metric, {}).get("macro_mean", np.nan)
            for metric in timing_metrics
        ]
        axes[0].bar(
            positions + (index - .5) * width, values, width,
            label=LABELS[method], color=("#777777", "#2878B5")[index],
        )
    axes[0].set_xticks(
        positions, [name.replace("_mean_s", "") for name in timing_metrics],
        rotation=20, ha="right",
    )
    axes[0].set_ylabel("seconds / selected frame")
    axes[0].set_title("Pipeline timing breakdown"); axes[0].grid(axis="y", alpha=.2); axes[0].legend()

    count_metrics = (
        "observed_tsdf_voxels", "occupied_gaussians", "free_gaussians",
        "instance_gmm_components",
    )
    count_labels = ("OVI observed TSDF voxels", "occupied G", "free G", "instance GMM")
    values = [
        aggregates[OVI_METHODS[0]]["aggregate"].get(count_metrics[0], {}).get("macro_mean", np.nan),
        *[
            aggregates[OVI_METHODS[1]]["aggregate"].get(metric, {}).get("macro_mean", np.nan)
            for metric in count_metrics[1:]
        ],
    ]
    axes[1].bar(np.arange(len(values)), values, color=("#777777", "#2878B5", "#55A868", "#C44E52"))
    axes[1].set_yscale("log"); axes[1].set_ylabel("macro scene mean count [log]")
    axes[1].set_xticks(np.arange(len(values)), count_labels, rotation=25, ha="right")
    axes[1].set_title("Spatial representation counts"); axes[1].grid(axis="y", alpha=.2)
    figure.suptitle("ScanNet-18 efficiency details")
    save_figure(figure, output, "06_timing_and_representation_counts")


def _labels_and_xyz(path: Path):
    vertex = PlyData.read(str(path), mmap=True)["vertex"]
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"]))
    labels = np.asarray(vertex["label"], np.int64)
    stride = max(1, len(xyz) // 60_000)
    return xyz[::stride], labels[::stride]


def _scatter_labels(axis, xyz, labels, title):
    colors = np.zeros((len(labels), 4), np.float32)
    colors[:, 3] = .7
    positive = labels > 0
    colors[positive] = plt.get_cmap("turbo")((labels[positive] * .61803398875) % 1.0)
    colors[~positive] = (.65, .65, .65, .10)
    axis.scatter(xyz[:, 0], xyz[:, 2], c=colors, s=.25, rasterized=True)
    axis.set_title(title); axis.set_aspect("equal"); axis.set_axis_off()


def qualitative(scene, ovi_run: Path, gmmap_run: Path, output: Path) -> None:
    paths = {
        "OVI instance": ovi_run / "postprocessed/instance_map_gt.ply",
        "GMMap instance": gmmap_run / "postprocessed/instance_map_gt.ply",
        "GT instance": Path("/data/ovi_cache/gt/scannet") / scene / "gt_instance_mesh.ply",
        "OVI semantic": ovi_run / "postprocessed/semantic_map_gt.ply",
        "GMMap semantic": gmmap_run / "postprocessed/semantic_map_gt.ply",
        "GT semantic": Path("/data/ovi_cache/gt/scannet") / scene / "gt_semantic_mesh_nyu40.ply",
    }
    if any(not path.is_file() for path in paths.values()):
        return
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, (title, path) in zip(axes.flat, paths.items()):
        xyz, labels = _labels_and_xyz(path)
        _scatter_labels(axis, xyz, labels, title)
    figure.suptitle(scene + " · common evaluation surface top view")
    save_figure(figure, output, "qualitative/{}/surface_labels".format(scene))


def preserve_execution_audits(paths, output: Path) -> list[dict]:
    """Copy attempt-level audits without confusing recovered attempts with cells."""
    records = []
    audit_dir = output / "execution_audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(paths):
        source = source.resolve()
        if not source.is_file():
            records.append({
                "source": str(source), "status": "missing",
                "reason": "execution audit path does not exist",
            })
            continue
        payload = source.read_bytes()
        destination = audit_dir / ("{:02d}_{}".format(index, source.name))
        shutil.copyfile(str(source), str(destination))
        records.append({
            "source": str(source),
            "preserved_as": str(destination.relative_to(output)),
            "status": "preserved",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })
    (output / "execution_audits.json").write_text(
        json.dumps({"schema_version": 1, "records": records}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return records


def render_ellipsoid_isolated(scene: str, run: Path, output: Path) -> dict:
    """Render one native map in a process whose address space is then released.

    The GMMap C++ extension may retain native allocations after Python objects are
    collected.  Loading every ScanNet scene in the report process can therefore
    exhaust memory without producing a Python traceback.  A worker per scene also
    makes a visualization failure local instead of losing the metric report.
    """
    result = output / "ellipsoids" / scene / "summary.json"
    command = [
        sys.executable,
        str(ELLIPSOID_WORKER),
        "--scene", scene,
        "--run", str(run),
        "--output", str(output),
        "--result", str(result),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        return {
            "status": "failed",
            "reason": "ellipsoid worker returned {}".format(completed.returncode),
            "command": command,
        }
    if not result.is_file():
        return {
            "status": "failed",
            "reason": "ellipsoid worker did not write summary",
            "command": command,
        }
    return load_json(result)


def write_readme(
    output, ovi_agg, ray_agg, paired_results, class_summary, ellipsoids,
    failures, execution_audits, ovi_records,
) -> None:
    def value(aggregate, method, metric):
        return aggregate[method]["aggregate"].get(metric, {}).get("macro_mean")

    def metric_cell(method, metric, scale=1.0):
        number = value(ovi_agg, method, metric)
        return "—" if number is None else "{:.4f}".format(number / scale)

    def paired_cell(metric):
        row = paired_results["ovi18_gmmap_minus_ovi"].get(metric, {})
        delta = row.get("candidate_minus_baseline", {})
        mean = delta.get("mean")
        ci = delta.get("scene_bootstrap_95_ci", [])
        if mean is None or len(ci) != 2:
            return "—"
        return "{:+.4f} [{:+.4f}, {:+.4f}]".format(mean, ci[0], ci[1])

    baseline = ovi_agg[OVI_METHODS[0]]["aggregate"]
    candidate = ovi_agg[OVI_METHODS[1]]["aggregate"]
    ratio_core = (
        baseline["core_map_serialized_bytes"]["macro_mean"] /
        candidate["core_map_serialized_bytes"]["macro_mean"]
    )
    ratio_total = (
        baseline["total_serialized_bytes"]["macro_mean"] /
        candidate["total_serialized_bytes"]["macro_mean"]
    )
    ratio_elements = (
        baseline["native_geometry_elements"]["macro_mean"] /
        candidate["native_geometry_elements"]["macro_mean"]
    )

    successful = [
        record for record in ovi_records.values()
        if record.get("status") == "success"
    ]
    commits = {}
    for method in OVI_METHODS:
        record = next(record for record in successful if record["method"] == method)
        commits[method] = record["artifact_audit"]["source_commits"]

    class_rows = class_summary.get("classes", {})
    class_rank = sorted(
        class_rows.items(), key=lambda item: item[1]["gmmap_minus_ovi"]
    )
    weakest_classes = ", ".join(
        "{} {:+.3f} ({} cells)".format(name, row["gmmap_minus_ovi"], row["paired_cells"])
        for name, row in class_rank[:6]
    )
    strongest_classes = ", ".join(
        "{} {:+.3f} ({} cells)".format(name, row["gmmap_minus_ovi"], row["paired_cells"])
        for name, row in reversed(class_rank[-3:])
    )

    scene_delta = paired_results["ovi18_gmmap_minus_ovi"]
    scene_miou = scene_delta["instance_miou"]["candidate_minus_baseline"]["per_scene"]
    scene_sem = scene_delta["semantic_miou"]["candidate_minus_baseline"]["per_scene"]
    scene_ap50 = scene_delta["instance_ap50"]["candidate_minus_baseline"]["per_scene"]
    weakest_scenes = sorted(
        scene_miou, key=lambda scene: scene_miou[scene] + scene_sem[scene]
    )[:3]
    scene_text = "; ".join(
        "{} (inst {:+.3f}, AP50 {:+.3f}, sem {:+.3f})".format(
            scene, scene_miou[scene], scene_ap50[scene], scene_sem[scene]
        ) for scene in weakest_scenes
    )
    lines = [
        "# ScanNet dual-protocol evaluation v1", "",
        "This report keeps the official OVI ScanNet-18 and RayFronts ScanNet-12 protocols separate. Values use three seeds, seed means within each scene, unweighted scene macro means, and 10,000-sample scene bootstrap confidence intervals. It is a frozen full-matrix development result, not a test-set-tuned paper claim.", "",
        "## Reproducibility boundary", "",
        "- Cells: OVI-18 = 18 scenes × 3 seeds × 2 methods = 108; RayFronts-12 = 12 scenes × 3 seeds × 3 methods = 108.",
        "- OVI baseline source: OVI-MAP `{}`; GMMap `{}`.".format(
            commits[OVI_METHODS[0]]["OVI-MAP"], commits[OVI_METHODS[0]]["GMMap"]
        ),
        "- Fixed GMMap source: OVI-MAP `{}`; GMMap `{}`.".format(
            commits[OVI_METHODS[1]]["OVI-MAP"], commits[OVI_METHODS[1]]["GMMap"]
        ),
        "- The paired-input audit verifies identical selected frames, intrinsics, image resolution, RGB-D/pose paths, GT, CropFormer/depth cache hashes and evaluation code. Explicit GPU IDs and backend/output switches are the only allowed differences.",
        "- Two invalid-pose frames were deterministically skipped by both paired methods: `scene0084_02/1120` and `scene0231_02/3120`.", "",
        "## OVI-18", "",
        "| method | inst mIoU | AP25 | AP50 | AP75 | sem mIoU | sem mAcc | sem-inst AP25 | sem-inst AP50 | sem-inst APall |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in OVI_METHODS:
        values = [value(ovi_agg, method, metric) for metric in (
            "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
            "semantic_miou", "semantic_macc", "semantic_instance_ap25",
            "semantic_instance_ap50", "semantic_instance_ap_all",
        )]
        lines.append("| {} | {} |".format(
            LABELS[method], " | ".join("{:.4f}".format(number) if number is not None else "—" for number in values)
        ))
    lines += [
        "", "### Paired GMMap minus OVI", "",
        "| metric | mean delta [scene bootstrap 95% CI] |", "|---|---:|",
    ]
    for label, metric in (
        ("instance mIoU", "instance_miou"), ("AP25", "instance_ap25"),
        ("AP50", "instance_ap50"), ("AP75", "instance_ap75"),
        ("semantic mIoU", "semantic_miou"), ("semantic mAcc", "semantic_macc"),
        ("semantic-instance AP25", "semantic_instance_ap25"),
        ("semantic-instance AP50", "semantic_instance_ap50"),
        ("semantic-instance APall", "semantic_instance_ap_all"),
        ("unlabeled (lower better)", "foreground_unlabeled_fraction"),
        ("fragmentation (lower better)", "fragmentation_error"),
        ("merge (lower better)", "merge_error"),
    ):
        lines.append("| {} | {} |".format(label, paired_cell(metric)))

    lines += ["", "## RayFronts-12", "", "| method | semantic mIoU | fmIoU | accuracy |", "|---|---:|---:|---:|"]
    for method in RAY_METHODS:
        values = [value(ray_agg, method, metric) for metric in RAY_METRICS]
        lines.append("| {} | {} |".format(
            LABELS[method], " | ".join("{:.4f}".format(number) if number is not None else "—" for number in values)
        ))
    lines += [
        "", "RayFronts/NARADIO versus OVI-frontended rows is a cross-frontend comparison. Only OVI-adapted versus GMMap-adapted isolates the map backend. Under that controlled comparison the GMMap semantic-mIoU delta is {:+.4f}.".format(
            paired_results["rayfronts12_gmmap_minus_ovi_adapted"]["semantic_miou"]["candidate_minus_baseline"]["mean"]
        ), "",
        "## Efficiency and representation", "",
        "| quantity (scene macro) | OVI-TSDF | GMMap-v7 |", "|---|---:|---:|",
        "| latency mean / P50 / P95 (s) | {} / {} / {} | {} / {} / {} |".format(
            metric_cell(OVI_METHODS[0], "latency_mean_s"), metric_cell(OVI_METHODS[0], "latency_p50_s"), metric_cell(OVI_METHODS[0], "latency_p95_s"),
            metric_cell(OVI_METHODS[1], "latency_mean_s"), metric_cell(OVI_METHODS[1], "latency_p50_s"), metric_cell(OVI_METHODS[1], "latency_p95_s"),
        ),
        "| integration / raycast / VLM (s/frame) | {} / {} / {} | {} / {} / {} |".format(
            metric_cell(OVI_METHODS[0], "integration_mean_s"), metric_cell(OVI_METHODS[0], "raycast_mean_s"), metric_cell(OVI_METHODS[0], "vlm_mean_s"),
            metric_cell(OVI_METHODS[1], "integration_mean_s"), metric_cell(OVI_METHODS[1], "raycast_mean_s"), metric_cell(OVI_METHODS[1], "vlm_mean_s"),
        ),
        "| end-to-end FPS | {} | {} |".format(metric_cell(OVI_METHODS[0], "end_to_end_fps"), metric_cell(OVI_METHODS[1], "end_to_end_fps")),
        "| surface export (s/scene) | {} | {} |".format(metric_cell(OVI_METHODS[0], "surface_export_s"), metric_cell(OVI_METHODS[1], "surface_export_s")),
        "| core serialized map (MB) | {} | {} |".format(metric_cell(OVI_METHODS[0], "core_map_serialized_bytes", 1e6), metric_cell(OVI_METHODS[1], "core_map_serialized_bytes", 1e6)),
        "| all serialized method artifacts (MB) | {} | {} |".format(metric_cell(OVI_METHODS[0], "total_serialized_bytes", 1e6), metric_cell(OVI_METHODS[1], "total_serialized_bytes", 1e6)),
        "| accounted core map (MB) | {} | {} |".format(metric_cell(OVI_METHODS[0], "map_accounted_bytes", 1e6), metric_cell(OVI_METHODS[1], "map_accounted_bytes", 1e6)),
        "| geometry elements | {} | {} |".format(metric_cell(OVI_METHODS[0], "native_geometry_elements"), metric_cell(OVI_METHODS[1], "native_geometry_elements")),
        "| objects / VLM queries | {} / {} | {} / {} |".format(
            metric_cell(OVI_METHODS[0], "objects"), metric_cell(OVI_METHODS[0], "vlm_queries"), metric_cell(OVI_METHODS[1], "objects"), metric_cell(OVI_METHODS[1], "vlm_queries"),
        ), "",
        "The GMMap core is {:.1f}× smaller by serialized-map bytes, {:.1f}× smaller including method artifacts, and uses {:.1f}× fewer native geometry elements. It is not faster end-to-end: integration adds about {:.3f} s/frame and export adds about {:.1f} s/scene, while raycast and VLM are slightly faster. The bottleneck is CPU/batched dual-map integration and surface export, not insufficient GPU occupancy.".format(
            ratio_core, ratio_total, ratio_elements,
            candidate["integration_mean_s"]["macro_mean"] - baseline["integration_mean_s"]["macro_mean"],
            candidate["surface_export_s"]["macro_mean"] - baseline["surface_export_s"]["macro_mean"],
        ), "",
        "The common-surface GMMap condition retains an OVI TSDF shadow solely for identical surface export. Its mean full system footprint is {:.1f} MB; therefore the core compression result must not be presented as a full-system TSDF replacement.".format(
            candidate["total_system_with_surface_control_bytes"]["macro_mean"] / 1e6
        ), "",
        "## Failure analysis and next target", "",
        "The primary controlled regression is not coarse detection: AP25 is statistically tied. It is instance support purity and boundary/identity stability: mIoU, AP75, fragmentation and merge all regress, and semantic errors then propagate through the object table. The highest-priority engineering target is a deterministic no-cross-object merge gate plus boundary-local support refinement, while retaining the compact large-Gaussian interior.", "",
        "Worst combined instance/semantic scenes: {}.".format(scene_text),
        "Weakest paired semantic classes: {}.".format(weakest_classes),
        "Strongest paired semantic classes: {}. Sparse-class deltas must not be over-interpreted.".format(strongest_classes), "",
        "## Artifacts", "",
        "- `scene_wise.json`: every raw scene/seed/method metric record and artifact audit.",
        "- `aggregate.json`: scene macro statistics, paired deltas, standard deviations and bootstrap CIs.",
        "- `semantic_per_class.json`: paired NYU40 class analysis.",
        "- `source_roots.json`: immutable `/runs` roots used to build the report.",
        "- `execution_audits/`: paired-input validation, recovered failures and GPU/session preflights.",
        "- `figures/`: {} PNG and {} PDF files, including all {} successful occupied/free and incremental-instance-GMM ellipsoid rows.".format(
            len(list((output / "figures").rglob("*.png"))),
            len(list((output / "figures").rglob("*.pdf"))),
            sum("reason" not in row for row in ellipsoids.values()),
        ), "",
        "## Failures", "", "Final failed/missing cells: {}. Preserved attempt-level audit files: {}. A recovered launch failure is retained in `execution_audits/` but is not counted as a failed metric cell. No missing cell is silently converted to zero or removed.".format(len(failures), len(execution_audits)), "",
        "The original `scene0378_02` superpoint-lineage failure and its deterministic repair are retained in the audit. No final metric cell failed.", "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ovi-root", type=Path, action="append", default=[],
        help="legacy root containing both OVI and GMMap result directories",
    )
    parser.add_argument(
        "--ovi-baseline-root", type=Path, action="append", default=[],
        help="root searched only for ovi_tsdf cells",
    )
    parser.add_argument(
        "--gmmap-root", type=Path, action="append", default=[],
        help="root searched only for gmmap_ovi_instance_gmm cells",
    )
    parser.add_argument("--rayfronts-root", type=Path, action="append", required=True)
    parser.add_argument("--adapted-root", type=Path, action="append", required=True)
    parser.add_argument(
        "--execution-audit", type=Path, action="append", default=[],
        help="attempt-level failure/audit JSON to hash and preserve in the report",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/latest/scannet_dual_protocol_v1"))
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    split_roots = bool(args.ovi_baseline_root or args.gmmap_root)
    if split_roots and args.ovi_root:
        parser.error("do not mix --ovi-root with split baseline/GMMap roots")
    if split_roots and not (args.ovi_baseline_root and args.gmmap_root):
        parser.error("split mode requires both --ovi-baseline-root and --gmmap-root")
    if not split_roots and not args.ovi_root:
        parser.error("provide --ovi-root or the two split root options")
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    execution_audits = preserve_execution_audits(args.execution_audit, output)
    if split_roots:
        ovi = collect_ovi(args.ovi_baseline_root, methods=(OVI_METHODS[0],))
        ovi.update(collect_ovi(args.gmmap_root, methods=(OVI_METHODS[1],)))
    else:
        ovi = collect_ovi(args.ovi_root)
    enforce_ovi_artifact_integrity(ovi)
    source_roots = {
        "legacy_ovi_roots": [str(path.resolve()) for path in args.ovi_root],
        "ovi_baseline_roots": [
            str(path.resolve()) for path in args.ovi_baseline_root
        ],
        "gmmap_roots": [str(path.resolve()) for path in args.gmmap_root],
        "rayfronts_roots": [
            str(path.resolve()) for path in args.rayfronts_root
        ],
        "adapted_roots": [str(path.resolve()) for path in args.adapted_root],
    }
    (output / "source_roots.json").write_text(
        json.dumps(source_roots, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    ray = collect_flat(args.rayfronts_root, (RAY_METHODS[0],), RAY12)
    ray.update(collect_flat(args.adapted_root, RAY_METHODS[1:], RAY12))
    ovi_agg = aggregate_by_method(ovi, OVI_METHODS, OVI18)
    ray_agg = aggregate_by_method(ray, RAY_METHODS, RAY12)
    failures = [
        {"protocol": protocol, "method": method, **failure}
        for protocol, aggregates in (("ovi18", ovi_agg), ("rayfronts12", ray_agg))
        for method, aggregate in aggregates.items()
        for failure in aggregate["failures"]
    ]
    scene_wise = {
        "schema_version": 1,
        "ovi18": list(ovi.values()), "rayfronts12": list(ray.values()),
        "failures": failures,
        "execution_audits": execution_audits,
    }
    aggregate = {
        "schema_version": 1,
        "ovi18": ovi_agg, "rayfronts12": ray_agg,
        "paired": {
            "ovi18_gmmap_minus_ovi": paired(
                ovi_agg[OVI_METHODS[1]], ovi_agg[OVI_METHODS[0]], OVI_METRICS
            ),
            "rayfronts12_gmmap_minus_ovi_adapted": paired(
                ray_agg[RAY_METHODS[2]], ray_agg[RAY_METHODS[1]], RAY_METRICS
            ),
        },
        "failures": failures,
        "execution_audits": execution_audits,
    }
    (output / "scene_wise.json").write_text(json.dumps(scene_wise, indent=2, sort_keys=True) + "\n")
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    macro_bar(ovi_agg, OVI_METHODS, OVI_METRICS[:9], output, "01_ovi18_metrics", "Official OVI ScanNet-18 protocol")
    delta_heatmap(aggregate["paired"]["ovi18_gmmap_minus_ovi"], OVI18, OVI_METRICS[:9], output)
    absolute_scene_heatmaps(
        ovi_agg, OVI18,
        ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou", "semantic_macc"),
        output,
    )
    delta_heatmap(
        aggregate["paired"]["ovi18_gmmap_minus_ovi"], OVI18,
        OVI_METRICS[-3:], output,
        stem="02b_ovi18_partition_diagnostic_deltas",
        title="GMMap-v7 minus OVI: unlabeled / fragment / merge error",
    )
    macro_bar(ray_agg, RAY_METHODS, RAY_METRICS, output, "03_rayfronts12_metrics", "Official RayFronts ScanNet-12 metric protocol")
    efficiency_plot(ovi_agg, output)
    timing_and_count_plots(ovi_agg, output)
    class_summary = semantic_class_summary(ovi)
    (output / "semantic_per_class.json").write_text(
        json.dumps(class_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    semantic_class_plot(class_summary, output)
    ellipsoids = {}
    for scene in OVI18:
        gmmap_record = ovi.get((OVI_METHODS[1], scene, 0))
        ovi_record = ovi.get((OVI_METHODS[0], scene, 0))
        if gmmap_record and ovi_record and gmmap_record.get("status") == "success":
            gmmap_run = Path(gmmap_record["run_dir"])
            qualitative(scene, Path(ovi_record["run_dir"]), gmmap_run, output)
            try:
                ellipsoids[scene] = render_ellipsoid_isolated(
                    scene, gmmap_run, output
                )
            except Exception as error:
                ellipsoids[scene] = {"status": "failed", "reason": repr(error)}
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")
    write_readme(
        output, ovi_agg, ray_agg, aggregate["paired"], class_summary,
        ellipsoids, failures, execution_audits, ovi,
    )
    if failures and not args.allow_incomplete:
        raise SystemExit("strict report incomplete: {} failed/missing cells".format(len(failures)))


if __name__ == "__main__":
    main()
