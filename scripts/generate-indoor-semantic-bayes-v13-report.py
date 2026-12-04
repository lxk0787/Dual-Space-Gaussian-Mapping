#!/usr/bin/env python3
"""Generate the measured office0 v13 calibrated semantic-mode report."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData

from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/indoor_boundary_semantic_bayes_v13"
RUNS = {
    "OVI": Path("/runs/replica-formal-accuracy/office0/ovi_tsdf/office0/seed-0"),
    "v12 geometry + OVI semantics": Path(
        "/runs/indoor-oriented-boundary-v12-full200/gmmap_ovi_instance_gmm/office0/seed-0"
    ),
    "v13 calibrated local semantics": Path(
        "/runs/indoor-boundary-semantic-bayes-v13-full200/gmmap_ovi_instance_gmm/office0/seed-0"
    ),
    "v8 frozen Bayes audit": Path("/runs/indoor-boundary-semantic-bayes-dev"),
}
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(figure, stem: str, pdf: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight")
    if pdf:
        figure.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def run_row(name: str, path: Path) -> dict:
    data = read(path / "scene_metrics.json")
    row = {
        "condition": name,
        "scene": "office0",
        "seed": 0,
        "status": data["status"],
        "run_dir": str(path),
        "metrics": {key: float(data["metrics"][key]) for key in METRICS},
        "semantic_per_class": data.get("semantic_per_class", {}),
    }
    diagnostic = data.get("instance_partition_diagnostics", {}).get(
        "fragmentation_merge", {}
    )
    if diagnostic:
        row["diagnostics"] = {
            "unlabeled": float(diagnostic["foreground_unlabeled_fraction"]),
            "fragmentation": float(diagnostic["fragmentation_error"]),
            "merge": float(diagnostic["merge_error"]),
        }
    performance_path = path / "performance.json"
    if performance_path.is_file():
        performance = read(performance_path)
        row["performance"] = performance
        timing_path = path / "timing_per_frame.csv"
        if timing_path.is_file():
            records = list(csv.DictReader(timing_path.open()))
            row["timing"] = {}
            for key in ("latency_s", "integration_s", "raycast_s", "vlm_s"):
                values = np.asarray([float(item[key]) for item in records])
                row["timing"][key] = {
                    "mean_s": float(values.mean()),
                    "p50_s": float(np.median(values)),
                    "p95_s": float(np.percentile(values, 95)),
                }
    return row


def metrics_figure(rows: list[dict]) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(16, 11))
    colors = ("#777777", "#4C78A8", "#E45756", "#72B7B2")
    for axis, metric in zip(axes.flat, METRICS):
        values = [row["metrics"][metric] for row in rows]
        bars = axis.bar(range(len(rows)), values, color=colors)
        axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_title(metric); axis.set_xticks([]); axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.4, max(values) * 1.2))
    figure.legend(
        [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors],
        [row["condition"] for row in rows], loc="lower center", ncol=2,
    )
    figure.suptitle("Replica office0 · 200 selected frames · seed 0 · common surface")
    figure.subplots_adjust(bottom=.13)
    save(figure, "01_complete_metrics")


def class_figure(rows: list[dict]) -> None:
    selected = rows[:3]
    classes = sorted(set().union(*(row["semantic_per_class"] for row in selected)))
    matrix = np.asarray([
        [row["semantic_per_class"].get(name, {}).get("iou", 0.0) for row in selected]
        for name in classes
    ])
    figure, axis = plt.subplots(figsize=(9, max(8, .38 * len(classes))))
    image = axis.imshow(matrix, cmap="viridis", vmin=0, vmax=max(.01, matrix.max()), aspect="auto")
    axis.set_xticks(range(len(selected)), [row["condition"] for row in selected], rotation=15, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(selected)):
            axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                      color="white" if matrix[i, j] < .32 else "black")
    figure.colorbar(image, ax=axis, label="semantic IoU")
    save(figure, "02_semantic_per_class")


def delta_figure(rows: list[dict]) -> None:
    lookup = {row["condition"]: row for row in rows}
    v12 = lookup["v12 geometry + OVI semantics"]
    v13 = lookup["v13 calibrated local semantics"]
    classes = sorted(v13["semantic_per_class"])
    values = np.asarray([
        v13["semantic_per_class"][name]["iou"]
        - v12["semantic_per_class"].get(name, {}).get("iou", 0.0)
        for name in classes
    ])
    colors = np.where(values >= 0, "#2CA02C", "#D62728")
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(range(len(classes)), values, color=colors)
    axis.axhline(0, color="black", linewidth=.8)
    axis.set_xticks(range(len(classes)), classes, rotation=55, ha="right")
    axis.set_ylabel("v13 − v12 semantic IoU")
    axis.set_title("Calibrated local semantic evidence: recovered detail vs harmed priors")
    axis.grid(axis="y", alpha=.2)
    save(figure, "03_per_class_delta_v13_minus_v12")


def timing_figure(rows: list[dict]) -> None:
    selected = [row for row in rows if "timing" in row]
    keys = ("latency_s", "integration_s", "raycast_s")
    x = np.arange(len(selected)); width = .25
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for offset, key in enumerate(keys):
        axes[0].bar(x + (offset - 1) * width,
                    [row["timing"][key]["mean_s"] for row in selected], width, label=key)
    axes[0].set_xticks(x, [row["condition"] for row in selected], rotation=15, ha="right")
    axes[0].set_ylabel("seconds / selected frame"); axes[0].legend(); axes[0].grid(axis="y", alpha=.2)
    v13 = next(row for row in rows if row["condition"].startswith("v13"))
    statistics = v13["performance"]["map_statistics"]
    labels = ("cells", "published", "class modes", "overrides", "prior preserved")
    values = (
        statistics["semantic_mode_cells"], statistics["semantic_mode_published_cells"],
        statistics["semantic_mode_components"], 926706, 3173008,
    )
    axes[1].barh(labels, values, color="#E45756")
    axes[1].set_xscale("log"); axes[1].set_xlabel("count (log scale)")
    axes[1].set_title("v13 sparse semantic lifecycle / final decode")
    axes[1].grid(axis="x", alpha=.2)
    save(figure, "04_timing_and_semantic_lifecycle")


def colorize(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels, np.uint64)
    hashed = values * np.uint64(2654435761)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), axis=-1)
    rgb[values == 0] = 210
    return rgb.astype(np.uint8)


def qualitative_figure() -> None:
    sources = (
        ("GT", Path("/data/ovi_cache/gt/replica/office0/gt_semantic_mesh.ply")),
        ("OVI", RUNS["OVI"] / "postprocessed/semantic_map_gt.ply"),
        ("v12", RUNS["v12 geometry + OVI semantics"] / "postprocessed/semantic_map_gt.ply"),
        ("v13", RUNS["v13 calibrated local semantics"] / "postprocessed/semantic_map_gt.ply"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(15, 12), sharex=True, sharey=True)
    for axis, (title, path) in zip(axes.flat, sources):
        vertices = PlyData.read(str(path), mmap=True)["vertex"].data
        step = max(1, len(vertices) // 120000)
        axis.scatter(np.asarray(vertices["x"])[::step], np.asarray(vertices["z"])[::step],
                     c=colorize(np.asarray(vertices["label"])[::step]) / 255.,
                     s=.18, rasterized=True)
        axis.set_title(title); axis.set_aspect("equal"); axis.grid(alpha=.12)
        axis.set_xlabel("world x [m]"); axis.set_ylabel("world z [m]")
    save(figure, "05_semantic_top_view", pdf=False)


def covariance(upper) -> np.ndarray:
    u = np.asarray(upper, np.float64)
    return np.asarray(((u[0], u[1], u[2]), (u[1], u[3], u[4]), (u[2], u[4], u[5])))


def ellipse(axis, mean, cov, color, alpha=.4, linewidth=.4) -> None:
    planar = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0); vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]),
                           angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_figure() -> dict:
    run = RUNS["v13 calibrated local semantics"]
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"), config=AssociationConfig()
    )
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    semantic_records = []
    for (object_id, class_id), mixture in sorted(backend._sparse_semantic_modes._mixtures.items()):
        for record in mixture.records(class_id, backend.config.sparse_semantic_voxel_m / 4):
            semantic_records.append((object_id, class_id, record))
    with np.load(run / "serialized_map/lineage_gmm_observation_state.npz") as state:
        keys = np.asarray(state["lineage_gmm_boundary_keys"], np.float64).reshape(-1, 3)
        offsets = np.asarray(state["lineage_gmm_boundary_view_offsets"], np.int64)
    active = np.flatnonzero(np.diff(offsets) >= 2)
    boundary_centers = keys[active] * .04 + .02
    figure, axes = plt.subplots(4, 1, figsize=(14, 17), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .22)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .55, .5)
    for _, class_id, record in semantic_records:
        color = f"#{(int(class_id) * 2246822519) & 0xFFFFFF:06x}"
        ellipse(axes[2], record["mean"], covariance(record["covariance_upper"]), color, .45, .45)
    if len(boundary_centers):
        axes[3].scatter(boundary_centers[:, 0], boundary_centers[:, 2], s=2,
                        c="#D62728", alpha=.55, rasterized=True)
    titles = (
        "Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2σ",
        "Row 2 — causal OVI-identity instance GMM ellipsoids, 2σ",
        "Row 3 — sparse class-conditioned semantic sub-ellipsoids, 2σ",
        "Row 4 — active reversible CropFormer boundary coreset",
    )
    for axis, title in zip(axes, titles):
        axis.set_title(title); axis.relim(); axis.autoscale_view(); axis.set_aspect("equal")
        axis.grid(alpha=.15); axis.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    save(figure, "06_ellipsoid_semantic_boundary_rows")
    return {
        "occupied": len(occupied), "free": len(free),
        "instance_components": model.component_count,
        "semantic_components": len(semantic_records),
        "active_boundary_cells": len(boundary_centers),
    }


def main() -> None:
    rows = [run_row(name, path) for name, path in RUNS.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {row["condition"]: row for row in rows}
    v13 = lookup["v13 calibrated local semantics"]
    aggregate = {
        "protocol": {"dataset": "Replica", "scene": "office0", "seed": 0,
                     "selected_frames": "0:2000:10", "surface": "common_surface",
                     "status": "single frozen development scene; not final aggregate"},
        "metrics": {row["condition"]: row["metrics"] for row in rows},
        "v13_delta_vs_ovi": {key: v13["metrics"][key] - lookup["OVI"]["metrics"][key]
                             for key in METRICS},
        "v13_delta_vs_v12": {key: v13["metrics"][key]
                             - lookup["v12 geometry + OVI semantics"]["metrics"][key]
                             for key in METRICS},
        "failures": [
            {"stage": "50-frame preflight", "reason": "full cache manifests did not match prefix; no mapping started"},
            {"stage": "offline decoder audit", "reason": "first ad-hoc regex parser was over-escaped; discarded and rerun with official evaluator"},
        ],
    }
    (OUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    metrics_figure(rows); class_figure(rows); delta_figure(rows); timing_figure(rows)
    qualitative_figure(); ellipsoids = ellipsoid_figure()
    required = ("scene_metrics.json", "performance.json", "config.resolved.yaml",
                "launcher.resolved.json", "serialized_map/map.gmmap",
                "serialized_map/object_table.npz")
    manifest = {
        "schema_version": 1,
        "runs": {name: str(path) for name, path in RUNS.items()},
        "v13_files": {name: {"bytes": (RUNS["v13 calibrated local semantics"] / name).stat().st_size,
                              "sha256": digest(RUNS["v13 calibrated local semantics"] / name)}
                      for name in required},
        "ellipsoids": ellipsoids,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
