#!/usr/bin/env python3
"""Generate the sequence-0000 v21 instance development report."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse
import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/data/external/kitti360Scripts"]
from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    fragmentation_merge_diagnostics,
)
from gmmapro.evaluation.instance_partition import instance_iou_matrix  # noqa: E402
from gmmapro.evaluation.kitti360 import (
    discover_windows,
    read_window_points,
)  # noqa: E402


DATASET = Path("/data/datasets/kitti360")
V19 = Path("/runs/kitti360-v19-dev/parent-surface/seq0000/seed-0")
V21_SWEEP = Path("/runs/kitti360-v21-instance-dev/hierarchical-v2")
V21 = V21_SWEEP / (
    "hierarchical-bridge-6-plane-0.8-normal-0.97-score-0.3-margin-0.06-min-5"
)
V22 = Path("/runs/kitti360-v22-instance-dev/appearance-relaxed") / (
    "hierarchical-bridge-6-plane-3-normal-0.5-score-0.05-margin-0-min-5"
    "-rounds-1-appearance-0.05"
)
V22_MAP = Path(
    "/runs/kitti360-v22-instance-dev/appearance-selected-clean/seq0000/seed-0"
)
ONLINE_GRAPH = Path(
    "/runs/kitti360-v21-instance-dev/online-ovi-graph-v3/seq0000/seed-0"
)
ENTITY_GMM = Path("/runs/kitti360-v21-instance-dev/online-entity-gmm-car-v3")
RAYFRONTS = Path(
    "/runs/kitti360-baselines-seq0000-v1/rayfronts/official_predictions/instance"
)
OVI = Path(
    "/runs/kitti360-baselines-seq0000-v1/ovi_sparse_adapter_eval/official_predictions/instance"
)
OUTPUT = ROOT / "reports/latest/outdoor_kitti360_v21_instance_dev"
THING = (11, 26)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def official(directory):
    return load(directory / "eval/resultInstanceLevelSemanticLabeling.json")["averages"]


def mask_ids(directory, stem):
    predicted = np.load(directory / f"{stem}.npy").astype(np.uint32)
    labels = [
        int(line.split()[0])
        for line in (directory / f"{stem}.txt").read_text().splitlines()
        if line.strip()
    ]
    keep = np.asarray(
        [index + 1 for index, label in enumerate(labels) if label in THING],
        np.uint32,
    )
    return np.where(np.isin(predicted, keep), predicted, 0).astype(np.uint32)


def diagnostics(gt, predicted):
    truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0).astype(
        np.uint32
    )
    gt_ids, pred_ids, matrix = instance_iou_matrix(
        truth, predicted, minimum_region_vertices=10
    )
    matched = np.zeros(len(gt_ids), np.float64)
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        matched[rows] = matrix[rows, columns]
    return {
        "instance_miou": float(np.mean(matched)) if len(matched) else 0.0,
        "gt_instances": len(gt_ids),
        "predicted_instances": len(pred_ids),
        **fragmentation_merge_diagnostics(truth, predicted),
    }


def instance_scatter(axis, xyz, ids, title):
    step = max(1, len(xyz) // 160_000)
    shown = np.asarray(ids[::step], np.uint64)
    color = np.where(shown > 0, ((shown * 2654435761) % 251) + 1, 0)
    axis.scatter(
        xyz[::step, 0],
        xyz[::step, 1],
        c=color,
        cmap="turbo",
        s=0.3,
        vmin=0,
        vmax=252,
        rasterized=True,
    )
    axis.set(title=title, xlabel="world x [m]", ylabel="world y [m]")
    axis.set_aspect("equal", adjustable="box")


def ellipsoid_row(axis, ellipsoids, gt_xyz, free, title, maximum=1000):
    means = ellipsoids["means"]
    covariance = ellipsoids["covariances"]
    is_free = ellipsoids["is_free"].astype(bool)
    low, high = np.percentile(gt_xyz[:, :2], (0.25, 99.75), axis=0)
    local = np.all((means[:, :2] >= low - 5) & (means[:, :2] <= high + 5), axis=1)
    indices = np.flatnonzero((is_free == free) & local)
    indices = indices[:: max(1, len(indices) // maximum)]
    patches = []
    for index in indices:
        values, vectors = np.linalg.eigh(covariance[index, :2, :2])
        order = np.argsort(values)[::-1]
        values = np.maximum(values[order], 0.0)
        vector = vectors[:, order[0]]
        patches.append(
            Ellipse(
                means[index, :2],
                4 * np.sqrt(values[0]),
                4 * np.sqrt(values[1]),
                angle=np.degrees(np.arctan2(vector[1], vector[0])),
            )
        )
    color = "0.45" if free else "tab:blue"
    axis.add_collection(
        PatchCollection(
            patches, facecolor=color, edgecolor=color, alpha=0.25, linewidth=0.1
        )
    )
    axis.set(
        title=title,
        xlabel="world x [m]",
        ylabel="world y [m]",
        xlim=(low[0], high[0]),
        ylim=(low[1], high[1]),
    )
    axis.set_aspect("equal")


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUTPUT / name, dpi=190, bbox_inches="tight")
    plt.close(figure)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    windows = tuple(
        window
        for window in discover_windows(DATASET, 0, "train")
        if window.kind == "static"
        and window.end_frame >= 22
        and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    methods = {
        "RayFronts adapted": RAYFRONTS,
        "OVI sparse adapted": OVI,
        "v19 connected components": V19 / "official_predictions/gmmap/instance/static",
        "v21 ellipsoid structure": V21,
        "v22 appearance ellipsoid": V22,
        "online graph control": ONLINE_GRAPH
        / "official_predictions/gmmap/instance/static",
        "entity-GMM control": ENTITY_GMM,
    }
    rows = {}
    per_window = {}
    for method, directory in methods.items():
        averages = official(directory)
        window_rows = {}
        for window in windows:
            gt = read_window_points(window.path)
            prediction = mask_ids(directory, window.prediction_stem)
            window_rows[window.prediction_stem] = diagnostics(gt, prediction)
        macro_keys = (
            "instance_miou",
            "foreground_unlabeled_fraction",
            "fragmentation_error",
            "merge_error",
        )
        rows[method] = {
            "ap": averages["allAp"],
            "ap25": averages["allAp25%"],
            "ap50": averages["allAp50%"],
            "classes": averages["classes"],
            **{
                key: float(np.mean([item[key] for item in window_rows.values()]))
                for key in macro_keys
            },
        }
        per_window[method] = window_rows

    v19 = rows["v19 connected components"]
    v21 = rows["v21 ellipsoid structure"]
    v22 = rows["v22 appearance ellipsoid"]
    summary = {
        "schema_version": 1,
        "scope": "KITTI-360 sequence 0000 development; 87 posed frames; seed 0; four static GT windows",
        "conditions": rows,
        "paired_v21_minus_v19": {
            key: v21[key] - v19[key]
            for key in (
                "ap",
                "ap25",
                "ap50",
                "instance_miou",
                "foreground_unlabeled_fraction",
                "fragmentation_error",
                "merge_error",
            )
        },
        "paired_v22_minus_v21": {
            key: v22[key] - v21[key]
            for key in (
                "ap",
                "ap25",
                "ap50",
                "instance_miou",
                "foreground_unlabeled_fraction",
                "fragmentation_error",
                "merge_error",
            )
        },
        "selected": "v22 appearance ellipsoid",
        "failed_controls": {
            "online graph": "13.5% protocol-surface identity coverage; over-merges OVI tracks",
            "incremental entity GMM": "high representation coverage but erroneous track identities expand over full GMM support",
            "point-level override": "splits one geometry core into tracked and untracked IDs",
        },
    }
    (OUTPUT / "aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (OUTPUT / "metrics_per_window.json").write_text(
        json.dumps(per_window, indent=2, sort_keys=True), encoding="utf-8"
    )
    shutil.copy2(V21_SWEEP / "summary.json", OUTPUT / "hierarchical_decoder_sweep.json")
    shutil.copy2(
        V22.parent / "summary.json", OUTPUT / "appearance_decoder_sweep.json"
    )
    for source, target in (
        (V22_MAP / "scene_metrics.json", "v22_scene_metrics.json"),
        (V22_MAP / "resolved_config.json", "v22_resolved_config.json"),
        (V22_MAP / "manifest.json", "v22_manifest.json"),
    ):
        if source.is_file():
            shutil.copy2(source, OUTPUT / target)
    for source, target in (
        (ONLINE_GRAPH / "summary.json", "online_graph_control.json"),
        (ENTITY_GMM / "summary.json", "entity_gmm_control.json"),
    ):
        if source.is_file():
            shutil.copy2(source, OUTPUT / target)

    selected_names = list(rows)
    x = np.arange(len(selected_names))
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    width = 0.24
    for offset, metric, label in (
        (-width, "ap25", "AP25"),
        (0.0, "ap50", "AP50"),
        (width, "instance_miou", "instance mIoU"),
    ):
        axes[0].bar(
            x + offset,
            [rows[name][metric] for name in selected_names],
            width,
            label=label,
        )
    axes[0].set_xticks(x, selected_names, rotation=25, ha="right")
    axes[0].set_ylim(0, 0.62)
    axes[0].set_title("Instance quality · sequence 0000 development")
    axes[0].legend()
    for offset, metric, label in (
        (-width, "foreground_unlabeled_fraction", "unlabeled"),
        (0.0, "fragmentation_error", "fragment"),
        (width, "merge_error", "merge"),
    ):
        axes[1].bar(
            x + offset,
            [rows[name][metric] for name in selected_names],
            width,
            label=label,
        )
    axes[1].set_xticks(x, selected_names, rotation=25, ha="right")
    axes[1].set_title("Error decomposition · lower is better")
    axes[1].legend()
    save(figure, "01_instance_metrics_and_errors.png")

    v3 = load(ONLINE_GRAPH / "scene_metrics.json")["gmmap"]
    gmm = load(ENTITY_GMM / "summary.json")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(
        ["v19 map", "online graph", "entity GMM"],
        [
            load(V19 / "scene_metrics.json")["gmmap"]["timing_s"]["mean"],
            v3["online_instance_graph"]["timing_s"]["mean"],
            gmm["timing_s"]["mean_per_frame"],
        ],
        color=["0.55", "tab:orange", "tab:green"],
    )
    axes[0].set_ylabel("seconds / selected frame")
    axes[0].set_title("Module timing (not all are end-to-end equivalent)")
    axes[1].bar(
        ["graph raw", "graph protocol", "entity GMM compact"],
        [
            v3["online_instance_graph"]["tracked_raw_surface_fraction"],
            v3["online_instance_graph"]["tracked_official_surface_fraction"],
            gmm["compact_gmm_coverage"],
        ],
        color=["tab:blue", "tab:orange", "tab:green"],
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("surface fraction")
    axes[1].set_title("Identity support coverage")
    save(figure, "02_online_controls_timing_and_coverage.png")

    ellipsoids = np.load(V19 / "raw_predictions/gmmap_ellipsoids.npz")
    for window in windows:
        gt = read_window_points(window.path)
        truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0)
        old = mask_ids(methods["v19 connected components"], window.prediction_stem)
        new = mask_ids(methods["v21 ellipsoid structure"], window.prediction_stem)
        appearance = mask_ids(
            methods["v22 appearance ellipsoid"], window.prediction_stem
        )
        online = mask_ids(methods["online graph control"], window.prediction_stem)
        figure, axes = plt.subplots(5, 2, figsize=(15, 26))
        instance_scatter(axes[0, 0], gt["xyz"], truth, "GT instances · building/car")
        instance_scatter(axes[0, 1], gt["xyz"], old, "v19 connected components")
        instance_scatter(
            axes[1, 0], gt["xyz"], new, "v21 conservative ellipsoid bridges"
        )
        instance_scatter(
            axes[1, 1], gt["xyz"], appearance, "v22 appearance-gated ellipsoid graph"
        )
        instance_scatter(
            axes[2, 0], gt["xyz"], online, "online identity control (rejected)"
        )
        changed = (new != appearance).astype(np.uint8)
        instance_scatter(
            axes[2, 1], gt["xyz"], changed, "surface IDs changed by appearance gate"
        )
        ellipsoid_row(
            axes[3, 0], ellipsoids, gt["xyz"], False, "occupied GMMap ellipsoids · 2σ"
        )
        ellipsoid_row(
            axes[3, 1], ellipsoids, gt["xyz"], True, "free-space GMMap ellipsoids · 2σ"
        )
        changed = (old != appearance).astype(np.uint8)
        instance_scatter(
            axes[4, 0], gt["xyz"], changed, "surface IDs changed from v19 to v22"
        )
        miss = ((truth > 0) & (appearance == 0)).astype(np.uint8)
        instance_scatter(
            axes[4, 1], gt["xyz"], miss, "remaining unlabeled GT thing support"
        )
        save(figure, f"window_{window.prediction_stem}.png")


if __name__ == "__main__":
    main()
