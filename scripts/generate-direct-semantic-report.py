#!/usr/bin/env python3
"""Build the compact, reviewable direct-semantic oracle report bundle."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gmmapro.evaluation.gmm_compression import surface_labels, surface_positions  # noqa: E402


RUN_ROOT = Path("/runs/direct-semantic-oracle-v1")
OUT = ROOT / "reports" / "latest" / "direct_semantic"


def read(path):
    with Path(path).open() as source:
        return json.load(source)


def save_figure(figure, stem):
    figure.savefig(OUT / f"{stem}.png", dpi=180, bbox_inches="tight")
    figure.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def metric(path, mode="winner"):
    data = read(path)
    return data["conditions"][mode]["metrics"]["semantic_miou"]


def semantic_color(labels):
    labels = np.asarray(labels, dtype=np.int64)
    cmap = plt.get_cmap("tab20")
    colors = cmap((labels * 7 % 20) / 19.0)
    colors[labels == 0] = (0.72, 0.72, 0.72, 1.0)
    return colors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = ("office0", "office2")
    native_gt = {
        scene: read(RUN_ROOT / "gt3d" / scene / "sigma3" / "metrics.json")
        for scene in scenes
    }
    trajectory = {
        scene: read(
            RUN_ROOT / "trajectory-gt-semantic" / scene / "sigma3" / "metrics.json"
        )
        for scene in scenes
    }
    class_gmm = {
        scene: read(
            RUN_ROOT / "class-conditioned" / scene / "budget2048" / "metrics.json"
        )
        for scene in scenes
    }
    instance_root = Path(
        "/runs/gmm-compression-oracle/strict-common-support-sum-selected-v1"
    )
    instance_gmm = {
        scene: read(
            instance_root
            / scene
            / "seed-0"
            / "gt_instance_upper"
            / "budget-002048"
            / "metrics.json"
        )
        for scene in scenes
    }
    current = {
        scene: read(
            instance_root
            / scene
            / "seed-0"
            / "current_association_lower"
            / "budget-002048"
            / "metrics.json"
        )
        for scene in scenes
    }
    ovi_rows = read(ROOT / "reports" / "latest" / "metrics_per_scene.json")
    ovi = {
        row["scene"]: row
        for row in ovi_rows
        if row["condition"] == "ovi" and row["scene"] in scenes
    }

    route_values = {
        "OVI actual\nSigLIP": [ovi[s]["semantic_miou"] for s in scenes],
        "Current assoc.→\nGMM-2048 + GT sem.": [
            current[s]["metrics"]["semantic_miou"] for s in scenes
        ],
        "Direct native GMM\ntrajectory GT sem.": [
            trajectory[s]["conditions"]["winner"]["metrics"]["semantic_miou"]
            for s in scenes
        ],
        "Direct native GMM\nfull GT-3D sem.": [
            native_gt[s]["conditions"]["winner"]["metrics"]["semantic_miou"]
            for s in scenes
        ],
        "GT-instance→\nGMM-2048 + GT sem.": [
            instance_gmm[s]["metrics"]["semantic_miou"] for s in scenes
        ],
        "GT-semantic class→\nGMM-2048": [
            class_gmm[s]["metrics"]["semantic_miou"] for s in scenes
        ],
    }
    figure, axis = plt.subplots(figsize=(12.5, 5.5))
    x = np.arange(len(route_values))
    width = 0.34
    for offset, scene in zip((-width / 2, width / 2), scenes):
        values = [route_values[name][scenes.index(scene)] for name in route_values]
        bars = axis.bar(x + offset, values, width, label=scene)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, rotation=90, padding=2)
    axis.set_ylim(0, 1.03)
    axis.set_ylabel("Official Replica semantic mIoU")
    axis.set_xticks(x, route_values.keys())
    axis.legend(frameon=False, ncol=2)
    axis.set_title("Which partition carries semantics? Controlled representation oracles")
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, "01_semantic_route_ceiling")

    sigma_paths = [RUN_ROOT / "gt3d" / "office0" / f"sigma{x}" / "metrics.json" for x in (1, 2, 3)]
    sigma_data = [read(path) for path in sigma_paths]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for mode, style in (("winner", "o-"), ("sum", "s--")):
        axes[0].plot(
            (1, 2, 3),
            [item["conditions"][mode]["metrics"]["semantic_miou"] for item in sigma_data],
            style,
            label=mode,
        )
    axes[1].plot(
        (1, 2, 3),
        [item["conditions"]["winner"]["unlabeled_fraction_gt_foreground"] for item in sigma_data],
        "o-",
        color="#b23a48",
    )
    axes[0].set_ylabel("semantic mIoU")
    axes[1].set_ylabel("unlabeled GT foreground")
    for axis in axes:
        axis.set_xlabel("ellipsoid support σ")
        axis.set_xticks((1, 2, 3))
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    figure.suptitle("Uniform support shrinkage destroys coverage (office0)")
    save_figure(figure, "02_sigma_support_ablation")

    direct_pc = native_gt["office0"]["conditions"]["winner"]["metrics"]["per_class"]
    class_pc = class_gmm["office0"]["metrics"]["per_class"]
    names = sorted(direct_pc, key=lambda name: direct_pc[name]["iou"])
    matrix = np.asarray(
        [[direct_pc[name]["iou"] for name in names], [class_pc[name]["iou"] for name in names]]
    )
    figure, axis = plt.subplots(figsize=(14, 3.4))
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    axis.set_yticks((0, 1), ("fixed native support", "semantic-conditioned GMM-2048"))
    axis.set_xticks(np.arange(len(names)), names, rotation=60, ha="right")
    for row in range(2):
        for column in range(len(names)):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", fontsize=6,
                      color="white" if matrix[row, column] < 0.45 else "black")
    figure.colorbar(image, ax=axis, label="IoU")
    axis.set_title("Boundary-conditioned splitting recovers small semantic classes (office0)")
    save_figure(figure, "03_per_class_semantic_ceiling")

    gt_ply = PlyData.read("/data/ovi_cache/gt/replica/office0/gt_semantic_mesh.ply")
    gt_points = surface_positions(gt_ply)
    gt_labels = surface_labels(gt_ply)
    pred_ply = PlyData.read(native_gt["office0"]["conditions"]["winner"]["prediction"])
    pred_labels = surface_labels(pred_ply)
    centered = gt_points - np.mean(gt_points, axis=0)
    _, _, vh = np.linalg.svd(centered[::20], full_matrices=False)
    basis = vh[:2].T
    projected = centered @ basis
    sample = np.arange(0, len(projected), 25)
    model = np.load(RUN_ROOT / "gt3d" / "office0" / "sigma3" / "direct_semantic_model.npz")
    component_xy = (model["means"] - np.mean(gt_points, axis=0)) @ basis
    component_cov = np.einsum("ia,nij,jb->nab", basis, model["covariances"], basis)
    component_labels = model["labels"][:, 0]
    component_counts = model["source_counts"]
    selected = np.argsort(component_counts)[-1200:]
    limits = (
        (np.percentile(projected[:, 0], 0.5), np.percentile(projected[:, 0], 99.5)),
        (np.percentile(projected[:, 1], 0.5), np.percentile(projected[:, 1], 99.5)),
    )
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    axes[0, 0].scatter(projected[sample, 0], projected[sample, 1], s=0.6, c=semantic_color(gt_labels[sample]))
    axes[0, 0].set_title("GT semantic surface")
    axes[0, 1].scatter(projected[sample, 0], projected[sample, 1], s=0.6, c=semantic_color(pred_labels[sample]))
    axes[0, 1].set_title("Direct native-GMMap semantic")
    error = np.zeros(len(gt_labels), dtype=np.uint16)
    error[(gt_labels != 0) & (pred_labels == 0)] = 1
    error[(gt_labels != 0) & (pred_labels != 0) & (gt_labels != pred_labels)] = 2
    error_colors = np.asarray(((0.25, 0.65, 0.35, 1), (0.95, 0.72, 0.2, 1), (0.8, 0.2, 0.2, 1)))
    axes[0, 2].scatter(projected[sample, 0], projected[sample, 1], s=0.6, c=error_colors[error[sample]])
    axes[0, 2].set_title("green correct · yellow unlabeled · red wrong")
    for column, sigma in enumerate((1, 2, 3)):
        axis = axes[1, column]
        axis.scatter(projected[sample, 0], projected[sample, 1], s=0.15, c="0.85")
        for index in selected:
            covariance = component_cov[index]
            values, vectors = np.linalg.eigh(covariance)
            if np.any(values <= 0):
                continue
            order = np.argsort(values)[::-1]
            values, vectors = values[order], vectors[:, order]
            angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
            color = semantic_color(np.asarray([component_labels[index]]))[0]
            axis.add_patch(Ellipse(component_xy[index], 2 * sigma * np.sqrt(values[0]),
                                   2 * sigma * np.sqrt(values[1]), angle=angle,
                                   fill=False, lw=0.28, alpha=0.45, color=color))
        axis.set_title(f"occupied Gaussian ellipsoids · {sigma}σ")
    for axis in axes.flat:
        axis.set_xlim(*limits[0])
        axis.set_ylim(*limits[1])
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("Same PCA view: surface labels and the corresponding adaptive ellipsoids")
    save_figure(figure, "04_surface_ellipsoid_correspondence")

    summary = {
        "schema_version": 1,
        "scenes": list(scenes),
        "semantic_miou": route_values,
        "macro_mean": {name: float(np.mean(values)) for name, values in route_values.items()},
        "office0_sigma_winner": {
            str(sigma): sigma_data[sigma - 1]["conditions"]["winner"]
            for sigma in (1, 2, 3)
        },
        "raw_run_root": str(RUN_ROOT),
    }
    with (OUT / "summary.json").open("w") as destination:
        json.dump(summary, destination, indent=2, sort_keys=True)
    for scene in scenes:
        shutil.copy2(
            RUN_ROOT / "gt3d" / scene / "sigma3" / "metrics.json",
            OUT / f"{scene}_native_gt3d_metrics.json",
        )
        shutil.copy2(
            RUN_ROOT / "trajectory-gt-semantic" / scene / "sigma3" / "metrics.json",
            OUT / f"{scene}_trajectory_metrics.json",
        )
        shutil.copy2(
            RUN_ROOT / "class-conditioned" / scene / "budget2048" / "metrics.json",
            OUT / f"{scene}_class_gmm2048_metrics.json",
        )


if __name__ == "__main__":
    main()
