#!/usr/bin/env python3
"""Generate compact quantitative and ellipsoid views for an outdoor run."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


def args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean-labels", type=Path)
    return parser.parse_args()


def scatter(ax, xyz, labels, title):
    order = np.argsort(labels)
    # RDF world convention: x=right, y=down, z=forward.  Use x-z for a
    # genuine top-down projection; height in an elevation plot would be -y.
    ax.scatter(xyz[order, 0], xyz[order, 2], c=labels[order], s=2, cmap="tab20")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("forward = world z [m]")


def main():
    options = args()
    options.output.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((options.run / "scene_metrics.json").read_text())
    if options.clean_labels is not None:
        label_payload = json.loads(options.clean_labels.read_text())
        class_names = [""] + sorted(label_payload["name_map"])
    else:
        class_names = [""] + [
            f"class {index}"
            for index in range(1, 1 + len(next(iter(metrics["methods"].values()))["per_class_iou"]))
        ]
    predictions = {}
    for method in ("semantic_voxel", "gmmap"):
        path = options.run / "raw_predictions" / f"{method}.npz"
        if path.is_file():
            predictions[method] = dict(np.load(path))

    names = list(predictions)
    figure, axes = plt.subplots(1, 1 + len(names), figsize=(6 * (1 + len(names)), 5))
    axes = np.atleast_1d(axes)
    reference = next(iter(predictions.values()))
    scatter(axes[0], reference["xyz"], reference["ground_truth"], "GT semantic surface")
    for axis, method in zip(axes[1:], names):
        scatter(axis, predictions[method]["xyz"], predictions[method]["labels"], method)
    figure.tight_layout()
    figure.savefig(options.output / "semantic_topdown.png", dpi=200)
    plt.close(figure)

    if names:
        values = {
            key: [metrics["methods"][method][key] for method in names]
            for key in ("miou", "macc", "accuracy")
        }
        x = np.arange(len(names))
        width = 0.24
        figure, axis = plt.subplots(figsize=(8, 5))
        for offset, (key, scores) in enumerate(values.items()):
            axis.bar(x + (offset - 1) * width, scores, width, label=key)
        axis.set_xticks(x, names)
        axis.set_ylim(0, 1)
        axis.legend()
        axis.set_title("TartanGround outdoor semantic metrics")
        figure.tight_layout()
        figure.savefig(options.output / "semantic_metrics.png", dpi=200)
        plt.close(figure)

        gt = reference["ground_truth"]
        present = np.asarray(
            [np.any(gt == class_id) for class_id in range(1, len(class_names))]
        )
        indices = np.flatnonzero(present)
        y = np.arange(len(indices))
        figure, axes = plt.subplots(1, 2, figsize=(14, max(6, 0.34 * len(indices))))
        width = 0.8 / max(len(names), 1)
        for offset, method in enumerate(names):
            per_class = np.asarray(
                [np.nan if value is None else value for value in metrics["methods"][method]["per_class_iou"]],
                np.float64,
            )[indices]
            axes[0].barh(y + (offset - (len(names) - 1) / 2) * width, per_class, width, label=method)
        axes[0].set_yticks(y, [class_names[index + 1] for index in indices])
        axes[0].set_xlim(0, 1)
        axes[0].set_xlabel("IoU")
        axes[0].set_title("Per-class semantic IoU")
        axes[0].legend()
        if "gmmap" in names and "semantic_voxel" in names:
            gmmap_iou = np.asarray(
                [np.nan if value is None else value for value in metrics["methods"]["gmmap"]["per_class_iou"]],
                np.float64,
            )[indices]
            voxel_iou = np.asarray(
                [np.nan if value is None else value for value in metrics["methods"]["semantic_voxel"]["per_class_iou"]],
                np.float64,
            )[indices]
            delta = gmmap_iou - voxel_iou
            axes[1].barh(y, delta, color=np.where(delta >= 0, "tab:green", "tab:red"))
            axes[1].axvline(0, color="black", linewidth=0.8)
            axes[1].set_yticks(y, [class_names[index + 1] for index in indices])
            axes[1].set_xlabel("GMMap - voxel IoU")
            axes[1].set_title("Representation delta, shared frozen labels")
        figure.tight_layout()
        figure.savefig(options.output / "per_class_iou_and_delta.png", dpi=220)
        plt.close(figure)

        figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        map_bytes = [metrics["methods"][name]["serialized_bytes"]["total_serialized"] for name in names]
        latency = [metrics["methods"][name]["timing_s"]["mean"] for name in names]
        surface_count = [len(predictions[name]["prediction_surface_xyz"]) for name in names]
        for axis, values_, title, ylabel in (
            (axes[0], map_bytes, "Persistent serialized map", "bytes (log scale)"),
            (axes[1], latency, "Mapping latency", "seconds / selected frame"),
            (axes[2], surface_count, "Protocol-only export", "surface points"),
        ):
            axis.bar(names, values_)
            axis.set_title(title)
            axis.set_ylabel(ylabel)
        axes[0].set_yscale("log")
        figure.tight_layout()
        figure.savefig(options.output / "resource_and_export_tradeoff.png", dpi=220)
        plt.close(figure)

    ellipsoid_path = options.run / "raw_predictions" / "gmmap_ellipsoids.npz"
    if ellipsoid_path.is_file():
        data = np.load(ellipsoid_path)
        means = data["means"]
        covariance = data["covariances"]
        is_free = data["is_free"]
        semantic_labels = data["semantic_labels"]
        figure, axes = plt.subplots(2, 1, figsize=(13, 11))
        for axis, mask, title, color in (
            (axes[0], ~is_free, "occupied GMMap ellipsoids (2 sigma)", "tab:red"),
            (axes[1], is_free, "free GMMap ellipsoids (2 sigma)", "tab:blue"),
        ):
            selected = np.flatnonzero(mask)
            # A deterministic cap keeps reports legible without changing data.
            if len(selected) > 2500:
                selected = selected[np.linspace(0, len(selected) - 1, 2500).astype(int)]
            for index in selected:
                ground_axes = np.asarray([0, 2])
                display_covariance = covariance[index][
                    np.ix_(ground_axes, ground_axes)
                ]
                values, vectors = np.linalg.eigh(display_covariance)
                values = np.maximum(values, 0.0)
                angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
                patch = Ellipse(
                    means[index, ground_axes],
                    4 * np.sqrt(values[1]),
                    4 * np.sqrt(values[0]),
                    angle=angle,
                    fill=False,
                    linewidth=0.35,
                    alpha=0.55,
                    color=color,
                )
                axis.add_patch(patch)
            axis.autoscale()
            axis.set_aspect("equal")
            axis.set_title(title)
            axis.set_xlabel("x [m]")
            axis.set_ylabel("forward = world z [m]")
        figure.tight_layout()
        figure.savefig(options.output / "occupied_free_ellipsoids.png", dpi=220)
        plt.close(figure)

        occupied_semantic = (~is_free) & (semantic_labels > 0)
        figure, axis = plt.subplots(figsize=(12, 6))
        scatter(
            axis,
            means[occupied_semantic],
            semantic_labels[occupied_semantic],
            "sparse class evidence on occupied Gaussian representatives",
        )
        figure.tight_layout()
        figure.savefig(options.output / "semantic_gaussian_representatives.png", dpi=220)
        plt.close(figure)

        semantic_table = (
            options.run / "maps" / "gmmap" / "semantic_local_modes.npz"
        )
        if not semantic_table.is_file():
            semantic_table = options.run / "maps" / "gmmap" / "semantic_table.npz"
        if semantic_table.is_file():
            modes = np.load(semantic_table)
            mode_means = modes["spatial_mode_means"]
            mode_classes = modes["class_ids"]
            if "states" in modes.files:
                active = modes["states"] == 1
                mode_means = mode_means[active]
                mode_classes = mode_classes[active]
            upper = modes.get("spatial_mode_covariance_upper")
            if upper is not None and "states" in modes.files:
                upper = upper[active]
            if upper is not None:
                mode_covariance = np.zeros((len(upper), 3, 3), np.float32)
                mode_covariance[:, 0, 0] = upper[:, 0]
                mode_covariance[:, 0, 1] = mode_covariance[:, 1, 0] = upper[:, 1]
                mode_covariance[:, 0, 2] = mode_covariance[:, 2, 0] = upper[:, 2]
                mode_covariance[:, 1, 1] = upper[:, 3]
                mode_covariance[:, 1, 2] = mode_covariance[:, 2, 1] = upper[:, 4]
                mode_covariance[:, 2, 2] = upper[:, 5]
                figure, axis = plt.subplots(figsize=(13, 7))
                selected = np.arange(len(mode_means))
                if len(selected) > 3000:
                    selected = selected[np.linspace(0, len(selected) - 1, 3000).astype(int)]
                colors = plt.get_cmap("tab20")
                for index in selected:
                    ground_axes = np.asarray([0, 2])
                    display_covariance = mode_covariance[index][
                        np.ix_(ground_axes, ground_axes)
                    ]
                    values_, vectors = np.linalg.eigh(display_covariance)
                    values_ = np.maximum(values_, 0.0)
                    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
                    axis.add_patch(Ellipse(
                        mode_means[index, ground_axes],
                        4 * np.sqrt(values_[1]),
                        4 * np.sqrt(values_[0]),
                        angle=angle,
                        fill=False,
                        linewidth=0.35,
                        alpha=0.55,
                        color=colors(int(mode_classes[index]) % 20),
                    ))
                axis.autoscale()
                axis.set_aspect("equal")
                axis.set_title("active class-conditioned spatial sub-ellipsoids (2 sigma)")
                axis.set_xlabel("x [m]")
                axis.set_ylabel("forward = world z [m]")
                figure.tight_layout()
                figure.savefig(options.output / "semantic_mode_subellipsoids.png", dpi=220)
                plt.close(figure)

        statistics = metrics["methods"].get("gmmap", {}).get("statistics", {})
        lifecycle_keys = (
            "semantic_local_modes_active",
            "semantic_local_modes_tentative",
            "semantic_local_modes_rolled_back",
        )
        if any(key in statistics for key in lifecycle_keys):
            figure, axis = plt.subplots(figsize=(7, 4.5))
            axis.bar(
                ["active", "tentative", "rolled back"],
                [statistics.get(key, 0) for key in lifecycle_keys],
                color=["tab:green", "tab:orange", "tab:red"],
            )
            axis.set_ylabel("local semantic modes")
            axis.set_title("Adaptive coreset lifecycle")
            figure.tight_layout()
            figure.savefig(options.output / "semantic_mode_lifecycle.png", dpi=220)
            plt.close(figure)

    compact = {
        "scene": metrics["scene"],
        "frames": metrics["frames"],
        "semantic_source": metrics["semantic_source"],
        "methods": {
            method: {
                key: metrics["methods"][method][key]
                for key in ("miou", "macc", "accuracy", "unlabeled_fraction", "timing_s", "memory_bytes", "serialized_bytes")
            }
            for method in names
        },
        "failures": metrics["failures"],
    }
    (options.output / "summary.json").write_text(
        json.dumps(compact, indent=2, sort_keys=True), encoding="utf-8"
    )
    for artifact in ("scene_metrics.json", "resolved_config.json", "manifest.json"):
        source = options.run / artifact
        if source.is_file():
            shutil.copy2(source, options.output / artifact)


if __name__ == "__main__":
    main()
