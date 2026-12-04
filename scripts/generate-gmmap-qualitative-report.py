#!/usr/bin/env python3
"""Generate compact quantitative and qualitative GMMap development figures."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from plyfile import PlyData


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.backends.gmmap_instance import load_native_module  # noqa: E402


METRICS = (
    "instance_miou",
    "instance_ap25",
    "instance_ap50",
    "semantic_miou",
    "semantic_macc",
    "semantic_instance_ap25",
)


def parse_variant(value):
    name, separator, directory = value.partition("=")
    if not separator or not name or not directory:
        raise argparse.ArgumentTypeError("variant must be NAME=RUN_DIRECTORY")
    return name, Path(directory).resolve()


def label_colors(labels):
    labels = np.asarray(labels, dtype=np.uint64)
    values = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    colors = np.stack(
        ((values >> 16) & 255, (values >> 8) & 255, values & 255), axis=-1
    ).astype(np.float32) / 255.0
    colors[labels == 0] = 0.82
    return colors


def load_surface(path, max_points=160000):
    vertices = PlyData.read(str(path))["vertex"].data
    count = len(vertices)
    indices = (
        np.arange(count)
        if count <= max_points
        else np.linspace(0, count - 1, max_points, dtype=np.int64)
    )
    points = np.stack(
        (vertices["x"][indices], vertices["y"][indices], vertices["z"][indices]),
        axis=-1,
    )
    return points, np.asarray(vertices["label"][indices], dtype=np.uint32)


def load_components(path, object_table_path=None):
    module = load_native_module()
    config = module.MapConfig()
    config.use_cuda = False
    native_map = module.InstanceMap(config)
    native_map.load(str(path))
    aliases = {}
    if object_table_path is not None and Path(object_table_path).is_file():
        table = np.load(object_table_path)
        if "alias_ids" in table and "alias_targets" in table:
            aliases = {
                int(source): int(target)
                for source, target in zip(table["alias_ids"], table["alias_targets"])
            }
    raw = native_map.query_components(
        np.full(3, -1.0e6, np.float32), np.full(3, 1.0e6, np.float32), True
    )
    components = []
    for item in raw:
        covariance = np.asarray(item["covariance"], dtype=np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        evidence = {
            int(key): float(value[0]) for key, value in item["instance_evidence"].items()
        }
        label = (
            aliases.get(
                min(evidence.items(), key=lambda entry: (-entry[1], entry[0]))[0],
                min(evidence.items(), key=lambda entry: (-entry[1], entry[0]))[0],
            )
            if evidence
            else 0
        )
        components.append(
            {
                "mean": np.asarray(item["mean"], dtype=np.float64),
                "covariance": covariance,
                "eigenvalues": np.maximum(eigenvalues, 1.0e-12),
                "eigenvectors": eigenvectors,
                "label": label,
            }
        )
    return components


def save_figure(figure, output_directory, stem):
    figure.savefig(output_directory / (stem + ".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_directory / (stem + ".pdf"), bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", action="append", type=parse_variant, required=True)
    parser.add_argument("--gt-instance", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    variants = []
    for name, directory in args.variant:
        metrics = json.loads((directory / "scene_metrics.json").read_text())
        performance = json.loads((directory / "performance.json").read_text())
        gmmap_path = directory / "serialized_map" / "map.gmmap"
        variants.append(
            {
                "name": name,
                "directory": directory,
                "metrics": metrics,
                "performance": performance,
                "components": load_components(
                    gmmap_path, directory / "serialized_map" / "object_table.npz"
                ) if gmmap_path.exists() else [],
            }
        )

    # Main metric bars.
    figure, axis = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(METRICS))
    width = 0.82 / len(variants)
    plotted_values = []
    for index, variant in enumerate(variants):
        values = [variant["metrics"]["metrics"][metric] for metric in METRICS]
        plotted_values.extend(values)
        axis.bar(x + (index - (len(variants) - 1) / 2) * width, values, width, label=variant["name"])
    axis.set_xticks(x, [metric.replace("semantic_instance", "sem-inst").replace("instance_", "inst-").replace("semantic_", "sem-") for metric in METRICS], rotation=20, ha="right")
    axis.set_ylabel("score")
    axis.set_ylim(0.0, max(0.5, 1.08 * max(plotted_values)))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=max(1, len(variants) // 2))
    axis.set_title("Controlled development metrics")
    save_figure(figure, output, "01_metrics")

    # Accuracy-memory tradeoff and component count.
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for variant in variants:
        performance = variant["performance"]
        map_mb = performance["serialization"]["total_serialized"] / 1.0e6
        miou = variant["metrics"]["metrics"]["instance_miou"]
        occupied = performance["map_statistics"].get("occupied_components", 0)
        axes[0].scatter(map_mb, miou, s=35 + min(120, 0.02 * occupied), alpha=0.8)
        axes[0].annotate(variant["name"], (map_mb, miou), xytext=(5, 4), textcoords="offset points")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("serialized representation [MB, log scale]")
    axes[0].set_ylabel("instance mIoU")
    axes[0].grid(alpha=0.25)
    axes[1].bar(
        [variant["name"] for variant in variants],
        [
            variant["performance"]["map_statistics"].get(
                "occupied_components",
                variant["performance"]["map_statistics"].get(
                    "allocated_label_voxels", 0
                ),
            )
            for variant in variants
        ],
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("representation elements [log]\n(Gaussians or allocated voxels)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.25)
    figure.suptitle("Adaptive-detail tradeoff")
    save_figure(figure, output, "02_memory_accuracy_tradeoff")

    # Gaussian scale and anisotropy distributions.
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for variant in variants:
        if not variant["components"]:
            continue
        eigenvalues = np.stack([item["eigenvalues"] for item in variant["components"]])
        maximum_sigma = np.sqrt(eigenvalues[:, -1])
        anisotropy = np.sqrt(eigenvalues[:, -1] / eigenvalues[:, 0])
        axes[0].hist(maximum_sigma, bins=45, histtype="step", density=True, label=variant["name"])
        axes[1].hist(np.clip(anisotropy, 1, 100), bins=np.geomspace(1, 100, 45), histtype="step", density=True, label=variant["name"])
    axes[0].set_xlabel("largest Gaussian sigma [m]")
    axes[1].set_xlabel("anisotropy ratio (largest/smallest sigma)")
    axes[1].set_xscale("log")
    for axis in axes:
        axis.set_ylabel("density")
        axis.grid(alpha=0.25)
        axis.legend()
    save_figure(figure, output, "03_gaussian_structure")

    # Matched surfaces plus 1/2/3-sigma ellipsoids expose support sensitivity.
    surfaces = [("GT", Path(args.gt_instance).resolve())] + [
        (variant["name"], variant["directory"] / "postprocessed" / "instance_map_gt.ply")
        for variant in variants
    ]
    component_sets = [[]] + [variant["components"] for variant in variants]
    figure = plt.figure(figsize=(4.0 * len(surfaces), 10.8))
    axes = [[None for _ in surfaces] for _ in range(3)]
    for column, (name, path) in enumerate(surfaces):
        points, labels = load_surface(path)
        colors = label_colors(labels)
        axes[0][column] = figure.add_subplot(3, len(surfaces), column + 1)
        axes[1][column] = figure.add_subplot(3, len(surfaces), len(surfaces) + column + 1)
        axes[2][column] = figure.add_subplot(
            3, len(surfaces), 2 * len(surfaces) + column + 1, projection="3d"
        )
        axes[0][column].scatter(points[:, 0], points[:, 2], c=colors, s=0.12, rasterized=True)
        axes[1][column].scatter(points[:, 0], points[:, 1], c=colors, s=0.12, rasterized=True)
        axes[0][column].set_title(name)
        for row in range(2):
            axes[row][column].set_aspect("equal")
            axes[row][column].set_xticks([])
            axes[row][column].set_yticks([])
        components = component_sets[column]
        if components:
            if len(components) > 320:
                ids = np.linspace(0, len(components) - 1, 320, dtype=np.int64)
                components = [components[index] for index in ids]
            angle = np.linspace(0.0, 2.0 * np.pi, 25)
            for sigma, alpha, linewidth in ((1.0, 0.22, 0.22), (2.0, 0.45, 0.34), (3.0, 0.68, 0.42)):
                rings, ring_colors = [], []
                for component in components:
                    values, vectors = np.linalg.eigh(component["covariance"])
                    radii = sigma * np.sqrt(np.maximum(values, 1.0e-12))
                    for first, second in ((0, 1), (0, 2), (1, 2)):
                        local = np.zeros((len(angle), 3), dtype=np.float64)
                        local[:, first] = radii[first] * np.cos(angle)
                        local[:, second] = radii[second] * np.sin(angle)
                        rings.append(local @ vectors.T + component["mean"])
                        ring_colors.append(label_colors([component["label"]])[0])
                axes[2][column].add_collection3d(
                    Line3DCollection(
                        rings, colors=ring_colors, linewidths=linewidth, alpha=alpha
                    )
                )
            means = np.stack([component["mean"] for component in components])
            lower, upper = means.min(axis=0), means.max(axis=0)
            center = 0.5 * (lower + upper)
            extent = np.maximum(upper - lower, 0.2)
            axes[2][column].set_xlim(center[0] - extent[0] / 2, center[0] + extent[0] / 2)
            axes[2][column].set_ylim(center[1] - extent[1] / 2, center[1] + extent[1] / 2)
            axes[2][column].set_zlim(center[2] - extent[2] / 2, center[2] + extent[2] / 2)
            axes[2][column].set_box_aspect(extent)
            axes[2][column].view_init(elev=24, azim=-58)
        else:
            axes[2][column].text2D(
                0.5, 0.5, "no Gaussian representation", ha="center", va="center",
                transform=axes[2][column].transAxes,
            )
        axes[2][column].set_xticks([])
        axes[2][column].set_yticks([])
        axes[2][column].set_zticks([])
    axes[0][0].set_ylabel("top view (x-z)")
    axes[1][0].set_ylabel("front view (x-y)")
    axes[2][0].set_ylabel("1sigma / 2sigma / 3sigma ellipsoids")
    save_figure(figure, output, "04_instance_qualitative")

    # Top-down occupied Gaussian ellipses expose adaptive scale directly.
    gmmap_variants = [variant for variant in variants if variant["components"]]
    figure, axes = plt.subplots(
        1, max(1, len(gmmap_variants)), figsize=(4.2 * max(1, len(gmmap_variants)), 4.2)
    )
    axes = np.atleast_1d(axes)
    if not gmmap_variants:
        axes[0].text(0.5, 0.5, "No GMMap variants", ha="center", va="center")
        axes[0].set_axis_off()
    for axis, variant in zip(axes, gmmap_variants):
        components = variant["components"]
        if len(components) > 1800:
            ids = np.linspace(0, len(components) - 1, 1800, dtype=np.int64)
            components = [components[index] for index in ids]
        for component in components:
            covariance_xz = component["covariance"][np.ix_([0, 2], [0, 2])]
            values, vectors = np.linalg.eigh(covariance_xz)
            angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
            ellipse = Ellipse(
                component["mean"][[0, 2]],
                4.0 * np.sqrt(max(values[1], 0.0)),
                4.0 * np.sqrt(max(values[0], 0.0)),
                angle=angle,
                facecolor=label_colors([component["label"]])[0],
                edgecolor="none",
                alpha=0.22,
            )
            axis.add_patch(ellipse)
        if components:
            means = np.stack([component["mean"] for component in components])
            axis.set_xlim(means[:, 0].min() - 0.5, means[:, 0].max() + 0.5)
            axis.set_ylim(means[:, 2].min() - 0.5, means[:, 2].max() + 0.5)
        axis.set_aspect("equal")
        axis.set_title(variant["name"])
        axis.set_xlabel("x [m]")
        axis.set_ylabel("z [m]")
    save_figure(figure, output, "05_gaussian_ellipses_topdown")

    # Per-class semantic IoU helps identify walls/doors/furniture tradeoffs.
    classes = sorted(
        set().union(*(variant["metrics"]["semantic_per_class"] for variant in variants))
    )
    scored = []
    for class_name in classes:
        values = [
            variant["metrics"]["semantic_per_class"].get(class_name, {}).get("iou", 0.0)
            for variant in variants
        ]
        scored.append((max(values), class_name, values))
    scored = sorted(scored, reverse=True)[:16]
    matrix = np.asarray([item[2] for item in scored], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(1.2 * len(variants) + 4.5, 7.0))
    image = axis.imshow(matrix, vmin=0.0, vmax=max(0.5, float(matrix.max())), cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(variants)), [variant["name"] for variant in variants], rotation=20, ha="right")
    axis.set_yticks(range(len(scored)), [item[1] for item in scored])
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, "{:.2f}".format(matrix[row, column]), ha="center", va="center", color="white" if matrix[row, column] < 0.22 else "black", fontsize=8)
    figure.colorbar(image, ax=axis, label="semantic IoU")
    axis.set_title("Per-class boundary/detail behavior")
    save_figure(figure, output, "06_semantic_class_iou")

    # System costs are kept separate from accuracy and structural plots.
    names = [variant["name"] for variant in variants]
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    axes[0, 0].bar(
        names,
        [variant["performance"]["serialization"]["total_serialized"] / 1.0e6 for variant in variants],
    )
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("serialized representation [MB, log]")
    axes[0, 1].bar(
        names, [variant["performance"]["end_to_end_fps"] for variant in variants]
    )
    axes[0, 1].set_ylabel("end-to-end FPS (diagnostic)")
    latency_x = np.arange(len(variants))
    axes[1, 0].bar(
        latency_x - 0.18,
        [variant["performance"]["latency_p50_s"] for variant in variants],
        0.36,
        label="P50",
    )
    axes[1, 0].bar(
        latency_x + 0.18,
        [variant["performance"]["latency_p95_s"] for variant in variants],
        0.36,
        label="P95",
    )
    axes[1, 0].set_xticks(latency_x, names)
    axes[1, 0].set_ylabel("per-frame latency [s]")
    axes[1, 0].legend()
    axes[1, 1].bar(
        names, [variant["performance"].get("vlm_queries", 0) for variant in variants]
    )
    axes[1, 1].set_ylabel("VLM queries")
    for axis in axes.flat:
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Representation and online-system costs")
    save_figure(figure, output, "07_runtime_memory_queries")

    rows = []
    for variant in variants:
        row = {
            "variant": variant["name"],
            **{metric: variant["metrics"]["metrics"][metric] for metric in METRICS},
            "serialized_bytes": variant["performance"]["serialization"]["total_serialized"],
            "occupied_components": variant["performance"]["map_statistics"].get("occupied_components"),
            "free_components": variant["performance"]["map_statistics"].get("free_components"),
            "allocated_label_voxels": variant["performance"]["map_statistics"].get("allocated_label_voxels"),
            "fps_diagnostic": variant["performance"]["end_to_end_fps"],
        }
        rows.append(row)
    (output / "summary.json").write_text(json.dumps({"variants": rows}, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = [
        "# GMMap indoor development qualitative report",
        "",
        "All panels use the same frozen RGB-D, poses, masks, depth segments, VLM and evaluation code.",
        "Shared-GPU speed is diagnostic only.",
        "",
    ]
    for stem in (
        "01_metrics",
        "02_memory_accuracy_tradeoff",
        "03_gaussian_structure",
        "04_instance_qualitative",
        "05_gaussian_ellipses_topdown",
        "06_semantic_class_iou",
        "07_runtime_memory_queries",
    ):
        report.extend(("## " + stem, "", "![{}]({}.png)".format(stem, stem), ""))
    (output / "README.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
