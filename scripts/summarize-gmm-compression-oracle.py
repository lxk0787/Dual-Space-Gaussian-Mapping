#!/usr/bin/env python3
"""Aggregate, plot, and write the architecture decision for GMM compression."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    load_model,
    surface_labels,
    surface_positions,
)


CONDITIONS = (
    "ovi_label_oracle",
    "gt_instance_upper",
    "current_association_lower",
)
CONDITION_LABELS = {
    "ovi_label_oracle": "OVI-label → GMM",
    "gt_instance_upper": "GT-instance → GMM",
    "current_association_lower": "Current association → GMM",
}
METRICS = ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75")


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("w") as destination:
        json.dump(value, destination, indent=2, sort_keys=True)


def bootstrap(values, samples, seed):
    values = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    draws = generator.choice(values, size=(samples, len(values)), replace=True)
    means = np.mean(draws, axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def color_labels(labels):
    labels = np.asarray(labels, dtype=np.uint64)
    values = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    colors = np.column_stack(
        ((values >> 16) & 255, (values >> 8) & 255, values & 255)
    ).astype(np.float32) / 255.0
    colors[labels == 0] = 0.8
    return colors


def sample_surface(path, maximum=140000):
    ply = PlyData.read(str(path))
    points = surface_positions(ply)
    labels = surface_labels(ply)
    if len(points) > maximum:
        indices = np.linspace(0, len(points) - 1, maximum, dtype=np.int64)
        points = points[indices]
        labels = labels[indices]
    return points, labels


def model_covariances(model):
    upper = np.asarray(model.records["covariance_upper"], dtype=np.float64)
    covariance = np.zeros((len(upper), 3, 3), dtype=np.float64)
    covariance[:, 0, 0] = upper[:, 0]
    covariance[:, 0, 1] = covariance[:, 1, 0] = upper[:, 1]
    covariance[:, 0, 2] = covariance[:, 2, 0] = upper[:, 2]
    covariance[:, 1, 1] = upper[:, 3]
    covariance[:, 1, 2] = covariance[:, 2, 1] = upper[:, 4]
    covariance[:, 2, 2] = upper[:, 5]
    return covariance


def qualitative_figure(scene_root, scene, budgets, output):
    condition = scene_root / "ovi_label_oracle"
    source_path = condition / "source_projected" / "instance_map_gt.ply"
    selected_budgets = [budgets[0], budgets[-1]]
    rows = [("Frozen OVI source", source_path)]
    for budget in selected_budgets:
        rows.append(
            (
                "GMM budget {}".format(budget),
                condition
                / "budget-{:06d}".format(budget)
                / "predictions"
                / "instance_map_gt.ply",
            )
        )
    figure, axes = plt.subplots(4, 2, figsize=(12, 16))
    source_points, source_labels = sample_surface(source_path)
    for row, (title, path) in enumerate(rows):
        points, labels = sample_surface(path)
        axes[row, 0].scatter(
            points[:, 0], points[:, 1], c=color_labels(labels), s=0.12, rasterized=True
        )
        axes[row, 0].set_title("{}: instance support".format(title))
        axes[row, 0].set_aspect("equal")
        axes[row, 0].set_xlabel("x [m]")
        axes[row, 0].set_ylabel("y [m]")
        mismatch = labels != source_labels
        error_colors = np.full((len(labels), 3), 0.82)
        error_colors[np.logical_and(mismatch, labels == 0)] = [0.2, 0.4, 0.95]
        error_colors[np.logical_and(mismatch, labels != 0)] = [0.9, 0.15, 0.1]
        error_colors[np.logical_not(mismatch)] = [0.3, 0.7, 0.35]
        axes[row, 1].scatter(
            points[:, 0], points[:, 1], c=error_colors, s=0.12, rasterized=True
        )
        axes[row, 1].set_title(
            "{}: ID mismatch {:.1%}".format(title, float(np.mean(mismatch)))
        )
        axes[row, 1].set_aspect("equal")
        axes[row, 1].set_xlabel("x [m]")
        axes[row, 1].set_ylabel("y [m]")

    high_budget = budgets[-1]
    model = load_model(
        condition / "budget-{:06d}".format(high_budget) / "map.gmmoracle"
    )
    records = model.records
    covariances = model_covariances(model)
    component_indices = np.argsort(records["count"])[::-1]
    if len(component_indices) > 700:
        component_indices = component_indices[
            np.linspace(0, len(component_indices) - 1, 700, dtype=np.int64)
        ]
    axes[3, 0].scatter(
        source_points[:, 0],
        source_points[:, 1],
        c="0.85",
        s=0.08,
        rasterized=True,
    )
    for index in component_indices:
        covariance_xy = covariances[index][np.ix_([0, 1], [0, 1])]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_xy)
        eigenvalues = np.maximum(eigenvalues, 1.0e-12)
        direction = eigenvectors[:, 1]
        angle = np.degrees(np.arctan2(direction[1], direction[0]))
        mean = records[index]["mean"]
        label = int(records[index]["label"])
        ellipse = Ellipse(
            (mean[0], mean[1]),
            width=2.0 * model.support_sigma * np.sqrt(eigenvalues[1]),
            height=2.0 * model.support_sigma * np.sqrt(eigenvalues[0]),
            angle=angle,
            facecolor=color_labels([label])[0],
            edgecolor="black",
            linewidth=0.15,
            alpha=0.22,
        )
        axes[3, 0].add_patch(ellipse)
    axes[3, 0].set_title(
        "Budget {}: sampled 3σ GMM ellipses ({}/{})".format(
            high_budget, len(component_indices), model.component_count
        )
    )
    axes[3, 0].set_aspect("equal")
    axes[3, 0].set_xlabel("x [m]")
    axes[3, 0].set_ylabel("y [m]")

    metric_path = condition / "budget-{:06d}".format(high_budget) / "metrics.json"
    metrics = load_json(metric_path)
    text = [
        "Strict frozen-common-surface oracle",
        "Scene: {}".format(scene),
        "Budget: {} components".format(high_budget),
        "GMM bytes: {:,}".format(
            metrics["serialization"]["actual_serialized_bytes"]
        ),
        "mIoU: {:.4f}".format(metrics["metrics"]["instance_miou"]),
        "AP25/AP50/AP75: {:.4f} / {:.4f} / {:.4f}".format(
            metrics["metrics"]["instance_ap25"],
            metrics["metrics"]["instance_ap50"],
            metrics["metrics"]["instance_ap75"],
        ),
        "Surface unlabeled: {:.2%}".format(
            metrics["representation_fidelity"]["unlabeled_fraction"]
        ),
        "Source ID accuracy: {:.2%}".format(
            metrics["representation_fidelity"]["source_foreground_id_accuracy"]
        ),
        "",
        "Green: unchanged ID",
        "Red: wrong nonzero ID",
        "Blue: newly unlabeled",
    ]
    axes[3, 1].axis("off")
    axes[3, 1].text(0.02, 0.98, "\n".join(text), va="top", family="monospace")
    figure.suptitle("{} per-instance GMM compression oracle".format(scene), fontsize=16)
    figure.tight_layout()
    figure.savefig(output / "{}_qualitative_ellipses.png".format(scene), dpi=220)
    figure.savefig(output / "{}_qualitative_ellipses.pdf".format(scene))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--scenes", default="office0,office2")
    parser.add_argument(
        "--conditions",
        default=",".join(CONDITIONS),
        help="Comma-separated conditions present in the input root.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    args = parser.parse_args()
    scenes = [value for value in args.scenes.split(",") if value]
    conditions = [value for value in args.conditions.split(",") if value]
    if not conditions or not set(conditions).issubset(CONDITIONS):
        raise ValueError("unknown or empty condition selection")
    input_root = Path(args.input_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    summaries = {}
    failures = []
    for scene in scenes:
        scene_root = input_root / scene / "seed-0"
        summary_path = scene_root / "summary.json"
        if not summary_path.is_file():
            failures.append({"scene": scene, "reason": "missing summary.json"})
            continue
        summary = load_json(summary_path)
        summaries[scene] = summary
        if summary.get("status") != "success":
            failures.append(
                {"scene": scene, "reason": "status={}".format(summary.get("status"))}
            )
        metric_file = scene_root / "metrics_per_scene.json"
        if metric_file.is_file():
            records.extend(load_json(metric_file)["records"])
    if failures:
        write_json(output / "failures.json", failures)
        raise RuntimeError("incomplete oracle inputs: {}".format(failures))

    budgets = sorted(
        set(int(record["component_budget_requested"]) for record in records)
    )
    aggregate = {
        "schema_version": 1,
        "scenes": scenes,
        "seeds": [0],
        "bootstrap_samples": args.bootstrap_samples,
        "warning": (
            "Two scenes and one deterministic seed are an architecture oracle, "
            "not the frozen 8-scene/3-seed paper main table."
        ),
        "conditions": {},
    }
    for condition in conditions:
        aggregate["conditions"][condition] = {}
        for budget in budgets:
            selected = [
                record
                for record in records
                if record["method"] == condition
                and int(record["component_budget_requested"]) == budget
            ]
            by_metric = {}
            for metric in METRICS:
                values = [float(record["metrics"][metric]) for record in selected]
                by_metric[metric] = {
                    "values": values,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "scene_bootstrap_95_ci": bootstrap(
                        values,
                        args.bootstrap_samples,
                        args.bootstrap_seed + budget + len(metric),
                    ),
                }
            aggregate["conditions"][condition][str(budget)] = {
                "metrics": by_metric,
                "gmm_bytes": [
                    int(record["serialization"]["actual_serialized_bytes"])
                    for record in selected
                ],
                "gmm_bytes_mean": float(
                    np.mean(
                        [
                            record["serialization"]["actual_serialized_bytes"]
                            for record in selected
                        ]
                    )
                ),
                "unlabeled_fraction_mean": float(
                    np.mean(
                        [
                            record["representation_fidelity"]["unlabeled_fraction"]
                            for record in selected
                        ]
                    )
                ),
                "fragmentation_error_mean": float(
                    np.mean(
                        [record["diagnostics"]["fragmentation_error"] for record in selected]
                    )
                ),
                "merge_error_mean": float(
                    np.mean(
                        [record["diagnostics"]["merge_error"] for record in selected]
                    )
                ),
            }
    write_json(output / "metrics_per_scene.json", {"records": records})
    write_json(output / "metrics_aggregate.json", aggregate)

    # Accuracy-memory curves.
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, metric in zip(axes, ("instance_miou", "instance_ap50", "instance_ap75")):
        for condition in conditions:
            x = [
                aggregate["conditions"][condition][str(budget)]["gmm_bytes_mean"]
                for budget in budgets
            ]
            y = [
                aggregate["conditions"][condition][str(budget)]["metrics"][metric][
                    "mean"
                ]
                for budget in budgets
            ]
            line = axis.plot(
                x, y, marker="o", label=CONDITION_LABELS[condition]
            )[0]
            source_by_scene = {}
            for record in records:
                if record["method"] == condition:
                    source_by_scene.setdefault(
                        record["scene"], float(record["source_metrics"][metric])
                    )
            axis.axhline(
                float(np.mean(list(source_by_scene.values()))),
                color=line.get_color(),
                linestyle="--",
                linewidth=1.0,
                alpha=0.7,
            )
        axis.set_xscale("log")
        axis.set_xlabel("actual GMM binary bytes [log]")
        axis.set_ylabel(metric.replace("instance_", ""))
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.suptitle("Strict common-surface GMM compression Pareto (2-scene mean)")
    figure.tight_layout()
    figure.savefig(output / "01_accuracy_memory_pareto.png", dpi=220)
    figure.savefig(output / "01_accuracy_memory_pareto.pdf")
    plt.close(figure)

    # Diagnostics by budget.
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for condition in conditions:
        x = budgets
        axes[0].plot(
            x,
            [
                aggregate["conditions"][condition][str(budget)][
                    "unlabeled_fraction_mean"
                ]
                for budget in budgets
            ],
            marker="o",
            label=CONDITION_LABELS[condition],
        )
        axes[1].plot(
            x,
            [
                aggregate["conditions"][condition][str(budget)][
                    "fragmentation_error_mean"
                ]
                for budget in budgets
            ],
            marker="o",
        )
        axes[2].plot(
            x,
            [
                aggregate["conditions"][condition][str(budget)]["merge_error_mean"]
                for budget in budgets
            ],
            marker="o",
        )
    for axis, title in zip(
        axes, ("surface unlabeled", "fragmentation error", "merge error")
    ):
        axis.set_xscale("log", base=2)
        axis.set_xlabel("component budget")
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "02_diagnostics_by_budget.png", dpi=220)
    figure.savefig(output / "02_diagnostics_by_budget.pdf")
    plt.close(figure)

    for scene in scenes:
        qualitative_figure(
            input_root / scene / "seed-0", scene, budgets, output
        )

    with (output / "scene_budget_table.csv").open("w", newline="") as destination:
        fields = [
            "scene",
            "condition",
            "budget",
            "components",
            "gmm_bytes",
            "instance_miou",
            "instance_ap25",
            "instance_ap50",
            "instance_ap75",
            "unlabeled_fraction",
            "fragmentation_error",
            "merge_error",
        ]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "scene": record["scene"],
                    "condition": record["method"],
                    "budget": record["component_budget_requested"],
                    "components": record["component_count_actual"],
                    "gmm_bytes": record["serialization"]["actual_serialized_bytes"],
                    **{metric: record["metrics"][metric] for metric in METRICS},
                    "unlabeled_fraction": record["representation_fidelity"][
                        "unlabeled_fraction"
                    ],
                    "fragmentation_error": record["diagnostics"][
                        "fragmentation_error"
                    ],
                    "merge_error": record["diagnostics"]["merge_error"],
                }
            )


if __name__ == "__main__":
    main()
