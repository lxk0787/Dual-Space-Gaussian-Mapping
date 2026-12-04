#!/usr/bin/env python3
"""Render the auditable baseline matrix without crossing protocol boundaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "reports/latest/unified_baseline_matrix/coverage.json"
DEFAULT_CONFIG = ROOT / "configs/benchmark/unified_baseline_matrix_v1.json"


def load(path: Path):
    return json.loads(path.read_text())


def write_coverage(payload: dict, output: Path) -> None:
    """Keep the machine-readable report synchronized with rendered artifacts."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "coverage.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def display_names(config: dict) -> dict[tuple[str, str], str]:
    return {
        (dataset, method): record.get("display", method)
        for dataset, spec in config["datasets"].items()
        for method, record in spec["methods"].items()
    }


def write_cell_csv(payload: dict, output: Path) -> None:
    metric_names = sorted(
        {
            metric
            for cells in payload["cells"].values()
            for cell in cells
            for metric in (cell.get("metrics") or {})
        }
    )
    with (output / "scene_seed_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["dataset", "method", "scene", "seed", "status", "artifact", "reason"]
            + metric_names
        )
        for dataset, cells in payload["cells"].items():
            for cell in cells:
                metrics = cell.get("metrics") or {}
                writer.writerow(
                    [dataset, cell["method"], cell["scene"], cell["seed"], cell["status"],
                     cell.get("artifact"), cell.get("reason")]
                    + [metrics.get(name) for name in metric_names]
                )


def write_aggregate_csv(payload: dict, output: Path) -> None:
    with (output / "aggregate_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["dataset", "method", "metric", "macro_mean", "scene_std", "ci95_low",
             "ci95_high", "num_scenes", "successful_cells", "expected_cells", "complete"]
        )
        for dataset, methods in payload["aggregates"].items():
            for method, aggregate in methods.items():
                for metric, values in aggregate["aggregate"].items():
                    low, high = values["scene_bootstrap_95_ci"]
                    writer.writerow(
                        [dataset, method, metric, values["macro_mean"],
                         values["std_across_scenes"], low, high, values["num_scenes"],
                         aggregate["successful_cells"], aggregate["expected_cells"],
                         aggregate["complete"]]
                    )


def coverage_figure(payload: dict, names: dict, output: Path) -> None:
    rows = [
        (dataset, method, summary)
        for dataset, methods in payload["summary"].items()
        for method, summary in methods.items()
    ]
    labels = [f"{dataset} · {names.get((dataset, method), method)}" for dataset, method, _ in rows]
    success = []
    blocked = []
    missing_failed = []
    for _, _, row in rows:
        counts = row["status_counts"]
        applicable = row["expected_cells"] - counts["not_applicable"]
        denominator = max(applicable, 1)
        success.append(counts["success"] / denominator)
        blocked.append(counts["blocked"] / denominator)
        missing_failed.append((counts["missing"] + counts["failed"]) / denominator)
    y = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(12, max(6, 0.36 * len(rows))))
    axis.barh(y, success, label="success", color="#3A923A")
    axis.barh(y, blocked, left=success, label="blocked", color="#F2CF5B")
    axis.barh(y, missing_failed, left=np.asarray(success) + np.asarray(blocked),
              label="missing/failed", color="#D95F5F")
    axis.set_yticks(y, labels)
    axis.set_xlim(0, 1)
    axis.set_xlabel("fraction of applicable scene/seed cells")
    axis.set_title("Frozen benchmark coverage (N/A deterministic repeats excluded)")
    axis.invert_yaxis()
    axis.legend(ncols=3, loc="lower right")
    figure.tight_layout()
    figure.savefig(output / "01_coverage.png", dpi=180)
    plt.close(figure)


def metric_figure(
    payload: dict,
    config: dict,
    names: dict,
    dataset: str,
    metrics: list[str],
    filename: str,
) -> None:
    methods = list(config["datasets"][dataset]["methods"])
    aggregate = payload["aggregates"][dataset]
    x = np.arange(len(metrics), dtype=np.float64)
    width = 0.82 / max(len(methods), 1)
    figure, axis = plt.subplots(figsize=(max(11, 1.35 * len(metrics)), 6.5))
    for index, method in enumerate(methods):
        values = [aggregate[method]["aggregate"].get(metric, {}).get("macro_mean", np.nan)
                  for metric in metrics]
        label = names.get((dataset, method), method)
        success = payload["summary"][dataset][method]["status_counts"]["success"]
        applicable = payload["summary"][dataset][method]["expected_cells"] - payload["summary"][dataset][method]["status_counts"]["not_applicable"]
        axis.bar(x + (index - (len(methods) - 1) / 2) * width, values, width,
                 label=f"{label} ({success}/{applicable})")
    axis.set_xticks(x, [metric.replace("semantic_", "sem-").replace("instance_", "inst-")
                        for metric in metrics], rotation=20, ha="right")
    axis.set_ylim(bottom=0)
    axis.set_ylabel("score")
    axis.set_title(f"{dataset}: within-protocol macro metrics")
    axis.legend(fontsize=8, ncols=2)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(Path(filename), dpi=180)
    plt.close(figure)


def metric_table(payload: dict, config: dict, names: dict, dataset: str) -> list[str]:
    spec = config["datasets"][dataset]
    lines = [f"### {dataset}", "", "| method | coverage | " + " | ".join(spec["metrics"]) + " |",
             "|---|---:|" + "---:|" * len(spec["metrics"])]
    for method in spec["methods"]:
        summary = payload["summary"][dataset][method]
        counts = summary["status_counts"]
        applicable = summary["expected_cells"] - counts["not_applicable"]
        aggregate = payload["aggregates"][dataset][method]["aggregate"]
        values = []
        for metric in spec["metrics"]:
            row = aggregate.get(metric)
            values.append("—" if row is None else f"{row['macro_mean']:.4f}")
        lines.append(
            f"| {names.get((dataset, method), method)} | {counts['success']}/{applicable} | "
            + " | ".join(values) + " |"
        )
    lines.append("")
    return lines


def paper_reference_tables(config: dict) -> list[str]:
    """Render protocol-separated paper/leaderboard sanity references."""
    lines = [
        "## Paper and leaderboard references (not pooled)", "",
        "These values are copied from the frozen fact sources recorded in the repository. "
        "They are never averaged with local executions and are not evidence that the local "
        "adapter reproduced the corresponding protocol.", "",
    ]
    for dataset, records in config.get("paper_references", {}).items():
        metric_names = sorted(
            {metric for record in records for metric in record.get("metrics", {})}
        )
        lines.extend([
            f"### {dataset} reference values", "",
            "| method | " + " | ".join(metric_names) + " | source |",
            "|---|" + "---:|" * len(metric_names) + "---|",
        ])
        for record in records:
            metrics = record.get("metrics", {})
            values = [
                "—" if metric not in metrics else f"{metrics[metric]:.4f}"
                for metric in metric_names
            ]
            lines.append(
                f"| {record['method']} | " + " | ".join(values)
                + f" | {record['source']} |"
            )
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/latest/unified_baseline_matrix")
    args = parser.parse_args()
    payload = load(args.input)
    config = load(args.config)
    names = display_names(config)
    args.output.mkdir(parents=True, exist_ok=True)
    write_coverage(payload, args.output)
    write_cell_csv(payload, args.output)
    write_aggregate_csv(payload, args.output)
    coverage_figure(payload, names, args.output)
    metric_figure(
        payload, config, names, "replica",
        ["instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
         "semantic_miou", "semantic_macc", "semantic_instance_ap50"],
        str(args.output / "02_replica_metrics.png"),
    )
    metric_figure(
        payload, config, names, "tartanground",
        ["semantic_miou", "semantic_fmiou", "semantic_accuracy"],
        str(args.output / "03_tartanground_metrics.png"),
    )
    metric_figure(
        payload, config, names, "kitti360",
        ["semantic_miou", "semantic_category_miou", "instance_miou",
         "instance_ap25", "instance_ap50"],
        str(args.output / "04_kitti360_metrics.png"),
    )
    lines = [
        "# Unified indoor/outdoor baseline matrix", "",
        "This report is generated from raw scene/seed leaves and validated report fact sources. It is **not** a cross-protocol leaderboard.", "",
        f"Integration commit: `{subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}`", "",
        "Replica/ScanNet, RayFronts TartanGround, and adapted KITTI-360 metrics remain in separate tables. Coverage is printed beside every method; incomplete values are provisional and missing/failed/blocked cells remain in `coverage.json`.", "",
    ]
    for dataset in ("replica", "tartanground", "kitti360"):
        lines.extend(metric_table(payload, config, names, dataset))
    notes = config.get("execution_notes", [])
    if notes:
        lines.extend(["## Execution and recovery notes", ""])
        lines.extend([f"- {note}" for note in notes])
        lines.append("")
    lines.extend(paper_reference_tables(config))
    lines.extend([
        "## Artifacts", "",
        "- `coverage.json`: every expected scene/seed cell and blocker.",
        "- `scene_seed_metrics.csv`: raw unified rows.",
        "- `aggregate_metrics.csv`: seed-within-scene then unweighted scene macro, scene std and 10,000-resample 95% CI.",
        "- `01_coverage.png` through `04_kitti360_metrics.png`: presentation figures with coverage labels.",
        "- `scene_analysis/`: per-scene indoor/outdoor score, error, class, best-method, and ideal-GT residual diagnostics.",
        "", "## Current hard blocker", "",
        "ScanNet results remain blocked until the authorized official 18-sequence files are present at `/data/ScanNet`; no blocked cell is converted to zero or omitted.", "",
    ])
    (args.output / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
