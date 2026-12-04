#!/usr/bin/env python3
"""Aggregate the frozen A/C full-200 development runs without tuning them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap50",
)


def read_json(path: Path):
    return json.loads(path.read_text())


def timing(path: Path):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    result = {}
    for name in ("latency_s", "integration_s", "entity_fusion_s", "raycast_s", "vlm_s"):
        values = np.asarray([float(row[name]) for row in rows if name in row], dtype=float)
        if len(values):
            result[name] = {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}
    return result


def record(root: Path, condition: str, scene: str):
    run = root / "gmmap_struct_union" / scene / "seed-0"
    metrics = read_json(run / "scene_metrics.json")
    performance = read_json(run / "performance.json")
    diagnostics = metrics["instance_partition_diagnostics"]["fragmentation_merge"]
    return {
        "condition": condition,
        "scene": scene,
        "seed": 0,
        "run_dir": str(run),
        "reproducibility": {
            "resolved_config": str(run / "config.resolved.yaml"),
            "launcher_manifest": str(run / "launcher.resolved.json"),
            "resolved_config_sha256": hashlib.sha256((run / "config.resolved.yaml").read_bytes()).hexdigest(),
        },
        "metrics": {name: metrics["metrics"].get(name) for name in METRICS + ("semantic_instance_ap25", "semantic_instance_ap_all")},
        "diagnostics": {name: diagnostics.get(name) for name in ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error", "fragment_excess_parts", "merge_excess_targets")},
        "timing": timing(run / "timing_per_frame.csv"),
        "resources": {name: performance.get(name) for name in ("peak_rss_bytes", "peak_vram_bytes", "vlm_queries", "map_memory", "serialization", "latency_p50_s", "latency_p95_s", "end_to_end_fps")},
        "map_statistics": performance.get("map_statistics", {}),
    }


def save(fig, output: Path, stem: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def summary(values):
    """Scene-wise mean, sample std, and deterministic scene-bootstrap CI."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    bootstrap = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "bootstrap_ci95": [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))],
        "n_scenes": int(len(values)),
    }


def paired_figure(rows, output):
    scenes = sorted({row["scene"] for row in rows})
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    values = np.asarray([[lookup["partition", scene]["metrics"][metric] - lookup["base", scene]["metrics"][metric] for metric in METRICS] for scene in scenes])
    fig, axis = plt.subplots(figsize=(12, 3.6))
    image = axis.imshow(values, cmap="RdYlGn", vmin=-.10, vmax=.10, aspect="auto")
    for row in range(len(scenes)):
        for column in range(len(METRICS)):
            axis.text(column, row, f"{values[row, column]:+.3f}", ha="center", va="center", fontsize=9)
    axis.set_xticks(range(len(METRICS)), ("inst mIoU", "AP25", "AP50", "AP75", "sem mIoU", "mAcc", "sem-inst AP50"), rotation=25, ha="right")
    axis.set_yticks(range(len(scenes)), scenes)
    axis.set_title("C reversible partition − A no partition (frozen 200-frame development runs)", weight="bold")
    fig.colorbar(image, ax=axis, label="paired scene difference")
    save(fig, output, "paired_metric_deltas")


def lifecycle_figure(rows, output):
    partition = [row for row in rows if row["condition"] == "partition"]
    scenes = [row["scene"] for row in partition]
    names = ("partition_children_active", "partition_children_tentative", "partition_children_rolled_back")
    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    bottom = np.zeros(len(partition))
    for name, color in zip(names, ("#2ca02c", "#ffbf00", "#d62728")):
        values = np.asarray([row["map_statistics"].get(name, 0) for row in partition])
        axis.bar(scenes, values, bottom=bottom, label=name.replace("partition_children_", ""), color=color)
        bottom += values
    axis.set(ylabel="children", title="Reversible child lifecycle at final map state")
    axis.legend(); axis.grid(axis="y", alpha=.2)
    save(fig, output, "partition_lifecycle")


def timing_figure(rows, output):
    scenes = sorted({row["scene"] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, stat in zip(axes, ("mean", "p95")):
        for condition, color in (("base", "#4c78a8"), ("partition", "#f58518")):
            values = [next(row for row in rows if row["condition"] == condition and row["scene"] == scene)["timing"].get("raycast_s", {}).get(stat, np.nan) for scene in scenes]
            axis.plot(scenes, values, marker="o", color=color, label=condition)
        axis.set(title=f"Raycast {stat}", ylabel="seconds/frame")
        axis.grid(alpha=.2); axis.legend()
    fig.suptitle("Indexed partition decoder timing")
    save(fig, output, "raycast_timing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--partition-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", default="office0,room0")
    args = parser.parse_args()
    scenes = tuple(item.strip() for item in args.scenes.split(",") if item.strip())
    rows = [record(args.base_root, "base", scene) for scene in scenes] + [record(args.partition_root, "partition", scene) for scene in scenes]
    aggregate = {"protocol": {"scenes": list(scenes), "seed": 0, "bootstrap_resamples": 10000,
                               "note": "Development-only two-scene, one-seed validation; not a final main-table result."}}
    for condition in ("base", "partition"):
        selected = [row for row in rows if row["condition"] == condition]
        aggregate[condition] = {metric: summary([row["metrics"][metric] for row in selected]) for metric in METRICS}
        aggregate[condition].update({
            "unlabeled": summary([row["diagnostics"]["foreground_unlabeled_fraction"] for row in selected]),
            "fragment": summary([row["diagnostics"]["fragmentation_error"] for row in selected]),
            "merge": summary([row["diagnostics"]["merge_error"] for row in selected]),
        })
    deltas = {metric: [row["metrics"][metric] for row in rows if row["condition"] == "partition"] for metric in METRICS}
    base_by_scene = {row["scene"]: row for row in rows if row["condition"] == "base"}
    part_by_scene = {row["scene"]: row for row in rows if row["condition"] == "partition"}
    aggregate["paired_partition_minus_base"] = {metric: summary([part_by_scene[s]["metrics"][metric] - base_by_scene[s]["metrics"][metric] for s in scenes]) for metric in METRICS}
    paired_figure(rows, args.output_dir)
    lifecycle_figure(rows, args.output_dir)
    timing_figure(rows, args.output_dir)
    (args.output_dir / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True))
    (args.output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True))
    manifest = {
        "kind": "reversible_partition_v2_full200_development_report",
        "scenes": list(scenes), "seed": 0,
        "raw_run_roots": {"base": str(args.base_root), "partition": str(args.partition_root)},
        "source_artifacts": [{"condition": row["condition"], "scene": row["scene"], **row["reproducibility"]} for row in rows],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
