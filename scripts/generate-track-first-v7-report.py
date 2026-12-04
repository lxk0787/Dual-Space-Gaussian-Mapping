#!/usr/bin/env python3
"""Generate the auditable office0 TrackFirst D3--D7 gate report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS = {
    "old causal": Path("/runs/reversible-partition-v2-ablation-base50/gmmap_struct_union/office0/seed-0"),
    "D3": Path("/runs/track-first-history-v3-gate/no-partition/gmmap_struct_union/office0/seed-0"),
    "E3": Path("/runs/track-first-history-v3-gate/adaptive-partition/gmmap_struct_union/office0/seed-0"),
    "D4": Path("/runs/track-first-robust-v4-gate/no-partition/gmmap_struct_union/office0/seed-0"),
    "E4": Path("/runs/track-first-robust-v4-gate/adaptive-partition/gmmap_struct_union/office0/seed-0"),
    "D5": Path("/runs/track-first-consensus-v5-gate/no-partition/gmmap_struct_union/office0/seed-0"),
    "E5": Path("/runs/track-first-consensus-v5-gate/adaptive-partition/gmmap_struct_union/office0/seed-0"),
    "D6": Path("/runs/track-first-committed-prior-v6-gate/no-partition/gmmap_struct_union/office0/seed-0"),
    "E6": Path("/runs/track-first-committed-prior-v6-gate/adaptive-partition/gmmap_struct_union/office0/seed-0"),
    "D7": Path("/runs/track-first-continuity-guard-v7-gate/no-partition/gmmap_struct_union/office0/seed-0"),
    "E7": Path("/runs/track-first-continuity-guard-v7-gate/adaptive-partition/gmmap_struct_union/office0/seed-0"),
}

CONTEXT_200 = {
    "OVI": Path("/runs/replica-formal-accuracy/office0/ovi_tsdf/office0/seed-0"),
    "causal GMMap": Path("/runs/reversible-partition-v2-full200-base/gmmap_struct_union/office0/seed-0"),
    "legacy anchors": Path("/runs/gmmap-spatial-anchor-full200-locked-v1/office0/gmmap_struct_union/office0/seed-0"),
}

METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
    "one_to_one_precision25", "one_to_one_precision50", "one_to_one_precision75",
    "one_to_one_recall25", "one_to_one_recall50", "one_to_one_recall75",
    "one_to_one_f1_25", "one_to_one_f1_50", "one_to_one_f1_75",
)


def read_run(path: Path) -> dict:
    scene = json.loads((path / "scene_metrics.json").read_text())
    performance = json.loads((path / "performance.json").read_text())
    diagnostics = scene.get("instance_partition_diagnostics", {}).get(
        "fragmentation_merge", {}
    )
    statistics = performance["map_statistics"]
    with (path / "timing_per_frame.csv").open() as source:
        timing_rows = list(csv.DictReader(source))

    def mean(column: str) -> float | None:
        if not timing_rows or column not in timing_rows[0]:
            return None
        return float(np.mean([float(row[column]) for row in timing_rows]))

    result = {key: scene["metrics"].get(key) for key in METRICS}
    result.update({
        "scene": scene["scene"],
        "seed": scene["seed"],
        "frames": performance["completed_frames"],
        "status": scene["status"],
        "num_pred_instances": scene["metrics"]["num_pred_instances"],
        "unlabeled": diagnostics.get("foreground_unlabeled_fraction"),
        "fragmentation": diagnostics.get("fragmentation_error"),
        "merge": diagnostics.get("merge_error"),
        "latency_mean_s": mean("latency_s"),
        "latency_p50_s": performance["latency_p50_s"],
        "latency_p95_s": performance["latency_p95_s"],
        "integration_s": mean("integration_s"),
        "structure_s": mean("structure_s"),
        "entity_fusion_s": mean("entity_fusion_s"),
        "raycast_s": mean("raycast_s"),
        "vlm_s": mean("vlm_s"),
        "births": statistics.get("track_first_births"),
        "committed_tracks": statistics.get("track_first_committed"),
        "tentative_tracks": statistics.get("track_first_tentative"),
        "retired_tracks": statistics.get("track_first_retired"),
        "persistent_support_points": statistics.get("track_first_support_points"),
        "partition_created": statistics.get("partition_created", 0),
        "partition_active": statistics.get("partition_children_active", 0),
        "partition_tentative": statistics.get("partition_children_tentative", 0),
        "partition_rolled_back": statistics.get("partition_children_rolled_back", 0),
        "partition_overrides": statistics.get("partition_overrides", 0),
        "occupied_gaussians": statistics.get("occupied_components"),
        "free_gaussians": statistics.get("free_components"),
        "objects": statistics.get("objects"),
        "vlm_queries": performance.get("vlm_queries"),
        "serialized_bytes": performance["serialization"]["total_serialized"],
        "peak_rss_bytes": performance["peak_rss_bytes"],
        "peak_vram_bytes": performance["peak_vram_bytes"],
        "run": str(path),
    })
    created = result["partition_created"] or 0
    result["partition_rollback_ratio"] = (
        result["partition_rolled_back"] / created if created else 0.0
    )
    return result


def save(fig, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def metric_progression(records: dict, output: Path) -> None:
    labels = list(records)
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for key, color in (("instance_miou", "#4C78A8"),
                       ("instance_ap50", "#F58518"),
                       ("instance_ap75", "#E45756")):
        axes[0].plot(x, [records[label][key] for label in labels], "o-",
                     label=key.replace("instance_", ""), color=color)
    axes[0].axhline(records["old causal"]["instance_ap50"], color="#F58518",
                    ls="--", alpha=.45, label="causal AP50 gate")
    for key, color in (("semantic_miou", "#54A24B"),
                       ("semantic_macc", "#B279A2"),
                       ("semantic_instance_ap50", "#FF9DA6")):
        axes[1].plot(x, [records[label][key] for label in labels], "o-",
                     label=key.replace("semantic_", "sem-"), color=color)
    for axis, title in zip(axes, ("Instance metrics", "Semantic metrics")):
        axis.set_xticks(x, labels, rotation=45, ha="right")
        axis.set_ylim(0, .65); axis.grid(alpha=.2); axis.set_title(title)
        axis.legend(fontsize=8)
    fig.suptitle("office0 / 50 selected frames / seed 0 — TrackFirst mechanism progression")
    save(fig, output, "01_metric_progression")


def error_tradeoff(records: dict, output: Path) -> None:
    labels = [label for label in records if label == "old causal" or label.startswith("D")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(labels)); width = .25
    for offset, key, color in ((-width, "fragmentation", "#E45756"),
                               (0, "merge", "#4C78A8"),
                               (width, "unlabeled", "#9D755D")):
        axes[0].bar(x + offset, [records[label][key] for label in labels], width,
                    label=key, color=color)
    axes[0].set_xticks(x, labels); axes[0].set_ylim(0, .5)
    axes[0].set_title("Identity error trade-off"); axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=.2)
    for label in labels:
        axes[1].scatter(records[label]["merge"], records[label]["fragmentation"],
                        s=65, label=label)
        axes[1].annotate(label, (records[label]["merge"], records[label]["fragmentation"]),
                         xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[1].set(xlabel="merge error (lower is better)",
                ylabel="fragmentation error (lower is better)",
                title="TrackFirst moves along a split/merge frontier")
    axes[1].grid(alpha=.2)
    fig.suptitle("The AP50 regression is fragmentation, not unlabeled geometry")
    save(fig, output, "02_error_tradeoff")


def timing_and_lifecycle(records: dict, output: Path) -> None:
    labels = ["old causal", "D3", "D4", "D5", "D6", "D7", "E7"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    bottoms = np.zeros(len(labels))
    for key, color in (("structure_s", "#4C78A8"), ("entity_fusion_s", "#72B7B2"),
                       ("raycast_s", "#F58518"), ("vlm_s", "#54A24B")):
        values = np.array([records[label][key] for label in labels])
        axes[0].bar(labels, values, bottom=bottoms, label=key, color=color)
        bottoms += values
    axes[0].plot(labels, [records[label]["latency_mean_s"] for label in labels],
                 "ko--", label="total latency")
    axes[0].tick_params(axis="x", rotation=45); axes[0].set_ylabel("seconds/frame")
    axes[0].set_title("Measured timing (components overlap inside integration)")
    axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=.2)
    lifecycle_labels = ["D3", "D4", "D5", "D6", "D7"]
    for key, color in (("births", "#E45756"), ("committed_tracks", "#54A24B"),
                       ("retired_tracks", "#B279A2")):
        axes[1].plot(lifecycle_labels, [records[label][key] for label in lifecycle_labels],
                     "o-", label=key, color=color)
    axes[1].set_title("Track lifecycle"); axes[1].set_ylabel("count")
    axes[1].grid(alpha=.2); axes[1].legend(fontsize=8)
    fig.suptitle("Robust history reduces churn after D4, but not enough to recover AP50")
    save(fig, output, "03_timing_and_lifecycle")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    missing = [str(path) for path in RUNS.values() if not (path / "scene_metrics.json").is_file()]
    if missing:
        raise FileNotFoundError("missing controlled runs: " + ", ".join(missing))
    records = {label: read_run(path) for label, path in RUNS.items()}
    context = {
        label: read_run(path) for label, path in CONTEXT_200.items()
        if (path / "scene_metrics.json").is_file()
    }
    payload = {
        "schema_version": 1,
        "scope": "office0, 50 selected frames, seed 0 development gate",
        "controlled_50_frame_runs": records,
        "context_only_200_frame_runs": context,
        "gate": {
            "D7_ap50_minimum": .359,
            "D7_fragmentation_maximum": .135,
            "D7_unlabeled_maximum": .468,
            "E7_max_ap50_drop": .02,
            "E7_partition_rollback_ratio_below": .30,
        },
        "gate_outcome": {
            "D7_ap50": records["D7"]["instance_ap50"] >= .359,
            "D7_fragmentation": records["D7"]["fragmentation"] <= .135,
            "D7_unlabeled": records["D7"]["unlabeled"] <= .468,
            "E7_ap50_delta": records["E7"]["instance_ap50"] - records["D7"]["instance_ap50"] >= -.02,
            "E7_rollback_ratio": records["E7"]["partition_rollback_ratio"] < .30,
            "advance_to_room0": False,
        },
    }
    (args.output_dir / "scene_wise.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    metric_progression(records, args.output_dir)
    error_tradeoff(records, args.output_dir)
    timing_and_lifecycle(records, args.output_dir)


if __name__ == "__main__":
    main()
