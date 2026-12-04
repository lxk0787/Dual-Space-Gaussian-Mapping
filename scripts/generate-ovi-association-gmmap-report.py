#!/usr/bin/env python3
"""Build the two-scene OVI-online-association -> GMMap report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCENES = ("office0", "office2")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
RUNS = {
    "OVI": {scene: Path(
        f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0"
    ) for scene in SCENES},
    "old causal GMMap": {scene: Path(
        f"/runs/gmmap-online-track-full200-locked-v1/gmmap_struct_union/{scene}/seed-0"
    ) for scene in SCENES},
    "v10 TrackFirst": {
        scene: Path(
            f"/runs/responsibility-ot-v10-four-scene200-a/gmmap_struct_union/{scene}/seed-0"
        ) for scene in SCENES
    },
    "OVI online → GMMap": {
        "office0": Path(
            "/runs/ovi-association-gmmap-v2-full200-office0/gmmap_ovi_assoc/office0/seed-0"
        ),
        "office2": Path(
            "/runs/ovi-association-gmmap-v2-full200-office2/gmmap_ovi_assoc/office2/seed-0"
        ),
    },
}
ORACLE = Path("/runs/gmm-compression-oracle/decision-v1/metrics_per_scene.json")
COLORS = {
    "OVI": "#4C78A8", "OVI-label GMM oracle": "#B279A2",
    "old causal GMMap": "#F58518", "v10 TrackFirst": "#54A24B",
    "OVI online → GMMap": "#E45756",
}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row(condition, scene, run):
    data = read(run / "scene_metrics.json")
    if "instance_partition_diagnostics" not in data:
        supplemental = run / "scene_metrics.supplemental.json"
        if supplemental.is_file():
            supplemental_data = read(supplemental)
            data["instance_partition_diagnostics"] = supplemental_data[
                "instance_partition_diagnostics"
            ]
    diagnostic = data["instance_partition_diagnostics"]["fragmentation_merge"]
    return {
        "condition": condition, "scene": scene, "seed": 0,
        "run_dir": str(run), "status": data.get("status"),
        "metrics": {key: data["metrics"].get(key) for key in METRICS},
        "diagnostics": {
            "unlabeled": diagnostic.get("foreground_unlabeled_fraction"),
            "fragmentation": diagnostic.get("fragmentation_error"),
            "merge": diagnostic.get("merge_error"),
        },
        "semantic_per_class": data.get("semantic_per_class", {}),
        "performance": read(run / "performance.json"),
    }


def oracle_rows():
    records = read(ORACLE)["records"]
    selected = [item for item in records
                if item.get("method") == "ovi_label_oracle"
                and item.get("scene") in SCENES
                and item.get("component_budget_requested") == 2048]
    if len(selected) != len(SCENES):
        raise RuntimeError("missing OVI-label GMM-2048 oracle rows")
    return [{
        "condition": "OVI-label GMM oracle", "scene": item["scene"],
        "seed": 0, "run_dir": item["outputs"]["model"],
        "status": item["status"],
        "metrics": {key: item["metrics"].get(key) for key in METRICS},
        "diagnostics": {
            "unlabeled": item["diagnostics"].get("foreground_unlabeled_fraction"),
            "fragmentation": item["diagnostics"].get("fragmentation_error"),
            "merge": item["diagnostics"].get("merge_error"),
        },
        "representation_fidelity": item["representation_fidelity"],
        "serialization": item["serialization"],
    } for item in selected]


def summary(values, seed):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "n_scenes": len(values),
    }


def save(figure, output, stem):
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def grouped(rows, output, metrics, stem, title):
    lookup = {(item["condition"], item["scene"]): item for item in rows}
    conditions = tuple(COLORS)
    figure, axes = plt.subplots(len(metrics), 1, figsize=(12, 2.7 * len(metrics)))
    axes = np.atleast_1d(axes); x = np.arange(len(SCENES)); width = .82 / len(conditions)
    for axis, metric in zip(axes, metrics):
        for index, condition in enumerate(conditions):
            values = [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES]
            bars = axis.bar(x + (index - 2) * width, values, width,
                            color=COLORS[condition], label=condition)
            axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_xticks(x, SCENES); axis.set_ylabel(metric); axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.75, axis.get_ylim()[1] * 1.15))
    axes[0].legend(ncol=3, fontsize=8); figure.suptitle(title, weight="bold")
    save(figure, output, stem)


def diagnostics(rows, output):
    lookup = {(item["condition"], item["scene"]): item for item in rows}
    conditions = tuple(COLORS)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    x = np.arange(len(SCENES)); width = .82 / len(conditions)
    for axis, metric in zip(axes, ("unlabeled", "fragmentation", "merge")):
        for index, condition in enumerate(conditions):
            values = [lookup[(condition, scene)]["diagnostics"].get(metric, np.nan)
                      for scene in SCENES]
            axis.bar(x + (index - 2) * width, values, width,
                     color=COLORS[condition], label=condition)
        axis.set_xticks(x, SCENES); axis.set_title(metric); axis.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=1, fontsize=8); figure.suptitle(
        "Representation errors on the identical evaluation surface (lower is better)",
        weight="bold")
    save(figure, output, "03_partition_diagnostics")


def architecture(output):
    figure, axis = plt.subplots(figsize=(15, 5)); axis.set_xlim(0, 15); axis.set_ylim(0, 5); axis.axis("off")
    boxes = (
        (.2, "RGB-D + GT pose\nCropFormer"),
        (2.7, "Official OVI depth\nsegments"),
        (5.2, "OVI LabelVoxel overlap\n+ global instance fusion"),
        (7.7, "forced canonical IDs\n(no TrackFirst / OT)"),
        (10.2, "GMMap occupied/free\n+ sparse responsibility"),
        (12.7, "OVI coverage + SigLIP\nGMMap-only decode"),
    )
    for x, label in boxes:
        axis.add_patch(FancyBboxPatch((x, 2), 2.0, 1.2,
                                     boxstyle="round,pad=.08", fc="#E8F1F8", ec="#444"))
        axis.text(x + 1, 2.6, label, ha="center", va="center", fontsize=8.5)
    for left, right in zip(boxes[:-1], boxes[1:]):
        axis.add_patch(FancyArrowPatch((left[0] + 2, 2.6), (right[0], 2.6),
                                      arrowstyle="->", mutation_scale=13))
    axis.text(5.9, .7, "shadow OVI labels determine online identity only; their raycast never enters output",
              ha="center", bbox=dict(boxstyle="round", fc="#FFF2CC"))
    axis.text(11.7, .7, "free Gaussians carry no ID/semantic; SigLIP remains one vector per object",
              ha="center", bbox=dict(boxstyle="round", fc="#E2F0D9"))
    axis.text(7.5, 4.35, "Controlled online association / representation ablation",
              ha="center", fontsize=15, weight="bold")
    save(figure, output, "00_technical_route")


def colorize(labels):
    labels = np.asarray(labels, np.uint64); value = labels * np.uint64(2654435761)
    rgb = np.stack(((value >> 16) & 255, (value >> 8) & 255, value & 255), -1)
    rgb[labels == 0] = 0
    return rgb.astype(np.uint8)


def qualitative(scene, output):
    frames = (500, 1000, 1500)
    conditions = ("OVI", "old causal GMMap", "v10 TrackFirst", "OVI online → GMMap")
    figure, axes = plt.subplots(1 + len(conditions), len(frames), figsize=(13, 12))
    for column, frame in enumerate(frames):
        axes[0, column].imshow(Image.open(
            f"/data/Replica/{scene}/results/frame{frame:06d}.jpg"))
        axes[0, column].set_title(f"frame {frame}")
        for row_index, condition in enumerate(conditions, 1):
            labels = np.load(RUNS[condition][scene] / "predictions" / f"{frame:06d}.npy")
            axes[row_index, column].imshow(colorize(labels))
            if column == 0: axes[row_index, column].set_ylabel(condition)
        for axis in axes[:, column]: axis.set_xticks([]); axis.set_yticks([])
    axes[0, 0].set_ylabel("RGB")
    figure.suptitle(f"{scene}: identity association versus GMMap surface decode", weight="bold")
    save(figure, output / "qualitative", f"{scene}_instance_comparison")


def timing_plot(rows, output):
    labels = []
    values = []
    for item in rows:
        performance = item["performance"]
        stats = performance["map_statistics"]
        labels.append(item["scene"])
        values.append([
            stats.get("runtime_ovi_association_shadow_us", 0) / 1e6,
            stats.get("timing_native_depth_us", 0) / 1e6,
            stats.get("runtime_backend_evidence_us", 0) / 1e6,
            performance.get("latency_p50_s", 0),
        ])
    values = np.asarray(values)
    figure, axis = plt.subplots(figsize=(10, 4.8)); x = np.arange(len(labels)); width = .18
    names = ("OVI shadow", "GMMap depth", "GMMap evidence", "total P50")
    for index, name in enumerate(names):
        bars = axis.bar(x + (index - 1.5) * width, values[:, index], width, label=name)
        axis.bar_label(bars, fmt="%.2f", fontsize=8)
    axis.set_xticks(x, labels); axis.set_ylabel("seconds/frame"); axis.legend(); axis.grid(axis="y", alpha=.2)
    axis.set_title("Online timing breakdown (final-frame stage counters + run P50)", weight="bold")
    save(figure, output, "04_timing")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir
    missing = [{"condition": condition, "scene": scene, "run": str(run)}
               for condition, runs in RUNS.items() for scene, run in runs.items()
               if not (run / "scene_metrics.json").is_file()]
    if missing: raise FileNotFoundError(json.dumps(missing, indent=2))
    rows = [row(condition, scene, run) for condition, runs in RUNS.items()
            for scene, run in runs.items()] + oracle_rows()
    order = tuple(COLORS); rows.sort(key=lambda item: (item["scene"], order.index(item["condition"])))
    output.mkdir(parents=True, exist_ok=True)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {(item["condition"], item["scene"]): item for item in rows}
    aggregate = {"protocol": {"scenes": list(SCENES), "seed": 0,
        "frames": "0:2000:10", "selected_frames": 200,
        "status": "two-scene seed-0 representation diagnostic; not final main table"},
        "failures": missing}
    for condition in order:
        aggregate[condition] = {
            metric: summary([lookup[(condition, scene)]["metrics"][metric]
                             for scene in SCENES], 100 + len(metric))
            for metric in METRICS
        }
    for baseline in order[:-1]:
        aggregate[f"paired_new_minus_{baseline.replace(' ', '_')}"] = {
            metric: summary([
                lookup[("OVI online → GMMap", scene)]["metrics"][metric]
                - lookup[(baseline, scene)]["metrics"][metric]
                for scene in SCENES], 200 + len(metric))
            for metric in METRICS
        }
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {"schema_version": 1, "integration_commit": "f3e69e9",
                "ovi_dev_commit": "a9b034b", "runs": {},
                "oracle": {"path": str(ORACLE), "sha256": digest(ORACLE)}}
    for condition, runs in RUNS.items():
        for scene, run in runs.items():
            manifest["runs"][f"{condition}:{scene}"] = {
                "run": str(run),
                "scene_metrics_sha256": digest(run / "scene_metrics.json"),
                "resolved_config_sha256": digest(run / "config.resolved.yaml"),
            }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    grouped(rows, output, METRICS[:4], "01_instance_metrics", "Instance representation ablation, 200 selected frames")
    grouped(rows, output, METRICS[4:], "02_semantic_metrics", "Object-level OVI semantics under each instance partition")
    diagnostics(rows, output); architecture(output)
    new_rows = [lookup[("OVI online → GMMap", scene)] for scene in SCENES]
    timing_plot(new_rows, output)
    for scene in SCENES: qualitative(scene, output)
    helper = runpy.run_path(str(ROOT / "scripts/generate-responsibility-ot-v10-four-scene-report.py"), run_name="ellipsoid_helpers")
    ellipsoids = {scene: helper["ellipsoid_rows"](
        scene, RUNS["OVI online → GMMap"][scene], output,
        condition_title="OVI online → GMMap",
    ) for scene in SCENES}
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
