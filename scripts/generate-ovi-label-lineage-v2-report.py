#!/usr/bin/env python3
"""Generate the four-scene OVI-superpoint-lineage -> GMMap report."""

from __future__ import annotations

import argparse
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
SCENES = ("office0", "office1", "office2", "room0")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
CONDITIONS = (
    "OVI", "OVI-label GMM-2048 oracle", "OVI superpoint-lineage → GMMap",
)
COLORS = {
    "OVI": "#4C78A8",
    "OVI-label GMM-2048 oracle": "#B279A2",
    "OVI superpoint-lineage → GMMap": "#E45756",
}
OVI_RUNS = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
LINEAGE_RUNS = {
    scene: Path(
        f"/runs/ovi-label-lineage-v2-four-scene200/gmmap_ovi_lineage/{scene}/seed-0"
    ) for scene in SCENES
}
DEVELOPMENT_RUNS = {
    "v2 dynamic lineage": LINEAGE_RUNS["office0"],
    "v3 all tentative modes": Path(
        "/runs/ovi-label-lineage-local-modes-v3-office0-200/"
        "gmmap_ovi_lineage/office0/seed-0"
    ),
    "v4 persistent competing modes": Path(
        "/runs/ovi-label-lineage-conservative-modes-v4-office0-200/"
        "gmmap_ovi_lineage/office0/seed-0"
    ),
}
OLD_ORACLE = Path("/runs/gmm-compression-oracle/decision-v1/metrics_per_scene.json")
NEW_ORACLE_FILES = {
    "office1": Path(
        "/runs/gmm-compression-oracle/ovi-label-2048-office1-v2/metrics_per_scene.json"
    ),
    "room0": Path(
        "/runs/gmm-compression-oracle/ovi-label-2048-room0-v2/metrics_per_scene.json"
    ),
}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnostics(data, run):
    if "instance_partition_diagnostics" not in data:
        supplemental = run / "scene_metrics.supplemental.json"
        if supplemental.is_file():
            data = dict(data)
            data["instance_partition_diagnostics"] = read(supplemental)[
                "instance_partition_diagnostics"
            ]
    values = data["instance_partition_diagnostics"]["fragmentation_merge"]
    return {
        "unlabeled": values["foreground_unlabeled_fraction"],
        "fragmentation": values["fragmentation_error"],
        "merge": values["merge_error"],
    }


def online_row(condition, scene, run):
    data = read(run / "scene_metrics.json")
    return {
        "condition": condition, "scene": scene, "seed": 0,
        "status": data.get("status"), "run_dir": str(run),
        "metrics": {key: data["metrics"].get(key) for key in METRICS},
        "diagnostics": diagnostics(data, run),
        "semantic_per_class": data.get("semantic_per_class", {}),
        "performance": read(run / "performance.json"),
    }


def oracle_records():
    records = read(OLD_ORACLE)["records"]
    for scene, path in NEW_ORACLE_FILES.items():
        if path.is_file():
            records.extend(read(path)["records"])
    selected = {}
    for item in records:
        if (
            item.get("method") == "ovi_label_oracle"
            and item.get("scene") in SCENES
            and item.get("component_budget_requested") == 2048
            and item.get("status") == "success"
        ):
            selected[item["scene"]] = item
    missing = sorted(set(SCENES) - set(selected))
    if missing:
        raise RuntimeError("missing OVI-label GMM oracle scenes: {}".format(missing))
    return [{
        "condition": "OVI-label GMM-2048 oracle",
        "scene": scene, "seed": 0, "status": item["status"],
        "run_dir": item["outputs"]["model"],
        "metrics": {key: item["metrics"].get(key) for key in METRICS},
        "diagnostics": {
            "unlabeled": item["diagnostics"]["foreground_unlabeled_fraction"],
            "fragmentation": item["diagnostics"]["fragmentation_error"],
            "merge": item["diagnostics"]["merge_error"],
        },
        "representation_fidelity": item["representation_fidelity"],
        "serialization": item["serialization"],
    } for scene, item in sorted(selected.items())]


def summary(values, seed):
    values = np.asarray(values, np.float64)
    samples = np.random.default_rng(seed).choice(
        values, size=(10000, len(values)), replace=True
    ).mean(1)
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
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(len(metrics), 1, figsize=(12, 2.6 * len(metrics)))
    axes = np.atleast_1d(axes); x = np.arange(len(SCENES)); width = .25
    for axis, metric in zip(axes, metrics):
        for index, condition in enumerate(CONDITIONS):
            values = [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES]
            bars = axis.bar(
                x + (index - 1) * width, values, width,
                color=COLORS[condition], label=condition,
            )
            axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_xticks(x, SCENES); axis.set_ylabel(metric)
        axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.75, axis.get_ylim()[1] * 1.16))
    axes[0].legend(ncol=3, fontsize=8)
    figure.suptitle(title, weight="bold")
    save(figure, output, stem)


def error_plot(rows, output):
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(SCENES)); width = .25
    for axis, metric in zip(axes, ("unlabeled", "fragmentation", "merge")):
        for index, condition in enumerate(CONDITIONS):
            values = [lookup[(condition, scene)]["diagnostics"][metric] for scene in SCENES]
            axis.bar(x + (index - 1) * width, values, width,
                     color=COLORS[condition], label=condition)
        axis.set_xticks(x, SCENES, rotation=20); axis.set_title(metric)
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Instance partition errors (lower is better)", weight="bold")
    save(figure, output, "03_partition_errors")


def lifecycle_plot(rows, output):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    stats = [row["performance"]["map_statistics"] for row in rows]
    x = np.arange(len(SCENES))
    for key, color in (
        ("external_evidence_labels", "#4C78A8"),
        ("external_evidence_label_reassignments", "#E45756"),
        ("ovi_association_split_conflicts", "#F2CF5B"),
    ):
        axes[0].plot(x, [value.get(key, 0) for value in stats], "o-",
                     label=key, color=color)
    axes[0].set_xticks(x, SCENES, rotation=20); axes[0].legend(fontsize=8)
    axes[0].set_title("OVI identity lifecycle")
    gmmap = [row["performance"]["serialization"]["total_serialized"] / 2**20
             for row in rows]
    shadow = [row["performance"]["serialization"]["ovi_association_shadow"]["total_serialized"] / 2**20
              for row in rows]
    axes[1].bar(x - .18, gmmap, .36, label="GMMap + object table")
    axes[1].bar(x + .18, shadow, .36, label="OVI shadow control")
    axes[1].set_xticks(x, SCENES, rotation=20); axes[1].set_ylabel("serialized MiB")
    axes[1].legend(fontsize=8); axes[1].set_title("Representation vs shadow-system bytes")
    for axis in axes: axis.grid(axis="y", alpha=.2)
    save(figure, output, "04_lineage_and_memory")


def timing_plot(rows, output):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(SCENES)); width = .34
    p50 = [row["performance"]["latency_p50_s"] for row in rows]
    p95 = [row["performance"]["latency_p95_s"] for row in rows]
    axes[0].bar(x - width / 2, p50, width, label="P50")
    axes[0].bar(x + width / 2, p95, width, label="P95")
    axes[0].set_xticks(x, SCENES, rotation=20)
    axes[0].set_ylabel("seconds / selected frame")
    axes[0].set_title("Online mapping latency")
    axes[0].legend()
    active = [
        row["performance"]["map_statistics"].get("responsibility_active", 0)
        for row in rows
    ]
    tentative = [
        row["performance"]["map_statistics"].get("responsibility_tentative", 0)
        for row in rows
    ]
    axes[1].bar(x, active, label="active")
    axes[1].bar(x, tentative, bottom=active, label="tentative")
    axes[1].set_xticks(x, SCENES, rotation=20)
    axes[1].set_ylabel("component-local fields")
    axes[1].set_title("Responsibility-field state")
    axes[1].legend()
    for axis in axes: axis.grid(axis="y", alpha=.2)
    save(figure, output, "05_timing_and_local_modes")


def architecture(output):
    figure, axis = plt.subplots(figsize=(15, 5)); axis.set_xlim(0, 15); axis.set_ylim(0, 5); axis.axis("off")
    boxes = (
        (.2, "RGB-D + pose\nCropFormer"), (2.7, "official OVI depth\nsegments"),
        (5.2, "OVI superpoint tracking\nlabel → object map"),
        (7.7, "stable label evidence\ntop-K=8"),
        (10.2, "occupied/free GMMap\nresponsibility decode"),
        (12.7, "OVI coverage + SigLIP\nofficial evaluator"),
    )
    for x, label in boxes:
        axis.add_patch(FancyBboxPatch((x, 2), 2, 1.2, boxstyle="round,pad=.08",
                                     fc="#E8F1F8", ec="#444"))
        axis.text(x + 1, 2.6, label, ha="center", va="center", fontsize=8.5)
    for left, right in zip(boxes[:-1], boxes[1:]):
        axis.add_patch(FancyArrowPatch((left[0] + 2, 2.6), (right[0], 2.6),
                                      arrowstyle="->", mutation_scale=13))
    axis.text(7.5, 4.3, "Reversible OVI superpoint lineage with GMMap-only spatial support",
              ha="center", fontsize=15, weight="bold")
    axis.text(5.3, .7, "identity mapping only; LabelVoxel raycast never enters prediction",
              ha="center", bbox=dict(boxstyle="round", fc="#FFF2CC"))
    axis.text(11.5, .7, "free Gaussian: geometry only; SigLIP: one vector per object",
              ha="center", bbox=dict(boxstyle="round", fc="#E2F0D9"))
    save(figure, output, "00_technical_route")


def development_gate(output):
    if not all((run / "scene_metrics.json").is_file()
               for run in DEVELOPMENT_RUNS.values()):
        return
    records = []
    for condition, run in DEVELOPMENT_RUNS.items():
        scene_metrics = read(run / "scene_metrics.json")
        performance = read(run / "performance.json")
        records.append({
            "condition": condition,
            "run": str(run),
            "metrics": {key: scene_metrics["metrics"].get(key) for key in METRICS},
            "diagnostics": diagnostics(scene_metrics, run),
            "latency_p50_s": performance["latency_p50_s"],
            "latency_p95_s": performance["latency_p95_s"],
            "responsibility": {
                key: value for key, value in performance["map_statistics"].items()
                if key.startswith("responsibility_")
            },
        })
    (output / "development_gates.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n"
    )
    metrics = (
        "instance_miou", "instance_ap25", "instance_ap50",
        "semantic_miou", "semantic_macc",
    )
    figure, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    x = np.arange(len(metrics)); width = .25
    colors = ("#4C78A8", "#F58518", "#54A24B")
    for index, (record, color) in enumerate(zip(records, colors)):
        values = [record["metrics"][metric] for metric in metrics]
        bars = axes[0].bar(x + (index - 1) * width, values, width,
                           label=record["condition"], color=color)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8, rotation=90, padding=2)
    axes[0].set_xticks(
        x, ("inst mIoU", "AP25", "AP50", "sem mIoU", "sem mAcc"),
        rotation=15,
    )
    axes[0].set_ylim(0, .7)
    axes[0].set_title("office0 200-frame development gate")
    axes[0].legend(fontsize=8)
    errors = ("unlabeled", "fragmentation", "merge")
    x = np.arange(len(errors))
    for index, (record, color) in enumerate(zip(records, colors)):
        axes[1].bar(x + (index - 1) * width,
                    [record["diagnostics"][key] for key in errors], width,
                    label=record["condition"], color=color)
    axes[1].set_xticks(x, errors); axes[1].set_title("partition errors (lower is better)")
    for axis in axes: axis.grid(axis="y", alpha=.2)
    save(figure, output, "06_office0_development_gate")


def colorize(labels):
    labels = np.asarray(labels, np.uint64); value = labels * np.uint64(2654435761)
    rgb = np.stack(((value >> 16) & 255, (value >> 8) & 255, value & 255), -1)
    rgb[labels == 0] = 0
    return rgb.astype(np.uint8)


def qualitative(scene, output):
    frames = (500, 1000, 1500)
    figure, axes = plt.subplots(3, 3, figsize=(12, 10))
    for column, frame in enumerate(frames):
        axes[0, column].imshow(Image.open(f"/data/Replica/{scene}/results/frame{frame:06d}.jpg"))
        axes[0, column].set_title(f"frame {frame}")
        axes[1, column].imshow(colorize(np.load(OVI_RUNS[scene] / "predictions" / f"{frame:06d}.npy")))
        axes[2, column].imshow(colorize(np.load(LINEAGE_RUNS[scene] / "predictions" / f"{frame:06d}.npy")))
        for axis in axes[:, column]: axis.set_xticks([]); axis.set_yticks([])
    axes[0, 0].set_ylabel("RGB"); axes[1, 0].set_ylabel("OVI")
    axes[2, 0].set_ylabel("lineage → GMMap")
    figure.suptitle(f"{scene}: same online identity, different spatial support", weight="bold")
    save(figure, output / "qualitative", f"{scene}_comparison")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir
    failures = []
    for condition, runs in (("OVI", OVI_RUNS), ("lineage", LINEAGE_RUNS)):
        for scene, run in runs.items():
            if not (run / "scene_metrics.json").is_file():
                failures.append({"condition": condition, "scene": scene, "run": str(run)})
    if failures:
        raise FileNotFoundError(json.dumps(failures, indent=2))
    rows = [online_row("OVI", scene, run) for scene, run in OVI_RUNS.items()]
    rows += [online_row("OVI superpoint-lineage → GMMap", scene, run)
             for scene, run in LINEAGE_RUNS.items()]
    rows += oracle_records()
    order = {value: index for index, value in enumerate(CONDITIONS)}
    rows.sort(key=lambda row: (row["scene"], order[row["condition"]]))
    output.mkdir(parents=True, exist_ok=True)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    aggregate = {"protocol": {
        "scenes": list(SCENES), "seed": 0, "frames": "0:2000:10",
        "bootstrap_resamples": 10000,
        "status": "four-scene seed-0 architecture diagnostic; not final 8-scene x 3-seed main table",
    }, "failures": failures}
    for condition in CONDITIONS:
        aggregate[condition] = {
            metric: summary(
                [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES],
                100 + len(metric) + order[condition],
            ) for metric in METRICS
        }
    for baseline in CONDITIONS[:2]:
        aggregate[f"paired_lineage_minus_{baseline.replace(' ', '_')}"] = {
            metric: summary([
                lookup[(CONDITIONS[2], scene)]["metrics"][metric]
                - lookup[(baseline, scene)]["metrics"][metric]
                for scene in SCENES
            ], 300 + len(metric)) for metric in METRICS
        }
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {"schema_version": 1, "integration_commit": "2b077f8",
                "ovi_dev_commit": "b1f661e", "runs": {}, "failures": failures}
    for condition, runs in (("OVI", OVI_RUNS), ("lineage", LINEAGE_RUNS)):
        for scene, run in runs.items():
            manifest["runs"][f"{condition}:{scene}"] = {
                "run": str(run),
                "metrics_sha256": digest(run / "scene_metrics.json"),
                "resolved_config_sha256": digest(run / "config.resolved.yaml"),
            }
    for scene, path in NEW_ORACLE_FILES.items():
        manifest["runs"][f"oracle:{scene}"] = {
            "metrics": str(path), "metrics_sha256": digest(path),
        }
    manifest["runs"]["oracle:office0,office2"] = {
        "metrics": str(OLD_ORACLE), "metrics_sha256": digest(OLD_ORACLE),
    }
    for condition, run in DEVELOPMENT_RUNS.items():
        manifest["runs"][f"development:{condition}"] = {
            "run": str(run),
            "metrics_sha256": digest(run / "scene_metrics.json"),
            "resolved_config_sha256": digest(run / "config.resolved.yaml"),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    architecture(output)
    development_gate(output)
    grouped(rows, output, METRICS[:4], "01_instance_metrics", "Four-scene category-agnostic instance metrics")
    grouped(rows, output, METRICS[4:], "02_semantic_metrics", "Four-scene semantic and semantic-instance metrics")
    error_plot(rows, output)
    lineage_rows = [lookup[(CONDITIONS[2], scene)] for scene in SCENES]
    lifecycle_plot(lineage_rows, output)
    timing_plot(lineage_rows, output)
    for scene in SCENES: qualitative(scene, output)
    helper = runpy.run_path(
        str(ROOT / "scripts/generate-responsibility-ot-v10-four-scene-report.py"),
        run_name="ellipsoid_helpers",
    )
    ellipsoids = {scene: helper["ellipsoid_rows"](
        scene, LINEAGE_RUNS[scene], output,
        condition_title="OVI superpoint-lineage → GMMap",
    ) for scene in SCENES}
    (output / "ellipsoid_summary.json").write_text(
        json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
