#!/usr/bin/env python3
"""Build a self-contained report for the GMMap-structure/CropFormer study."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.aggregate import (  # noqa: E402
    aggregate_scene_metrics,
    paired_scene_comparison,
)


CONDITIONS = ("ovi", "current", "structure")
DISPLAY = {
    "ovi": "OVI TSDF",
    "current": "GMMap + OVI depth",
    "structure": "GMMap structure + CropFormer",
}
COLORS = {"ovi": "#4C78A8", "current": "#F58518", "structure": "#2CA02C"}
INSTANCE_METRICS = ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75")
SEMANTIC_METRICS = ("semantic_miou", "semantic_macc", "semantic_instance_ap50")


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def save(figure, output, stem):
    figure.savefig(output / (stem + ".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output / (stem + ".pdf"), bbox_inches="tight")
    plt.close(figure)


def metric_record(root):
    supplemental = root / "scene_metrics.supplemental.json"
    return read_json(supplemental if supplemental.exists() else root / "scene_metrics.json")


def collect(config):
    data = {}
    records = {condition: [] for condition in CONDITIONS}
    missing = []
    for scene, spec in config["scenes"].items():
        data[scene] = {"split": spec["split"]}
        for condition in CONDITIONS:
            root = Path(spec[condition])
            required = (root / "scene_metrics.json", root / "performance.json")
            absent = [str(path) for path in required if not path.exists()]
            if absent:
                missing.extend(absent)
                continue
            record = metric_record(root)
            data[scene][condition] = {
                "root": root,
                "metrics": record,
                "performance": read_json(root / "performance.json"),
            }
            records[condition].append(record)
    if missing:
        raise FileNotFoundError("missing completed run artifacts:\n" + "\n".join(missing))
    return data, records


def colorize_labels(values):
    labels = np.asarray(values, dtype=np.uint64)
    hashed = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    rgb = np.stack(
        ((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), axis=-1
    ).astype(np.uint8)
    rgb[labels == 0] = np.array([20, 20, 20], dtype=np.uint8)
    return rgb


def load_label(path):
    return colorize_labels(np.asarray(Image.open(path)))


def route_figure(output):
    figure, axis = plt.subplots(figsize=(14.5, 3.8))
    axis.set_xlim(0, 14.5)
    axis.set_ylim(0, 4)
    axis.axis("off")
    boxes = (
        (0.2, "RGB-D + GT pose", "frozen input", "#D8E7F5"),
        (2.7, "CropFormer", "category-free 2D entities", "#D8E7F5"),
        (5.2, "GMMap geometry", "occupied/free + graph regions", "#DDF2D8"),
        (8.0, "boundary fusion", "locked, purity-gated union", "#DDF2D8"),
        (10.8, "object table", "many Gaussians / object\none SigLIP vector", "#F7E6C4"),
        (13.2, "OVI head", "view + SigLIP\neval unchanged", "#D8E7F5"),
    )
    widths = (2.0, 2.0, 2.2, 2.2, 2.0, 1.15)
    for (x, title, subtitle, color), width in zip(boxes, widths):
        axis.add_patch(FancyBboxPatch((x, 1.25), width, 1.45, boxstyle="round,pad=0.05", fc=color, ec="#444"))
        axis.text(x + width / 2, 2.1, title, ha="center", va="center", weight="bold", fontsize=10)
        axis.text(x + width / 2, 1.65, subtitle, ha="center", va="center", fontsize=8)
    for index in range(len(boxes) - 1):
        start = boxes[index][0] + widths[index]
        end = boxes[index + 1][0]
        axis.add_patch(FancyArrowPatch((start + 0.05, 1.98), (end - 0.05, 1.98), arrowstyle="-|>", mutation_scale=13, color="#555"))
    axis.text(7.25, 3.45, "New route: GMMap replaces OVI depth segmentation, not OVI final instance IDs", ha="center", weight="bold", fontsize=13)
    axis.text(7.25, 0.55, "Free Gaussians carry no labels • component ID is not object ID • TSDF is common-surface export only", ha="center", fontsize=9)
    save(figure, output, "01_technical_route")


def metric_definition_figure(output):
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for axis in axes:
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 7)
        axis.set_aspect("equal")
        axis.axis("off")
    axes[0].add_patch(plt.Rectangle((1.2, 1.2), 7.2, 4.6, fc="#EEEEEE", ec="#333", lw=1.5))
    for center, width, height, angle in ((3.0, 3.1, 1.4, 20), (5.1, 3.4, 1.5, -8), (7.0, 2.5, 1.2, 15)):
        axes[0].add_patch(Ellipse((center, 3.5), width, height, angle=angle, fc="#58A65C", ec="#176B25", alpha=0.62))
    axes[0].text(4.8, 6.35, "many ellipsoids, same object ID", ha="center", weight="bold")
    axes[0].text(4.8, 0.45, "decoded as one union mask\n(no fragmentation penalty)", ha="center", fontsize=9)
    axes[1].add_patch(plt.Rectangle((1.2, 1.2), 7.2, 4.6, fc="#EEEEEE", ec="#333", lw=1.5))
    axes[1].add_patch(Ellipse((3.4, 3.5), 3.5, 2.0, fc="#4C78A8", alpha=0.72))
    axes[1].add_patch(Ellipse((6.5, 3.5), 3.5, 2.0, fc="#E45756", alpha=0.72))
    axes[1].text(4.8, 6.35, "same GT object, two predicted IDs", ha="center", weight="bold")
    axes[1].text(4.8, 0.45, "instance mIoU keeps the best fragment;\nsemantic IoU can still be correct", ha="center", fontsize=9)
    entries = (
        (5.8, "OVI AP25/50/75*", "mean precision at one threshold\n(released alias; not PR area)"),
        (3.5, "one-to-one P/R/F1", "maximum-cardinality matching\n(no duplicate GT matches)"),
        (1.2, "semantic IoU", "per-class vertex labels;\ninstance identity is ignored"),
    )
    for y, title, subtitle in entries:
        axes[2].text(0.6, y, title, weight="bold", va="top")
        axes[2].text(0.6, y - 0.55, subtitle, va="top", fontsize=9)
    axes[2].set_title("What the reported metrics measure", weight="bold")
    save(figure, output, "08_metric_definitions")


def development_ablation(config, output):
    root = Path(config["development_ablation_root"])
    methods = (
        ("ovi_tsdf", "OVI"),
        ("gmmap_common", "old GMMap"),
        ("gmmap_struct_crop", "structure/crop"),
        ("gmmap_struct_intersection", "intersection"),
        ("gmmap_struct_union", "locked union"),
        ("gmmap_struct_adaptive", "adaptive split"),
    )
    metrics = []
    for method, display in methods:
        path = root / method / "office0" / "seed-0" / "scene_metrics.json"
        record = read_json(path)
        metrics.append((display, record["metrics"]))
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    names = [item[0] for item in metrics]
    x = np.arange(len(names))
    for offset, metric in enumerate(("instance_miou", "instance_ap50")):
        axes[0].bar(x + (offset - 0.5) * 0.38, [item[1][metric] for item in metrics], 0.38, label=metric)
    axes[0].set_xticks(x, names, rotation=24, ha="right")
    axes[0].set_ylim(0, 0.45)
    axes[0].legend()
    axes[0].set_title("office0 development: fusion policy")
    for index, (_, values) in enumerate(metrics):
        diagnostics = read_json(root / methods[index][0] / "office0" / "seed-0" / "scene_metrics.json").get("instance_partition_diagnostics", {}).get("fragmentation_merge", {})
        fragmentation = diagnostics.get("fragmentation_error", np.nan)
        merge = diagnostics.get("merge_error", np.nan)
        unlabeled = diagnostics.get("foreground_unlabeled_fraction", np.nan)
        axes[1].scatter(
            fragmentation,
            merge,
            s=55 + 550 * unlabeled,
            label=names[index],
        )
        axes[1].annotate("U={:.2f}".format(unlabeled), (fragmentation, merge), xytext=(4, 4), textcoords="offset points", fontsize=6)
    axes[1].set_xlabel("fragmentation error")
    axes[1].set_ylabel("merge error")
    axes[1].set_title("partition errors (bubble/annotation = unlabeled)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.22)
    save(figure, output, "02_development_fusion_ablation")


def scene_metrics_figure(output, scenes, data, metrics, stem):
    figure, axes = plt.subplots(1, len(metrics), figsize=(4.0 * len(metrics), 4.5), squeeze=False)
    x = np.arange(len(scenes))
    width = 0.82 / len(CONDITIONS)
    for column, metric in enumerate(metrics):
        axis = axes[0, column]
        for index, condition in enumerate(CONDITIONS):
            values = [data[scene][condition]["metrics"]["metrics"].get(metric, np.nan) for scene in scenes]
            axis.bar(x + (index - 1) * width, values, width, color=COLORS[condition], label=DISPLAY[condition])
        axis.set_xticks(x, scenes, rotation=28, ha="right")
        axis.set_title(metric.replace("semantic_instance", "sem-inst").replace("instance_", "inst-").replace("semantic_", "sem-"))
        axis.grid(axis="y", alpha=0.22)
        axis.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8)
    save(figure, output, stem)


def system_figure(output, scenes, data):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    x = np.arange(len(scenes))
    for index, condition in enumerate(CONDITIONS):
        performance = [data[scene][condition]["performance"] for scene in scenes]
        map_mb = [item["serialization"]["total_serialized"] / 1.0e6 for item in performance]
        latency = [item["latency_p50_s"] for item in performance]
        vram = [item["peak_vram_bytes"] / 1.0e9 for item in performance]
        axes[0].plot(x, map_mb, marker="o", label=DISPLAY[condition], color=COLORS[condition])
        axes[1].plot(x, latency, marker="o", label=DISPLAY[condition], color=COLORS[condition])
        axes[2].plot(x, vram, marker="o", label=DISPLAY[condition], color=COLORS[condition])
    for axis, title, ylabel in zip(
        axes,
        ("serialized backend (common surface excluded)", "frame latency P50", "peak VRAM"),
        ("MB (log)", "seconds", "GB"),
    ):
        axis.set_xticks(x, scenes, rotation=28, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.22)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    save(figure, output, "05_memory_latency")


def structure_diagnostics(output, scenes, data):
    values = {key: [] for key in ("structure_regions", "fusion_output_entities", "fusion_union_expanded_crops")}
    timing = {
        key: []
        for key in (
            "geometry_association_s",
            "structure_s",
            "entity_fusion_s",
            "raycast_s",
            "vlm_s",
        )
    }
    for scene in scenes:
        root = data[scene]["structure"]["root"]
        with (root / "memory_per_frame.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for key in values:
            values[key].append(float(np.mean([float(row[key]) for row in rows])))
        with (root / "timing_per_frame.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        structure = np.asarray([float(row["structure_s"]) for row in rows])
        fusion = np.asarray([float(row["entity_fusion_s"]) for row in rows])
        integration = np.asarray([float(row["integration_s"]) for row in rows])
        timing["geometry_association_s"].append(
            float(np.mean(np.maximum(0.0, integration - structure - fusion)))
        )
        for key in ("structure_s", "entity_fusion_s", "raycast_s", "vlm_s"):
            timing[key].append(float(np.mean([float(row[key]) for row in rows])))
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x = np.arange(len(scenes))
    width = 0.25
    for index, (key, series) in enumerate(values.items()):
        axes[0].bar(x + (index - 1) * width, series, width, label=key.replace("fusion_", ""))
    bottom = np.zeros(len(scenes))
    for key, series in timing.items():
        axes[1].bar(x, series, bottom=bottom, label=key.replace("_s", ""))
        bottom += np.asarray(series)
    for axis in axes:
        axis.set_xticks(x, scenes, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.22)
        axis.legend(fontsize=7)
    axes[0].set_title("per-frame structural/fusion counts")
    axes[0].set_ylabel("mean count")
    axes[1].set_title("per-frame compute breakdown")
    axes[1].set_ylabel("seconds")
    save(figure, output, "06_structure_runtime_diagnostics")


def partition_diagnostics_figure(output, scenes, data):
    keys = (
        "foreground_unlabeled_fraction",
        "fragmentation_error",
        "merge_error",
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    x = np.arange(len(scenes))
    width = 0.82 / len(CONDITIONS)
    for column, key in enumerate(keys):
        for index, condition in enumerate(CONDITIONS):
            values = []
            for scene in scenes:
                diagnostics = data[scene][condition]["metrics"]["instance_partition_diagnostics"]["fragmentation_merge"]
                values.append(diagnostics[key])
            axes[column].bar(x + (index - 1) * width, values, width, color=COLORS[condition], label=DISPLAY[condition])
        axes[column].set_xticks(x, scenes, rotation=28, ha="right")
        axes[column].set_title(key.replace("foreground_", ""))
        axes[column].grid(axis="y", alpha=0.22)
        axes[column].set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    save(figure, output, "10_partition_diagnostics")


def paired_delta_figure(output, paired):
    metrics = INSTANCE_METRICS + SEMANTIC_METRICS
    figure, axes = plt.subplots(2, 1, figsize=(12.5, 7.3), sharex=True)
    for axis, comparison in zip(
        axes,
        ("structure_minus_current", "structure_minus_ovi"),
    ):
        means, lower, upper = [], [], []
        for metric in metrics:
            item = paired[comparison][metric]["candidate_minus_baseline"]
            means.append(item["mean"])
            lower.append(item["mean"] - item["scene_bootstrap_95_ci"][0])
            upper.append(item["scene_bootstrap_95_ci"][1] - item["mean"])
        x = np.arange(len(metrics))
        colors = ["#2CA02C" if value >= 0 else "#D62728" for value in means]
        axis.bar(x, means, color=colors, alpha=0.82)
        axis.errorbar(x, means, yerr=np.asarray([lower, upper]), fmt="none", ecolor="#222", capsize=3)
        axis.axhline(0.0, color="#333", linewidth=0.8)
        axis.set_ylabel("paired delta")
        axis.set_title(comparison.replace("_", " "))
        axis.grid(axis="y", alpha=0.22)
    axes[-1].set_xticks(
        np.arange(len(metrics)),
        [metric.replace("semantic_instance", "sem-inst").replace("instance_", "inst-").replace("semantic_", "sem-") for metric in metrics],
        rotation=24,
        ha="right",
    )
    save(figure, output, "11_paired_scene_deltas")


def frame_panels(output, scenes, data):
    for scene in scenes:
        root = data[scene]["structure"]["root"]
        candidates = sorted(int(path.stem) for path in (root / "gmmap_structure").glob("*.png"))
        selected = [candidates[index] for index in np.linspace(0, len(candidates) - 1, 4, dtype=int)]
        figure, axes = plt.subplots(5, len(selected), figsize=(4.0 * len(selected), 12.5))
        for column, frame in enumerate(selected):
            images = (
                np.asarray(Image.open(Path("/data/Replica") / scene / "results" / ("frame{:06d}.jpg".format(frame)))),
                load_label(Path("/data/ovi_cache/cropformer/replica") / scene / ("frame{:06d}.png".format(frame))),
                load_label(Path("/data/ovi_cache/depth_segments/replica") / scene / ("{:05d}_mask.png".format(frame))),
                load_label(root / "gmmap_structure" / ("{:06d}.png".format(frame))),
                load_label(root / "fused_entities" / ("{:06d}.png".format(frame))),
            )
            for row, image in enumerate(images):
                axes[row, column].imshow(image)
                axes[row, column].set_axis_off()
            axes[0, column].set_title("frame {}".format(frame))
        for row, name in enumerate(("RGB", "CropFormer", "OVI depth regions\n(not consumed)", "GMMap graph regions", "purity-gated union")):
            axes[row, 0].text(-0.03, 0.5, name, transform=axes[row, 0].transAxes, ha="right", va="center", rotation=90, weight="bold")
        figure.suptitle("{}: OVI depth segmentation versus online GMMap structure".format(scene), weight="bold")
        save(figure, output, "{}_07_frame_fusion".format(scene))


def write_outputs(output, config, scenes, data, aggregates, paired):
    (output / "aggregate.json").write_text(json.dumps(aggregates, indent=2) + "\n")
    (output / "paired_differences.json").write_text(
        json.dumps(paired, indent=2) + "\n"
    )
    rows = []
    for scene in scenes:
        for condition in CONDITIONS:
            row = {"scene": scene, "split": data[scene]["split"], "condition": condition}
            row.update(data[scene][condition]["metrics"]["metrics"])
            rows.append(row)
    keys = sorted({key for row in rows for key in row})
    with (output / "metrics_per_scene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (output / "metrics_per_scene.json").write_text(json.dumps(rows, indent=2) + "\n")
    mean = lambda condition, metric: aggregates[condition]["aggregate"][metric]["macro_mean"]
    delta = lambda comparison, metric: paired[comparison][metric]["candidate_minus_baseline"]
    lines = [
        "# GMMap structural entity fusion: five-scene diagnostic",
        "",
        config["protocol_label"] + ". This is a 200-frame, seed-0 architecture diagnostic, not the final 8-scene × 3-seed paper table.",
        "",
        "## Technical route",
        "",
        "The proposed branch does **not** use OVI final instance IDs and does **not** consume OVI depth-segmentation masks. Raw depth is integrated into occupied/free GMMap Gaussians first; an adaptive occupied-Gaussian adjacency graph is projected into the current view and fused with frozen CropFormer masks. Sparse instance evidence is then associated to any number of occupied Gaussians. The object table retains OVI view coverage and one aggregated SigLIP vector per object. Free Gaussians are label-free.",
        "",
        "![route](01_technical_route.png)",
        "",
        "## Scene-macro snapshot",
        "",
        "| condition | inst mIoU | AP25* | AP50* | AP75* | sem mIoU | sem-inst AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(DISPLAY[condition], mean(condition, "instance_miou"), mean(condition, "instance_ap25"), mean(condition, "instance_ap50"), mean(condition, "instance_ap75"), mean(condition, "semantic_miou"), mean(condition, "semantic_instance_ap50")))
    ap25_delta = delta("structure_minus_current", "instance_ap25")
    ap50_delta = delta("structure_minus_current", "instance_ap50")
    miou_delta = delta("structure_minus_current", "instance_miou")
    sem_inst_delta = delta("structure_minus_current", "semantic_instance_ap50")
    lines += [
        "",
        "`AP25*/50*/75*` are the released OVI operating-point precision aliases, not COCO PR-area AP. Supplemental `one_to_one_precision/recall/F1` uses maximum-cardinality bipartite matching. Multiple ellipsoids with one object ID form one union mask and are not fragments. Semantic IoU is evaluated per semantic label and therefore does not penalize two instance IDs that both predict the correct class.",
        "",
        "Against the old online GMMap, the locked structural route changes AP25 by {:+.3f} (95% CI [{:+.3f}, {:+.3f}]), AP50 by {:+.3f} ([{:+.3f}, {:+.3f}]), semantic-instance AP50 by {:+.3f} ([{:+.3f}, {:+.3f}]), and instance mIoU by {:+.3f} ([{:+.3f}, {:+.3f}]). It therefore repairs coarse instance retrieval robustly, while the mIoU interval still crosses zero because office1/room1 over-merge boundaries.".format(
            ap25_delta["mean"], *ap25_delta["scene_bootstrap_95_ci"],
            ap50_delta["mean"], *ap50_delta["scene_bootstrap_95_ci"],
            sem_inst_delta["mean"], *sem_inst_delta["scene_bootstrap_95_ci"],
            miou_delta["mean"], *miou_delta["scene_bootstrap_95_ci"],
        ),
        "",
        "## Figures",
        "",
        "- [Development fusion ablation](02_development_fusion_ablation.png)",
        "- [Instance metrics by scene](03_instance_metrics_by_scene.png)",
        "- [Semantic metrics by scene](04_semantic_metrics_by_scene.png)",
        "- [Memory and latency](05_memory_latency.png)",
        "- [Structure/runtime diagnostics](06_structure_runtime_diagnostics.png)",
        "- [Instance/AP/semantic metric definitions](08_metric_definitions.png)",
        "- [Strict one-to-one instance metrics](09_one_to_one_metrics.png)",
        "- [Unlabeled/fragment/merge diagnostics](10_partition_diagnostics.png)",
        "- [Paired scene deltas with bootstrap CI](11_paired_scene_deltas.png)",
        "",
        "Each scene also has a `*_07_frame_fusion` panel. Per-scene `qualitative/` folders contain matched instance surfaces, Gaussian scale/anisotropy plots, and the requested 1σ/2σ/3σ ellipsoid row. Raw tables and strict scene bootstrap 95% confidence intervals are in `aggregate.json`.",
        "",
        "## Scope",
        "",
        "This is the common-surface condition: TSDF is retained only to export the identical evaluation mesh and its labels are not read by GMMap association. A full-GMMap surface remains a separately named condition.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
    source_paths = (
        ROOT / "src/gmmapro/backends/gmmap_instance.py",
        ROOT / "src/gmmapro/segmentation/gmmap_structure.py",
        ROOT / "src/gmmapro/evaluation/instance_partition.py",
        ROOT / "third_party/OVI-MAP/scripts/backend_runtime.py",
        ROOT / "third_party/OVI-MAP/scripts/panoptic_mapping_.py",
        ROOT / "third_party/OVI-MAP/scripts/utils/common_scannet_nyu.py",
    )
    manifest = {
        "schema_version": 1,
        "protocol_label": config["protocol_label"],
        "runs": {
            scene: {condition: str(data[scene][condition]["root"]) for condition in CONDITIONS}
            for scene in scenes
        },
        "mapping_source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/benchmark/gmmap_structure_five_scene.json"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data, records = collect(config)
    scenes = list(config["scenes"])
    aggregates = {
        condition: aggregate_scene_metrics(records[condition], scenes, expected_seeds=[0], bootstrap_samples=10000)
        for condition in CONDITIONS
    }
    paired = {
        comparison: {
            metric: paired_scene_comparison(
                aggregates["structure"],
                aggregates[baseline],
                metric,
                bootstrap_samples=10000,
            )
            for metric in INSTANCE_METRICS + SEMANTIC_METRICS
        }
        for comparison, baseline in (
            ("structure_minus_current", "current"),
            ("structure_minus_ovi", "ovi"),
        )
    }
    route_figure(output)
    metric_definition_figure(output)
    development_ablation(config, output)
    scene_metrics_figure(output, scenes, data, INSTANCE_METRICS, "03_instance_metrics_by_scene")
    scene_metrics_figure(output, scenes, data, SEMANTIC_METRICS, "04_semantic_metrics_by_scene")
    scene_metrics_figure(
        output,
        scenes,
        data,
        ("one_to_one_f1_25", "one_to_one_f1_50", "one_to_one_f1_75"),
        "09_one_to_one_metrics",
    )
    system_figure(output, scenes, data)
    structure_diagnostics(output, scenes, data)
    partition_diagnostics_figure(output, scenes, data)
    paired_delta_figure(output, paired)
    frame_panels(output, scenes, data)
    write_outputs(output, config, scenes, data, aggregates, paired)


if __name__ == "__main__":
    main()
