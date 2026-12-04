#!/usr/bin/env python3
"""Generate a self-contained structure/track-graph progress report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageChops
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gmmapro.evaluation.aggregate import (  # noqa: E402
    aggregate_scene_metrics,
    paired_scene_comparison,
)
from gmmapro.evaluation.instance_partition import (  # noqa: E402
    instance_partition_diagnostics,
)


CONDITIONS = ("ovi", "structure", "global_graph", "online_graph")
DISPLAY = {
    "ovi": "OVI-TSDF",
    "structure": "GMMap structure",
    "global_graph": "GMMap + global graph†",
    "online_graph": "GMMap + causal graph",
}
COLORS = {
    "ovi": "#4C78A8",
    "structure": "#F58518",
    "global_graph": "#B279A2",
    "online_graph": "#2CA02C",
}
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap50",
)
SHORT = {
    "instance_miou": "Inst. mIoU",
    "instance_ap25": "Inst. AP25*",
    "instance_ap50": "Inst. AP50*",
    "instance_ap75": "Inst. AP75*",
    "semantic_miou": "Sem. mIoU",
    "semantic_macc": "Sem. mAcc",
    "semantic_instance_ap50": "Sem-inst AP50",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def save(fig, output, stem):
    fig.savefig(output / (stem + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output / (stem + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def prediction(root):
    for path in (
        root / "postprocessed" / "instance_map_gt.ply",
        root / "predictions" / "instance_map_gt.ply",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("missing instance prediction under {}".format(root))


def ply_labels(path):
    return np.asarray(PlyData.read(str(path))["vertex"]["label"], dtype=np.uint32)


def collect(config):
    data = {}
    records = {condition: [] for condition in CONDITIONS}
    for scene, spec in config["scenes"].items():
        data[scene] = {"split": spec["split"]}
        for condition in CONDITIONS:
            root = Path(spec[condition])
            metrics_path = root / "scene_metrics.json"
            if not metrics_path.is_file():
                raise FileNotFoundError(metrics_path)
            payload = read_json(metrics_path)
            if payload.get("status") != "success":
                raise RuntimeError("{} {} is not successful".format(scene, condition))
            pred_path = prediction(root)
            if "instance_partition_diagnostics" not in payload:
                # Early OVI baseline records predate the supplemental partition
                # audit.  Compute it read-only from the already aligned official
                # evaluation surfaces; never mutate the baseline result file.
                gt_labels = ply_labels(payload["inputs"]["gt_instance"])
                predicted_labels = ply_labels(pred_path)
                if len(gt_labels) != len(predicted_labels):
                    raise ValueError("{} {} evaluation vertices differ".format(scene, condition))
                payload["instance_partition_diagnostics"] = (
                    instance_partition_diagnostics(gt_labels, predicted_labels)
                )
            data[scene][condition] = {
                "root": root,
                "payload": payload,
                "metrics": payload["metrics"],
                "prediction": pred_path,
            }
            records[condition].append(
                {"scene": scene, "seed": 0, "status": "success", "metrics": payload["metrics"]}
            )
    return data, records


def route_plot(output):
    fig, ax = plt.subplots(figsize=(16, 5.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    stages = (
        (0.2, "Frozen input", "RGB-D + GT pose\nCropFormer masks"),
        (2.8, "GMMap structure", "occupied/free GMM\ngeometry-only regions"),
        (5.4, "Boundary fusion", "purity-gated union\nsplittable instance anchors"),
        (8.0, "Continuous association", "Mahalanobis + occupancy\ntop-K sparse evidence"),
        (10.6, "Causal object graph", "positive ≥5 frames\ncannot-link + 3D gate"),
        (13.2, "OVI semantic head", "view coverage + SigLIP\nofficial evaluation"),
    )
    for index, (x, title, body) in enumerate(stages):
        ax.add_patch(FancyBboxPatch(
            (x, 1.45), 2.15, 2.25, boxstyle="round,pad=0.10",
            fc="#E5F3E5" if index in (1, 2, 3, 4) else "#E7EFF8", ec="#34495E",
        ))
        ax.text(x + 1.075, 3.2, title, ha="center", weight="bold", fontsize=10.2)
        ax.text(x + 1.075, 2.35, body, ha="center", va="center", fontsize=9.2)
        if index + 1 < len(stages):
            ax.add_patch(FancyArrowPatch(
                (x + 2.18, 2.55), (stages[index + 1][0] - 0.05, 2.55),
                arrowstyle="-|>", mutation_scale=13,
            ))
    ax.text(8, 4.75, "GMMap-first route: stabilize category-free objects before evidence contaminates large Gaussians", ha="center", weight="bold", fontsize=15)
    ax.text(8, 0.65, "Free Gaussians: no labels  •  SigLIP: object-level only  •  common-surface TSDF: geometry export only", ha="center", color="#8B1A1A", weight="bold")
    save(fig, output, "01_updated_technical_route")


def metric_plots(output, scenes, data):
    for metrics, stem, title in (
        (METRICS[:4], "02_instance_metrics", "Instance metrics (200 frames, seed 0)"),
        (METRICS[4:], "03_semantic_metrics", "OVI semantic head under different object partitions"),
    ):
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.7), squeeze=False)
        x = np.arange(len(scenes))
        width = 0.82 / len(CONDITIONS)
        for axis, metric in zip(axes.flat, metrics):
            for index, condition in enumerate(CONDITIONS):
                values = [data[s][condition]["metrics"][metric] for s in scenes]
                axis.bar(x + (index - 1.5) * width, values, width, color=COLORS[condition], label=DISPLAY[condition])
            axis.set_xticks(x, scenes, rotation=24, ha="right")
            axis.set_title(SHORT[metric])
            axis.grid(axis="y", alpha=0.22)
            axis.set_ylim(bottom=0)
        axes.flat[0].legend(fontsize=7.2)
        fig.suptitle(title, weight="bold")
        save(fig, output, stem)


def delta_plot(output, scenes, data):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(scenes))
    for axis, baseline in zip(axes, ("structure", "ovi")):
        for index, metric in enumerate(("instance_ap50", "instance_ap75", "semantic_miou")):
            values = [
                data[s]["online_graph"]["metrics"][metric] - data[s][baseline]["metrics"][metric]
                for s in scenes
            ]
            axis.plot(x, values, marker="o", label=SHORT[metric])
        axis.axhline(0, color="black", lw=0.8)
        axis.set_xticks(x, scenes, rotation=22, ha="right")
        axis.set_ylabel("causal graph minus {}".format(DISPLAY[baseline]))
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    fig.suptitle("Causal improvement and remaining high-IoU gap", weight="bold")
    save(fig, output, "04_causal_deltas")


def partition_plot(output, scenes, data):
    keys = ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    x = np.arange(len(scenes))
    width = 0.82 / len(CONDITIONS)
    for axis, key in zip(axes, keys):
        for index, condition in enumerate(CONDITIONS):
            values = [
                data[s][condition]["payload"]["instance_partition_diagnostics"]["fragmentation_merge"][key]
                for s in scenes
            ]
            axis.bar(x + (index - 1.5) * width, values, width, color=COLORS[condition], label=DISPLAY[condition])
        axis.set_xticks(x, scenes, rotation=22, ha="right")
        axis.set_title(key.replace("foreground_", "").replace("_fraction", ""))
        axis.grid(axis="y", alpha=0.22)
    axes[0].legend(fontsize=7)
    fig.suptitle("Why AP50 can improve while AP75 remains limited", weight="bold")
    save(fig, output, "05_partition_diagnostics")


def graph_plot(output, scenes, data):
    global_stats = [read_json(data[s]["global_graph"]["root"] / "summary.json")["statistics"] for s in scenes]
    online_stats = [read_json(data[s]["online_graph"]["root"] / "performance.json")["map_statistics"] for s in scenes]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(scenes))
    axes[0].bar(x - .18, [v["accepted_edges"] for v in global_stats], .36, label="global†")
    axes[0].bar(x + .18, [v["online_track_accepted_merges"] for v in online_stats], .36, label="causal")
    axes[0].set_ylabel("accepted track merges")
    axes[1].bar(x, [v["cannot_link_pairs"] for v in online_stats], color=COLORS["online_graph"])
    axes[1].set_ylabel("persistent cannot-link pairs")
    axes[2].bar(x - .18, [v["strong_many_to_one_reuses"] for v in online_stats], .36, label="reuse")
    axes[2].bar(x + .18, [v["boundary_reuse_rejections"] for v in online_stats], .36, label="rejected")
    axes[2].set_ylabel("same-frame reuse events")
    for axis in axes:
        axis.set_xticks(x, scenes, rotation=22, ha="right")
        axis.grid(axis="y", alpha=.22)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, fontsize=8)
    fig.suptitle("Object-graph and boundary-conditioned association audit", weight="bold")
    save(fig, output, "06_graph_association_audit")


def performance_outputs(output, scenes, data):
    rows = []
    stages = ("integration_s", "structure_s", "entity_fusion_s", "raycast_s", "vlm_s")
    for scene in scenes:
        root = data[scene]["online_graph"]["root"]
        performance = read_json(root / "performance.json")
        with (root / "timing_per_frame.csv").open() as stream:
            timing = list(csv.DictReader(stream))
        serialized = performance["serialization"]
        gmmap_bytes = int(serialized["total_serialized"])
        tsdf_bytes = int(serialized["common_surface_tsdf_control"]["total_serialized"])
        row = {
            "scene": scene,
            "fps": float(performance["end_to_end_fps"]),
            "latency_p50_s": float(performance["latency_p50_s"]),
            "latency_p95_s": float(performance["latency_p95_s"]),
            "peak_rss_bytes": int(performance["peak_rss_bytes"]),
            "peak_vram_bytes": int(performance["peak_vram_bytes"]),
            "gmmap_serialized_bytes": gmmap_bytes,
            "tsdf_control_serialized_bytes": tsdf_bytes,
            "serialized_compression_ratio": tsdf_bytes / max(gmmap_bytes, 1),
            "gaussian_components": int(performance["map_statistics"]["occupied_components"] + performance["map_statistics"]["free_components"]),
            "vlm_queries": int(performance["vlm_queries"]),
        }
        for stage in stages:
            row[stage + "_p50"] = float(np.median([float(item[stage]) for item in timing]))
        rows.append(row)
    (output / "performance_per_scene.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (output / "performance_per_scene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    x = np.arange(len(scenes))
    axes[0].bar(x - .18, [r["latency_p50_s"] for r in rows], .36, label="P50")
    axes[0].bar(x + .18, [r["latency_p95_s"] for r in rows], .36, label="P95")
    axes[0].set_ylabel("seconds / frame")
    axes[0].legend()
    axes[1].bar(x - .18, [r["gmmap_serialized_bytes"] / 2**20 for r in rows], .36, label="GMMap object map")
    axes[1].bar(x + .18, [r["tsdf_control_serialized_bytes"] / 2**20 for r in rows], .36, label="common-surface TSDF")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("serialized MiB (log scale)")
    axes[1].legend(fontsize=8)
    axes[2].bar(x - .27, [r["integration_s_p50"] for r in rows], .27, label="integration total")
    axes[2].bar(x, [r["structure_s_p50"] for r in rows], .27, label="GMMap structure subset")
    axes[2].bar(x + .27, [r["raycast_s_p50"] for r in rows], .27, label="raycast")
    axes[2].set_ylabel("P50 seconds (nested timers)")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.set_xticks(x, scenes, rotation=22, ha="right")
        axis.grid(axis="y", alpha=.22)
    fig.suptitle("Memory advantage is already large; current speed bottleneck is integration/structure", weight="bold")
    save(fig, output, "07_performance_memory")
    return rows


def ellipsoid_gallery(output, scenes, previous):
    fig, axes = plt.subplots(1, len(scenes), figsize=(4.2 * len(scenes), 4.3), squeeze=False)
    for axis, scene in zip(axes.flat, scenes):
        path = previous / "scenes" / scene / "qualitative" / "05_gaussian_ellipses_topdown.png"
        if not path.is_file():
            axis.text(.5, .5, "missing", ha="center")
        else:
            source = Image.open(path).convert("RGB")
            background = Image.new("RGB", source.size, "white")
            bounds = ImageChops.difference(source, background).getbbox()
            axis.imshow(source.crop(bounds) if bounds else source)
        axis.set_title(scene)
        axis.axis("off")
    fig.suptitle("Adaptive occupied/free Gaussian ellipsoids (top-down)", weight="bold")
    save(fig, output, "08_ellipsoid_gallery")


def write_algorithm_hashes(output):
    paths = (
        ROOT / "src/gmmapro/contracts.py",
        ROOT / "src/gmmapro/backends/gmmap_instance.py",
        ROOT / "src/gmmapro/segmentation/gmmap_structure.py",
        ROOT / "src/gmmapro/tracking/observation_graph.py",
        ROOT / "scripts/run-replica-benchmark.py",
        ROOT / "third_party/OVI-MAP/scripts/backend_runtime.py",
        ROOT / "third_party/OVI-MAP/scripts/panoptic_mapping_.py",
    )
    records = []
    for path in paths:
        records.append({
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    (output / "algorithm_source_sha256.json").write_text(json.dumps(records, indent=2) + "\n")


def label_colors(labels):
    labels = np.asarray(labels, dtype=np.uint64)
    value = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    colors = np.stack(((value >> 16) & 255, (value >> 8) & 255, value & 255), axis=-1).astype(np.float32) / 255
    colors[labels == 0] = .84
    return colors


def surface(path, maximum=70000):
    vertex = PlyData.read(str(path))["vertex"].data
    ids = np.arange(len(vertex)) if len(vertex) <= maximum else np.linspace(0, len(vertex) - 1, maximum, dtype=np.int64)
    points = np.column_stack((vertex["x"][ids], vertex["y"][ids], vertex["z"][ids]))
    labels = np.asarray(vertex["label"][ids], dtype=np.uint32)
    return points, labels


def scene_surfaces(output, scene, data):
    paths = [("GT", Path("/data/ovi_cache/gt/replica") / scene / "gt_instance_mesh.ply")]
    paths += [(DISPLAY[c], data[scene][c]["prediction"]) for c in CONDITIONS]
    fig, axes = plt.subplots(2, len(paths), figsize=(3.4 * len(paths), 7.0))
    for column, (title, path) in enumerate(paths):
        points, labels = surface(path)
        color = label_colors(labels)
        axes[0, column].scatter(points[:, 0], points[:, 2], c=color, s=.08, rasterized=True)
        axes[1, column].scatter(points[:, 0], points[:, 1], c=color, s=.08, rasterized=True)
        axes[0, column].set_title(title, fontsize=9)
        for axis in axes[:, column]:
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("{}: identical evaluation vertices".format(scene), weight="bold")
    save(fig, output, "{}_07_instance_surfaces".format(scene))


def colorize_mask(mask):
    return np.asarray(np.clip(label_colors(mask) * 255, 0, 255), np.uint8)


def changed_frames(output, scene, data, previous):
    base = data[scene]["structure"]["root"]
    online = data[scene]["online_graph"]["root"]
    candidates = []
    for path in sorted((base / "predictions").glob("*.npy")):
        other = online / "predictions" / path.name
        if not other.is_file():
            continue
        before, after = np.load(path), np.load(other)
        candidates.append((int(np.count_nonzero(before != after)), int(path.stem), before, after))
    selected = sorted(candidates, reverse=True)[:3]
    fig, axes = plt.subplots(7, len(selected), figsize=(5 * len(selected), 15), squeeze=False)
    ellipsoid_path = (
        previous / "scenes" / scene / "qualitative"
        / "05_gaussian_ellipses_topdown.png"
    )
    ellipsoid = (
        np.asarray(Image.open(ellipsoid_path).convert("RGB"))
        if ellipsoid_path.is_file()
        else np.full((64, 64, 3), 245, dtype=np.uint8)
    )
    for column, (changed, frame, before, after) in enumerate(selected):
        rgb = np.asarray(Image.open(Path("/data/Replica") / scene / "results" / "frame{:06d}.jpg".format(frame)).convert("RGB"))
        crop = np.asarray(Image.open(Path("/data/ovi_cache/cropformer/replica") / scene / "frame{:06d}.png".format(frame)))
        structure = np.asarray(Image.open(base / "gmmap_structure" / "{:06d}.png".format(frame)))
        fused = np.asarray(Image.open(base / "fused_entities" / "{:06d}.png".format(frame)))
        images = (
            rgb, colorize_mask(crop), colorize_mask(structure),
            colorize_mask(fused), colorize_mask(before), colorize_mask(after),
            ellipsoid,
        )
        for row, image in enumerate(images):
            axes[row, column].imshow(image)
            axes[row, column].axis("off")
        axes[0, column].set_title("frame {}\n{:,.0f} label pixels changed".format(frame, changed))
    for row, name in enumerate((
        "RGB", "CropFormer", "GMMap regions", "fused entities",
        "structure IDs", "causal graph IDs", "GMMap ellipsoids (scene top-down)",
    )):
        axes[row, 0].text(-.03, .5, name, transform=axes[row, 0].transAxes, ha="right", va="center", rotation=90, weight="bold")
    fig.suptitle("{}: most changed online views".format(scene), weight="bold")
    save(fig, output, "{}_08_changed_frames".format(scene))


def write_outputs(output, config, scenes, data, aggregates, paired):
    rows = []
    for scene in scenes:
        for condition in CONDITIONS:
            row = {"scene": scene, "split": data[scene]["split"], "condition": condition, "seed": 0}
            row.update(data[scene][condition]["metrics"])
            rows.append(row)
    (output / "metrics_per_scene.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (output / "metrics_per_scene.csv").open("w", newline="") as stream:
        fields = ["scene", "split", "condition", "seed"] + sorted(set().union(*(row.keys() for row in rows)) - {"scene", "split", "condition", "seed"})
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "aggregate.json").write_text(json.dumps(aggregates, indent=2) + "\n")
    (output / "paired_differences.json").write_text(json.dumps(paired, indent=2) + "\n")
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
    mean = lambda condition, metric: aggregates[condition]["aggregate"][metric]["macro_mean"]
    lines = [
        "# GMMap object-graph progress report", "",
        "All displayed main runs use 200 frames and seed 0. `global graph†` reads the complete saved sequence and is an architecture diagnostic; `causal graph` only uses frames observed so far. K=5 was selected on the office0 20-frame development subset; all other settings stayed frozen.", "",
        "| condition | mIoU | AP25* | AP50* | AP75* | sem mIoU | sem-inst AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
            DISPLAY[condition], mean(condition, "instance_miou"), mean(condition, "instance_ap25"),
            mean(condition, "instance_ap50"), mean(condition, "instance_ap75"),
            mean(condition, "semantic_miou"), mean(condition, "semantic_instance_ap50")))
    lines += ["", "`AP25*/50*/75*` are the released OVI single-threshold mean-precision aliases, not COCO PR-area AP.", "", "## Figures", ""]
    for stem in ("01_updated_technical_route", "02_instance_metrics", "03_semantic_metrics", "04_causal_deltas", "05_partition_diagnostics", "06_graph_association_audit", "07_performance_memory", "08_ellipsoid_gallery"):
        lines += ["![{}]({}.png)".format(stem, stem), ""]
    lines += ["## Scene panels", ""]
    for scene in scenes:
        lines += ["### {}".format(scene), "", "![surface]({}_07_instance_surfaces.png)".format(scene), "", "![frames]({}_08_changed_frames.png)".format(scene), ""]
    lines += ["## Scope", "", "The causal condition is common-surface: TSDF supplies only the frozen evaluation geometry. Full-GMMap surface export and 8 Replica × seeds 0/1/2 remain required before a paper-level final claim. Raw predictions, configs, manifests, timing, memory and association audit files remain in the referenced run roots."]
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/benchmark/gmmap_object_graph_five_scene.json"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenes = list(config["scenes"])
    data, records = collect(config)
    aggregates = {
        condition: aggregate_scene_metrics(records[condition], scenes, expected_seeds=[0], bootstrap_samples=10000)
        for condition in CONDITIONS
    }
    paired = {
        baseline: {
            metric: paired_scene_comparison(aggregates["online_graph"], aggregates[baseline], metric, bootstrap_samples=10000)
            for metric in METRICS
        }
        for baseline in ("structure", "ovi")
    }
    write_outputs(output, config, scenes, data, aggregates, paired)
    route_plot(output)
    metric_plots(output, scenes, data)
    delta_plot(output, scenes, data)
    partition_plot(output, scenes, data)
    graph_plot(output, scenes, data)
    performance_outputs(output, scenes, data)
    ellipsoid_gallery(output, scenes, Path(config["previous_report"]))
    write_algorithm_hashes(output)
    for scene in scenes:
        scene_surfaces(output, scene, data)
        changed_frames(output, scene, data, Path(config["previous_report"]))
    previous = Path(config["previous_report"])
    if previous.is_dir():
        shutil.copytree(previous, output / "previous_structure_report", dirs_exist_ok=True)
    print("report written to {}".format(output))


if __name__ == "__main__":
    main()
