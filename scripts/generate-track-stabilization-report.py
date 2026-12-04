#!/usr/bin/env python3
"""Generate the locked five-scene GMMap track-stabilization report bundle."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.aggregate import (  # noqa: E402
    aggregate_scene_metrics,
    paired_scene_comparison,
)
from gmmapro.evaluation.gmm_compression import load_model  # noqa: E402


CONDITIONS = ("ovi", "current", "stable", "gmm")
DISPLAY = {
    "ovi": "OVI-TSDF",
    "current": "Online GMMap",
    "stable": "Stable tracks",
    "gmm": "Stable + GMM-2048",
}
COLORS = {
    "ovi": "#4C78A8",
    "current": "#F58518",
    "stable": "#54A24B",
    "gmm": "#B279A2",
}
INSTANCE_METRICS = (
    "instance_miou",
    "instance_ap25",
    "instance_ap50",
    "instance_ap75",
)
SEMANTIC_METRICS = (
    "semantic_miou",
    "semantic_macc",
    "semantic_instance_ap25",
    "semantic_instance_ap50",
    "semantic_instance_ap_all",
)
SHORT = {
    "instance_miou": "Inst. mIoU",
    "instance_ap25": "Inst. AP25*",
    "instance_ap50": "Inst. AP50*",
    "instance_ap75": "Inst. AP75*",
    "semantic_miou": "Sem. mIoU",
    "semantic_macc": "Sem. mAcc",
    "semantic_instance_ap25": "Sem-inst AP25",
    "semantic_instance_ap50": "Sem-inst AP50",
    "semantic_instance_ap_all": "Sem-inst APall",
}


def read_json(path: Path):
    return json.loads(path.read_text())


def metric_file(root: Path) -> Path:
    evaluation = root / "evaluation" / "scene_metrics.json"
    if evaluation.is_file():
        return evaluation
    return root / "scene_metrics.json"


def prediction_file(root: Path, semantic: bool = False) -> Path:
    name = "semantic_map_gt.ply" if semantic else "instance_map_gt.ply"
    for candidate in (root / "postprocessed" / name, root / "predictions" / name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("missing prediction {} under {}".format(name, root))


def label_colors(labels):
    labels = np.asarray(labels, dtype=np.uint64)
    values = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    color = np.stack(
        ((values >> 16) & 255, (values >> 8) & 255, values & 255), axis=-1
    ).astype(np.float32) / 255.0
    color[labels == 0] = 0.84
    return color


def load_surface(path: Path, maximum: int = 80000):
    vertex = PlyData.read(str(path))["vertex"].data
    count = len(vertex)
    indices = (
        np.arange(count)
        if count <= maximum
        else np.linspace(0, count - 1, maximum, dtype=np.int64)
    )
    points = np.column_stack((vertex["x"][indices], vertex["y"][indices], vertex["z"][indices]))
    labels = np.asarray(vertex["label"][indices], dtype=np.uint32)
    return points, labels


def save(figure, output: Path, stem: str):
    figure.savefig(output / (stem + ".png"), dpi=210, bbox_inches="tight")
    figure.savefig(output / (stem + ".pdf"), bbox_inches="tight")
    plt.close(figure)


def collect(config):
    scene_data = {}
    records = {condition: [] for condition in CONDITIONS}
    for scene, item in config["scenes"].items():
        scene_data[scene] = {"split": item["split"]}
        for condition in CONDITIONS:
            root = Path(item[condition])
            metrics_path = metric_file(root)
            payload = read_json(metrics_path)
            if payload.get("status") != "success":
                raise RuntimeError("{} {} did not succeed".format(scene, condition))
            entry = {
                "root": root,
                "metrics_path": metrics_path,
                "payload": payload,
                "metrics": payload["metrics"],
                "prediction": prediction_file(root),
            }
            scene_data[scene][condition] = entry
            records[condition].append(
                {"scene": scene, "seed": 0, "status": "success", "metrics": payload["metrics"]}
            )
    return scene_data, records


def write_tables(output, scenes, data, aggregates, paired):
    rows = []
    for scene in scenes:
        for condition in CONDITIONS:
            row = {"scene": scene, "split": data[scene]["split"], "seed": 0, "condition": condition}
            row.update(data[scene][condition]["metrics"])
            rows.append(row)
    fields = ["scene", "split", "seed", "condition"] + sorted(
        set().union(*(row.keys() for row in rows)) - {"scene", "split", "seed", "condition"}
    )
    with (output / "metrics_per_scene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "metrics_per_scene.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "aggregate.json").write_text(json.dumps(aggregates, indent=2) + "\n")
    (output / "paired_differences.json").write_text(json.dumps(paired, indent=2) + "\n")


def route_figure(output):
    figure, axis = plt.subplots(figsize=(15.5, 5.4))
    axis.set_xlim(0, 15.5)
    axis.set_ylim(0, 5.4)
    axis.axis("off")
    stages = [
        (0.2, "Frozen OVI inputs", "RGB-D + GT pose\nCropFormer masks\ndepth refinement"),
        (2.75, "Online GMMap", "occupied/free GMM\ncontinuous association\nsparse instance evidence"),
        (5.3, "Observation graph", "same-entity evidence\ncannot-link constraints\n3D AABB gate"),
        (7.85, "Stable objects", "category-agnostic IDs\nobject-level views\nSigLIP aggregation"),
        (10.4, "Instance-isolated GMM", "K=2048 adaptive support\nno cross-instance fusion\n3σ likelihood decode"),
        (12.95, "Official evaluation", "same common surface\nOVI kNN-to-GT\nall metrics + artifacts"),
    ]
    for index, (x, title, body) in enumerate(stages):
        box = FancyBboxPatch(
            (x, 1.55), 2.15, 2.45, boxstyle="round,pad=0.12",
            facecolor="#F4F6F8" if index not in (1, 2, 4) else "#E6F4EA",
            edgecolor="#34495E", linewidth=1.2,
        )
        axis.add_patch(box)
        title_size = 9.3 if title == "Instance-isolated GMM" else 11
        axis.text(x + 1.075, 3.52, title, ha="center", va="center", fontsize=title_size, weight="bold")
        axis.text(x + 1.075, 2.65, body, ha="center", va="center", fontsize=9.4, linespacing=1.45)
        if index + 1 < len(stages):
            axis.add_patch(FancyArrowPatch((x + 2.17, 2.78), (x + 2.52, 2.78), arrowstyle="-|>", mutation_scale=14))
    axis.text(7.75, 4.85, "Locked-v1 technical route: stabilize instances first, then compress spatial support", ha="center", fontsize=16, weight="bold")
    axis.text(3.8, 0.80, "Free Gaussians never carry labels", ha="center", color="#A33", weight="bold", fontsize=9)
    axis.text(8.9, 0.80, "Language features stay object-level", ha="center", color="#A33", weight="bold", fontsize=9)
    axis.text(13.5, 0.65, "TSDF: common-surface geometry only\nLabelVoxel cannot feed association", ha="center", color="#A33", weight="bold", fontsize=8.2)
    save(figure, output, "01_technical_route")


def scene_metric_figure(output, scenes, data, metrics, stem, rows=2):
    columns = int(np.ceil(len(metrics) / rows))
    figure, axes = plt.subplots(rows, columns, figsize=(5.0 * columns, 3.8 * rows), squeeze=False)
    x = np.arange(len(scenes))
    width = 0.19
    for axis, metric in zip(axes.flat, metrics):
        for index, condition in enumerate(CONDITIONS):
            values = [data[scene][condition]["metrics"][metric] for scene in scenes]
            axis.bar(x + (index - 1.5) * width, values, width, color=COLORS[condition], label=DISPLAY[condition])
        axis.set_xticks(x, scenes, rotation=22, ha="right")
        axis.set_title(SHORT[metric])
        axis.set_ylim(0, max(0.5, axis.get_ylim()[1]))
        axis.grid(axis="y", alpha=0.22)
    for axis in axes.flat[len(metrics):]:
        axis.axis("off")
    axes.flat[0].legend(ncol=2, fontsize=8)
    figure.suptitle("Five-scene seed-0 diagnostic (locked before office1/room1)", weight="bold")
    figure.subplots_adjust(hspace=0.58, wspace=0.20, top=0.87)
    save(figure, output, stem)


def delta_figure(output, paired):
    metrics = INSTANCE_METRICS + ("semantic_miou", "semantic_instance_ap50")
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), sharey=True)
    for axis, candidate in zip(axes, ("stable", "gmm")):
        means, lows, highs = [], [], []
        for metric in metrics:
            value = paired[candidate][metric]["candidate_minus_baseline"]
            means.append(value["mean"])
            lows.append(value["scene_bootstrap_95_ci"][0])
            highs.append(value["scene_bootstrap_95_ci"][1])
        y = np.arange(len(metrics))
        means = np.asarray(means)
        axis.errorbar(means, y, xerr=[means - lows, np.asarray(highs) - means], fmt="o", color=COLORS[candidate], capsize=3)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_yticks(y, [SHORT[m] for m in metrics])
        axis.set_title("{} minus Online GMMap".format(DISPLAY[candidate]))
        axis.set_xlabel("paired scene-macro difference (95% scene bootstrap CI)")
        axis.grid(alpha=0.2)
    figure.suptitle("What improves, and where the high-IoU trade-off remains", weight="bold")
    save(figure, output, "04_paired_deltas_bootstrap")


def graph_figure(output, scenes, data):
    stats = [read_json(data[scene]["stable"]["root"] / "summary.json")["statistics"] for scene in scenes]
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    x = np.arange(len(scenes))
    axes[0].bar(x - 0.18, [s["input_tracks"] for s in stats], 0.36, label="input")
    axes[0].bar(x + 0.18, [s["output_tracks"] for s in stats], 0.36, label="stable")
    axes[0].set_ylabel("track count")
    axes[0].legend()
    axes[1].bar(x, [s["accepted_edges"] for s in stats], color=COLORS["stable"])
    axes[1].set_ylabel("accepted constrained merges")
    axes[2].bar(x - 0.18, [s["positive_pairs"] for s in stats], 0.36, label="positive pairs")
    axes[2].bar(x + 0.18, [s["conflict_pairs"] for s in stats], 0.36, label="cannot-link pairs")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("pair evidence [log]")
    axes[2].legend()
    for axis in axes:
        axis.set_xticks(x, scenes, rotation=22, ha="right")
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("Category-agnostic observation-graph diagnostics", weight="bold")
    save(figure, output, "05_track_graph_diagnostics")


def memory_figure(output, scenes, data):
    figure, axes = plt.subplots(1, 2, figsize=(12.7, 4.8))
    x = np.arange(len(scenes))
    width = 0.25
    bytes_by = {condition: [] for condition in ("ovi", "current", "gmm")}
    for scene in scenes:
        for condition in ("ovi", "current"):
            perf = read_json(data[scene][condition]["root"] / "performance.json")
            bytes_by[condition].append(perf["serialization"]["total_serialized"])
        gmm_metrics = read_json(data[scene]["gmm"]["root"] / "metrics.json")
        bytes_by["gmm"].append(gmm_metrics["serialization"]["oracle_support_plus_final_semantic_bytes"])
    for index, condition in enumerate(("ovi", "current", "gmm")):
        axes[0].bar(x + (index - 1) * width, np.asarray(bytes_by[condition]) / 1e6, width, color=COLORS[condition], label=DISPLAY[condition])
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, scenes, rotation=22, ha="right")
    axes[0].set_ylabel("serialized spatial support + object semantics [MB, log]")
    axes[0].legend(fontsize=8)
    for scene in scenes:
        for condition in ("ovi", "current", "gmm"):
            axes[1].scatter(bytes_by[condition][scenes.index(scene)] / 1e6, data[scene][condition]["metrics"]["instance_ap50"], color=COLORS[condition], alpha=0.75)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("serialized bytes [MB, log]")
    axes[1].set_ylabel("instance AP50*")
    axes[1].grid(alpha=0.22)
    axes[0].grid(axis="y", alpha=0.22)
    figure.suptitle("Representation-only memory–accuracy context", weight="bold")
    figure.text(0.5, -0.01, "GMM value excludes the frozen common mesh; OVI/current values are native map + object table. Common-surface TSDF control is excluded.", ha="center", fontsize=9)
    save(figure, output, "06_memory_accuracy_pareto")


def semantic_class_figure(output, scenes, data):
    condition_values = {}
    all_classes = set()
    for condition in CONDITIONS:
        values = {}
        for scene in scenes:
            per_class = data[scene][condition]["payload"].get("semantic_per_class", {})
            for name, score in per_class.items():
                values.setdefault(name, []).append(float(score.get("iou", 0)))
                all_classes.add(name)
        condition_values[condition] = values
    scored = []
    for name in all_classes:
        row = [np.mean(condition_values[c].get(name, [0])) for c in CONDITIONS]
        scored.append((max(row), name, row))
    selected = sorted(scored, reverse=True)[:20]
    matrix = np.asarray([item[2] for item in selected])
    figure, axis = plt.subplots(figsize=(8.2, 8.3))
    image = axis.imshow(matrix, vmin=0, vmax=max(0.5, float(matrix.max())), cmap="viridis", aspect="auto")
    axis.set_xticks(range(4), [DISPLAY[c] for c in CONDITIONS], rotation=18, ha="right")
    axis.set_yticks(range(len(selected)), [item[1] for item in selected])
    for row in range(len(selected)):
        for column in range(4):
            axis.text(column, row, "{:.2f}".format(matrix[row, column]), ha="center", va="center", fontsize=7.5, color="white" if matrix[row, column] < 0.23 else "black")
    figure.colorbar(image, ax=axis, label="scene-mean semantic IoU")
    axis.set_title("Per-class semantics remain OVI object-level; geometry changes support", weight="bold")
    save(figure, output, "07_semantic_per_class")


def tradeoff_figure(output, scenes, data):
    figure, axis = plt.subplots(figsize=(7.0, 5.2))
    for scene in scenes:
        base = data[scene]["current"]["metrics"]
        stable = data[scene]["stable"]["metrics"]
        dx = stable["instance_ap50"] - base["instance_ap50"]
        dy = stable["instance_ap75"] - base["instance_ap75"]
        axis.scatter(dx, dy, s=70, color=COLORS["stable"])
        axis.annotate(scene, (dx, dy), xytext=(5, 4), textcoords="offset points")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("stable − current AP50*")
    axis.set_ylabel("stable − current AP75*")
    axis.grid(alpha=0.25)
    axis.set_title("Residual failure mode: fewer fragments, but some boundary over-merges", weight="bold")
    save(figure, output, "08_ap50_ap75_tradeoff")


def plot_scene_surfaces(output, scene, data):
    gt = Path("/data/ovi_cache/gt/replica") / scene / "gt_instance_mesh.ply"
    paths = [("GT", gt)] + [(DISPLAY[c], data[scene][c]["prediction"]) for c in CONDITIONS]
    figure, axes = plt.subplots(2, len(paths), figsize=(3.5 * len(paths), 7.0))
    for column, (title, path) in enumerate(paths):
        points, labels = load_surface(path)
        color = label_colors(labels)
        axes[0, column].scatter(points[:, 0], points[:, 2], c=color, s=0.1, rasterized=True)
        axes[1, column].scatter(points[:, 0], points[:, 1], c=color, s=0.1, rasterized=True)
        axes[0, column].set_title(title)
        for axis in axes[:, column]:
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
    axes[0, 0].set_ylabel("top x-z")
    axes[1, 0].set_ylabel("front x-y")
    figure.suptitle("{}: same GT evaluation surface".format(scene), weight="bold")
    save(figure, output, "{}_01_instance_surfaces".format(scene))


def plot_gmm_ellipses(output, scene, data):
    model = load_model(data[scene]["gmm"]["root"] / "map.gmmoracle")
    records = model.records
    if len(records) > 2048:
        records = records[np.linspace(0, len(records) - 1, 2048, dtype=np.int64)]
    figure, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    points, labels = load_surface(data[scene]["gmm"]["prediction"], maximum=50000)
    axes[0].scatter(points[:, 0], points[:, 2], c=label_colors(labels), s=0.08, alpha=0.3, rasterized=True)
    for record in records:
        upper = np.asarray(record["covariance_upper"], dtype=np.float64)
        covariance = np.array([[upper[0], upper[1], upper[2]], [upper[1], upper[3], upper[4]], [upper[2], upper[4], upper[5]]])
        covariance_xz = covariance[np.ix_([0, 2], [0, 2])]
        values, vectors = np.linalg.eigh(covariance_xz)
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        ellipse = Ellipse(
            np.asarray(record["mean"])[[0, 2]],
            6 * np.sqrt(max(values[1], 0)), 6 * np.sqrt(max(values[0], 0)), angle=angle,
            facecolor=label_colors([record["label"]])[0], edgecolor="none", alpha=0.13,
        )
        axes[0].add_patch(ellipse)
    axes[0].set_aspect("equal")
    axes[0].set_title("3σ ellipses on decoded surface")
    sigma = []
    anisotropy = []
    for record in records:
        u = np.asarray(record["covariance_upper"], dtype=np.float64)
        covariance = np.array([[u[0], u[1], u[2]], [u[1], u[3], u[4]], [u[2], u[4], u[5]]])
        values = np.maximum(np.linalg.eigvalsh(covariance), 1e-12)
        sigma.append(np.sqrt(values[-1]))
        anisotropy.append(np.sqrt(values[-1] / values[0]))
    axes[1].hist(sigma, bins=45, alpha=0.8, color="#4C78A8")
    axes[1].set_title("Adaptive largest σ")
    axes[1].set_xlabel("largest component σ [m]")
    axes[1].set_ylabel("components")
    axes[2].hist(np.clip(anisotropy, 1, 100), bins=np.geomspace(1, 100, 45), histtype="stepfilled", alpha=0.65, color="#E45756")
    axes[2].set_xscale("log")
    axes[2].set_title("Anisotropy")
    axes[2].set_xlabel("largest / smallest σ [log]")
    axes[2].set_ylabel("components")
    for axis in axes[1:]:
        axis.grid(alpha=0.2)
    figure.suptitle("{}: per-instance GMM support (K={})".format(scene, len(model.records)), weight="bold")
    save(figure, output, "{}_02_gmm_ellipsoids".format(scene))


def mask_rgb(labels):
    return np.asarray(np.clip(label_colors(labels) * 255, 0, 255), dtype=np.uint8)


def plot_changed_frames(output, scene, data):
    source = data[scene]["current"]["root"] / "predictions"
    graph = read_json(data[scene]["stable"]["root"] / "observation_graph.json")
    aliases = {int(key): int(value) for key, value in graph["aliases"].items()}
    candidates = []
    for path in sorted(source.glob("*.npy")):
        labels = np.load(path)
        stable = labels.copy()
        for old, new in aliases.items():
            stable[labels == old] = new
        candidates.append((int(np.count_nonzero(stable != labels)), path, labels, stable))
    selected = sorted(candidates, reverse=True)[:3]
    figure, axes = plt.subplots(4, len(selected), figsize=(5 * len(selected), 10.5), squeeze=False)
    for column, (changed, path, current, stable) in enumerate(selected):
        frame = int(path.stem)
        rgb_path = Path("/data/Replica") / scene / "results" / "frame{:06d}.jpg".format(frame)
        crop_path = Path("/data/ovi_cache/cropformer/replica") / scene / "frame{:06d}.png".format(frame)
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        crop = np.asarray(Image.open(crop_path))
        for row, image in enumerate((rgb, mask_rgb(crop), mask_rgb(current), mask_rgb(stable))):
            axes[row, column].imshow(image)
            axes[row, column].axis("off")
        axes[0, column].set_title("frame {:d}\n{:,.0f} pixels relabeled".format(frame, changed))
    for row, name in enumerate(("RGB", "CropFormer entities", "online GMMap", "stable aliases")):
        axes[row, 0].text(-0.03, 0.5, name, transform=axes[row, 0].transAxes, ha="right", va="center", rotation=90, weight="bold")
    figure.suptitle("{}: frames most affected by category-agnostic track stabilization".format(scene), weight="bold")
    save(figure, output, "{}_03_changed_frames".format(scene))


def plot_pair_evidence(output, scene, data):
    rows = []
    with (data[scene]["stable"]["root"] / "pair_evidence.csv").open() as stream:
        rows.extend(csv.DictReader(stream))
    graph = read_json(data[scene]["stable"]["root"] / "observation_graph.json")
    accepted = {(min(int(e["first"]), int(e["second"])), max(int(e["first"]), int(e["second"]))) for e in graph["accepted_edges"]}
    positive = np.asarray([int(row["positive_frames"]) for row in rows])
    conflict = np.asarray([int(row["conflict_frames"]) for row in rows])
    consensus = np.asarray([float(row["consensus_ratio"]) for row in rows])
    is_accepted = np.asarray([(int(row["first"]), int(row["second"])) in accepted for row in rows])
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].scatter(positive[~is_accepted], conflict[~is_accepted], s=8, alpha=0.18, color="#999", label="rejected")
    axes[0].scatter(positive[is_accepted], conflict[is_accepted], s=22, alpha=0.8, color=COLORS["stable"], label="accepted")
    axes[0].set_xlabel("same-entity positive frames")
    axes[0].set_ylabel("distinct-entity cannot-link frames")
    axes[0].legend()
    axes[1].hist(consensus[~is_accepted], bins=25, alpha=0.55, color="#999", label="rejected")
    axes[1].hist(consensus[is_accepted], bins=25, alpha=0.75, color=COLORS["stable"], label="accepted")
    axes[1].axvline(0.75, color="#A33", linestyle="--", label="locked threshold")
    axes[1].set_xlabel("positive / (positive + conflict) consensus")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle("{}: merge evidence and boundary-preserving constraints".format(scene), weight="bold")
    save(figure, output, "{}_04_pair_evidence".format(scene))


def write_readme(output, config, scenes, aggregates, data):
    mean = lambda condition, metric: aggregates[condition]["aggregate"][metric]["macro_mean"]
    lines = [
        "# GMMap stable-track five-scene report",
        "",
        "This folder is self-contained for the current group-meeting diagnostic. The locked graph thresholds were selected using **office0/room0 only**; office2 is diagnostic and office1/room1 are locked validation. Every cell is 200 frames, seed 0. This is not the final 8-scene × 3-seed paper table.",
        "",
        "## Current technical route",
        "",
        "1. Keep OVI RGB-D/GT pose, CropFormer entity masks, depth refinement, view coverage, SigLIP feature aggregation, post-processing, and official evaluation unchanged.",
        "2. Use occupied/free GMMap Gaussians for continuous online geometry and initial instance association. Free Gaussians never carry instance or semantic evidence; language features remain one vector per object.",
        "3. Stabilize fragmented online IDs with a category-agnostic observation graph. Repeated coverage by one 2D entity is positive evidence; confident co-visibility under different entities is a cannot-link; a 3D AABB gap gates merges.",
        "4. Rebuild the object-level view buffers after aliases, deduplicate frames, retain OVI's top-10 view rule, and issue zero new VLM queries.",
        "5. Fit each stable instance independently with an adaptive K=2048 GMM and decode by 3σ Mahalanobis support. Cross-instance Gaussian fusion is structurally forbidden.",
        "6. Evaluate on the same frozen common surface with the unchanged OVI kNN-to-GT path. TSDF geometry is therefore still present only in this clearly labeled common-surface condition.",
        "",
        "![technical route](01_technical_route.png)",
        "",
        "## Five-scene macro snapshot",
        "",
        "| condition | inst mIoU | AP25* | AP50* | AP75* | sem mIoU | sem-inst AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        lines.append(
            "| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
                DISPLAY[condition], mean(condition, "instance_miou"), mean(condition, "instance_ap25"),
                mean(condition, "instance_ap50"), mean(condition, "instance_ap75"),
                mean(condition, "semantic_miou"), mean(condition, "semantic_instance_ap50"),
            )
        )
    lines += [
        "",
        "`AP25*/50*/75*` follows released OVI `eval_inst_seg.py`: mean precision at one operating point, not COCO-style area-under-curve AP. `semantic-instance APall` is the 0.50:0.05:0.95 mean.",
        "",
        "The stable graph improves AP25/AP50 on all five scenes, but mIoU/AP75 fall on some scenes: it repairs fragmentation while occasionally merging boundaries too aggressively. Per-instance GMM decoding recovers part of the boundary fidelity and stores K=2048 spatial components in 98,336 bytes (plus a compact final object-semantic table); the frozen common mesh is external and not included in this representation-only count.",
        "",
        "## Figures",
        "",
    ]
    for stem, title in (
        ("02_instance_metrics_by_scene", "Instance metrics by scene"),
        ("03_semantic_metrics_by_scene", "Semantic and semantic-instance metrics"),
        ("04_paired_deltas_bootstrap", "Paired differences and bootstrap CIs"),
        ("05_track_graph_diagnostics", "Observation-graph diagnostics"),
        ("06_memory_accuracy_pareto", "Serialized memory–accuracy context"),
        ("07_semantic_per_class", "Per-class semantic behavior"),
        ("08_ap50_ap75_tradeoff", "AP50/AP75 boundary trade-off"),
    ):
        lines += ["### " + title, "", "![{}]({}.png)".format(title, stem), ""]
    lines += ["## Scene-wise qualitative panels", ""]
    for scene in scenes:
        lines += [
            "### {} ({})".format(scene, data[scene]["split"]), "",
            "![surfaces]({}_01_instance_surfaces.png)".format(scene), "",
            "![ellipsoids]({}_02_gmm_ellipsoids.png)".format(scene), "",
            "![changed frames]({}_03_changed_frames.png)".format(scene), "",
            "![pair evidence]({}_04_pair_evidence.png)".format(scene), "",
        ]
    lines += [
        "## Scope and next blocking experiment", "",
        "The observation graph currently consumes the complete 200-frame saved sequence, so it is a sequence-global diagnostic rather than a causal online result. Before a RAL online claim, it must become a bounded-delay/sliding-window backend finalizer and be evaluated on all 8 Replica scenes with seeds 0/1/2. The full-GMMap condition must also replace the common TSDF surface; neither limitation is hidden in these figures.",
        "",
        "Raw tables: `metrics_per_scene.json/csv`, `aggregate.json`, `paired_differences.json`. All PDF counterparts are included for slides/paper editing.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/benchmark/track_stabilization_five_scene.json"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenes = list(config["scenes"])
    data, records = collect(config)
    aggregates = {
        condition: aggregate_scene_metrics(records[condition], scenes, expected_seeds=[0], bootstrap_samples=10000)
        for condition in CONDITIONS
    }
    paired = {}
    for condition in ("stable", "gmm"):
        paired[condition] = {
            metric: paired_scene_comparison(aggregates[condition], aggregates["current"], metric, bootstrap_samples=10000)
            for metric in INSTANCE_METRICS + SEMANTIC_METRICS
        }
    write_tables(output, scenes, data, aggregates, paired)
    route_figure(output)
    scene_metric_figure(output, scenes, data, INSTANCE_METRICS, "02_instance_metrics_by_scene", rows=2)
    scene_metric_figure(output, scenes, data, SEMANTIC_METRICS, "03_semantic_metrics_by_scene", rows=2)
    delta_figure(output, paired)
    graph_figure(output, scenes, data)
    memory_figure(output, scenes, data)
    semantic_class_figure(output, scenes, data)
    tradeoff_figure(output, scenes, data)
    for scene in scenes:
        plot_scene_surfaces(output, scene, data)
        plot_gmm_ellipses(output, scene, data)
        plot_changed_frames(output, scene, data)
        plot_pair_evidence(output, scene, data)
    write_readme(output, config, scenes, aggregates, data)
    shutil.copy2(config_path, output / config_path.name)
    print("report written to {} ({} scenes, {} conditions)".format(output, len(scenes), len(CONDITIONS)))


if __name__ == "__main__":
    main()
