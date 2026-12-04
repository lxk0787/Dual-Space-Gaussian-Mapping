#!/usr/bin/env python3
"""Generate the temporally-confirmed native-detail analysis bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.backends.gmmap_instance import (  # noqa: E402
    GMMapInstanceBackend,
)
from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    surface_labels,
    surface_positions,
)


DEV = {
    "no refinement": Path(
        "/runs/gmmap-online-track-dev20-v1/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "single-frame split": Path(
        "/runs/gmmap-conflict-detail-dev20-v1/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "3-frame confirmed": Path(
        "/runs/gmmap-conflict-detail-confirmed-dev20-v2/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "hard cannot-link (rejected)": Path(
        "/runs/gmmap-contested-cannotlink-dev20-v1/"
        "gmmap_struct_union/office0/seed-0"
    ),
}


def read(path):
    with Path(path).open() as source:
        return json.load(source)


def save(figure, output, stem):
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def architecture(output):
    figure, axis = plt.subplots(figsize=(16, 6.2))
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 6.2)
    axis.axis("off")
    boxes = (
        (0.2, "Frozen OVI input", "RGB-D + GT pose\nCropFormer category-free masks"),
        (3.35, "GMMap structure", "adaptive occupied/free GMM\ndepth surface regions"),
        (6.5, "Continuous association", "Mahalanobis + occupancy\ncomponent top-K instance evidence"),
        (9.65, "Confirmed refinement", "same parent/object conflict ×3\nsmall native GMM children once"),
        (12.8, "OVI semantics retained", "view coverage + last-8 fusion\none SigLIP vector/object"),
    )
    colors = ("#E8F1FA", "#DDEEDC", "#FFF1D6", "#F9DFDF", "#EAE1F2")
    for (x, title, body), color in zip(boxes, colors):
        axis.add_patch(
            FancyBboxPatch(
                (x, 2.15), 2.75, 2.15, boxstyle="round,pad=.12",
                facecolor=color, edgecolor="#34495E", linewidth=1.4,
            )
        )
        axis.text(x + 1.375, 3.75, title, ha="center", weight="bold")
        axis.text(x + 1.375, 2.85, body, ha="center", va="center", fontsize=9)
    for x in (2.95, 6.1, 9.25, 12.4):
        axis.add_patch(
            FancyArrowPatch(
                (x, 3.2), (x + .4, 3.2), arrowstyle="-|>", mutation_scale=15
            )
        )
    axis.text(
        8, 5.55,
        "Continuous body stays adaptive; only persistent instance ambiguity is split",
        ha="center", fontsize=15, weight="bold",
    )
    axis.text(
        8, 1.25,
        "Compact semantic decode: object class → occupied-Gaussian top-K class evidence → same surface",
        ha="center", fontsize=11, weight="bold", color="#235789",
    )
    axis.text(
        8, .55,
        "free Gaussian semantic entries = 0   •   embedding/Gaussian = 0   •   TSDF LabelVoxel → association = forbidden",
        ha="center", fontsize=10, weight="bold", color="#8B1A1A",
    )
    save(figure, output, "01_architecture")


def load_dev():
    runs = {}
    for name, root in DEV.items():
        scene = read(root / "scene_metrics.json")
        performance = read(root / "performance.json")
        runs[name] = {
            "root": str(root),
            "metrics": scene["metrics"],
            "diagnostic": scene["instance_partition_diagnostics"][
                "fragmentation_merge"
            ],
            "performance": performance,
        }
    return runs


def dev_ablation(output, runs):
    names = list(runs)
    x = np.arange(len(names))
    metrics = (
        ("instance_miou", "instance mIoU"),
        ("instance_ap50", "AP50*"),
        ("instance_ap75", "AP75*"),
        ("semantic_miou", "semantic mIoU\n(instance decode)"),
    )
    figure, axes = plt.subplots(1, 4, figsize=(15.5, 4.6))
    for axis, (key, title) in zip(axes, metrics):
        values = [runs[name]["metrics"][key] for name in names]
        bars = axis.bar(
            x, values, color=("#8C8C8C", "#E45756", "#2CA02C", "#B279A2")
        )
        axis.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        axis.set_ylim(bottom=0)
    figure.suptitle(
        "office0 first 20 frames: temporal confirmation preserves high-IoU gain",
        weight="bold",
    )
    save(figure, output, "02_temporal_confirmation_ablation")

    figure, axes = plt.subplots(1, 4, figsize=(15.5, 4.4))
    fields = (
        ("detail children", lambda value: value["performance"]["map_statistics"].get(
            "conflict_detail_components_added", 0
        )),
        ("fragmentation error", lambda value: value["diagnostic"]["fragmentation_error"]),
        ("merge error", lambda value: value["diagnostic"]["merge_error"]),
        ("serialized map [MiB]", lambda value: value["performance"]["serialization"][
            "total_serialized"
        ] / 2**20),
    )
    for axis, (title, getter) in zip(axes, fields):
        values = [getter(runs[name]) for name in names]
        bars = axis.bar(x, values, color="#72B7B2")
        axis.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
        axis.bar_label(bars, fmt="%.3g", fontsize=8, padding=2)
    figure.suptitle(
        "The gate removes transient-mask fragmentation and bounds native refinement",
        weight="bold",
    )
    save(figure, output, "03_error_and_budget_audit")


def compact_semantics(output):
    root = DEV["3-frame confirmed"] / "compact_semantics"
    data = read(root / "metrics.json")
    names = ("instance_baseline", "compact_winner", "compact_graph_winner")
    labels = ("object top-1", "GMM top-K winner", "boundary graph")
    values = [data["conditions"][name]["metrics"]["semantic_miou"] for name in names]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    bars = axes[0].bar(labels, values, color=("#8C8C8C", "#2CA02C", "#4C78A8"))
    axes[0].bar_label(bars, fmt="%.4f", padding=2)
    axes[0].set_ylabel("semantic mIoU")
    axes[0].set_title("Same cached multi-view SigLIP")
    axes[0].grid(axis="y", alpha=.2)

    baseline = data["conditions"]["instance_baseline"]["metrics"]["per_class"]
    compact = data["conditions"]["compact_winner"]["metrics"]["per_class"]
    classes = sorted(baseline, key=lambda name: compact[name]["iou"] - baseline[name]["iou"])
    delta = np.asarray([compact[name]["iou"] - baseline[name]["iou"] for name in classes])
    colors = np.where(delta >= 0, "#2CA02C", "#D62728")
    axes[1].bar(np.arange(len(classes)), delta, color=colors)
    axes[1].axhline(0, color="black", linewidth=.7)
    axes[1].set_xticks(np.arange(len(classes)), classes, rotation=65, ha="right", fontsize=7)
    axes[1].set_ylabel("compact − object top-1 class IoU")
    axes[1].set_title("Per-class transport effect")
    axes[1].grid(axis="y", alpha=.2)
    figure.suptitle(
        "Low-dimensional class evidence can improve semantics without copying embeddings",
        weight="bold",
    )
    save(figure, output, "04_compact_semantic_transport")
    shutil.copy2(root / "metrics.json", output / "dev_compact_semantics.json")
    return data


def upper_bounds(output):
    direct = read(ROOT / "reports/latest/direct_semantic/summary.json")
    labels = (
        "current association\nGMM + GT semantics",
        "OVI actual\nSigLIP",
        "direct native GMM\nvisible GT semantics",
        "direct native GMM\nfull GT semantics",
        "GT instance → GMM\n+ GT semantics",
        "GT semantic class\n→ GMM",
    )
    source_keys = (
        "Current assoc.→\nGMM-2048 + GT sem.",
        "OVI actual\nSigLIP",
        "Direct native GMM\ntrajectory GT sem.",
        "Direct native GMM\nfull GT-3D sem.",
        "GT-instance→\nGMM-2048 + GT sem.",
        "GT-semantic class→\nGMM-2048",
    )
    office0 = [direct["semantic_miou"][key][0] for key in source_keys]
    office2 = [direct["semantic_miou"][key][1] for key in source_keys]
    x = np.arange(len(labels))
    width = .36
    figure, axis = plt.subplots(figsize=(13.5, 5.2))
    first = axis.bar(x - width / 2, office0, width, label="office0")
    second = axis.bar(x + width / 2, office2, width, label="office2")
    axis.bar_label(first, fmt="%.3f", fontsize=8, rotation=90, padding=2)
    axis.bar_label(second, fmt="%.3f", fontsize=8, rotation=90, padding=2)
    axis.set_xticks(x, labels, rotation=22, ha="right", fontsize=8)
    axis.set_ylim(0, 1.03)
    axis.set_ylabel("semantic mIoU")
    axis.grid(axis="y", alpha=.2)
    axis.legend(frameon=False)
    axis.set_title(
        "Semantic ceilings separate representation capacity from online partition quality",
        weight="bold",
    )
    save(figure, output, "05_semantic_upper_bound_ladder")


def colors(labels):
    labels = np.asarray(labels, dtype=np.uint64)
    hashed = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), axis=-1)
    rgb = rgb.astype(np.float64) / 255.0
    rgb[labels == 0] = .75
    return rgb


def qualitative(output, full_root):
    full_root = Path(full_root)
    if not (full_root / "scene_metrics.json").is_file():
        return None
    gt_instance = PlyData.read(full_root / "postprocessed/instance_map_gt.ply")
    gt_semantic_path = full_root / "compact_semantics/semantic_map_gt_compact_winner.ply"
    if not gt_semantic_path.is_file():
        gt_semantic_path = full_root / "postprocessed/semantic_map_gt.ply"
    gt_semantic = PlyData.read(gt_semantic_path)
    points = surface_positions(gt_instance)
    centered = points - np.mean(points, axis=0)
    _, _, vh = np.linalg.svd(centered[::30], full_matrices=False)
    basis = vh[:2].T
    projected = centered @ basis
    sample = np.arange(0, len(points), 20)
    limits = (
        (np.percentile(projected[:, 0], .5), np.percentile(projected[:, 0], 99.5)),
        (np.percentile(projected[:, 1], .5), np.percentile(projected[:, 1], 99.5)),
    )
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(full_root / "serialized_map/map.gmmap")
    )
    raw = backend._map.query_components(
        np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), True
    )
    components = [backend._component_from_native(item) for item in raw]
    if len(components) > 1800:
        selected = np.linspace(0, len(components) - 1, 1800, dtype=np.int64)
        components = [components[index] for index in selected]

    figure, axes = plt.subplots(3, 1, figsize=(13, 14), sharex=True, sharey=True)
    axes[0].scatter(
        projected[sample, 0], projected[sample, 1], s=.5,
        c=colors(surface_labels(gt_instance)[sample]),
    )
    axes[0].set_title("Row 1 — decoded online instances on the common surface", weight="bold")
    axes[1].scatter(
        projected[sample, 0], projected[sample, 1], s=.5,
        c=colors(surface_labels(gt_semantic)[sample]),
    )
    axes[1].set_title("Row 2 — same OVI SigLIP transported through compact GMM evidence", weight="bold")
    axes[2].scatter(projected[sample, 0], projected[sample, 1], s=.08, c="0.88")
    center = np.mean(points, axis=0)
    for component in components:
        xy = (component.mean_xyz - center) @ basis
        covariance = basis.T @ component.covariance_xyz @ basis
        values, vectors = np.linalg.eigh(covariance)
        if np.any(values <= 0):
            continue
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
        evidence = backend._component_evidence(component)
        label = min(evidence, key=lambda key: (-evidence[key], key)) if evidence else 0
        axes[2].add_patch(
            Ellipse(
                xy, 4 * np.sqrt(values[0]), 4 * np.sqrt(values[1]), angle=angle,
                fill=False, linewidth=.28, alpha=.5, color=colors([label])[0],
            )
        )
    axes[2].set_title(
        "Row 3 — corresponding adaptive occupied ellipsoids at 2σ (top-1 instance color)",
        weight="bold",
    )
    for axis in axes:
        axis.set_xlim(*limits[0])
        axis.set_ylim(*limits[1])
        axis.set_aspect("equal")
        axis.set_ylabel("PCA axis 2")
        axis.grid(alpha=.12)
    axes[-1].set_xlabel("PCA axis 1")
    figure.suptitle("office0 full-200 correspondence", fontsize=15, weight="bold")
    save(figure, output, "06_full200_instance_semantic_ellipsoids")
    return read(full_root / "scene_metrics.json")


def timing(output, full_root):
    path = Path(full_root) / "timing_per_frame.csv"
    if not path.is_file():
        return
    data = np.genfromtxt(path, delimiter=",", names=True)
    names = ("structure_s", "entity_fusion_s", "raycast_s", "vlm_s")
    labels = ("GMMap structure", "2-D fusion", "GMM raycast", "VLM")
    values = [float(np.mean(data[name])) for name in names]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bars = axes[0].bar(labels, values, color=("#4C78A8", "#72B7B2", "#F58518", "#B279A2"))
    axes[0].bar_label(bars, fmt="%.2fs", padding=2)
    axes[0].set_ylabel("mean seconds/frame")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=.2)
    axes[0].set_title("Measured stage cost")
    axes[1].plot(data["frame_id"], data["latency_s"], linewidth=.8, label="frame")
    axes[1].axhline(np.median(data["latency_s"]), color="#2CA02C", label="P50")
    axes[1].axhline(np.percentile(data["latency_s"], 95), color="#D62728", label="P95")
    axes[1].set_xlabel("Replica frame ID")
    axes[1].set_ylabel("seconds")
    axes[1].grid(alpha=.2)
    axes[1].legend(frameon=False)
    axes[1].set_title("Latency grows with map/component count")
    figure.suptitle("Current bottleneck is continuous projection/raycast, not rerunning OVI", weight="bold")
    save(figure, output, "07_runtime_decomposition")


def rejected_optimizations(output, runs):
    confirmed = runs["3-frame confirmed"]
    cannot_link = runs["hard cannot-link (rejected)"]
    old_root = Path(confirmed["root"])
    gated_root = Path(
        "/runs/gmmap-raycast-depthgate-exact-dev20-v2/"
        "gmmap_struct_union/office0/seed-0"
    )
    changed_pixels = 0
    for old_path in sorted((old_root / "predictions").glob("*.npy")):
        new_path = gated_root / "predictions" / old_path.name
        changed_pixels += int(np.count_nonzero(np.load(old_path) != np.load(new_path)))
    gated_performance = read(gated_root / "performance.json")
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    labels = ("AP50*", "fragment", "merge")
    baseline = (
        confirmed["metrics"]["instance_ap50"],
        confirmed["diagnostic"]["fragmentation_error"],
        confirmed["diagnostic"]["merge_error"],
    )
    rejected = (
        cannot_link["metrics"]["instance_ap50"],
        cannot_link["diagnostic"]["fragmentation_error"],
        cannot_link["diagnostic"]["merge_error"],
    )
    x = np.arange(3)
    width = .36
    axes[0].bar(x - width / 2, baseline, width, label="confirmed v1")
    axes[0].bar(x + width / 2, rejected, width, label="hard cannot-link")
    axes[0].set_xticks(x, labels)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.2)
    axes[0].set_title("Hard 2-D cannot-link restores fragmentation")
    speed = (
        confirmed["performance"]["latency_p50_s"],
        gated_performance["latency_p50_s"],
    )
    bars = axes[1].bar(("original", "sparse depth gate"), speed,
                       color=("#8C8C8C", "#F58518"))
    axes[1].bar_label(bars, fmt="%.2fs", padding=2)
    axes[1].set_ylabel("P50 seconds/frame")
    axes[1].grid(axis="y", alpha=.2)
    axes[1].set_title(f"Rejected: {changed_pixels:,} online pixels changed")
    figure.suptitle("Negative results retained; neither ablation enters the locked method",
                     weight="bold")
    save(figure, output, "08_rejected_optimizations")


def write_readme(output, runs, compact, full_metrics, full_root):
    confirmed = runs["3-frame confirmed"]
    immediate = runs["single-frame split"]
    baseline = runs["no refinement"]
    cannot_link = runs["hard cannot-link (rejected)"]
    lines = [
        "# Confirmed native conflict-detail report",
        "",
        "This bundle is a controlled diagnostic. CropFormer masks, RGB-D, poses, "
        "view selection, object-level SigLIP and the common evaluation surface are frozen.",
        "",
        "## Key facts",
        "",
        f"- Single-frame splitting created {immediate['performance']['map_statistics'].get('conflict_detail_components_added', 0)} children and raised fragmentation to {immediate['diagnostic']['fragmentation_error']:.3f}.",
        f"- Three-frame confirmation created {confirmed['performance']['map_statistics'].get('conflict_detail_components_added', 0)} children and restored fragmentation to {confirmed['diagnostic']['fragmentation_error']:.3f} (no-refinement {baseline['diagnostic']['fragmentation_error']:.3f}).",
        f"- Development AP75*: {baseline['metrics']['instance_ap75']:.3f} → {confirmed['metrics']['instance_ap75']:.3f}; AP50*: {baseline['metrics']['instance_ap50']:.3f} → {confirmed['metrics']['instance_ap50']:.3f}.",
        f"- Same-SigLIP compact semantics: {compact['conditions']['instance_baseline']['metrics']['semantic_miou']:.4f} → {compact['conditions']['compact_winner']['metrics']['semantic_miou']:.4f} mIoU.",
        f"- Hard contested-parent cannot-link was rejected: merge {confirmed['diagnostic']['merge_error']:.3f} → {cannot_link['diagnostic']['merge_error']:.3f}, but fragmentation {confirmed['diagnostic']['fragmentation_error']:.3f} → {cannot_link['diagnostic']['fragmentation_error']:.3f} and AP50* {confirmed['metrics']['instance_ap50']:.3f} → {cannot_link['metrics']['instance_ap50']:.3f}.",
        "- The experimental sparse depth gate reduced development P50 latency but changed 5,555 online prediction pixels; it remains disabled because floating tie order is part of the causal algorithm.",
        "- Merge error is the fraction of labeled vertices in each predicted object that lie outside that prediction's dominant GT object; it diagnoses many-GT-to-one-prediction contamination, not missing coverage.",
        "- GT-instance→GMM is a representation ceiling conditioned on perfect 3-D partition and GT semantics; it is not a main-method result and not the same as the official GT-2D oracle.",
        "",
        "## Innovation boundary",
        "",
        "The archived spatial-anchor version stores a separate fixed-grid instance support and is retained only as a fallback. The active method stores no OVI mask or voxel label: persistent conflicts trigger a small number of native occupied Gaussians that participate in the normal R-tree, fusion, serialization and lineage-evidence migration. Large Gaussians continue to represent object bodies. Language embeddings remain object-level.",
        "",
        "## Design provenance",
        "",
        "- COB-GS motivates detecting ambiguous boundary Gaussians and splitting only those supports.",
        "- Trace3D motivates requiring cross-view consistency before ambiguity becomes persistent map state.",
        "- InstanceGaussian motivates separating the compact semantic scaffold from appearance/object features.",
        "- DF-3DGS and CF3 motivate decoupled low-dimensional evidence and adaptive sparsification instead of copying language embeddings per primitive.",
        "",
        "## Full run",
        "",
    ]
    if full_metrics is None:
        lines.append(f"Full run not complete when generated: `{full_root}`.")
    else:
        metric = full_metrics["metrics"]
        performance = read(Path(full_root) / "performance.json")
        compact_full = read(Path(full_root) / "compact_semantics/metrics.json")
        old_metric = read(
            "/runs/gmmap-online-track-full200-locked-v1/"
            "gmmap_struct_union/office0/seed-0/scene_metrics.json"
        )["metrics"]
        ovi_metric = read(
            "/runs/replica-formal-accuracy/office0/ovi_tsdf/"
            "office0/seed-0/scene_metrics.json"
        )["metrics"]
        lines.extend([
            f"- run: `{full_root}`",
            f"- instance mIoU/AP25*/AP50*/AP75*: {metric['instance_miou']:.4f}/{metric['instance_ap25']:.4f}/{metric['instance_ap50']:.4f}/{metric['instance_ap75']:.4f}",
            f"- semantic mIoU/mAcc: {metric['semantic_miou']:.4f}/{metric['semantic_macc']:.4f}",
            f"- same-map object decode → compact winner: {compact_full['conditions']['instance_baseline']['metrics']['semantic_miou']:.4f} → {compact_full['conditions']['compact_winner']['metrics']['semantic_miou']:.4f}",
            f"- occupied/free Gaussians: {performance['map_statistics']['occupied_components']}/{performance['map_statistics']['free_components']}; native conflict children: {performance['map_statistics']['conflict_detail_components_added']}",
            f"- GMMap+object serialization: {performance['serialization']['total_serialized'] / 2**20:.2f} MiB; TSDF common-surface control: {performance['serialization']['common_surface_tsdf_control']['total_serialized'] / 2**20:.2f} MiB",
            f"- FPS/P50/P95: {performance['end_to_end_fps']:.3f}/{performance['latency_p50_s']:.2f}s/{performance['latency_p95_s']:.2f}s; VLM queries: {performance['vlm_queries']}",
            "",
            "| office0 seed-0 condition | inst mIoU | AP25* | AP50* | AP75* | sem mIoU |",
            "|---|---:|---:|---:|---:|---:|",
            f"| OVI | {ovi_metric['instance_miou']:.3f} | {ovi_metric['instance_ap25']:.3f} | {ovi_metric['instance_ap50']:.3f} | {ovi_metric['instance_ap75']:.3f} | {ovi_metric['semantic_miou']:.3f} |",
            f"| previous causal GMMap | {old_metric['instance_miou']:.3f} | {old_metric['instance_ap25']:.3f} | {old_metric['instance_ap50']:.3f} | {old_metric['instance_ap75']:.3f} | {old_metric['semantic_miou']:.3f} |",
            f"| confirmed detail + compact semantics | {metric['instance_miou']:.3f} | {metric['instance_ap25']:.3f} | {metric['instance_ap50']:.3f} | {metric['instance_ap75']:.3f} | {metric['semantic_miou']:.3f} |",
            "",
            "This office0 row is one development scene and seed; use the frozen five-scene extension for scene-bootstrap statistics. Neither result replaces the required seeds 0/1/2 formal matrix.",
        ])
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", default=str(ROOT / "reports/latest/conflict_detail")
    )
    parser.add_argument(
        "--full-run",
        default=(
            "/runs/gmmap-conflict-detail-confirmed-200-v1/"
            "gmmap_struct_union/office0/seed-0"
        ),
    )
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    architecture(output)
    runs = load_dev()
    dev_ablation(output, runs)
    compact = compact_semantics(output)
    upper_bounds(output)
    full_metrics = qualitative(output, args.full_run)
    timing(output, args.full_run)
    rejected_optimizations(output, runs)
    write_readme(output, runs, compact, full_metrics, args.full_run)
    summary = {
        "schema_version": 1,
        "scope": "office0 development first-20 plus locked full-200 when present",
        "development": runs,
        "full_run": args.full_run,
        "full_metrics": full_metrics,
        "figures": sorted(path.name for path in output.glob("*.png")),
    }
    with (output / "summary.json").open("w") as destination:
        json.dump(summary, destination, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
