#!/usr/bin/env python3
"""Regenerate the outdoor native-GMMap v30 development report from /runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = (
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk",
    "terrain", "pole", "traffic-sign",
)
DEFAULT_RUNS = {
    "v25 camera/fallback": Path("/runs/semantickitti-v25-dev100/seq08/seed-0"),
    "v26 organized/NARADIO": Path("/runs/semantickitti-v26-organized-esam-dev100/seq08/seed-0"),
    "v27 organized/lightweight": Path("/runs/semantickitti-v27-hybrid-dev100/seq08/seed-0"),
    "v30 compact/NARADIO": Path("/runs/semantickitti-v30-compact-cpu-dev100/seq08/seed-0"),
    "v30 compact/lightweight": Path("/runs/semantickitti-v30-lightweight-compact-dev100/seq08/seed-0"),
    "v31 range-adaptive/NARADIO": Path("/runs/semantickitti-v31-range-adaptive-naradio-dev100/seq08/seed-0"),
    "v31 range-adaptive/lightweight": Path("/runs/semantickitti-v31-range-adaptive-lightweight-dev100/seq08/seed-0"),
}
KITTI360_TRANSFER_RUNS = {
    "v26 fixed 512": Path("/runs/kitti360-v26-organized-rangeaware-short/seq0000/seed-0"),
    "v30 fixed 256": Path("/runs/kitti360-v30-compact-transfer-short/seq0000/seed-0"),
    "v31 near-256/far-512": Path("/runs/kitti360-v31-range-adaptive-transfer-short/seq0000/seed-0"),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports/latest/outdoor_native_gmmap_v30",
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_record(path: Path) -> dict:
    metric = load_json(path / "scene_metrics.json")["gmmap"]
    semantic = metric["semantic_official"]
    instance = metric["instance_official_scan_macro"]
    timing_rows = load_json(path / "frame_timing.json")
    segmentation = np.asarray([row["segmentation_s"] for row in timing_rows])
    return {
        "semantic_miou": float(np.mean(semantic["class_iou"])),
        "semantic_present_class_miou_diagnostic": semantic["miou"],
        "semantic_macc": semantic["mean_accuracy"],
        "semantic_fmiou": semantic["frequency_weighted_iou"],
        "instance_miou": instance["matched_instance_miou"],
        "instance_f1_25": instance["one_to_one_f1_25"],
        "instance_f1_50": instance["one_to_one_f1_50"],
        "instance_f1_75": instance["one_to_one_f1_75"],
        "integration_mean_s": metric["integration_s"]["mean"],
        "integration_p95_s": metric["integration_s"]["p95"],
        "segmentation_mean_s": float(segmentation.mean()),
        "segmentation_p95_s": float(np.percentile(segmentation, 95)),
        "online_instance_mean_s": (
            metric.get("online_instance_s") or {}
        ).get("mean", 0.0),
        "serialized_bytes": metric["serialized"]["total_serialized"],
        "occupied_components": metric["statistics"]["occupied_components"],
        "free_components": metric["statistics"]["free_components"],
        "surface_points": metric["surface_points"],
        "component_growth_per_frame": metric.get(
            "representation_scaling", {}
        ).get("component_growth_per_sensor_frame"),
        "range": metric.get("multiscale_range"),
        "class_iou": semantic["class_iou"],
        "run": str(path),
    }


def save_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def metric_figure(records: dict, output: Path) -> None:
    names = list(records)
    metrics = (
        ("semantic_miou", "semantic mIoU"),
        ("semantic_fmiou", "semantic f-mIoU"),
        ("instance_miou", "instance mIoU"),
        ("instance_f1_25", "instance F1@25"),
        ("instance_f1_50", "instance F1@50"),
    )
    figure, axes = plt.subplots(1, len(metrics), figsize=(18, 4.8), sharey=True)
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(names)))
    for axis, (key, title) in zip(axes, metrics):
        values = [records[name][key] for name in names]
        bars = axis.bar(np.arange(len(names)), values, color=colors)
        axis.set_title(title)
        axis.set_xticks(np.arange(len(names)), names, rotation=55, ha="right")
        axis.set_ylim(0.0, max(0.45, max(values) * 1.18))
        axis.grid(axis="y", alpha=0.25)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, rotation=90, padding=3)
    axes[0].set_ylabel("score")
    figure.suptitle("SemanticKITTI-08: 100-frame final-map reconstruction, seed 0; fixed 19 classes")
    figure.tight_layout()
    figure.savefig(output / "01_dev_semantic_instance_metrics.png", dpi=180)
    plt.close(figure)


def pareto_figure(records: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for index, (name, row) in enumerate(records.items()):
        size_mb = row["serialized_bytes"] / 1.0e6
        axes[0].scatter(row["integration_mean_s"], row["instance_f1_50"], s=90)
        axes[1].scatter(size_mb, row["semantic_fmiou"], s=90)
        axes[0].annotate(str(index + 1), (row["integration_mean_s"], row["instance_f1_50"]))
        axes[1].annotate(str(index + 1), (size_mb, row["semantic_fmiou"]))
    axes[0].set(xlabel="map integration (s/frame; lower is better)", ylabel="instance F1@50")
    axes[1].set(xlabel="serialized map (MB; lower is better)", ylabel="semantic f-mIoU")
    for axis in axes:
        axis.grid(alpha=0.3)
    legend = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(records))
    figure.text(0.5, -0.03, legend, ha="center", va="top", fontsize=9)
    figure.suptitle("Accuracy–latency–memory Pareto")
    figure.tight_layout()
    figure.savefig(output / "02_accuracy_resource_pareto.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def range_figure(records: dict, output: Path) -> None:
    selected = [name for name in records if records[name].get("range")]
    ranges = ("0-10m", "10-20m", "20-40m", "40-80m")
    centers = (5, 15, 30, 60)
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    fields = (
        ("semantic", "miou", "semantic mIoU"),
        ("semantic", "frequency_weighted_iou", "semantic f-mIoU"),
        ("instance", "matched_instance_miou", "instance mIoU"),
        ("instance", "one_to_one_f1_50", "instance F1@50"),
    )
    for name in selected:
        table = records[name]["range"]
        for axis, (section, field, title) in zip(axes, fields):
            axis.plot(
                centers,
                [table[range_name][section][field] for range_name in ranges],
                marker="o", label=name,
            )
            axis.set_title(title)
            axis.set_xlabel("range (m)")
            axis.grid(alpha=0.3)
    axes[0].set_ylabel("score")
    axes[-1].legend(fontsize=7, loc="best")
    figure.suptitle("Range-stratified full-LiDAR protocol")
    figure.tight_layout()
    figure.savefig(output / "03_range_curves.png", dpi=180)
    plt.close(figure)


def class_figure(records: dict, output: Path) -> None:
    chosen = [
        name for name in (
            "v26 organized/NARADIO", "v27 organized/lightweight",
            "v30 compact/NARADIO", "v30 compact/lightweight",
            "v31 range-adaptive/NARADIO",
            "v31 range-adaptive/lightweight",
        ) if name in records
    ]
    data = np.asarray([records[name]["class_iou"] for name in chosen])
    figure, axis = plt.subplots(figsize=(15, 4.5))
    image = axis.imshow(data, vmin=0.0, vmax=max(0.65, float(data.max())), aspect="auto")
    axis.set_xticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES, rotation=55, ha="right")
    axis.set_yticks(np.arange(len(chosen)), chosen)
    for row in range(data.shape[0]):
        for column in range(data.shape[1]):
            axis.text(column, row, f"{data[row, column]:.2f}", ha="center", va="center", fontsize=6,
                      color="white" if data[row, column] < 0.16 else "black")
    axis.set_title("Per-class semantic IoU: exact zeros expose missing/absorbed classes")
    figure.colorbar(image, ax=axis, label="IoU")
    figure.tight_layout()
    figure.savefig(output / "04_per_class_semantic_iou.png", dpi=180)
    plt.close(figure)


def pipeline_figure(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(16, 5.2))
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 5)
    axis.axis("off")
    boxes = (
        (0.3, 3.1, 2.4, 1.1, "RGB + 360° LiDAR\n+ GT pose", "#d9edf7"),
        (3.1, 3.1, 2.7, 1.1, "4×64×256 atlas\nunique z-buffer", "#d9edf7"),
        (6.2, 3.1, 2.7, 1.1, "native GMMap\noccupied + free", "#b8e0b8"),
        (9.4, 3.1, 2.8, 1.1, "stable component IDs\nlineage journal", "#b8e0b8"),
        (12.8, 3.1, 2.7, 1.1, "continuous query /\nmap surface", "#b8e0b8"),
        (0.3, 0.8, 2.4, 1.1, "SegFormer-B0\nstructure every frame", "#ffe0b2"),
        (3.1, 0.8, 2.7, 1.1, "eSAM-fast + CLIP-B\nthing keyframes", "#ffe0b2"),
        (6.2, 0.8, 2.7, 1.1, "low-D class evidence\n(no language bank yet)", "#ffd0d0"),
        (9.4, 0.8, 2.8, 1.1, "causal track coreset\nreversible top-K IDs", "#ffd0d0"),
        (12.8, 0.8, 2.7, 1.1, "semantic + instance\ndecode", "#ffd0d0"),
    )
    for x, y, width, height, label, color in boxes:
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.08", fc=color, ec="#444"))
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=10)
    for y in (3.65, 1.35):
        for start, end in ((2.7, 3.1), (5.8, 6.2), (8.9, 9.4), (12.2, 12.8)):
            axis.annotate("", xy=(end, y), xytext=(start, y), arrowprops=dict(arrowstyle="->", lw=1.5))
    axis.annotate("RGB-aligned scalar evidence only", xy=(7.55, 3.08), xytext=(7.55, 1.93),
                  ha="center", arrowprops=dict(arrowstyle="->", lw=1.5))
    axis.annotate("component likelihood / lineage", xy=(10.8, 1.93), xytext=(10.8, 3.08),
                  ha="center", arrowprops=dict(arrowstyle="->", lw=1.5))
    axis.text(8, 4.75, "Outdoor online pipeline: language features are never copied to Gaussians", ha="center", fontsize=14)
    figure.tight_layout()
    figure.savefig(output / "05_technical_pipeline.png", dpi=180)
    plt.close(figure)


def covariance_from_upper(values: np.ndarray) -> np.ndarray:
    xx, xy, xz, yy, yz, zz = values
    return np.asarray([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], np.float64)


def add_xy_ellipse(axis, mean, covariance, color, alpha=0.24, linewidth=0.45) -> None:
    values, vectors = np.linalg.eigh(np.asarray(covariance, np.float64)[:2, :2])
    order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 1.0e-8), vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(mean[:2], 4 * np.sqrt(values[0]), 4 * np.sqrt(values[1]),
                           angle=angle, fc=color, ec=color, alpha=alpha, lw=linewidth))


def ellipsoid_figure(run: Path, output: Path) -> None:
    ellipsoids = np.load(run / "raw_predictions/gmmap_ellipsoids.npz")
    means = ellipsoids["means"]
    covariance = ellipsoids["covariances"]
    free = ellipsoids["is_free"].astype(bool)
    occupied_means = means[~free]
    center = np.median(occupied_means[:, :2], axis=0)
    radius = 45.0
    crop = np.linalg.norm(means[:, :2] - center, axis=1) <= radius
    modes = np.load(run / "maps/gmmap/semantic_local_modes.npz")
    active = modes["states"] == 1
    mode_means = modes["spatial_mode_means"][active]
    mode_cov = np.asarray(
        [covariance_from_upper(value) for value in modes["spatial_mode_covariance_upper"][active]]
    )
    mode_classes = modes["class_ids"][active]
    mode_crop = np.linalg.norm(mode_means[:, :2] - center, axis=1) <= radius
    figure, axes = plt.subplots(2, 2, figsize=(13, 12), sharex=True, sharey=True)
    panels = (
        (axes[0, 0], crop & ~free, "occupied Gaussians", "#1f77b4"),
        (axes[0, 1], crop & free, "free-space Gaussians", "#ff7f0e"),
    )
    for axis, selection, title, color in panels:
        indices = np.flatnonzero(selection)
        step = max(1, int(np.ceil(len(indices) / 900)))
        for index in indices[::step]:
            add_xy_ellipse(axis, means[index], covariance[index], color)
        axis.scatter(means[indices, 0], means[indices, 1], s=1, c=color, alpha=0.2)
        axis.set_title(f"{title} (shown {len(indices[::step])}/{len(indices)})")
    axes[1, 0].scatter(occupied_means[:, 0], occupied_means[:, 1], s=1, c="#999", alpha=0.15)
    palette = plt.cm.tab20
    indices = np.flatnonzero(mode_crop)
    for index in indices:
        add_xy_ellipse(axes[1, 0], mode_means[index], mode_cov[index], palette(int(mode_classes[index]) % 20), alpha=0.45, linewidth=0.7)
    axes[1, 0].set_title(f"active semantic local-mode sub-ellipsoids ({len(indices)})")
    axes[1, 1].scatter(means[crop & ~free, 0], means[crop & ~free, 1], s=3,
                       c=ellipsoids["semantic_labels"][crop & ~free], cmap="tab20", alpha=0.65)
    axes[1, 1].set_title("occupied parent means coloured by low-D class ID")
    for axis in axes.ravel():
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_xlabel("world x (m)")
        axis.set_ylabel("world y (m; negative is valid, axis is not inverted)")
        axis.grid(alpha=0.15)
    figure.suptitle("v30 native occupied/free support and adaptive local semantic modes")
    figure.tight_layout()
    figure.savefig(output / "06_ellipsoid_rows_xy.png", dpi=190)
    plt.close(figure)


def kitti360_transfer_record(path: Path) -> dict:
    metric = load_json(path / "scene_metrics.json")["gmmap"]
    multiscale = load_json(path / "multiscale_kitti360.json")["summary"]
    return {
        "integration_mean_s": metric["timing_s"]["mean"],
        "integration_p95_s": metric["timing_s"]["p95"],
        "serialized_bytes": metric["serialized_bytes"]["total_serialized"],
        "occupied_components": metric["statistics"]["occupied_components"],
        "free_components": metric["statistics"]["free_components"],
        "range": multiscale,
        "run": str(path),
    }


def kitti360_transfer_figure(records: dict, output: Path) -> None:
    ranges = ("0-10m", "10-20m", "20-40m", "40-80m")
    centers = (5, 15, 30, 60)
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.8))
    for name, row in records.items():
        axes[0].plot(
            centers,
            [row["range"][value]["semantic"]["miou"] for value in ranges],
            marker="o", label=name,
        )
        axes[1].plot(
            centers,
            [
                row["range"][value]["instance"]["one_to_one_f1_50"]
                for value in ranges
            ],
            marker="o", label=name,
        )
    names = list(records)
    axes[2].bar(
        names, [records[name]["integration_mean_s"] for name in names]
    )
    axes[3].bar(
        names, [records[name]["serialized_bytes"] / 1.0e6 for name in names]
    )
    axes[0].set(xlabel="range (m)", ylabel="mIoU", title="semantic mIoU")
    axes[1].set(xlabel="range (m)", ylabel="F1@50", title="instance F1@50")
    axes[2].set(ylabel="s/frame", title="map integration")
    axes[3].set(ylabel="MB", title="serialized map")
    for axis in axes[2:]:
        axis.tick_params(axis="x", labelrotation=35)
    for axis in axes:
        axis.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.suptitle(
        "KITTI-360 sequence 0000 paired 14-frame transfer: range-adaptive sampling"
    )
    figure.tight_layout()
    figure.savefig(output / "07_kitti360_range_adaptive_transfer.png", dpi=180)
    plt.close(figure)


def baseline_record() -> dict:
    aggregate = load_json(ROOT / "reports/latest/outdoor_semantickitti_v25/aggregate.json")
    methods = aggregate["sequence_macro"]
    result = {}
    for method in ("gmmap_v22", "rayfronts", "semantic_voxel"):
        if method not in methods:
            continue
        metrics = methods[method]["metrics"]
        result[method] = {
            key: metrics[key]["macro_mean"]
            for key in (
                "official_semantic_miou",
                "official_semantic_fmiou", "official_instance_miou",
                "official_instance_f1_25", "official_instance_f1_50",
                "official_instance_f1_75", "map_bytes",
                "map_integration_mean_s",
            ) if key in metrics
        }
    return result


def main() -> None:
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    available = {
        name: path for name, path in DEFAULT_RUNS.items()
        if (path / "scene_metrics.json").is_file()
    }
    if "v30 compact/lightweight" not in available:
        raise FileNotFoundError("validated v30 compact/lightweight run is missing")
    records = {name: scalar_record(path) for name, path in available.items()}
    kitti360_available = {
        name: path for name, path in KITTI360_TRANSFER_RUNS.items()
        if (path / "scene_metrics.json").is_file()
        and (path / "multiscale_kitti360.json").is_file()
    }
    kitti360_records = {
        name: kitti360_transfer_record(path)
        for name, path in kitti360_available.items()
    }
    continuous_path = Path(
        "/runs/semantickitti-v30-lightweight-compact-dev100/seq08/seed-0/continuous_map_metrics.json"
    )
    payload = {
        "schema_version": 2,
        "scope": "SemanticKITTI sequence 08 first 100 frames, seed 0; final-map retrospective reconstruction, not causal per-frame evaluation",
        "metric_definitions": {
            "semantic_miou": "fixed 19-class mean; absent classes contribute zero, matching official API",
            "semantic_macc": "mean recall over GT-present classes",
            "instance_f1": "one-to-one F1 at an IoU threshold, not ranked AP",
            "range_semantic_miou": "GT-present class diagnostic within each range, not fixed-19 headline",
        },
        "development": records,
        "public11_existing_baselines": baseline_record(),
        "continuous_observed_ray_diagnostic": (
            load_json(continuous_path) if continuous_path.is_file() else None
        ),
        "kitti360_range_adaptive_transfer": kitti360_records,
        "negative_controls": {
            "direct_track_surface_v28": "semantic-gated F1@50 0.1928; category-agnostic F1@50 0.0947",
            "batched_global_fusion_v29": "integration 0.4482 s/frame and F1@50 0.1861; not promoted",
            "proposal_clip_without_dense_structure": "near-zero mIoU; object proposals cannot replace stuff segmentation",
        },
    }
    save_json(args.output / "summary.json", payload)
    metric_figure(records, args.output)
    pareto_figure(records, args.output)
    range_figure(records, args.output)
    class_figure(records, args.output)
    pipeline_figure(args.output)
    ellipsoid_figure(available["v30 compact/lightweight"], args.output)
    if kitti360_records:
        kitti360_transfer_figure(kitti360_records, args.output)
    best = records["v30 compact/lightweight"]
    v26 = records["v26 organized/NARADIO"]
    v31 = records.get("v31 range-adaptive/NARADIO")
    v31_light = records.get("v31 range-adaptive/lightweight")
    v31_summary = (
        "The far-preserving v31 development point uses the same 512-wide "
        "virtual camera as v26 but quantizes only returns nearer than 20 m to "
        "256 angular bins. On the same sequence-08/100-frame NARADIO "
        f"condition it reaches semantic mIoU/f-mIoU "
        f"`{v31['semantic_miou']:.4f}/{v31['semantic_fmiou']:.4f}` and "
        f"instance mIoU/F1@25/F1@50 "
        f"`{v31['instance_miou']:.4f}/{v31['instance_f1_25']:.4f}/"
        f"{v31['instance_f1_50']:.4f}`. Its timing was collected while two "
        "public-sequence CPU jobs were active and is therefore excluded from "
        "isolated latency claims."
        if v31 is not None
        else "The optional v31 range-adaptive run is not present."
    )
    if v31_light is not None:
        v31_summary += (
            " With the lightweight frontend, however, v31 F1@50 is "
            f"`{v31_light['instance_f1_50']:.4f}` versus v30's "
            f"`{best['instance_f1_50']:.4f}` and its map is "
            f"`{v31_light['serialized_bytes']/1e6:.2f} MB` versus "
            f"`{best['serialized_bytes']/1e6:.2f} MB`; v31 is therefore not "
            "promoted as the lightweight main condition."
        )
    readme = f"""# Outdoor native GMMap v30 development report

This report freezes the current outdoor development result. It is **not a final
11-sequence table**: all v26--v30 ablations below use SemanticKITTI sequence 08,
the first 100 causal frames and seed 0. The existing public-11 RayFronts/v22
matrix remains a separate held-out reference in `summary.json`.

## Current result

The promoted development condition is `v30 compact/lightweight`: four unique
360-degree virtual sectors, 64 perspective raster rows (not exact LiDAR ring
preservation), 256 horizontal cells per
sector, range-conditioned small-Gaussian retention, native occupied/free GMMap,
low-dimensional semantic distributions, and conservative eSAM track evidence.
It reaches fixed-19 semantic mIoU/f-mIoU `{best['semantic_miou']:.4f}/{best['semantic_fmiou']:.4f}`
and instance mIoU/F1@25/F1@50 `{best['instance_miou']:.4f}/{best['instance_f1_25']:.4f}/{best['instance_f1_50']:.4f}`.
The earlier `.1300` semantic mIoU is the 15-present-class diagnostic, not the
official fixed-19 mean. F1@25/50/75 must not be called ranked AP. Evaluation uses
the final map projected back to scans, not causal per-frame predictions.

Relative to the 512-wide v26 representation, integration changes from
`{v26['integration_mean_s']:.3f}` to `{best['integration_mean_s']:.3f} s/frame`,
serialized map size from `{v26['serialized_bytes']/1e6:.2f}` to
`{best['serialized_bytes']/1e6:.2f} MB`, and component growth from
`{v26['component_growth_per_frame']:.0f}` to
`{best['component_growth_per_frame']:.0f}/frame`. This is a development Pareto
improvement, not evidence that the method already beats every baseline on all
public sequences.

{v31_summary}

## Architectural finding

The useful factorization is geometry-first and identity-late. Native GMMap
integrates organized LiDAR into anisotropic occupied/free support. Semantics are
sparse class evidence outside the native map. Unlike the indoor object table,
these evaluated outdoor maps retain no language embeddings, so arbitrary new
post-hoc text queries are not supported yet. SegFormer is a closed-set
Cityscapes structural prior. Category-agnostic eSAM masks form causal tracks, but their top-K
distribution only performs conservative core merging. The v28 experiment that
directly published every track on the Gaussian surface failed because eSAM also
tracks stuff and short-lived regions. Its semantic-gated/category-agnostic F1@50
was `.1928/.0947`, so it is retained only as a negative control.

## Runtime interpretation

Live SegFormer-B0 + keyframe OpenCLIP measured about `.063 s/frame` on the
100-frame v27 run. The compact CPU GMMap integrates in
`{best['integration_mean_s']:.3f} s/frame`; online instance association adds
`{best['online_instance_mean_s']:.3f} s/frame`. This is roughly 3.5 Hz end to end
before I/O and cached eSAM proposal generation, not a measured complete 10 Hz
pipeline. CUDA SPGF alone only gave a 10.5% total integration
gain because global R-tree fusion, lineage migration and semantic association
remain CPU-bound.

## Figures

- `01_dev_semantic_instance_metrics.png`: complete 100-frame development metrics.
- `02_accuracy_resource_pareto.png`: accuracy versus integration and bytes.
- `03_range_curves.png`: 0--10/10--20/20--40/40--80 m behavior.
- `04_per_class_semantic_iou.png`: exact class failures.
- `05_technical_pipeline.png`: online data flow and storage boundary.
- `06_ellipsoid_rows_xy.png`: first row occupied/free native ellipsoids; second
  row active local semantic sub-ellipsoids. The y axis is never inverted.
- `07_kitti360_range_adaptive_transfer.png`: fixed-512, fixed-256 and
  near-256/far-512 paired transfer. Fixed 256 is fastest/smallest but loses the
  40--80 m instance support; range-adaptive v31 restores the fixed-512 far
  result while reducing serialized bytes by about 9%.

## Reproduction

```bash
PYTHONPATH=src python scripts/run-semantickitti-outdoor-benchmark.py \\
  --config configs/benchmark/semantickitti_outdoor_v30_lightweight_compact_dev.json \\
  --runs-root /runs/semantickitti-v30-lightweight-compact-dev100 \\
  --sequence 8 --seed 0 --start 0 --end 100 --step 1 --methods gmmap \\
  --semantic-source cached \\
  --prediction-cache /runs/semantickitti-v27-hybrid-dev100/seq08/seed-0/frozen_predictions \\
  --instance-proposal-cache /runs/semantickitti-esam-fast/seq08 \\
  --num-threads 10 --skip-official-scripts

PYTHONPATH=src python scripts/generate-outdoor-native-v30-report.py
```
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
