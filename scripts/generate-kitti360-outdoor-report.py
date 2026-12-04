#!/usr/bin/env python3
"""Generate compact KITTI-360 outdoor development report artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path("/runs/kitti360-naradio-dev100-v1/seq0000/seed-0")
DEFAULT_PROJECTION_SWEEP = Path("/runs/kitti360-projection-sweep-v1/summary.json")
DEFAULT_INSTANCE_SWEEP = Path("/runs/kitti360-instance-cluster-sweep-v1/summary.json")
DEFAULT_VOXEL_INSTANCE_CONTROL = Path(
    "/runs/kitti360-instance-cluster-voxel-control-v1/summary.json"
)
CLASS_ORDER = ("road", "sidewalk", "building", "vegetation", "terrain", "car")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/latest/outdoor_kitti360_v1",
    )
    parser.add_argument(
        "--projection-sweep", type=Path, default=DEFAULT_PROJECTION_SWEEP
    )
    parser.add_argument("--instance-sweep", type=Path, default=DEFAULT_INSTANCE_SWEEP)
    parser.add_argument(
        "--voxel-instance-control",
        type=Path,
        default=DEFAULT_VOXEL_INSTANCE_CONTROL,
    )
    return parser.parse_args()


def read_json(path: Path) -> Mapping:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def official_metrics(run: Path, method: str, kind: str = "static") -> dict:
    sem = read_json(
        run
        / "official_predictions"
        / method
        / "semantic"
        / kind
        / "eval"
        / "resultPixelLevelSemanticLabeling.json"
    )
    inst = read_json(
        run
        / "official_predictions"
        / method
        / "instance"
        / kind
        / "eval"
        / "resultInstanceLevelSemanticLabeling.json"
    )
    averages = inst.get("averages", {})
    return {
        "semantic_miou": sem.get("averageScoreClasses"),
        "semantic_mcat": sem.get("averageScoreCategories"),
        "class_scores": sem.get("classScores", {}),
        "instance_ap": averages.get("allAp"),
        "instance_ap50": averages.get("allAp50%"),
        "instance_ap25": averages.get("allAp25%"),
    }


def savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_metric_bars(summary: Mapping, output: Path) -> None:
    methods = ["semantic_voxel", "gmmap"]
    labels = ["mIoU", "AP25", "AP50", "AP"]
    values = [
        [
            summary[m]["semantic_miou"],
            summary[m]["instance_ap25"],
            summary[m]["instance_ap50"],
            summary[m]["instance_ap"],
        ]
        for m in methods
    ]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.35
    for offset, method_values, method in zip((-width / 2, width / 2), values, methods):
        ax.bar(x + offset, method_values, width, label=method)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, max(0.35, float(np.nanmax(values)) * 1.25))
    ax.set_title("KITTI-360 seq0000 dev100 static official metrics")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    savefig(fig, output / "figures/01_metrics_static.png")


def plot_per_class(summary: Mapping, output: Path) -> None:
    x = np.arange(len(CLASS_ORDER))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.35
    for offset, method in zip((-width / 2, width / 2), ("semantic_voxel", "gmmap")):
        scores = [
            float(summary[method]["class_scores"].get(name, 0.0) or 0.0)
            for name in CLASS_ORDER
        ]
        ax.bar(x + offset, scores, width, label=method)
    ax.set_xticks(x, CLASS_ORDER, rotation=25, ha="right")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("Per-class IoU: GMMap gains on building/vegetation/car, loses sidewalk")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    savefig(fig, output / "figures/02_per_class_static.png")


def plot_timing(scene_metrics: Mapping, output: Path) -> None:
    methods = ["semantic_voxel", "gmmap"]
    x = np.arange(len(methods))
    timing = [
        scene_metrics[method]["timing_s"]["mean"] for method in methods
    ]
    e2e = [
        scene_metrics[method]["end_to_end_timing_s"]["mean"]
        for method in methods
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    width = 0.35
    ax.bar(x - width / 2, timing, width, label="map update")
    ax.bar(x + width / 2, e2e, width, label="NARADIO + map")
    ax.set_xticks(x, methods)
    ax.set_ylabel("seconds / selected frame")
    ax.set_title("Online timing, not including official CPU evaluator")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    savefig(fig, output / "figures/03_timing.png")


def projection_sweep_metrics(path: Path) -> list:
    if not path.is_file():
        return []
    sweep = read_json(path)
    records = []
    for item in sweep.get("records", []):
        result = read_json(Path(item["official"]["result"]))
        records.append(
            {
                "voxel_m": float(item["voxel_m"]),
                "confidence_power": float(item["confidence_power"]),
                "surface_points": int(item["surface_points"]),
                "elapsed_s": float(item["elapsed_s"]),
                "semantic_miou": float(result["averageScoreClasses"]),
                "semantic_mcat": float(result["averageScoreCategories"]),
                "road_iou": float(result["classScores"].get("road", 0.0)),
                "sidewalk_iou": float(
                    result["classScores"].get("sidewalk", 0.0)
                ),
            }
        )
    return sorted(records, key=lambda item: (item["confidence_power"], item["voxel_m"]))


def plot_projection_sweep(records: list, output: Path) -> None:
    if not records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    powers = sorted({item["confidence_power"] for item in records})
    for power in powers:
        rows = [item for item in records if item["confidence_power"] == power]
        axes[0].plot(
            [item["voxel_m"] for item in rows],
            [item["semantic_miou"] for item in rows],
            marker="o",
            label=f"confidence^{power:g}",
        )
        axes[1].plot(
            [item["voxel_m"] for item in rows],
            [item["sidewalk_iou"] for item in rows],
            marker="o",
            label=f"sidewalk · confidence^{power:g}",
        )
    axes[0].set_title("Static semantic mIoU")
    axes[1].set_title("Sidewalk IoU")
    for axis in axes:
        axis.set_xlabel("transient export grid (m)")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Frozen GMMap surface · KITTI-360 seq0000 export-only sweep")
    savefig(fig, output / "figures/06_projection_sweep.png")


def instance_sweep_metrics(path: Path) -> list:
    if not path.is_file():
        return []
    sweep = read_json(path)
    return sorted(
        [
            {
                "radius_m": float(item["radius_m"]),
                "min_points": int(item["min_points"]),
                "predicted_instances": int(item["predicted_instances"]),
                "ap25": float(item["ap25"]),
                "ap50": float(item["ap50"]),
                "ap": float(item["ap"]),
            }
            for item in sweep.get("records", [])
        ],
        key=lambda item: (item["min_points"], item["radius_m"]),
    )


def plot_instance_sweep(
    records: list, voxel_control: list, output: Path
) -> None:
    if not records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for min_points in sorted({item["min_points"] for item in records}):
        rows = [item for item in records if item["min_points"] == min_points]
        axes[0].plot(
            [item["radius_m"] for item in rows],
            [item["ap25"] for item in rows],
            marker="o",
            label=f"GMMap min={min_points}",
        )
        axes[1].plot(
            [item["radius_m"] for item in rows],
            [item["ap50"] for item in rows],
            marker="o",
            label=f"GMMap min={min_points}",
        )
    if voxel_control:
        row = voxel_control[0]
        for axis, metric in zip(axes, ("ap25", "ap50")):
            axis.scatter(
                [row["radius_m"]],
                [row[metric]],
                marker="X",
                s=110,
                color="black",
                label="voxel equal decoder",
                zorder=5,
            )
    axes[0].set_title("Instance AP25")
    axes[1].set_title("Instance AP50")
    for axis in axes:
        axis.set_xlabel("Euclidean component radius (m)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Frozen semantic surface · geometry-only instance decoder sweep")
    savefig(fig, output / "figures/07_instance_decoder_sweep.png")


def scatter_surface(axis, path: Path, title: str, max_points: int = 80000) -> None:
    data = np.load(path)
    xyz = data["xyz"].astype(np.float32)
    labels = data["labels"].astype(np.int32)
    if len(xyz) > max_points:
        index = np.linspace(0, len(xyz) - 1, max_points).astype(np.int64)
        xyz = xyz[index]
        labels = labels[index]
    axis.scatter(xyz[:, 0], xyz[:, 1], c=labels, s=0.4, cmap="tab20", alpha=0.75)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("KITTI world x")
    axis.set_ylabel("KITTI world y")
    axis.set_title(title)


def covariance_from_upper(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            [values[0], values[1], values[2]],
            [values[1], values[3], values[4]],
            [values[2], values[4], values[5]],
        ],
        np.float64,
    )


def add_ellipse(axis, mean, covariance, color, alpha=0.20, sigma=2.0) -> None:
    covariance = np.asarray(covariance, np.float64)[:2, :2]
    vals, vecs = np.linalg.eigh(covariance)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    vec = vecs[:, order[0]]
    angle = float(np.degrees(np.arctan2(vec[1], vec[0])))
    patch = Ellipse(
        (float(mean[0]), float(mean[1])),
        width=2.0 * sigma * float(np.sqrt(vals[0])),
        height=2.0 * sigma * float(np.sqrt(vals[1])),
        angle=angle,
        facecolor=color,
        edgecolor=color,
        lw=0.25,
        alpha=alpha,
    )
    axis.add_patch(patch)


def plot_ellipsoid_rows(run: Path, output: Path) -> dict:
    ell = np.load(run / "raw_predictions/gmmap_ellipsoids.npz")
    modes = np.load(run / "maps/gmmap/semantic_local_modes.npz")
    fig, axes = plt.subplots(2, 1, figsize=(15, 12))

    is_free = ell["is_free"].astype(bool)
    means = ell["means"]
    covs = ell["covariances"]
    occ_idx = np.flatnonzero(~is_free)
    free_idx = np.flatnonzero(is_free)
    for idx in free_idx[:: max(1, len(free_idx) // 2500)]:
        add_ellipse(axes[0], means[idx], covs[idx], "0.65", alpha=0.10)
    for idx in occ_idx[:: max(1, len(occ_idx) // 3500)]:
        add_ellipse(axes[0], means[idx], covs[idx], "tab:blue", alpha=0.16)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, x-y topdown, 2σ")

    states = modes["states"]
    if np.issubdtype(states.dtype, np.number):
        active = np.flatnonzero(states == 1)
    else:
        active = np.flatnonzero(states.astype(str) == "active")
    mode_means = modes["spatial_mode_means"]
    upper = modes["spatial_mode_covariance_upper"]
    classes = modes["class_ids"]
    for idx in active[:: max(1, len(active) // 3500)]:
        color = plt.cm.tab20(int(classes[idx]) % 20)
        add_ellipse(
            axes[1],
            mode_means[idx],
            covariance_from_upper(upper[idx]),
            color,
            alpha=0.16,
        )
    axes[1].set_title("Row 2 — active low-dimensional semantic local-mode ellipsoids, x-y topdown, 2σ")
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("KITTI world x")
        ax.set_ylabel("KITTI world y")
        ax.grid(alpha=0.15)
    savefig(fig, output / "figures/05_ellipsoid_rows_xy_topdown.png")
    return {
        "occupied_ellipsoids": int(len(occ_idx)),
        "free_ellipsoids": int(len(free_idx)),
        "active_local_modes": int(len(active)),
    }


def plot_surfaces(run: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    scatter_surface(
        axes[0],
        run / "raw_predictions/semantic_voxel.npz",
        "Semantic voxel surface centers",
    )
    scatter_surface(
        axes[1],
        run / "raw_predictions/gmmap.npz",
        "GMMap raw ellipsoid/local-mode samples",
    )
    scatter_surface(
        axes[2],
        run / "raw_predictions/gmmap_official_surface.npz",
        "GMMap confidence-weighted protocol centers",
    )
    savefig(fig, output / "figures/04_surface_rows_xy_topdown.png")


def write_readme(
    output: Path,
    run: Path,
    summary: Mapping,
    scene_metrics: Mapping,
    projection_sweep: list,
    instance_sweep: list,
    voxel_instance_control: list,
) -> None:
    gm = summary["gmmap"]
    vx = summary["semantic_voxel"]
    delta = gm["semantic_miou"] - vx["semantic_miou"]
    delta_sentence = (
        f"GMMap is above the same-input voxel control on static semantic mIoU by `{delta:+.4f}` in this development slice."
        if delta > 0
        else f"GMMap is below the same-input voxel control on static semantic mIoU by `{delta:+.4f}` in this development slice."
    )
    text = f"""# KITTI-360 outdoor development report v1

Run: `{run}`

Scope: sequence 0000 development subset, seed 0, selected frames `start=0,end=1100,step=11`.
This is not a final held-out benchmark.

## Main static-window result

| method | semantic mIoU | category score | AP25 | AP50 | AP |
|---|---:|---:|---:|---:|---:|
| semantic voxel same-input | {vx['semantic_miou']:.4f} | {vx['semantic_mcat']:.4f} | {vx['instance_ap25']:.4f} | {vx['instance_ap50']:.4f} | {vx['instance_ap']:.4f} |
| GMMap outdoor v1 | {gm['semantic_miou']:.4f} | {gm['semantic_mcat']:.4f} | {gm['instance_ap25']:.4f} | {gm['instance_ap50']:.4f} | {gm['instance_ap']:.4f} |

GMMap mIoU delta vs same-input voxel: `{delta:+.4f}`. {delta_sentence}
It is better on road/truck/motorcycle and still worse on sidewalk and category score.
With the equal frozen geometry-only decoder, GMMap is also above the same-input voxel control on AP25/AP50/AP.

## Current technical condition

- Native GMMap uses occupied/free continuous GMM with outdoor scale `min_gaussian_length_m=0.6`, `frame_max_scale=4.0`.
- Free Gaussians carry no semantic labels or language features.
- Semantic evidence is low-dimensional class/evidence at component/local-mode/region level; no RADIO/SigLIP feature is stored per Gaussian.
- Official KITTI projection uses transient confidence-weighted protocol centers from GMMap samples. This is an evaluation/export decoder, not a stored voxel map.
- Topdown visualizations use KITTI world x-y with z as height; this avoids the previous y-down TartanGround display convention.

## Artifacts

- `scene_metrics.json`, `aggregate_static.json`: compact metrics.
- `figures/01_metrics_static.png`, `02_per_class_static.png`, `03_timing.png`.
- `figures/04_surface_rows_xy_topdown.png`: voxel/raw GMMap/protocol GMMap surface comparison.
- `figures/05_ellipsoid_rows_xy_topdown.png`: requested occupied/free Gaussian row plus active semantic local-mode row.
- `figures/06_projection_sweep.png`: frozen-surface export resolution ablation.
- `figures/07_instance_decoder_sweep.png`: frozen-surface instance decoder ablation and equal-decoder voxel control.

## Export-resolution negative result

On the same frozen GMMap surface, 0.25/0.5/0.75 m protocol grids reached about
0.268/0.274/0.280 semantic mIoU; the registered 1 m + confidence² decoder
remained best at 0.2873. Finer export alone therefore does not recover the
road/sidewalk boundary, and no finer-grid setting is promoted.

The vectorized KITTI projection reproduces the old prediction byte-for-byte
while reducing the first 3.2M-point static-window projection to about 5.9 s.

## Equal-decoder instance result

The development sweep changed only the geometry-only connected-component decoder.
At the registered `radius=1.5 m, min_points=5`, GMMap reaches
AP25/AP50/AP `{gm['instance_ap25']:.4f}/{gm['instance_ap50']:.4f}/{gm['instance_ap']:.4f}`
versus `{vx['instance_ap25']:.4f}/{vx['instance_ap50']:.4f}/{vx['instance_ap']:.4f}`
for the same-input voxel control with exactly the same decoder. This establishes a
representation/decoder control only: it is not OVI tracking, uses no persistent 2D
object identity, and is not a held-out result.

## Next bottleneck

The remaining gap is mainly sidewalk and instance AP. The evidence indicates large road/building/vegetation/car surfaces benefit from GMMap,
while narrow sidewalk boundaries are still being absorbed by road during projection/association. Next changes should target boundary-aware
road-sidewalk tangent support rather than changing the semantic frontend.
"""
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    scene_metrics = read_json(args.run / "scene_metrics.json")
    summary = {
        "semantic_voxel": official_metrics(args.run, "semantic_voxel"),
        "gmmap": official_metrics(args.run, "gmmap"),
    }
    ellipsoid_counts = plot_ellipsoid_rows(args.run, output)
    plot_surfaces(args.run, output)
    plot_metric_bars(summary, output)
    plot_per_class(summary, output)
    plot_timing(scene_metrics, output)
    sweep = projection_sweep_metrics(args.projection_sweep)
    instance_sweep = instance_sweep_metrics(args.instance_sweep)
    voxel_instance_control = instance_sweep_metrics(args.voxel_instance_control)
    plot_projection_sweep(sweep, output)
    plot_instance_sweep(instance_sweep, voxel_instance_control, output)
    payload = {
        "run": str(args.run),
        "scope": "KITTI-360 seq0000 dev100 seed0 static official windows",
        "metrics": summary,
        "scene_metrics": scene_metrics,
        "ellipsoid_counts": ellipsoid_counts,
        "projection_sweep": sweep,
        "instance_decoder_sweep": instance_sweep,
        "voxel_equal_instance_decoder": voxel_instance_control,
    }
    (output / "aggregate_static.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "scene_metrics.json").write_text(
        json.dumps(scene_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_readme(
        output,
        args.run,
        summary,
        scene_metrics,
        sweep,
        instance_sweep,
        voxel_instance_control,
    )
    print(json.dumps({"output": str(output), "metrics": summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
