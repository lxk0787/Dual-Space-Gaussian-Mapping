#!/usr/bin/env python3
"""Generate the Downtown-only semantic-region development report.

The report intentionally separates exact RayFronts metrics from the project's
legacy grid diagnostic.  It also records interrupted attempts instead of
silently dropping them.  The converted TartanGround world basis is RDF, so all
top-down figures use x-z; height would be -y.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from typing import Any, Mapping

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


TOP1 = Path(
    "/runs/tartanground-outdoor-region-v3-independent-seed-top1/"
    "Downtown/seed-0"
)
TOP2 = Path(
    "/runs/tartanground-outdoor-region-v4-top2-seedonly-fast3/"
    "Downtown/seed-0"
)
RAYFRONTS = Path(
    "/runs/rayfronts-official-naradio-depth100/TartanAirDataset/Downtown"
)
REPLAYS = TOP2.parents[1]
METRICS = ("miou", "fmiou", "accuracy")
DISPLAY = {"miou": "mIoU", "fmiou": "frequency-weighted mIoU", "accuracy": "accuracy"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/latest/outdoor_tartanground_v4_dev"),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def exact(run: Path) -> dict[str, Any]:
    payload = read_json(run / "official_exact_gmmap" / "summary.json")
    return {
        **{key: float(payload["metrics"][key]) for key in METRICS},
        "per_class_iou": payload["metrics"]["per_class_iou"],
        "prediction_voxels": int(payload["prediction_voxels"]),
        "prediction_sha256": payload["artifacts"]["prediction"]["sha256"],
        "ground_truth_sha256": payload["artifacts"]["ground_truth"]["sha256"],
    }


def rayfronts() -> dict[str, float]:
    with (RAYFRONTS / "semseg_final_summary_results.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        row = next(csv.DictReader(stream))
    return {
        "miou": float(row["miou"]),
        "fmiou": float(row["fmiou"]),
        "accuracy": float(row["acc"]),
    }


def gmmap_stats(run: Path) -> dict[str, Any]:
    method = read_json(run / "scene_metrics.json")["methods"]["gmmap"]
    return {
        "timing_s": method["timing_s"],
        "end_to_end_timing_s": method["end_to_end_timing_s"],
        "memory_bytes": method["memory_bytes"],
        "serialized_bytes": method["serialized_bytes"],
        "statistics": method["statistics"],
    }


def save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def scatter(axis: plt.Axes, xyz: np.ndarray, labels: np.ndarray, title: str) -> None:
    stride = max(1, len(xyz) // 100_000)
    axis.scatter(
        xyz[::stride, 0], xyz[::stride, 2], c=labels[::stride],
        cmap="tab20", s=0.8, rasterized=True,
    )
    axis.set_title(title)
    axis.set_xlabel("right = world x [m]")
    axis.set_ylabel("forward = world z [m]")
    axis.set_aspect("equal")


def covariance_from_upper(upper: np.ndarray) -> np.ndarray:
    upper = np.asarray(upper, np.float64)
    result = np.zeros((len(upper), 3, 3), np.float64)
    result[:, 0, 0], result[:, 0, 1], result[:, 0, 2] = upper[:, 0], upper[:, 1], upper[:, 2]
    result[:, 1, 0], result[:, 1, 1], result[:, 1, 2] = upper[:, 1], upper[:, 3], upper[:, 4]
    result[:, 2, 0], result[:, 2, 1], result[:, 2, 2] = upper[:, 2], upper[:, 4], upper[:, 5]
    return result


def add_ellipse(
    axis: plt.Axes,
    mean: np.ndarray,
    covariance: np.ndarray,
    color: Any,
    alpha: float,
) -> None:
    indices = np.asarray([0, 2])
    mean_2d = np.asarray(mean, np.float64)[indices]
    covariance_2d = np.asarray(covariance, np.float64)[np.ix_(indices, indices)]
    values, vectors = np.linalg.eigh(covariance_2d)
    values = np.maximum(values, 0.0)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    axis.add_patch(
        Ellipse(
            mean_2d,
            4.0 * np.sqrt(values[1]),
            4.0 * np.sqrt(values[0]),
            angle=angle,
            fill=False,
            linewidth=0.35,
            alpha=alpha,
            color=color,
        )
    )


def deterministic_subset(count: int, maximum: int) -> np.ndarray:
    if count <= maximum:
        return np.arange(count)
    return np.linspace(0, count - 1, maximum).astype(np.int64)


def view_counts(view_masks: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(view_masks).view(np.uint8)
    return np.unpackbits(contiguous.reshape(-1, 8), axis=1).sum(axis=1)


def plot_metrics(payload: Mapping[str, Any], output: Path) -> None:
    methods = ("official RayFronts NARADIO", "GMMap top-1 control", "GMMap isolated top-2 seeds")
    records = (payload["rayfronts"], payload["top1"], payload["top2"])
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric in zip(axes, METRICS):
        values = [record[metric] for record in records]
        bars = axis.bar(np.arange(3), values, color=("0.55", "tab:green", "tab:orange"))
        axis.set_xticks(np.arange(3), methods, rotation=18, ha="right")
        axis.set_title(DISPLAY[metric])
        axis.set_ylim(0.0, max(values) * 1.18)
        axis.bar_label(bars, fmt="%.4f", fontsize=8)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Downtown development gate · exact official RayFronts evaluator · 100 m")
    save(figure, output / "01_exact_metrics.png")


def plot_cost(payload: Mapping[str, Any], output: Path) -> None:
    top1, top2 = payload["top1_stats"], payload["top2_stats"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    timing = [top1["timing_s"]["mean"], top2["timing_s"]["mean"]]
    bytes_mib = [
        top1["serialized_bytes"]["total_serialized"] / 2**20,
        top2["serialized_bytes"]["total_serialized"] / 2**20,
    ]
    labels = ("top-1 control", "top-2 seed-only")
    first = axes[0].bar(labels, timing, color=("tab:green", "tab:orange"))
    axes[0].bar_label(first, fmt="%.3f s")
    axes[0].set_title("GMMap backend latency / selected frame")
    second = axes[1].bar(labels, bytes_mib, color=("tab:green", "tab:orange"))
    axes[1].bar_label(second, fmt="%.2f MiB")
    axes[1].set_title("True serialized map + low-dimensional semantic records")
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    save(figure, output / "02_latency_and_bytes.png")


def plot_class_delta(payload: Mapping[str, Any], output: Path) -> None:
    first = np.asarray([np.nan if value is None else value for value in payload["top1"]["per_class_iou"]])
    second = np.asarray([np.nan if value is None else value for value in payload["top2"]["per_class_iou"]])
    delta = second - first
    finite = np.flatnonzero(np.isfinite(delta) & (np.abs(delta) > 1.0e-12))
    order = finite[np.argsort(delta[finite])]
    figure, axis = plt.subplots(figsize=(11, max(5, 0.35 * len(order))))
    colors = ["tab:red" if delta[index] < 0 else "tab:green" for index in order]
    axis.barh(np.arange(len(order)), delta[order], color=colors)
    axis.set_yticks(np.arange(len(order)), [f"class {index}" for index in order])
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("exact IoU delta: top-2 seed-only minus top-1")
    axis.set_title("Only classes changed by isolated rank-2 evidence")
    save(figure, output / "03_per_class_delta.png")


def plot_lifecycle(payload: Mapping[str, Any], output: Path) -> None:
    stats = payload["top2_stats"]["statistics"]
    keys = (
        "semantic_region_seed_candidates",
        "semantic_region_seed_candidates_prefiltered",
        "semantic_region_seeds_created",
        "semantic_region_seeds_updated",
        "semantic_region_seeds_evicted",
        "semantic_region_seeds",
        "semantic_region_seed_memberships",
        "semantic_regions_committed",
    )
    labels = (
        "raw candidates", "pre-filtered", "created", "updated", "evicted",
        "serialized seeds", "eligible memberships", "committed regions",
    )
    values = [stats[key] for key in keys]
    figure, axis = plt.subplots(figsize=(12, 6))
    bars = axis.barh(np.arange(len(keys)), values, color="tab:purple")
    axis.set_yticks(np.arange(len(keys)), labels)
    axis.set_xscale("log")
    axis.bar_label(bars, labels=[f"{value:,}" for value in values], padding=3, fontsize=8)
    axis.set_title("Rank-2 seed lifecycle: large archive, very small eligible subset")
    axis.set_xlabel("count (log scale)")
    save(figure, output / "04_seed_lifecycle.png")


def plot_surfaces(output: Path) -> None:
    first = np.load(TOP1 / "official_exact_gmmap" / "official_aligned_prediction.npz")
    second = np.load(TOP2 / "official_exact_gmmap" / "official_aligned_prediction.npz")
    figure, axes = plt.subplots(1, 3, figsize=(20, 6))
    scatter(axes[0], first["xyz"], first["ground_truth"], "official 1 m GT")
    scatter(axes[1], first["xyz"], first["prediction"], "top-1 control")
    scatter(axes[2], second["xyz"], second["prediction"], "isolated top-2 seed-only")
    figure.suptitle("True x-z top-down view (RDF world; height is -y)")
    save(figure, output / "scenes" / "Downtown" / "05_exact_surface_topdown.png")


def plot_ellipsoids(output: Path) -> dict[str, int]:
    ellipsoids = np.load(TOP2 / "raw_predictions" / "gmmap_ellipsoids.npz")
    modes = np.load(TOP2 / "maps" / "gmmap" / "semantic_local_modes.npz")
    seeds = np.load(TOP2 / "maps" / "gmmap" / "semantic_region_seeds.npz")
    is_free = ellipsoids["is_free"].astype(bool)
    active = modes["states"] == 1
    eligible = (seeds["observations"] >= 8) & (view_counts(seeds["view_masks"]) >= 2)
    mode_covariance = covariance_from_upper(modes["spatial_mode_covariance_upper"])
    seed_covariance = covariance_from_upper(seeds["spatial_mode_covariance_upper"])
    figure, axes = plt.subplots(3, 1, figsize=(15, 17))
    for index in deterministic_subset(len(is_free), 4_000):
        add_ellipse(
            axes[0], ellipsoids["means"][index], ellipsoids["covariances"][index],
            "0.65" if is_free[index] else "tab:blue", 0.45,
        )
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2σ")
    mode_indices = np.flatnonzero(active)
    mode_indices = mode_indices[deterministic_subset(len(mode_indices), 5_000)]
    colors = plt.get_cmap("tab20")
    for index in mode_indices:
        add_ellipse(
            axes[1], modes["spatial_mode_means"][index], mode_covariance[index],
            colors(int(modes["class_ids"][index]) % 20), 0.50,
        )
    axes[1].set_title("Row 2 — active top-1 class-conditioned local modes, 2σ")
    seed_indices = np.flatnonzero(eligible)
    seed_indices = seed_indices[deterministic_subset(len(seed_indices), 5_000)]
    for index in seed_indices:
        add_ellipse(
            axes[2], seeds["spatial_mode_means"][index], seed_covariance[index],
            colors(int(seeds["class_ids"][index]) % 20), 0.65,
        )
    axes[2].set_title("Row 3 — multi-view eligible rank-2 semantic seed sub-ellipsoids, 2σ")
    for axis in axes:
        axis.autoscale()
        axis.set_aspect("equal")
        axis.set_xlabel("right = world x [m]")
        axis.set_ylabel("forward = world z [m]")
    save(figure, output / "scenes" / "Downtown" / "06_native_modes_and_seed_ellipsoids.png")
    return {
        "occupied": int(np.count_nonzero(~is_free)),
        "free": int(np.count_nonzero(is_free)),
        "active_local_modes": int(np.count_nonzero(active)),
        "serialized_region_seeds": int(len(eligible)),
        "eligible_region_seeds": int(np.count_nonzero(eligible)),
    }


def copy_audit(output: Path) -> None:
    audit = output / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    for name, run in (("top1", TOP1), ("top2", TOP2)):
        for filename in ("resolved_config.json", "manifest.json", "scene_metrics.json"):
            shutil.copy2(run / filename, audit / f"{name}_{filename}")
        shutil.copy2(
            run / "official_exact_gmmap" / "summary.json",
            audit / f"{name}_official_exact.json",
        )
    for replay in sorted(REPLAYS.glob("replay-*/summary.json")):
        shutil.copy2(replay, audit / f"{replay.parent.name}_summary.json")


def main() -> None:
    options = parse_args()
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "scope": "Downtown development scene only; seed 0; not a final table",
        "protocol": "RayFronts exact 100 m, round-to-grid, k=5, frames 0:1125:11",
        "coordinate_display": "RDF world; x=right, y=down, z=forward; topdown=x-z; height=-y",
        "rayfronts": rayfronts(),
        "top1": exact(TOP1),
        "top2": exact(TOP2),
        "top1_stats": gmmap_stats(TOP1),
        "top2_stats": gmmap_stats(TOP2),
    }
    payload["delta_top2_minus_top1"] = {
        key: payload["top2"][key] - payload["top1"][key] for key in METRICS
    }
    failures = [
        {
            "run": str(REPLAYS.parent / "tartanground-outdoor-region-v4-top2-seedonly"),
            "status": "interrupted",
            "reason": "global per-cell seed-budget scans made integration O(number of seeds squared)",
        },
        {
            "run": str(REPLAYS.parent / "tartanground-outdoor-region-v4-top2-seedonly-fast"),
            "status": "interrupted",
            "reason": "budget batching fixed one scan but parent lineage and committed-seed queries remained global",
        },
        {
            "run": str(REPLAYS.parent / "tartanground-outdoor-region-v4-top2-seedonly-fast2"),
            "status": "interrupted",
            "reason": "unbounded radius graph and remaining global parent lookup still scaled poorly",
        },
    ]
    plot_metrics(payload, output)
    plot_cost(payload, output)
    plot_class_delta(payload, output)
    plot_lifecycle(payload, output)
    plot_surfaces(output)
    payload["ellipsoid_counts"] = plot_ellipsoids(output)
    (output / "development_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "failures.json").write_text(
        json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    copy_audit(output)
    delta = payload["delta_top2_minus_top1"]
    top1, top2 = payload["top1"], payload["top2"]
    stats = payload["top2_stats"]
    readme = f"""# TartanGround outdoor semantic regions v4 — development gate

This is **Downtown only, seed 0**, using the exact official RayFronts 100 m
surface evaluator. It is a development diagnosis, not a multi-scene main table.

| condition | mIoU | frequency-weighted mIoU | accuracy |
|---|---:|---:|---:|
| official RayFronts NARADIO | {payload['rayfronts']['miou']:.6f} | {payload['rayfronts']['fmiou']:.6f} | {payload['rayfronts']['accuracy']:.6f} |
| GMMap top-1 control | {top1['miou']:.6f} | {top1['fmiou']:.6f} | {top1['accuracy']:.6f} |
| GMMap isolated top-2 seed-only | {top2['miou']:.6f} | {top2['fmiou']:.6f} | {top2['accuracy']:.6f} |
| top-2 minus top-1 | {delta['miou']:+.6f} | {delta['fmiou']:+.6f} | {delta['accuracy']:+.6f} |

The top-1 control is byte-for-byte metric-identical to the selected v3
prediction, proving the independent region archive does not perturb causal
parent evidence or local-mode identity. Rank-2 evidence is a negative result:
it changes only 473 aligned labels and slightly reduces all three exact metrics.
Most committed rank-2 support is assigned to pillar/scaffolding, yet those
classes gain no true positives. Geometry consensus cannot repair a
systematically wrong 2D class hypothesis.

Performance is now bounded rather than quadratic: mean backend time is
`{stats['timing_s']['mean']:.3f} s/frame` (P95 `{stats['timing_s']['p95']:.3f}`),
but the seed-only condition serializes
`{stats['serialized_bytes']['total_serialized'] / 2**20:.2f} MiB` versus
`{payload['top1_stats']['serialized_bytes']['total_serialized'] / 2**20:.2f} MiB`
for top-1. Only 2,244 of 419,260 serialized seeds meet the same multi-view
eligibility gate used by online decode; replay loading only those records is
elementwise identical to the online surface. This motivates eligibility-first
compaction if the seed archive is retained.

The `hierarchical_density` replay and local residual override margin sweep
(`0/.05/.10/.20`) are also negative. The former lowers proxy mIoU; the latter
changes at most one surface label because the coarse parent sample grid rarely
falls inside a tight seed covariance.

## Figures

- `01_exact_metrics.png`: official exact metric comparison.
- `02_latency_and_bytes.png`: runtime and true serialized bytes.
- `03_per_class_delta.png`: every class changed by rank-2 evidence.
- `04_seed_lifecycle.png`: candidate/eviction/eligibility funnel.
- `scenes/Downtown/05_exact_surface_topdown.png`: corrected **x-z** top-down
  surface view. TartanGround RDF uses `y=down`; height is `-y`.
- `scenes/Downtown/06_native_modes_and_seed_ellipsoids.png`: requested three
  rows: occupied/free native ellipsoids, active top-1 local modes, and eligible
  rank-2 seed sub-ellipsoids.

`failures.json` retains all three interrupted performance attempts. Compact
resolved configs, manifests, exact summaries and replay summaries are under
`audit/`; raw frames, maps and predictions remain under `/runs`.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
