#!/usr/bin/env python3
"""Generate the Downtown-only v18 cross-view corroboration gate report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V17 = Path(
    "/runs/tartanground-outdoor-view-consistency-v17-dev/Downtown/seed-0"
)
RUNS = {
    0.01: Path(
        "/runs/tartanground-outdoor-crossview-scale-001-dev/Downtown/seed-0"
    ),
    0.02: Path(
        "/runs/tartanground-outdoor-crossview-scale-002-dev/Downtown/seed-0"
    ),
    0.05: Path(
        "/runs/tartanground-outdoor-crossview-corroboration-v18-dev/Downtown/seed-0"
    ),
    0.10: Path(
        "/runs/tartanground-outdoor-crossview-scale-010-dev/Downtown/seed-0"
    ),
}
DIRECT_REGION = Path(
    "/runs/tartanground-v18-secondary-region-precheck/Downtown/seed-0"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/latest/outdoor_tartanground_v18_dev",
    )
    return parser.parse_args()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(run: Path):
    return read_json(run / "official_exact_gmmap/summary.json")["metrics"]


def savefig(figure, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def add_ellipse(axis, mean, covariance, color, alpha):
    covariance = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vector = vectors[:, order[0]]
    axis.add_patch(
        Ellipse(
            (mean[0], mean[2]),
            4.0 * np.sqrt(values[0]),
            4.0 * np.sqrt(values[1]),
            angle=np.degrees(np.arctan2(vector[1], vector[0])),
            facecolor=color,
            edgecolor=color,
            linewidth=0.2,
            alpha=alpha,
        )
    )


def covariance_upper(values):
    return np.asarray(
        [
            [values[0], values[1], values[2]],
            [values[1], values[3], values[4]],
            [values[2], values[4], values[5]],
        ]
    )


def set_ground_limits(axis, points):
    points = np.asarray(points, np.float64).reshape(-1, 3)
    finite = points[np.all(np.isfinite(points), axis=1)]
    if not len(finite):
        return
    low, high = np.percentile(finite[:, [0, 2]], (1.0, 99.0), axis=0)
    margin = np.maximum((high - low) * 0.05, 1.0)
    axis.set_xlim(low[0] - margin[0], high[0] + margin[0])
    axis.set_ylim(low[1] - margin[1], high[1] + margin[1])


def plot_sweep(summary, output):
    scales = np.asarray(sorted(RUNS))
    labels = ("miou", "fmiou", "accuracy")
    figure, axis = plt.subplots(figsize=(9, 5))
    for metric, title in zip(labels, ("mIoU", "frequency-weighted mIoU", "accuracy")):
        values = [summary["scales"][str(scale)][metric] for scale in scales]
        axis.plot(scales, values, marker="o", label=title)
        axis.axhline(summary["v17"][metric], linestyle="--", alpha=0.45)
    axis.set_xlabel("rank-2 corroboration scale")
    axis.set_ylabel("exact official metric")
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title("Downtown-only v18 gate; dashed lines are frozen v17")
    savefig(figure, output / "figures/01_scale_sweep.png")


def plot_per_class(v17, selected, output):
    label_payload = read_json(
        Path("/data/datasets/tartanground/Downtown/seg_label_clean.json")
    )
    names = sorted(label_payload["name_map"])
    delta = np.asarray(selected["per_class_iou"], np.float64) - np.asarray(
        v17["per_class_iou"], np.float64
    )
    order = np.argsort(np.nan_to_num(delta, nan=0.0))
    figure, axis = plt.subplots(figsize=(11, 8))
    colors = np.where(delta[order] >= 0.0, "tab:green", "tab:red")
    axis.barh(np.asarray(names)[order], delta[order], color=colors)
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("v18(.05) - v17 per-class IoU")
    axis.grid(axis="x", alpha=0.2)
    axis.set_title("Cross-view corroboration redistributes class error but fails joint gate")
    savefig(figure, output / "figures/02_per_class_delta.png")


def plot_qualitative(output):
    old = np.load(V17 / "official_exact_gmmap/official_aligned_prediction.npz")
    selected_run = RUNS[0.05]
    new = np.load(
        selected_run / "official_exact_gmmap/official_aligned_prediction.npz"
    )
    ellipsoids = np.load(selected_run / "raw_predictions/gmmap_ellipsoids.npz")
    modes = np.load(selected_run / "maps/gmmap/semantic_local_modes.npz")
    xyz = old["xyz"]
    take = np.linspace(0, len(xyz) - 1, min(len(xyz), 90000)).astype(np.int64)
    figure, axes = plt.subplots(2, 3, figsize=(20, 12))
    for axis, values, title in (
        (axes[0, 0], old["ground_truth"], "official ground truth"),
        (axes[0, 1], old["prediction"], "frozen v17"),
        (axes[0, 2], new["prediction"], "v18 scale .05"),
    ):
        axis.scatter(xyz[take, 0], xyz[take, 2], c=values[take], s=0.4, cmap="tab20")
        axis.set_title(title)
    changed = old["prediction"] != new["prediction"]
    changed_take = np.flatnonzero(changed)
    if len(changed_take):
        correct = new["prediction"][changed_take] == new["ground_truth"][changed_take]
        axes[1, 0].scatter(
            xyz[changed_take, 0],
            xyz[changed_take, 2],
            c=np.where(correct, 1.0, -1.0),
            cmap="coolwarm_r",
            vmin=-1,
            vmax=1,
            s=1.5,
        )
    axes[1, 0].set_title("changed aligned voxels: blue corrected / red incorrect")
    is_free = ellipsoids["is_free"].astype(bool)
    for index in np.flatnonzero(is_free)[:: max(1, np.count_nonzero(is_free) // 2500)]:
        add_ellipse(axes[1, 1], ellipsoids["means"][index], ellipsoids["covariances"][index], "0.6", 0.10)
    for index in np.flatnonzero(~is_free)[:: max(1, np.count_nonzero(~is_free) // 3500)]:
        add_ellipse(axes[1, 1], ellipsoids["means"][index], ellipsoids["covariances"][index], "tab:blue", 0.15)
    set_ground_limits(axes[1, 1], ellipsoids["means"])
    axes[1, 1].set_title("occupied blue / free gray native GMMap ellipsoids · 2σ")
    states = modes["states"]
    active = np.flatnonzero(states == 1) if np.issubdtype(states.dtype, np.number) else np.flatnonzero(states.astype(str) == "active")
    for index in active[:: max(1, len(active) // 3500)]:
        add_ellipse(
            axes[1, 2],
            modes["spatial_mode_means"][index],
            covariance_upper(modes["spatial_mode_covariance_upper"][index]),
            plt.cm.tab20(int(modes["class_ids"][index]) % 20),
            0.15,
        )
    set_ground_limits(axes[1, 2], modes["spatial_mode_means"][active])
    axes[1, 2].set_title("active top-1-born local-mode ellipsoids · 2σ")
    for axis in axes.flat:
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("world x")
        axis.set_ylabel("world z")
        axis.grid(alpha=0.1)
    savefig(figure, output / "figures/03_qualitative_and_ellipsoids.png")


def main():
    output = parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    v17 = metrics(V17)
    rows = {str(scale): metrics(run) for scale, run in RUNS.items()}
    direct = metrics(DIRECT_REGION)
    summary = {
        "scope": "Downtown development scene only; no held-out scene was read",
        "v17": {key: v17[key] for key in ("miou", "fmiou", "accuracy")},
        "scales": {
            scale: {
                key: row[key] for key in ("miou", "fmiou", "accuracy")
            }
            for scale, row in rows.items()
        },
        "direct_secondary_region_control": {
            key: direct[key] for key in ("miou", "fmiou", "accuracy")
        },
        "decision": "rejected: .05 adds +0.000103 mIoU but loses 0.001205 f-mIoU and 0.000316 accuracy; all other scales lose all three headline metrics",
        "registered_main": "v17",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    plot_sweep(summary, output)
    plot_per_class(v17, rows["0.05"], output)
    plot_qualitative(output)
    readme = """# TartanGround v18 cross-view corroboration — Downtown development gate

Rank-2 class evidence was allowed to update only a spatial mode previously born from causal rank-1 evidence. It could not create a mode, label free Gaussians, or carry an embedding. The registered `.01/.02/.05/.10` sweep used Downtown only.

The candidate is rejected. Scale `.05` changed exact mIoU from `0.119441` to `0.119545`, but frequency-weighted mIoU/accuracy fell from `0.756726/0.826037` to `0.755521/0.825720`; all other scales lost all three metrics. Direct rank-2 region creation was worse (`0.119207/0.746161/0.817526`). Frozen v17 remains the outdoor main condition, and no held-out scene is run for v18.

`figures/03_qualitative_and_ellipsoids.png` includes the requested occupied/free native ellipsoid row and active semantic local-mode ellipsoid row on the correct x-z ground plane.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
