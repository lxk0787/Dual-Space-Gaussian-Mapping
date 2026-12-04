#!/usr/bin/env python3
"""Generate compact v19 KITTI-360 development plots from frozen artifacts."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/data/external/kitti360Scripts"]
from gmmapro.evaluation.kitti360 import (
    discover_windows,
    read_window_points,
)  # noqa: E402

BASE = Path("/runs/kitti360-v17-dev/semantic-ablation-v1/strong/seq0000/seed-0")
V19 = Path("/runs/kitti360-v19-dev/parent-surface/seq0000/seed-0")
OUTPUT = ROOT / "reports/latest/outdoor_kitti360_v19_dev"


def scatter(axis, xyz, values, title, cmap="tab20"):
    step = max(1, len(xyz) // 180_000)
    axis.scatter(
        xyz[::step, 0],
        xyz[::step, 1],
        c=values[::step],
        s=0.25,
        cmap=cmap,
        rasterized=True,
    )
    axis.set(title=title, xlabel="world x [m]", ylabel="world y [m]")
    axis.set_aspect("equal", adjustable="box")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ellipsoids = np.load(V19 / "raw_predictions/gmmap_ellipsoids.npz")
    means = ellipsoids["means"]
    covariance = ellipsoids["covariances"]
    free = ellipsoids["is_free"].astype(bool)
    for window in discover_windows(Path("/data/datasets/kitti360"), 0, "train"):
        if (
            window.kind != "static"
            or window.end_frame < 22
            or window.start_frame > 1056
        ):
            continue
        gt = read_window_points(window.path)
        if not len(gt["xyz"]):
            continue
        stem = window.prediction_stem
        old = np.load(BASE / f"official_predictions/gmmap/semantic/static/{stem}.npy")
        new = np.load(V19 / f"official_predictions/gmmap/semantic/static/{stem}.npy")
        fig, axes = plt.subplots(4, 2, figsize=(14, 21))
        scatter(axes[0, 0], gt["xyz"], gt["semantic"], "GT semantic")
        scatter(axes[0, 1], gt["xyz"], old, "v17 strong graph")
        scatter(axes[1, 0], gt["xyz"], new, "v19 native-parent support")
        change = np.zeros(len(new), np.uint8)
        valid = gt["semantic"] > 0
        change[valid & (old != gt["semantic"]) & (new == gt["semantic"])] = 1
        change[valid & (old == gt["semantic"]) & (new != gt["semantic"])] = 2
        scatter(
            axes[1, 1],
            gt["xyz"],
            change,
            "change: green improved · red regressed",
            ListedColormap(["0.85", "tab:green", "tab:red"]),
        )
        low, high = np.percentile(gt["xyz"][:, :2], (0.25, 99.75), axis=0)
        local = np.all((means[:, :2] >= low - 5) & (means[:, :2] <= high + 5), axis=1)
        for axis, mask, color, title, maximum in (
            (axes[2, 0], ~free, "tab:blue", "occupied Gaussian ellipsoids · 2σ", 1200),
            (axes[2, 1], free, "0.45", "free Gaussian ellipsoids · 2σ", 900),
        ):
            indices = np.flatnonzero(mask & local)
            indices = indices[:: max(1, len(indices) // maximum)]
            patches = []
            for index in indices:
                values, vectors = np.linalg.eigh(covariance[index, :2, :2])
                order = np.argsort(values)[::-1]
                values = np.maximum(values[order], 0.0)
                vector = vectors[:, order[0]]
                patches.append(
                    Ellipse(
                        means[index, :2],
                        4 * np.sqrt(values[0]),
                        4 * np.sqrt(values[1]),
                        angle=np.degrees(np.arctan2(vector[1], vector[0])),
                    )
                )
            axis.add_collection(
                PatchCollection(
                    patches, facecolor=color, edgecolor=color, alpha=0.28, linewidth=0.1
                )
            )
            axis.set(
                xlim=(low[0], high[0]),
                ylim=(low[1], high[1]),
                xlabel="world x [m]",
                ylabel="world y [m]",
                title=title,
            )
            axis.set_aspect("equal")
        old_missing = old == 0
        new_missing = new == 0
        scatter(
            axes[3, 0], gt["xyz"], old_missing.astype(np.uint8), "v17 unlabeled support"
        )
        scatter(
            axes[3, 1], gt["xyz"], new_missing.astype(np.uint8), "v19 unlabeled support"
        )
        fig.tight_layout()
        fig.savefig(OUTPUT / f"{stem}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
