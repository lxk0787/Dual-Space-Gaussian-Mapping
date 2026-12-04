#!/usr/bin/env python3
"""Fixed-frame GT/10m/80m diagnostic with occupied/free/local ellipsoid rows."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
import numpy as np

from gmmapro.evaluation.semantic_kitti import remap_official, OFFICIAL_CLASS_NAMES
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/ellipsoid_system_review/outdoor_upgrade"
BASE = Path("/runs/semantickitti-v30-lightweight-compact-dev100/seq08/seed-0")
NEW = Path("/runs/semantickitti-v33-range-evidence-lightweight-dev100/seq08/seed-0")


def packed(run, frame):
    return run / f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"


def colors(raw):
    labels = remap_official(raw)
    color = plt.cm.tab20((labels - 1).clip(0) / 19)
    color[labels == 0] = (.78, .78, .78, .32)
    return color


def instance_colors(instances, gt):
    """Visualization-only color matching; never changes predicted IDs."""
    result = np.tile(np.array([.75, .75, .75, .22]), (len(instances), 1))
    for instance_id in np.unique(instances):
        if not instance_id:
            continue
        selection = instances == instance_id
        labels, counts = np.unique(gt[selection], return_counts=True)
        valid = labels != 0
        if np.any(valid):
            best = int(labels[valid][np.argmax(counts[valid])])
            result[selection] = plt.cm.tab20((best * 7 % 20) / 19)
        else:
            result[selection] = (.75, .1, .18, 1)
    return result


def draw_ellipses(axis, means, covariance, selection, color, budget=500):
    indices = np.flatnonzero(selection)
    if len(indices) > budget:
        indices = indices[np.linspace(0, len(indices) - 1, budget, dtype=int)]
    for index in indices:
        values, vectors = np.linalg.eigh(covariance[index, :2, :2])
        values = np.maximum(values, 1e-8)
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        rgb = color[index] if np.ndim(color) == 2 else color
        axis.add_patch(Ellipse(means[index, :2], 4 * np.sqrt(values[1]), 4 * np.sqrt(values[0]), angle=angle, fc=rgb, ec=rgb, alpha=.3, lw=.3))
    return len(indices), int(np.count_nonzero(selection))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--current", type=Path, default=NEW)
    parser.add_argument(
        "--geometry-source",
        type=Path,
        help=(
            "Run containing frozen ellipsoid/local-mode geometry. Defaults to "
            "--current; use this when --current is an offline decode without maps."
        ),
    )
    parser.add_argument("--baseline-name", default="10m evidence")
    parser.add_argument("--current-name", default="80m evidence")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    geometry_source = args.current if args.geometry_source is None else args.geometry_source
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path("/data/datasets/semantic_kitti"), sequence=8, start=0, end=100, max_depth_m=80))
    ellipsoids = np.load(
        geometry_source / "raw_predictions/gmmap_ellipsoids.npz", allow_pickle=False
    )
    modes = np.load(
        geometry_source / "maps/gmmap/semantic_local_modes.npz", allow_pickle=False
    )
    upper = modes["spatial_mode_covariance_upper"]
    mode_cov = np.zeros((len(upper), 3, 3), np.float64)
    mode_cov[:, 0, 0], mode_cov[:, 0, 1], mode_cov[:, 0, 2], mode_cov[:, 1, 1], mode_cov[:, 1, 2], mode_cov[:, 2, 2] = upper.T
    mode_cov[:, 1, 0], mode_cov[:, 2, 0], mode_cov[:, 2, 1] = upper[:, 1], upper[:, 2], upper[:, 4]
    records = []
    for frame in (0, 99):
        scan = dataset.read_scan(frame)
        gt_packed = dataset.read_packed_labels(frame)
        baseline = np.fromfile(packed(args.baseline, frame), np.uint32)
        upgraded = np.fromfile(packed(args.current, frame), np.uint32)
        if not (len(scan) == len(gt_packed) == len(baseline) == len(upgraded)):
            raise ValueError("prediction/GT point order or count mismatch")
        rows = np.arange(0, len(scan), 3)  # same deterministic sample for all panels
        xy = scan[rows, :2]
        fig, axes = plt.subplots(4, 3, figsize=(17, 18), sharex=True, sharey=True)
        for column, (name, values) in enumerate(zip(("GT", args.baseline_name, args.current_name), (gt_packed, baseline, upgraded))):
            axes[0, column].scatter(xy[:, 0], xy[:, 1], s=.7, c=colors(values[rows] & 65535), rasterized=True)
            axes[1, column].scatter(xy[:, 0], xy[:, 1], s=.9, c=instance_colors(values[rows] >> 16, gt_packed[rows] >> 16), rasterized=True)
            axes[0, column].set_title(name + " / semantic")
            axes[1, column].set_title(name + " / instance (color-matched only)")
        world_from_lidar = dataset._world_from_cam0[frame] @ dataset._velo_to_cam0
        rotation = world_from_lidar[:3, :3].T
        translation = world_from_lidar[:3, 3]
        means = (ellipsoids["means"] - translation) @ rotation.T
        covariance = rotation[None] @ ellipsoids["covariances"] @ rotation.T[None]
        mode_means = (modes["spatial_mode_means"] - translation) @ rotation.T
        mode_cov_lidar = rotation[None] @ mode_cov @ rotation.T[None]
        crop = (means[:, 0] >= -20) & (means[:, 0] <= 70) & (abs(means[:, 1]) <= 35)
        active = (modes["states"] == 1) & (mode_means[:, 0] >= -20) & (mode_means[:, 0] <= 70) & (abs(mode_means[:, 1]) <= 35)
        free = ellipsoids["is_free"].astype(bool)
        occ_count = draw_ellipses(axes[2, 0], means, covariance, crop & ~free, "#2381b5")
        free_count = draw_ellipses(axes[2, 1], means, covariance, crop & free, "#cf883a")
        draw_ellipses(axes[2, 2], means, covariance, crop & free, "#cf883a")
        combined_count = draw_ellipses(axes[2, 2], means, covariance, crop & ~free, "#2381b5")
        for axis, title, count in zip(axes[2, :2], ("occupied", "free / never semantic"), (occ_count, free_count)):
            axis.set_title(f"{title}: drawn {count[0]} / {count[1]}")
        axes[2, 2].set_title(
            f"occupied {combined_count[0]}/{combined_count[1]} + free {free_count[0]}/{free_count[1]}"
        )
        for column, radius in enumerate((80., 20., 40.)):
            radius_selection = active & (np.linalg.norm(mode_means[:, :2], axis=1) < radius)
            count = draw_ellipses(axes[3, column], mode_means, mode_cov_lidar, radius_selection, colors(modes["class_ids"]), budget=1000)
            axes[3, column].set_title(f"Active evidence modes <{radius:g}m: drawn {count[0]} / {count[1]}")
        for axis in axes.ravel():
            axis.set(xlim=(-20, 70), ylim=(-35, 35), xlabel="LiDAR x: forward (m)", ylabel="LiDAR y: left (m)")
            axis.set_aspect("equal"); axis.grid(alpha=.15)
        fig.suptitle(f"Seq08 frame {frame}: retrospective final-map predictions, 2-sigma XY ellipsoid projections\nFixed frames 0/99; gray = unlabeled; identical sampled LiDAR points; no axis inversion", fontsize=13)
        handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=plt.cm.tab20((label - 1) / 19), label=OFFICIAL_CLASS_NAMES[label], markersize=5) for label in range(1, 20)]
        fig.legend(handles=handles, loc="lower center", ncol=10, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, .045, 1, 1))
        filename = f"07_range_qualitative_frame{frame:03d}.png"
        fig.savefig(output / filename, dpi=170); plt.close(fig)
        records.append({"frame_id": frame, "figure": filename, "point_stride": 3, "sigma": 2, "ellipsoid_source": str(geometry_source), "coordinate_frame": "current LiDAR: x forward, y left, z up; GT pose applied to ellipsoids", "prediction_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (("baseline", packed(args.baseline, frame)), ("current", packed(args.current, frame)))}})
    (output / "qualitative_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
