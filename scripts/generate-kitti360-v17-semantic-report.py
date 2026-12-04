#!/usr/bin/env python3
"""Generate the sequence-0000 semantic-first v17 development report."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import discover_windows, read_window_points  # noqa: E402


BASE = Path("/runs/kitti360-v17-dev/frozen-seq0000/seq0000/seed-0")
ROOT_RUN = Path("/runs/kitti360-v17-dev/semantic-ablation-v1")
OUTPUT = ROOT / "reports/latest/outdoor_kitti360_v17_semantic_dev"
CANDIDATES = {
    "no_graph": ROOT_RUN / "no-graph/seq0000/seed-0",
    "conservative_graph": ROOT_RUN / "conservative/seq0000/seed-0",
    "strong_graph": ROOT_RUN / "strong/seq0000/seed-0",
    "region_local": ROOT_RUN / "region-local/seq0000/seed-0",
    "adaptive_minority": ROOT_RUN / "adaptive-minority/seq0000/seed-0",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(run: Path) -> dict:
    semantic = load(
        run / "official_predictions/gmmap/semantic/static/eval/resultPixelLevelSemanticLabeling.json"
    )
    instance = load(
        run / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json"
    )["averages"]
    scene = load(run / "scene_metrics.json")["gmmap"]
    return {
        "semantic_miou": semantic["averageScoreClasses"],
        "semantic_category_miou": semantic["averageScoreCategories"],
        "semantic_per_class_iou": semantic["classScores"],
        "instance_ap25": instance["allAp25%"],
        "instance_ap50": instance["allAp50%"],
        "timing_s": scene["timing_s"],
        "resolved_config": str(run / "resolved_config.json"),
        "manifest": str(run / "manifest.json"),
    }


def scatter(ax, xyz: np.ndarray, values: np.ndarray, title: str, cmap="tab20") -> None:
    step = max(1, len(xyz) // 180_000)
    ax.scatter(xyz[::step, 0], xyz[::step, 1], c=values[::step], s=.3, cmap=cmap, rasterized=True)
    ax.set_title(title); ax.set_xlabel("world x [m]"); ax.set_ylabel("world y [m]")
    ax.set_aspect("equal", adjustable="box")


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout(); fig.savefig(path, dpi=190, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = {"v17_selected": metrics(BASE)}
    for name, path in CANDIDATES.items():
        rows[name] = metrics(path)
    selected_name = max(
        CANDIDATES,
        key=lambda name: (rows[name]["semantic_miou"], rows[name]["semantic_category_miou"]),
    )
    baseline = rows["v17_selected"]
    selected = rows[selected_name]
    payload = {
        "schema_version": 1,
        "protocol": "KITTI-360 sequence 0000 development; same 87 RGB/sparse-depth/pose/NARADIO frames; seed 0; four static windows",
        "selection_rule": "semantic mIoU, then category mIoU; instance decoder frozen and AP is a regression check",
        "methods": rows,
        "selected_candidate": selected_name,
        "selected_minus_v17": {
            key: selected[key] - baseline[key]
            for key in ("semantic_miou", "semantic_category_miou", "instance_ap25", "instance_ap50")
        },
        "accepted": bool(
            selected["semantic_miou"] > baseline["semantic_miou"]
            and selected["instance_ap25"] >= baseline["instance_ap25"] - .01
            and selected["instance_ap50"] >= baseline["instance_ap50"] - .01
        ),
        "disclosure": "sequence-0000 development only; not held-out or final evidence",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    names = list(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for axis, key, title in zip(
        axes,
        ("semantic_miou", "semantic_category_miou", "timing_s"),
        ("official semantic mIoU", "official category mIoU", "integration mean [s/frame]"),
    ):
        values = [rows[name][key]["mean"] if key == "timing_s" else rows[name][key] for name in names]
        axis.bar(names, values); axis.set_title(title); axis.tick_params(axis="x", rotation=26)
    save(fig, OUTPUT / "semantic_metrics_timing.png")

    classes = sorted(
        key for key, value in baseline["semantic_per_class_iou"].items()
        if isinstance(value, (int, float)) and np.isfinite(value)
    )
    delta = np.asarray([
        selected["semantic_per_class_iou"].get(name, np.nan) - baseline["semantic_per_class_iou"][name]
        for name in classes
    ])
    fig, axis = plt.subplots(figsize=(13, 5.5))
    axis.bar(classes, delta, color=np.where(delta >= 0, "tab:green", "tab:red"))
    axis.axhline(0, color="black", linewidth=.8); axis.tick_params(axis="x", rotation=35)
    axis.set_ylabel("IoU delta"); axis.set_title(f"{selected_name} minus v17 · per-class official IoU")
    save(fig, OUTPUT / "per_class_delta.png")

    ellipsoids = np.load(BASE / "raw_predictions/gmmap_ellipsoids.npz")
    means, covariances = ellipsoids["means"], ellipsoids["covariances"]
    free = ellipsoids["is_free"].astype(bool)
    windows = tuple(
        window for window in discover_windows(Path("/data/datasets/kitti360"), 0, "train")
        if window.kind == "static" and window.end_frame >= 22 and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    for window in windows:
        gt = read_window_points(window.path)
        stem = window.prediction_stem
        base_label = np.load(BASE / f"official_predictions/gmmap/semantic/static/{stem}.npy")
        selected_label = np.load(CANDIDATES[selected_name] / f"official_predictions/gmmap/semantic/static/{stem}.npy")
        fig, axes = plt.subplots(3, 2, figsize=(13, 17))
        scatter(axes[0, 0], gt["xyz"], gt["semantic"], "GT semantic")
        scatter(axes[0, 1], gt["xyz"], base_label, "v17 selected semantic")
        scatter(axes[1, 0], gt["xyz"], selected_label, selected_name)
        valid = gt["semantic"] > 0
        change = np.zeros(len(valid), np.uint8)
        change[valid & (base_label != gt["semantic"]) & (selected_label == gt["semantic"])] = 1
        change[valid & (base_label == gt["semantic"]) & (selected_label != gt["semantic"])] = 2
        scatter(axes[1, 1], gt["xyz"], change, "change: green/improved · red/regressed", cmap="RdYlGn_r")
        low, high = np.percentile(gt["xyz"][:, :2], (0.25, 99.75), axis=0)
        local = np.all((means[:, :2] >= low - 5) & (means[:, :2] <= high + 5), axis=1)
        for axis, mask, color, title, maximum in (
            (axes[2, 0], ~free, "tab:blue", "occupied Gaussian ellipsoids · 2σ", 1200),
            (axes[2, 1], free, "0.45", "free Gaussian ellipsoids · 2σ", 900),
        ):
            indices = np.flatnonzero(mask & local)
            indices = indices[::max(1, len(indices) // maximum)]
            patches = []
            for index in indices:
                values, vectors = np.linalg.eigh(covariances[index, :2, :2]); order = np.argsort(values)[::-1]
                values = np.maximum(values[order], 0); vector = vectors[:, order[0]]
                patches.append(Ellipse(means[index, :2], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]), angle=np.degrees(np.arctan2(vector[1], vector[0]))))
            axis.add_collection(PatchCollection(patches, facecolor=color, edgecolor=color, alpha=.28, linewidth=.1))
            axis.set_xlim(low[0], high[0]); axis.set_ylim(low[1], high[1]); axis.set_aspect("equal")
            axis.set_xlabel("world x [m]"); axis.set_ylabel("world y [m]"); axis.set_title(title)
        save(fig, OUTPUT / f"{stem}.png")

    readme = [
        "# KITTI-360 v17 semantic development",
        "",
        "Sequence 0000, 87 selected frames, seed 0 and four static official windows only. Inputs, NARADIO cache, geometry, query-scale instance decoder and evaluator are fixed.",
        "",
        "| method | semantic mIoU | category mIoU | AP25 | AP50 | integration s/frame |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        readme.append(f"| {name} | {row['semantic_miou']:.4f} | {row['semantic_category_miou']:.4f} | {row['instance_ap25']:.4f} | {row['instance_ap50']:.4f} | {row['timing_s']['mean']:.3f} |")
    readme += [
        "",
        f"Best candidate: `{selected_name}`. Accepted over v17: **{payload['accepted']}**. This remains development evidence, not a held-out result.",
        "",
        "The qualitative panels preserve a dedicated occupied/free ellipsoid row. Green/red change maps expose where graph or minority publication repairs versus damages the frozen v17 labels.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
