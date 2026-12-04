#!/usr/bin/env python3
"""Audit sequence-0000 v17 instance-decoder development."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse
import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.gmm_compression import fragmentation_merge_diagnostics  # noqa: E402
from gmmapro.evaluation.instance_partition import instance_iou_matrix  # noqa: E402
from gmmapro.evaluation.kitti360 import discover_windows, read_window_points  # noqa: E402


V1 = Path("/runs/kitti360-naradio-dev100-v4-instdecode/seq0000/seed-0")
V17 = Path("/runs/kitti360-v17-dev/frozen-seq0000/seq0000/seed-0")
ADAPTIVE = Path("/runs/kitti360-v17-dev/adaptive-instance-sweep-v1")
TRACK_COMPONENT = Path("/runs/kitti360-v17-dev/track-core-control-v1/summary.json")
TRACK_LOCAL = Path("/runs/kitti360-v17-dev/track-core-local-control-v2/summary.json")
TRACK_PARTITION = Path("/runs/kitti360-v17-dev/track-core-partition-control-v3/summary.json")
CAUSAL_TRACK = Path("/runs/kitti360-v17-dev/causal-track-core-v2-class-after-freeze/summary.json")
OVI_PROJECTED = Path("/runs/kitti360-v17-dev/ovi-car-track-control/eval/resultInstanceLevelSemanticLabeling.json")
THING = (11, 26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive-summary", type=Path, default=ADAPTIVE / "summary.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/latest/outdoor_kitti360_v17_instance_dev",
    )
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def instance_diagnostics(gt: dict, predicted: np.ndarray) -> dict:
    truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0).astype(np.uint32)
    predicted = np.asarray(predicted, np.uint32)
    gt_ids, pred_ids, matrix = instance_iou_matrix(
        truth, predicted, minimum_region_vertices=10
    )
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        matched = np.zeros(len(gt_ids), np.float64)
        matched[rows] = matrix[rows, columns]
        instance_miou = float(np.mean(matched))
    else:
        instance_miou = 0.0
    return {
        "instance_miou": instance_miou,
        "num_gt_instances": int(len(gt_ids)),
        "num_predicted_instances": int(len(pred_ids)),
        **fragmentation_merge_diagnostics(truth, predicted),
    }


def mask_ids_for_scored_classes(directory: Path, stem: str) -> np.ndarray:
    predicted = np.load(directory / f"{stem}.npy").astype(np.uint32)
    labels = [
        int(line.split()[0])
        for line in (directory / f"{stem}.txt").read_text().splitlines()
        if line.strip()
    ]
    keep = np.asarray(
        [index + 1 for index, label in enumerate(labels) if label in THING],
        np.uint32,
    )
    return np.where(np.isin(predicted, keep), predicted, 0).astype(np.uint32)


def macro(rows: dict) -> dict:
    metrics = (
        "instance_miou",
        "foreground_unlabeled_fraction",
        "fragmentation_error",
        "merge_error",
    )
    return {metric: float(np.mean([row[metric] for row in rows.values()])) for metric in metrics}


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def instance_scatter(ax, xyz: np.ndarray, ids: np.ndarray, title: str) -> None:
    step = max(1, len(xyz) // 180_000)
    shown = np.asarray(ids[::step], np.uint64)
    color = np.where(shown > 0, ((shown * 2654435761) % 251) + 1, 0)
    ax.scatter(
        xyz[::step, 0], xyz[::step, 1], c=color, cmap="turbo", s=.35,
        vmin=0, vmax=252, rasterized=True,
    )
    ax.set_title(title)
    ax.set_xlabel("world x [m]")
    ax.set_ylabel("world y [m]")
    ax.set_aspect("equal", adjustable="box")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    adaptive = load(args.adaptive_summary)
    # Pre-registered development ranking: AP50 first, then AP25.  Retention is
    # decided separately against the query-scale control using all diagnostics.
    best = max(
        adaptive["rows"],
        key=lambda row: (row["ap50"], row["ap25"], -row["surface_instances"]),
    )
    adaptive_dir = Path(best["projection"]["records"][0]["prediction_npy"]).parent
    methods = {
        "early_v1": {
            "display": "early v1 · uniform 1.5 m",
            "directory": V1 / "official_predictions/gmmap/instance/static",
            "official": load(V1 / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json")["averages"],
        },
        "v17_query_scale": {
            "display": "v17 · building 2.0 / car 1.0 m",
            "directory": V17 / "official_predictions/gmmap/instance/static",
            "official": load(V17 / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json")["averages"],
        },
        "v17_adaptive": {
            "display": f"v17 adaptive · base {best['base_radius_m']:g}, gain {best['covariance_gain']:g}",
            "directory": adaptive_dir,
            "official": {"allAp": best["ap"], "allAp25%": best["ap25"], "allAp50%": best["ap50"], "classes": best["classes"]},
        },
    }
    windows = tuple(
        window
        for window in discover_windows(Path("/data/datasets/kitti360"), 0, "train")
        if window.kind == "static"
        and window.end_frame >= 22
        and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    rows = {}
    for key, method in methods.items():
        per_window = {}
        for window in windows:
            gt = read_window_points(window.path)
            predicted = mask_ids_for_scored_classes(
                method["directory"], window.prediction_stem
            )
            per_window[window.prediction_stem] = instance_diagnostics(gt, predicted)
        official = method["official"]
        rows[key] = {
            "display": method["display"],
            "official": {
                "ap": official["allAp"],
                "ap25": official["allAp25%"],
                "ap50": official["allAp50%"],
                "classes": official["classes"],
            },
            "macro": macro(per_window),
            "windows": per_window,
        }
    control = rows["v17_query_scale"]
    candidate = rows["v17_adaptive"]
    comparisons = {
        metric: candidate["official"][metric] - control["official"][metric]
        for metric in ("ap25", "ap50", "ap")
    }
    comparisons.update(
        {
            metric: candidate["macro"][metric] - control["macro"][metric]
            for metric in (
                "instance_miou",
                "foreground_unlabeled_fraction",
                "fragmentation_error",
                "merge_error",
            )
        }
    )
    payload = {
        "schema_version": 1,
        "protocol": "KITTI-360 sequence 0000 development; frozen v17 map/semantics; four static windows; seed 0",
        "selection_rule": "rank adaptive sweep by AP50, then AP25; retain only if at least two of AP25/AP50/instance-mIoU improve and none drops by more than .01",
        "adaptive_sweep": adaptive,
        "selected_adaptive_row": best,
        "methods": rows,
        "adaptive_minus_query_scale": comparisons,
    }
    controls = {}
    for key, path in (
        ("ovi_sparse_component", TRACK_COMPONENT),
        ("ovi_sparse_local", TRACK_LOCAL),
        ("ovi_sparse_partition", TRACK_PARTITION),
        ("causal_cropformer_track", CAUSAL_TRACK),
    ):
        summary = load(path)
        selected = max(summary["rows"], key=lambda row: (row["ap50"], row["ap25"]))
        controls[key] = {
            "disclosure": summary["condition"],
            "selected": selected,
            "selection": "diagnostic maximum AP50 then AP25 on sequence-0000 development; not retained",
        }
    projected = load(OVI_PROJECTED)["averages"]
    controls["ovi_projected_surface"] = {
        "disclosure": "OVI car track and its own projected surface; architecture control, not GMMap main method",
        "selected": {
            "ap": projected["allAp"],
            "ap25": projected["allAp25%"],
            "ap50": projected["allAp50%"],
            "classes": projected["classes"],
        },
    }
    payload["track_architecture_controls"] = controls
    positive = sum(
        comparisons[metric] > 0.0 for metric in ("ap25", "ap50", "instance_miou")
    )
    payload["adaptive_acceptance"] = bool(
        positive >= 2
        and all(
            comparisons[metric] >= -0.01
            for metric in ("ap25", "ap50", "instance_miou")
        )
    )
    (args.output / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    display = [rows[key]["display"] for key in rows]
    for axis, metric, title in zip(
        axes,
        ("ap25", "ap50", "instance_miou"),
        ("official AP25", "official AP50", "macro instance mIoU"),
    ):
        values = [
            rows[key]["official"][metric]
            if metric != "instance_miou"
            else rows[key]["macro"][metric]
            for key in rows
        ]
        axis.bar(display, values)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=22)
    save(fig, args.output / "metrics.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for axis, metric in zip(
        axes,
        ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error"),
    ):
        axis.bar(display, [rows[key]["macro"][metric] for key in rows])
        axis.set_title(metric.replace("_", " "))
        axis.tick_params(axis="x", rotation=22)
    save(fig, args.output / "partition_errors.png")

    control_names = ["v17 query-scale", "OVI projected", "OVI component", "OVI local", "OVI partition", "causal track"]
    control_rows = [
        rows["v17_query_scale"]["official"],
        controls["ovi_projected_surface"]["selected"],
        controls["ovi_sparse_component"]["selected"],
        controls["ovi_sparse_local"]["selected"],
        controls["ovi_sparse_partition"]["selected"],
        controls["causal_cropformer_track"]["selected"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for axis, metric in zip(axes, ("ap25", "ap50")):
        axis.bar(control_names, [row[metric] for row in control_rows])
        axis.set_title(f"instance identity/decode control · {metric.upper()}")
        axis.tick_params(axis="x", rotation=28)
    save(fig, args.output / "track_architecture_controls.png")

    causal_rows = load(CAUSAL_TRACK)["rows"]
    fig, axis = plt.subplots(figsize=(10, 5.2))
    names = [f"r={row['tracker_support_radius_m']:g}, a={row['tracker_minimum_affinity']:g}" for row in causal_rows]
    x = np.arange(len(names)); width = .25
    axis.bar(x - width, [row["track_stats"]["births"] for row in causal_rows], width, label="births")
    axis.bar(x, [row["track_stats"]["matches"] for row in causal_rows], width, label="matches")
    axis.bar(x + width, [row["track_stats"]["tracks_retained"] for row in causal_rows], width, label="retained")
    axis.set_xticks(x, names, rotation=20); axis.set_title("causal CropFormer track lifecycle · 87 frames")
    axis.legend()
    save(fig, args.output / "causal_track_lifecycle.png")

    ellipsoids = np.load(V17 / "raw_predictions/gmmap_ellipsoids.npz")
    means = ellipsoids["means"]
    covariances = ellipsoids["covariances"]
    free = ellipsoids["is_free"].astype(bool)
    for window in windows:
        gt = read_window_points(window.path)
        fig, axes = plt.subplots(3, 2, figsize=(13, 17))
        truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0)
        instance_scatter(axes[0, 0], gt["xyz"], truth, "GT instances · building/car")
        for axis, key in zip(axes.flat[1:3], ("v17_query_scale", "v17_adaptive")):
            predicted = mask_ids_for_scored_classes(
                methods[key]["directory"], window.prediction_stem
            )
            instance_scatter(axis, gt["xyz"], predicted, rows[key]["display"])
        causal_best = max(causal_rows, key=lambda row: (row["ap50"], row["ap25"]))
        causal_dir = CAUSAL_TRACK.parent / f"track-r{causal_best['tracker_support_radius_m']:g}_a{causal_best['tracker_minimum_affinity']:g}"
        core = np.load(causal_dir / "track_cores.npz")
        instance_scatter(axes[1, 1], core["xyz"], core["track_ids"], "causal stable identity cores · no semantics during tracking")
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
                values, vectors = np.linalg.eigh(covariances[index, :2, :2])
                order = np.argsort(values)[::-1]
                values = np.maximum(values[order], 0)
                vector = vectors[:, order[0]]
                patches.append(Ellipse(means[index, :2], 4 * np.sqrt(values[0]), 4 * np.sqrt(values[1]), angle=np.degrees(np.arctan2(vector[1], vector[0]))))
            axis.add_collection(PatchCollection(patches, facecolor=color, edgecolor=color, alpha=.28, linewidth=.1))
            axis.set_xlim(low[0], high[0]); axis.set_ylim(low[1], high[1]); axis.set_aspect("equal")
            axis.set_xlabel("world x [m]"); axis.set_ylabel("world y [m]"); axis.set_title(title)
        save(fig, args.output / f"{window.prediction_stem}.png")

    readme = [
        "# KITTI-360 v17 instance-first development",
        "",
        "Sequence 0000 only, seed 0, four static official windows. The v17 geometry and semantic surface are frozen; this report changes only instance decoding and is not held-out evidence.",
        "",
        "| method | AP25 | AP50 | AP | instance mIoU | unlabeled | fragment | merge |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in rows:
        row = rows[key]
        readme.append(
            f"| {row['display']} | {row['official']['ap25']:.4f} | {row['official']['ap50']:.4f} | {row['official']['ap']:.4f} | {row['macro']['instance_miou']:.4f} | {row['macro']['foreground_unlabeled_fraction']:.4f} | {row['macro']['fragmentation_error']:.4f} | {row['macro']['merge_error']:.4f} |"
        )
    readme.extend(
        [
            "",
            f"Selected adaptive parameters: base `{best['base_radius_m']}`, covariance gain `{best['covariance_gain']}`, clipped to `[{best['adaptive_minimum_radius_m']}, {best['adaptive_maximum_radius_m']}]` m. Acceptance under the pre-registered rule: **{payload['adaptive_acceptance']}**.",
            "",
            "The adaptive decoder assigns each surface point a scale from the nearest same-label occupied Gaussian's major covariance axis and requires mutual connectivity. It reads no GT instance and stores no language vector in a Gaussian. The next step is persistent category-agnostic thing tracking; semantics remain frozen until the instance structure is selected.",
            "",
            "Track controls reject all three naive attachments. Whole-component propagation merges local mistakes, local decoding leaves duplicate residual shells, and multi-core partitioning fragments cars. The independent causal tracker also births 517–608 tracks from 87 sparse-depth frames. OVI's own projected car surface reaches much higher AP50, but attaching either its sparse or dense identity core to the GMMap surface does not improve the selected v17 decoder. Therefore v17 query-scale remains frozen for this development sequence; the next instance change must improve 2D-to-3D identity evidence before surface relabeling.",
        ]
    )
    (args.output / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
