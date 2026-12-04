#!/usr/bin/env python3
"""Generate the measured office0 CropFormer-boundary/RADSeg development report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from plyfile import PlyData

from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/latest/incremental_instance_gmm_v7_three_scene200/scene_wise.json"
V7_RUN = Path("/runs/incremental-gmm-v7-serialized-three-scene200/gmmap_ovi_instance_gmm/office0/seed-0")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
ORDER = (
    "OVI", "OVI-label GMM oracle", "v7 archived", "v7 current control",
    "v8 boundary", "v8 boundary + sparse RADSeg",
)
COLORS = dict(zip(ORDER, ("#4C78A8", "#B279A2", "#F58518", "#FFBF79", "#54A24B", "#E45756")))


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def historical(condition: str, output_condition: str | None = None) -> dict:
    matches = [
        row for row in read(REFERENCE)
        if row["scene"] == "office0" and row["condition"] == condition
    ]
    if len(matches) != 1:
        raise RuntimeError(f"missing unique reference row: {condition}")
    result = dict(matches[0])
    result["condition"] = output_condition or condition
    return result


def measured(condition: str, run: Path) -> dict:
    metrics = read(run / "scene_metrics.json")
    performance = read(run / "performance.json")
    diagnostics = metrics["instance_partition_diagnostics"]["fragmentation_merge"]
    timing_rows = list(csv.DictReader((run / "timing_per_frame.csv").open()))
    timing = {}
    for key in ("latency_s", "integration_s", "raycast_s", "vlm_s"):
        values = np.asarray([float(row[key]) for row in timing_rows], np.float64)
        timing[key] = {
            "mean_s": float(values.mean()),
            "p50_s": float(np.median(values)),
            "p95_s": float(np.percentile(values, 95)),
        }
    return {
        "condition": condition,
        "scene": "office0",
        "seed": 0,
        "status": metrics["status"],
        "run_dir": str(run),
        "metrics": {key: float(metrics["metrics"][key]) for key in METRICS},
        "diagnostics": {
            "unlabeled": float(diagnostics["foreground_unlabeled_fraction"]),
            "fragmentation": float(diagnostics["fragmentation_error"]),
            "merge": float(diagnostics["merge_error"]),
        },
        "semantic_per_class": metrics.get("semantic_per_class", {}),
        "timing": timing,
        "performance": performance,
    }


def validate(run: Path, expect_boundary: bool, expect_sparse: bool) -> dict:
    required = (
        "scene_metrics.json", "performance.json", "config.resolved.yaml",
        "launcher.resolved.json", "timing_per_frame.csv",
        "serialized_map/map.gmmap", "serialized_map/object_table.npz",
        "serialized_map/lineage_instance_gmm.bin",
        "serialized_map/lineage_gmm_observation_state.npz",
    )
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run}: missing {missing}")
    performance = read(run / "performance.json")
    stats = performance["map_statistics"]
    checks = {
        "success": read(run / "scene_metrics.json")["status"] == "success",
        "frames_200": performance["attempted_frames"] == performance["completed_frames"] == 200,
        "boundary_enabled_expected": bool(stats["lineage_gmm_boundary_topology"]) == expect_boundary,
        "boundary_exercised_expected": (stats["lineage_gmm_boundary_observed_points"] > 0) == expect_boundary,
        "free_has_no_instance_evidence": stats["occupied_evidence_entries"] == 0,
        "no_batch_refit": stats["lineage_gmm_fits"] == 0,
        "sparse_semantics_expected": (stats.get("semantic_mode_cells", 0) > 0) == expect_sparse,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"{run}: failed checks {failed}")
    return {
        "checks": checks,
        "files": {
            name: {"bytes": (run / name).stat().st_size, "sha256": digest(run / name)}
            for name in required
        },
    }


def metrics_plot(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for axis, metric in zip(axes.flat, METRICS):
        values = [row["metrics"][metric] for row in rows]
        bars = axis.bar(range(len(rows)), values, color=[COLORS[row["condition"]] for row in rows])
        axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_title(metric); axis.set_xticks([]); axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.45, max(values) * 1.2))
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[row["condition"]]) for row in rows]
    fig.legend(handles, [row["condition"] for row in rows], loc="lower center", ncol=3)
    fig.suptitle("office0 / 200 selected frames / seed 0", weight="bold")
    fig.subplots_adjust(bottom=.12)
    save(fig, output, "01_complete_metrics")


def deltas_plot(rows: list[dict], output: Path) -> None:
    lookup = {row["condition"]: row for row in rows}
    base = lookup["v7 current control"]
    candidates = ("v8 boundary", "v8 boundary + sparse RADSeg")
    matrix = np.asarray([
        [lookup[name]["metrics"][metric] - base["metrics"][metric] for metric in METRICS]
        for name in candidates
    ])
    limit = max(.01, float(np.abs(matrix).max()))
    fig, ax = plt.subplots(figsize=(13, 3.8))
    image = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for row in range(2):
        for column in range(len(METRICS)):
            ax.text(column, row, f"{matrix[row, column]:+.3f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=35, ha="right")
    ax.set_yticks(range(2), [f"{name} − current v7 control" for name in candidates])
    fig.colorbar(image, ax=ax, label="paired delta")
    save(fig, output, "02_paired_deltas_vs_v7")


def semantic_plot(rows: list[dict], output: Path) -> None:
    selected = [row for row in rows if row["condition"] in ("OVI", "v8 boundary", "v8 boundary + sparse RADSeg")]
    classes = sorted(set().union(*(row["semantic_per_class"] for row in selected)))
    matrix = np.asarray([
        [row["semantic_per_class"].get(name, {}).get("iou", 0.0) for row in selected]
        for name in classes
    ])
    fig, ax = plt.subplots(figsize=(8, max(7, .34 * len(classes))))
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=max(.01, float(matrix.max())), aspect="auto")
    ax.set_xticks(range(len(selected)), [row["condition"] for row in selected], rotation=20, ha="right")
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    for row in range(len(classes)):
        for column in range(len(selected)):
            ax.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if matrix[row, column] < .3 else "black")
    fig.colorbar(image, ax=ax, label="semantic IoU")
    save(fig, output, "03_semantic_per_class")


def timing_plot(rows: list[dict], output: Path) -> None:
    selected = [row for row in rows if "timing" in row]
    keys = ("integration_s", "raycast_s", "vlm_s")
    fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(len(selected)); bottom = np.zeros(len(selected))
    for key in keys:
        values = np.asarray([row["timing"][key]["mean_s"] for row in selected])
        ax.bar(x, values, bottom=bottom, label=key); bottom += values
    latency = [row["timing"]["latency_s"]["mean_s"] for row in selected]
    ax.scatter(x, latency, marker="D", color="black", label="total latency mean")
    ax.set_xticks(x, [row["condition"] for row in selected], rotation=15, ha="right")
    ax.set_ylabel("seconds / selected frame"); ax.grid(axis="y", alpha=.2); ax.legend()
    save(fig, output, "04_timing_breakdown")


def lifecycle_plot(boundary_run: Path, hybrid_run: Path, output: Path) -> None:
    keys = (
        "lineage_gmm_boundary_cells", "lineage_gmm_boundary_active",
        "lineage_gmm_boundary_active_peak", "lineage_gmm_boundary_expirations",
        "lineage_gmm_boundary_rejected_assignments",
        "lineage_gmm_boundary_rejected_merges",
    )
    stats = [read(run / "performance.json")["map_statistics"] for run in (boundary_run, hybrid_run)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    x = np.arange(len(keys)); width = .36
    for index, (name, values) in enumerate(zip(("boundary", "boundary + RADSeg"), stats)):
        axes[0].bar(x + (index - .5) * width, [values.get(key, 0) for key in keys], width, label=name)
    axes[0].set_xticks(x, [key.replace("lineage_gmm_boundary_", "") for key in keys], rotation=30, ha="right")
    axes[0].set_yscale("symlog", linthresh=1); axes[0].set_title("Reversible boundary lifecycle/cuts")
    axes[0].legend(); axes[0].grid(axis="y", alpha=.2)
    semantic = (
        "semantic_mode_cells", "semantic_mode_published_cells",
        "semantic_mode_object_classes", "semantic_mode_components",
        "semantic_mode_overrides", "semantic_mode_free_rejections",
    )
    axes[1].bar(range(len(semantic)), [stats[1].get(key, 0) for key in semantic], color="#E45756")
    axes[1].set_xticks(range(len(semantic)), [key.replace("semantic_mode_", "") for key in semantic], rotation=30, ha="right")
    axes[1].set_yscale("symlog", linthresh=1); axes[1].set_title("Sparse RADSeg mode lifecycle")
    axes[1].grid(axis="y", alpha=.2)
    save(fig, output, "05_boundary_and_semantic_lifecycle")


def _colorize(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels, np.uint64)
    hashed = values * np.uint64(2654435761)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), axis=-1)
    rgb[values == 0] = 210
    return rgb.astype(np.uint8)


def semantic_top_views(boundary_run: Path, hybrid_run: Path, output: Path) -> None:
    sources = (
        ("GT semantic", Path("/data/ovi_cache/gt/replica/office0/gt_semantic_mesh.ply")),
        ("OVI", Path("/runs/replica-formal-accuracy/office0/ovi_tsdf/office0/seed-0/postprocessed/semantic_map_gt.ply")),
        ("v8 boundary", boundary_run / "postprocessed/semantic_map_gt.ply"),
        ("v8 boundary + sparse RADSeg", hybrid_run / "postprocessed/semantic_map_gt.ply"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), sharex=True, sharey=True)
    for axis, (title, path) in zip(axes.flat, sources):
        vertex = PlyData.read(str(path), mmap=True)["vertex"].data
        step = max(1, len(vertex) // 220_000)
        axis.scatter(np.asarray(vertex["x"])[::step], np.asarray(vertex["z"])[::step],
                     c=_colorize(np.asarray(vertex["label"])[::step]) / 255.0,
                     s=.18, rasterized=True)
        axis.set_title(title); axis.set_aspect("equal"); axis.grid(alpha=.12)
        axis.set_xlabel("world x [m]"); axis.set_ylabel("world z [m]")
    save(fig, output, "06_semantic_top_view")


def covariance(upper) -> np.ndarray:
    a = np.asarray(upper, np.float64)
    return np.asarray(((a[0], a[1], a[2]), (a[1], a[3], a[4]), (a[2], a[4], a[5])))


def ellipse(axis, mean, cov, color, alpha=.45, linewidth=.45) -> None:
    planar = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0); vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]),
                           angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_rows(run: Path, output: Path, stem: str, include_semantic: bool) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"), config=AssociationConfig()
    )
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    with np.load(run / "serialized_map/lineage_gmm_observation_state.npz") as state:
        keys = np.asarray(state["lineage_gmm_boundary_keys"], np.float64).reshape(-1, 3)
        offsets = np.asarray(state["lineage_gmm_boundary_view_offsets"], np.int64)
        active = keys[np.diff(offsets) >= 2] * .04 + .02
    rows = 4 if include_semantic else 3
    fig, axes = plt.subplots(rows, 1, figsize=(13, 4.1 * rows), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .25)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .6, .55)
    axes[2].scatter(active[:, 0], active[:, 2], s=2, c="#D62728", alpha=.7, rasterized=True)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2 sigma")
    axes[1].set_title("Row 2 — causal identity-conditioned instance GMM ellipsoids, 2 sigma")
    axes[2].set_title("Row 3 — active reversible CropFormer topology barrier cells")
    semantic_modes = 0
    if include_semantic:
        for (object_id, class_id), mixture in sorted(backend._sparse_semantic_modes._mixtures.items()):
            color = f"#{(int(class_id) * 2654435761) & 0xFFFFFF:06x}"
            records = mixture.records(class_id, backend._sparse_semantic_modes.config.covariance_floor_m)
            semantic_modes += len(records)
            for item in records:
                ellipse(axes[3], item["mean"], covariance(item["covariance_upper"]), color, .7, .7)
        axes[3].set_title("Row 4 — sparse object-local RADSeg semantic mode ellipsoids, 2 sigma")
    for axis in axes:
        axis.relim(); axis.autoscale_view(); axis.set_aspect("equal"); axis.grid(alpha=.15)
        axis.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    save(fig, output, stem)
    return {"occupied": len(occupied), "free": len(free), "instance_components": model.component_count,
            "active_boundary_cells": len(active), "semantic_modes": semantic_modes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-run", type=Path, required=True)
    parser.add_argument("--boundary-run", type=Path, required=True)
    parser.add_argument("--hybrid-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir
    validations = {
        "v7_current_control": validate(args.control_run, False, False),
        "v8_boundary": validate(args.boundary_run, True, False),
        "v8_boundary_radseg": validate(args.hybrid_run, True, True),
    }
    rows = [historical("OVI"), historical("OVI-label GMM oracle"),
            historical("incremental online GMM v7", "v7 archived")]
    rows.extend((measured("v7 current control", args.control_run),
                 measured("v8 boundary", args.boundary_run),
                 measured("v8 boundary + sparse RADSeg", args.hybrid_run)))
    (output / "scene_wise.json").parent.mkdir(parents=True, exist_ok=True)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {row["condition"]: row for row in rows}
    aggregate = {
        "protocol": {"scene": "office0", "seed": 0, "selected_frames": "0:2000:10",
                     "status": "single development scene; not a final aggregate"},
        "methods": {name: lookup[name]["metrics"] for name in ORDER},
        "paired_deltas_vs_current_v7_control": {
            name: {metric: lookup[name]["metrics"][metric] - lookup["v7 current control"]["metrics"][metric]
                   for metric in METRICS} for name in ORDER[4:]
        },
        "diagnostics": {name: lookup[name]["diagnostics"] for name in ORDER},
        "failures": [
            "87-frame run invalid: boundary lifetime used sparse source IDs",
            "70-frame run invalid: outdoor depth_scale default overrode Replica calibration",
        ],
    }
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "reference": {"path": str(REFERENCE), "sha256": digest(REFERENCE)},
        "v7_run": str(V7_RUN),
        "runs": {"control": str(args.control_run), "boundary": str(args.boundary_run),
                 "hybrid": str(args.hybrid_run)},
        "validations": validations,
        "radseg_cache": {"path": "/runs/radseg-replica-v1/office0",
                         "manifest_sha256": digest(Path("/runs/radseg-replica-v1/office0/manifest.json"))},
        "replica_depth_calibration": {"path": "/data/Replica/cam_params.json", "units_per_m": 6553.5,
                                      "sha256": digest(Path("/data/Replica/cam_params.json"))},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    metrics_plot(rows, output); deltas_plot(rows, output); semantic_plot(rows, output); timing_plot(rows, output)
    ellipsoids = {
        "boundary": ellipsoid_rows(args.boundary_run, output, "07_boundary_ellipsoid_rows", False),
        "hybrid": ellipsoid_rows(args.hybrid_run, output, "08_hybrid_ellipsoid_rows", True),
    }
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")
    lifecycle_plot(args.boundary_run, args.hybrid_run, output)
    semantic_top_views(args.boundary_run, args.hybrid_run, output)


if __name__ == "__main__":
    main()
