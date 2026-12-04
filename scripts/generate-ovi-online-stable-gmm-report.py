#!/usr/bin/env python3
"""Generate the two-scene stable-OVI -> online instance-GMM report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from plyfile import PlyData

from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


SCENES = ("office0", "room0")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
CONDITIONS = (
    "OVI", "OVI-label GMM-2048 oracle", "old causal GMMap",
    "OVI-online -> instance GMM-2048 v4", "stable OVI -> online GMM v1",
)
COLORS = {
    "OVI": "#4C78A8", "OVI-label GMM-2048 oracle": "#B279A2",
    "old causal GMMap": "#F58518",
    "OVI-online -> instance GMM-2048 v4": "#E45756",
    "stable OVI -> online GMM v1": "#54A24B",
}
REFERENCE = Path("reports/latest/ovi_instance_gmm_2048_surface_v4_four_scene200/scene_wise.json")
CURRENT_ROOT = Path("/runs/ovi-online-stable-gmm-v1-two-scene200/gmmap_ovi_instance_gmm")
OVI_RUNS = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
V4_RUNS = {
    scene: Path("/runs/ovi-instance-gmm-2048-surface-v4-persisted/")
    / "gmmap_ovi_instance_gmm" / scene / "seed-0"
    for scene in SCENES
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, output: Path, stem: str) -> None:
    path = output / stem
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def diagnostics(metrics: dict) -> dict:
    values = metrics["instance_partition_diagnostics"]["fragmentation_merge"]
    return {
        "unlabeled": values["foreground_unlabeled_fraction"],
        "fragmentation": values["fragmentation_error"],
        "merge": values["merge_error"],
    }


def current_row(scene: str, run: Path) -> dict:
    metrics = read(run / "scene_metrics.json")
    return {
        "condition": CONDITIONS[-1], "scene": scene, "seed": 0,
        "status": metrics["status"], "run_dir": str(run),
        "metrics": {key: metrics["metrics"][key] for key in METRICS},
        "diagnostics": diagnostics(metrics),
        "semantic_per_class": metrics.get("semantic_per_class", {}),
        "performance": read(run / "performance.json"),
    }


def summarize(values: list[float], seed: int) -> dict:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    boot = array[rng.integers(0, len(array), (10000, len(array)))].mean(1)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "scene_bootstrap_95_ci": [
            float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        ],
        "n_scenes": len(array),
    }


def validate(scene: str, run: Path) -> dict:
    required = {
        "metrics": run / "scene_metrics.json",
        "performance": run / "performance.json",
        "config": run / "config.resolved.yaml",
        "launcher": run / "launcher.resolved.json",
        "native_gmmap": run / "serialized_map/map.gmmap",
        "object_table": run / "serialized_map/object_table.npz",
        "model": run / "serialized_map/lineage_instance_gmm.bin",
        "online_observations": run / "serialized_map/lineage_gmm_observation_state.npz",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{scene}: missing {missing}")
    metrics = read(required["metrics"]); perf = read(required["performance"])
    stats = perf["map_statistics"]; model = load_model(required["model"])
    checks = {
        "status_success": metrics.get("status") == "success",
        "frames_200_of_200": perf.get("attempted_frames") == perf.get("completed_frames") == 200,
        "fixed_budget_2048": model.component_count == 2048,
        "fixed_model_bytes_98336": required["model"].stat().st_size == 98_336,
        "four_online_snapshots": stats.get("ovi_online_surface_fits") == 4,
        "fits_match_snapshots": stats.get("lineage_gmm_fits") == 4,
        "no_final_surface_compaction": stats.get("lineage_gmm_final_surface_compactions") == 0,
        "no_entity_surface_ingestion": stats.get("lineage_gmm_surface_points") == 0,
        "no_sparse_native_instance_evidence": stats.get("occupied_evidence_entries") == 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"{scene}: invalid online contract: {failed}; stats={stats}")
    return {
        "checks": checks,
        "artifacts": {
            name: {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
            for name, path in required.items()
        },
    }


def architecture(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 6)); ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis("off")
    labels = (
        "RGB-D + GT pose\nCropFormer + depth regions",
        "OVI LabelVoxel\nexact online tracking",
        "3-frame stable\nlineage gate",
        "lineage-local 1 cm\ncausal coreset",
        "50-frame periodic\nGMM snapshot",
        "GMM likelihood\non common surface",
    )
    for i, label in enumerate(labels):
        x = .15 + i * 2.62
        ax.add_patch(FancyBboxPatch((x, 2.7), 2.25, 1.25, boxstyle="round,pad=.07", fc="#E8F1F8", ec="#444"))
        ax.text(x + 1.125, 3.325, label, ha="center", va="center", fontsize=8.5)
        if i:
            ax.add_patch(FancyArrowPatch((x - .37, 3.325), (x, 3.325), arrowstyle="->", mutation_scale=13))
    ax.text(8, 5.3, "Stable OVI identity -> causal surface observations -> periodic instance GMM", ha="center", fontsize=15, weight="bold")
    ax.text(4.1, 1.15, "native GMMap: occupied/free geometry only\n(no instance ID, no language embedding)", ha="center", bbox=dict(boxstyle="round", fc="#DDEBF7"))
    ax.text(11.2, 1.15, "OVI retains identity, view coverage and object-level SigLIP\nGMM replaces only final spatial support", ha="center", bbox=dict(boxstyle="round", fc="#E2F0D9"))
    ax.text(8, .25, "Causal observations, but snapshot fitting is periodic batch reconstruction—not constant-time incremental EM", ha="center", color="#A33", weight="bold")
    save(fig, output, "00_technical_route")


def grouped(rows: list[dict], output: Path, metrics: tuple[str, ...], stem: str) -> None:
    lookup = {(r["condition"], r["scene"]): r for r in rows}
    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, 2.7 * len(metrics)))
    axes = np.atleast_1d(axes); x = np.arange(len(SCENES)); width = .86 / len(CONDITIONS)
    for ax, metric in zip(axes, metrics):
        for index, condition in enumerate(CONDITIONS):
            values = [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES]
            bars = ax.bar(x + (index - 2) * width, values, width, color=COLORS[condition], label=condition)
            ax.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        ax.set_xticks(x, SCENES); ax.set_ylabel(metric); ax.grid(axis="y", alpha=.2)
        ax.set_ylim(0, max(.75, ax.get_ylim()[1] * 1.18))
    axes[0].legend(ncol=3, fontsize=7.3)
    save(fig, output, stem)


def diagnostics_plot(rows: list[dict], output: Path) -> None:
    lookup = {(r["condition"], r["scene"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8)); x = np.arange(2); width = .86 / 5
    for ax, key in zip(axes, ("unlabeled", "fragmentation", "merge")):
        for i, condition in enumerate(CONDITIONS):
            ax.bar(x + (i - 2) * width, [lookup[(condition, s)]["diagnostics"][key] for s in SCENES], width, color=COLORS[condition], label=condition)
        ax.set_xticks(x, SCENES); ax.set_title(key); ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=7)
    save(fig, output, "03_partition_errors")


def runtime_plot(rows: list[dict], output: Path) -> None:
    lookup = {(r["condition"], r["scene"]): r for r in rows}
    online = ("OVI", "old causal GMMap", "OVI-online -> instance GMM-2048 v4", CONDITIONS[-1])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5)); x = np.arange(2); width = .82 / 4
    for i, condition in enumerate(online):
        axes[0].bar(x + (i - 1.5) * width, [lookup[(condition, s)]["performance"]["latency_p50_s"] for s in SCENES], width, color=COLORS[condition], label=condition)
    axes[0].set_xticks(x, SCENES); axes[0].set_ylabel("P50 s / selected frame"); axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=.2)
    query = []; fit = []
    for scene in SCENES:
        stats = lookup[(CONDITIONS[-1], scene)]["performance"]["map_statistics"]
        query.append(stats["ovi_online_surface_query_us"] / 1e6 / 200)
        fit.append(stats["ovi_online_surface_fit_us"] / 1e6 / 200)
    axes[1].bar(x, query, .55, label="stable-label surface query")
    axes[1].bar(x, fit, .55, bottom=query, label="periodic GMM snapshots amortized")
    axes[1].set_xticks(x, SCENES); axes[1].set_ylabel("seconds / frame"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=.2)
    save(fig, output, "04_runtime")


def covariance(upper: np.ndarray) -> np.ndarray:
    return np.array([[upper[0], upper[1], upper[2]], [upper[1], upper[3], upper[4]], [upper[2], upper[4], upper[5]]])


def ellipse(ax, mean, cov, color, alpha=.45, linewidth=.5) -> None:
    cov = np.asarray(cov)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(cov); order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0); vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    ax.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]), angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_rows(scene: str, run: Path, output: Path) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(str(run / "serialized_map/map.gmmap"), config=AssociationConfig())
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(x) for x in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(x) for x in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777", .3)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .6, .55)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2 sigma")
    axes[1].set_title("Row 2 — stable-OVI identity-conditioned online GMM snapshot, 2 sigma")
    for ax in axes: ax.relim(); ax.autoscale_view(); ax.set_aspect("equal"); ax.grid(alpha=.15); ax.set_ylabel("world z [m]")
    axes[1].set_xlabel("world x [m]")
    save(fig, output, f"ellipsoids/{scene}/occupied_free_and_online_instance_gmm")
    return {"occupied": len(occupied), "free": len(free), "instance_components": model.component_count, "instance_objects": model.source_instance_count}


def topview(scene: str, run: Path, output: Path) -> None:
    sources = (
        ("GT", Path(f"/data/ovi_cache/gt/replica/{scene}/gt_instance_mesh.ply")),
        ("OVI", OVI_RUNS[scene] / "postprocessed/instance_map_gt.ply"),
        ("v4 final-surface control", V4_RUNS[scene] / "postprocessed/instance_map_gt.ply"),
        ("online stable GMM", run / "postprocessed/instance_map_gt.ply"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(19, 5), sharex=True, sharey=True)
    for ax, (title, path) in zip(axes, sources):
        data = PlyData.read(str(path))["vertex"].data
        points = np.column_stack((data["x"], data["z"])); labels = np.asarray(data["label"], np.uint64)
        stride = max(1, len(points)//150000); ids = np.arange(0, len(points), stride)
        value = labels[ids] * np.uint64(2654435761)
        colors = np.stack(((value>>16)&255, (value>>8)&255, value&255), -1).astype(float)/255
        colors[labels[ids] == 0] = 0
        ax.scatter(points[ids, 0], points[ids, 1], s=.15, c=colors, rasterized=True)
        ax.set_title(title); ax.set_aspect("equal"); ax.grid(alpha=.1); ax.set_xlabel("world x [m]")
    axes[0].set_ylabel("world z [m]")
    save(fig, output, f"qualitative/{scene}_surface_topview")


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir; output.mkdir(parents=True, exist_ok=True)
    runs = {scene: CURRENT_ROOT / scene / "seed-0" for scene in SCENES}
    validation = {scene: validate(scene, run) for scene, run in runs.items()}
    rows = [r for r in read(REFERENCE) if r["scene"] in SCENES and r["condition"] in CONDITIONS[:-1]]
    rows.extend(current_row(scene, run) for scene, run in runs.items())
    order = {name: i for i, name in enumerate(CONDITIONS)}
    rows.sort(key=lambda r: (SCENES.index(r["scene"]), order[r["condition"]]))
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {(r["condition"], r["scene"]): r for r in rows}
    aggregate = {"protocol": {"scenes": list(SCENES), "seed": 0, "frames": "0:2000:10", "bootstrap_resamples": 10000, "status": "two development scenes, seed 0; not a final main table"}, "failures": []}
    for condition in CONDITIONS:
        aggregate[condition] = {metric: summarize([lookup[(condition, s)]["metrics"][metric] for s in SCENES], 1000 + order[condition]*100 + len(metric)) for metric in METRICS}
    for baseline in CONDITIONS[:-1]:
        aggregate[f"paired_online_minus_{baseline.replace(' ', '_')}"] = {metric: summarize([lookup[(CONDITIONS[-1], s)]["metrics"][metric] - lookup[(baseline, s)]["metrics"][metric] for s in SCENES], 3000 + len(metric)) for metric in METRICS}
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {"schema_version": 1, "integration_commit": "4051644", "ovi_dev_commit": "8ecf3e4", "validation": validation, "reference": {"path": str(REFERENCE), "sha256": digest(REFERENCE)}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    architecture(output); grouped(rows, output, METRICS[:4], "01_instance_metrics"); grouped(rows, output, METRICS[4:], "02_semantic_metrics")
    diagnostics_plot(rows, output); runtime_plot(rows, output)
    ellipsoids = {}
    for scene, run in runs.items():
        topview(scene, run, output); ellipsoids[scene] = ellipsoid_rows(scene, run, output)
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
