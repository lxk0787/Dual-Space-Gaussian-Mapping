#!/usr/bin/env python3
"""Generate the frozen two-scene continuously incremental instance-GMM report."""

from __future__ import annotations

import argparse
import csv
import gc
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
METHODS = (
    "OVI",
    "OVI-label GMM oracle",
    "old causal GMMap",
    "boundary anchors",
    "reversible partition",
    "TrackFirst v7",
    "Responsibility-OT v10",
    "online lineage v2",
    "final-surface GMM v4",
    "periodic online GMM v1",
    "incremental online GMM v2",
)
CORE = (
    "OVI", "OVI-label GMM oracle", "old causal GMMap", "boundary anchors",
    "final-surface GMM v4", "periodic online GMM v1",
    "incremental online GMM v2",
)
COLORS = {
    name: plt.get_cmap("tab20")(index / max(1, len(METHODS) - 1))
    for index, name in enumerate(METHODS)
}
CURRENT_ROOT = Path("/runs/ovi-incremental-gmm-v2-full200/gmmap_ovi_instance_gmm")
CURRENT_LABEL = "incremental online GMM v2"
SCENE_SCOPE_LABEL = "office0/room0 seed-0 macro"
INTEGRATION_COMMIT = "3d0f110"
OVI_DEV_COMMIT = "ed803b7"
DECODE_CONTROLS = {
    "periodic online GMM v1": Path("/runs/ovi-online-stable-gmm-v1-two-scene200/gmmap_ovi_instance_gmm"),
    "final-surface GMM v4": Path("/runs/ovi-instance-gmm-2048-surface-v4-persisted/gmmap_ovi_instance_gmm"),
}
SOURCES = {
    "v4": Path("reports/latest/ovi_instance_gmm_2048_surface_v4_four_scene200/scene_wise.json"),
    "anchors": Path("reports/latest/spatial_anchor/full_anchor_metrics_per_scene.json"),
    "partition": Path("reports/latest/reversible_partition_v2/full200/scene_wise.json"),
    "track_first": Path("reports/latest/track_first_v7_four_scene200/metrics_per_scene.json"),
    "v10": Path("reports/latest/responsibility_ot_v10_four_scene200/scene_wise.json"),
    "stable": Path("reports/latest/ovi_online_stable_gmm_v1_two_scene200/scene_wise.json"),
}


def read(path: Path) -> dict | list:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig: plt.Figure, output: Path, stem: str) -> None:
    path = output / stem
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def metric_values(row: dict) -> dict:
    source = row.get("metrics", row)
    return {key: float(source[key]) for key in METRICS}


def diagnostic_values(row: dict) -> dict:
    source = row.get("diagnostics", {})
    if "instance_partition_diagnostics" in row:
        source = row["instance_partition_diagnostics"].get("fragmentation_merge", source)
    return {
        "unlabeled": source.get("unlabeled", source.get("foreground_unlabeled_fraction")),
        "fragmentation": source.get("fragmentation", source.get("fragmentation_error")),
        "merge": source.get("merge", source.get("merge_error")),
    }


def normalized(row: dict, method: str) -> dict:
    return {
        "scene": row["scene"], "seed": int(row.get("seed", 0)), "condition": method,
        "status": row.get("status", "success"), "metrics": metric_values(row),
        "diagnostics": diagnostic_values(row),
        "semantic_per_class": row.get("semantic_per_class", {}),
        "run_dir": row.get("run_dir"),
    }


def select(rows: list[dict], scene: str, condition: str) -> dict:
    matches = [row for row in rows if row.get("scene") == scene and row.get("condition") == condition]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {scene}/{condition} row, found {len(matches)}")
    return matches[0]


def historical_rows() -> list[dict]:
    v4 = read(SOURCES["v4"])
    anchors = read(SOURCES["anchors"])
    partition = read(SOURCES["partition"])
    track_first = read(SOURCES["track_first"])
    v10 = read(SOURCES["v10"])
    stable = read(SOURCES["stable"])
    rows = []
    for scene in SCENES:
        for old, new in (
            ("OVI", "OVI"),
            ("OVI-label GMM-2048 oracle", "OVI-label GMM oracle"),
            ("old causal GMMap", "old causal GMMap"),
            ("OVI superpoint-lineage -> GMMap", "online lineage v2"),
            ("OVI-online -> instance GMM-2048 v4", "final-surface GMM v4"),
        ):
            rows.append(normalized(select(v4, scene, old), new))
        rows.append(normalized(select(anchors, scene, "boundary_anchor"), "boundary anchors"))
        rows.append(normalized(select(partition, scene, "partition"), "reversible partition"))
        rows.append(normalized(select(track_first, scene, "structure"), "TrackFirst v7"))
        rows.append(normalized(select(v10, scene, "v10"), "Responsibility-OT v10"))
        rows.append(normalized(select(stable, scene, "stable OVI -> online GMM v1"), "periodic online GMM v1"))
    return rows


def current_row(scene: str, run: Path) -> dict:
    metrics = read(run / "scene_metrics.json")
    source = dict(metrics)
    source.update({"scene": scene, "seed": 0, "run_dir": str(run)})
    row = normalized(source, METHODS[-1])
    row["performance"] = read(run / "performance.json")
    timing_rows = list(csv.DictReader((run / "timing_per_frame.csv").open()))
    row["timing"] = {}
    for key in ("latency_s", "integration_s", "structure_s", "entity_fusion_s", "raycast_s", "vlm_s"):
        values = np.asarray([float(item[key]) for item in timing_rows], np.float64)
        row["timing"][key] = {
            "mean_s": float(values.mean()), "p50_s": float(np.median(values)),
            "p95_s": float(np.percentile(values, 95)),
        }
    return row


def summarize(values: list[float], seed: int) -> dict:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    boot = array[rng.integers(0, len(array), (10_000, len(array)))].mean(axis=1)
    return {
        "mean": float(array.mean()), "std": float(array.std(ddof=1)),
        "scene_bootstrap_95_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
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
        "timing": run / "timing_per_frame.csv",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{scene}: missing {missing}")
    metrics = read(required["metrics"])
    performance = read(required["performance"])
    stats = performance["map_statistics"]
    model = load_model(required["model"])
    checks = {
        "status_success": metrics.get("status") == "success",
        "frames_200_of_200": performance.get("attempted_frames") == performance.get("completed_frames") == 200,
        "budget_cap_2048": 0 < model.component_count <= 2048,
        "model_bytes_match_records": required["model"].stat().st_size == 32 + 48 * model.component_count,
        "one_update_per_frame": stats.get("lineage_gmm_incremental_updates") == 200,
        "one_publish_per_frame": stats.get("lineage_gmm_incremental_publishes") == 200,
        "no_batch_fit": stats.get("lineage_gmm_fits") == 0 and stats.get("ovi_online_surface_fits") == 0,
        "no_full_rebuild": stats.get("lineage_gmm_incremental_full_rebuilds") == 0,
        "no_final_surface_compaction": stats.get("lineage_gmm_final_surface_compactions") == 0,
        "no_final_surface_ingestion": stats.get("lineage_gmm_surface_points") == 0,
        "no_sparse_native_instance_evidence": stats.get("occupied_evidence_entries") == 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"{scene}: failed incremental contract checks {failed}")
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
        "official OVI online\nidentity + semantics",
        "causal frame-count\ncommit / withdraw",
        "weighted 1 cm\nlineage coreset",
        "dirty-cell split/merge\nincremental GMM",
        "immutable model\npublish every frame",
    )
    for index, label in enumerate(labels):
        x = .15 + index * 2.62
        ax.add_patch(FancyBboxPatch((x, 2.7), 2.25, 1.25, boxstyle="round,pad=.07", fc="#E8F1F8", ec="#444"))
        ax.text(x + 1.125, 3.325, label, ha="center", va="center", fontsize=8.5)
        if index:
            ax.add_patch(FancyArrowPatch((x - .37, 3.325), (x, 3.325), arrowstyle="->", mutation_scale=13))
    ax.text(8, 5.3, "Continuous incremental instance GMM v2", ha="center", fontsize=16, weight="bold")
    ax.text(4.2, 1.15, "native GMMap: occupied/free geometry only\n(no instance ID or language embedding)", ha="center", bbox=dict(boxstyle="round", fc="#DDEBF7"))
    ax.text(11.3, 1.15, "OVI retains online identity, view coverage and object-level SigLIP\nGMM replaces deployable instance spatial support", ha="center", bbox=dict(boxstyle="round", fc="#E2F0D9"))
    ax.text(8, .25, "No periodic full fit, final mesh refit, observation replay, or cross-instance Gaussian fusion", ha="center", color="#8B1A1A", weight="bold")
    save(fig, output, "00_technical_route")


def heatmap(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    matrix = np.asarray([[np.mean([lookup[(method, scene)]["metrics"][metric] for scene in SCENES]) for metric in METRICS] for method in METHODS])
    fig, ax = plt.subplots(figsize=(15, 8)); image = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=0, vmax=max(.9, matrix.max()))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="white" if matrix[i, j] < .38 else "black", fontsize=7.5)
    ax.set_xticks(range(len(METRICS)), [m.replace("semantic_", "sem ").replace("instance_", "inst ") for m in METRICS], rotation=35, ha="right")
    ax.set_yticks(range(len(METHODS)), METHODS); ax.set_title(f"{SCENE_SCOPE_LABEL} — all comparable 200-frame methods")
    fig.colorbar(image, ax=ax, label="score")
    save(fig, output, "01_complete_metric_heatmap")


def grouped(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    selected_metrics = ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou", "semantic_macc", "semantic_instance_ap50")
    fig, axes = plt.subplots(3, 2, figsize=(16, 12)); x = np.arange(len(SCENES)); width = .88 / len(CORE)
    for ax, metric in zip(axes.flat, selected_metrics):
        for index, method in enumerate(CORE):
            values = [lookup[(method, scene)]["metrics"][metric] for scene in SCENES]
            ax.bar(x + (index - (len(CORE)-1)/2) * width, values, width, color=COLORS[method], label=method)
        ax.set_xticks(x, SCENES); ax.set_title(metric); ax.grid(axis="y", alpha=.2)
    axes.flat[0].legend(ncol=2, fontsize=7)
    save(fig, output, "02_core_scene_comparison")


def paired_delta(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    baselines = ("OVI", "OVI-label GMM oracle", "old causal GMMap", "final-surface GMM v4", "periodic online GMM v1")
    keys = ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou", "semantic_macc", "semantic_instance_ap50")
    matrix = np.asarray([[np.mean([lookup[(METHODS[-1], scene)]["metrics"][key] - lookup[(baseline, scene)]["metrics"][key] for scene in SCENES]) for key in keys] for baseline in baselines])
    limit = max(.01, np.abs(matrix).max())
    fig, ax = plt.subplots(figsize=(13, 5)); image = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]): ax.text(j, i, f"{matrix[i,j]:+.3f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(keys)), keys, rotation=30, ha="right"); ax.set_yticks(range(len(baselines)), [f"{CURRENT_LABEL} − {x}" for x in baselines])
    ax.set_title("Paired two-scene macro differences"); fig.colorbar(image, ax=ax, label="delta")
    save(fig, output, "03_incremental_v2_paired_deltas")


def timing_and_lifecycle(current: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5)); x = np.arange(len(SCENES))
    means = []; p95 = []; update = []; query = []
    lifecycle = []
    for row in current:
        perf = row["performance"]; stats = perf["map_statistics"]
        means.append(perf["elapsed_s"] / perf["completed_frames"]); p95.append(perf["latency_p95_s"])
        update.append(stats["lineage_gmm_incremental_update_us"] / 1e6 / 200)
        query.append(stats["ovi_online_surface_query_us"] / 1e6 / 200)
        lifecycle.append([stats["lineage_gmm_incremental_updates"], stats["lineage_gmm_incremental_rebalances"], stats["ovi_online_surface_validity_commits"], stats["ovi_online_surface_validity_withdrawals"], stats["ovi_online_surface_validity_reactivations"]])
    axes[0].bar(x-.18, means, .18, label="end-to-end mean"); axes[0].bar(x, p95, .18, label="latency P95")
    axes[0].bar(x+.18, query, .18, label="lineage query mean"); axes[0].bar(x+.36, update, .18, label="incremental GMM mean")
    axes[0].set_xticks(x, SCENES); axes[0].set_ylabel("seconds / selected frame"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=.2)
    life = np.asarray(lifecycle); labels = ("updates", "rebalances", "commits", "withdrawals", "reactivations")
    width = .14
    for index, label in enumerate(labels): axes[1].bar(x + (index-2)*width, life[:, index], width, label=label)
    axes[1].set_xticks(x, SCENES); axes[1].set_ylabel("event count"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=.2)
    save(fig, output, "04_timing_and_incremental_lifecycle")


def error_and_semantic_detail(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    methods = ("OVI", "old causal GMMap", "final-surface GMM v4", "periodic online GMM v1", METHODS[-1])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5)); x = np.arange(len(SCENES)); width = .85 / len(methods)
    for ax, key in zip(axes, ("unlabeled", "fragmentation", "merge")):
        for index, method in enumerate(methods):
            values = [lookup[(method, scene)]["diagnostics"][key] for scene in SCENES]
            ax.bar(x + (index-(len(methods)-1)/2)*width, values, width, color=COLORS[method], label=method)
        ax.set_xticks(x, SCENES); ax.set_title(key); ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=7)
    save(fig, output, "05_fragment_merge_unlabeled")

    classes = sorted(set().union(*(lookup[("OVI", scene)]["semantic_per_class"] for scene in SCENES)))
    delta = np.zeros((len(classes), len(SCENES)), np.float64)
    for column, scene in enumerate(SCENES):
        current_semantic = lookup[(METHODS[-1], scene)]["semantic_per_class"]
        baseline_semantic = lookup[("OVI", scene)]["semantic_per_class"]
        for row, name in enumerate(classes):
            delta[row, column] = current_semantic.get(name, {}).get("iou", 0.0) - baseline_semantic.get(name, {}).get("iou", 0.0)
    limit = max(.01, np.abs(delta).max())
    fig, ax = plt.subplots(figsize=(7, max(7, .32*len(classes)))); image = ax.imshow(delta, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(SCENES)), SCENES); ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_title(f"{CURRENT_LABEL} − OVI per-class semantic IoU")
    fig.colorbar(image, ax=ax, label="IoU delta")
    save(fig, output, "06_semantic_class_delta")


def covariance(upper: np.ndarray) -> np.ndarray:
    return np.array([[upper[0], upper[1], upper[2]], [upper[1], upper[3], upper[4]], [upper[2], upper[4], upper[5]]])


def ellipse(ax, mean, cov, color, alpha=.45, linewidth=.5) -> None:
    planar = np.asarray(cov)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0); vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    ax.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]), angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_rows(scene: str, run: Path, output: Path) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(str(run / "serialized_map/map.gmmap"), config=AssociationConfig())
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777", .3)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .6, .55)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2 sigma")
    axes[1].set_title("Row 2 — continuously incremental identity-conditioned instance GMM, 2 sigma")
    for ax in axes: ax.relim(); ax.autoscale_view(); ax.set_aspect("equal"); ax.grid(alpha=.15); ax.set_ylabel("world z [m]")
    axes[1].set_xlabel("world x [m]")
    save(fig, output, f"ellipsoids/{scene}/occupied_free_and_incremental_instance_gmm")
    return {"occupied": len(occupied), "free": len(free), "instance_components": model.component_count, "instance_objects": model.source_instance_count}


def decode_agreement(runs: dict[str, Path]) -> dict:
    result = {}
    for scene, run in runs.items():
        path = run / "postprocessed/instance_map_gt.ply"
        current = np.array(PlyData.read(str(path), mmap=True)["vertex"].data["label"], copy=True)
        scene_result = {
            CURRENT_LABEL: {
                "predicted_ids": int(np.unique(current[current > 0]).size),
                "unlabeled_fraction": float(np.mean(current == 0)),
            }
        }
        for method, root in DECODE_CONTROLS.items():
            control_path = root / scene / "seed-0/postprocessed/instance_map_gt.ply"
            control = np.array(PlyData.read(str(control_path), mmap=True)["vertex"].data["label"], copy=True)
            jointly_labeled = (current > 0) & (control > 0)
            scene_result[method] = {
                "path": str(control_path),
                "predicted_ids": int(np.unique(control[control > 0]).size),
                "unlabeled_fraction": float(np.mean(control == 0)),
                "all_vertex_id_agreement": float(np.mean(current == control)),
                "jointly_labeled_id_agreement": float(np.mean(current[jointly_labeled] == control[jointly_labeled])),
                "jointly_labeled_fraction": float(np.mean(jointly_labeled)),
            }
            del control, jointly_labeled
            gc.collect()
        result[scene] = scene_result
        del current
        gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir; output.mkdir(parents=True, exist_ok=True)
    runs = {scene: CURRENT_ROOT / scene / "seed-0" for scene in SCENES}
    validation = {scene: validate(scene, run) for scene, run in runs.items()}
    rows = historical_rows(); current = [current_row(scene, runs[scene]) for scene in SCENES]; rows.extend(current)
    order = {name: index for index, name in enumerate(METHODS)}
    rows.sort(key=lambda row: (SCENES.index(row["scene"]), order[row["condition"]]))
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    aggregate = {"protocol": {"scenes": list(SCENES), "seed": 0, "frames": "0:2000:10", "bootstrap_resamples": 10_000, "status": "two development scenes, seed 0; not a final paper table"}, "failures": []}
    for method in METHODS:
        aggregate[method] = {metric: summarize([lookup[(method, scene)]["metrics"][metric] for scene in SCENES], 1000 + order[method]*100 + len(metric)) for metric in METRICS}
    for baseline in METHODS[:-1]:
        aggregate[f"paired_incremental_v2_minus_{baseline.replace(' ', '_')}"] = {metric: summarize([lookup[(METHODS[-1], scene)]["metrics"][metric] - lookup[(baseline, scene)]["metrics"][metric] for scene in SCENES], 5000 + len(metric)) for metric in METRICS}
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "integration_commit": INTEGRATION_COMMIT,
        "ovi_dev_commit": OVI_DEV_COMMIT,
        "preset": "indoor_ovi_instance_gmm_2048_incremental_v2",
        "validation": validation,
        "sources": {name: {"path": str(path), "sha256": digest(path)} for name, path in SOURCES.items()},
        "failures": [],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    architecture(output); heatmap(rows, output); grouped(rows, output); paired_delta(rows, output); timing_and_lifecycle(current, output); error_and_semantic_detail(rows, output)
    (output / "decode_agreement.json").write_text(json.dumps(decode_agreement(runs), indent=2, sort_keys=True) + "\n")
    ellipsoids = {scene: ellipsoid_rows(scene, run, output) for scene, run in runs.items()}
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
