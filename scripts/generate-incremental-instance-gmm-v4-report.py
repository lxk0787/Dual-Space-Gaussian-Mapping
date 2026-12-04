#!/usr/bin/env python3
"""Generate the frozen three-scene continuously incremental instance-GMM v4 report."""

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
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from plyfile import PlyData
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "incremental_v2_report", ROOT / "scripts/generate-incremental-instance-gmm-v2-report.py"
)
assert SPEC is not None and SPEC.loader is not None
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)

SCENES = ("office0", "room0", "office2")
CURRENT = "incremental online GMM v4"
METHODS = (
    "OVI",
    "OVI-label GMM oracle",
    "old causal GMMap",
    "online lineage v2",
    "final-surface GMM v4",
    CURRENT,
)
REFERENCE_METHODS = METHODS[:-1]
METRICS = base.METRICS
RUN_ROOT = Path("/runs/ovi-incremental-gmm-v4-full200/gmmap_ovi_instance_gmm")
REFERENCE = ROOT / "reports/latest/ovi_instance_gmm_2048_surface_v4_four_scene200/scene_wise.json"
V2 = ROOT / "reports/latest/incremental_instance_gmm_v2/full200/scene_wise.json"
V4_REPORT = ROOT / "reports/latest/incremental_instance_gmm_v4_three_scene200/scene_wise.json"
PRESET = "indoor_ovi_instance_gmm_2048_incremental_v4"
INTEGRATION_COMMIT = "c3bd0b0"
OVI_COMMIT = "0d037fd"
INCLUDE_INCREMENTAL_V4 = False


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(rows: list[dict], scene: str, condition: str) -> dict:
    matches = [row for row in rows if row.get("scene") == scene and row.get("condition") == condition]
    if len(matches) != 1:
        raise RuntimeError(f"expected one row for {scene}/{condition}, got {len(matches)}")
    return matches[0]


def configure_base() -> None:
    base.SCENES = SCENES
    base.METHODS = METHODS
    base.CORE = METHODS
    base.CURRENT_ROOT = RUN_ROOT
    base.CURRENT_LABEL = CURRENT
    base.SCENE_SCOPE_LABEL = "office0/room0/office2, seed-0 macro"
    base.COLORS = {
        name: plt.get_cmap("tab10")(index / max(1, len(METHODS) - 1))
        for index, name in enumerate(METHODS)
    }


def historical_rows() -> tuple[list[dict], dict[tuple[str, str], str]]:
    source = read(REFERENCE)
    mapping = (
        ("OVI", "OVI"),
        ("OVI-label GMM-2048 oracle", "OVI-label GMM oracle"),
        ("old causal GMMap", "old causal GMMap"),
        ("OVI superpoint-lineage -> GMMap", "online lineage v2"),
        ("OVI-online -> instance GMM-2048 v4", "final-surface GMM v4"),
    )
    rows: list[dict] = []
    run_dirs: dict[tuple[str, str], str] = {}
    for scene in SCENES:
        for old, new in mapping:
            source_row = select(source, scene, old)
            rows.append(base.normalized(source_row, new))
            run_dirs[(scene, new)] = source_row.get("run_dir", "")
    if INCLUDE_INCREMENTAL_V4:
        v4_rows = read(V4_REPORT)
        for scene in SCENES:
            source_row = select(v4_rows, scene, "incremental online GMM v4")
            rows.append(base.normalized(source_row, "incremental online GMM v4"))
            run_dirs[(scene, "incremental online GMM v4")] = source_row.get(
                "run_dir", ""
            )
    return rows, run_dirs


def validation(scene: str, run: Path) -> dict:
    result = base.validate(scene, run)
    performance = read(run / "performance.json")
    stats = performance["map_statistics"]
    with np.load(run / "serialized_map/lineage_gmm_observation_state.npz") as state:
        raw_cell_count = int(state["lineage_gmm_cell_keys"].shape[0])
        model_cell_count = int(state["lineage_gmm_model_cell_keys"].shape[0])
    causal_checks = {
        "causal_commit_enabled": stats.get("ovi_online_surface_validity_commits", 0) > 0,
        "conflict_consensus_exercised": stats.get("lineage_gmm_incremental_conflict_coordinates", 0) > 0,
        "conflict_suppression_exercised": stats.get("lineage_gmm_incremental_conflict_suppressions", 0) > 0,
        "native_gmmap_has_no_instance_evidence": stats.get("occupied_evidence_entries") == 0,
        "redundant_raw_cells_omitted": raw_cell_count == 0,
        "reversible_model_moments_serialized": model_cell_count > 0,
    }
    failed = [name for name, passed in causal_checks.items() if not passed]
    if failed:
        raise RuntimeError(f"{scene}: failed incremental-candidate checks: {failed}")
    result["incremental_candidate_checks"] = causal_checks
    result["serialized_observation_cells"] = {
        "raw_1cm": raw_cell_count,
        "model_4cm": model_cell_count,
    }
    return result


def summarize(values: list[float], seed: int) -> dict:
    return base.summarize(values, seed)


def controlled_v2_current_config_diff(scene: str, current_run: Path) -> dict:
    v2_run = Path("/runs/ovi-incremental-gmm-v2-full200/gmmap_ovi_instance_gmm") / scene / "seed-0"
    if not v2_run.is_dir():
        return {"status": "not_available", "reason": "incremental v2 was not run for this scene"}
    def flatten(value, prefix=""):
        if not isinstance(value, dict):
            return {prefix: value}
        result = {}
        for key, item in value.items():
            result.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return result
    left = flatten(yaml.safe_load((v2_run / "config.resolved.yaml").read_text()))
    right = flatten(yaml.safe_load((current_run / "config.resolved.yaml").read_text()))
    differences = {
        key: {"v2": left.get(key), "current": right.get(key)}
        for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)
    }
    expected_algorithm = {
        "arguments.gmmap_lineage_gmm_conflict_consensus_ratio",
        "arguments.gmmap_lineage_gmm_drop_raw_cells",
        "arguments.gmmap_lineage_gmm_minimum_cell_views",
        "arguments.gmmap_lineage_gmm_minimum_cell_views_conflicts_only",
        "arguments.gmmap_online_ovi_surface_causal_commit",
        "arguments.gmmap_online_ovi_surface_cell_query",
        "arguments.gmmap_online_ovi_surface_min_observed_points",
        "arguments.gmmap_online_ovi_surface_query_threads",
        "arguments.gmmap_parallel_ovi_gmmap_integration",
    }
    ignored_runtime = {"arguments.result_folder", "derived.cuda_visible_devices"}
    unexpected = sorted(set(differences) - expected_algorithm - ignored_runtime)
    if unexpected:
        raise RuntimeError(f"{scene}: unexpected v2/current resolved config differences: {unexpected}")
    return {"status": "controlled", "differences": differences, "unexpected": unexpected}


def architecture(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(17, 6.2))
    ax.set_xlim(0, 17); ax.set_ylim(0, 6.2); ax.axis("off")
    labels = (
        "RGB-D + GT pose\nCropFormer + depth regions",
        "official OVI online\ntracking + object SigLIP",
        "causal retractable\nlineage commit",
        "weighted 1 cm\nlineage coreset",
        "4 cm local CF\nsplit / Ward merge",
        "conflict consensus\nreversible support",
        "immutable instance GMM\npublish every frame",
    )
    for index, label in enumerate(labels):
        x = .12 + index * 2.4
        ax.add_patch(FancyBboxPatch((x, 2.7), 2.05, 1.2, boxstyle="round,pad=.06", fc="#E8F1F8", ec="#444"))
        ax.text(x + 1.025, 3.3, label, ha="center", va="center", fontsize=8.2)
        if index:
            ax.add_patch(FancyArrowPatch((x - .34, 3.3), (x, 3.3), arrowstyle="->", mutation_scale=12))
    ax.text(8.5, 5.45, CURRENT, ha="center", fontsize=16, weight="bold")
    ax.text(4.2, 1.12, "native GMMap: occupied/free geometry only\n(no instance ID; no language embedding)", ha="center", bbox=dict(boxstyle="round", fc="#DDEBF7"))
    ax.text(12.1, 1.12, "OVI identity/view coverage/SigLIP stay object-level\nGMM is causal deployable spatial support", ha="center", bbox=dict(boxstyle="round", fc="#E2F0D9"))
    ax.text(8.5, .22, "No final-mesh refit, periodic batch GMM rebuild, GT feedback, or cross-instance Gaussian fusion", ha="center", color="#8B1A1A", weight="bold")
    base.save(fig, output, "00_technical_route")


def paired_delta(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    baselines = METHODS[:-1]
    keys = ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou", "semantic_macc", "semantic_instance_ap50")
    matrix = np.asarray([
        [np.mean([lookup[(CURRENT, scene)]["metrics"][key] - lookup[(baseline, scene)]["metrics"][key] for scene in SCENES]) for key in keys]
        for baseline in baselines
    ])
    limit = max(.01, float(np.abs(matrix).max()))
    fig, ax = plt.subplots(figsize=(13, 5.4))
    image = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, f"{matrix[row, column]:+.3f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(keys)), keys, rotation=30, ha="right")
    ax.set_yticks(range(len(baselines)), [f"current − {name}" for name in baselines])
    ax.set_title("Paired three-scene macro differences")
    fig.colorbar(image, ax=ax, label="delta")
    base.save(fig, output, "03_incremental_candidate_paired_deltas")


def diagnostics(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    selected = ("OVI", "OVI-label GMM oracle", "old causal GMMap", "final-surface GMM v4", CURRENT)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5)); x = np.arange(len(SCENES)); width = .86 / len(selected)
    for ax, key in zip(axes, ("unlabeled", "fragmentation", "merge")):
        for index, method in enumerate(selected):
            values = [lookup[(method, scene)]["diagnostics"][key] for scene in SCENES]
            ax.bar(x + (index - 2) * width, values, width, color=base.COLORS[method], label=method)
        ax.set_xticks(x, SCENES); ax.set_title(key); ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=7)
    base.save(fig, output, "05_fragment_merge_unlabeled")

    classes = sorted(set().union(*(lookup[("OVI", scene)]["semantic_per_class"] for scene in SCENES)))
    delta = np.zeros((len(classes), len(SCENES)), np.float64)
    for column, scene in enumerate(SCENES):
        current = lookup[(CURRENT, scene)]["semantic_per_class"]
        ovi = lookup[("OVI", scene)]["semantic_per_class"]
        for row, name in enumerate(classes):
            delta[row, column] = current.get(name, {}).get("iou", 0.0) - ovi.get(name, {}).get("iou", 0.0)
    limit = max(.01, float(np.abs(delta).max()))
    fig, ax = plt.subplots(figsize=(8, max(7, .32 * len(classes))))
    image = ax.imshow(delta, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(SCENES)), SCENES); ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_title(f"{CURRENT} − OVI per-class semantic IoU")
    fig.colorbar(image, ax=ax, label="IoU delta")
    base.save(fig, output, "06_semantic_class_delta")


def two_scene_history(current: list[dict], output: Path) -> dict:
    """Keep older methods comparable without pretending that office2 exists."""
    rows = read(V2)
    rows.extend(row for row in current if row["scene"] in ("office0", "room0"))
    methods = list(dict.fromkeys(row["condition"] for row in rows))
    scenes = ("office0", "room0")
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    missing = {method: [scene for scene in scenes if (method, scene) not in lookup] for method in methods}
    if any(missing.values()):
        raise RuntimeError(f"incomplete two-scene history: {missing}")
    summary = {
        "protocol": {"scenes": list(scenes), "seed": 0, "selected_frames": "0:2000:10",
                     "status": "historical two-scene comparison; office2 is intentionally absent"},
        "methods": {
            method: {metric: summarize([lookup[(method, scene)]["metrics"][metric] for scene in scenes], 9000 + len(method) * 10 + len(metric))
                     for metric in METRICS}
            for method in methods
        },
        "rows": rows,
        "missing": {"office2": "not all historical methods were run; no imputation"},
    }
    (output / "two_scene_history.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    matrix = np.asarray([[summary["methods"][method][metric]["mean"] for metric in METRICS] for method in methods])
    fig, ax = plt.subplots(figsize=(15, max(7, .55 * len(methods))))
    image = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=0, vmax=max(.9, float(matrix.max())))
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(column, row, f"{value:.3f}", ha="center", va="center", fontsize=7.3,
                    color="white" if value < .38 else "black")
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=35, ha="right")
    ax.set_yticks(range(len(methods)), methods)
    ax.set_title("office0/room0 complete historical comparison (seed 0, 200 selected frames)")
    fig.colorbar(image, ax=ax, label="score")
    base.save(fig, output, "07_two_scene_complete_history")
    return summary


def qualitative(scene: str, current_run: Path, ovi_run: Path, output: Path) -> None:
    ovi_vertex = PlyData.read(str(ovi_run / "postprocessed/instance_map_gt.ply"), mmap=True)["vertex"].data
    current_vertex = PlyData.read(str(current_run / "postprocessed/instance_map_gt.ply"), mmap=True)["vertex"].data
    if len(ovi_vertex) != len(current_vertex):
        raise RuntimeError(f"{scene}: qualitative surfaces do not share vertex count")
    ovi_label = np.asarray(ovi_vertex["label"]).astype(np.int64)
    current_label = np.asarray(current_vertex["label"]).astype(np.int64)
    ovi_ids = np.unique(ovi_label[ovi_label > 0]); current_ids = np.unique(current_label[current_label > 0])
    overlap = np.zeros((len(current_ids), len(ovi_ids)), np.int64)
    ovi_index = {int(value): index for index, value in enumerate(ovi_ids)}
    current_index = {int(value): index for index, value in enumerate(current_ids)}
    valid = (ovi_label > 0) & (current_label > 0)
    pairs, counts = np.unique(np.column_stack((current_label[valid], ovi_label[valid])), axis=0, return_counts=True)
    for (current_id, ovi_id), count in zip(pairs, counts):
        overlap[current_index[int(current_id)], ovi_index[int(ovi_id)]] = int(count)
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    remap = {int(current_ids[row]): int(ovi_ids[column]) for row, column in zip(rows, columns) if overlap[row, column] > 0}
    next_id = int(ovi_ids.max(initial=0)) + 1
    for current_id in current_ids:
        if int(current_id) not in remap:
            remap[int(current_id)] = next_id; next_id += 1
    aligned = np.zeros_like(current_label)
    for current_id, display_id in remap.items():
        aligned[current_label == current_id] = display_id

    def colors(label: np.ndarray) -> np.ndarray:
        unsigned = label.astype(np.uint32)
        color = ((unsigned * np.uint32(2654435761)) & np.uint32(0xFFFFFF)).astype(np.uint32)
        rgb = np.column_stack(((color >> 16) & 255, (color >> 8) & 255, color & 255)) / 255.0
        rgb[label == 0] = .82
        return rgb

    step = max(1, len(ovi_vertex) // 180_000)
    x = np.asarray(ovi_vertex["x"])[::step]; z = np.asarray(ovi_vertex["z"])[::step]
    disagreement = np.zeros((len(ovi_label), 3), np.float64); disagreement[:] = .82
    disagreement[(ovi_label == aligned) & (ovi_label > 0)] = (.35, .70, .35)
    disagreement[(ovi_label > 0) & (aligned == 0)] = (.85, .15, .12)
    disagreement[(ovi_label > 0) & (aligned > 0) & (ovi_label != aligned)] = (1.0, .55, .08)
    panels = (
        ("OVI labels on common surface", colors(ovi_label)),
        (f"{CURRENT} (one-to-one color aligned)", colors(aligned)),
        ("Agreement: green / wrong: orange / unlabeled: red", disagreement),
    )
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), sharex=True, sharey=True)
    for ax, (title, rgb) in zip(axes, panels):
        ax.scatter(x, z, c=rgb[::step], s=.18, rasterized=True); ax.set_aspect("equal"); ax.set_title(title); ax.grid(alpha=.12)
        ax.set_xlabel("world x [m]")
    axes[0].set_ylabel("world z [m]")
    base.save(fig, output, f"qualitative/{scene}/top_view_ovi_vs_incremental_candidate")


def main() -> None:
    global CURRENT, METHODS, RUN_ROOT, PRESET, INTEGRATION_COMMIT, OVI_COMMIT
    global INCLUDE_INCREMENTAL_V4
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--current-label", default=CURRENT)
    parser.add_argument("--preset", default=PRESET)
    parser.add_argument("--integration-commit", default=INTEGRATION_COMMIT)
    parser.add_argument("--ovi-commit", default=OVI_COMMIT)
    parser.add_argument("--include-incremental-v4", action="store_true")
    parser.add_argument("--failure", action="append", default=[])
    args = parser.parse_args(); output = args.output_dir; output.mkdir(parents=True, exist_ok=True)
    RUN_ROOT = args.run_root
    CURRENT = args.current_label
    PRESET = args.preset
    INTEGRATION_COMMIT = args.integration_commit
    OVI_COMMIT = args.ovi_commit
    INCLUDE_INCREMENTAL_V4 = bool(args.include_incremental_v4)
    METHODS = (
        (*REFERENCE_METHODS, "incremental online GMM v4", CURRENT)
        if INCLUDE_INCREMENTAL_V4
        else (*REFERENCE_METHODS, CURRENT)
    )
    configure_base()
    runs = {scene: RUN_ROOT / scene / "seed-0" for scene in SCENES}
    checks = {scene: validation(scene, run) for scene, run in runs.items()}
    rows, run_dirs = historical_rows()
    current = [base.current_row(scene, runs[scene]) for scene in SCENES]
    rows.extend(current)
    order = {name: index for index, name in enumerate(METHODS)}
    rows.sort(key=lambda row: (SCENES.index(row["scene"]), order[row["condition"]]))
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    with (output / "metrics_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("scene", "condition", *METRICS, "unlabeled", "fragmentation", "merge"),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({"scene": row["scene"], "condition": row["condition"], **row["metrics"], **row["diagnostics"]})

    lookup = {(row["condition"], row["scene"]): row for row in rows}
    aggregate = {
        "protocol": {"scenes": list(SCENES), "seed": 0, "selected_frames": "0:2000:10", "bootstrap_resamples": 10_000,
                     "status": "three development/confirmation scenes, seed 0; not a final paper table"},
        "failures": list(args.failure),
        "methods": {},
        "paired_current_deltas": {},
    }
    for method in METHODS:
        aggregate["methods"][method] = {
            metric: summarize([lookup[(method, scene)]["metrics"][metric] for scene in SCENES], 1000 + order[method] * 100 + len(metric))
            for metric in METRICS
        }
    for baseline in METHODS[:-1]:
        aggregate["paired_current_deltas"][baseline] = {
            metric: summarize([lookup[(CURRENT, scene)]["metrics"][metric] - lookup[(baseline, scene)]["metrics"][metric] for scene in SCENES], 5000 + order[baseline] * 100 + len(metric))
            for metric in METRICS
        }
    v2_rows = read(V2)
    aggregate["paired_current_minus_v2_two_scene_only"] = {
        "scenes": ["office0", "room0"],
        "missing": {"office2": "incremental v2 was not run; not imputed"},
        "metrics": {
            metric: summarize([
                lookup[(CURRENT, scene)]["metrics"][metric] - select(v2_rows, scene, "incremental online GMM v2")["metrics"][metric]
                for scene in ("office0", "room0")
            ], 8000 + len(metric)) for metric in METRICS
        },
    }
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    sources = {
        "reference": {"path": str(REFERENCE), "sha256": digest(REFERENCE)},
        "v2": {"path": str(V2), "sha256": digest(V2)},
    }
    if INCLUDE_INCREMENTAL_V4:
        sources["incremental_v4"] = {
            "path": str(V4_REPORT),
            "sha256": digest(V4_REPORT),
        }
    manifest = {
        "schema_version": 1, "integration_commit": INTEGRATION_COMMIT, "ovi_dev_commit": OVI_COMMIT,
        "preset": PRESET, "validation": checks,
        "sources": sources,
        "controlled_v2_current_config_diff": {scene: controlled_v2_current_config_diff(scene, runs[scene]) for scene in SCENES},
        "failures": list(args.failure),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    architecture(output); base.heatmap(rows, output); base.grouped(rows, output); paired_delta(rows, output)
    base.timing_and_lifecycle(current, output); diagnostics(rows, output)
    two_scene_history(current, output)
    ellipsoids = {scene: base.ellipsoid_rows(scene, runs[scene], output) for scene in SCENES}
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")
    for scene in SCENES:
        qualitative(scene, runs[scene], Path(run_dirs[(scene, "OVI")]), output)


if __name__ == "__main__":
    main()
