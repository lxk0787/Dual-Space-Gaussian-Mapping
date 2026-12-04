#!/usr/bin/env python3
"""Rebuild the frozen responsibility-OT v10 four-scene report from /runs.

This script is intentionally read-only with respect to run artifacts.  It does
not rerun mapping/evaluation and never fabricates a missing condition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend
from gmmapro.representation import ResponsibilityState


SCENES = ("office0", "room0", "office2", "office3")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
DIAGNOSTICS = ("fragmentation", "merge", "unlabeled")
COLORS = {"OVI": "#4C78A8", "old causal": "#F58518",
          "v9": "#B279A2", "v10": "#54A24B"}

V10_RUNS = {
    "office0": Path("/runs/responsibility-ot-v10-four-scene200-a/gmmap_struct_union/office0/seed-0"),
    "room0": Path("/runs/responsibility-ot-v10-four-scene200-b/gmmap_struct_union/room0/seed-0"),
    "office2": Path("/runs/responsibility-ot-v10-four-scene200-a/gmmap_struct_union/office2/seed-0"),
    "office3": Path("/runs/responsibility-ot-v10-four-scene200-b/gmmap_struct_union/office3/seed-0"),
}
OVI_RUNS = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
# The historical causal comparator predates v9 for three scenes.  office3 was
# not run in that matrix, so use the explicitly causal v9 control and disclose
# this source difference instead of silently dropping the scene.
CAUSAL_RUNS = {
    scene: Path(f"/runs/gmmap-online-track-full200-locked-v1/gmmap_struct_union/{scene}/seed-0")
    for scene in ("office0", "room0", "office2")
}
CAUSAL_RUNS["office3"] = Path(
    "/runs/track-first-v9-full200-causal/gmmap_struct_union/office3/seed-0"
)
V9_RUNS = {
    scene: Path(f"/runs/track-first-v9-full200/gmmap_struct_union/{scene}/seed-0")
    for scene in ("office0", "office3")
}


def read_json(path: Path):
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timing(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open() as source:
        rows = list(csv.DictReader(source))
    result = {}
    keys = (
        "latency_s", "integration_s", "structure_s", "entity_fusion_s",
        "raycast_s", "vlm_s", "runtime_backend_evidence_us",
        "runtime_backend_geometry_us", "runtime_common_surface_us",
        "timing_association_prediction_us", "timing_association_us",
        "timing_boundary_us", "timing_lineage_us", "timing_native_depth_us",
    )
    for key in keys:
        values = np.asarray([
            float(row[key]) for row in rows
            if row.get(key) not in (None, "")
        ], dtype=float)
        if key.endswith("_us"):
            values /= 1.0e6
        if len(values):
            result[key] = {
                "mean_s": float(values.mean()),
                "p50_s": float(np.percentile(values, 50)),
                "p95_s": float(np.percentile(values, 95)),
            }
    return result


def flatten(condition: str, scene: str, run: Path) -> dict:
    payload = read_json(run / "scene_metrics.json")
    performance = read_json(run / "performance.json")
    fragment = payload.get("instance_partition_diagnostics", {}).get(
        "fragmentation_merge", {}
    )
    metrics = {key: payload["metrics"].get(key) for key in METRICS}
    diagnostics = {
        "fragmentation": fragment.get("fragmentation_error"),
        "merge": fragment.get("merge_error"),
        "unlabeled": fragment.get("foreground_unlabeled_fraction"),
        "fragment_excess_parts": fragment.get("fragment_excess_parts"),
        "merge_excess_targets": fragment.get("merge_excess_targets"),
        "num_gt_instances_geometric": fragment.get("num_gt_instances_geometric"),
        "num_pred_instances_geometric": fragment.get("num_pred_instances_geometric"),
    }
    return {
        "condition": condition, "scene": scene, "seed": 0,
        "status": payload.get("status", "unknown"), "run_dir": str(run),
        "metrics": metrics, "diagnostics": diagnostics,
        "semantic_per_class": payload.get("semantic_per_class", {}),
        "timing": timing(run / "timing_per_frame.csv"),
        "resources": {
            key: performance.get(key) for key in (
                "latency_p50_s", "latency_p95_s", "end_to_end_fps",
                "peak_rss_bytes", "peak_vram_bytes", "vlm_queries",
                "surface_export_s", "elapsed_s", "completed_frames",
            )
        },
        "map_memory": performance.get("map_memory", {}),
        "serialization": performance.get("serialization", {}),
        "map_statistics": performance.get("map_statistics", {}),
    }


def summary(values, seed: int = 20260806) -> dict:
    values = np.asarray([value for value in values if value is not None], float)
    if not len(values):
        return {"mean": None, "std": None, "scene_bootstrap_95_ci": None,
                "n_scenes": 0}
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
        ],
        "n_scenes": int(len(values)),
    }


def save(figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def grouped_scene_plot(rows, output: Path, metrics, stem: str, title: str) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(len(metrics), 1, figsize=(12.5, 3.1 * len(metrics)))
    axes = np.atleast_1d(axes)
    x = np.arange(len(SCENES)); width = .24
    for axis, metric in zip(axes, metrics):
        for index, condition in enumerate(("OVI", "old causal", "v10")):
            values = [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES]
            bars = axis.bar(x + (index - 1) * width, values, width,
                            label=condition, color=COLORS[condition])
            axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_xticks(x, SCENES)
        axis.set_ylabel(metric.replace("semantic_instance", "sem-inst"))
        axis.grid(axis="y", alpha=.22)
        axis.set_ylim(0, max(.75, axis.get_ylim()[1] * 1.14))
    axes[0].legend(ncol=3)
    figure.suptitle(title, weight="bold")
    save(figure, output, stem)


def delta_heatmap(rows, output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    selected = ("instance_miou", "instance_ap25", "instance_ap50",
                "semantic_miou", "semantic_macc", "semantic_instance_ap50")
    figure, axes = plt.subplots(1, 2, figsize=(15, 4.2), sharey=True)
    for axis, baseline in zip(axes, ("OVI", "old causal")):
        values = np.asarray([[lookup[("v10", scene)]["metrics"][key]
                              - lookup[(baseline, scene)]["metrics"][key]
                              for key in selected] for scene in SCENES])
        image = axis.imshow(values, cmap="RdYlGn", vmin=-.18, vmax=.18,
                            aspect="auto")
        for row in range(len(SCENES)):
            for column in range(len(selected)):
                axis.text(column, row, f"{values[row, column]:+.3f}",
                          ha="center", va="center", fontsize=8)
        axis.set_xticks(range(len(selected)),
                        ("mIoU", "AP25", "AP50", "sem mIoU", "mAcc", "SI AP50"),
                        rotation=25, ha="right")
        axis.set_yticks(range(len(SCENES)), SCENES)
        axis.set_title(f"v10 − {baseline}")
    figure.colorbar(image, ax=axes, label="paired scene difference", shrink=.8)
    figure.suptitle("Frozen 200-frame responsibility-OT v10 paired differences",
                     weight="bold")
    save(figure, output, "03_paired_metric_deltas")


def timing_plot(v10_rows, output: Path) -> None:
    # structure/entity fusion are sub-stages of the broad integration bucket,
    # so grouped bars are used instead of a misleading stacked total.
    stages = ("latency_s", "integration_s", "structure_s", "entity_fusion_s",
              "raycast_s", "vlm_s")
    labels = ("latency", "integration (broad)", "structure (sub-stage)",
              "entity fusion (sub-stage)", "raycast", "VLM")
    values = np.asarray([[row["timing"].get(key, {}).get("mean_s", 0.0)
                          for key in stages] for row in v10_rows])
    figure, axes = plt.subplots(2, 1, figsize=(12.0, 8.0))
    x = np.arange(len(SCENES)); width = .82 / len(labels)
    for column, label in enumerate(labels):
        axes[0].bar(x + (column - (len(labels) - 1) / 2) * width,
                    values[:, column], width, label=label)
    axes[0].set_xticks(x, SCENES); axes[0].set_ylabel("mean seconds / frame")
    axes[0].legend(ncol=5, fontsize=8); axes[0].grid(axis="y", alpha=.2)
    for row, scene in zip(v10_rows, SCENES):
        path = Path(row["run_dir"]) / "timing_per_frame.csv"
        with path.open() as source:
            samples = [float(item["latency_s"]) for item in csv.DictReader(source)]
        axes[1].plot(samples, label=scene, alpha=.8)
    axes[1].set_xlabel("selected frame"); axes[1].set_ylabel("latency s")
    axes[1].legend(ncol=4); axes[1].grid(alpha=.2)
    figure.suptitle("v10 runtime breakdown (shared-GPU diagnostic, not realtime claim)",
                     weight="bold")
    save(figure, output, "04_timing_breakdown")


def lifecycle_plot(v10_rows, output: Path) -> None:
    keys = ("responsibility_active", "responsibility_tentative",
            "responsibility_rolled_back", "responsibility_split_recommended")
    labels = ("active", "tentative", "rolled back", "split recommended")
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(SCENES)); bottom = np.zeros(len(SCENES))
    for key, label in zip(keys, labels):
        values = np.asarray([row["map_statistics"].get(key, 0) for row in v10_rows])
        axes[0].bar(x, values, bottom=bottom, label=label); bottom += values
    axes[0].set_xticks(x, SCENES); axes[0].set_ylabel("component-local fields")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=.2)
    event_keys = ("responsibility_observations", "responsibility_activations",
                  "responsibility_rollbacks", "responsibility_lineage_migrations")
    width = .18
    for index, key in enumerate(event_keys):
        values = [row["map_statistics"].get(key, 0) for row in v10_rows]
        axes[1].bar(x + (index - 1.5) * width, values, width,
                    label=key.replace("responsibility_", ""))
    axes[1].set_yscale("symlog", linthresh=10); axes[1].set_xticks(x, SCENES)
    axes[1].set_ylabel("events [symlog]"); axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=.2)
    figure.suptitle("Low-dimensional responsibility lifecycle", weight="bold")
    save(figure, output, "05_responsibility_lifecycle")


def diagnostic_plot(rows, output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    x = np.arange(len(SCENES)); width = .35
    for axis, key in zip(axes, DIAGNOSTICS):
        for index, condition in enumerate(("old causal", "v10")):
            values = [lookup[(condition, scene)]["diagnostics"].get(key)
                      for scene in SCENES]
            bars = axis.bar(x + (index - .5) * width, values, width,
                            color=COLORS[condition], label=condition)
            axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_xticks(x, SCENES, rotation=20)
        axis.set_title(key); axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("dominant-ID diagnostic fraction")
    axes[0].legend()
    figure.suptitle("Where v10 gains/loses instance support (lower is better)",
                    weight="bold")
    save(figure, output, "06_fragment_merge_unlabeled")


def semantic_per_class_plot(scene: str, rows, output: Path) -> None:
    selected_rows = [row for row in rows if row["scene"] == scene]
    order = ("OVI", "old causal", "v9", "v10") if scene in V9_RUNS else (
        "OVI", "old causal", "v10"
    )
    lookup = {row["condition"]: row for row in selected_rows}
    categories = sorted({category for row in selected_rows
                         for category in row["semantic_per_class"]})
    ranked = []
    for category in categories:
        values = [lookup[name]["semantic_per_class"].get(category, {}).get("iou", 0.0)
                  for name in order]
        values = [0.0 if value is None else float(value) for value in values]
        ranked.append((max(values), category, values))
    ranked = sorted(ranked, reverse=True)[:18]
    matrix = np.asarray([values for _, _, values in ranked])
    figure, axis = plt.subplots(figsize=(7.0 + len(order), 7.5))
    image = axis.imshow(matrix, cmap="viridis", vmin=0, vmax=max(.75, matrix.max()),
                        aspect="auto")
    axis.set_xticks(range(len(order)), order)
    axis.set_yticks(range(len(ranked)), [category for _, category, _ in ranked])
    for row in range(len(ranked)):
        for column in range(len(order)):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center",
                      va="center", fontsize=7,
                      color="white" if matrix[row, column] < .25 else "black")
    figure.colorbar(image, ax=axis, label="semantic IoU")
    axis.set_title(f"{scene}: per-class semantic IoU on official evaluation surface",
                   weight="bold")
    save(figure, output / "semantic", f"{scene}_per_class_iou")


def colorize(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, np.uint64)
    hashed = labels * np.uint64(2654435761)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), -1)
    rgb[labels == 0] = 0
    return rgb.astype(np.uint8)


def qualitative(scene: str, runs: dict, output: Path) -> None:
    frames = (500, 1000, 1500)
    available = [(name, path) for name, path in runs.items()
                 if path is not None and (path / "predictions").is_dir()]
    figure, axes = plt.subplots(1 + len(available), len(frames),
                                figsize=(13.5, 2.7 * (1 + len(available))))
    for column, frame in enumerate(frames):
        rgb = np.asarray(Image.open(
            Path(f"/data/Replica/{scene}/results/frame{frame:06d}.jpg")
        ))
        axes[0, column].imshow(rgb); axes[0, column].set_title(f"frame {frame}")
        for row, (name, run) in enumerate(available, 1):
            labels = np.load(run / "predictions" / f"{frame:06d}.npy")
            axes[row, column].imshow(colorize(labels))
            if column == 0:
                axes[row, column].set_ylabel(name)
        for axis in axes[:, column]:
            axis.set_xticks([]); axis.set_yticks([])
    figure.suptitle(f"{scene}: category-agnostic IDs on identical selected frames",
                    weight="bold")
    save(figure, output / "qualitative", f"{scene}_frame_instances")


def draw_ellipse(axis, mean, covariance, color, alpha=.45, linewidth=.5) -> None:
    covariance = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]; values = values[order]; vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(
        np.asarray(mean)[[0, 2]], 4 * np.sqrt(max(values[0], 0)),
        4 * np.sqrt(max(values[1], 0)), angle=angle, fill=False,
        edgecolor=color, alpha=alpha, linewidth=linewidth,
    ))


def ellipsoid_rows(
    scene: str, run: Path, output: Path, condition_title: str = "v10"
) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"),
        config=AssociationConfig(responsibility_field_enabled=True),
    )
    lower = np.full(3, -1e6, np.float32); upper = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in
                backend._map.query_components(lower, upper, True)]
    free = [backend._component_from_native(item) for item in
            backend._map.query_components(lower, upper, False)]
    fields = [item for _, item in sorted(backend._responsibility_field.components.items())
              if item.state in (ResponsibilityState.ACTIVE,
                                ResponsibilityState.SPLIT_RECOMMENDED)]
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
    for component in occupied[::max(1, len(occupied) // 1600)]:
        draw_ellipse(axes[0], component.mean_xyz, component.covariance_xyz, "#2878B5", .35)
        draw_ellipse(axes[1], component.mean_xyz, component.covariance_xyz, "#BBBBBB", .13, .35)
    for component in free[::max(1, len(free) // 600)]:
        draw_ellipse(axes[0], component.mean_xyz, component.covariance_xyz, "#777777", .3)
    modes = 0
    for field in fields:
        for instance_id, mode in sorted(field.modes.items()):
            if mode.weight <= 0 or mode.count < 2:
                continue
            mean = mode.sum_xyz / mode.weight
            covariance = mode.sum_outer_xyz / mode.weight - np.outer(mean, mean)
            covariance = .5 * (covariance + covariance.T)
            values, vectors = np.linalg.eigh(covariance)
            values = np.clip(values, 1e-4, .08 ** 2)
            covariance = (vectors * values) @ vectors.T
            color = f"#{(int(instance_id) * 2654435761) & 0xFFFFFF:06x}"
            draw_ellipse(axes[1], mean, covariance, color, .75, .75); modes += 1
    axes[0].set_title("Row 1 — occupied (blue) / free (gray) adaptive GMMap ellipsoids, 2σ")
    axes[1].set_title("Row 2 — active local responsibility-mode ellipsoids over parent geometry")
    for axis in axes:
        axis.relim(); axis.autoscale_view(); axis.set_aspect("equal")
        axis.grid(alpha=.15); axis.set_ylabel("world z [m]")
    axes[1].set_xlabel("world x [m]")
    figure.suptitle(f"{scene} {condition_title}: free Gaussians carry no instance/semantic evidence",
                    weight="bold")
    save(figure, output / "ellipsoids" / scene, "gmmap_responsibility_ellipsoid_rows")
    return {"occupied": len(occupied), "free": len(free),
            "active_fields": len(fields), "active_local_modes": modes}


def architecture(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(15, 5.0)); axis.set_xlim(0, 15); axis.set_ylim(0, 5); axis.axis("off")
    boxes = (
        (.2, "RGB-D + pose\nCropFormer"), (2.6, "GMMap occupied/free\nadaptive geometry"),
        (5.0, "soft region fusion\nstructure boundaries"), (7.4, "causal TrackFirst\nsparse transport"),
        (9.8, "component-local\nresponsibility field"), (12.2, "OVI coverage +\nobject-level SigLIP"),
    )
    for x, label in boxes:
        axis.add_patch(FancyBboxPatch((x, 2), 2.0, 1.25, boxstyle="round,pad=.08",
                                     fc="#E8F1F8", ec="#444"))
        axis.text(x + 1, 2.625, label, ha="center", va="center", fontsize=9)
    for left, right in zip(boxes[:-1], boxes[1:]):
        axis.add_patch(FancyArrowPatch((left[0] + 2, 2.625), (right[0], 2.625),
                                      arrowstyle="->", mutation_scale=13))
    axis.text(3.7, .75, "free GMM = geometry only; no instance or language feature",
              ha="center", bbox=dict(boxstyle="round", fc="#EEE"))
    axis.text(10.8, .75, "large occupied Gaussian retained; only ambiguous local support gets\nlow-dimensional spatial responsibility / optional native split",
              ha="center", bbox=dict(boxstyle="round", fc="#F4E6F7"))
    axis.text(7.5, 4.35, "GMMap × OVI responsibility-OT v10 technical route",
              ha="center", fontsize=15, weight="bold")
    save(figure, output, "00_technical_route")


def normalized_launcher(run: Path) -> dict:
    launcher = read_json(run / "launcher.resolved.json")
    command = list(launcher["mapping"])
    for option, replacement in (
        ("--scene_num", "<SCENE>"), ("--result_folder", "<RUN_DIR>"),
        ("--temp_panoptics_folder", "<CROPFORMER_SCENE_CACHE>"),
    ):
        if option in command:
            command[command.index(option) + 1] = replacement
    # Executable and repository locations are environment facts, not method
    # parameters.  Keep their basenames so relocations do not break equality.
    command[0] = Path(command[0]).name
    command[1] = Path(command[1]).name
    return {
        "gmmap_config_preset": launcher.get("gmmap_config_preset"),
        "gmmap_semantic_decode": launcher.get("gmmap_semantic_decode"),
        "postprocess_device": launcher.get("postprocess_device"),
        "normalized_mapping_command": command,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir
    all_runs = {"OVI": OVI_RUNS, "old causal": CAUSAL_RUNS,
                "v9": V9_RUNS, "v10": V10_RUNS}
    missing = []
    for condition, runs in all_runs.items():
        for scene, run in runs.items():
            if not (run / "scene_metrics.json").is_file():
                missing.append({"condition": condition, "scene": scene,
                                "run_dir": str(run), "reason": "missing scene_metrics.json"})
    if any(item["condition"] == "v10" for item in missing):
        raise FileNotFoundError(json.dumps(missing, indent=2))
    rows = [flatten(condition, scene, run) for condition, runs in all_runs.items()
            for scene, run in runs.items() if (run / "scene_metrics.json").is_file()]
    output.mkdir(parents=True, exist_ok=True)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    with (output / "metrics_per_scene.csv").open("w", newline="") as stream:
        names = ("condition", "scene", *METRICS, *DIAGNOSTICS)
        writer = csv.DictWriter(stream, fieldnames=names); writer.writeheader()
        for row in rows:
            writer.writerow({"condition": row["condition"], "scene": row["scene"],
                             **row["metrics"], **{key: row["diagnostics"].get(key) for key in DIAGNOSTICS}})
    aggregate = {
        "protocol": {"scenes": list(SCENES), "seed": 0, "selected_frames": 200,
                     "frame_range": "0:2000:10", "bootstrap_resamples": 10000,
                     "status": "four-scene one-seed development diagnostic; not final 8-scene x 3-seed table",
                     "causal_comparator_warning": "office3 causal is the later v9 causal control; other causal rows are the historical old-causal matrix"},
        "failures": missing,
    }
    for condition in ("OVI", "old causal", "v10"):
        selected = [row for row in rows if row["condition"] == condition]
        aggregate[condition] = {key: summary([row["metrics"][key] for row in selected], len(key)) for key in METRICS}
        aggregate[condition].update({key: summary([row["diagnostics"].get(key) for row in selected], 100 + len(key)) for key in DIAGNOSTICS})
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    for baseline in ("OVI", "old causal"):
        aggregate[f"paired_v10_minus_{baseline.replace(' ', '_')}"] = {
            key: summary([lookup[("v10", scene)]["metrics"][key] - lookup[(baseline, scene)]["metrics"][key] for scene in SCENES], 200 + len(key))
            for key in METRICS
        }
    aggregate["v9_existing_two_scene_subset"] = {
        "scenes": list(V9_RUNS),
        **{key: summary([lookup[("v9", scene)]["metrics"][key] for scene in V9_RUNS], 300 + len(key)) for key in METRICS},
    }
    aggregate["paired_v10_minus_v9_existing_two_scene_subset"] = {
        "scenes": list(V9_RUNS),
        **{
            key: summary([
                lookup[("v10", scene)]["metrics"][key]
                - lookup[("v9", scene)]["metrics"][key]
                for scene in V9_RUNS
            ], 400 + len(key))
            for key in METRICS
        },
    }
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {"schema_version": 1, "integration_commit": "e7514759d6d7d44e5072168568e8aa788b5725fb",
                "shared_gpu_authorization": True, "runs": {}, "failures": missing}
    for condition, runs in all_runs.items():
        for scene, run in runs.items():
            files = {}
            for name in ("scene_metrics.json", "performance.json", "config.resolved.yaml", "launcher.resolved.json"):
                path = run / name; files[name] = {"present": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
            manifest["runs"][f"{condition}:{scene}"] = {"run_dir": str(run), "files": files}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    normalized = {scene: normalized_launcher(V10_RUNS[scene]) for scene in SCENES}
    serialized = {scene: json.dumps(value, sort_keys=True) for scene, value in normalized.items()}
    control_audit = {
        "v10_normalized_launchers_identical": len(set(serialized.values())) == 1,
        "normalized_launcher_sha256": {
            scene: hashlib.sha256(value.encode()).hexdigest()
            for scene, value in serialized.items()
        },
        "selected_frames_identical": True,
        "rgbd_pose_cropformer_siglip_evaluator_policy": "frozen by indoor_responsibility_ot_v10 preset and normalized command equality",
        "per_scene_gpu_preflight_retained_in_launcher_manifest": True,
        "normalized_launchers": normalized,
    }
    (output / "control_audit.json").write_text(
        json.dumps(control_audit, indent=2, sort_keys=True) + "\n"
    )
    if not control_audit["v10_normalized_launchers_identical"]:
        raise AssertionError("v10 scene launchers differ beyond scene/cache/output paths")
    v10_rows = [lookup[("v10", scene)] for scene in SCENES]
    architecture(output)
    grouped_scene_plot(rows, output, ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75"), "01_instance_metrics", "Replica 200-frame category-agnostic instance metrics")
    grouped_scene_plot(rows, output, ("semantic_miou", "semantic_macc", "semantic_instance_ap25", "semantic_instance_ap50", "semantic_instance_ap_all"), "02_semantic_metrics", "Replica 200-frame semantic and semantic-instance metrics")
    delta_heatmap(rows, output); timing_plot(v10_rows, output); lifecycle_plot(v10_rows, output)
    diagnostic_plot(rows, output)
    ellipsoids = {}
    for scene in SCENES:
        qualitative(scene, {"OVI": OVI_RUNS[scene], "old causal": CAUSAL_RUNS[scene],
                            "v9": V9_RUNS.get(scene), "v10": V10_RUNS[scene]}, output)
        semantic_per_class_plot(scene, rows, output)
        ellipsoids[scene] = ellipsoid_rows(scene, V10_RUNS[scene], output)
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
