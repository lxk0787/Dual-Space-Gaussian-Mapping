#!/usr/bin/env python3
"""Generate the audited sequence-0000 same-protocol baseline report."""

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


OLD = Path("/runs/kitti360-naradio-dev100-v4-instdecode/seq0000/seed-0")
NEW = Path("/runs/kitti360-baselines-seq0000-v1")
V17 = Path("/runs/kitti360-v17-dev/frozen-seq0000/seq0000/seed-0")
V17_SWEEP = Path("/runs/kitti360-v17-dev/instance-radius-sweep/summary.json")
METHODS = {
    "gmmap_v17": {
        "display": "GMMap v17-KITTI dev",
        "semantic": V17 / "official_predictions/gmmap/semantic/static",
        "instance": V17 / "official_predictions/gmmap/instance/static",
        "aggregate_semantic": V17 / "official_predictions/gmmap/semantic/static/eval/resultPixelLevelSemanticLabeling.json",
        "aggregate_instance": V17 / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json",
        "raw": V17 / "raw_predictions/gmmap_official_surface.npz",
    },
    "gmmap_v1": {
        "display": "GMMap early v1",
        "semantic": OLD / "official_predictions/gmmap/semantic/static",
        "instance": OLD / "official_predictions/gmmap/instance/static",
        "aggregate_semantic": OLD / "official_predictions/gmmap/semantic/static/eval/resultPixelLevelSemanticLabeling.json",
        "aggregate_instance": OLD / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json",
        "raw": OLD / "raw_predictions/gmmap_official_surface.npz",
    },
    "rayfronts": {
        "display": "RayFronts adapted",
        "semantic": NEW / "rayfronts/official_predictions/semantic",
        "instance": NEW / "rayfronts/official_predictions/instance",
        "aggregate_semantic": NEW / "rayfronts/official_predictions/semantic/eval/resultPixelLevelSemanticLabeling.json",
        "aggregate_instance": NEW / "rayfronts/official_predictions/instance/eval/resultInstanceLevelSemanticLabeling.json",
        "raw": NEW / "rayfronts/raw_predictions.npz",
    },
    "naclip_3d": {
        "display": "NACLIP-3D adapted",
        "semantic": NEW / "naclip_3d/official_predictions/semantic",
        "instance": NEW / "naclip_3d/official_predictions/instance",
        "aggregate_semantic": NEW / "naclip_3d/official_predictions/semantic/eval/resultPixelLevelSemanticLabeling.json",
        "aggregate_instance": NEW / "naclip_3d/official_predictions/instance/eval/resultInstanceLevelSemanticLabeling.json",
        "raw": NEW / "naclip_3d/raw_predictions.npz",
    },
    "ovi_sparse": {
        "display": "OVI sparse-depth adapted",
        "semantic": NEW / "ovi_sparse_adapter_eval/official_predictions/semantic",
        "instance": NEW / "ovi_sparse_adapter_eval/official_predictions/instance",
        "aggregate_semantic": NEW / "ovi_sparse_adapter_eval/official_predictions/semantic/eval/resultPixelLevelSemanticLabeling.json",
        "aggregate_instance": NEW / "ovi_sparse_adapter_eval/official_predictions/instance/eval/resultInstanceLevelSemanticLabeling.json",
        "raw": NEW / "ovi_sparse_adapter_eval/raw_predictions.npz",
    },
}
LABELS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
NAMES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
THING = (11, 26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports/latest/outdoor_kitti360_seq0000_baselines")
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def semantic_diagnostics(gt: dict, predicted: np.ndarray) -> dict:
    truth = np.asarray(gt["semantic"])
    weight = np.asarray(gt["confidence"], np.float64)
    predicted = np.asarray(predicted)
    ious, recalls = {}, {}
    for label, name in zip(LABELS, NAMES):
        gt_mask, pred_mask = truth == label, predicted == label
        intersection = np.sum(weight[gt_mask & pred_mask])
        union = np.sum(weight[gt_mask | pred_mask])
        support = np.sum(weight[gt_mask])
        ious[name] = float(intersection / union) if union > 0 else None
        recalls[name] = float(intersection / support) if support > 0 else None
    valid_iou = [value for value in ious.values() if value is not None]
    valid_recall = [value for value in recalls.values() if value is not None]
    valid = np.isin(truth, LABELS)
    return {
        "miou": float(np.mean(valid_iou)),
        "macc": float(np.mean(valid_recall)),
        "weighted_accuracy": float(np.sum(weight[valid] * (truth[valid] == predicted[valid])) / np.sum(weight[valid])),
        "unlabeled_fraction": float(np.mean(predicted[valid] == 0)),
        "per_class_iou": ious,
        "per_class_recall": recalls,
    }


def retained_prediction_ids(instance_dir: Path, stem: str) -> np.ndarray:
    predicted = np.load(instance_dir / f"{stem}.npy").astype(np.uint32)
    labels = [int(line.split()[0]) for line in (instance_dir / f"{stem}.txt").read_text().splitlines() if line.strip()]
    keep = np.asarray([index + 1 for index, label in enumerate(labels) if label in THING], np.uint32)
    return np.where(np.isin(predicted, keep), predicted, 0).astype(np.uint32)


def instance_diagnostics(gt: dict, predicted: np.ndarray) -> dict:
    truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0).astype(np.uint32)
    predicted = np.asarray(predicted, np.uint32)
    gt_ids, pred_ids, matrix = instance_iou_matrix(truth, predicted, minimum_region_vertices=10)
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        matched = np.zeros(len(gt_ids), np.float64)
        matched[rows] = matrix[rows, columns]
        instance_miou = float(np.mean(matched))
    else:
        instance_miou = 0.0
    return {
        "instance_miou_supplemental": instance_miou,
        "num_gt_instances": int(len(gt_ids)),
        "num_predicted_instances": int(len(pred_ids)),
        **fragmentation_merge_diagnostics(truth, predicted),
    }


def aggregate_row(method: dict) -> dict:
    semantic = load(method["aggregate_semantic"])
    instance = load(method["aggregate_instance"])["averages"]
    return {
        "semantic_miou_official": semantic["averageScoreClasses"],
        "semantic_category_miou_official": semantic["averageScoreCategories"],
        "semantic_per_class_iou_official": semantic["classScores"],
        "instance_ap_official": instance["allAp"],
        "instance_ap25_official": instance["allAp25%"],
        "instance_ap50_official": instance["allAp50%"],
        "instance_per_class_official": instance["classes"],
    }


def macro_diagnostics(method: dict, windows: list) -> dict:
    """Average the four official static windows without hiding a failed window."""
    semantic = [method["windows"][window.prediction_stem]["semantic"] for window in windows]
    instance = [method["windows"][window.prediction_stem]["instance"] for window in windows]
    return {
        "semantic_miou_supplemental": float(np.mean([row["miou"] for row in semantic])),
        "semantic_macc_supplemental": float(np.mean([row["macc"] for row in semantic])),
        "semantic_weighted_accuracy_supplemental": float(np.mean([row["weighted_accuracy"] for row in semantic])),
        "instance_miou_supplemental": float(np.mean([row["instance_miou_supplemental"] for row in instance])),
        "foreground_unlabeled_fraction": float(np.mean([row["foreground_unlabeled_fraction"] for row in instance])),
        "fragmentation_error": float(np.mean([row["fragmentation_error"] for row in instance])),
        "merge_error": float(np.mean([row["merge_error"] for row in instance])),
    }


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def label_scatter(ax, xyz, labels, title, maximum=180_000):
    step = max(1, len(xyz) // maximum)
    ax.scatter(xyz[::step, 0], xyz[::step, 1], c=labels[::step], cmap="tab20", s=0.35, rasterized=True)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("world x [m]")
    ax.set_ylabel("world y [m]")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    windows = [window for window in discover_windows(Path("/data/datasets/kitti360"), 0, "train") if window.kind == "static" and window.start_frame <= 1056 and window.end_frame >= 22]
    scene_wise = {key: {**aggregate_row(value), "windows": {}} for key, value in METHODS.items()}
    for window in windows:
        gt = read_window_points(window.path)
        for key, method in METHODS.items():
            semantic = np.load(method["semantic"] / f"{window.prediction_stem}.npy")
            instances = retained_prediction_ids(method["instance"], window.prediction_stem)
            scene_wise[key]["windows"][window.prediction_stem] = {
                "semantic": semantic_diagnostics(gt, semantic),
                "instance": instance_diagnostics(gt, instances),
            }

    resources = {
        "gmmap_v17": {"latency_mean_s": load(V17 / "scene_metrics.json")["gmmap"]["timing_s"]["mean"], "memory_bytes": 69252391, "serialized_bytes": 17002914, "surface_elements": 150781},
        "gmmap_v1": {"latency_mean_s": 0.3748929422404269, "memory_bytes": 68868428, "serialized_bytes": 16845362, "surface_elements": 150781},
        "rayfronts": {"latency_mean_s": load(NEW / "rayfronts/scene_metrics.json")["latency_s"]["mean"], "memory_bytes": None, "serialized_bytes": (NEW / "rayfronts/official_map.pt").stat().st_size, "surface_elements": 40140},
        "naclip_3d": {"latency_mean_s": load(NEW / "naclip_3d/scene_metrics.json")["latency_s"]["mean"], "memory_bytes": None, "serialized_bytes": (NEW / "naclip_3d/official_map.pt").stat().st_size, "surface_elements": 40140},
        "ovi_sparse": {"latency_mean_s": load(NEW / "ovi_sparse_adapter/seq0000/performance.json")["elapsed_s"] / 87.0, "memory_bytes": 533748336, "serialized_bytes": 443254714, "surface_elements": 12044288},
    }
    failures = [{"method": "OVI strict adapted (unchanged depth fusion)", "attempted_frames": 87, "completed_frames": 0, "objects": 0, "reason": "all official OVI depth-segmentation masks contained zero regions for sparse projected Velodyne depth; every frame was skipped"}]
    references = {
        "semantic_leaderboard_reference_only": {"DeepViewAggregation_miou": 0.5825, "MinkowskiNet_miou": 0.5392, "PointNet++_miou": 0.3566, "PointNet_miou": 0.1307},
        "instance_leaderboard_reference_only": {"PointGroup_ap": 0.3476, "PointGroup_ap50": 0.5361, "PointNet++_clustering_ap": 0.2337, "PointNet++_clustering_ap50": 0.3853},
        "warning": "supervised full KITTI-360 benchmark results; not sequence-0000 open-vocabulary same-input runs",
    }
    provenance = {
        "gmmap_run": {
            "early_v1_integration_commit": "e7dc45cd78e40908b5da0c9547e234dc0690a717",
            "v17_kitti_integration_commit": "32500a97ce22c7b029a8ac6c1dc2adf1e35a7152",
            "prediction_cache_sha256": "46bf3399f951d49c231a3d972534f816e458a962c4fe1aacdbba294239751200",
        },
        "rayfronts_and_naclip": {
            "official_repository_commit": "653182772feb738cfb9ce56b052f868782d46f7a",
            "radio_checkpoint_sha256": "50324e8cb086885126a896ad9ecbac46355cf0e4c1d8363763b01693a4618ff1",
            "naclip_checkpoint_sha256": "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02",
        },
        "ovi_run": {
            "integration_commit": "14148f04fd83405aabdf5b92f0010330960bcf5d",
            "manifest_recorded_parent": "5bee77960b06f0f18c8cf738d2caed98bd402878",
            "exact_adapter_patch_commit": "689ddfc395aec037259e03111733c624651c7a22",
            "cropformer_checkpoint_sha256": "71915b7e9dc63fc662b32c59dff513530a06221c3b22f6de7ff4d6ef82df1128",
        },
    }
    macro = {key: macro_diagnostics(scene_wise[key], windows) for key in METHODS}
    payload = {"schema_version": 1, "protocol": "sequence 0000 development subset; 87 posed frames; static windows only; seed 0", "methods": scene_wise, "macro_diagnostics": macro, "resources": resources, "failures": failures, "references": references, "provenance": provenance}
    (args.output / "scene_wise.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    aggregate = {
        "schema_version": 1,
        "protocol": payload["protocol"],
        "methods": {
            key: {
                **{name: value for name, value in scene_wise[key].items() if name != "windows"},
                **macro[key],
                "resources": resources[key],
            }
            for key in METHODS
        },
        "failures": failures,
        "references": references,
        "provenance": provenance,
        "uncertainty": "not estimated: one development sequence and seed 0 only",
    }
    (args.output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True), encoding="utf-8")

    keys = list(METHODS)
    displays = [METHODS[key]["display"] for key in keys]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].bar(displays, [scene_wise[key]["semantic_miou_official"] for key in keys])
    axes[0].set_ylabel("official semantic mIoU")
    axes[0].tick_params(axis="x", rotation=20)
    width = 0.25
    x = np.arange(len(keys))
    for offset, metric, label in ((-width, "instance_ap25_official", "AP25"), (0, "instance_ap50_official", "AP50"), (width, "instance_ap_official", "AP@[.50:.95]")):
        axes[1].bar(x + offset, [scene_wise[key][metric] for key in keys], width, label=label)
    axes[1].set_xticks(x, displays, rotation=20)
    axes[1].set_ylabel("official instance AP")
    axes[1].legend()
    save(fig, args.output / "overall_metrics.png")

    sweep = load(V17_SWEEP)
    sweep_rows = sweep["rows"]
    selected = load(
        Path("/runs/kitti360-v17-dev/instance-class-scale/summary.json")
    )["rows"][0]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    radii = [row["radius_m"] for row in sweep_rows]
    ax.plot(radii, [row["ap25"] for row in sweep_rows], marker="o", label="uniform-radius AP25")
    ax.plot(radii, [row["ap50"] for row in sweep_rows], marker="o", label="uniform-radius AP50")
    ax.scatter([1.5], [selected["ap25"]], marker="*", s=180, label="query-scale AP25")
    ax.scatter([1.5], [selected["ap50"]], marker="*", s=180, label="query-scale AP50")
    ax.set_xlabel("uniform radius [m] (star: building 2.0 m / car 1.0 m)")
    ax.set_ylabel("official instance AP")
    ax.set_title("Frozen v17 semantic surface · sequence-0000 decoder development")
    ax.grid(alpha=.25)
    ax.legend()
    save(fig, args.output / "v17_instance_radius_sweep.png")

    matrix = np.asarray([[scene_wise[key]["semantic_per_class_iou_official"].get(name) if scene_wise[key]["semantic_per_class_iou_official"].get(name) is not None else np.nan for name in NAMES] for key in keys])
    fig, ax = plt.subplots(figsize=(17, 5.5))
    image = ax.imshow(matrix, vmin=0, vmax=0.75, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=55, ha="right")
    ax.set_yticks(range(len(keys)), displays)
    for row in range(len(keys)):
        for column in range(len(NAMES)):
            if np.isfinite(matrix[row, column]):
                ax.text(column, row, f"{matrix[row,column]:.2f}", ha="center", va="center", fontsize=7, color="white" if matrix[row,column] < .35 else "black")
    fig.colorbar(image, ax=ax, label="official weighted IoU")
    save(fig, args.output / "per_class_semantic_iou.png")

    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(windows))
    for key in keys:
        ax.plot(x, [scene_wise[key]["windows"][w.prediction_stem]["semantic"]["miou"] for w in windows], marker="o", label=METHODS[key]["display"])
    ax.set_xticks(x, [f"{w.start_frame}-{w.end_frame}" for w in windows], rotation=20)
    ax.set_ylabel("window weighted semantic mIoU")
    ax.legend()
    save(fig, args.output / "window_semantic_miou.png")

    diagnostics = ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, diagnostics):
        ax.bar(displays, [np.mean([scene_wise[key]["windows"][w.prediction_stem]["instance"][metric] for w in windows]) for key in keys])
        ax.set_title(metric.replace("_", " "))
        ax.tick_params(axis="x", rotation=25)
    save(fig, args.output / "instance_partition_diagnostics.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].bar(displays, [resources[key]["serialized_bytes"] / 2**20 for key in keys])
    axes[0].set_ylabel("serialized map [MiB]")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(displays, [resources[key]["latency_mean_s"] for key in keys])
    axes[1].set_ylabel("mean mapping latency [s/frame]")
    axes[1].tick_params(axis="x", rotation=20)
    save(fig, args.output / "resource_comparison.png")

    first = windows[0]
    gt = read_window_points(first.path)
    fig, axes = plt.subplots(2, 4, figsize=(23, 11.5))
    label_scatter(axes[0, 0], gt["xyz"], gt["semantic"], "GT semantic · same surface")
    for ax, key in zip(axes.flat[1:6], keys):
        pred = np.load(METHODS[key]["semantic"] / f"{first.prediction_stem}.npy")
        label_scatter(ax, gt["xyz"], pred, METHODS[key]["display"])
    ellipsoid_axis = axes.flat[6]
    ellipsoids = np.load(V17 / "raw_predictions/gmmap_ellipsoids.npz")
    means, covariances, free = ellipsoids["means"], ellipsoids["covariances"], ellipsoids["is_free"].astype(bool)
    gt_low, gt_high = np.percentile(gt["xyz"][:, :2], (0.25, 99.75), axis=0)
    local = np.all((means[:, :2] >= gt_low - 5.0) & (means[:, :2] <= gt_high + 5.0), axis=1)
    for mask, color, alpha, maximum in ((free, "0.55", .14, 700), (~free, "tab:blue", .30, 1200)):
        indices = np.flatnonzero(mask & local)
        indices = indices[::max(1, len(indices)//maximum)]
        patches = []
        for index in indices:
            covariance = covariances[index]
            if covariance.shape == (3, 3):
                ground = covariance[:2, :2]
            else:
                ground = np.asarray([[covariance[0], covariance[1]], [covariance[1], covariance[3]]])
            values, vectors = np.linalg.eigh(ground)
            order = np.argsort(values)[::-1]
            values, vector = np.maximum(values[order], 0), vectors[:, order[0]]
            patches.append(Ellipse(means[index, :2], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]), angle=np.degrees(np.arctan2(vector[1], vector[0]))))
        ellipsoid_axis.add_collection(PatchCollection(patches, facecolor=color, edgecolor=color, alpha=alpha, linewidth=.1))
    ellipsoid_axis.set_xlim(gt_low[0], gt_high[0]); ellipsoid_axis.set_ylim(gt_low[1], gt_high[1]); ellipsoid_axis.set_aspect("equal")
    ellipsoid_axis.set_title("GMMap v17 occupied blue / free gray ellipsoids · 2σ")
    ellipsoid_axis.set_xlabel("world x [m]"); ellipsoid_axis.set_ylabel("world y [m]")
    axes.flat[7].axis("off")
    save(fig, args.output / "qualitative_semantic_and_ellipsoids.png")

    readme = f"""# KITTI-360 sequence 0000 v17 development and same-protocol baseline audit

This is a development-only run on 87 posed frames (`0:1100:11` intersected with available poses), seed 0, and four static official GT windows. Dynamic GT is excluded. It is not a final test-set table and has no three-seed uncertainty estimate.

| method | semantic mIoU | category mIoU | AP25 | AP50 | AP@[.50:.95] | serialized MiB | s/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for key in keys:
        row, resource = scene_wise[key], resources[key]
        readme += f"| {METHODS[key]['display']} | {row['semantic_miou_official']:.4f} | {row['semantic_category_miou_official']:.4f} | {row['instance_ap25_official']:.4f} | {row['instance_ap50_official']:.4f} | {row['instance_ap_official']:.4f} | {resource['serialized_bytes']/2**20:.1f} | {resource['latency_mean_s']:.3f} |\n"
    readme += """

Supplemental diagnostics are macro averages over all four retained official windows. Instance diagnostics use the two KITTI-360 classes scored by the official instance evaluator (`building`, `car`).

| method | semantic mAcc | semantic accuracy | instance mIoU | unlabeled | fragment | merge |
|---|---:|---:|---:|---:|---:|---:|
"""
    for key in keys:
        row = macro[key]
        readme += f"| {METHODS[key]['display']} | {row['semantic_macc_supplemental']:.4f} | {row['semantic_weighted_accuracy_supplemental']:.4f} | {row['instance_miou_supplemental']:.4f} | {row['foreground_unlabeled_fraction']:.4f} | {row['fragmentation_error']:.4f} | {row['merge_error']:.4f} |\n"
    readme += """

RayFronts and NACLIP-3D use their pinned official encoder and `SemanticVoxelMap`, with a thin KITTI-360 dataset adapter. Their instance rows are explicitly a shared geometry-only connected-component diagnostic because neither method outputs persistent instances. GMMap v17 uses the same frozen semantic cache as early v1, but activates the complete v17 view-normalized evidence/mode pipeline and a sequence-0000-developed query-scale decoder (building 2.0 m, car 1.0 m). OVI publishes no KITTI-360 protocol: the unchanged depth-fusion path failed on all 87 sparse-depth frames; the reported OVI row is a disclosed CropFormer sparse-depth lifting adapter that preserves OVI association, view coverage and object-level SigLIP.

KITTI-360 leaderboard values (DeepViewAggregation 58.25 semantic mIoU; PointGroup 34.76 AP / 53.61 AP50) are supervised full-benchmark reference values only and are not mixed into the same-protocol main table.

## Main diagnosis

- GMMap v17-KITTI raises semantic mIoU from early v1 `.2873` to `.3057` and AP25 from `.3438` to `.4990`, while AP50 improves slightly from `.0627` to `.0673`. The complete v17 evidence path—not a renamed old run—is responsible for the semantic gain.
- A single Euclidean radius is structurally mismatched: a 1.0 m radius gives car AP25/AP50 `.643/.062`, while 2.0 m gives building `.355/.072`. Query-scale decoding combines those without changing semantic integration. RayFronts still has stronger building AP50, so anisotropic adjacency and persistent thing tracks remain necessary.
- OVI sparse lifting has the strongest car AP50 but zero building AP50 and low building IoU. Object-centric tracking helps compact movable things, while its object table is structurally unsuitable for road/building/stuff without an explicit stuff/structure branch.
- NACLIP-3D is consistently below RayFronts on this sequence, especially person, road, sidewalk, truck and motorcycle; replacing the encoder is not the highest-value next step.

## Priority

1. Split the outdoor map into structure/stuff and thing tracks. Keep large GMMap Gaussians for road/building/vegetation; run persistent instance association only for compact thing candidates.
2. Generalize the development-only query radii into scale-adaptive anisotropic Gaussian adjacency plus cannot-link evidence. Preserve one object ID across multiple ellipsoids; do not force one ellipsoid per object.
3. Add range/view-conditioned evidence calibration and explicit unknown rejection. The weakest semantic classes are thin or rare (pole/sign/person/bicycle) and currently lose support during projection or prompt competition.
4. Validate frozen changes on held-out sequence 0002/0005 and three seeds. Sequence 0000 remains development only.

## Reproduction and artifacts

- Locked protocol: `docs/12_室外KITTI360语义实例评测协议.md`
- Selected v17 development config: `configs/benchmark/kitti360_outdoor_v17_dev.json`
- Sensor-adapted v17 transfer config: `configs/benchmark/kitti360_outdoor_v17_transfer.json`
- Instance-scale sweep: `scripts/sweep-kitti360-instance-decoder.py`
- RayFronts/NACLIP adapter: `scripts/run-kitti360-rayfronts-baseline.py`
- OVI cache adapter: `scripts/prepare-kitti360-ovi-cache.py`
- OVI official-surface exporter: `scripts/export-evaluate-ovi-kitti360.py`
- Report regeneration: `PYTHONPATH=src python scripts/generate-kitti360-seq0000-baseline-report.py`
- Raw baseline runs: `/runs/kitti360-baselines-seq0000-v1/`
- Raw v17 development/final run: `/runs/kitti360-v17-dev/`
- Full machine-readable results: `aggregate.json` and `scene_wise.json`

The strict unchanged OVI path is retained as a failure: all 87 frames produced zero depth regions from projected sparse Velodyne depth and therefore no map. No scene or window was silently removed. Mapping latency excludes model initialization and the final official evaluator; it is not an end-to-end sensor-to-metric throughput claim. The final v17 manifest records commit `32500a9`; the repository also contained a tracked but inactive top-M assignment optimization and unrelated untracked artifacts, so its dirty status and tracked-diff SHA are explicitly recorded rather than hidden.
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"output": str(args.output), "methods": keys, "windows": len(windows)}, indent=2))


if __name__ == "__main__":
    main()
