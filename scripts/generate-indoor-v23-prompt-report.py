#!/usr/bin/env python3
"""Generate the frozen four-scene v23 Replica development report."""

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
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "OVI-MAP"))

from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend  # noqa: E402
from gmmapro.evaluation.gmm_compression import load_model  # noqa: E402
from gmmapro.evaluation.instance_partition import instance_partition_diagnostics  # noqa: E402
from gmmapro.evaluation.semantic_metrics import ovi_semantic_summary  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402


SCENES = ("office0", "office1", "room0", "room1")
GEOMETRY_RUNS = {
    "office0": Path("/runs/indoor-oriented-boundary-v12-full200/gmmap_ovi_instance_gmm/office0/seed-0"),
    "office1": Path("/runs/indoor-v23-prompt-ensemble-full200-a/gmmap_ovi_instance_gmm/office1/seed-0"),
    "room0": Path("/runs/indoor-v23-prompt-ensemble-full200-b/gmmap_ovi_instance_gmm/room0/seed-0"),
    "room1": Path("/runs/indoor-v23-prompt-ensemble-full200-c/gmmap_ovi_instance_gmm/room1/seed-0"),
}
V23_METRICS = {
    "office0": Path("/runs/indoor-v23-prompt-ensemble-postprocess/office0/seed-0/scene_metrics.json"),
    **{scene: GEOMETRY_RUNS[scene] / "scene_metrics.json" for scene in SCENES[1:]},
}
BARE_METRICS = {
    "office0": GEOMETRY_RUNS["office0"] / "scene_metrics.json",
    **{
        scene: Path("/runs/indoor-v23-prompt-ensemble-bare-control") / scene / "seed-0/scene_metrics.json"
        for scene in SCENES[1:]
    },
}
OVI_RUNS = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_fmiou", "semantic_macc", "semantic_accuracy",
    "semantic_instance_ap25", "semantic_instance_ap50", "semantic_instance_ap_all",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def labels(path: str | Path) -> np.ndarray:
    return np.array(PlyData.read(str(path), mmap=True)["vertex"].data["label"], copy=True)


def load_row(path: Path, condition: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = read_json(path)
    gt = labels(payload["inputs"]["gt_semantic"])
    pred = labels(payload["inputs"]["pred_semantic"])
    _, _, _, valid_ids = init_label_colormap("Replica")
    metric = dict(payload["metrics"])
    metric.update(ovi_semantic_summary(gt, pred, valid_ids))
    if "instance_partition_diagnostics" in payload:
        diag = payload["instance_partition_diagnostics"]["fragmentation_merge"]
    else:
        diag = instance_partition_diagnostics(
            labels(payload["inputs"]["gt_instance"]),
            labels(payload["inputs"]["pred_instance"]),
        )["fragmentation_merge"]
    return {
        "condition": condition,
        "scene": payload["scene"],
        "seed": payload["seed"],
        "metrics": {key: float(metric[key]) for key in METRICS},
        "diagnostics": {
            "unlabeled": float(diag["foreground_unlabeled_fraction"]),
            "fragmentation": float(diag["fragmentation_error"]),
            "merge": float(diag["merge_error"]),
        },
        "semantic_per_class": payload["semantic_per_class"],
        "inputs": payload["inputs"],
        "source": str(path),
        "source_sha256": digest(path),
    }


def statistic(values: list[float]) -> dict:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(20260905)
    samples = array[rng.integers(0, len(array), (20000, len(array)))].mean(1)
    return {
        "macro_mean": float(array.mean()),
        "scene_std": float(array.std(ddof=1)),
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
        ],
        "num_scenes": len(array),
    }


def aggregate(rows: list[dict], condition: str) -> dict:
    subset = [row for row in rows if row["condition"] == condition]
    return {
        "metrics": {key: statistic([row["metrics"][key] for row in subset]) for key in METRICS},
        "diagnostics": {
            key: statistic([row["diagnostics"][key] for row in subset])
            for key in ("unlabeled", "fragmentation", "merge")
        },
    }


def save(fig, output: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def grouped_plot(rows: list[dict], output: Path, keys, labels_, name, title) -> None:
    conditions = ("OVI", "v12 bare", "v23 prompt gate")
    x = np.arange(len(SCENES)); width = .12
    fig, ax = plt.subplots(figsize=(12, 5.4))
    colors = plt.cm.tab20(np.linspace(0, .75, len(conditions) * len(keys)))
    offsets = (np.arange(len(colors)) - (len(colors) - 1) / 2) * width
    index = 0
    for condition in conditions:
        for key, label in zip(keys, labels_):
            vals = [next(r for r in rows if r["scene"] == scene and r["condition"] == condition)["metrics"][key] for scene in SCENES]
            ax.bar(x + offsets[index], vals, width, color=colors[index], label=f"{condition} · {label}")
            index += 1
    ax.set_xticks(x, SCENES); ax.set_ylim(0, 1); ax.set_ylabel("score")
    ax.set_title(title); ax.grid(axis="y", alpha=.2); ax.legend(ncol=3, fontsize=8)
    save(fig, output, name)


def semantic_heatmaps(rows: list[dict], output: Path) -> None:
    current = {r["scene"]: r for r in rows if r["condition"] == "v23 prompt gate"}
    baseline = {r["scene"]: r for r in rows if r["condition"] == "OVI"}
    classes = sorted({name for row in current.values() for name in row["semantic_per_class"]})
    values = np.full((len(SCENES), len(classes)), np.nan)
    delta = np.full_like(values, np.nan)
    for si, scene in enumerate(SCENES):
        for ci, name in enumerate(classes):
            if name in current[scene]["semantic_per_class"]:
                values[si, ci] = current[scene]["semantic_per_class"][name]["iou"]
            if name in current[scene]["semantic_per_class"] and name in baseline[scene]["semantic_per_class"]:
                delta[si, ci] = current[scene]["semantic_per_class"][name]["iou"] - baseline[scene]["semantic_per_class"][name]["iou"]
    fig, ax = plt.subplots(figsize=(max(14, .48 * len(classes)), 4.8))
    image = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_yticks(range(len(SCENES)), SCENES); ax.set_xticks(range(len(classes)), classes, rotation=55, ha="right")
    ax.set_title("v23 semantic IoU against GT · every present class")
    fig.colorbar(image, ax=ax, label="IoU"); save(fig, output, "03_per_class_iou")
    bound = max(.05, float(np.nanmax(np.abs(delta))))
    fig, ax = plt.subplots(figsize=(max(14, .48 * len(classes)), 4.8))
    image = ax.imshow(delta, vmin=-bound, vmax=bound, cmap="coolwarm", aspect="auto")
    ax.set_yticks(range(len(SCENES)), SCENES); ax.set_xticks(range(len(classes)), classes, rotation=55, ha="right")
    ax.set_title("Per-class semantic IoU delta · v23 minus OVI (diagnostic only)")
    fig.colorbar(image, ax=ax, label="IoU delta"); save(fig, output, "04_per_class_delta_vs_ovi")


def zero_class_audit(rows: list[dict], output: Path) -> list[dict]:
    _, names, _, valid_ids = init_label_colormap("Replica")
    id_to_name = {int(i): names[index] for index, i in enumerate(valid_ids)}
    current = {r["scene"]: r for r in rows if r["condition"] == "v23 prompt gate"}
    ovi = {r["scene"]: r for r in rows if r["condition"] == "OVI"}
    audit = []
    for scene in SCENES:
        gt = labels(current[scene]["inputs"]["gt_semantic"])
        pred = labels(current[scene]["inputs"]["pred_semantic"])
        pred_instance = labels(current[scene]["inputs"]["pred_instance"])
        ovi_pred = labels(ovi[scene]["inputs"]["pred_semantic"])
        for class_name, class_metric in current[scene]["semantic_per_class"].items():
            if float(class_metric["iou"]) > 1e-12:
                continue
            class_id = next(key for key, value in id_to_name.items() if value == class_name)
            mask = gt == class_id
            semantic_ids, semantic_counts = np.unique(pred[mask], return_counts=True)
            order = np.argsort(semantic_counts)[::-1]
            semantic_ids, semantic_counts = semantic_ids[order], semantic_counts[order]
            positive_instances = pred_instance[mask & (pred_instance > 0)]
            instance_ids, instance_counts = np.unique(positive_instances, return_counts=True)
            dominant_instance_fraction = float(instance_counts.max() / mask.sum()) if len(instance_counts) else 0.0
            unlabeled = float(np.mean(pred[mask] == 0))
            wrong = [(int(i), int(c)) for i, c in zip(semantic_ids, semantic_counts) if i != class_id and i != 0]
            wrong_id, wrong_count = wrong[0] if wrong else (0, 0)
            wrong_fraction = float(wrong_count / mask.sum())
            if unlabeled >= .5:
                cause = "support/unlabeled loss"
            elif wrong_fraction >= .5 and dominant_instance_fraction >= .5:
                cause = "identity merge then dominant-class absorption"
            elif wrong_fraction >= .5:
                cause = "object-level semantic confusion"
            else:
                cause = "diffuse fragmentation/confusion"
            ovi_ids, ovi_counts = np.unique(ovi_pred[mask], return_counts=True)
            ovi_order = np.argsort(ovi_counts)[::-1]
            audit.append({
                "scene": scene, "gt_class": class_name, "gt_class_id": class_id,
                "gt_vertices": int(mask.sum()), "unlabeled_fraction": unlabeled,
                "dominant_wrong_class": id_to_name.get(wrong_id, "background"),
                "dominant_wrong_fraction": wrong_fraction,
                "dominant_predicted_instance_fraction": dominant_instance_fraction,
                "positive_predicted_instances": int(len(instance_ids)),
                "diagnosed_cause": cause,
                "ovi_iou": float(ovi[scene]["semantic_per_class"].get(class_name, {}).get("iou", 0.0)),
                "ovi_dominant_prediction": id_to_name.get(int(ovi_ids[ovi_order[0]]), "background"),
                "ovi_dominant_fraction": float(ovi_counts[ovi_order[0]] / mask.sum()),
            })
    (output / "zero_class_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    if audit:
        labels_ = [f"{r['scene']} · {r['gt_class']}" for r in audit]
        values = np.asarray([[r["unlabeled_fraction"], r["dominant_wrong_fraction"], r["dominant_predicted_instance_fraction"]] for r in audit])
        fig, ax = plt.subplots(figsize=(8, max(5, .32 * len(audit))))
        image = ax.imshow(values, vmin=0, vmax=1, cmap="magma", aspect="auto")
        ax.set_yticks(range(len(audit)), labels_); ax.set_xticks(range(3), ("unlabeled", "dominant wrong class", "dominant pred instance"))
        ax.set_title("Why a present GT class has zero IoU")
        fig.colorbar(image, ax=ax, label="fraction of GT-class vertices")
        save(fig, output, "05_zero_class_failure_modes")
    return audit


def semantic_topdown(rows: list[dict], output: Path) -> None:
    current = {r["scene"]: r for r in rows if r["condition"] == "v23 prompt gate"}
    fig, axes = plt.subplots(len(SCENES), 3, figsize=(15, 17))
    rng = np.random.default_rng(23)
    for row_index, scene in enumerate(SCENES):
        payload = current[scene]
        gt_ply = PlyData.read(payload["inputs"]["gt_semantic"], mmap=True)["vertex"].data
        xyz = np.column_stack((gt_ply["x"], gt_ply["y"], gt_ply["z"]))
        gt = np.asarray(gt_ply["label"]); pred = labels(payload["inputs"]["pred_semantic"])
        keep = rng.choice(len(gt), min(120000, len(gt)), replace=False)
        panels = ((gt, "GT semantic"), (pred, "v23 semantic"), ((gt == pred).astype(np.uint8), "correctness"))
        for column, (value, title) in enumerate(panels):
            cmap = "tab20" if column < 2 else "RdYlGn"
            axes[row_index, column].scatter(xyz[keep, 0], xyz[keep, 2], c=value[keep], s=.15, cmap=cmap, rasterized=True)
            axes[row_index, column].set_aspect("equal"); axes[row_index, column].set_axis_off()
            axes[row_index, column].set_title(f"{scene} · {title}")
    save(fig, output, "06_gt_prediction_topdown")


def covariance(upper) -> np.ndarray:
    u = np.asarray(upper, np.float64)
    return np.asarray(((u[0], u[1], u[2]), (u[1], u[3], u[4]), (u[2], u[4], u[5])))


def ellipse(ax, mean, cov, color, alpha=.4, linewidth=.45) -> None:
    planar = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    ax.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]), angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_rows(scene: str, run: Path, output: Path) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(str(run / "serialized_map/map.gmmap"), config=AssociationConfig())
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(x) for x in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(x) for x in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .25)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .6, .55)
    axes[0].set_title(f"{scene} · native occupied (blue) / free (gray) GMMap · 2σ")
    axes[1].set_title(f"{scene} · online identity-conditioned instance GMM · 2σ")
    for ax in axes:
        ax.relim(); ax.autoscale_view(); ax.set_aspect("equal"); ax.grid(alpha=.15); ax.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    (output / "ellipsoids" / scene).mkdir(parents=True, exist_ok=True)
    save(fig, output, f"ellipsoids/{scene}/occupied_free_and_instance_gmm")
    return {"occupied": len(occupied), "free": len(free), "instance_components": model.component_count, "instance_objects": model.source_instance_count}


def timing_summary(run: Path) -> dict:
    rows = list(csv.DictReader((run / "timing_per_frame.csv").open()))
    result = {}
    for key in ("latency_s", "integration_s", "raycast_s", "entity_fusion_s", "vlm_s"):
        if rows and key in rows[0]:
            values = np.asarray([float(r[key]) for r in rows])
            result[key] = {"mean": float(values.mean()), "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}
    return result


def validate_scene(scene: str) -> dict:
    run = GEOMETRY_RUNS[scene]
    required = (
        "performance.json", "config.resolved.yaml", "launcher.resolved.json",
        "timing_per_frame.csv", "serialized_map/map.gmmap",
        "serialized_map/object_table.npz",
        "serialized_map/lineage_instance_gmm.bin",
    )
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{scene}: missing {missing}")
    performance = read_json(run / "performance.json")
    stats = performance["map_statistics"]
    v23 = read_json(V23_METRICS[scene])
    bare = read_json(BARE_METRICS[scene])
    postprocess = read_json(V23_METRICS[scene].parent / "postprocessed/postprocess.json")
    checks = {
        "scene_metrics_success": v23.get("status") == "success",
        "same_scene": v23.get("scene") == bare.get("scene") == scene,
        "frames_200": performance.get("attempted_frames") == performance.get("completed_frames") == 200,
        "causal_publish_each_frame": stats.get("lineage_gmm_incremental_publishes") == 200,
        "no_batch_gmm_fit": stats.get("lineage_gmm_fits") == 0,
        "native_sparse_instance_evidence_unused": stats.get("occupied_evidence_entries") == 0,
        "common_surface": performance["evaluation_surface"].get("condition") == "common_surface",
        "visibility_aggregation": postprocess.get("semantic_aggregation_policy") == "visibility",
        "prompt_gate": postprocess.get("semantic_text_prompt_policy") == "indoor_confidence_gate",
        "paired_instance_output_identical": digest(Path(v23["inputs"]["pred_instance"])) == digest(Path(bare["inputs"]["pred_instance"])),
    }
    if not all(checks.values()):
        raise RuntimeError(f"{scene}: validation failed: {checks}")
    return {
        "checks": checks,
        "instance_output_sha256": digest(Path(v23["inputs"]["pred_instance"])),
        "required_files": {
            name: {"bytes": (run / name).stat().st_size, "sha256": digest(run / name)}
            for name in required
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports/latest/indoor_v23_prompt_ensemble")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in SCENES:
        rows += [load_row(OVI_RUNS[scene] / "scene_metrics.json", "OVI"), load_row(BARE_METRICS[scene], "v12 bare"), load_row(V23_METRICS[scene], "v23 prompt gate")]
    conditions = ("OVI", "v12 bare", "v23 prompt gate")
    aggregates = {name: aggregate(rows, name) for name in conditions}
    deltas = {key: statistic([
        next(r for r in rows if r["scene"] == scene and r["condition"] == "v23 prompt gate")["metrics"][key]
        - next(r for r in rows if r["scene"] == scene and r["condition"] == "v12 bare")["metrics"][key]
        for scene in SCENES]) for key in METRICS}
    versus_ovi = {key: statistic([
        next(r for r in rows if r["scene"] == scene and r["condition"] == "v23 prompt gate")["metrics"][key]
        - next(r for r in rows if r["scene"] == scene and r["condition"] == "OVI")["metrics"][key]
        for scene in SCENES]) for key in METRICS}
    timings = {scene: timing_summary(GEOMETRY_RUNS[scene]) for scene in SCENES}
    (args.output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    zero = zero_class_audit(rows, args.output)
    cause_counts = {
        cause: sum(item["diagnosed_cause"] == cause for item in zero)
        for cause in sorted({item["diagnosed_cause"] for item in zero})
    }
    validations = {scene: validate_scene(scene) for scene in SCENES}
    ellipsoids = {scene: ellipsoid_rows(scene, GEOMETRY_RUNS[scene], args.output) for scene in SCENES}
    summary = {
        "schema_version": 1,
        "protocol": "Replica development subset; 200 selected frames 0:2000:10; seed 0; common surface",
        "warning": "Four scenes and one seed are development evidence, not the final Replica 8-scene/3-seed table.",
        "aggregates": aggregates,
        "v23_minus_same_geometry_bare": deltas,
        "v23_minus_ovi_paired": versus_ovi,
        "timing": timings,
        "ellipsoids": ellipsoids,
        "zero_class_count": len(zero),
        "zero_class_cause_counts": cause_counts,
        "validations": validations,
        "failures": [],
    }
    (args.output / "aggregate.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest = {
        "integration_commit": "70e3d4a",
        "ovi_commit": "6151d1b",
        "preset": "indoor_ovi_instance_gmm_2048_incremental_v23_prompt_ensemble",
        "geometry_runs": {key: str(value) for key, value in GEOMETRY_RUNS.items()},
        "v23_metrics": {key: str(value) for key, value in V23_METRICS.items()},
        "bare_metrics": {key: str(value) for key, value in BARE_METRICS.items()},
        "ovi_runs": {key: str(value) for key, value in OVI_RUNS.items()},
        "bootstrap_seed": 20260905, "bootstrap_resamples": 20000,
        "office0_mapping_reuse": "v23 changes postprocess text only; reused byte-identical v12 geometry and instance output",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    grouped_plot(rows, args.output, ("semantic_miou", "semantic_fmiou"), ("mIoU", "f-mIoU"), "01_semantic_metrics", "Replica semantics against GT")
    grouped_plot(rows, args.output, ("instance_miou", "instance_ap25", "instance_ap50"), ("mIoU", "AP25", "AP50"), "02_instance_metrics", "Replica instances against GT")
    semantic_heatmaps(rows, args.output); semantic_topdown(rows, args.output)

    lines = [
        "# Indoor v23 confidence-gated prompt ensemble", "",
        "This is a four-scene, seed-0, 200-selected-frame Replica **development** report, not the final 8-scene/3-seed main table. Geometry, OVI online identity, selected object views and SigLIP image queries are identical between `v12 bare` and `v23`; v23 only ensembles generic indoor text prompts and accepts the contextual decision when both its top score and top-2 margin improve. Language remains object-level and free Gaussians remain label-free.", "",
        "OVI is a controlled diagnostic baseline, not truth or an upper bound. Every primary metric and every zero-class diagnosis below is computed directly against Replica GT. RayFronts has no official Replica row, so it is not inserted into this table.", "",
        "## Scene-wise results", "",
        "| scene | method | sem mIoU | f-mIoU | mAcc | inst mIoU | AP25 | AP50 | SI-AP50 | unlabeled | fragment | merge |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        for condition in conditions:
            row = next(r for r in rows if r["scene"] == scene and r["condition"] == condition); m = row["metrics"]; d = row["diagnostics"]
            lines.append(f"| {scene} | {condition} | {m['semantic_miou']:.4f} | {m['semantic_fmiou']:.4f} | {m['semantic_macc']:.4f} | {m['instance_miou']:.4f} | {m['instance_ap25']:.4f} | {m['instance_ap50']:.4f} | {m['semantic_instance_ap50']:.4f} | {d['unlabeled']:.4f} | {d['fragmentation']:.4f} | {d['merge']:.4f} |")
    lines += ["", "## Macro means", "", "| method | sem mIoU | f-mIoU | mAcc | inst mIoU | AP25 | AP50 | SI-AP50 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in conditions:
        a = aggregates[condition]["metrics"]
        lines.append(f"| {condition} | {a['semantic_miou']['macro_mean']:.4f} | {a['semantic_fmiou']['macro_mean']:.4f} | {a['semantic_macc']['macro_mean']:.4f} | {a['instance_miou']['macro_mean']:.4f} | {a['instance_ap25']['macro_mean']:.4f} | {a['instance_ap50']['macro_mean']:.4f} | {a['semantic_instance_ap50']['macro_mean']:.4f} |")
    lines += ["", f"Paired v23−bare semantic mIoU delta: `{deltas['semantic_miou']['macro_mean']:+.4f}` (scene-bootstrap 95% CI `{deltas['semantic_miou']['scene_bootstrap_95_ci'][0]:+.4f}, {deltas['semantic_miou']['scene_bootstrap_95_ci'][1]:+.4f}`). Relative to OVI, v23 changes semantic mIoU/f-mIoU/mAcc by `{versus_ovi['semantic_miou']['macro_mean']:+.4f}/{versus_ovi['semantic_fmiou']['macro_mean']:+.4f}/{versus_ovi['semantic_macc']['macro_mean']:+.4f}`, while instance mIoU/AP25/AP50 remain `{versus_ovi['instance_miou']['macro_mean']:+.4f}/{versus_ovi['instance_ap25']['macro_mean']:+.4f}/{versus_ovi['instance_ap50']['macro_mean']:+.4f}`.", "", "`office0` reuses its byte-identical v12 geometry/instance output because v23 changes only text-side postprocessing; the other three scenes were freshly mapped with the v23 preset. Every paired bare/v23 instance PLY has an identical SHA-256, recorded under `aggregate.json.validations`.", "", "## Zero-class audit", "", f"A zero IoU does not imply missing geometry. Among `{len(zero)}` present-GT zero classes, the measured categories are `{cause_counts}`. `zero_class_audit.json` partitions each zero into support/unlabeled loss, identity merge followed by dominant-class absorption, object-level semantic confusion, or diffuse fragmentation. The heatmap reports fractions of that GT class, and the top-down figure shows errors directly against GT.", "", "## Figures", "", "- `01_semantic_metrics`: mIoU and exact RayFronts-style f-mIoU.", "- `02_instance_metrics`: instance mIoU/AP25/AP50.", "- `03_per_class_iou` and `04_per_class_delta_vs_ovi`: GT class behavior.", "- `05_zero_class_failure_modes`: measured cause of every zero-IoU class.", "- `06_gt_prediction_topdown`: GT, prediction and correctness.", "- `ellipsoids/<scene>/`: native occupied/free and online instance-GMM 2σ rows.", ""]
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
