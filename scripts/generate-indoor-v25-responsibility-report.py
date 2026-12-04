#!/usr/bin/env python3
"""Generate the two-scene v24/v25 responsibility development report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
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


SCENES = ("office0", "office1")
RUNS = {
    "v24 fractional": {
        "office0": Path("/runs/indoor-v24-fractional-full200-dev/gmmap_ovi_instance_gmm/office0/seed-0"),
        "office1": Path("/runs/indoor-v24-fractional-full200-heldout/gmmap_ovi_instance_gmm/office1/seed-0"),
    },
    "v25 responsibility decoder": {
        "office0": Path("/runs/indoor-v25-responsibility-decoder-full200-dev/gmmap_ovi_instance_gmm/office0/seed-0"),
        "office1": Path("/runs/indoor-v25-responsibility-decoder-full200-heldout/gmmap_ovi_instance_gmm/office1/seed-0"),
    },
}
OVI = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
V23 = {
    "office0": Path("/runs/indoor-v23-prompt-ensemble-postprocess/office0/seed-0"),
    "office1": Path("/runs/indoor-v23-prompt-ensemble-full200-a/gmmap_ovi_instance_gmm/office1/seed-0"),
}
CONDITIONS = ("OVI", "v23 prompt gate", "v24 fractional", "v25 responsibility decoder")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "instance_weighted_iou", "semantic_miou", "semantic_fmiou",
    "semantic_macc", "semantic_accuracy", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def load_row(path: Path, condition: str) -> dict:
    payload = read_json(path / "scene_metrics.json")
    metrics = dict(payload["metrics"])
    if "semantic_fmiou" not in metrics:
        _, _, _, valid_ids = init_label_colormap("Replica")
        gt_semantic = np.asarray(PlyData.read(payload["inputs"]["gt_semantic"], mmap=True)["vertex"].data["label"])
        pred_semantic = np.asarray(PlyData.read(payload["inputs"]["pred_semantic"], mmap=True)["vertex"].data["label"])
        metrics.update(ovi_semantic_summary(gt_semantic, pred_semantic, valid_ids))
    if "instance_partition_diagnostics" in payload:
        diagnostic = payload["instance_partition_diagnostics"]["fragmentation_merge"]
    else:
        gt_instance = np.asarray(PlyData.read(payload["inputs"]["gt_instance"], mmap=True)["vertex"].data["label"])
        pred_instance = np.asarray(PlyData.read(payload["inputs"]["pred_instance"], mmap=True)["vertex"].data["label"])
        diagnostic = instance_partition_diagnostics(
            gt_instance, pred_instance
        )["fragmentation_merge"]
    return {
        "condition": condition,
        "scene": payload["scene"],
        "seed": payload["seed"],
        "metrics": {key: float(metrics[key]) for key in METRICS},
        "diagnostics": {
            "unlabeled": float(diagnostic["foreground_unlabeled_fraction"]),
            "fragmentation": float(diagnostic["fragmentation_error"]),
            "merge": float(diagnostic["merge_error"]),
            "predicted_instances": int(metrics["num_pred_instances"]),
        },
        "inputs": payload["inputs"],
        "source": str(path / "scene_metrics.json"),
        "source_sha256": digest(path / "scene_metrics.json"),
    }


def statistic(values: list[float]) -> dict:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(20260907)
    samples = array[rng.integers(0, len(array), (20000, len(array)))].mean(1)
    return {
        "macro_mean": float(array.mean()),
        "scene_std": float(array.std(ddof=1)),
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "num_scenes": len(array),
    }


def save(figure, output: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def grouped(rows, output, keys, labels, name, title) -> None:
    x = np.arange(len(SCENES)); width = 0.18
    figure, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.7))
    axes = np.atleast_1d(axes)
    for metric_index, (key, label) in enumerate(zip(keys, labels)):
        for condition_index, condition in enumerate(CONDITIONS):
            values = [next(row for row in rows if row["scene"] == scene and row["condition"] == condition)["metrics"][key] for scene in SCENES]
            axes[metric_index].bar(
                x + (condition_index - 1.5) * width, values, width,
                label=condition if metric_index == 0 else None,
            )
        axes[metric_index].set_xticks(x, SCENES)
        axes[metric_index].set_ylim(0, 0.8)
        axes[metric_index].set_title(label)
        axes[metric_index].grid(axis="y", alpha=.2)
    axes[0].set_ylabel("score against Replica GT")
    axes[0].legend(fontsize=8)
    figure.suptitle(title)
    save(figure, output, name)


def diagnostic_plot(rows, output) -> None:
    keys = ("unlabeled", "fragmentation", "merge")
    x = np.arange(len(SCENES)); width = .18
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for index, key in enumerate(keys):
        for ci, condition in enumerate(CONDITIONS):
            values = [next(row for row in rows if row["scene"] == scene and row["condition"] == condition)["diagnostics"][key] for scene in SCENES]
            axes[index].bar(x + (ci - 1.5) * width, values, width, label=condition if index == 0 else None)
        axes[index].set_xticks(x, SCENES); axes[index].set_title(key)
        axes[index].grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Measured instance failure modes (lower is better)")
    save(figure, output, "03_instance_failure_modes")


def timing(run: Path) -> dict:
    rows = list(csv.DictReader((run / "timing_per_frame.csv").open()))
    result = {}
    for key in ("latency_s", "integration_s", "raycast_s", "vlm_s"):
        values = np.asarray([float(row[key]) for row in rows])
        result[key] = {
            "mean": float(values.mean()),
            "p50": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
        }
    return result


def validate_run(run: Path, scene: str, expected_v25: bool) -> dict:
    required = (
        "scene_metrics.json", "performance.json", "config.resolved.yaml",
        "launcher.resolved.json", "timing_per_frame.csv",
        "serialized_map/map.gmmap", "serialized_map/object_table.npz",
        "serialized_map/lineage_instance_gmm.bin",
        "serialized_map/lineage_gmm_observation_state.npz",
    )
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{scene}: missing {missing}")
    metrics = read_json(run / "scene_metrics.json")
    performance = read_json(run / "performance.json")
    resolved = (run / "config.resolved.yaml").read_text(encoding="utf-8")
    checks = {
        "successful_scene": metrics.get("status") == "success" and metrics.get("scene") == scene,
        "exactly_200_frames": performance.get("attempted_frames") == 200 and performance.get("completed_frames") == 200,
        "common_surface": performance.get("evaluation_surface", {}).get("condition") == "common_surface",
        "no_batch_fit": performance.get("map_statistics", {}).get("lineage_gmm_fits") == 0,
        "free_gaussian_instance_entries_zero": performance.get("map_statistics", {}).get("occupied_evidence_entries") == 0,
    }
    if expected_v25:
        checks.update({
            "responsibility_weight_mode": "gmmap_lineage_gmm_component_weight_mode: responsibility_confidence" in resolved,
            "occupancy_support_decoder": "gmmap_lineage_gmm_decode_score_mode: occupancy_support" in resolved,
        })
    if not all(checks.values()):
        raise RuntimeError(f"{scene}: validation failed: {checks}")
    return {
        "checks": checks,
        "required_files": {
            name: {"bytes": (run / name).stat().st_size, "sha256": digest(run / name)}
            for name in required
        },
    }


def timing_plot(timings, output) -> None:
    stages = ("integration_s", "raycast_s", "vlm_s")
    labels = ("integration", "raycast", "VLM")
    x = np.arange(len(SCENES)); width = .22
    figure, ax = plt.subplots(figsize=(9, 4.8))
    for ci, condition in enumerate(("v24 fractional", "v25 responsibility decoder")):
        bottom = np.zeros(len(SCENES))
        for stage, label in zip(stages, labels):
            values = np.asarray([timings[condition][scene][stage]["mean"] for scene in SCENES])
            ax.bar(x + (ci - .5) * width, values, width, bottom=bottom,
                   label=f"{condition} · {label}")
            bottom += values
    ax.set_xticks(x, SCENES); ax.set_ylabel("seconds / selected frame")
    ax.set_title("Runtime stages; responsibility decode is final-surface only")
    ax.legend(fontsize=7, ncol=2); ax.grid(axis="y", alpha=.2)
    save(figure, output, "04_timing_breakdown")


def covariance(upper) -> np.ndarray:
    u = np.asarray(upper, np.float64)
    return np.asarray(((u[0], u[1], u[2]), (u[1], u[3], u[4]), (u[2], u[4], u[5])))


def ellipse(ax, mean, cov, color, alpha=.35, linewidth=.45) -> None:
    planar = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    ax.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]),
                         4*np.sqrt(values[1]), angle=angle, fill=False,
                         edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_rows(scene: str, run: Path, output: Path) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"), config=AssociationConfig()
    )
    low = np.full(3, -1e6, np.float32); high = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in backend._map.query_components(low, high, True)]
    free = [backend._component_from_native(item) for item in backend._map.query_components(low, high, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    figure, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .30)
    for item in free[::max(1, len(free)//700)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .24)
    for record in model.records:
        label = int(record["label"])
        ellipse(axes[1], record["mean"], covariance(record["covariance_upper"]),
                f"#{(label * 2654435761) & 0xFFFFFF:06x}", .58, .55)
        confidence = float(np.clip(record["weight"], 0, 1))
        ellipse(axes[2], record["mean"], covariance(record["covariance_upper"]),
                plt.cm.viridis(confidence), .62, .58)
    axes[0].set_title(f"{scene} · native occupied (blue) / free (gray) GMMap · 2σ")
    axes[1].set_title(f"{scene} · v25 instance-conditioned ellipsoids, colored by object ID · 2σ")
    axes[2].set_title(f"{scene} · same ellipsoids, color = mean reversible identity responsibility")
    for ax in axes:
        ax.relim(); ax.autoscale_view(); ax.set_aspect("equal")
        ax.grid(alpha=.15); ax.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    directory = output / "ellipsoids" / scene; directory.mkdir(parents=True, exist_ok=True)
    save(figure, output, f"ellipsoids/{scene}/occupied_free_instance_responsibility")
    return {
        "occupied": len(occupied), "free": len(free),
        "instance_components": model.component_count,
        "instance_objects": model.source_instance_count,
        "component_responsibility": {
            "minimum": float(np.min(model.records["weight"])),
            "median": float(np.median(model.records["weight"])),
            "mean": float(np.mean(model.records["weight"])),
        },
    }


def instance_topdown(rows, output) -> None:
    figure, axes = plt.subplots(len(SCENES), 5, figsize=(19, 8))
    rng = np.random.default_rng(25)
    for ri, scene in enumerate(SCENES):
        current = next(row for row in rows if row["scene"] == scene and row["condition"] == "v25 responsibility decoder")
        gt_ply = PlyData.read(current["inputs"]["gt_instance"], mmap=True)["vertex"].data
        xyz = np.column_stack((gt_ply["x"], gt_ply["y"], gt_ply["z"]))
        keep = rng.choice(len(xyz), min(100000, len(xyz)), replace=False)
        panels = [(np.asarray(gt_ply["label"]), "GT")]
        for condition in CONDITIONS:
            row = next(item for item in rows if item["scene"] == scene and item["condition"] == condition)
            panels.append((np.asarray(PlyData.read(row["inputs"]["pred_instance"], mmap=True)["vertex"].data["label"]), condition))
        for ci, (labels, title) in enumerate(panels):
            axes[ri, ci].scatter(xyz[keep, 0], xyz[keep, 2], c=labels[keep],
                                 s=.15, cmap="nipy_spectral", rasterized=True)
            axes[ri, ci].set_aspect("equal"); axes[ri, ci].set_axis_off()
            axes[ri, ci].set_title(f"{scene} · {title}")
    save(figure, output, "05_gt_instance_topdown")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/latest/indoor_v25_responsibility")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in SCENES:
        rows.append(load_row(OVI[scene], "OVI"))
        rows.append(load_row(V23[scene], "v23 prompt gate"))
        for condition in ("v24 fractional", "v25 responsibility decoder"):
            rows.append(load_row(RUNS[condition][scene], condition))
    aggregates = {
        condition: {
            "metrics": {key: statistic([row["metrics"][key] for row in rows if row["condition"] == condition]) for key in METRICS},
            "diagnostics": {key: statistic([row["diagnostics"][key] for row in rows if row["condition"] == condition]) for key in ("unlabeled", "fragmentation", "merge")},
        }
        for condition in CONDITIONS
    }
    paired = {
        key: statistic([
            next(row for row in rows if row["scene"] == scene and row["condition"] == "v25 responsibility decoder")["metrics"][key]
            - next(row for row in rows if row["scene"] == scene and row["condition"] == "v24 fractional")["metrics"][key]
            for scene in SCENES
        ]) for key in METRICS
    }
    timings = {condition: {scene: timing(RUNS[condition][scene]) for scene in SCENES} for condition in ("v24 fractional", "v25 responsibility decoder")}
    validations = {
        condition: {
            scene: validate_run(
                RUNS[condition][scene], scene,
                expected_v25=condition == "v25 responsibility decoder",
            )
            for scene in SCENES
        }
        for condition in ("v24 fractional", "v25 responsibility decoder")
    }
    ellipsoids = {scene: ellipsoid_rows(scene, RUNS["v25 responsibility decoder"][scene], args.output) for scene in SCENES}
    (args.output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    (args.output / "aggregate.json").write_text(json.dumps({
        "schema_version": 1,
        "protocol": "Replica office0 development + office1 held-out; 200 selected frames 0:2000:10; seed 0; common surface",
        "warning": "Two scenes and one seed are development evidence, not the final Replica table.",
        "aggregates": aggregates, "v25_minus_v24_paired": paired,
        "timing": timings, "ellipsoids": ellipsoids,
        "validations": validations, "failures": [],
    }, indent=2, sort_keys=True) + "\n")
    manifest = {
        "method_integration_commit": revision(ROOT),
        "ovi_commit": revision(ROOT / "third_party" / "OVI-MAP"),
        "gmmap_commit": revision(ROOT / "third_party" / "GMMap"),
        "preset": "indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder",
        "development_scene": "office0", "heldout_scene": "office1",
        "seed": 0, "frames": {"start": 0, "end": 2000, "step": 10},
        "runs": {condition: {scene: str(path) for scene, path in paths.items()} for condition, paths in RUNS.items()},
        "ovi": {scene: str(path) for scene, path in OVI.items()},
        "v23": {scene: str(path) for scene, path in V23.items()},
        "bootstrap_seed": 20260907, "bootstrap_resamples": 20000,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    grouped(rows, args.output, ("instance_miou", "instance_ap25", "instance_ap50"),
            ("instance mIoU", "AP25", "AP50"), "01_instance_metrics",
            "Identity-responsibility decoding against Replica GT")
    grouped(rows, args.output, ("semantic_miou", "semantic_fmiou", "semantic_macc"),
            ("semantic mIoU", "f-mIoU", "mAcc"), "02_semantic_metrics",
            "Object-level semantics after geometric instance decoding")
    diagnostic_plot(rows, args.output); timing_plot(timings, args.output)
    instance_topdown(rows, args.output)
    lines = [
        "# Indoor v25 reversible responsibility decoder", "",
        "This report contains **office0 development** and **office1 held-out**, 200 selected frames, seed 0. It is not the Replica 8-scene/3-seed main table. All metrics are evaluated against Replica GT; OVI is a baseline, not truth or an upper bound.", "",
        "v24 fixes duplicated identity mass at contested 4 cm surface cells. v25 additionally publishes each Gaussian mode's mean categorical identity responsibility and decodes with `log responsibility - 0.5 Mahalanobis²`. It does not use object area as a prior. OVI online category-agnostic association, RGB-D/pose, CropFormer, depth regions, view coverage, SigLIP, public surface and evaluation code remain frozen. Free Gaussians and language features remain outside this identity field.", "",
        "## Scene-wise results", "",
        "| scene | method | inst mIoU | AP25 | AP50 | AP75 | sem mIoU | f-mIoU | mAcc | SI-AP50 | unlabeled | fragment | merge |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        for condition in CONDITIONS:
            row = next(item for item in rows if item["scene"] == scene and item["condition"] == condition)
            m = row["metrics"]; d = row["diagnostics"]
            lines.append(f"| {scene} | {condition} | {m['instance_miou']:.4f} | {m['instance_ap25']:.4f} | {m['instance_ap50']:.4f} | {m['instance_ap75']:.4f} | {m['semantic_miou']:.4f} | {m['semantic_fmiou']:.4f} | {m['semantic_macc']:.4f} | {m['semantic_instance_ap50']:.4f} | {d['unlabeled']:.4f} | {d['fragmentation']:.4f} | {d['merge']:.4f} |")
    lines += ["", "## Two-scene macro (diagnostic only)", "",
              "| method | inst mIoU | AP25 | AP50 | AP75 | sem mIoU | f-mIoU | mAcc |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        a = aggregates[condition]["metrics"]
        lines.append(f"| {condition} | {a['instance_miou']['macro_mean']:.4f} | {a['instance_ap25']['macro_mean']:.4f} | {a['instance_ap50']['macro_mean']:.4f} | {a['instance_ap75']['macro_mean']:.4f} | {a['semantic_miou']['macro_mean']:.4f} | {a['semantic_fmiou']['macro_mean']:.4f} | {a['semantic_macc']['macro_mean']:.4f} |")
    lines += ["", "## Figures", "", "- `01_instance_metrics` and `03_instance_failure_modes`: headline instance scores and measured error decomposition.", "- `02_semantic_metrics`: object-level semantic consequences; v25 does not add a semantic network.", "- `04_timing_breakdown`: integration/raycast/VLM stages.", "- `05_gt_instance_topdown`: qualitative GT/OVI/v23/v24/v25 instance maps.", "- `ellipsoids/<scene>/`: native occupied/free ellipsoids, instance ellipsoids, and the same instance ellipsoids colored by identity responsibility.", ""]
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
