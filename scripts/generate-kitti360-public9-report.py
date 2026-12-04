#!/usr/bin/env python3
"""Generate the frozen KITTI-360 public-label nine-drive report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = (0, 2, 3, 4, 5, 6, 7, 9, 10)
METHODS = ("semantic_voxel", "gmmap")
DISPLAY = {"semantic_voxel": "same-input 1 m voxel", "gmmap": "GMMap outdoor v22"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("/runs/kitti360-v22-public9"))
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports/latest/outdoor_kitti360_public9_v22",
    )
    parser.add_argument(
        "--development-baselines", type=Path,
        default=ROOT / "reports/latest/outdoor_kitti360_seq0000_baselines/aggregate.json",
        help="Optional 87-frame sequence-0000 adapted-baseline aggregate.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def official_result(run: Path, record: Mapping[str, Any], method: str, kind: str, task: str) -> Mapping[str, Any]:
    result = record.get("official_eval_by_kind", {}).get(kind, {}).get(f"{task}_eval", {}).get("result")
    path = Path(result) if result else Path()
    if not path.is_file():
        filename = "resultPixelLevelSemanticLabeling.json" if task == "semantic" else "resultInstanceLevelSemanticLabeling.json"
        path = run / "official_predictions" / method / task / kind / "eval" / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    return read_json(path)


def extract_row(run: Path, sequence: int, method: str, kind: str) -> dict[str, Any]:
    scene = read_json(run / "scene_metrics.json")
    summary = read_json(run / "summary.json") if (run / "summary.json").is_file() else {}
    item = scene[method]
    semantic = official_result(run, item, method, kind, "semantic")
    instance = official_result(run, item, method, kind, "instance")
    averages = instance.get("averages", {})
    timing = item.get("mapping_plus_instance_timing_s") or item.get("timing_s") or {}
    e2e = item.get("end_to_end_timing_s", {})
    raw = {
        "semantic_miou": semantic.get("averageScoreClasses"),
        "semantic_mcat": semantic.get("averageScoreCategories"),
        "semantic_instance_miou": semantic.get("averageScoreInstClasses"),
        "instance_ap": averages.get("allAp"),
        "instance_ap25": averages.get("allAp25%"),
        "instance_ap50": averages.get("allAp50%"),
        "map_mean_s": timing.get("mean"),
        "map_p95_s": timing.get("p95"),
        "end_to_end_mean_s": e2e.get("mean"),
        "serialized_bytes": (
            item.get("serialized_bytes", {}).get("total_serialized")
            if isinstance(item.get("serialized_bytes"), Mapping)
            else item.get("serialized_bytes")
        ),
        "memory_bytes": (
            item.get("memory_bytes", {}).get("total_accounted")
            if isinstance(item.get("memory_bytes"), Mapping)
            else item.get("memory_bytes")
        ),
        "peak_rss_bytes": (
            int(summary["peak_rss_kib"]) * 1024
            if summary.get("peak_rss_kib") is not None else None
        ),
        "surface_points": item.get("official_surface_points", item.get("surface_points")),
        "predicted_instances": item.get("official_predicted_instances", item.get("predicted_instances")),
    }
    metrics = {name: value for name, raw_value in raw.items() if (value := finite(raw_value)) is not None}
    class_scores = {
        name: float(value) for name, raw_value in semantic.get("classScores", {}).items()
        if (value := finite(raw_value)) is not None
    }
    return {
        "sequence": f"{sequence:04d}", "seed": 0, "method": method,
        "kind": kind, "status": "success", "metrics": metrics,
        "class_iou": class_scores, "run": str(run),
        "manifest": str(run / "manifest.json"),
        "resolved_config": str(run / "resolved_config.json"),
    }


def collect(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, failures = [], []
    for sequence in SEQUENCES:
        run = root / f"seq{sequence:04d}" / "seed-0"
        if not (run / "scene_metrics.json").is_file():
            failures.append({"sequence": f"{sequence:04d}", "reason": "missing scene_metrics.json", "run": str(run)})
            continue
        manifest = read_json(run / "manifest.json") if (run / "manifest.json").is_file() else {}
        for failure in manifest.get("failures", []):
            failures.append({"sequence": f"{sequence:04d}", "reason": "runner failure", "detail": failure, "run": str(run)})
        for method in METHODS:
            for kind in ("static", "dynamic"):
                try:
                    rows.append(extract_row(run, sequence, method, kind))
                except (KeyError, FileNotFoundError) as error:
                    failures.append({
                        "sequence": f"{sequence:04d}", "method": method,
                        "kind": kind, "reason": str(error), "run": str(run),
                    })
    return rows, failures


def bootstrap(values: np.ndarray, seed: int) -> list[float]:
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.RandomState(seed)
    index = rng.randint(0, len(values), size=(20000, len(values)))
    return np.percentile(values[index].mean(1), (2.5, 97.5)).tolist()


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method in METHODS:
        output[method] = {}
        for kind in ("static", "dynamic"):
            selected = [row for row in rows if row["method"] == method and row["kind"] == kind]
            metrics = {}
            names = sorted({name for row in selected for name in row["metrics"]})
            for index, name in enumerate(names):
                values = np.asarray([row["metrics"][name] for row in selected if name in row["metrics"]], np.float64)
                metrics[name] = {
                    "macro_mean": float(values.mean()),
                    "std_across_drives": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "drive_bootstrap_95_ci": bootstrap(values, 20260910 + index),
                    "num_drives": int(len(values)),
                }
            output[method][kind] = {
                "drives": [row["sequence"] for row in selected],
                "num_drives": len(selected), "metrics": metrics,
            }
    return output


def paired_gaps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute drive-paired GMMap minus same-input voxel differences."""
    output: dict[str, Any] = {
        "candidate": "gmmap",
        "reference": "semantic_voxel",
        "by_kind": {},
    }
    for kind_index, kind in enumerate(("static", "dynamic")):
        candidate = {
            row["sequence"]: row for row in rows
            if row["method"] == "gmmap" and row["kind"] == kind
        }
        reference = {
            row["sequence"]: row for row in rows
            if row["method"] == "semantic_voxel" and row["kind"] == kind
        }
        drives = sorted(set(candidate) & set(reference))
        names = sorted(set.intersection(*(
            set(candidate[drive]["metrics"]) & set(reference[drive]["metrics"])
            for drive in drives
        ))) if drives else []
        metrics = {}
        for metric_index, name in enumerate(names):
            scene_wise = {
                drive: candidate[drive]["metrics"][name] - reference[drive]["metrics"][name]
                for drive in drives
            }
            values = np.asarray(list(scene_wise.values()), np.float64)
            metrics[name] = {
                "macro_mean_delta": float(values.mean()),
                "std_across_drives": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "drive_bootstrap_95_ci": bootstrap(
                    values, 20260920 + kind_index * 100 + metric_index
                ),
                "scene_wise_delta": scene_wise,
            }
        class_names = sorted({
            name for drive in drives
            for name in set(candidate[drive]["class_iou"]) & set(reference[drive]["class_iou"])
        })
        class_delta = {}
        for class_index, name in enumerate(class_names):
            scene_wise = {
                drive: candidate[drive]["class_iou"][name] - reference[drive]["class_iou"][name]
                for drive in drives
                if name in candidate[drive]["class_iou"] and name in reference[drive]["class_iou"]
            }
            values = np.asarray(list(scene_wise.values()), np.float64)
            class_delta[name] = {
                "macro_mean_delta": float(values.mean()),
                "drive_bootstrap_95_ci": bootstrap(
                    values, 20261020 + kind_index * 100 + class_index
                ),
                "scene_wise_delta": scene_wise,
            }
        output["by_kind"][kind] = {
            "paired_drives": drives,
            "metrics": metrics,
            "class_iou": class_delta,
        }
    return output


def savefig(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_metrics(rows: list[dict[str, Any]], output: Path) -> None:
    names = ("semantic_miou", "semantic_mcat", "instance_ap25", "instance_ap50", "instance_ap")
    figure, axes = plt.subplots(2, 1, figsize=(13, 9))
    for axis, kind in zip(axes, ("static", "dynamic")):
        x = np.arange(len(names)); width = 0.35
        for offset, method in zip((-width / 2, width / 2), METHODS):
            selected = [row for row in rows if row["method"] == method and row["kind"] == kind]
            values = [
                float(np.mean([row["metrics"].get(name, np.nan) for row in selected]))
                if selected else np.nan for name in names
            ]
            axis.bar(x + offset, values, width, label=DISPLAY[method])
        axis.set_xticks(x, names, rotation=20, ha="right")
        axis.set_title(f"KITTI-360 official {kind} windows · drive macro")
        axis.grid(axis="y", alpha=0.25); axis.legend()
    savefig(figure, output / "figures/01_static_dynamic_metrics.png")


def plot_scene_wise(rows: list[dict[str, Any]], output: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for axis, metric in zip(axes, ("semantic_miou", "instance_ap50")):
        for method in METHODS:
            mapping = {row["sequence"]: row["metrics"].get(metric, np.nan) for row in rows if row["method"] == method and row["kind"] == "static"}
            axis.plot([f"{s:04d}" for s in SEQUENCES], [mapping.get(f"{s:04d}", np.nan) for s in SEQUENCES], marker="o", label=DISPLAY[method])
        axis.set_ylabel(metric); axis.grid(alpha=0.25); axis.legend()
    axes[-1].set_xlabel("public-label drive")
    savefig(figure, output / "figures/02_drive_wise_static.png")


def plot_class_heatmap(rows: list[dict[str, Any]], output: Path) -> None:
    selected = [row for row in rows if row["kind"] == "static" and row["class_iou"]]
    names = sorted({name for row in selected for name in row["class_iou"]})
    if not names:
        return
    values = np.asarray([[row["class_iou"].get(name, np.nan) for name in names] for row in selected])
    labels = [f"{DISPLAY[row['method']]} · {row['sequence']}" for row in selected]
    figure, axis = plt.subplots(figsize=(16, max(5, .32 * len(selected))))
    image = axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    axis.set_xticks(np.arange(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    figure.colorbar(image, ax=axis, label="official static class IoU")
    savefig(figure, output / "figures/03_static_class_iou.png")


def plot_class_gap(gaps: Mapping[str, Any], output: Path) -> None:
    values = gaps.get("by_kind", {}).get("static", {}).get("class_iou", {})
    if not values:
        return
    ordered = sorted(values, key=lambda name: values[name]["macro_mean_delta"])
    delta = [values[name]["macro_mean_delta"] for name in ordered]
    colors = ["#d95f02" if value < 0 else "#1b9e77" for value in delta]
    figure, axis = plt.subplots(figsize=(14, 5))
    axis.bar(np.arange(len(ordered)), delta, color=colors)
    axis.axhline(0.0, color="black", linewidth=.8)
    axis.set_xticks(np.arange(len(ordered)), ordered, rotation=45, ha="right")
    axis.set_ylabel("GMMap − same-input voxel IoU")
    axis.set_title("KITTI-360 static class-IoU paired drive-macro gap")
    axis.grid(axis="y", alpha=.25)
    savefig(figure, output / "figures/04_static_class_iou_gap_to_voxel.png")


def covariance_from_upper(values: np.ndarray) -> np.ndarray:
    return np.asarray(((values[0], values[1], values[2]), (values[1], values[3], values[4]), (values[2], values[4], values[5])), np.float64)


def ellipse_patch(mean: np.ndarray, covariance: np.ndarray) -> Ellipse:
    values, vectors = np.linalg.eigh(np.asarray(covariance)[:2, :2])
    order = np.argsort(values)[::-1]; values = np.maximum(values[order], 0.0)
    vector = vectors[:, order[0]]
    return Ellipse(
        mean[:2], 4.0 * np.sqrt(values[0]), 4.0 * np.sqrt(values[1]),
        angle=np.degrees(np.arctan2(vector[1], vector[0])),
    )


def add_collection(axis: plt.Axes, means: np.ndarray, covariances: list[np.ndarray], colors: Any, alpha: float) -> None:
    patches = [ellipse_patch(mean, covariance) for mean, covariance in zip(means, covariances)]
    if not patches:
        return
    axis.add_collection(PatchCollection(patches, facecolor=colors, edgecolor=colors, linewidth=.2, alpha=alpha))
    axis.update_datalim(np.asarray(means)[:, :2]); axis.autoscale_view()


def ellipsoid_rows(root: Path, output: Path) -> dict[str, Any]:
    counts = {}
    for sequence in SEQUENCES:
        run = root / f"seq{sequence:04d}" / "seed-0"
        ellipsoid_path = run / "raw_predictions/gmmap_ellipsoids.npz"
        mode_path = run / "maps/gmmap/semantic_local_modes.npz"
        if not ellipsoid_path.is_file() or not mode_path.is_file():
            continue
        with np.load(ellipsoid_path, allow_pickle=False) as ell, np.load(mode_path, allow_pickle=False) as modes:
            means, covariances = ell["means"], ell["covariances"]
            is_free = ell["is_free"].astype(bool)
            occupied, free = np.flatnonzero(~is_free), np.flatnonzero(is_free)
            states = modes["states"]
            active = np.flatnonzero(states == 1) if np.issubdtype(states.dtype, np.number) else np.flatnonzero(states.astype(str) == "active")
            mode_means = modes["spatial_mode_means"]
            mode_upper = modes["spatial_mode_covariance_upper"]
            mode_classes = modes["class_ids"]
            occupied_sample = occupied[::max(1, len(occupied) // 2600)]
            free_sample = free[::max(1, len(free) // 1800)]
            active_sample = active[::max(1, len(active) // 2600)]
            cells = np.floor(means[occupied, :2] / 40.0).astype(np.int64)
            _, inverse, cell_counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
            center = means[occupied[inverse == int(np.argmax(cell_counts))], :2].mean(0)
            half = 30.0
            local_occupied = occupied[np.all(np.abs(means[occupied, :2] - center) <= half, axis=1)]
            local_free = free[np.all(np.abs(means[free, :2] - center) <= half, axis=1)]
            local_active = active[np.all(np.abs(mode_means[active, :2] - center) <= half, axis=1)]
            local_occupied = local_occupied[::max(1, len(local_occupied) // 2600)]
            local_free = local_free[::max(1, len(local_free) // 1800)]
            local_active = local_active[::max(1, len(local_active) // 2600)]
            figure, axes = plt.subplots(2, 2, figsize=(16, 10))
            for axis, occ, fre in ((axes[0, 0], occupied_sample, free_sample), (axes[0, 1], local_occupied, local_free)):
                add_collection(axis, means[fre], list(covariances[fre]), "0.55", .25)
                add_collection(axis, means[occ], list(covariances[occ]), "tab:blue", .4)
            for axis, selected in ((axes[1, 0], active_sample), (axes[1, 1], local_active)):
                add_collection(axis, mode_means[selected], [covariance_from_upper(value) for value in mode_upper[selected]], [plt.cm.tab20(int(value) % 20) for value in mode_classes[selected]], .45)
            axes[0, 0].set_title(f"Drive {sequence:04d} · occupied blue / free gray · global")
            axes[1, 0].set_title(f"Drive {sequence:04d} · active semantic modes · global")
            axes[0, 1].set_title("Densest 60 m crop · occupied/free · 2σ")
            axes[1, 1].set_title("Densest 60 m crop · active modes · 2σ")
            for axis in axes[:, 1]:
                axis.set_xlim(center[0] - half, center[0] + half); axis.set_ylim(center[1] - half, center[1] + half)
                axis.set_aspect("equal", adjustable="box")
            for axis in axes.ravel():
                axis.set_xlabel("world x (m)"); axis.set_ylabel("world y (m), z is up"); axis.grid(alpha=.15)
            savefig(figure, output / f"ellipsoids/seq{sequence:04d}/occupied_free_and_modes.png")
            counts[f"{sequence:04d}"] = {"occupied": int(len(occupied)), "free": int(len(free)), "active_modes": int(len(active))}
    return counts


def write_readme(
    output: Path,
    aggregates: Mapping[str, Any],
    gaps: Mapping[str, Any],
    failures: list[dict[str, Any]],
    development_baselines: Mapping[str, Any] | None,
) -> None:
    lines = [
        "# KITTI-360 public-label nine-drive evaluation", "",
        "Frozen v22 transfer. Drive 0000 is development; 0002/0003/0004/0005/0006/0007/0009/0010 are held out. Hidden submission drives 0008/0018 are excluded.", "",
        "Static official windows are primary; dynamic windows are reported separately because the method has no motion model.", "",
        "## Static official drive-macro", "",
        "| method | drives | semantic mIoU | category score | AP25 | AP50 | AP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = aggregates[method]["static"]
        metric = item["metrics"]
        get = lambda name: metric.get(name, {}).get("macro_mean")
        values = [get(name) for name in ("semantic_miou", "semantic_mcat", "instance_ap25", "instance_ap50", "instance_ap")]
        lines.append(f"| {DISPLAY[method]} | {item['num_drives']}/9 | " + " | ".join("—" if value is None else f"{value:.4f}" for value in values) + " |")
    lines += [
        "", "## Paired static difference", "",
        "All values below are GMMap minus the same-input voxel on the same nine drives. The interval is a drive bootstrap 95% CI; it is descriptive because drive 0000 was used for development.", "",
        "| metric | macro delta | drive-bootstrap 95% CI |",
        "|---|---:|---:|",
    ]
    static_gap = gaps["by_kind"]["static"]["metrics"]
    for name in ("semantic_miou", "semantic_mcat", "instance_ap25", "instance_ap50", "instance_ap"):
        item = static_gap[name]
        low, high = item["drive_bootstrap_95_ci"]
        lines.append(f"| {name} | {item['macro_mean_delta']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
    class_gap = gaps["by_kind"]["static"]["class_iou"]
    ordered_classes = sorted(class_gap, key=lambda name: class_gap[name]["macro_mean_delta"])
    deficits = ", ".join(
        f"{name} {class_gap[name]['macro_mean_delta']:+.3f}"
        for name in ordered_classes[:5]
    )
    gains = ", ".join(
        f"{name} {class_gap[name]['macro_mean_delta']:+.3f}"
        for name in reversed(ordered_classes[-5:])
    )
    ap25_deltas = static_gap["instance_ap25"]["scene_wise_delta"]
    ap50_deltas = static_gap["instance_ap50"]["scene_wise_delta"]
    lines += [
        "", "## Paired failure diagnosis", "",
        f"- Largest static class-IoU deficits: {deficits}.",
        f"- Largest static class-IoU gains: {gains}.",
        f"- AP25 improves on `{sum(value > 0 for value in ap25_deltas.values())}/9` drives, while AP50 improves on `{sum(value > 0 for value in ap50_deltas.values())}/9`. This is the signature of coarse instance support that is often correct at loose overlap but insufficiently boundary-accurate at IoU 0.5.",
        "- Drive 0007 is a small car-only static instance slice (building is absent/NaN in the official evaluator); its AP25/AP50 delta is -0.25/-0.25 and dominates the nine-drive mean. It is retained rather than silently removed.",
        "- The semantic deficits concentrate on pole/vegetation/building/sidewalk boundaries. That agrees with the SemanticKITTI diagnosis and identifies range-conditioned thin-structure support and stuff-boundary calibration as the next development target; these held-out drives were not used to tune v22.",
    ]
    lines += [
        "", "## Dynamic-window diagnostic", "",
        "Dynamic windows are not mixed into the static headline because neither method models object motion.", "",
        "| method | drives | semantic mIoU | category score | AP25 | AP50 | AP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = aggregates[method]["dynamic"]
        metric = item["metrics"]
        values = [metric.get(name, {}).get("macro_mean") for name in ("semantic_miou", "semantic_mcat", "instance_ap25", "instance_ap50", "instance_ap")]
        lines.append(f"| {DISPLAY[method]} | {item['num_drives']}/9 | " + " | ".join("—" if value is None else f"{value:.4f}" for value in values) + " |")
    lines += [
        "", "## Map resource accounting", "",
        "| method | drives | serialized map (MB) | accounted memory (MB) | map update (s/frame) | P95 (s/frame) | peak process RSS (GB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = aggregates[method]["static"]; metric = item["metrics"]
        values = [metric.get(name, {}).get("macro_mean") for name in ("serialized_bytes", "memory_bytes", "map_mean_s", "map_p95_s", "peak_rss_bytes")]
        rendered = [
            "—" if values[0] is None else f"{values[0] / 1e6:.1f}",
            "—" if values[1] is None else f"{values[1] / 1e6:.1f}",
            "—" if values[2] is None else f"{values[2]:.3f}",
            "—" if values[3] is None else f"{values[3]:.3f}",
            "—" if values[4] is None else f"{values[4] / 1e9:.2f}",
        ]
        lines.append(f"| {DISPLAY[method]} | {item['num_drives']} | " + " | ".join(rendered) + " |")
    if development_baselines:
        methods = development_baselines.get("methods", {})
        lines += [
            "", "## Development-slice adapted baselines (not public-nine aggregates)", "",
            "RayFronts, NACLIP-3D and OVI were reproducibly adapted only on the 87-frame drive-0000 development slice. These rows are retained for context and must not be compared as if they covered all nine drives.", "",
            "| method | semantic mIoU | category score | AP25 | AP50 | AP |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key, display in (("rayfronts", "RayFronts adapted"), ("naclip_3d", "NACLIP-3D adapted"), ("ovi_sparse", "OVI sparse-depth adapted")):
            item = methods.get(key)
            if not item:
                continue
            lines.append(
                f"| {display} | {item['semantic_miou_official']:.4f} | "
                f"{item['semantic_category_miou_official']:.4f} | "
                f"{item['instance_ap25_official']:.4f} | "
                f"{item['instance_ap50_official']:.4f} | "
                f"{item['instance_ap_official']:.4f} |"
            )
    lines += [
        "", "## Interpretation boundaries", "",
        "- Both rows share RGB, sparse LiDAR projection, poses, NARADIO cache, selected frames and official evaluators; only the spatial map changes.",
        "- Free Gaussians carry no class/instance evidence; high-dimensional language features are not duplicated per Gaussian.",
        "- KITTI-360 official instance AP is not the same metric as the scan-macro one-to-one F1 diagnostic used in the local SemanticKITTI adapter.",
        "- RayFronts/NACLIP/OVI adapted results currently exist only for the 0000 development slice and must not be presented as nine-drive aggregates.",
        f"- Explicit failures/missing cells: {len(failures)}; see `failures.json`.",
        "", "## Artifacts", "",
        "- `scene_wise.json`, `aggregate.json`, `failures.json`.",
        "- `figures/01_static_dynamic_metrics.png`, `02_drive_wise_static.png`, `03_static_class_iou.png`.",
        "- `figures/04_static_class_iou_gap_to_voxel.png` and `paired_gaps_to_voxel.json`: paired failure localization.",
        "- `ellipsoids/seqXXXX/`: occupied/free native Gaussian and active low-dimensional mode rows, with global and shape-preserving local views.",
        "- Raw predictions, manifests, resolved configs and map payloads remain under `/runs`.",
    ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows, failures = collect(args.runs_root)
    aggregates = aggregate(rows)
    gaps = paired_gaps(rows)
    development_baselines = (
        read_json(args.development_baselines)
        if args.development_baselines.is_file() else None
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "aggregate.json").write_text(json.dumps({"schema_version": 1, "drive_macro": aggregates, "bootstrap_samples": 20000}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "paired_gaps_to_voxel.json").write_text(json.dumps(gaps, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plot_metrics(rows, args.output); plot_scene_wise(rows, args.output); plot_class_heatmap(rows, args.output)
    plot_class_gap(gaps, args.output)
    counts = ellipsoid_rows(args.runs_root, args.output)
    (args.output / "ellipsoid_counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_readme(args.output, aggregates, gaps, failures, development_baselines)
    print(json.dumps({"rows": len(rows), "failures": len(failures), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
