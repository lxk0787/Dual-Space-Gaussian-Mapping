#!/usr/bin/env python3
"""Generate the exact-official four-scene TartanGround validation report.

The script deliberately reads RayFronts' exported CSV/GT artifacts and the
headless exact-evaluator summaries.  It never recomputes metrics with the
project's legacy grid proxy.  Large run artifacts stay under ``/runs``; only
compact JSON, manifests, and figures are written to ``reports/latest``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


SCENES = ("Downtown", "AbandonedCable", "ConstructionSite", "FactoryWeather")
METRICS = ("miou", "fmiou", "accuracy")
DISPLAY = {"miou": "mIoU", "fmiou": "frequency-weighted mIoU", "accuracy": "accuracy"}

RAW_RUNS = {
    "Downtown": Path("/runs/tartanground-outdoor-evidence-power050-v2-dev/Downtown/seed-0"),
    "AbandonedCable": Path("/runs/tartanground-outdoor-radseg-v2-validation/AbandonedCable/seed-0"),
    "ConstructionSite": Path("/runs/tartanground-outdoor-radseg-v2-validation/ConstructionSite/seed-0"),
    "FactoryWeather": Path("/runs/tartanground-outdoor-radseg-v2-validation/FactoryWeather/seed-0"),
}
GMM_EXACT = {
    "Downtown": Path("/runs/tartanground-outdoor-surface-replay-v4/persistence-p002-o8/official_exact"),
    "AbandonedCable": Path("/runs/tartanground-outdoor-surface-replay-v4/frozen-p002-o8/AbandonedCable/official_exact"),
    "ConstructionSite": Path("/runs/tartanground-outdoor-surface-replay-v4/frozen-p002-o8/ConstructionSite/official_exact"),
    "FactoryWeather": Path("/runs/tartanground-outdoor-surface-replay-v4/frozen-p002-o8/FactoryWeather/official_exact"),
}
RAYFRONTS = {
    "Downtown": Path("/runs/rayfronts-official-naradio-depth100/TartanAirDataset/Downtown"),
    "AbandonedCable": Path("/runs/rayfronts-official-tartanground-naradio-v2/TartanAirDataset/AbandonedCable"),
    "ConstructionSite": Path("/runs/rayfronts-official-tartanground-naradio-v2/TartanAirDataset/ConstructionSite"),
    "FactoryWeather": Path("/runs/rayfronts-official-tartanground-naradio-v2/TartanAirDataset/FactoryWeather"),
}
VOXEL_EXACT = {
    scene: RAW_RUNS[scene] / "official_exact_semantic_voxel"
    for scene in SCENES[1:]
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/latest/outdoor_tartanground_v3"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260810)
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rayfronts_summary(path: Path) -> Dict[str, float]:
    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    return {
        "miou": float(row["miou"]),
        "fmiou": float(row["fmiou"]),
        "accuracy": float(row["acc"]),
    }


def rayfronts_classes(path: Path) -> Dict[str, float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["label"]: float(row["iou"]) for row in csv.DictReader(stream)}


def exact_summary(path: Path) -> Dict[str, Any]:
    payload = read_json(path / "summary.json")
    metrics = payload["metrics"]
    return {
        "miou": float(metrics["miou"]),
        "fmiou": float(metrics["fmiou"]),
        "accuracy": float(metrics["accuracy"]),
        "per_class_iou": metrics["per_class_iou"],
        "prediction_voxels": int(payload["prediction_voxels"]),
        "ground_truth_voxels": int(payload["ground_truth_voxels"]),
        "input_prediction_points": int(payload["input_prediction_points"]),
        "summary_path": str(path / "summary.json"),
        "prediction_sha256": payload["artifacts"]["prediction"]["sha256"],
        "ground_truth_sha256": payload["artifacts"]["ground_truth"]["sha256"],
    }


def aggregate(values: Sequence[float], samples: int, seed: int) -> Dict[str, Any]:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    boot = array[rng.integers(0, len(array), size=(samples, len(array)))].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "std_across_scenes": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "scene_bootstrap_95_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "scene_values": array.tolist(),
    }


def clean_names(scene: str) -> list[str]:
    payload = read_json(Path("/data/datasets/tartanground") / scene / "seg_label_clean.json")
    return [""] + sorted(payload["name_map"])


def values_with_nan(values: Sequence[Any]) -> np.ndarray:
    return np.asarray([np.nan if value is None else float(value) for value in values], np.float64)


def save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_metrics(rows: Mapping[str, Mapping[str, Any]], output: Path) -> None:
    x = np.arange(len(SCENES))
    width = 0.35
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    for axis, metric in zip(axes, METRICS):
        gmmap = [rows[scene]["gmmap"][metric] for scene in SCENES]
        rayfronts = [rows[scene]["rayfronts"][metric] for scene in SCENES]
        axis.bar(x - width / 2, rayfronts, width, label="official RayFronts NARADIO")
        axis.bar(x + width / 2, gmmap, width, label="GMMap + RADSeg")
        axis.set_xticks(x, SCENES, rotation=20, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(DISPLAY[metric])
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Exact RayFronts evaluator · 100 m · selected frames step 11 · seed 0")
    save_figure(figure, output / "01_scene_wise_exact_metrics.png")


def plot_paired_deltas(aggregate_payload: Mapping[str, Any], output: Path) -> None:
    means, low, high = [], [], []
    for metric in METRICS:
        item = aggregate_payload["paired_delta_gmmap_minus_rayfronts"][metric]
        means.append(item["mean"])
        low.append(item["mean"] - item["scene_bootstrap_95_ci"][0])
        high.append(item["scene_bootstrap_95_ci"][1] - item["mean"])
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.errorbar(means, range(len(METRICS)), xerr=[low, high], fmt="o", capsize=5)
    axis.axvline(0, color="black", linewidth=0.9)
    axis.set_yticks(range(len(METRICS)), [DISPLAY[key] for key in METRICS])
    axis.set_xlabel("GMMap - official RayFronts (paired scene macro; 95% scene bootstrap CI)")
    axis.set_title("Representation/front-end trade-off across four official scenes")
    save_figure(figure, output / "02_paired_scene_deltas.png")


def plot_per_class(rows: Mapping[str, Mapping[str, Any]], output: Path) -> None:
    all_names = sorted({name for scene in SCENES for name in rows[scene]["gmmap_per_class"]})
    deltas = np.full((len(all_names), len(SCENES)), np.nan, np.float64)
    name_to_row = {name: index for index, name in enumerate(all_names)}
    for column, scene in enumerate(SCENES):
        for name, value in rows[scene]["gmmap_per_class"].items():
            baseline = rows[scene]["rayfronts_per_class"].get(name)
            if baseline is not None and value is not None:
                deltas[name_to_row[name], column] = float(value) - float(baseline)
    informative = np.nanmax(np.abs(deltas), axis=1) >= 0.025
    shown = deltas[informative]
    names = np.asarray(all_names, object)[informative]
    order = np.argsort(np.nanmean(shown, axis=1))
    shown, names = shown[order], names[order]
    figure, axis = plt.subplots(figsize=(12, max(8, 0.30 * len(names))))
    image = axis.imshow(shown, cmap="RdYlGn", vmin=-0.4, vmax=0.4, aspect="auto")
    axis.set_xticks(range(len(SCENES)), SCENES, rotation=20, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.set_title("Per-class IoU delta: GMMap + RADSeg minus official RayFronts NARADIO")
    figure.colorbar(image, ax=axis, label="IoU delta")
    save_figure(figure, output / "03_per_class_delta_heatmap.png")


def scatter_surface(axis: plt.Axes, xyz: np.ndarray, labels: np.ndarray, title: str) -> None:
    stride = max(1, len(xyz) // 100_000)
    # RayFronts' converted RDF world basis is x=right, y=down, z=forward.
    # A true top-down view is therefore x-z.  Earlier reports used x-y and
    # accidentally displayed an upside-down elevation view.  This changes
    # only report projection, never poses, predictions, or evaluation.
    axis.scatter(xyz[::stride, 0], xyz[::stride, 2], c=labels[::stride], s=0.8, cmap="tab20")
    axis.set_aspect("equal")
    axis.set_title(title)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("forward = world z [m]")


def plot_exact_surfaces(scene: str, output: Path) -> None:
    gmmap = np.load(GMM_EXACT[scene] / "official_aligned_prediction.npz")
    voxel_path = VOXEL_EXACT.get(scene)
    columns = 3 if voxel_path is not None and (voxel_path / "official_aligned_prediction.npz").is_file() else 2
    figure, axes = plt.subplots(1, columns, figsize=(7 * columns, 6))
    axes = np.atleast_1d(axes)
    scatter_surface(axes[0], gmmap["xyz"], gmmap["ground_truth"], f"{scene} · official 1 m GT")
    scatter_surface(axes[1], gmmap["xyz"], gmmap["prediction"], "GMMap exact aligned prediction")
    if columns == 3:
        voxel = np.load(voxel_path / "official_aligned_prediction.npz")
        scatter_surface(axes[2], voxel["xyz"], voxel["prediction"], "same-input 1 m semantic voxel")
    save_figure(figure, output / "scenes" / scene / "01_exact_surface_topdown.png")


def ellipse(axis: plt.Axes, mean: np.ndarray, covariance: np.ndarray, color: Any, alpha: float) -> None:
    ground_axes = np.asarray([0, 2])
    display_mean = np.asarray(mean, np.float64)[ground_axes]
    display_covariance = np.asarray(covariance, np.float64)[
        np.ix_(ground_axes, ground_axes)
    ]
    values, vectors = np.linalg.eigh(display_covariance)
    values = np.maximum(values, 0.0)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    axis.add_patch(Ellipse(display_mean, 4 * np.sqrt(values[1]), 4 * np.sqrt(values[0]),
                           angle=angle, fill=False, linewidth=0.3, alpha=alpha, color=color))


def plot_ellipsoids(scene: str, output: Path) -> Dict[str, int]:
    run = RAW_RUNS[scene]
    ellipsoids = np.load(run / "raw_predictions" / "gmmap_ellipsoids.npz")
    means = ellipsoids["means"]
    covariances = ellipsoids["covariances"]
    is_free = ellipsoids["is_free"].astype(bool)
    modes = np.load(run / "maps" / "gmmap" / "semantic_local_modes.npz")
    active = modes["states"] == 1
    mode_means = modes["spatial_mode_means"][active]
    upper = modes["spatial_mode_covariance_upper"][active]
    mode_classes = modes["class_ids"][active]
    mode_cov = np.zeros((len(upper), 3, 3), np.float64)
    mode_cov[:, 0, 0], mode_cov[:, 0, 1], mode_cov[:, 0, 2] = upper[:, 0], upper[:, 1], upper[:, 2]
    mode_cov[:, 1, 0], mode_cov[:, 1, 1], mode_cov[:, 1, 2] = upper[:, 1], upper[:, 3], upper[:, 4]
    mode_cov[:, 2, 0], mode_cov[:, 2, 1], mode_cov[:, 2, 2] = upper[:, 2], upper[:, 4], upper[:, 5]
    figure, axes = plt.subplots(2, 1, figsize=(14, 12))
    native = np.arange(len(means))
    if len(native) > 3500:
        native = native[np.linspace(0, len(native) - 1, 3500).astype(int)]
    for index in native:
        ellipse(axes[0], means[index], covariances[index], "tab:blue" if not is_free[index] else "0.65", 0.45)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2σ")
    selected = np.arange(len(mode_means))
    if len(selected) > 4500:
        selected = selected[np.linspace(0, len(selected) - 1, 4500).astype(int)]
    colors = plt.get_cmap("tab20")
    for index in selected:
        ellipse(axes[1], mode_means[index], mode_cov[index], colors(int(mode_classes[index]) % 20), 0.5)
    axes[1].set_title("Row 2 — active low-dimensional class-conditioned sub-ellipsoids, 2σ")
    for axis in axes:
        axis.autoscale()
        axis.set_aspect("equal")
        axis.set_xlabel("x [m]")
        axis.set_ylabel("forward = world z [m]")
    save_figure(figure, output / "scenes" / scene / "02_native_and_local_mode_ellipsoids.png")
    return {"occupied": int((~is_free).sum()), "free": int(is_free.sum()), "active_modes": int(active.sum())}


def development_ablations() -> list[Dict[str, Any]]:
    root = Path("/runs/tartanground-outdoor-surface-replay-v4")
    records: list[Dict[str, Any]] = []
    for summary_path in sorted(root.glob("*/official_exact/summary.json")):
        payload = read_json(summary_path)
        records.append({"condition": summary_path.parents[1].name, **{k: float(payload["metrics"][k]) for k in METRICS}})
    for root_path in (
        Path("/runs/tartanground-outdoor-radseg-top2-v3-dev/Downtown/seed-0/official_exact_gmmap"),
        Path("/runs/tartanground-outdoor-radseg-top2-scale-005-v3-dev/Downtown/seed-0/official_exact_gmmap"),
        Path("/runs/tartanground-outdoor-radseg-top2-scale-02-v3-dev/Downtown/seed-0/official_exact_gmmap"),
    ):
        if (root_path / "summary.json").is_file():
            payload = read_json(root_path / "summary.json")
            records.append({"condition": root_path.parents[2].name, **{k: float(payload["metrics"][k]) for k in METRICS}})
    return records


def plot_ablations(records: Sequence[Mapping[str, Any]], output: Path) -> None:
    ordered = sorted(records, key=lambda row: row["miou"])
    figure, axis = plt.subplots(figsize=(12, max(8, 0.28 * len(ordered))))
    y = np.arange(len(ordered))
    axis.barh(y, [row["miou"] for row in ordered])
    axis.axvline(0.11367814987897873, color="tab:green", linestyle="--", label="selected p=.02, obs=8")
    axis.axvline(0.11653663218021393, color="black", linestyle=":", label="official RayFronts")
    axis.set_yticks(y, [row["condition"] for row in ordered], fontsize=7)
    axis.set_xlabel("Downtown exact-official mIoU")
    axis.set_title("Development-only surface/semantic ablations (negative results retained)")
    axis.legend(fontsize=8)
    save_figure(figure, output / "04_downtown_negative_ablations.png")


def copy_audit_files(output: Path) -> None:
    target = output / "audit"
    target.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        for filename in ("resolved_config.json", "manifest.json", "scene_metrics.json"):
            source = RAW_RUNS[scene] / filename
            if source.is_file():
                shutil.copy2(source, target / f"{scene}_{filename}")
        shutil.copy2(GMM_EXACT[scene] / "summary.json", target / f"{scene}_gmmap_exact.json")
        shutil.copy2(RAYFRONTS[scene] / "cfg.yaml", target / f"{scene}_rayfronts_cfg.yaml")
        shutil.copy2(RAYFRONTS[scene] / "semseg_final_summary_results.csv", target / f"{scene}_rayfronts_summary.csv")
        shutil.copy2(RAYFRONTS[scene] / "semseg_final_class_results.csv", target / f"{scene}_rayfronts_classes.csv")


def main() -> None:
    options = parse_args()
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    rows: Dict[str, Dict[str, Any]] = {}
    failures: list[Dict[str, Any]] = [
        {"stage": "cache_generation", "status": "failed_then_fixed", "reason": "Python 3.8 rerun import was not headless-compatible; generator now installs a no-op headless stub."},
        {"stage": "SigLIP2_loading", "status": "failed_then_fixed", "reason": "transformers 4.46 did not support the checkpoint; frozen cache generation uses Python 3.11 / transformers 4.51."},
        {"stage": "duplicate_download", "status": "aborted", "reason": "A redundant selective scene download attempt was stopped; existing verified scene files were reused."},
    ]
    ellipsoid_counts: Dict[str, Dict[str, int]] = {}
    for scene in SCENES:
        gmmap = exact_summary(GMM_EXACT[scene])
        ray = rayfronts_summary(RAYFRONTS[scene] / "semseg_final_summary_results.csv")
        names = clean_names(scene)
        gmmap_per_class = {
            name: value for name, value in zip(names[1:], gmmap["per_class_iou"])
        }
        voxel = exact_summary(VOXEL_EXACT[scene]) if scene in VOXEL_EXACT else None
        runtime = read_json(RAW_RUNS[scene] / "scene_metrics.json")
        run_gmmap = runtime["methods"]["gmmap"]
        rows[scene] = {
            "scene": scene,
            "split_role": "development" if scene == "Downtown" else "frozen_validation",
            "seed": 0,
            "frames": runtime["frames"],
            "gmmap": gmmap,
            "rayfronts": ray,
            "same_input_semantic_voxel": voxel,
            "gmmap_minus_rayfronts": {metric: gmmap[metric] - ray[metric] for metric in METRICS},
            "gmmap_per_class": gmmap_per_class,
            "rayfronts_per_class": rayfronts_classes(RAYFRONTS[scene] / "semseg_final_class_results.csv"),
            "resources": {
                "gmmap_serialized_bytes": run_gmmap["serialized_bytes"],
                "gmmap_memory_bytes": run_gmmap["memory_bytes"],
                "gmmap_mapping_timing_s": run_gmmap["timing_s"],
                "gmmap_statistics": run_gmmap["statistics"],
                "rayfronts_map_pt_bytes": (RAYFRONTS[scene] / "map.pt").stat().st_size,
            },
            "run_failures": runtime.get("failures", []),
        }
        failures.extend({"scene": scene, **failure} for failure in runtime.get("failures", []))
        plot_exact_surfaces(scene, output)
        ellipsoid_counts[scene] = plot_ellipsoids(scene, output)

    methods = ("gmmap", "rayfronts")
    aggregate_payload: Dict[str, Any] = {
        "protocol": {
            "dataset": "TartanGround",
            "scenes": list(SCENES),
            "development_scene": "Downtown",
            "validation_scenes": list(SCENES[1:]),
            "seed": 0,
            "frames": "official full scene, every 11th frame",
            "depth_cutoff_m": 100.0,
            "voxel_m": 1.0,
            "knn_k": 5,
            "evaluator": "RayFronts exact external evaluator at commit 76f4e5f3b085e4d1a15755e8a9e851ade193948c",
            "bootstrap_resamples": options.bootstrap_samples,
            "status": "four scenes, deterministic seed 0; intermediate validation, not the final multi-seed paper table",
        },
        "methods": {},
        "paired_delta_gmmap_minus_rayfronts": {},
        "acceptance": {},
    }
    for method_index, method in enumerate(methods):
        aggregate_payload["methods"][method] = {
            metric: aggregate(
                [rows[scene][method][metric] for scene in SCENES],
                options.bootstrap_samples,
                options.bootstrap_seed + 100 * method_index + index,
            )
            for index, metric in enumerate(METRICS)
        }
    for index, metric in enumerate(METRICS):
        deltas = [rows[scene]["gmmap"][metric] - rows[scene]["rayfronts"][metric] for scene in SCENES]
        aggregate_payload["paired_delta_gmmap_minus_rayfronts"][metric] = aggregate(
            deltas, options.bootstrap_samples, options.bootstrap_seed + 500 + index
        )
    aggregate_payload["acceptance"] = {
        "miou_superiority_claim_supported": aggregate_payload["paired_delta_gmmap_minus_rayfronts"]["miou"]["scene_bootstrap_95_ci"][0] > 0,
        "fmiou_superiority_claim_supported": aggregate_payload["paired_delta_gmmap_minus_rayfronts"]["fmiou"]["scene_bootstrap_95_ci"][0] > 0,
        "accuracy_superiority_claim_supported": aggregate_payload["paired_delta_gmmap_minus_rayfronts"]["accuracy"]["scene_bootstrap_95_ci"][0] > 0,
        "instance_claim_supported": False,
        "instance_reason": "TartanGround has no persistent 3D instance ground truth; KITTI-360 is required.",
    }

    ablations = development_ablations()
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "aggregate.json").write_text(json.dumps(aggregate_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "failures.json").write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "development_ablations.json").write_text(json.dumps(ablations, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoid_counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plot_metrics(rows, output)
    plot_paired_deltas(aggregate_payload, output)
    plot_per_class(rows, output)
    plot_ablations(ablations, output)
    copy_audit_files(output)

    paired = aggregate_payload["paired_delta_gmmap_minus_rayfronts"]
    lines = [
        "# TartanGround exact-official four-scene validation",
        "",
        "This is an intermediate deterministic seed-0 validation, not a final paper table. Downtown was the only development scene; AbandonedCable, ConstructionSite, and FactoryWeather were frozen validation scenes. All headline values use the RayFronts exact external evaluator (1 m grid, k=5, 100 m).",
        "",
        "## Result",
        "",
        "| metric | GMMap + RADSeg | official RayFronts NARADIO | paired delta [scene-bootstrap 95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        gm = aggregate_payload["methods"]["gmmap"][metric]
        rf = aggregate_payload["methods"]["rayfronts"][metric]
        delta = paired[metric]
        lines.append(
            f"| {DISPLAY[metric]} | {gm['mean']:.4f} ± {gm['std_across_scenes']:.4f} | "
            f"{rf['mean']:.4f} ± {rf['std_across_scenes']:.4f} | "
            f"{delta['mean']:+.4f} [{delta['scene_bootstrap_95_ci'][0]:+.4f}, {delta['scene_bootstrap_95_ci'][1]:+.4f}] |"
        )
    lines += [
        "",
        "GMMap is consistently stronger in frequency-weighted IoU and accuracy on all four scenes, but the four-scene mIoU gain is small and its confidence interval crosses zero. The current evidence therefore supports a compact large-surface advantage, not yet a statistically significant rare-class mIoU superiority claim.",
        "",
        "TartanGround provides no persistent 3D instance ground truth. Instance AP/PQ are correctly reported as N/A; a separate KITTI-360 protocol is required before making any outdoor-instance comparison to OVI-like systems.",
        "",
        "## Figures",
        "",
        "- `01_scene_wise_exact_metrics.png`: exact per-scene comparison.",
        "- `02_paired_scene_deltas.png`: paired scene-bootstrap confidence intervals.",
        "- `03_per_class_delta_heatmap.png`: where adaptive Gaussian support helps or hurts.",
        "- `04_downtown_negative_ablations.png`: all retained development-only surface/top-k ablations.",
        "- `scenes/<scene>/01_exact_surface_topdown.png`: official GT, GMMap, and where available same-input voxel.",
        "- `scenes/<scene>/02_native_and_local_mode_ellipsoids.png`: requested occupied/free native ellipsoid row and active low-dimensional sub-ellipsoid row.",
        "- All outdoor top-down figures use the RayFronts RDF ground plane (`x=right`, `z=forward`). World `y` points down, so an elevation view must use `height=-y`; no display transform is applied to stored poses or evaluation artifacts.",
        "",
        "## Audit boundary",
        "",
        "The semantic front ends differ in this cross-paper comparison (RADSeg v3-B versus RayFronts NARADIO v2.5-L), so the same-input 1 m semantic voxel remains the controlled representation ablation. Free Gaussians carry no labels, and no RADIO/SigLIP feature is stored per Gaussian. Raw predictions remain under `/runs`; compact configs, manifests, hashes, metrics, and failures are copied under `audit/`.",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
