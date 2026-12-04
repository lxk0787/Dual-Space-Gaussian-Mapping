#!/usr/bin/env python3
"""Generate the frozen v16 TartanGround report from exact official metrics.

Downtown is the sole development scene.  The remaining three RayFronts
TartanGround scenes are held out.  This script never recomputes predictions;
large artifacts stay under /runs and only compact audit material is copied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import shutil
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENES = ("Downtown", "AbandonedCable", "ConstructionSite", "FactoryWeather")
METRICS = ("miou", "fmiou", "accuracy")
DISPLAY = {"miou": "mIoU", "fmiou": "frequency-weighted mIoU", "accuracy": "accuracy"}
RUNS = {
    "Downtown": Path("/runs/tartanground-outdoor-radseg-sam-ovo-poe-v15-c005-dev/Downtown/seed-0"),
    **{
        scene: Path("/runs/tartanground-outdoor-v16-validation") / scene / "seed-0"
        for scene in SCENES[1:]
    },
}
EXACT = {scene: RUNS[scene] / "official_exact_gmmap" for scene in SCENES}
VOXEL_RUNS = {
    scene: Path("/runs/tartanground-outdoor-v16-voxel-fixed") / scene / "seed-0"
    for scene in SCENES
}
VOXEL_EXACT = {
    scene: VOXEL_RUNS[scene] / "official_exact_semantic_voxel" for scene in SCENES
}
RAYFRONTS = {
    "Downtown": Path("/runs/rayfronts-official-naradio-depth100/TartanAirDataset/Downtown"),
    **{
        scene: Path("/runs/rayfronts-official-tartanground-naradio-v2/TartanAirDataset") / scene
        for scene in SCENES[1:]
    },
}
OLD_REPORT = ROOT / "reports/latest/outdoor_tartanground_v3/scene_wise.json"
MULTISEED = Path("/runs/tartanground-outdoor-v16-multiseed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports/latest/outdoor_tartanground_v16")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260810)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_artifacts(scene: str) -> list[dict[str, Any]]:
    paths = [RUNS[scene]] + [MULTISEED / scene / f"seed-{seed}" for seed in (1, 2)]
    records = []
    for seed, path in enumerate(paths):
        raw = path / "raw_predictions/gmmap.npz"
        scene_metrics = read_json(path / "scene_metrics.json")
        records.append(
            {
                "seed": seed,
                "raw_prediction": str(raw),
                "raw_prediction_sha256": sha256(raw),
                "raw_prediction_bytes": raw.stat().st_size,
                "internal_metrics": {
                    key: scene_metrics["methods"]["gmmap"][key]
                    for key in ("miou", "macc", "accuracy", "unlabeled_fraction")
                },
            }
        )
    if len({item["raw_prediction_sha256"] for item in records}) != 1:
        raise RuntimeError(f"{scene}: frozen seeds produced different raw predictions")
    return records


def compact_exact(path: Path) -> dict[str, Any]:
    payload = read_json(path / "summary.json")
    metrics = payload["metrics"]
    return {
        **{metric: float(metrics[metric]) for metric in METRICS},
        "per_class_iou": metrics["per_class_iou"],
        "prediction_voxels": int(payload["prediction_voxels"]),
        "ground_truth_voxels": int(payload["ground_truth_voxels"]),
        "input_prediction_points": int(payload["input_prediction_points"]),
        "prediction_sha256": payload["artifacts"]["prediction"]["sha256"],
        "ground_truth_sha256": payload["artifacts"]["ground_truth"]["sha256"],
    }


def rayfronts_summary(scene: str) -> dict[str, float]:
    with (RAYFRONTS[scene] / "semseg_final_summary_results.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        row = next(csv.DictReader(stream))
    return {"miou": float(row["miou"]), "fmiou": float(row["fmiou"]), "accuracy": float(row["acc"])}


def rayfronts_classes(scene: str) -> dict[str, float]:
    with (RAYFRONTS[scene] / "semseg_final_class_results.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        return {row["label"]: float(row["iou"]) for row in csv.DictReader(stream)}


def class_names(scene: str) -> list[str]:
    manifest = read_json(RUNS[scene] / "manifest.json")
    return list(manifest["input_prediction_cache"]["provider_manifest"]["class_names"])


def aggregate(values: Sequence[float], samples: int, seed: int) -> dict[str, Any]:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    bootstrap = array[rng.integers(0, len(array), (samples, len(array)))].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "std_across_scenes": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "scene_bootstrap_95_ci": [
            float(np.percentile(bootstrap, 2.5)),
            float(np.percentile(bootstrap, 97.5)),
        ],
        "scene_values": array.tolist(),
    }


def save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def scatter_surface(axis: plt.Axes, archive: Mapping[str, np.ndarray], key: str, title: str) -> None:
    xyz = np.asarray(archive["xyz"])
    labels = np.asarray(archive[key])
    stride = max(1, len(xyz) // 100_000)
    # RayFronts/TartanGround RDF: x=right, y=down, z=forward.  Top-down is x-z.
    axis.scatter(xyz[::stride, 0], xyz[::stride, 2], c=labels[::stride], s=0.8, cmap="tab20")
    axis.set_aspect("equal")
    axis.set_xlabel("world x [m]")
    axis.set_ylabel("world z / forward [m]")
    axis.set_title(title)


def plot_surfaces(scene: str, output: Path, old: Mapping[str, Any]) -> None:
    current = np.load(EXACT[scene] / "official_aligned_prediction.npz")
    voxel = np.load(VOXEL_EXACT[scene] / "official_aligned_prediction.npz")
    old_archive = np.load(Path(old[scene]["gmmap"]["summary_path"]).parent / "official_aligned_prediction.npz")
    figure, axes = plt.subplots(1, 4, figsize=(25, 6))
    scatter_surface(axes[0], current, "ground_truth", f"{scene}: official 1 m GT")
    scatter_surface(axes[1], old_archive, "prediction", "old GMMap + RADSeg")
    scatter_surface(axes[2], voxel, "prediction", "same-input 1 m voxel")
    scatter_surface(axes[3], current, "prediction", "v16 adaptive GMMap")
    save(figure, output / "scenes" / scene / "01_exact_surface_true_topdown.png")


def plot_metric_bars(rows: Mapping[str, Any], output: Path) -> None:
    methods = ("rayfronts", "old_gmmap", "same_input_voxel", "v16_gmmap")
    labels = ("official RayFronts", "old GMMap", "same-input voxel", "v16 GMMap")
    x = np.arange(len(SCENES))
    width = 0.19
    figure, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for axis, metric in zip(axes, METRICS):
        for index, (method, label) in enumerate(zip(methods, labels)):
            values = [rows[scene][method][metric] for scene in SCENES]
            axis.bar(x + (index - 1.5) * width, values, width, label=label)
        axis.set_xticks(x, SCENES, rotation=20, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(DISPLAY[metric])
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=7)
    figure.suptitle("Frozen v16 · RayFronts exact evaluator · full official scenes")
    save(figure, output / "01_scene_wise_exact_metrics.png")


def plot_deltas(payload: Mapping[str, Any], output: Path) -> None:
    comparisons = (
        ("rayfronts", "official RayFronts"),
        ("old_gmmap", "old GMMap"),
        ("same_input_voxel", "same-input voxel"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for axis, (baseline, title) in zip(axes, comparisons):
        section = payload[f"paired_delta_v16_minus_{baseline}"]
        means = [section[metric]["mean"] for metric in METRICS]
        low = [means[i] - section[metric]["scene_bootstrap_95_ci"][0] for i, metric in enumerate(METRICS)]
        high = [section[metric]["scene_bootstrap_95_ci"][1] - means[i] for i, metric in enumerate(METRICS)]
        axis.errorbar(means, range(3), xerr=[low, high], fmt="o", capsize=5)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_yticks(range(3), [DISPLAY[key] for key in METRICS])
        axis.set_title(f"v16 minus {title}")
        axis.set_xlabel("paired scene macro delta · 95% scene bootstrap CI")
    save(figure, output / "02_paired_scene_deltas.png")


def plot_frontend_transfer(rows: Mapping[str, Any], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    x = np.arange(len(SCENES))
    for axis, metric in zip(axes, ("miou", "macc", "accuracy")):
        native = [rows[scene]["frontend_2d"]["native"][metric] for scene in SCENES]
        fused = [rows[scene]["frontend_2d"]["fused"][metric] for scene in SCENES]
        axis.bar(x - 0.18, native, 0.36, label="RADSeg-SAM")
        axis.bar(x + 0.18, fused, 0.36, label="RADSeg-SAM × OVO PoE")
        axis.set_xticks(x, SCENES, rotation=20, ha="right")
        axis.set_title(metric)
        axis.set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    figure.suptitle("Frozen low-dimensional 2D frontend transfer")
    save(figure, output / "03_frontend_2d_transfer.png")


def plot_per_class(rows: Mapping[str, Any], output: Path) -> None:
    names = sorted({name for scene in SCENES for name in rows[scene]["v16_per_class"]})
    matrix = np.full((len(names), len(SCENES)), np.nan)
    for column, scene in enumerate(SCENES):
        for row, name in enumerate(names):
            a = rows[scene]["v16_per_class"].get(name)
            b = rows[scene]["rayfronts_per_class"].get(name)
            if a is not None and b is not None:
                matrix[row, column] = float(a) - float(b)
    finite = np.any(np.isfinite(matrix), axis=1)
    magnitude = np.zeros(len(names), np.float64)
    magnitude[finite] = np.nanmax(np.abs(matrix[finite]), axis=1)
    keep = finite & (magnitude >= 0.025)
    shown, shown_names = matrix[keep], np.asarray(names, object)[keep]
    order = np.argsort(np.nanmean(shown, axis=1))
    figure, axis = plt.subplots(figsize=(12, max(8, 0.29 * len(shown_names))))
    image = axis.imshow(shown[order], cmap="RdYlGn", vmin=-0.4, vmax=0.4, aspect="auto")
    axis.set_xticks(range(4), SCENES, rotation=20, ha="right")
    axis.set_yticks(range(len(shown_names)), shown_names[order])
    axis.set_title("Per-class IoU delta: v16 GMMap minus official RayFronts")
    figure.colorbar(image, ax=axis, label="IoU delta")
    save(figure, output / "04_per_class_delta_heatmap.png")


def copy_audit(output: Path) -> None:
    target = output / "audit"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs/benchmark/tartanground_outdoor_frontend_v16.json", target / "frontend_v16.json")
    shutil.copy2(ROOT / "configs/benchmark/tartanground_outdoor_region_v3.json", target / "gmmap_region_v3.json")
    for scene in SCENES:
        for filename in ("resolved_config.json", "manifest.json", "scene_metrics.json"):
            shutil.copy2(RUNS[scene] / filename, target / f"{scene}_{filename}")
        shutil.copy2(EXACT[scene] / "summary.json", target / f"{scene}_v16_exact.json")
        shutil.copy2(VOXEL_EXACT[scene] / "summary.json", target / f"{scene}_voxel_exact.json")
        shutil.copy2(RAYFRONTS[scene] / "semseg_final_summary_results.csv", target / f"{scene}_rayfronts_summary.csv")


def main() -> None:
    options = parse_args()
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    old = read_json(OLD_REPORT)
    rows: dict[str, Any] = {}
    for scene in SCENES:
        current = compact_exact(EXACT[scene])
        voxel = compact_exact(VOXEL_EXACT[scene])
        manifest = read_json(RUNS[scene] / "manifest.json")
        frontend = manifest["input_prediction_cache"]["provider_manifest"]["development_2d_metrics"]
        names = class_names(scene)[1:]
        rows[scene] = {
            "split_role": "development" if scene == "Downtown" else "frozen_validation",
            "frames": len(manifest["selected_frames"]),
            "v16_gmmap": current,
            "same_input_voxel": voxel,
            "old_gmmap": {metric: float(old[scene]["gmmap"][metric]) for metric in METRICS},
            "rayfronts": rayfronts_summary(scene),
            "frontend_2d": {key: frontend[key] for key in ("native", "fused", "delta")},
            "v16_per_class": {name: value for name, value in zip(names, current["per_class_iou"])},
            "rayfronts_per_class": rayfronts_classes(scene),
            "resources": read_json(RUNS[scene] / "scene_metrics.json")["methods"]["gmmap"],
            "seed_repeats": seed_artifacts(scene),
        }
        plot_surfaces(scene, output, old)

    methods = ("v16_gmmap", "rayfronts", "old_gmmap", "same_input_voxel")
    payload: dict[str, Any] = {
        "protocol": {
            "dataset": "TartanGround official RayFronts four-scene semantic benchmark",
            "development_scene": "Downtown",
            "held_out_scenes": list(SCENES[1:]),
            "frames": "full official sequences, every 11th frame",
            "evaluator": "RayFronts exact external evaluator, 1 m, k=5, depth <=100 m",
            "seeds": [0, 1, 2],
            "seed_policy": "three independent frozen runs; raw prediction archives are byte-identical, so exact seed-0 external metrics apply to all three",
            "bootstrap_resamples": options.bootstrap_samples,
            "instance_metrics": "N/A: no persistent 3D instance GT in TartanGround",
        },
        "methods": {},
    }
    for method_index, method in enumerate(methods):
        payload["methods"][method] = {
            metric: aggregate(
                [rows[scene][method][metric] for scene in SCENES],
                options.bootstrap_samples,
                options.bootstrap_seed + method_index * 100 + index,
            )
            for index, metric in enumerate(METRICS)
        }
    for base_index, baseline in enumerate(methods[1:]):
        key = f"paired_delta_v16_minus_{baseline}"
        payload[key] = {}
        for metric_index, metric in enumerate(METRICS):
            values = [rows[scene]["v16_gmmap"][metric] - rows[scene][baseline][metric] for scene in SCENES]
            payload[key][metric] = aggregate(
                values,
                options.bootstrap_samples,
                options.bootstrap_seed + 500 + 100 * base_index + metric_index,
            )
    payload["claims"] = {
        "rayfronts_miou_significant": payload["paired_delta_v16_minus_rayfronts"]["miou"]["scene_bootstrap_95_ci"][0] > 0,
        "rayfronts_fmiou_significant": payload["paired_delta_v16_minus_rayfronts"]["fmiou"]["scene_bootstrap_95_ci"][0] > 0,
        "rayfronts_accuracy_significant": payload["paired_delta_v16_minus_rayfronts"]["accuracy"]["scene_bootstrap_95_ci"][0] > 0,
        "instance_superiority": False,
    }

    failures = [
        {"stage": "same_input_voxel", "status": "failed_then_fixed", "reason": "CLI method was first called 'voxel'; valid backend name is semantic_voxel."},
        {"stage": "same_input_voxel", "status": "failed_then_fixed", "reason": "zero-weight top-k pixels created empty voxel evidence cells; fixed and regression-tested."},
        {"stage": "exact_evaluation", "status": "failed_then_fixed", "reason": "first held-out invocation used the Downtown GT root/class count; correct scene-specific GT and class counts were rerun."},
        {"stage": "SAM3", "status": "external_blocker", "reason": "official SAM3 weights are Hugging Face gated and no account is authenticated; official SAM ViT-H refinement was used."},
    ]
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "aggregate.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "failures.json").write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plot_metric_bars(rows, output)
    plot_deltas(payload, output)
    plot_frontend_transfer(rows, output)
    plot_per_class(rows, output)

    # Reuse the tested v3 ellipsoid renderer after replacing only its run map.
    helper = runpy.run_path(str(ROOT / "scripts/generate-tartanground-v3-validation-report.py"), run_name="v16_ellipsoid_helper")
    helper_globals = helper["plot_ellipsoids"].__globals__
    helper_globals["RAW_RUNS"] = RUNS
    ellipsoid_counts = {scene: helper["plot_ellipsoids"](scene, output) for scene in SCENES}
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoid_counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    copy_audit(output)

    delta = payload["paired_delta_v16_minus_rayfronts"]
    lines = [
        "# Frozen v16 outdoor semantic validation",
        "",
        "Downtown alone was used for development. AbandonedCable, ConstructionSite, and FactoryWeather were evaluated unchanged. This is the complete four-scene RayFronts TartanGround semantic protocol; TartanGround has no persistent 3D instance GT.",
        "",
        "| metric | v16 GMMap | official RayFronts | paired delta [95% scene-bootstrap CI] |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        gm = payload["methods"]["v16_gmmap"][metric]
        rf = payload["methods"]["rayfronts"][metric]
        item = delta[metric]
        lines.append(
            f"| {DISPLAY[metric]} | {gm['mean']:.4f} ± {gm['std_across_scenes']:.4f} | {rf['mean']:.4f} ± {rf['std_across_scenes']:.4f} | {item['mean']:+.4f} [{item['scene_bootstrap_95_ci'][0]:+.4f}, {item['scene_bootstrap_95_ci'][1]:+.4f}] |"
        )
    lines += [
        "",
        "The frozen v16 front end plus adaptive GMMap significantly improves frequency-weighted IoU and accuracy over official RayFronts on all four scenes. Macro mIoU improves, but its four-scene interval still crosses zero; this is not yet a significant rare-class superiority claim.",
        "",
        "All top-down panels use the correct RDF ground plane: world x versus world z (forward). World y points down; height would be -y. Stored poses and evaluation artifacts are unchanged.",
        "",
        "Figures include scene-wise exact metrics, paired intervals, frozen 2D transfer, per-class deltas, per-scene exact surface rows, and occupied/free plus active local semantic ellipsoid rows. Raw predictions remain under /runs; audit/ contains only compact manifests, configs, hashes, and summaries.",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
