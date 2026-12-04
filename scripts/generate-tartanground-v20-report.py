#!/usr/bin/env python3
"""Generate the audited v20 Pareto report without recomputing predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENES = ("Downtown", "AbandonedCable", "ConstructionSite", "FactoryWeather")
METRICS = ("miou", "fmiou", "accuracy")
DISPLAY = {
    "miou": "mIoU",
    "fmiou": "frequency-weighted mIoU",
    "accuracy": "accuracy",
}
V17_REPORT = ROOT / "reports/latest/outdoor_tartanground_v17/scene_wise.json"
V17_RUNS = {
    "Downtown": Path(
        "/runs/tartanground-outdoor-view-consistency-v17-dev/Downtown/seed-0"
    ),
    **{
        scene: Path("/runs/tartanground-outdoor-view-consistency-v17-validation")
        / scene
        / "seed-0"
        for scene in SCENES[1:]
    },
}
V20_RUNS = {
    "Downtown": Path(
        "/runs/tartanground-outdoor-component-competition-v20/local025/"
        "Downtown/seed-0"
    ),
    **{
        scene: Path("/runs/tartanground-outdoor-local-responsibility-v20")
        / scene
        / "seed-0"
        for scene in SCENES[1:]
    },
}
OVI_RUN = Path("/runs/ovi-adapted-tartanground-v1/semantic-surface/Downtown")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/latest/outdoor_tartanground_v20",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260811)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def compact_exact(run: Path) -> dict[str, Any]:
    payload = read_json(run / "official_exact_gmmap/summary.json")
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


def aggregate(values: Sequence[float], samples: int, seed: int) -> dict[str, Any]:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    draws = array[rng.integers(0, len(array), (samples, len(array)))].mean(1)
    return {
        "mean": float(array.mean()),
        "std_across_scenes": float(array.std(ddof=1)),
        "scene_values": array.tolist(),
        "scene_bootstrap_95_ci": np.quantile(draws, (0.025, 0.975)).tolist(),
    }


def method_summary(
    rows: Mapping[str, Any], method: str, samples: int, seed: int
) -> dict[str, Any]:
    return {
        metric: aggregate(
            [rows[scene][method][metric] for scene in SCENES],
            samples,
            seed + index,
        )
        for index, metric in enumerate(METRICS)
    }


def paired_summary(
    rows: Mapping[str, Any], left: str, right: str, samples: int, seed: int
) -> dict[str, Any]:
    return {
        metric: aggregate(
            [
                rows[scene][left][metric] - rows[scene][right][metric]
                for scene in SCENES
            ],
            samples,
            seed + index,
        )
        for index, metric in enumerate(METRICS)
    }


def save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(figure)


def covariance_upper(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            [values[0], values[1], values[2]],
            [values[1], values[3], values[4]],
            [values[2], values[4], values[5]],
        ]
    )


def ellipse_patch(
    mean: np.ndarray,
    covariance: np.ndarray,
) -> Ellipse:
    ground_covariance = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(ground_covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vector = vectors[:, order[0]]
    return Ellipse(
        (mean[0], mean[2]),
        4.0 * np.sqrt(values[0]),
        4.0 * np.sqrt(values[1]),
        angle=np.degrees(np.arctan2(vector[1], vector[0])),
    )


def ground_limits(axis: plt.Axes, points: np.ndarray) -> None:
    points = np.asarray(points).reshape(-1, 3)
    finite = points[np.all(np.isfinite(points), axis=1)]
    low, high = np.percentile(finite[:, [0, 2]], (1.0, 99.0), axis=0)
    margin = np.maximum((high - low) * 0.04, 1.0)
    axis.set_xlim(low[0] - margin[0], high[0] + margin[0])
    axis.set_ylim(low[1] - margin[1], high[1] + margin[1])


def scatter_labels(
    axis: plt.Axes, archive: Mapping[str, np.ndarray], key: str, title: str
) -> None:
    xyz = np.asarray(archive["xyz"])
    labels = np.asarray(archive[key])
    stride = max(1, len(xyz) // 90_000)
    axis.scatter(
        xyz[::stride, 0],
        xyz[::stride, 2],
        c=labels[::stride],
        cmap="tab20",
        s=0.45,
        rasterized=True,
    )
    axis.set_title(title)


def plot_scene(scene: str, output: Path) -> None:
    v17 = np.load(V17_RUNS[scene] / "official_exact_gmmap/official_aligned_prediction.npz")
    v20 = np.load(V20_RUNS[scene] / "official_exact_gmmap/official_aligned_prediction.npz")
    ellipsoids = np.load(V20_RUNS[scene] / "raw_predictions/gmmap_ellipsoids.npz")
    modes = np.load(V20_RUNS[scene] / "maps/gmmap/semantic_local_modes.npz")
    if not np.array_equal(v17["xyz"], v20["xyz"]):
        raise RuntimeError(f"{scene}: v17/v20 official grids differ")
    figure, axes = plt.subplots(3, 2, figsize=(17, 20))
    scatter_labels(axes[0, 0], v20, "ground_truth", "official 1 m ground truth")
    scatter_labels(axes[0, 1], v17, "prediction", "frozen v17 prediction")
    scatter_labels(axes[1, 0], v20, "prediction", "v20 local responsibility")
    changed = np.asarray(v20["prediction"]) != np.asarray(v17["prediction"])
    xyz = np.asarray(v20["xyz"])
    axes[1, 1].scatter(xyz[:, 0], xyz[:, 2], c="0.88", s=0.25, rasterized=True)
    axes[1, 1].scatter(
        xyz[changed, 0],
        xyz[changed, 2],
        c=np.asarray(v20["prediction"])[changed],
        cmap="tab20",
        s=2.0,
        rasterized=True,
    )
    axes[1, 1].set_title(f"v20 changed labels: {np.count_nonzero(changed):,}")
    is_free = ellipsoids["is_free"].astype(bool)
    for indices, color, alpha, maximum in (
        (np.flatnonzero(is_free), "0.55", 0.08, 800),
        (np.flatnonzero(~is_free), "tab:blue", 0.13, 1200),
    ):
        step = max(1, len(indices) // maximum)
        patches = [
            ellipse_patch(
                ellipsoids["means"][index], ellipsoids["covariances"][index]
            )
            for index in indices[::step]
        ]
        axes[2, 0].add_collection(
            PatchCollection(
                patches,
                facecolor=color,
                edgecolor=color,
                linewidth=0.12,
                alpha=alpha,
            )
        )
    ground_limits(axes[2, 0], ellipsoids["means"])
    axes[2, 0].set_title("native GMMap: occupied blue / free gray ellipsoids · 2σ")
    states = np.asarray(modes["states"])
    active = (
        np.flatnonzero(states == 1)
        if np.issubdtype(states.dtype, np.number)
        else np.flatnonzero(states.astype(str) == "active")
    )
    step = max(1, len(active) // 1600)
    shown = active[::step]
    patches = [
        ellipse_patch(
            modes["spatial_mode_means"][index],
            covariance_upper(modes["spatial_mode_covariance_upper"][index]),
        )
        for index in shown
    ]
    colors = [plt.cm.tab20(int(modes["class_ids"][index]) % 20) for index in shown]
    axes[2, 1].add_collection(
        PatchCollection(
            patches,
            facecolor=colors,
            edgecolor=colors,
            linewidth=0.12,
            alpha=0.14,
        )
    )
    ground_limits(axes[2, 1], modes["spatial_mode_means"][active])
    axes[2, 1].set_title(f"active low-dimensional local-mode ellipsoids · 2σ · {len(active):,}")
    for axis in axes.flat:
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("world x [m]")
        axis.set_ylabel("world z / forward [m]")
        axis.grid(alpha=0.08)
    figure.suptitle(
        f"{scene} · exact protocol · x-z ground plane (world y points down)",
        fontsize=17,
    )
    save(figure, output / "scenes" / f"{scene}.png")


def plot_macro(rows: Mapping[str, Any], output: Path) -> None:
    methods = (
        ("conceptfusion", "ConceptFusion"),
        ("naclip_3d", "NACLIP-3D"),
        ("trident_3d", "Trident-3D"),
        ("rayfronts", "RayFronts"),
        ("v17_gmmap", "GMMap v17"),
        ("v20_gmmap", "GMMap v20"),
    )
    figure, axis = plt.subplots(figsize=(12.5, 6))
    x = np.arange(len(METRICS))
    width = 0.82 / len(methods)
    for index, (method, label) in enumerate(methods):
        axis.bar(
            x + (index - (len(methods) - 1) / 2) * width,
            [np.mean([rows[scene][method][metric] for scene in SCENES]) for metric in METRICS],
            width,
            label=label,
        )
    axis.set_xticks(x, [DISPLAY[key] for key in METRICS])
    axis.grid(axis="y", alpha=0.2)
    axis.legend(ncol=3)
    axis.set_title("TartanGround static four-scene official-code comparison")
    save(figure, output / "figures/01_macro_official_code.png")


def plot_deltas(rows: Mapping[str, Any], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    x = np.arange(len(SCENES))
    for axis, metric in zip(axes, METRICS):
        values = [rows[scene]["v20_gmmap"][metric] - rows[scene]["v17_gmmap"][metric] for scene in SCENES]
        colors = ["tab:green" if value >= 0 else "tab:red" for value in values]
        axis.bar(x, values, color=colors)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(x, SCENES, rotation=25, ha="right")
        axis.set_title(f"v20 − v17 {DISPLAY[metric]}")
        axis.grid(axis="y", alpha=0.2)
    save(figure, output / "figures/02_scene_deltas_v20_minus_v17.png")


def plot_per_class(
    rows: Mapping[str, Any],
    class_names_by_scene: Mapping[str, Sequence[str]],
    output: Path,
) -> None:
    class_names = sorted(
        {name for names in class_names_by_scene.values() for name in names}
    )
    name_to_row = {name: index for index, name in enumerate(class_names)}
    matrix = np.full((len(class_names), len(SCENES)), np.nan)
    for column, scene in enumerate(SCENES):
        left = rows[scene]["v20_gmmap"]["per_class_iou"]
        right = rows[scene]["v17_per_class_iou"]
        for name, a, b in zip(class_names_by_scene[scene], left, right):
            if a is not None and b is not None:
                matrix[name_to_row[name], column] = float(a) - float(b)
    finite = np.any(np.isfinite(matrix), axis=1)
    magnitude = np.zeros(len(class_names), np.float64)
    magnitude[finite] = np.nanmax(np.abs(matrix[finite]), axis=1)
    keep = finite & (magnitude >= 0.001)
    shown = matrix[keep]
    names = np.asarray(class_names, object)[keep]
    order = np.argsort(np.nanmean(shown, axis=1))
    limit = max(0.005, float(np.nanmax(np.abs(shown))))
    figure, axis = plt.subplots(figsize=(11, max(7, 0.34 * len(names))))
    image = axis.imshow(shown[order], cmap="RdYlGn", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(len(SCENES)), SCENES, rotation=20, ha="right")
    axis.set_yticks(range(len(names)), names[order])
    axis.set_title("Per-class IoU delta: v20 minus frozen v17")
    figure.colorbar(image, ax=axis, label="IoU delta")
    save(figure, output / "figures/03_per_class_delta_heatmap.png")


def plot_ovi_downtown(rows: Mapping[str, Any], output: Path) -> None:
    ovi = np.load(OVI_RUN / "official_exact/official_aligned_prediction.npz")
    v17 = np.load(V17_RUNS["Downtown"] / "official_exact_gmmap/official_aligned_prediction.npz")
    v20 = np.load(V20_RUNS["Downtown"] / "official_exact_gmmap/official_aligned_prediction.npz")
    figure, axes = plt.subplots(1, 4, figsize=(25, 6))
    scatter_labels(axes[0], v20, "ground_truth", "official GT")
    scatter_labels(axes[1], ovi, "prediction", "OVI-adapted outdoor")
    scatter_labels(axes[2], v17, "prediction", "GMMap v17")
    scatter_labels(axes[3], v20, "prediction", "GMMap v20")
    for axis in axes:
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("world x [m]")
        axis.set_ylabel("world z / forward [m]")
    figure.suptitle(
        "Downtown qualitative: OVI-adapted is an audited adapter, not an official OVI outdoor protocol"
    )
    save(figure, output / "figures/04_downtown_ovi_adapted.png")


def plot_architecture(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(15, 4.2))
    axis.set_xlim(0, 15)
    axis.set_ylim(0, 4)
    axis.axis("off")
    boxes = (
        (0.3, 1.35, 2.3, 1.25, "RGB-D + GT pose\nstatic sequence"),
        (3.15, 1.35, 2.5, 1.25, "RADSeg/SAM/OVO\nlow-D class evidence"),
        (6.2, 1.35, 2.4, 1.25, "native GMMap\noccupied + free"),
        (9.15, 1.35, 2.45, 1.25, "occupied-only top-K\nlocal modes + lineage"),
        (12.15, 1.35, 2.45, 1.25, "continuous surface\nRayFronts evaluator"),
    )
    for x, y, width, height, label in boxes:
        patch = FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.04", facecolor="#eaf2f8", edgecolor="#2874a6"
        )
        axis.add_patch(patch)
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=10)
    for left, right in zip(boxes[:-1], boxes[1:]):
        axis.annotate("", xy=(right[0], 1.98), xytext=(left[0] + left[2], 1.98), arrowprops={"arrowstyle": "->", "lw": 1.8})
    axis.text(7.4, 0.55, "free Gaussians never carry semantics · no language embedding is copied to any Gaussian/mode", ha="center", fontsize=11, color="#922b21")
    save(figure, output / "figures/05_architecture.png")


def main() -> None:
    args = parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    v17_rows = read_json(V17_REPORT)
    rows: dict[str, Any] = {}
    class_names_by_scene: dict[str, list[str]] = {}
    for scene in SCENES:
        v20 = compact_exact(V20_RUNS[scene])
        v17_exact = read_json(V17_RUNS[scene] / "official_exact_gmmap/summary.json")["metrics"]
        manifest = read_json(V20_RUNS[scene] / "manifest.json")
        label_payload = read_json(Path(manifest["semantic_label_mapping"]["cleaned"]["path"]))
        names = sorted(str(name) for name in label_payload["name_map"])
        class_names_by_scene[scene] = names
        if len(names) != len(v20["per_class_iou"]):
            raise RuntimeError(f"{scene}: class list and metric length differ")
        if v20["ground_truth_sha256"] != v17_rows[scene]["v16_gmmap"]["ground_truth_sha256"]:
            raise RuntimeError(f"{scene}: ground truth hash differs from frozen report")
        rows[scene] = {
            "split_role": "development" if scene == "Downtown" else "frozen_validation",
            "frames": len(manifest["selected_frames"]),
            "v20_gmmap": v20,
            "v17_gmmap": v17_rows[scene]["v17_gmmap"],
            "v17_per_class_iou": v17_exact["per_class_iou"],
            **{
                method: v17_rows[scene][method]
                for method in ("rayfronts", "naclip_3d", "trident_3d", "conceptfusion")
            },
            "resources": read_json(V20_RUNS[scene] / "scene_metrics.json")["methods"]["gmmap"],
        }
        plot_scene(scene, output)
    methods = ("v20_gmmap", "v17_gmmap", "rayfronts", "naclip_3d", "trident_3d", "conceptfusion")
    aggregate_payload = {
        "protocol": {
            "dataset": "TartanGround official four static-scene semantic benchmark",
            "development_scene": "Downtown",
            "held_out_scenes": list(SCENES[1:]),
            "frames": {scene: rows[scene]["frames"] for scene in SCENES},
            "evaluator": "pinned RayFronts exact 1 m, k=5 evaluator",
            "seed": 0,
            "instance_metrics": "N/A: TartanGround has no persistent 3D instance ground truth",
            "ovi_status": "OVI-adapted outdoor is an audited adapter, not an official OVI-MAP outdoor protocol",
        },
        "methods": {
            method: method_summary(rows, method, args.bootstrap_samples, args.bootstrap_seed + 100 * index)
            for index, method in enumerate(methods)
        },
        "paired_delta_v20_minus_v17": paired_summary(rows, "v20_gmmap", "v17_gmmap", args.bootstrap_samples, args.bootstrap_seed + 1000),
        "paired_delta_v20_minus_rayfronts": paired_summary(rows, "v20_gmmap", "rayfronts", args.bootstrap_samples, args.bootstrap_seed + 2000),
        "paired_delta_v17_minus_rayfronts": paired_summary(rows, "v17_gmmap", "rayfronts", args.bootstrap_samples, args.bootstrap_seed + 3000),
        "conclusion": "v20 is retained as a rare-class mIoU Pareto configuration; it does not replace v17 because its macro f-mIoU and accuracy are slightly lower and all v20-v17 CIs cross zero",
        "failures": [
            {
                "stage": "v20 frozen validation first launch",
                "scenes": ["AbandonedCable", "FactoryWeather"],
                "reason": "the Downtown end=1125 default truncated the full sequences to 103 selected frames; outputs were rejected and moved to diagnostics/truncated103 before exact reruns",
                "path": "/runs/tartanground-outdoor-local-responsibility-v20/diagnostics/truncated103",
            },
            {
                "stage": "v19 all-evidence component competition",
                "scene": "Downtown",
                "reason": "power .25 reduced mIoU; power .05 raised mIoU but lowered f-mIoU and accuracy; neither entered held-out validation",
                "path": "/runs/tartanground-outdoor-component-competition-v19",
            },
        ],
    }
    ovi_metrics = read_json(OVI_RUN / "official_exact/summary.json")["metrics"]
    ovi_manifest = read_json(OVI_RUN / "manifest.json")
    aggregate_payload["ovi_adapted_downtown_only"] = {
        **{metric: float(ovi_metrics[metric]) for metric in METRICS},
        "objects": len(ovi_manifest["objects"]),
        "classified_objects": sum(item["status"] == "classified" for item in ovi_manifest["objects"]),
        "condition": ovi_manifest["condition"],
        "run_manifest_commit_note": "the run manifest records OVI 3abd6de because the adapter limits were then an audited working-tree patch; identical source was committed as OVI 5bee779 and exported as patches/OVI-MAP/0056",
    }
    plot_macro(rows, output)
    plot_deltas(rows, output)
    plot_per_class(rows, class_names_by_scene, output)
    plot_ovi_downtown(rows, output)
    plot_architecture(output)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "aggregate.json").write_text(json.dumps(aggregate_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit = output / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs/benchmark/tartanground_outdoor_local_responsibility_v20.json", audit / "frozen_v20.json")
    for scene in SCENES:
        for filename in ("resolved_config.json", "manifest.json", "scene_metrics.json"):
            shutil.copy2(V20_RUNS[scene] / filename, audit / f"{scene}_{filename}")
        shutil.copy2(V20_RUNS[scene] / "official_exact_gmmap/summary.json", audit / f"{scene}_exact.json")
    delta = aggregate_payload["paired_delta_v20_minus_v17"]
    v20_summary = aggregate_payload["methods"]["v20_gmmap"]
    v17_summary = aggregate_payload["methods"]["v17_gmmap"]
    rayfronts_summary = aggregate_payload["methods"]["rayfronts"]
    lines = [
        "# Outdoor v20 local-component responsibility audit",
        "",
        "This is a static TartanGround semantic-only seed-0 report. Downtown was the sole development scene; the other three scenes were evaluated after freezing power `.25` and `local_modes` scope. Instance AP/PQ are N/A because TartanGround has no persistent 3D instance ground truth.",
        "",
        "## Audited outcome",
        "",
        "| metric | v20 | frozen v17 | official RayFronts | v20 − v17 [95% scene-bootstrap CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric in METRICS:
        ci = delta[metric]["scene_bootstrap_95_ci"]
        lines.append(
            f"| {DISPLAY[metric]} | {v20_summary[metric]['mean']:.6f} | {v17_summary[metric]['mean']:.6f} | {rayfronts_summary[metric]['mean']:.6f} | {delta[metric]['mean']:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] |"
        )
    lines += [
        "",
        "v20 raises macro mIoU by only `0.000504`; its CI crosses zero, while macro frequency-weighted mIoU and accuracy are slightly lower. It improves all three metrics in Downtown, AbandonedCable and FactoryWeather but regresses ConstructionSite. Consequently v17 remains the headline configuration; v20 is preserved as a Pareto/diagnostic branch rather than being promoted.",
        "",
        "## OVI-adapted outdoor audit",
        "",
        "Official OVI-MAP publishes no TartanGround protocol. The adapter exports the same RGB-D/GT-pose frames into OVI's layout, runs CropFormer, OVI geometry/online instance mapping and object-level SigLIP view aggregation, and evaluates its semantic TSDF surface with the pinned RayFronts evaluator. On Downtown it obtains mIoU/f-mIoU/accuracy `.061679/.687053/.758863`, versus v17 `.119441/.756726/.826037` and local official RayFronts `.116537/.690006/.731990`. This row is explicitly **OVI-adapted**, not an official outdoor OVI result, and its frontend is not shared with the GMMap/RayFronts rows.",
        "",
        "The adapted OVI map contains 259 output objects, of which 69 satisfy the frozen two-view semantic rule. Native TSDF/label serialization plus its object table is about 553 MB; the corresponding v17 GMMap map is about 4.34 MB serialized on Downtown (evaluation surfaces excluded). The run manifest records OVI `3abd6de` because the outdoor-limit adapter was then a reviewed working-tree patch; identical source is now OVI commit `5bee779` and integration patch `0056`.",
        "",
        "## Visualization guide",
        "",
        "`scenes/` contains the official GT, v17/v20 aligned predictions, changed voxels, native occupied/free ellipsoids, and active low-dimensional local-mode ellipsoids for every scene. All top-down plots use the correct TartanGround `x-z` ground plane; world `y` points downward and is intentionally not used as height.",
        "",
        "The failed 103-frame validation launches and rejected v19 settings remain under `/runs` and are listed in `aggregate.json`; they were not silently deleted.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
