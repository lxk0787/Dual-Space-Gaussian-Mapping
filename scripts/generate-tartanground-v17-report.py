#!/usr/bin/env python3
"""Generate the frozen v17 TartanGround report and official-baseline audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENES = ("Downtown", "AbandonedCable", "ConstructionSite", "FactoryWeather")
RUNS = {
    "Downtown": Path("/runs/tartanground-outdoor-view-consistency-v17-dev/Downtown/seed-0"),
    **{
        scene: Path("/runs/tartanground-outdoor-view-consistency-v17-validation")
        / scene
        / "seed-0"
        for scene in SCENES[1:]
    },
}
V16 = ROOT / "reports/latest/outdoor_tartanground_v16/scene_wise.json"
NACLIP = Path("/runs/rayfronts-official-baselines/naclip/TartanAirDataset")
OPTIONAL_OFFICIAL = {
    "trident_3d": Path("/runs/rayfronts-official-baselines/trident/TartanAirDataset"),
    "conceptfusion": Path(
        "/runs/rayfronts-official-baselines/conceptfusion/TartanAirDataset"
    ),
}
PAPER_TABLE = {
    "conceptfusion": {"miou": 0.0584, "fmiou": 0.3278, "accuracy": 0.3976},
    "naclip_3d": {"miou": 0.0966, "fmiou": 0.4082, "accuracy": 0.5410},
    "trident_3d": {"miou": 0.0986, "fmiou": 0.4356, "accuracy": 0.5534},
    "rayfronts": {"miou": 0.1322, "fmiou": 0.4343, "accuracy": 0.5726},
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/latest/outdoor_tartanground_v17",
    )
    return parser.parse_args()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def exact(path: Path) -> dict:
    metrics = read_json(path)["metrics"]
    return {key: float(metrics[key]) for key in ("miou", "fmiou", "accuracy")}


def csv_metrics(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    return {
        "miou": float(row["miou"]),
        "fmiou": float(row["fmiou"]),
        "accuracy": float(row["acc"]),
    }


def method_summary(rows: dict, method: str) -> dict:
    result = {}
    for metric in ("miou", "fmiou", "accuracy"):
        values = np.asarray([rows[scene][method][metric] for scene in SCENES])
        rng = np.random.default_rng(1701)
        draws = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
        result[metric] = {
            "mean": float(values.mean()),
            "std_across_scenes": float(values.std(ddof=1)),
            "scene_values": values.tolist(),
            "scene_bootstrap_95_ci": np.percentile(draws, [2.5, 97.5]).tolist(),
        }
    return result


def paired_summary(rows: dict, baseline: str) -> dict:
    result = {}
    for metric in ("miou", "fmiou", "accuracy"):
        values = np.asarray(
            [
                rows[scene]["v17_gmmap"][metric]
                - rows[scene][baseline][metric]
                for scene in SCENES
            ]
        )
        rng = np.random.default_rng(1701)
        draws = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
        result[metric] = {
            "mean": float(values.mean()),
            "std_across_scenes": float(values.std(ddof=1)),
            "scene_values": values.tolist(),
            "scene_bootstrap_95_ci": np.percentile(draws, [2.5, 97.5]).tolist(),
        }
    return result


def savefig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_metrics(rows: dict, output: Path):
    methods = ["rayfronts", "naclip_3d"]
    labels = ["official RayFronts", "official NACLIP-3D"]
    for method, label in (
        ("trident_3d", "official Trident-3D"),
        ("conceptfusion", "official ConceptFusion"),
    ):
        if all(rows[scene][method] is not None for scene in SCENES):
            methods.append(method)
            labels.append(label)
    methods.extend(("v16_gmmap", "v17_gmmap"))
    labels.extend(("v16 GMMap", "v17 GMMap"))
    metrics = ("miou", "fmiou", "accuracy")
    x = np.arange(len(metrics))
    fig, axis = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(methods)
    for index, (method, label) in enumerate(zip(methods, labels)):
        axis.bar(
            x + (index - (len(methods) - 1) / 2.0) * width,
            [np.mean([rows[scene][method][metric] for scene in SCENES]) for metric in metrics],
            width,
            label=label,
        )
    axis.set_xticks(x, ("mIoU", "frequency-weighted mIoU", "accuracy"))
    axis.set_ylim(0.0, 0.7)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=3)
    axis.set_title("TartanGround four-scene local official-code comparison")
    savefig(fig, output / "figures/01_official_baselines.png")


def plot_scene_miou(rows: dict, output: Path):
    x = np.arange(len(SCENES))
    fig, axis = plt.subplots(figsize=(14, 5))
    methods = [
        ("rayfronts", "RayFronts"),
        ("naclip_3d", "NACLIP-3D"),
    ]
    methods.extend(
        (method, label)
        for method, label in (
            ("trident_3d", "Trident-3D"),
            ("conceptfusion", "ConceptFusion"),
        )
        if all(rows[scene][method] is not None for scene in SCENES)
    )
    methods.extend((("v16_gmmap", "v16"), ("v17_gmmap", "v17")))
    width = 0.84 / len(methods)
    for index, (method, label) in enumerate(methods):
        offset = (index - (len(methods) - 1) / 2.0) * width
        axis.bar(x + offset, [rows[s][method]["miou"] for s in SCENES], width, label=label)
    axis.set_xticks(x, SCENES, rotation=20, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    axis.set_title("Scene-wise mIoU; Downtown is development, other scenes are frozen validation")
    savefig(fig, output / "figures/02_scene_miou.png")


def add_ellipse(axis, mean, covariance, color, alpha):
    covariance = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vector = vectors[:, order[0]]
    axis.add_patch(
        Ellipse(
            (mean[0], mean[2]),
            4.0 * np.sqrt(values[0]),
            4.0 * np.sqrt(values[1]),
            angle=np.degrees(np.arctan2(vector[1], vector[0])),
            facecolor=color,
            edgecolor=color,
            linewidth=0.2,
            alpha=alpha,
        )
    )


def covariance_upper(values):
    return np.asarray(
        [[values[0], values[1], values[2]], [values[1], values[3], values[4]], [values[2], values[4], values[5]]]
    )


def set_ground_limits(axis, points):
    points = np.asarray(points, np.float64).reshape(-1, 3)
    finite = points[np.all(np.isfinite(points), axis=1)]
    if not len(finite):
        return
    low, high = np.percentile(finite[:, [0, 2]], (1.0, 99.0), axis=0)
    margin = np.maximum((high - low) * 0.05, 1.0)
    axis.set_xlim(low[0] - margin[0], high[0] + margin[0])
    axis.set_ylim(low[1] - margin[1], high[1] + margin[1])


def plot_scene(run: Path, scene: str, output: Path):
    raw = np.load(run / "raw_predictions/gmmap.npz")
    ellipsoids = np.load(run / "raw_predictions/gmmap_ellipsoids.npz")
    modes = np.load(run / "maps/gmmap/semantic_local_modes.npz")
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))
    xyz = raw["xyz"]
    take = np.linspace(0, len(xyz) - 1, min(len(xyz), 90000)).astype(np.int64)
    axes[0, 0].scatter(xyz[take, 0], xyz[take, 2], c=raw["ground_truth"][take], s=0.4, cmap="tab20")
    axes[0, 1].scatter(xyz[take, 0], xyz[take, 2], c=raw["labels"][take], s=0.4, cmap="tab20")
    axes[0, 0].set_title("official ground-truth grid")
    axes[0, 1].set_title("v17 GMMap aligned semantics")
    is_free = ellipsoids["is_free"].astype(bool)
    for index in np.flatnonzero(is_free)[:: max(1, np.count_nonzero(is_free) // 2500)]:
        add_ellipse(axes[1, 0], ellipsoids["means"][index], ellipsoids["covariances"][index], "0.6", 0.10)
    for index in np.flatnonzero(~is_free)[:: max(1, np.count_nonzero(~is_free) // 3500)]:
        add_ellipse(axes[1, 0], ellipsoids["means"][index], ellipsoids["covariances"][index], "tab:blue", 0.15)
    set_ground_limits(axes[1, 0], ellipsoids["means"])
    axes[1, 0].set_title("occupied blue / free gray native GMMap ellipsoids · 2σ")
    surface = raw["prediction_surface_xyz"]
    surf_take = np.linspace(0, len(surface) - 1, min(len(surface), 90000)).astype(np.int64)
    axes[1, 1].scatter(surface[surf_take, 0], surface[surf_take, 2], c=raw["prediction_surface_labels"][surf_take], s=0.5, cmap="tab20")
    axes[1, 1].set_title("published protocol surface")
    states = modes["states"]
    active = np.flatnonzero(states == 1) if np.issubdtype(states.dtype, np.number) else np.flatnonzero(states.astype(str) == "active")
    for index in active[:: max(1, len(active) // 3500)]:
        add_ellipse(
            axes[2, 0],
            modes["spatial_mode_means"][index],
            covariance_upper(modes["spatial_mode_covariance_upper"][index]),
            plt.cm.tab20(int(modes["class_ids"][index]) % 20),
            0.15,
        )
    set_ground_limits(axes[2, 0], modes["spatial_mode_means"][active])
    axes[2, 0].set_title("active view-normalized semantic local-mode ellipsoids · 2σ")
    axes[2, 1].axis("off")
    axes[2, 1].text(
        0.02,
        0.98,
        f"{scene}\noccupied={np.count_nonzero(~is_free):,}\nfree={np.count_nonzero(is_free):,}\nactive modes={len(active):,}\nworld y is down; panels use x-z ground plane",
        va="top",
        fontsize=14,
    )
    for axis in axes.flat:
        if axis.axison:
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel("world x")
            axis.set_ylabel("world z (forward)")
            axis.grid(alpha=0.1)
    fig.suptitle(f"{scene} · frozen v17 qualitative and ellipsoid audit")
    savefig(fig, output / "scenes" / f"{scene}.png")


def main():
    args = parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    v16 = read_json(V16)
    rows = {}
    for scene in SCENES:
        run = RUNS[scene]
        rows[scene] = {
            "split_role": "development" if scene == "Downtown" else "frozen_validation",
            "v17_gmmap": exact(run / "official_exact_gmmap/summary.json"),
            "v16_gmmap": v16[scene]["v16_gmmap"],
            "rayfronts": v16[scene]["rayfronts"],
            "naclip_3d": csv_metrics(NACLIP / scene / "semseg_final_summary_results.csv"),
        }
        for method, root in OPTIONAL_OFFICIAL.items():
            path = root / scene / "semseg_final_summary_results.csv"
            rows[scene][method] = csv_metrics(path) if path.is_file() else None
        metrics = read_json(run / "scene_metrics.json")["methods"]["gmmap"]
        rows[scene]["resources"] = {
            key: metrics[key]
            for key in ("timing_s", "end_to_end_timing_s", "memory_bytes", "serialized_bytes", "statistics")
        }
        plot_scene(run, scene, output)
    methods = ["v17_gmmap", "v16_gmmap", "rayfronts", "naclip_3d"]
    methods.extend(
        method
        for method in OPTIONAL_OFFICIAL
        if all(rows[scene][method] is not None for scene in SCENES)
    )
    aggregate = {
        "protocol": {
            "dataset": "TartanGround official four static-scene semantic benchmark",
            "development_scene": "Downtown",
            "held_out_scenes": list(SCENES[1:]),
            "evaluator": "pinned RayFronts exact 1m/k=5 evaluator",
            "instance_metrics": "N/A: TartanGround has no persistent 3D instance ground truth",
            "ovi_official_status": "N/A: official OVI-MAP publishes no TartanGround/outdoor protocol; OVO region semantics in the frontend are not relabeled as an OVI-MAP baseline",
        },
        "methods": {method: method_summary(rows, method) for method in methods},
        "paired_delta_v17_minus_rayfronts": paired_summary(rows, "rayfronts"),
        "paired_delta_v17_minus_v16": paired_summary(rows, "v16_gmmap"),
        "paper_table_reference_only": PAPER_TABLE,
        "official_code_optional": {
            method: all(rows[scene][method] is not None for scene in SCENES)
            for method in OPTIONAL_OFFICIAL
        },
        "failures": [
            {
                "scene": "AbandonedCable",
                "stage": "first frozen validation launch",
                "reason": "Downtown end=1125 did not match the full 145-frame cache; rejected by manifest check and rerun with manifest-derived end=1595",
                "log": "/runs/tartanground-outdoor-view-consistency-v17-validation/AbandonedCable.failed_end1125.log",
            },
            {
                "scene": "Downtown",
                "stage": "official ConceptFusion first launch",
                "reason": "pinned RayFronts ConceptFusionEncoder referenced uninitialized out_height/out_width; retained failure and reran after the reviewable output-size compatibility patch",
                "log": "/runs/rayfronts-official-baselines/logs/conceptfusion_Downtown.failed_missing_output_size.log",
            },
            {
                "scene": "AbandonedCable",
                "stage": "official ConceptFusion resource-control launch",
                "reason": "10-thread CPU cap made the official SAM/ConceptFusion path impractically slow; interrupted before prediction export, retained log, and reran unchanged with 20 threads",
                "log": "/runs/rayfronts-official-baselines/logs/conceptfusion_AbandonedCable.failed_cpu_cap10_interrupted.log",
            }
        ],
    }
    rayfronts_root = Path("/data/external/RayFronts")
    audit = {
        "rayfronts_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=rayfronts_root, text=True
        ).strip(),
        "trident_submodule_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=rayfronts_root / "rayfronts/image_encoders/trident/external",
            text=True,
        ).strip(),
        "official_weights": {
            "naclip_vit_l_14_336": artifact(
                Path("/checkpoints/RayFronts/NACLIP/ViT-L-14-336px.pt")
            ),
            "trident_clip_vit_l_14": artifact(
                Path("/checkpoints/RayFronts/CLIP/ViT-L-14.pt")
            ),
            "trident_dino_vit_b_16": artifact(
                Path("/checkpoints/RayFronts/DINO/dino_vitbase16_pretrain.pth")
            ),
            "sam_vit_l": artifact(
                Path("/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth")
            ),
            "conceptfusion_clip_vit_l_14_laion2b": artifact(
                Path("/checkpoints/RayFronts/HF/hub/models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K/blobs/5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b")
            ),
        },
        "run_roots": {
            "naclip_3d": str(NACLIP),
            **{key: str(value) for key, value in OPTIONAL_OFFICIAL.items()},
        },
        "large_maps_and_logs": "retained under /runs; not committed",
    }
    plot_metrics(rows, output)
    plot_scene_miou(rows, output)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "audit").mkdir(parents=True, exist_ok=True)
    (output / "audit/official_baseline_manifest.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    delta = aggregate["paired_delta_v17_minus_rayfronts"]
    v17 = aggregate["methods"]["v17_gmmap"]
    rf = aggregate["methods"]["rayfronts"]
    lines = [
        "# Frozen v17 outdoor view-consistency validation",
        "",
        "Downtown alone selected the two view-normalization powers; all three other scenes were then evaluated unchanged.",
        "TartanGround is static and semantic-only, so no instance result is fabricated.",
        "",
        "| metric | v17 GMMap | local official RayFronts | paired delta [95% scene-bootstrap CI] |",
        "|---|---:|---:|---:|",
    ]
    for metric, label in (("miou", "mIoU"), ("fmiou", "frequency-weighted mIoU"), ("accuracy", "accuracy")):
        ci = delta[metric]["scene_bootstrap_95_ci"]
        lines.append(f"| {label} | {v17[metric]['mean']:.4f} | {rf[metric]['mean']:.4f} | {delta[metric]['mean']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines += [
        "",
        "## Local official-code macro results",
        "",
        "| method | mIoU | frequency-weighted mIoU | accuracy |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "rayfronts": "RayFronts",
        "naclip_3d": "NACLIP-3D",
        "trident_3d": "Trident-3D",
        "conceptfusion": "ConceptFusion",
        "v16_gmmap": "GMMap v16",
        "v17_gmmap": "GMMap v17",
    }
    for method in methods:
        summary = aggregate["methods"][method]
        lines.append(
            f"| {labels[method]} | {summary['miou']['mean']:.4f} | "
            f"{summary['fmiou']['mean']:.4f} | {summary['accuracy']['mean']:.4f} |"
        )
    lines += [
        "",
        "The local NACLIP-3D, Trident-3D, ConceptFusion and RayFronts rows are executions of their pinned official code when all four scene files are present; incomplete methods are omitted rather than averaged over fewer scenes. Paper-table values remain separately marked reference-only.",
        "Official OVI-MAP has no published TartanGround/outdoor adapter, so the report does not invent an official OVI number. The frozen frontend does use OVO learned region-level SigLIP evidence, which is explicitly a different method.",
        "",
        "Visualizations under `scenes/` use the correct TartanGround x-z ground plane and include occupied/free native ellipsoids plus active semantic local-mode ellipsoids.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
