#!/usr/bin/env python3
"""Generate the frozen five-scene seed-0 conflict-detail diagnostic.

This deliberately treats missing runs as failures.  It is a development-set
diagnostic, not the formal three-seed Replica result required by the protocol.
"""

from __future__ import annotations

import argparse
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

from gmmapro.backends.gmmap_instance import GMMapInstanceBackend  # noqa: E402
from gmmapro.evaluation.aggregate import (  # noqa: E402
    aggregate_scene_metrics,
    paired_scene_comparison,
)
from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    surface_labels,
    surface_positions,
)


SCENES = ("office0", "room0", "office2", "office1", "room1")
METRICS = (
    "instance_miou",
    "instance_ap25",
    "instance_ap50",
    "instance_ap75",
    "semantic_miou",
    "semantic_macc",
    "semantic_instance_ap25",
    "semantic_instance_ap50",
    "semantic_instance_ap_all",
)


def read(path: Path | str):
    with Path(path).open() as source:
        return json.load(source)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_manifest(five_root: Path, office0_root: Path):
    files = (
        "config.resolved.yaml",
        "launcher.resolved.json",
        "scene_metrics.json",
        "performance.json",
        "association_audit.json",
        "timing_per_frame.csv",
        "memory_per_frame.csv",
        "serialized_map/map.gmmap",
        "serialized_map/object_table.npz",
    )
    manifest = {}
    for scene in SCENES:
        root = run_root(scene, five_root, office0_root)
        manifest[scene] = {
            "run_root": str(root),
            "raw_predictions": str(root / "predictions"),
            "postprocessed": str(root / "postprocessed"),
            "compact_semantics": str(root / "compact_semantics"),
            "files": {
                name: {"path": str(root / name), "sha256": sha256(root / name)}
                for name in files
            },
        }
    return manifest


def save(figure, output: Path, stem: str):
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def run_root(scene: str, five_root: Path, office0_root: Path) -> Path:
    if scene == "office0":
        return office0_root
    return five_root / scene / "gmmap_struct_union" / scene / "seed-0"


def record_from_run(scene: str, path: Path):
    metrics_path = path / "scene_metrics.json"
    if not metrics_path.is_file():
        return {
            "scene": scene,
            "seed": 0,
            "status": "failed" if (path / "failure.json").is_file() else "missing",
            "failure": read(path / "failure.json")
            if (path / "failure.json").is_file()
            else {"stage": "evaluation", "reason": "scene_metrics.json absent"},
        }
    data = read(metrics_path)
    return {
        "scene": scene,
        "seed": 0,
        "status": "success",
        "metrics": {name: data["metrics"][name] for name in METRICS},
    }


def historical_records(condition: str):
    rows = read(ROOT / "reports/latest/metrics_per_scene.json")
    return [
        {
            "scene": row["scene"],
            "seed": int(row["seed"]),
            "status": "success",
            "metrics": {name: row[name] for name in METRICS},
        }
        for row in rows
        if row["condition"] == condition and row["scene"] in SCENES
    ]


def aggregate(records):
    return aggregate_scene_metrics(
        records,
        expected_scenes=SCENES,
        expected_seeds=(0,),
        bootstrap_samples=10000,
        bootstrap_seed=20260804,
    )


def metric_table(output: Path, summaries):
    labels = ("OVI", "previous GMMap", "confirmed-detail GMMap")
    keys = ("ovi", "previous", "candidate")
    figure, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    shown = (
        ("instance_miou", "instance mIoU"),
        ("instance_ap25", "AP25*"),
        ("instance_ap50", "AP50*"),
        ("instance_ap75", "AP75*"),
        ("semantic_miou", "semantic mIoU"),
        ("semantic_macc", "semantic mAcc"),
        ("semantic_instance_ap50", "semantic-instance AP50"),
        ("semantic_instance_ap_all", "semantic-instance APall"),
    )
    x = np.arange(len(SCENES))
    width = .25
    colors = ("#8C8C8C", "#4C78A8", "#2CA02C")
    for axis, (metric, title) in zip(axes.flat, shown):
        for index, (key, label, color) in enumerate(zip(keys, labels, colors)):
            values = [
                summaries[key]["per_scene"][scene]["metrics"].get(metric, {}).get(
                    "mean", np.nan
                )
                for scene in SCENES
            ]
            axis.bar(x + (index - 1) * width, values, width, label=label, color=color)
        axis.set_xticks(x, SCENES, rotation=28, ha="right", fontsize=8)
        axis.set_title(title)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.18)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        "Frozen five-scene seed-0 diagnostic — identical RGB-D, masks, poses, VLM and evaluator",
        weight="bold",
    )
    save(figure, output, "09_five_scene_metrics")


def delta_heatmap(output: Path, paired):
    metric_names = (
        "instance_miou",
        "instance_ap25",
        "instance_ap50",
        "instance_ap75",
        "semantic_miou",
        "semantic_macc",
    )
    values = np.asarray(
        [
            [
                paired[name]["candidate_minus_baseline"]["per_scene"].get(scene, np.nan)
                for name in metric_names
            ]
            for scene in SCENES
        ]
    )
    limit = max(.01, float(np.nanmax(np.abs(values))))
    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    image = axis.imshow(values, cmap="RdYlGn", vmin=-limit, vmax=limit, aspect="auto")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, f"{values[row, column]:+.3f}", ha="center", va="center")
    axis.set_xticks(np.arange(len(metric_names)), metric_names, rotation=22, ha="right")
    axis.set_yticks(np.arange(len(SCENES)), SCENES)
    axis.set_title("Confirmed-detail GMMap − OVI (positive is better)", weight="bold")
    figure.colorbar(image, ax=axis, label="absolute metric delta")
    save(figure, output, "10_five_scene_delta_to_ovi")


def diagnostics_and_resources(output: Path, five_root: Path, office0_root: Path):
    diagnostics = []
    resources = []
    for scene in SCENES:
        root = run_root(scene, five_root, office0_root)
        scene_data = read(root / "scene_metrics.json")
        performance = read(root / "performance.json")
        split = scene_data["instance_partition_diagnostics"]["fragmentation_merge"]
        diagnostics.append(
            (
                split["foreground_unlabeled_fraction"],
                split["fragmentation_error"],
                split["merge_error"],
            )
        )
        serialized = performance["serialization"]
        resources.append(
            (
                serialized["total_serialized"] / 2**20,
                serialized["common_surface_tsdf_control"]["total_serialized"] / 2**20,
                performance["end_to_end_fps"],
                performance["latency_p50_s"],
                performance["latency_p95_s"],
                performance["peak_rss_bytes"] / 2**30,
                performance["peak_vram_bytes"] / 2**30,
                performance["vlm_queries"],
                performance["map_statistics"]["occupied_components"],
                performance["map_statistics"]["free_components"],
                performance["map_statistics"]["common_surface_tsdf_observed_tsdf_voxels"],
                performance["map_statistics"]["raycast_bbox_pixels"],
            )
        )
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(SCENES))
    width = .25
    for index, label in enumerate(("unlabeled", "fragmentation", "merge")):
        axes[0].bar(x + (index - 1) * width, [v[index] for v in diagnostics], width, label=label)
    axes[0].set_xticks(x, SCENES, rotation=25, ha="right")
    axes[0].set_ylabel("vertex fraction")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.2)
    axes[0].set_title("Partition failure decomposition")
    axes[1].bar(x - .18, [v[0] for v in resources], .36, label="GMMap + object table")
    axes[1].bar(x + .18, [v[1] for v in resources], .36, label="TSDF common-surface control")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, SCENES, rotation=25, ha="right")
    axes[1].set_ylabel("serialized MiB (log scale)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=.2)
    axes[1].set_title("Representation bytes vs retained evaluation surface")
    figure.suptitle("Where accuracy is lost, and what is actually compressed", weight="bold")
    save(figure, output, "11_five_scene_errors_and_bytes")
    return diagnostics, resources


def label_colors(labels):
    labels = np.asarray(labels, dtype=np.uint64)
    hashed = (labels * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), axis=-1)
    rgb = rgb.astype(np.float64) / 255.0
    rgb[labels == 0] = .78
    return rgb


def qualitative_grid(output: Path, five_root: Path, office0_root: Path):
    figure, axes = plt.subplots(3, len(SCENES), figsize=(21, 11))
    for column, scene in enumerate(SCENES):
        root = run_root(scene, five_root, office0_root)
        instance = PlyData.read(root / "postprocessed/instance_map_gt.ply")
        semantic_path = root / "compact_semantics/semantic_map_gt_compact_winner.ply"
        if not semantic_path.is_file():
            semantic_path = root / "postprocessed/semantic_map_gt.ply"
        semantic = PlyData.read(semantic_path)
        points = surface_positions(instance)
        center = points.mean(axis=0)
        centered = points - center
        _, _, vh = np.linalg.svd(centered[::40], full_matrices=False)
        basis = vh[:2].T
        projected = centered @ basis
        sample = np.arange(0, len(points), 35)
        limits = (
            np.percentile(projected[:, 0], (.5, 99.5)),
            np.percentile(projected[:, 1], (.5, 99.5)),
        )
        axes[0, column].scatter(
            projected[sample, 0], projected[sample, 1], s=.35,
            c=label_colors(surface_labels(instance)[sample]), rasterized=True,
        )
        axes[1, column].scatter(
            projected[sample, 0], projected[sample, 1], s=.35,
            c=label_colors(surface_labels(semantic)[sample]), rasterized=True,
        )
        axes[2, column].scatter(
            projected[sample, 0], projected[sample, 1], s=.03, c="0.9", rasterized=True
        )
        backend = GMMapInstanceBackend.from_saved_native_map(
            str(root / "serialized_map/map.gmmap")
        )
        raw = backend._map.query_components(
            np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), True
        )
        components = [backend._component_from_native(item) for item in raw]
        if len(components) > 900:
            take = np.linspace(0, len(components) - 1, 900, dtype=np.int64)
            components = [components[index] for index in take]
        for component in components:
            xy = (component.mean_xyz - center) @ basis
            covariance = basis.T @ component.covariance_xyz @ basis
            values, vectors = np.linalg.eigh(covariance)
            if np.any(values <= 0):
                continue
            order = np.argsort(values)[::-1]
            values, vectors = values[order], vectors[:, order]
            angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
            evidence = backend._component_evidence(component)
            label = min(evidence, key=lambda key: (-evidence[key], key)) if evidence else 0
            axes[2, column].add_patch(
                Ellipse(
                    xy, 4 * np.sqrt(values[0]), 4 * np.sqrt(values[1]), angle=angle,
                    fill=False, linewidth=.2, alpha=.45, color=label_colors([label])[0],
                )
            )
        for row in range(3):
            axes[row, column].set_xlim(*limits[0])
            axes[row, column].set_ylim(*limits[1])
            axes[row, column].set_aspect("equal")
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        axes[0, column].set_title(scene, weight="bold")
    axes[0, 0].set_ylabel("decoded\ninstances", weight="bold")
    axes[1, 0].set_ylabel("compact GMM\nsemantics", weight="bold")
    axes[2, 0].set_ylabel("occupied\nellipsoids (2σ)", weight="bold")
    figure.suptitle("Five-scene correspondence: surface labels and adaptive GMM support", weight="bold")
    save(figure, output, "12_five_scene_instance_semantic_ellipsoids")


def write_markdown(output: Path, summaries, paired, diagnostics, resources):
    candidate = summaries["candidate"]
    lines = [
        "# Five-scene confirmed-detail diagnostic",
        "",
        "This is the frozen five-scene **seed-0 development diagnostic**. It uses the same RGB-D, poses, cached CropFormer masks, view selection, SigLIP and official evaluator as OVI. It is not the formal three-seed result.",
        "",
        "| scene | inst mIoU | AP25* | AP50* | AP75* | sem mIoU | sem mAcc | unlabeled | fragment | merge | map MiB | FPS | P95 s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, scene in enumerate(SCENES):
        metrics = candidate["per_scene"][scene]["metrics"]
        value = lambda name: metrics[name]["mean"]
        diag = diagnostics[index]
        resource = resources[index]
        lines.append(
            f"| {scene} | {value('instance_miou'):.3f} | {value('instance_ap25'):.3f} | {value('instance_ap50'):.3f} | {value('instance_ap75'):.3f} | {value('semantic_miou'):.3f} | {value('semantic_macc'):.3f} | {diag[0]:.3f} | {diag[1]:.3f} | {diag[2]:.3f} | {resource[0]:.2f} | {resource[2]:.3f} | {resource[4]:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Resource audit",
            "",
            "| scene | occupied/free G | P50/P95 s | peak RSS/VRAM GiB | VLM queries | TSDF observed voxels (surface control) | raycast bbox pixels |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, scene in enumerate(SCENES):
        resource = resources[index]
        lines.append(
            f"| {scene} | {resource[8]:.0f}/{resource[9]:.0f} | {resource[3]:.2f}/{resource[4]:.2f} | {resource[5]:.2f}/{resource[6]:.2f} | {resource[7]:.0f} | {resource[10]:.0f} | {resource[11]:.0f} |"
        )
    lines.extend(["", "## Scene-macro summary", ""])
    for metric in METRICS:
        value = candidate["aggregate"].get(metric)
        if value is None:
            continue
        delta = paired[metric]["candidate_minus_baseline"]
        lines.append(
            f"- `{metric}`: {value['macro_mean']:.4f} ± {value['std_across_scenes']:.4f}, scene bootstrap 95% CI [{value['scene_bootstrap_95_ci'][0]:.4f}, {value['scene_bootstrap_95_ci'][1]:.4f}]; versus OVI {delta['mean']:+.4f}, paired CI [{delta['scene_bootstrap_95_ci'][0]:+.4f}, {delta['scene_bootstrap_95_ci'][1]:+.4f}]."
        )
    lines.extend(
        [
            "",
            "`AP*` marks the repository's controlled surface-overlap diagnostic. Formal OVI protocol claims still require seeds 0/1/2 on all fixed scenes. The TSDF byte column is retained only as a common-surface evaluation control and is excluded from the GMMap-backend compression ratio.",
        ]
    )
    (output / "FIVE_SCENE.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--five-root", default="/runs/gmmap-conflict-detail-confirmed-five-v1"
    )
    parser.add_argument(
        "--office0-root",
        default=(
            "/runs/gmmap-conflict-detail-confirmed-200-v1/"
            "gmmap_struct_union/office0/seed-0"
        ),
    )
    parser.add_argument(
        "--output", default=str(ROOT / "reports/latest/conflict_detail")
    )
    args = parser.parse_args()
    five_root = Path(args.five_root)
    office0_root = Path(args.office0_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    candidate_records = [
        record_from_run(scene, run_root(scene, five_root, office0_root)) for scene in SCENES
    ]
    summaries = {
        "ovi": aggregate(historical_records("ovi")),
        "previous": aggregate(historical_records("online_graph")),
        "candidate": aggregate(candidate_records),
    }
    if not summaries["candidate"]["complete"]:
        missing = summaries["candidate"]["failures"]
        raise RuntimeError(f"five-scene run is incomplete: {missing}")
    paired = {
        metric: paired_scene_comparison(
            summaries["candidate"], summaries["ovi"], metric,
            bootstrap_samples=10000, bootstrap_seed=20260804,
        )
        for metric in METRICS
    }
    metric_table(output, summaries)
    delta_heatmap(output, paired)
    diagnostics, resources = diagnostics_and_resources(output, five_root, office0_root)
    qualitative_grid(output, five_root, office0_root)
    write_markdown(output, summaries, paired, diagnostics, resources)
    payload = {
        "schema_version": 1,
        "scope": "five development scenes, seed 0 only",
        "not_formal_three_seed_result": True,
        "scenes": list(SCENES),
        "conditions": summaries,
        "paired_candidate_minus_ovi": paired,
        "diagnostics": {
            scene: {
                "unlabeled_fraction": diagnostics[index][0],
                "fragmentation_error": diagnostics[index][1],
                "merge_error": diagnostics[index][2],
            }
            for index, scene in enumerate(SCENES)
        },
        "resources": {
            scene: {
                "gmmap_object_serialized_mib": resources[index][0],
                "common_surface_tsdf_control_mib": resources[index][1],
                "fps": resources[index][2],
                "latency_p50_s": resources[index][3],
                "latency_p95_s": resources[index][4],
                "peak_rss_gib": resources[index][5],
                "peak_vram_gib": resources[index][6],
                "vlm_queries": resources[index][7],
                "occupied_gaussians": resources[index][8],
                "free_gaussians": resources[index][9],
                "common_surface_observed_tsdf_voxels": resources[index][10],
                "raycast_bbox_pixels": resources[index][11],
            }
            for index, scene in enumerate(SCENES)
        },
        "artifact_manifest": artifact_manifest(five_root, office0_root),
    }
    with (output / "five_scene_summary.json").open("w") as destination:
        json.dump(payload, destination, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
