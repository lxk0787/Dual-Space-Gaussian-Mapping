#!/usr/bin/env python3
"""Generate the bounded office0 v17-v19 development report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


RUNS = {
    "v17 state transfer": Path("/runs/indoor-split-state-transfer-v17-gate50-rerun3/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v18 root partition": Path("/runs/indoor-root-partition-v18-gate50-rerun4/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v19 split-reconnect": Path("/runs/indoor-split-reconnect-v19-gate50-rerun2/gmmap_ovi_instance_gmm/office0/seed-0"),
}

METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap50",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def save(figure, output: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def rows():
    result = []
    for name, run in RUNS.items():
        scene = read_json(run / "scene_metrics.json")
        performance = read_json(run / "performance.json")
        diagnostic = scene["instance_partition_diagnostics"]["fragmentation_merge"]
        timing = np.genfromtxt(
            run / "timing_per_frame.csv", delimiter=",", names=True,
            dtype=None, encoding="utf-8",
        )
        item = {
            "condition": name,
            "scene": "office0",
            "seed": 0,
            "frames": 50,
            "metrics": {key: float(scene["metrics"][key]) for key in METRICS},
            "diagnostics": {
                key: diagnostic[key] for key in (
                    "foreground_unlabeled_fraction", "fragmentation_error",
                    "merge_error", "fragment_excess_parts",
                    "merge_excess_targets", "num_pred_instances_geometric",
                )
            },
            "timing_mean_s": {
                key: float(np.mean(timing[key])) for key in (
                    "latency_s", "integration_s", "raycast_s", "vlm_s",
                )
            },
            "elapsed_s": float(performance["elapsed_s"]),
            "end_to_end_fps": float(performance["end_to_end_fps"]),
            "vlm_queries": int(performance["vlm_queries"]),
            "map_statistics": {
                key: value for key, value in performance["map_statistics"].items()
                if key.startswith("ovi_merge_auditor_")
            },
            "sources": {
                "scene_metrics": str(run / "scene_metrics.json"),
                "performance": str(run / "performance.json"),
                "resolved_config": str(run / "config.resolved.yaml"),
                "association_audit": str(run / "association_audit.json"),
            },
        }
        result.append(item)
    return result


def plot_metrics(values, output: Path) -> None:
    names = [item["condition"].split()[0] for item in values]
    keys = ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou")
    labels = ("instance mIoU", "AP25", "AP50", "semantic mIoU")
    x = np.arange(len(keys)); width = .24
    figure, axis = plt.subplots(figsize=(11, 4.8))
    for index, (name, item) in enumerate(zip(names, values)):
        axis.bar(x + (index - 1) * width,
                 [item["metrics"][key] for key in keys], width, label=name)
    axis.set_xticks(x, labels); axis.set_ylim(0, .75)
    axis.set_ylabel("score"); axis.grid(axis="y", alpha=.2); axis.legend()
    axis.set_title("office0 · 50 selected frames · frozen inputs and evaluator")
    save(figure, output, "01_primary_metrics")


def plot_diagnostics(values, output: Path) -> None:
    names = [item["condition"].split()[0] for item in values]
    keys = ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error")
    labels = ("unlabeled", "fragment", "merge")
    x = np.arange(len(keys)); width = .24
    figure, axis = plt.subplots(figsize=(9, 4.6))
    for index, (name, item) in enumerate(zip(names, values)):
        axis.bar(x + (index - 1) * width,
                 [item["diagnostics"][key] for key in keys], width, label=name)
    axis.set_xticks(x, labels); axis.set_ylabel("error fraction (lower is better)")
    axis.grid(axis="y", alpha=.2); axis.legend(); axis.set_title("Partition errors")
    save(figure, output, "02_partition_errors")


def plot_timing(values, output: Path) -> None:
    names = [item["condition"].split()[0] for item in values]
    keys = ("integration_s", "raycast_s", "vlm_s")
    bottom = np.zeros(len(values)); figure, axis = plt.subplots(figsize=(8.5, 4.7))
    for key in keys:
        current = np.asarray([item["timing_mean_s"][key] for item in values])
        axis.bar(names, current, bottom=bottom, label=key.replace("_s", ""))
        bottom += current
    residual = np.asarray([item["timing_mean_s"]["latency_s"] for item in values]) - bottom
    axis.bar(names, residual, bottom=bottom, label="other")
    axis.set_ylabel("seconds / selected frame"); axis.grid(axis="y", alpha=.2)
    axis.legend(ncol=4); axis.set_title("Measured online latency breakdown")
    save(figure, output, "03_timing_breakdown")


def ply_labels(path: Path):
    vertex = PlyData.read(str(path), mmap=True)["vertex"].data
    return (
        np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32),
        np.asarray(vertex["label"], np.int64),
    )


def color_labels(labels):
    values = np.asarray(labels, np.uint64)
    packed = (values * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    return np.column_stack(((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)).astype(np.uint8)


def plot_qualitative(output: Path) -> None:
    paths = [
        Path("/data/ovi_cache/gt/replica/office0/gt_instance_mesh.ply"),
        RUNS["v18 root partition"] / "postprocessed/instance_map_gt.ply",
        RUNS["v19 split-reconnect"] / "postprocessed/instance_map_gt.ply",
    ]
    titles = ("GT instance", "v18 root partition", "v19 split-and-reconnect")
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for axis, path, title in zip(axes, paths, titles):
        xyz, labels = ply_labels(path); keep = slice(None, None, max(1, len(xyz)//140000))
        axis.scatter(xyz[keep, 0], xyz[keep, 2], c=color_labels(labels[keep]) / 255.,
                     s=.16, rasterized=True)
        axis.set_title(title); axis.set_aspect("equal"); axis.grid(alpha=.12)
        axis.set_xlabel("world x [m]")
    axes[0].set_ylabel("world z [m]")
    save(figure, output, "04_instance_topdown")


def covariance(upper):
    u = np.asarray(upper, np.float64)
    return np.asarray(((u[0], u[1], u[2]), (u[1], u[3], u[4]), (u[2], u[4], u[5])))


def ellipse(axis, mean, cov, color, alpha=.38, linewidth=.4):
    planar = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.); vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]),
                           4*np.sqrt(values[1]), angle=angle, fill=False,
                           edgecolor=color, alpha=alpha, linewidth=linewidth))


def plot_ellipsoid_rows(output: Path):
    run = RUNS["v19 split-reconnect"]
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"), config=AssociationConfig()
    )
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    with np.load(run / "serialized_map/lineage_gmm_observation_state.npz") as state:
        keys = np.asarray(state["lineage_gmm_model_cell_keys"], np.int64)
        sums = np.asarray(state["lineage_gmm_model_cell_sums"], np.float64)
        counts = np.asarray(state["lineage_gmm_model_cell_counts"], np.float64)
    audit = read_json(run / "association_audit.json")[-1]
    active = sorted({value for pair in audit.get("pairs", []) if pair.get("active") for value in pair["lineages"]})
    selected = np.isin(keys[:, 0], active)
    centers = sums[selected] / np.maximum(counts[selected, None], 1.)
    lineages = keys[selected, 0]
    figure, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .22)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .58, .5)
    if len(centers):
        axes[2].scatter(centers[:, 0], centers[:, 2], c=color_labels(lineages)/255.,
                        s=5, alpha=.65, rasterized=True)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids · 2σ")
    axes[1].set_title("Row 2 — online instance GMM ellipsoids · object-ID color · 2σ")
    axes[2].set_title("Row 3 — active reversible lineage-part cells used by split/reconnect")
    for axis in axes:
        axis.relim(); axis.autoscale_view(); axis.set_aspect("equal"); axis.grid(alpha=.15)
        axis.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    save(figure, output, "05_native_instance_and_lineage_parts")
    return {"occupied": len(occupied), "free": len(free),
            "instance_components": int(model.component_count),
            "active_lineage_cells": int(len(centers))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports/latest/indoor_split_reconnect_v19"))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    values = rows()
    (args.output / "scene_wise.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    baseline, selected = values[1], values[2]
    aggregate = {
        "protocol": "Replica office0, seed 0, selected frames 0:500:10, common surface; development only",
        "selected": selected["condition"],
        "delta_v19_minus_v18": {
            key: selected["metrics"][key] - baseline["metrics"][key] for key in METRICS
        },
        "diagnostic_delta_v19_minus_v18": {
            key: selected["diagnostics"][key] - baseline["diagnostics"][key]
            for key in selected["diagnostics"]
            if isinstance(selected["diagnostics"][key], (int, float))
        },
        "failures": [
            {"stage": "preflight", "reason": "first v18 launch used a full-200 cache manifest for a 50-frame request"},
            {"stage": "gpu preflight", "reason": "two launches stopped because selected shared GPUs became busy"},
        ],
    }
    (args.output / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    plot_metrics(values, args.output); plot_diagnostics(values, args.output)
    plot_timing(values, args.output); plot_qualitative(args.output)
    ellipsoids = plot_ellipsoid_rows(args.output)
    manifest = {
        "schema_version": 1, "runs": {key: str(value) for key, value in RUNS.items()},
        "source_sha256": {
            key: digest(value / "scene_metrics.json") for key, value in RUNS.items()
        }, "ellipsoids": ellipsoids,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    readme = f"""# Indoor split-and-reconnect v19\n\nThis is a bounded **office0 development** report: Replica seed 0, 50 selected frames (`0:500:10`), frozen RGB-D/pose/CropFormer/depth/SigLIP/evaluator and common evaluation surface. It is not a final Replica aggregate.\n\n## Result\n\nv19 changes only reversible identity resolution: historical cannot-links follow current OVI roots, compatible lineages share one child, and a detached local part reconnects to one unambiguous existing occupied-surface coreset before a new object is born. Free Gaussians never carry identity/semantics and language remains object-level.\n\nCompared with v18, AP25 improves from `{baseline['metrics']['instance_ap25']:.4f}` to `{selected['metrics']['instance_ap25']:.4f}`, AP50 from `{baseline['metrics']['instance_ap50']:.4f}` to `{selected['metrics']['instance_ap50']:.4f}`, semantic mIoU from `{baseline['metrics']['semantic_miou']:.5f}` to `{selected['metrics']['semantic_miou']:.5f}`, and fragment/merge excess counts fall from `{baseline['diagnostics']['fragment_excess_parts']}/{baseline['diagnostics']['merge_excess_targets']}` to `{selected['diagnostics']['fragment_excess_parts']}/{selected['diagnostics']['merge_excess_targets']}`. Instance mIoU changes from `{baseline['metrics']['instance_miou']:.5f}` to `{selected['metrics']['instance_miou']:.5f}`; AP75 drops and is not presented as an improvement. v19 recorded `{selected['map_statistics'].get('ovi_merge_auditor_reconnect_activations', 0)}` reconnect activations and `{selected['map_statistics'].get('ovi_merge_auditor_reconnect_overrides', 0)}` per-frame reconnect overrides.\n\n## Figures\n\n- `01_primary_metrics`: controlled metric comparison.\n- `02_partition_errors`: unlabeled, fragmentation, and merge error.\n- `03_timing_breakdown`: measured per-frame time.\n- `04_instance_topdown`: GT, v18 and v19 on the identical evaluation surface.\n- `05_native_instance_and_lineage_parts`: requested occupied/free native ellipsoid row, online instance-GMM ellipsoid row, and active reversible lineage-part row.\n\nRaw runs remain under `/runs`; only compact report artifacts are versioned.\n"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
