#!/usr/bin/env python3
"""Compare RayFronts-12 with and without structural/background classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02", "scene0518_00",
)
METHODS = {
    "rayfronts_naradio": "RayFronts/NARADIO",
    "ovi_tsdf_rayfronts_adapted": "OVI → RayFronts eval",
    "gmmap_ovi_instance_gmm_rayfronts_adapted": "GMMap-v7 → RayFronts eval",
}
METRICS = ("semantic_miou", "semantic_fmiou", "semantic_accuracy")


def bootstrap(values, seed, samples=10000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def aggregate_scene_values(per_scene, seed):
    result = {}
    for metric_index, metric in enumerate(METRICS):
        values = [per_scene[scene][metric] for scene in SCENES]
        result[metric] = {
            "macro_mean": float(np.mean(values)),
            "std_across_scenes": float(np.std(values, ddof=1)),
            "scene_bootstrap_95_ci": bootstrap(values, seed + metric_index),
            "num_scenes": len(values),
        }
    return result


def load_without_structure(path):
    payload = json.loads(path.read_text(encoding="utf-8"))["rayfronts12"]
    output = {}
    for method in METHODS:
        per_scene = {}
        for scene in SCENES:
            metrics = payload[method]["per_scene"][scene]["metrics"]
            per_scene[scene] = {metric: metrics[metric]["mean"] for metric in METRICS}
        output[method] = {
            "per_scene": per_scene,
            "aggregate": aggregate_scene_values(per_scene, 20260825),
            "successful_cells": payload[method]["successful_cells"],
        }
    return output


def load_with_structure(roots):
    records = {}
    failures = []
    for root in roots:
        for path in root.rglob("scene_metrics.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            method = record.get("method", "")
            if method == "rayfronts_naradio_with_structure":
                method = "rayfronts_naradio"
            if method not in METHODS:
                continue
            key = (method, record["scene"], int(record["seed"]))
            if key in records:
                raise RuntimeError("duplicate with-structure cell: {}".format(key))
            records[key] = record
            if record.get("status") != "success":
                failures.append(record)
    expected = {
        (method, scene, seed)
        for method in METHODS for scene in SCENES for seed in (0, 1, 2)
    }
    missing = sorted(expected - set(records))
    if missing or failures:
        raise RuntimeError(
            "with-structure matrix incomplete: missing={}, failures={}".format(
                missing, len(failures)
            )
        )
    output = {}
    for method_index, method in enumerate(METHODS):
        per_scene = {}
        for scene in SCENES:
            seeds = [records[(method, scene, seed)] for seed in (0, 1, 2)]
            per_scene[scene] = {
                metric: float(np.mean([item["metrics"][metric] for item in seeds]))
                for metric in METRICS
            }
        output[method] = {
            "per_scene": per_scene,
            "aggregate": aggregate_scene_values(per_scene, 20260900 + method_index * 10),
            "successful_cells": 36,
        }
    return output


def render(payload, output):
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    methods = list(METHODS)
    x = np.arange(len(methods))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for axis, metric in zip(axes, METRICS):
        without = [payload["conditions"]["without_structure"][m]["aggregate"][metric]["macro_mean"] for m in methods]
        with_structure = [payload["conditions"]["with_structure"][m]["aggregate"][metric]["macro_mean"] for m in methods]
        axis.bar(x - width / 2, without, width, label="without structure")
        axis.bar(x + width / 2, with_structure, width, label="with structure")
        axis.set_title(metric.replace("semantic_", ""))
        axis.set_xticks(x, [METHODS[m] for m in methods], rotation=18, ha="right")
        axis.set_ylim(0, max(without + with_structure) * 1.2)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.suptitle("ScanNet RayFronts-12 · identical maps, two official class sets")
    for suffix in ("png", "pdf"):
        fig.savefig(figures / ("01_class_set_metrics." + suffix), dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    for axis, method in zip(axes, methods):
        without = payload["conditions"]["without_structure"][method]["per_scene"]
        with_structure = payload["conditions"]["with_structure"][method]["per_scene"]
        delta = [with_structure[s]["semantic_miou"] - without[s]["semantic_miou"] for s in SCENES]
        axis.bar(np.arange(len(SCENES)), delta)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_ylabel("with − without")
        axis.set_title(METHODS[method])
        axis.grid(axis="y", alpha=0.25)
    axes[-1].set_xticks(np.arange(len(SCENES)), SCENES, rotation=35, ha="right")
    fig.suptitle("Per-scene semantic mIoU effect of structural classes")
    for suffix in ("png", "pdf"):
        fig.savefig(figures / ("02_scene_miou_class_set_delta." + suffix), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-aggregate", type=Path, required=True)
    parser.add_argument("--with-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    without = load_without_structure(args.without_aggregate)
    with_structure = load_with_structure(args.with_root)
    payload = {
        "schema_version": 1,
        "provenance": {
            "without_structure_aggregate": str(args.without_aggregate.resolve()),
            "with_structure_run_roots": [str(path.resolve()) for path in args.with_root],
        },
        "protocol": {
            "dataset": "ScanNet RayFronts-12",
            "scenes": list(SCENES),
            "seeds": [0, 1, 2],
            "frame_skip": 10,
            "effective_step": 11,
            "voxel_m": 0.05,
            "knn_k": 5,
            "without_structure_ignored": [
                "otherprop", "otherstructure", "otherfurniture",
                "wall", "floor", "ceiling", "door", "window", "background",
            ],
            "with_structure_ignored": [
                "otherprop", "otherstructure", "otherfurniture",
            ],
            "class_set_note": (
                "RayFronts calls this the background-inclusive condition. It adds "
                "wall/floor/ceiling/door/window; the evaluator's reserved unlabeled "
                "index 0 is never scored as a semantic class."
            ),
        },
        "conditions": {
            "without_structure": without,
            "with_structure": with_structure,
        },
    }
    for method in METHODS:
        payload["conditions"]["with_structure"][method]["delta_from_without"] = {
            metric: (
                with_structure[method]["aggregate"][metric]["macro_mean"]
                - without[method]["aggregate"][metric]["macro_mean"]
            )
            for metric in METRICS
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "aggregate.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    scene_wise = {
        condition: {
            method: values["per_scene"]
            for method, values in methods.items()
        }
        for condition, methods in payload["conditions"].items()
    }
    (args.output / "scene_wise.json").write_text(
        json.dumps(scene_wise, indent=2, sort_keys=True), encoding="utf-8"
    )
    render(payload, args.output)
    lines = [
        "# ScanNet RayFronts-12 class-set comparison", "",
        "All rows reuse identical frozen maps and only redo class decoding and the exact RayFronts evaluator.", "",
        "RayFronts' `with background` setting adds wall/floor/ceiling/door/window. The reserved unlabeled index 0 is not scored as a semantic class.", "",
        "| condition | method | semantic mIoU | f-mIoU | accuracy |", "|---|---|---:|---:|---:|",
    ]
    for condition in ("without_structure", "with_structure"):
        for method in METHODS:
            metrics = payload["conditions"][condition][method]["aggregate"]
            lines.append("| {} | {} | {:.4f} | {:.4f} | {:.4f} |".format(
                condition, METHODS[method],
                metrics["semantic_miou"]["macro_mean"],
                metrics["semantic_fmiou"]["macro_mean"],
                metrics["semantic_accuracy"]["macro_mean"],
            ))
    lines += [
        "", "Every method/condition contains 12 scenes × 3 seeds; failures are fail-closed.",
        "", "## mIoU uncertainty and class-set effect", "",
        "| method | without structure (95% scene CI) | with structure (95% scene CI) | delta |",
        "|---|---:|---:|---:|",
    ]
    for method in METHODS:
        without = payload["conditions"]["without_structure"][method]["aggregate"]["semantic_miou"]
        with_structure = payload["conditions"]["with_structure"][method]["aggregate"]["semantic_miou"]
        delta = payload["conditions"]["with_structure"][method]["delta_from_without"]["semantic_miou"]
        lines.append(
            "| {} | {:.4f} [{:.4f}, {:.4f}] | {:.4f} [{:.4f}, {:.4f}] | {:+.4f} |".format(
                METHODS[method], without["macro_mean"], *without["scene_bootstrap_95_ci"],
                with_structure["macro_mean"], *with_structure["scene_bootstrap_95_ci"], delta,
            )
        )
    lines += [
        "", "## Scene-wise semantic mIoU", "",
        "Each cell is `without structure / with structure` after averaging seeds 0/1/2.", "",
        "| scene | RayFronts/NARADIO | OVI → RayFronts eval | GMMap-v7 → RayFronts eval |",
        "|---|---:|---:|---:|",
    ]
    for scene in SCENES:
        cells = []
        for method in METHODS:
            without = payload["conditions"]["without_structure"][method]["per_scene"][scene]["semantic_miou"]
            with_structure = payload["conditions"]["with_structure"][method]["per_scene"][scene]["semantic_miou"]
            cells.append("{:.4f} / {:.4f}".format(without, with_structure))
        lines.append("| {} | {} | {} | {} |".format(scene, *cells))
    (args.output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
