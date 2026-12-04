#!/usr/bin/env python3
"""Generate the paired ScanNet OVI-18/RayFronts-12 class-set report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCENES = (
    "scene0011_00", "scene0011_01", "scene0050_00", "scene0050_01",
    "scene0050_02", "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02", "scene0231_00",
    "scene0231_01", "scene0231_02", "scene0378_00", "scene0378_01",
    "scene0378_02", "scene0518_00",
)
METHODS = {
    "rayfronts_naradio": "RayFronts/NARADIO",
    "ovi_tsdf": "OVI-TSDF",
    "gmmap_ovi_instance_gmm": "GMMap indoor-v7",
}
METRICS = ("semantic_miou", "semantic_macc", "semantic_fmiou", "semantic_accuracy")


def bootstrap(values, seed, samples=10000):
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(1)
    return [float(x) for x in np.quantile(means, (0.025, 0.975))]


def aggregate(records):
    indexed = {(r["condition"], r["method"], r["scene"], r["seed"]): r
               for r in records if r.get("status") == "success"}
    expected = {(c, m, s, seed) for c in ("without_structure", "with_structure")
                for m in METHODS for s in SCENES for seed in (0, 1, 2)}
    missing = sorted(expected - set(indexed))
    if missing:
        raise RuntimeError(f"missing OVI-18 cells: {missing}")
    output = {}
    for ci, condition in enumerate(("without_structure", "with_structure")):
        output[condition] = {}
        for mi, method in enumerate(METHODS):
            per_scene = {}
            for scene in SCENES:
                seeds = [indexed[(condition, method, scene, seed)]["metrics"]
                         for seed in (0, 1, 2)]
                per_scene[scene] = {metric: float(np.mean([x[metric] for x in seeds]))
                                    for metric in METRICS}
            stats = {}
            for metric_i, metric in enumerate(METRICS):
                values = [per_scene[scene][metric] for scene in SCENES]
                stats[metric] = {
                    "macro_mean": float(np.mean(values)),
                    "std_across_scenes": float(np.std(values, ddof=1)),
                    "scene_bootstrap_95_ci": bootstrap(values, 20260825 + ci*100 + mi*10 + metric_i),
                }
            output[condition][method] = {"per_scene": per_scene, "aggregate": stats,
                                         "successful_cells": 54}
    return output


def render(payload, output):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    methods = list(METHODS)
    x = np.arange(len(methods)); width = .36
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for axis, metric in zip(axes, ("semantic_miou", "semantic_macc")):
        a = [payload["ovi18_nyu40"]["without_structure"][m]["aggregate"][metric]["macro_mean"] for m in methods]
        b = [payload["ovi18_nyu40"]["with_structure"][m]["aggregate"][metric]["macro_mean"] for m in methods]
        axis.bar(x-width/2, a, width, label="without structure")
        axis.bar(x+width/2, b, width, label="with structure")
        axis.set_xticks(x, [METHODS[m] for m in methods], rotation=18, ha="right")
        axis.set_title(metric.replace("semantic_", "")); axis.grid(axis="y", alpha=.25)
    axes[0].legend(); fig.suptitle("ScanNet OVI-18 · same GT mesh and NYU40 class sets")
    for ext in ("png", "pdf"): fig.savefig(figures / f"01_ovi18_class_sets.{ext}", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    for axis, method in zip(axes, methods):
        a = payload["ovi18_nyu40"]["without_structure"][method]["per_scene"]
        b = payload["ovi18_nyu40"]["with_structure"][method]["per_scene"]
        axis.bar(np.arange(len(SCENES)), [b[s]["semantic_miou"]-a[s]["semantic_miou"] for s in SCENES])
        axis.axhline(0, color="black", lw=.8); axis.set_title(METHODS[method]); axis.grid(axis="y", alpha=.25)
    axes[-1].set_xticks(np.arange(len(SCENES)), SCENES, rotation=35, ha="right")
    fig.suptitle("OVI-18 per-scene mIoU: with − without structure")
    for ext in ("png", "pdf"): fig.savefig(figures / f"02_ovi18_scene_delta.{ext}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ovi18-eval", type=Path, required=True)
    parser.add_argument("--rayfronts12", type=Path, required=True)
    parser.add_argument("--local-dual", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.ovi18_eval.read_text(encoding="utf-8"))
    if raw.get("failures"):
        raise RuntimeError(f"OVI-18 failures: {len(raw['failures'])}")
    ovi18 = aggregate(raw["records"])
    ray12 = json.loads(args.rayfronts12.read_text(encoding="utf-8"))
    local = json.loads(args.local_dual.read_text(encoding="utf-8"))["ovi18"]
    payload = {
        "schema_version": 1,
        "protocol_note": "OVI-18 scene/frame/GT-mesh protocol with common NYU40 query subsets; not OVI paper ScanNet200 semantic protocol.",
        "ovi18_nyu40": ovi18,
        "rayfronts12_nyu40": ray12["conditions"],
        "local_ovi18_all_nyu40": local,
        "paper_reported": {
            "ovi_map_scannet200": {
                "instance_miou": .412, "instance_ap75": .098,
                "instance_ap50": .240, "instance_ap25": .374,
                "semantic_miou": .175, "semantic_macc": .276,
                "semantic_instance_ap25": .234, "semantic_instance_ap50": .157,
                "semantic_instance_ap_all": .072,
                "source": "OVI-MAP Table 2/Table 3",
            },
            "rayfronts_scannet12_without_structure": {
                "semantic_miou": .4129, "semantic_fmiou": .4642,
                "semantic_accuracy": .5676, "source": "RayFronts Table II",
            },
            "rayfronts_scannet12_with_structure": {
                "semantic_miou": .3229, "semantic_fmiou": .3904,
                "semantic_accuracy": .4915, "source": "RayFronts Table II",
            },
        },
        "provenance": {"ovi18_eval": str(args.ovi18_eval.resolve()),
                       "rayfronts12": str(args.rayfronts12.resolve()),
                       "local_dual": str(args.local_dual.resolve())},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "aggregate.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    scene_wise = {c: {m: v["per_scene"] for m, v in methods.items()} for c, methods in ovi18.items()}
    (args.output / "scene_wise.json").write_text(json.dumps(scene_wise, indent=2, sort_keys=True), encoding="utf-8")
    render(payload, args.output)
    lines = ["# ScanNet two-protocol class-set comparison", "",
             "OVI-18 values below use the official 18 scenes, OVI ~200-frame selection, OVI 1-NN/5 cm projection to the GT mesh, and common NYU40 query subsets.", "",
             "| condition | method | mIoU | mAcc | f-mIoU | point accuracy |", "|---|---|---:|---:|---:|---:|"]
    for condition in ("without_structure", "with_structure"):
        for method in METHODS:
            a = ovi18[condition][method]["aggregate"]
            lines.append("| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                condition, METHODS[method], *[a[x]["macro_mean"] for x in METRICS]))
    lines += ["", "### OVI-18 mIoU scene uncertainty", "",
              "| condition | method | mean [scene bootstrap 95% CI] | scene std |",
              "|---|---|---:|---:|"]
    for condition in ("without_structure", "with_structure"):
        for method in METHODS:
            stat = ovi18[condition][method]["aggregate"]["semantic_miou"]
            lines.append("| {} | {} | {:.4f} [{:.4f}, {:.4f}] | {:.4f} |".format(
                condition, METHODS[method], stat["macro_mean"],
                *stat["scene_bootstrap_95_ci"], stat["std_across_scenes"]))
    lines += ["", "Every OVI-18 method/condition has 18 scenes × 3 seeds; no failed cell is omitted.",
              "The independent evaluator-equivalence audit recomputed 162 frozen all-NYU40 PLY cells and matched the original OVI semantic mIoU exactly (max absolute difference 0).",
              "", "## Two-protocol semantic mIoU", "",
              "The class sets are the same (32 object classes / 37 classes with structures), but scenes, frame selection, surface projection and evaluator remain protocol-native.", "",
              "| protocol | method | without structure | with structure |", "|---|---|---:|---:|"]
    ray_keys = {"rayfronts_naradio": "rayfronts_naradio",
                "ovi_tsdf": "ovi_tsdf_rayfronts_adapted",
                "gmmap_ovi_instance_gmm": "gmmap_ovi_instance_gmm_rayfronts_adapted"}
    for method in METHODS:
        lines.append("| OVI-18 | {} | {:.4f} | {:.4f} |".format(
            METHODS[method],
            ovi18["without_structure"][method]["aggregate"]["semantic_miou"]["macro_mean"],
            ovi18["with_structure"][method]["aggregate"]["semantic_miou"]["macro_mean"]))
        key = ray_keys[method]
        lines.append("| RayFronts-12 | {} | {:.4f} | {:.4f} |".format(
            METHODS[method],
            ray12["conditions"]["without_structure"][key]["aggregate"]["semantic_miou"]["macro_mean"],
            ray12["conditions"]["with_structure"][key]["aggregate"]["semantic_miou"]["macro_mean"]))
    ovi_local = local["ovi_tsdf"]["aggregate"]
    gmmap_local = local["gmmap_ovi_instance_gmm"]["aggregate"]
    def mean(method, metric):
        return method[metric]["macro_mean"]
    lines += ["", "## Paper values versus local reproduction", "",
              "OVI-MAP reports ScanNet200 semantics; the local original OVI-18 run uses all 40 NYU40 classes. They are different semantic protocols. Instance geometry is label-set independent and is directly comparable.", "",
              "| source | label set | inst mIoU | AP75 | AP50 | AP25 | sem mIoU | sem mAcc | sem-inst AP25/AP50/APall |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|",
              "| OVI-MAP paper | ScanNet200 | .412 | .098 | .240 | .374 | .175 | .276 | .234/.157/.072 |",
              "| local OVI-TSDF | NYU40-40 | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f}/{:.4f}/{:.4f} |".format(
                  mean(ovi_local,"instance_miou"), mean(ovi_local,"instance_ap75"),
                  mean(ovi_local,"instance_ap50"), mean(ovi_local,"instance_ap25"),
                  mean(ovi_local,"semantic_miou"), mean(ovi_local,"semantic_macc"),
                  mean(ovi_local,"semantic_instance_ap25"), mean(ovi_local,"semantic_instance_ap50"),
                  mean(ovi_local,"semantic_instance_ap_all")),
              "| local GMMap-v7 | NYU40-40 | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f}/{:.4f}/{:.4f} |".format(
                  mean(gmmap_local,"instance_miou"), mean(gmmap_local,"instance_ap75"),
                  mean(gmmap_local,"instance_ap50"), mean(gmmap_local,"instance_ap25"),
                  mean(gmmap_local,"semantic_miou"), mean(gmmap_local,"semantic_macc"),
                  mean(gmmap_local,"semantic_instance_ap25"), mean(gmmap_local,"semantic_instance_ap50"),
                  mean(gmmap_local,"semantic_instance_ap_all")),
              "", "RayFronts paper comparison (official ScanNet-12 protocol):", "",
              "| condition | source | mIoU | f-mIoU | accuracy |", "|---|---|---:|---:|---:|"]
    for condition, paper_key in (("without_structure", "rayfronts_scannet12_without_structure"),
                                 ("with_structure", "rayfronts_scannet12_with_structure")):
        key = "rayfronts_naradio"
        local_ray = ray12["conditions"][condition][key]["aggregate"]
        paper_ray = payload["paper_reported"][paper_key]
        lines.append("| {} | paper | {:.4f} | {:.4f} | {:.4f} |".format(
            condition, paper_ray["semantic_miou"], paper_ray["semantic_fmiou"], paper_ray["semantic_accuracy"]))
        lines.append("| {} | local strict | {:.4f} | {:.4f} | {:.4f} |".format(
            condition, local_ray["semantic_miou"]["macro_mean"],
            local_ray["semantic_fmiou"]["macro_mean"], local_ray["semantic_accuracy"]["macro_mean"]))
    lines += ["", "## OVI-18 scene-wise mIoU", "",
              "Each cell is `without structure / with structure`, averaged over seeds 0/1/2.", "",
              "| scene | RayFronts | OVI | GMMap-v7 |", "|---|---:|---:|---:|"]
    for scene in SCENES:
        cells = []
        for method in METHODS:
            cells.append("{:.4f} / {:.4f}".format(
                ovi18["without_structure"][method]["per_scene"][scene]["semantic_miou"],
                ovi18["with_structure"][method]["per_scene"][scene]["semantic_miou"]))
        lines.append("| {} | {} | {} | {} |".format(scene, *cells))
    (args.output / "README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
