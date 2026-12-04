#!/usr/bin/env python3
"""Generate the focused five-scene gap and spatial-anchor design report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.aggregate import aggregate_scene_metrics, paired_scene_comparison


METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_instance_ap50",
)
SHORT = ("mIoU", "AP25*", "AP50*", "AP75*", "sem mIoU", "sem-inst AP50")


def read_json(path):
    return json.loads(Path(path).read_text())


def save(fig, output, stem):
    (output / stem).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / (stem + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output / (stem + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def five_scene_gap(output, latest):
    rows = read_json(latest / "metrics_per_scene.json")
    scenes = list(dict.fromkeys(row["scene"] for row in rows))
    index = {(row["scene"], row["condition"]): row for row in rows}
    values = np.asarray([
        [index[scene, "online_graph"][metric] - index[scene, "ovi"][metric]
         for metric in METRICS]
        for scene in scenes
    ])
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    image = ax.imshow(values, cmap="RdYlGn", vmin=-.30, vmax=.30, aspect="auto")
    for row in range(len(scenes)):
        for column in range(len(METRICS)):
            ax.text(column, row, "{:+.3f}".format(values[row, column]),
                    ha="center", va="center", fontsize=9,
                    weight="bold" if values[row, column] > 0 else "normal")
    ax.set_xticks(range(len(METRICS)), SHORT)
    ax.set_yticks(range(len(scenes)), scenes)
    ax.set_title("Causal GMMap minus OVI: local wins do not dominate the scene macro",
                 weight="bold")
    fig.colorbar(image, ax=ax, label="metric difference")
    save(fig, output, "01_five_scene_gap_decomposition")
    return scenes, index


def upper_bound_ladder(output, index, scenes):
    current = np.mean([[index[s, "online_graph"][m] for s in scenes] for m in METRICS[:4]], axis=1)
    ovi = np.mean([[index[s, "ovi"][m] for s in scenes] for m in METRICS[:4]], axis=1)
    # Official Replica GT-2D values and the two-scene GMM oracles have different
    # scopes, so the figure labels them explicitly rather than treating them as
    # one statistical table.
    gt2d = np.asarray([.539, np.nan, .657, .388])
    ovi_gmm = np.asarray([(.2938 + .3610) / 2, (.5714 + .8431) / 2,
                          (.4048 + .5490) / 2, (.2143 + .1765) / 2])
    gt_gmm = np.asarray([(.6005 + .6508) / 2, (.9792 + .9688) / 2,
                         .8750, (.5625 + .6094) / 2])
    labels = ("current causal\n5 scenes", "OVI\n5 scenes",
              "OVI-ID→GMM\n2-scene capacity", "GT-2D official\n8-scene protocol",
              "GT-instance→GMM\n2-scene ceiling")
    arrays = (current, ovi, ovi_gmm, gt2d, gt_gmm)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for metric_index, axis in enumerate(axes):
        values = [array[metric_index] for array in arrays]
        bars = axis.bar(range(len(values)), values,
                        color=("#2CA02C", "#4C78A8", "#B279A2", "#ECA82C", "#D62728"))
        axis.set_xticks(range(len(values)), labels, rotation=28, ha="right", fontsize=7.5)
        axis.set_title(("mIoU", "AP25*", "AP50*", "AP75*")[metric_index])
        axis.set_ylim(0, 1.02)
        axis.grid(axis="y", alpha=.22)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                axis.text(bar.get_x() + bar.get_width()/2, value + .018,
                          "{:.3f}".format(value), ha="center", fontsize=8)
            else:
                axis.text(bar.get_x() + bar.get_width()/2, .03, "not reported",
                          ha="center", rotation=90, fontsize=7)
    fig.suptitle("Three different ceilings: input, online partition, and GMM capacity",
                 weight="bold")
    save(fig, output, "02_upper_bound_ladder")


def load_run(root):
    root = Path(root)
    metrics = read_json(root / "scene_metrics.json")
    performance = read_json(root / "performance.json")
    diagnostic = metrics["instance_partition_diagnostics"]["fragmentation_merge"]
    return {"root": root, "metrics": metrics["metrics"],
            "performance": performance, "diagnostic": diagnostic}


def anchor_ablation(output, runs):
    names = list(runs)
    metrics = ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    x = np.arange(len(names))
    for axis, metric, title in zip(axes, metrics, ("mIoU", "AP25*", "AP50*", "AP75*")):
        values = [runs[name]["metrics"][metric] for name in names]
        axis.bar(x, values, color=("#9E9E9E", "#F58518", "#E45756", "#2CA02C")[:len(names)])
        axis.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.22)
        axis.set_ylim(bottom=0)
        for pos, value in enumerate(values):
            axis.text(pos, value + .007, "{:.3f}".format(value), ha="center", fontsize=8)
    fig.suptitle("office0 first-20-frame anchor ablation (development only)", weight="bold")
    save(fig, output, "03_anchor_dev_ablation")

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    fields = (
        ("anchors", lambda item: item["performance"]["map_statistics"].get("spatial_anchor_count", 0)),
        ("map MiB", lambda item: item["performance"]["serialization"]["total_serialized"] / 2**20),
        ("unlabeled", lambda item: item["diagnostic"]["foreground_unlabeled_fraction"]),
        ("fragment / merge", None),
    )
    for axis, (title, getter) in zip(axes, fields):
        if getter is None:
            width = .36
            axis.bar(x-width/2, [runs[n]["diagnostic"]["fragmentation_error"] for n in names], width, label="fragment")
            axis.bar(x+width/2, [runs[n]["diagnostic"]["merge_error"] for n in names], width, label="merge")
            axis.legend(fontsize=8)
        else:
            axis.bar(x, [getter(runs[n]) for n in names], color="#72B7B2")
        axis.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.22)
    fig.suptitle("Anchors trade a small low-dimensional budget for boundary precision",
                 weight="bold")
    save(fig, output, "04_anchor_budget_and_errors")


def architecture(output):
    fig, ax = plt.subplots(figsize=(15.5, 5.2))
    ax.set_xlim(0, 15.5); ax.set_ylim(0, 5.2); ax.axis("off")
    blocks = (
        (.3, "Adaptive GMMap geometry", "large anisotropic occupied/free GMM\nbody, walls, corridors"),
        (4.1, "Ambiguity detector", "same large Gaussian claimed by\nmultiple category-free entities"),
        (7.9, "Instance anchors", "diagonal 3-D support + sparse ID\nper-instance cells, no semantics"),
        (11.7, "OVI object table", "view coverage + one SigLIP vector\nper stable object"),
    )
    for x, title, body in blocks:
        ax.add_patch(FancyBboxPatch((x, 1.55), 3.1, 2.2,
                     boxstyle="round,pad=.12", fc="#E7F2E7", ec="#34495E"))
        ax.text(x+1.55, 3.25, title, ha="center", weight="bold")
        ax.text(x+1.55, 2.35, body, ha="center", va="center", fontsize=9)
    for x in (3.45, 7.25, 11.05):
        ax.add_patch(FancyArrowPatch((x, 2.65), (x+.6, 2.65), arrowstyle="-|>", mutation_scale=14))
    ax.text(7.75, 4.75, "Large Gaussians keep the continuous body; only ambiguous support is split",
            ha="center", weight="bold", fontsize=14)
    ax.text(7.75, .65, "Free Gaussian labels = forbidden  •  anchor language dimension = 0  •  TSDF LabelVoxel does not feed association",
            ha="center", color="#8B1A1A", weight="bold")
    save(fig, output, "05_anchor_architecture")


def ellipsoid_anchor_plot(output, run, stem="06_ellipsoid_anchor_correspondence",
                          scene_title=None):
    from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend

    root = run["root"] / "serialized_map"
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(root / "map.gmmap"),
        config=AssociationConfig(spatial_anchors_enabled=True),
    )
    raw = backend._map.query_components(
        np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), True
    )
    components = [backend._component_from_native(item) for item in raw]
    if len(components) > 700:
        ids = np.linspace(0, len(components)-1, 700, dtype=np.int64)
        components = [components[index] for index in ids]
    anchors = tuple(backend._spatial_anchors.values())
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True, sharey=True)
    for axis in axes:
        for component in components:
            covariance = component.covariance_xyz[:2, :2]
            values, vectors = np.linalg.eigh(covariance)
            order = np.argsort(values)[::-1]
            values, vectors = values[order], vectors[:, order]
            angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
            axis.add_patch(Ellipse(component.mean_xyz[:2],
                           4*np.sqrt(max(values[0], 0)),
                           4*np.sqrt(max(values[1], 0)), angle=angle,
                           fill=False, lw=.35, alpha=.35, ec="#4C78A8"))
        axis.set_aspect("equal"); axis.grid(alpha=.15)
    axes[0].set_title("Row 1 — retained occupied GMMap ellipsoids (Mahalanobis-2)", weight="bold")
    if anchors:
        means = np.stack([item.mean_xyz for item in anchors])
        labels = np.asarray([item.instance_id for item in anchors], dtype=np.uint64)
        color = ((labels * 2654435761) & 0xFFFFFF).astype(np.uint64)
        rgb = np.stack(((color >> 16)&255, (color >> 8)&255, color&255), axis=-1) / 255
        axes[1].scatter(means[:, 0], means[:, 1], c=rgb, s=3, alpha=.65,
                        label="instance spatial anchors")
        axes[1].legend(loc="upper right")
    axes[1].set_title("Row 2 — same ellipsoids + low-dimensional ambiguous-boundary anchors",
                      weight="bold")
    axes[1].set_xlabel("world x [m]"); axes[0].set_ylabel("world y [m]"); axes[1].set_ylabel("world y [m]")
    title = "The body representation is not uniformly shrunk"
    if scene_title:
        title = "{} — {}".format(scene_title, title)
    fig.suptitle(title, weight="bold", fontsize=14)
    save(fig, output, stem)


def _full_run(root, scene):
    return Path(root) / scene / "gmmap_struct_union" / scene / "seed-0"


def full_five_scene_report(output, root, scenes, index, latest):
    records = []
    rows = []
    performance = {}
    for scene in scenes:
        run = _full_run(root, scene)
        record = read_json(run / "scene_metrics.json")
        records.append(record)
        perf = read_json(run / "performance.json")
        performance[scene] = perf
        rows.append({
            "scene": scene,
            "condition": "boundary_anchor",
            **record["metrics"],
            "run_dir": str(run),
        })

    aggregate = aggregate_scene_metrics(
        records, scenes, expected_seeds=[0], bootstrap_samples=10000
    )
    baseline_records = {}
    for condition in ("ovi", "online_graph"):
        baseline_records[condition] = [
            {
                "scene": scene,
                "seed": 0,
                "status": "success",
                "metrics": {metric: index[scene, condition][metric] for metric in METRICS},
            }
            for scene in scenes
        ]
    baseline_aggregate = {
        condition: aggregate_scene_metrics(
            values, scenes, expected_seeds=[0], bootstrap_samples=10000
        )
        for condition, values in baseline_records.items()
    }
    paired = {
        condition: {
            metric: paired_scene_comparison(
                aggregate, baseline_aggregate[condition], metric,
                bootstrap_samples=10000,
            )
            for metric in METRICS
        }
        for condition in baseline_aggregate
    }
    payload = {
        "scope": "locked five-scene seed-0 diagnostic; no test-aggregate tuning",
        "candidate": aggregate,
        "baselines": baseline_aggregate,
        "paired": paired,
        "performance": performance,
    }
    (output / "full_anchor_metrics_per_scene.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    (output / "full_anchor_aggregate.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )

    for scene in scenes:
        ellipsoid_anchor_plot(
            output,
            {"root": _full_run(root, scene)},
            stem="scenes/{}/ellipsoid_anchor_correspondence".format(scene),
            scene_title=scene,
        )

    conditions = ("ovi", "online_graph", "boundary_anchor")
    display = ("OVI", "causal GMMap", "GMMap + boundary anchors")
    colors = ("#4C78A8", "#9E9E9E", "#2CA02C")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    x = np.arange(len(scenes)); width = .25
    for axis, metric, title in zip(axes.flat, METRICS, SHORT):
        for pos, (condition, label, color) in enumerate(zip(conditions, display, colors)):
            if condition == "boundary_anchor":
                values = [next(row[metric] for row in rows if row["scene"] == scene)
                          for scene in scenes]
            else:
                values = [index[scene, condition][metric] for scene in scenes]
            axis.bar(x + (pos-1)*width, values, width, label=label, color=color)
        axis.set_title(title); axis.grid(axis="y", alpha=.2)
        axis.set_xticks(x, scenes, rotation=25, ha="right")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Locked five-scene result: local wins coexist with scene-macro losses",
                 weight="bold")
    save(fig, output, "07_full_anchor_five_scene")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fields = (
        ("spatial_anchor_count", "anchors"),
        ("total_serialized", "serialized map [MiB]"),
        ("fps", "end-to-end FPS"),
    )
    for axis, (field, title) in zip(axes, fields):
        values = []
        for scene in scenes:
            perf = performance[scene]
            if field == "spatial_anchor_count":
                value = perf["map_statistics"].get(field, 0)
            elif field == "total_serialized":
                value = perf["serialization"][field] / 2**20
            else:
                value = perf["end_to_end_fps"]
            values.append(value)
        bars = axis.bar(x, values, color="#72B7B2")
        axis.set_xticks(x, scenes, rotation=25, ha="right")
        axis.set_title(title); axis.grid(axis="y", alpha=.2)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                      "{:.2f}".format(value), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Boundary-anchor cost and saturation audit", weight="bold")
    save(fig, output, "08_full_anchor_resource_audit")

    resolved = read_json(latest / "resolved_config.json")
    diagnostic_fields = (
        ("foreground_unlabeled_fraction", "unlabeled foreground"),
        ("fragmentation_error", "fragmentation error"),
        ("merge_error", "merge error"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
    for axis, (field, title) in zip(axes, diagnostic_fields):
        for pos, (condition, label, color) in enumerate(zip(conditions, display, colors)):
            values = []
            for scene in scenes:
                if condition == "boundary_anchor":
                    run = _full_run(root, scene)
                else:
                    run = Path(resolved["scenes"][scene][condition])
                metric_record = read_json(run / "scene_metrics.json")
                if "instance_partition_diagnostics" not in metric_record:
                    metric_record = read_json(run / "scene_metrics.supplemental.json")
                diagnostic = metric_record["instance_partition_diagnostics"]["fragmentation_merge"]
                values.append(diagnostic[field])
            axis.bar(x + (pos-1)*width, values, width, label=label, color=color)
        axis.set_xticks(x, scenes, rotation=25, ha="right")
        axis.set_title(title); axis.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("What still limits AP75: coverage, fragmentation, and irreversible merge",
                 weight="bold")
    save(fig, output, "09_full_anchor_partition_diagnostics")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
    timing_fields = (
        ("latency_s", "total latency [s/frame]"),
        ("integration_s", "integration + association [s/frame]"),
        ("raycast_s", "raycast + anchor decode [s/frame]"),
    )
    for axis, (field, title) in zip(axes, timing_fields):
        for pos, (condition, label, color) in enumerate(zip(
            ("online_graph", "boundary_anchor"),
            ("causal GMMap", "GMMap + boundary anchors"),
            ("#9E9E9E", "#2CA02C"),
        )):
            values = []
            for scene in scenes:
                run = (_full_run(root, scene) if condition == "boundary_anchor"
                       else Path(resolved["scenes"][scene][condition]))
                timing_rows = list(csv.DictReader((run / "timing_per_frame.csv").open()))
                values.append(float(np.mean([float(row[field]) for row in timing_rows])))
            axis.bar(x + (pos-.5)*.34, values, .34, label=label, color=color)
        axis.set_xticks(x, scenes, rotation=25, ha="right")
        axis.set_title(title); axis.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Prototype overhead is in Python anchor association/decode, not SigLIP",
                 weight="bold")
    save(fig, output, "10_anchor_latency_decomposition")

    semantic_values = (
        aggregate["aggregate"]["semantic_miou"]["macro_mean"],
        baseline_aggregate["ovi"]["aggregate"]["semantic_miou"]["macro_mean"],
        (.15577075167806084 + .32032178190735444) / 2.0,
        (.7464960270558509 + .7111242465427975) / 2.0,
        1.0,
    )
    semantic_labels = (
        "anchor\n5 scenes",
        "OVI\n5 scenes",
        "OVI ID→GMM\n2 scenes, frozen semantics",
        "GT ID + GT semantic→GMM\n2-scene label oracle",
        "perfect\nmathematical",
    )
    fig, axis = plt.subplots(figsize=(12.5, 5.2))
    bars = axis.bar(range(len(semantic_values)), semantic_values,
                    color=("#2CA02C", "#4C78A8", "#B279A2", "#D62728", "#333333"))
    axis.set_xticks(range(len(semantic_values)), semantic_labels, fontsize=8)
    axis.set_ylim(0, 1.05); axis.set_ylabel("semantic mIoU")
    axis.grid(axis="y", alpha=.2)
    for bar, value in zip(bars, semantic_values):
        axis.text(bar.get_x()+bar.get_width()/2, value+.018,
                  "{:.3f}".format(value), ha="center", fontsize=9)
    axis.set_title(
        "Semantic ceilings have different information: same-SigLIP + GT-3D ceiling remains unmeasured",
        weight="bold",
    )
    save(fig, output, "11_semantic_ceiling_scope")

    anchor_semantic = {}
    ovi_semantic = {}
    for scene in scenes:
        anchor_semantic[scene] = read_json(
            _full_run(root, scene) / "scene_metrics.json"
        )["semantic_per_class"]
        ovi_record = read_json(
            Path(resolved["scenes"][scene]["ovi"]) / "scene_metrics.json"
        )
        if "semantic_per_class" not in ovi_record:
            ovi_record = read_json(
                Path(resolved["scenes"][scene]["ovi"])
                / "scene_metrics.supplemental.json"
            )
        ovi_semantic[scene] = ovi_record["semantic_per_class"]
    classes = sorted({
        name for scene in scenes
        for name in set(anchor_semantic[scene]) | set(ovi_semantic[scene])
    })
    delta = np.full((len(classes), len(scenes)), np.nan, dtype=np.float64)
    for row, name in enumerate(classes):
        for column, scene in enumerate(scenes):
            if name in anchor_semantic[scene] and name in ovi_semantic[scene]:
                delta[row, column] = (
                    float(anchor_semantic[scene][name]["iou"])
                    - float(ovi_semantic[scene][name]["iou"])
                )
    ranking = np.nanmean(np.abs(delta), axis=1)
    selected = np.argsort(np.nan_to_num(ranking, nan=-1.0))[::-1][:18]
    shown = delta[selected]
    fig, axis = plt.subplots(figsize=(9, 9))
    cmap = plt.get_cmap("RdYlGn").copy(); cmap.set_bad("#DDDDDD")
    image = axis.imshow(shown, cmap=cmap, vmin=-.6, vmax=.6, aspect="auto")
    axis.set_xticks(range(len(scenes)), scenes, rotation=25, ha="right")
    axis.set_yticks(range(len(selected)), [classes[index] for index in selected])
    for row in range(len(selected)):
        for column in range(len(scenes)):
            value = shown[row, column]
            if np.isfinite(value):
                axis.text(column, row, "{:+.2f}".format(value),
                          ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, label="semantic IoU: anchor minus OVI")
    axis.set_title("Per-class semantic changes come from object partition, not a new VLM",
                   weight="bold")
    save(fig, output, "12_per_class_semantic_delta")

    anchor_lookup = {row["scene"]: row for row in rows}
    differences = np.asarray([
        [anchor_lookup[scene][metric] - index[scene, "ovi"][metric]
         for metric in METRICS]
        for scene in scenes
    ])
    shown = np.vstack((differences, np.mean(differences, axis=0, keepdims=True)))
    fig, axis = plt.subplots(figsize=(11.5, 6.1))
    image = axis.imshow(shown, cmap="RdYlGn", vmin=-.30, vmax=.30, aspect="auto")
    axis.set_xticks(range(len(METRICS)), SHORT)
    axis.set_yticks(range(len(scenes)+1), scenes + ["scene macro"])
    for row in range(shown.shape[0]):
        for column in range(shown.shape[1]):
            axis.text(column, row, "{:+.3f}".format(shown[row, column]),
                      ha="center", va="center", fontsize=9,
                      weight="bold" if row == len(scenes) else "normal")
    fig.colorbar(image, ax=axis, label="GMMap + anchors minus OVI")
    axis.set_title("Why local wins do not imply a five-scene win", weight="bold")
    save(fig, output, "13_anchor_minus_ovi_gap_decomposition")
    return payload, rows


def write_readme(output, runs, full_payload=None):
    lines = [
        "# GMMap ambiguous-boundary spatial-anchor report", "",
        "Large adaptive Gaussians retain the continuous geometric body. A low-dimensional, "
        "splittable spatial anchor is created only where multiple instances compete for the "
        "same large occupied Gaussian. Anchors contain geometry and sparse instance ID only; "
        "SigLIP remains object-level and free Gaussians remain label-free.", "",
        "## Figures", "",
    ]
    for path in sorted(output.rglob("*.png")):
        relative = path.relative_to(output)
        lines += ["![{}]({})".format(path.stem, relative.as_posix()), ""]
    if full_payload is not None:
        lines += ["## Locked five-scene seed-0 macro", "",
                  "| metric | anchor | OVI | causal GMMap | anchor−OVI |", 
                  "|---|---:|---:|---:|---:|"]
        for metric, short in zip(METRICS, SHORT):
            candidate = full_payload["candidate"]["aggregate"][metric]["macro_mean"]
            ovi = full_payload["baselines"]["ovi"]["aggregate"][metric]["macro_mean"]
            causal = full_payload["baselines"]["online_graph"]["aggregate"][metric]["macro_mean"]
            lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:+.3f} |".format(
                short, candidate, ovi, causal, candidate-ovi))
    lines += ["", "## Scope", "",
              "The five-scene result is a locked seed-0 diagnostic under the common-surface "
              "condition. It is not the final 8-scene × 3-seed paper table. AP25*/50*/75* are "
              "the released OVI single-threshold mean-precision aliases, not COCO PR-area AP.", "",
              "Development runs: " + ", ".join("{}={}".format(k, v["root"]) for k, v in runs.items())]
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest-report", default=str(ROOT / "reports/latest"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--control-run", required=True)
    parser.add_argument("--anchor-run", action="append", default=[],
                        help="NAME=RUN_DIR; repeat for ablations")
    parser.add_argument("--full-anchor-root",
                        help="root containing SCENE/gmmap_struct_union/SCENE/seed-0")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    latest = Path(args.latest_report).resolve()
    scenes, index = five_scene_gap(output, latest)
    upper_bound_ladder(output, index, scenes)
    runs = {"no anchor": load_run(args.control_run)}
    for spec in args.anchor_run:
        name, path = spec.split("=", 1)
        runs[name] = load_run(path)
    anchor_ablation(output, runs)
    architecture(output)
    selected = next(reversed(runs.values()))
    ellipsoid_anchor_plot(output, selected)
    full_payload = None
    if args.full_anchor_root:
        full_payload, _ = full_five_scene_report(
            output, Path(args.full_anchor_root), scenes, index, latest
        )
    write_readme(output, runs, full_payload)
    summary = {
        "scope": "five-scene seed-0 gap analysis plus office0 first-20-frame anchor development ablation",
        "runs": {name: str(item["root"]) for name, item in runs.items()},
        "figures": sorted(
            path.relative_to(output).as_posix() for path in output.rglob("*.png")
        ),
        "full_anchor_root": args.full_anchor_root,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
