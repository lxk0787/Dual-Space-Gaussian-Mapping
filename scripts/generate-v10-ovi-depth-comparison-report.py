#!/usr/bin/env python3
"""Compare v10 structure entities with frozen OVI depth entities and oracles."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCENES = ("office0", "office2")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
RUNS = {
    "OVI": {
        scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
        for scene in SCENES
    },
    "v10 structure": {
        "office0": Path("/runs/responsibility-ot-v10-four-scene200-a/gmmap_struct_union/office0/seed-0"),
        "office2": Path("/runs/responsibility-ot-v10-four-scene200-a/gmmap_struct_union/office2/seed-0"),
    },
    "v10 OVI-depth": {
        scene: Path(f"/runs/responsibility-ot-v10-ovi-depth-two-scene200/gmmap_common/{scene}/seed-0")
        for scene in SCENES
    },
}
ORACLE = Path("/runs/gmm-compression-oracle/decision-v1/metrics_per_scene.json")
COLORS = {"OVI": "#4C78A8", "OVI-label GMM": "#B279A2",
          "v10 structure": "#54A24B", "v10 OVI-depth": "#E45756"}


def read(path: Path):
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal_record(condition: str, scene: str, run: Path) -> dict:
    result = read(run / "scene_metrics.json")
    diag = result.get("instance_partition_diagnostics", {}).get(
        "fragmentation_merge", {}
    )
    return {
        "condition": condition, "scene": scene, "seed": 0,
        "run_dir": str(run), "status": result.get("status"),
        "metrics": {key: result["metrics"].get(key) for key in METRICS},
        "diagnostics": {
            "unlabeled": diag.get("foreground_unlabeled_fraction"),
            "fragmentation": diag.get("fragmentation_error"),
            "merge": diag.get("merge_error"),
        },
        "semantic_per_class": result.get("semantic_per_class", {}),
        "performance": read(run / "performance.json"),
    }


def oracle_records() -> list[dict]:
    records = read(ORACLE)["records"]
    selected = [item for item in records if item.get("method") == "ovi_label_oracle"
                and item.get("scene") in SCENES
                and item.get("component_budget_requested") == 2048]
    if len(selected) != len(SCENES):
        raise RuntimeError("missing frozen OVI-label GMM-2048 record")
    return [{
        "condition": "OVI-label GMM", "scene": item["scene"], "seed": 0,
        "run_dir": item["outputs"]["model"], "status": item["status"],
        "metrics": {key: item["metrics"].get(key) for key in METRICS},
        "diagnostics": {
            "unlabeled": item["diagnostics"]["foreground_unlabeled_fraction"],
            "fragmentation": item["diagnostics"]["fragmentation_error"],
            "merge": item["diagnostics"]["merge_error"],
            "source_foreground_drop": item["representation_fidelity"]["source_foreground_drop_fraction"],
        },
        "representation_fidelity": item["representation_fidelity"],
        "serialization": item["serialization"],
    } for item in selected]


def summary(values, seed=20260806):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    bootstrap = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return {"mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "scene_bootstrap_95_ci": [float(np.percentile(bootstrap, 2.5)),
                                       float(np.percentile(bootstrap, 97.5))],
            "n_scenes": int(len(values))}


def save(fig, output: Path, stem: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def metric_plot(rows, output, metrics, stem, title):
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    order = tuple(COLORS)
    fig, axes = plt.subplots(len(metrics), 1, figsize=(11.5, 2.8 * len(metrics)))
    axes = np.atleast_1d(axes); x = np.arange(len(SCENES)); width = .8 / len(order)
    for axis, metric in zip(axes, metrics):
        for index, condition in enumerate(order):
            values = [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES]
            bars = axis.bar(x + (index - (len(order)-1)/2) * width, values, width,
                            label=condition, color=COLORS[condition])
            axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_xticks(x, SCENES); axis.set_ylabel(metric); axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.72, axis.get_ylim()[1] * 1.15))
    axes[0].legend(ncol=2); fig.suptitle(title, weight="bold")
    save(fig, output, stem)


def colorize(labels):
    labels = np.asarray(labels, np.uint64); hashed = labels * np.uint64(2654435761)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), -1)
    rgb[labels == 0] = 0
    return rgb.astype(np.uint8)


def qualitative(scene, output):
    frames = (500, 1000, 1500)
    conditions = ("OVI", "v10 structure", "v10 OVI-depth")
    fig, axes = plt.subplots(4, len(frames), figsize=(13, 10))
    for column, frame in enumerate(frames):
        axes[0, column].imshow(Image.open(
            f"/data/Replica/{scene}/results/frame{frame:06d}.jpg"))
        axes[0, column].set_title(f"frame {frame}")
        for row, condition in enumerate(conditions, 1):
            labels = np.load(RUNS[condition][scene] / "predictions" / f"{frame:06d}.npy")
            axes[row, column].imshow(colorize(labels))
            if column == 0: axes[row, column].set_ylabel(condition)
        for axis in axes[:, column]: axis.set_xticks([]); axis.set_yticks([])
    fig.suptitle(f"{scene}: only entity geometry source changes between v10 rows",
                 weight="bold")
    save(fig, output / "qualitative", f"{scene}_instance_frames")


def normalized_hybrid_launcher(run: Path):
    launcher = read(run / "launcher.resolved.json")
    command = list(launcher["mapping"])
    for option, replacement in (("--scene_num", "<SCENE>"),
                                ("--result_folder", "<RUN>"),
                                ("--temp_panoptics_folder", "<MASKS>"),
                                ("--temp_geometrics_folder", "<DEPTH_SEGMENTS>")):
        if option in command: command[command.index(option) + 1] = replacement
    command[0] = Path(command[0]).name; command[1] = Path(command[1]).name
    return {"preset": launcher["gmmap_config_preset"], "mapping": command,
            "semantic_decode": launcher["gmmap_semantic_decode"]}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir
    missing = [{"condition": condition, "scene": scene, "path": str(run)}
               for condition, runs in RUNS.items() for scene, run in runs.items()
               if not (run / "scene_metrics.json").is_file()]
    if missing: raise FileNotFoundError(json.dumps(missing, indent=2))
    rows = [normal_record(condition, scene, run) for condition, runs in RUNS.items()
            for scene, run in runs.items()] + oracle_records()
    rows.sort(key=lambda item: (item["scene"], tuple(COLORS).index(item["condition"])))
    output.mkdir(parents=True, exist_ok=True)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    aggregate = {"protocol": {"scenes": list(SCENES), "seed": 0,
                  "frames": "0:2000:10", "status": "two-scene architecture diagnostic"}}
    for condition in COLORS:
        aggregate[condition] = {metric: summary([
            lookup[(condition, scene)]["metrics"][metric] for scene in SCENES
        ], len(metric)) for metric in METRICS}
        aggregate[condition]["diagnostics"] = {
            key: summary([
                lookup[(condition, scene)]["diagnostics"][key]
                for scene in SCENES
            ], 50 + len(key))
            for key in ("unlabeled", "fragmentation", "merge")
            if all(lookup[(condition, scene)]["diagnostics"].get(key) is not None
                   for scene in SCENES)
        }
    for baseline in ("OVI", "OVI-label GMM", "v10 structure"):
        aggregate[f"paired_v10_OVI_depth_minus_{baseline.replace(' ', '_')}"] = {
            metric: summary([lookup[("v10 OVI-depth", scene)]["metrics"][metric]
                             - lookup[(baseline, scene)]["metrics"][metric]
                             for scene in SCENES], 100 + len(metric))
            for metric in METRICS}
    aggregate["failures"] = []
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    launchers = {scene: normalized_hybrid_launcher(RUNS["v10 OVI-depth"][scene]) for scene in SCENES}
    encoded = {scene: json.dumps(value, sort_keys=True) for scene, value in launchers.items()}
    audit = {"normalized_hybrid_launchers_identical": len(set(encoded.values())) == 1,
             "sha256": {scene: hashlib.sha256(value.encode()).hexdigest()
                        for scene, value in encoded.items()}, "launchers": launchers}
    (output / "control_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    if not audit["normalized_hybrid_launchers_identical"]: raise AssertionError("hybrid launchers differ")
    manifest = {condition: {scene: {"run": str(run),
                 "scene_metrics_sha256": sha256(run / "scene_metrics.json")}
                 for scene, run in runs.items()} for condition, runs in RUNS.items()}
    manifest["OVI-label GMM"] = {"source": str(ORACLE), "sha256": sha256(ORACLE)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    metric_plot(rows, output, METRICS[:4], "01_instance_metrics", "OVI-depth entity-source control: instance metrics")
    metric_plot(rows, output, METRICS[4:], "02_semantic_metrics", "OVI-depth entity-source control: semantic metrics")
    for scene in SCENES: qualitative(scene, output)
    helper = runpy.run_path(str(ROOT / "scripts/generate-responsibility-ot-v10-four-scene-report.py"), run_name="v10_report_helpers")
    ellipsoids = {scene: helper["ellipsoid_rows"](scene, RUNS["v10 OVI-depth"][scene], output)
                  for scene in SCENES}
    (output / "ellipsoid_summary.json").write_text(json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
