#!/usr/bin/env python3
"""Generate the frozen Replica v19 four-scene development report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "OVI-MAP"))

from gmmapro.evaluation.semantic_metrics import ovi_semantic_summary  # noqa: E402
from gmmapro.evaluation.instance_partition import instance_partition_diagnostics  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402


SCENES = ("office0", "office1", "room0", "room1")
CURRENT = {
    "office0": Path("/runs/indoor-v19-multiscene200-fixed-a/gmmap_ovi_instance_gmm/office0/seed-0"),
    "room0": Path("/runs/indoor-v19-multiscene200-fixed-a/gmmap_ovi_instance_gmm/room0/seed-0"),
    "office1": Path("/runs/indoor-v19-multiscene200-fixed-b/gmmap_ovi_instance_gmm/office1/seed-0"),
    "room1": Path("/runs/indoor-v19-multiscene200-fixed-b/gmmap_ovi_instance_gmm/room1/seed-0"),
}
OVI = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_fmiou", "semantic_macc", "semantic_accuracy",
    "semantic_instance_ap25", "semantic_instance_ap50", "semantic_instance_ap_all",
)
DIAGNOSTICS = (
    "foreground_unlabeled_fraction", "fragmentation_error", "merge_error",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def supplement_fmiou(payload: dict) -> dict:
    metrics = dict(payload["metrics"])
    # Always recompute because scene files produced before 2026-09-05 used an
    # OVI-foreground-only weighting rather than the exact RayFronts formula.
    paths = payload["inputs"]
    gt = PlyData.read(paths["gt_semantic"])["vertex"]["label"]
    predicted = PlyData.read(paths["pred_semantic"])["vertex"]["label"]
    _, _, _, valid_ids = init_label_colormap("Replica")
    metrics.update(ovi_semantic_summary(gt, predicted, valid_ids))
    return metrics


def load_run(path: Path, condition: str) -> dict:
    source = path / "scene_metrics.json"
    if not source.is_file():
        raise FileNotFoundError(f"missing completed scene result: {source}")
    payload = read_json(source)
    metrics = supplement_fmiou(payload)
    if "instance_partition_diagnostics" in payload:
        diagnostic = payload["instance_partition_diagnostics"]["fragmentation_merge"]
    else:
        paths = payload["inputs"]
        gt_instance = PlyData.read(paths["gt_instance"])["vertex"]["label"]
        predicted_instance = PlyData.read(paths["pred_instance"])["vertex"]["label"]
        diagnostic = instance_partition_diagnostics(
            gt_instance, predicted_instance
        )["fragmentation_merge"]
    timing = {}
    timing_path = path / "timing_per_frame.csv"
    if timing_path.is_file():
        rows = np.genfromtxt(timing_path, names=True, delimiter=",", dtype=None,
                             encoding="utf-8")
        for key in ("latency_s", "integration_s", "raycast_s", "vlm_s"):
            if key in (rows.dtype.names or ()):
                values = np.atleast_1d(rows[key]).astype(np.float64)
                timing[key] = {
                    "mean": float(np.mean(values)),
                    "p50": float(np.percentile(values, 50)),
                    "p95": float(np.percentile(values, 95)),
                }
    return {
        "condition": condition,
        "scene": payload["scene"],
        "seed": payload["seed"],
        "frames": 200,
        "metrics": {key: float(metrics[key]) for key in METRICS},
        "diagnostics": {key: float(diagnostic[key]) for key in DIAGNOSTICS},
        "semantic_per_class": payload["semantic_per_class"],
        "timing_s": timing,
        "source": str(source),
        "source_sha256": sha256(source),
    }


def statistic(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(20260904)
    samples = array[rng.integers(0, len(array), size=(20000, len(array)))].mean(axis=1)
    return {
        "macro_mean": float(np.mean(array)),
        "scene_std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
        ],
        "num_scenes": int(len(array)),
    }


def aggregate(rows: list[dict], condition: str) -> dict:
    selected = [row for row in rows if row["condition"] == condition]
    return {
        "metrics": {
            key: statistic([row["metrics"][key] for row in selected])
            for key in METRICS
        },
        "diagnostics": {
            key: statistic([row["diagnostics"][key] for row in selected])
            for key in DIAGNOSTICS
        },
    }


def save(figure, output: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def grouped(rows: list[dict], output: Path, keys, labels, name, title) -> None:
    x = np.arange(len(SCENES)); width = .18
    figure, axis = plt.subplots(figsize=(11, 5))
    colors = ("#2878B5", "#9AC9DB", "#C82423", "#F8AC8C")
    offsets = np.linspace(-1.5, 1.5, 2 * len(keys)) * width
    index = 0
    for condition in ("OVI", "GMMap v19"):
        for key, label in zip(keys, labels):
            values = [next(row for row in rows if row["scene"] == scene and
                           row["condition"] == condition)["metrics"][key]
                      for scene in SCENES]
            axis.bar(x + offsets[index], values, width, color=colors[index],
                     label=f"{condition} · {label}")
            index += 1
    axis.set_xticks(x, SCENES); axis.set_ylabel("score"); axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=.2); axis.legend(ncol=2); axis.set_title(title)
    save(figure, output, name)


def per_class_plot(rows: list[dict], output: Path) -> None:
    current = [row for row in rows if row["condition"] == "GMMap v19"]
    classes = sorted({name for row in current for name in row["semantic_per_class"]})
    values = np.full((len(SCENES), len(classes)), np.nan)
    for scene_index, scene in enumerate(SCENES):
        per_class = next(row for row in current if row["scene"] == scene)["semantic_per_class"]
        for class_index, name in enumerate(classes):
            if name in per_class:
                values[scene_index, class_index] = per_class[name]["iou"]
    figure, axis = plt.subplots(figsize=(max(13, .45 * len(classes)), 4.5))
    image = axis.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
    axis.set_yticks(np.arange(len(SCENES)), SCENES)
    axis.set_xticks(np.arange(len(classes)), classes, rotation=55, ha="right")
    axis.set_title("GMMap v19 semantic IoU by scene and present GT class")
    figure.colorbar(image, ax=axis, label="IoU")
    save(figure, output, "03_v19_per_class_iou")

    differences = np.full_like(values, np.nan)
    for scene_index, scene in enumerate(SCENES):
        current_row = next(row for row in rows if row["scene"] == scene and
                           row["condition"] == "GMMap v19")["semantic_per_class"]
        ovi_row = next(row for row in rows if row["scene"] == scene and
                       row["condition"] == "OVI")["semantic_per_class"]
        for class_index, name in enumerate(classes):
            if name in current_row and name in ovi_row:
                differences[scene_index, class_index] = (
                    current_row[name]["iou"] - ovi_row[name]["iou"]
                )
    bound = max(.05, float(np.nanmax(np.abs(differences))))
    figure, axis = plt.subplots(figsize=(max(13, .45 * len(classes)), 4.5))
    image = axis.imshow(differences, vmin=-bound, vmax=bound, aspect="auto",
                        cmap="coolwarm")
    axis.set_yticks(np.arange(len(SCENES)), SCENES)
    axis.set_xticks(np.arange(len(classes)), classes, rotation=55, ha="right")
    axis.set_title("Semantic IoU delta · GMMap v19 minus OVI")
    figure.colorbar(image, ax=axis, label="IoU delta")
    save(figure, output, "04_v19_minus_ovi_per_class_iou")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports/latest/indoor_v19_multiscene200",
    )
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for scene in SCENES:
        rows.append(load_run(OVI[scene], "OVI"))
        rows.append(load_run(CURRENT[scene], "GMMap v19"))
    aggregates = {condition: aggregate(rows, condition) for condition in ("OVI", "GMMap v19")}
    delta = {}
    for key in METRICS:
        paired = []
        for scene in SCENES:
            current = next(row for row in rows if row["scene"] == scene and
                           row["condition"] == "GMMap v19")["metrics"][key]
            baseline = next(row for row in rows if row["scene"] == scene and
                            row["condition"] == "OVI")["metrics"][key]
            paired.append(current - baseline)
        delta[key] = statistic(paired)
    (args.output / "scene_wise.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "schema_version": 1,
        "protocol": "Replica four-scene expansion, 200 selected frames, seed 0",
        "development_scene": "office0",
        "held_out_expansion_scenes": ["office1", "room0", "room1"],
        "aggregates": aggregates,
        "gmmap_v19_minus_ovi_paired": delta,
        "failures": [
            {
                "status": "failed_preserved",
                "scenes": ["office0", "office1"],
                "reason": "retired native component disappeared after trace key snapshot",
                "fix_commit": "ac8b91d",
                "artifacts": [
                    "/runs/indoor-v19-multiscene200-batch-a",
                    "/runs/indoor-v19-multiscene200-batch-b",
                ],
            }
        ],
    }
    (args.output / "aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    grouped(rows, args.output, ("semantic_miou", "semantic_fmiou"),
            ("mIoU", "f-mIoU"), "01_semantic_miou_fmiou",
            "Replica 200-frame semantics · macro and frequency-weighted IoU")
    grouped(rows, args.output, ("instance_miou", "instance_ap50"),
            ("mIoU", "AP50"), "02_instance_metrics",
            "Replica 200-frame instance reconstruction")
    per_class_plot(rows, args.output)

    lines = [
        "# Indoor v19 · four-scene 200-frame expansion", "",
        "Frozen `indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect`, "
        "seed 0, selected frames `0:2000:10`. `office0` is the development scene; "
        "the other three scenes are an expansion check. This is not the final "
        "8-scene/3-seed Replica table.", "",
        "`mIoU` below is OVI's unweighted macro foreground-class IoU. `f-mIoU` uses "
        "the exact RayFronts weighting over the aligned surface: GT frequency times "
        "class IoU, including class 0/background. The OVI f-mIoU values are recomputed from its frozen prediction "
        "PLYs; OVI mapping was not rerun.", "",
        "## Scene-wise semantic metrics", "",
        "| scene | OVI mIoU | OVI f-mIoU | v19 mIoU | v19 f-mIoU | v19 mAcc | v19 accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        ovi = next(row for row in rows if row["scene"] == scene and row["condition"] == "OVI")["metrics"]
        cur = next(row for row in rows if row["scene"] == scene and row["condition"] == "GMMap v19")["metrics"]
        lines.append(f"| {scene} | {ovi['semantic_miou']:.4f} | {ovi['semantic_fmiou']:.4f} | {cur['semantic_miou']:.4f} | {cur['semantic_fmiou']:.4f} | {cur['semantic_macc']:.4f} | {cur['semantic_accuracy']:.4f} |")
    lines += ["", "## Scene-wise instance metrics", "",
              "| scene | instance mIoU | AP25 | AP50 | AP75 | SI-AP50 | unlabeled | fragment | merge |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scene in SCENES:
        row = next(row for row in rows if row["scene"] == scene and row["condition"] == "GMMap v19")
        m, d = row["metrics"], row["diagnostics"]
        lines.append(f"| {scene} | {m['instance_miou']:.4f} | {m['instance_ap25']:.4f} | {m['instance_ap50']:.4f} | {m['instance_ap75']:.4f} | {m['semantic_instance_ap50']:.4f} | {d['foreground_unlabeled_fraction']:.4f} | {d['fragmentation_error']:.4f} | {d['merge_error']:.4f} |")
    lines += ["", "## Macro means", "",
              "| condition | semantic mIoU | semantic f-mIoU | instance mIoU | AP25 | AP50 |",
              "|---|---:|---:|---:|---:|---:|"]
    for condition in ("OVI", "GMMap v19"):
        a = aggregates[condition]["metrics"]
        lines.append(f"| {condition} | {a['semantic_miou']['macro_mean']:.4f} | {a['semantic_fmiou']['macro_mean']:.4f} | {a['instance_miou']['macro_mean']:.4f} | {a['instance_ap25']['macro_mean']:.4f} | {a['instance_ap50']['macro_mean']:.4f} |")
    lines += ["", "Paired v19−OVI macro deltas: semantic mIoU "
              f"`{delta['semantic_miou']['macro_mean']:+.4f}` "
              f"(scene-bootstrap 95% CI `{delta['semantic_miou']['scene_bootstrap_95_ci'][0]:+.4f}, {delta['semantic_miou']['scene_bootstrap_95_ci'][1]:+.4f}`); "
              "semantic f-mIoU "
              f"`{delta['semantic_fmiou']['macro_mean']:+.4f}` "
              f"(CI `{delta['semantic_fmiou']['scene_bootstrap_95_ci'][0]:+.4f}, {delta['semantic_fmiou']['scene_bootstrap_95_ci'][1]:+.4f}`)."]
    lines += ["", "## Audit", "",
              "The first launches failed at office0 frame 79 and office1 frame 89 "
              "because a native component could be retired between a deterministic "
              "trace key snapshot and history lookup. Commit `ac8b91d` makes the "
              "retired component contribute empty evidence, then all scenes were "
              "restarted from frame zero in new run roots. Failed artifacts remain under `/runs`.", ""]
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "integration_commit": "ac8b91d",
        "preset": "indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect",
        "current_runs": {scene: str(CURRENT[scene]) for scene in SCENES},
        "ovi_runs": {scene: str(OVI[scene]) for scene in SCENES},
        "bootstrap_seed": 20260904,
        "bootstrap_resamples": 20000,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
