#!/usr/bin/env python3
"""Generate the fixed seq08/100-frame v37 residual-surface report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0")
CURRENT = Path("/runs/semantickitti-v37-residual-surface-dev100-r2/seq08/seed-0")
INITIAL_CURRENT = Path("/runs/semantickitti-v37-residual-surface-dev100/seq08/seed-0")
RAYFRONTS = Path("/runs/semantickitti-rayfronts-80m-dev100/seq08")
OUTPUT = ROOT / "reports/latest/outdoor_v37_residual_surface"
EXPECTED_FRAMES = tuple(range(100))
CLASS_NAMES = (
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
    "pole", "traffic-sign",
)


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--current", type=Path, default=CURRENT)
    parser.add_argument("--initial-current", type=Path, default=INITIAL_CURRENT)
    parser.add_argument("--rayfronts", type=Path, default=RAYFRONTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args(argv)


def read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record(path: Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def tree_record(root: Path, pattern: str = "*.label") -> dict:
    root = Path(root).resolve()
    paths = sorted(root.glob(pattern))
    digest = hashlib.sha256()
    total = 0
    for path in paths:
        content = path.read_bytes()
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(content)
        total += len(content)
    return {
        "path": str(root), "pattern": pattern, "files": len(paths),
        "bytes": total, "sha256": digest.hexdigest(),
    }


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_artifact(expected: Mapping) -> None:
    path = Path(expected["path"])
    if "pattern" in expected:
        actual = tree_record(path, str(expected["pattern"]))
        for key in ("files", "bytes", "sha256"):
            if actual[key] != expected[key]:
                raise ValueError(f"artifact tree {key} mismatch: {path}")
        return
    if not path.is_file() or path.stat().st_size != int(expected["bytes"]):
        raise ValueError(f"artifact size/path mismatch: {path}")
    if sha(path) != expected["sha256"]:
        raise ValueError(f"artifact SHA mismatch: {path}")


def validate_run_cases(baseline: Path, current: Path, initial: Path, ray: Path) -> dict:
    baseline_manifest = read(baseline / "manifest.json")
    current_manifest = read(current / "manifest.json")
    initial_manifest = read(initial / "manifest.json")
    ray_manifest = read(ray / "manifest.json")
    for name, manifest in (("v34", baseline_manifest), ("v37-r2", current_manifest)):
        if (
            int(manifest.get("sequence", -1)) != 8
            or int(manifest.get("seed", -1)) != 0
            or tuple(manifest.get("selected_frames", ())) != EXPECTED_FRAMES
        ):
            raise ValueError(f"{name} is not the locked seq08 frames0:100 seed0 case")
        if manifest.get("failures"):
            raise ValueError(f"{name} has non-empty failures")
    if current_manifest.get("status") != "complete":
        raise ValueError("v37-r2 is not complete")
    if Path(current_manifest["source_run"]).resolve() != baseline.resolve():
        raise ValueError("v37-r2 does not reference the selected v34 source")
    for section in ("inputs", "outputs", "source_code"):
        for expected in current_manifest[section].values():
            if isinstance(expected, dict) and {"path", "bytes", "sha256"} <= set(expected):
                validate_artifact(expected)
    current_tree = tree_record(
        current / "official_predictions/gmmap/sequences/08/predictions"
    )
    if current_tree["sha256"] != current_manifest["outputs"]["official_predictions"]["sha256"]:
        raise ValueError("v37-r2 prediction-tree SHA mismatch")
    if current_tree["files"] != 100:
        raise ValueError("v37-r2 must contain 100 prediction files")
    initial_sha = initial_manifest["outputs"]["official_predictions"]["sha256"]
    if current_tree["sha256"] != initial_sha:
        raise ValueError("v37-r2 predictions differ from preserved initial v37 artifact")
    if current_manifest["primary_equivalence"].get("semantic_mismatches") != 0:
        raise ValueError("v37 primary equivalence failed")
    if current_manifest["primary_equivalence"].get("output_instance_mismatches") != 0:
        raise ValueError("v37 instance preservation failed")
    if (
        int(ray_manifest.get("sequence", -1)) != 8
        or int(ray_manifest.get("seed", -1)) != 0
        or tuple(ray_manifest.get("selected_frames", ())) != EXPECTED_FRAMES
        or float(ray_manifest.get("max_depth_m", -1)) != 80.0
        or float(ray_manifest.get("voxel_m", -1)) != 0.5
    ):
        raise ValueError("RayFronts is not the locked matched-range adapter case")
    if ray_manifest.get("failures"):
        raise ValueError("RayFronts has non-empty failures")
    return {
        "v34_manifest": baseline_manifest,
        "v37_manifest": current_manifest,
        "initial_v37_manifest": initial_manifest,
        "rayfronts_manifest": ray_manifest,
        "v37_prediction_tree": current_tree,
    }


def semantic_summary(payload: Mapping) -> dict:
    semantic = payload["semantic_official"]
    confusion = np.asarray(semantic["confusion"], np.int64)
    target = confusion[:, :19].sum(axis=0)
    correct = np.diag(confusion)[:19]
    unlabeled = confusion[-1, :19]
    wrong = target - correct - unlabeled
    return {
        "fixed19_miou": float(np.mean(semantic["class_iou"])),
        "gt_present_miou": float(semantic["miou"]),
        "fixed19_macc": float(np.mean(semantic["class_recall"])),
        "gt_present_macc": float(semantic["mean_accuracy"]),
        "frequency_weighted_iou": float(semantic["frequency_weighted_iou"]),
        "accuracy": float(semantic["accuracy"]),
        "coverage": float(payload["coverage_within_knn"]),
        "unlabeled_fraction": float(unlabeled.sum() / max(target.sum(), 1)),
        "class_iou": list(semantic["class_iou"]),
        "class_target": target.tolist(),
        "class_correct": correct.tolist(),
        "class_wrong": wrong.tolist(),
        "class_unlabeled": unlabeled.tolist(),
        "confusion": confusion.tolist(),
        "findanything_10m_fmiou": float(
            payload["semantic_findanything_reconstructed"]["frequency_weighted_iou"]
        ),
        "findanything_10m_miou_gt_present": float(
            payload["semantic_findanything_reconstructed"]["miou"]
        ),
    }


def instance_summary(payload: Mapping) -> dict:
    row = payload["instance_official_scan_macro"]
    return {
        "matched_instance_miou": float(row["matched_instance_miou"]),
        "f1_25": float(row["one_to_one_f1_25"]),
        "f1_50": float(row["one_to_one_f1_50"]),
        "f1_75": float(row["one_to_one_f1_75"]),
        "precision_25": float(row["one_to_one_precision25"]),
        "precision_50": float(row["one_to_one_precision50"]),
        "precision_75": float(row["one_to_one_precision75"]),
        "note": "scan-macro one-to-one F1 at fixed IoU thresholds; not PR-area AP",
    }


def range_summary(payload: Mapping) -> dict:
    result = {}
    for name in ("0-10m", "10-20m", "20-40m", "40-80m"):
        semantic = payload["multiscale_range"][name]["semantic"]
        result[name] = {
            "fixed19_miou": float(np.mean(semantic["class_iou"])),
            "gt_present_miou": float(semantic["miou"]),
            "frequency_weighted_iou": float(semantic["frequency_weighted_iou"]),
        }
    return result


def fill_transitions(before: Mapping, after: Mapping) -> dict:
    old = np.asarray(before["semantic_official"]["confusion"], np.int64)
    new = np.asarray(after["semantic_official"]["confusion"], np.int64)
    delta = new - old
    if np.any(delta[:19, :19] < 0) or np.any(delta[-1, :19] > 0):
        raise ValueError("v37 is not an unlabeled-only residual transition")
    filled = delta[:19, :19].sum(axis=1)
    correct = np.diag(delta)[:19]
    wrong = filled - correct
    removed_unknown = int(-delta[-1, :19].sum())
    if int(filled.sum()) != removed_unknown:
        raise ValueError("filled labels do not equal removed official unknowns")
    rows = []
    for index, name in enumerate(CLASS_NAMES):
        rows.append(
            {
                "class_id": index + 1,
                "class_name": name,
                "filled": int(filled[index]),
                "correct": int(correct[index]),
                "wrong": int(wrong[index]),
                "correct_fraction": (
                    float(correct[index] / filled[index]) if filled[index] else None
                ),
            }
        )
    return {
        "official_valid_filled": int(filled.sum()),
        "correct": int(correct.sum()),
        "wrong": int(wrong.sum()),
        "correct_fraction": float(correct.sum() / max(filled.sum(), 1)),
        "by_predicted_class": rows,
    }


def savefig(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plots(cases: Mapping, transitions: Mapping, timing: Mapping, output: Path) -> None:
    names = ("v34", "v37 residual", "RayFronts 80m adapter")
    semantic = [cases[name]["semantic"] for name in names]
    fields = (
        ("fixed19_miou", "fixed-19 mIoU"),
        ("frequency_weighted_iou", "frequency-weighted IoU"),
        ("accuracy", "point accuracy"),
        ("coverage", "0.5 m coverage"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for axis, (field, title) in zip(axes, fields):
        values = [row[field] for row in semantic]
        bars = axis.bar(np.arange(3), values, color=("#4c78a8", "#59a14f", "#9c755f"))
        axis.bar_label(bars, fmt="%.4f", fontsize=8)
        axis.set_xticks(np.arange(3), names, rotation=22, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("SemanticKITTI-08 frames 0--99, seed 0 — development only")
    fig.tight_layout()
    savefig(fig, output / "01_metrics.png")

    fig, axis = plt.subplots(figsize=(14, 5.5))
    x = np.arange(19)
    for name, marker in zip(names, ("o", "s", "x")):
        axis.plot(x, cases[name]["semantic"]["class_iou"], marker=marker, label=name)
    axis.set_xticks(x, CLASS_NAMES, rotation=35, ha="right")
    axis.set(ylabel="IoU", title="Official 19-class slots; absent-class zeros retained")
    axis.grid(alpha=.2)
    axis.legend()
    fig.tight_layout()
    savefig(fig, output / "02_class_iou.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for axis, name in zip(axes, ("v34", "v37 residual")):
        row = cases[name]["semantic"]
        target = np.asarray(row["class_target"], np.float64)
        correct = np.divide(row["class_correct"], target, out=np.zeros(19), where=target > 0)
        wrong = np.divide(row["class_wrong"], target, out=np.zeros(19), where=target > 0)
        missing = np.divide(row["class_unlabeled"], target, out=np.zeros(19), where=target > 0)
        axis.barh(x, correct, label="correct")
        axis.barh(x, wrong, left=correct, label="wrong class")
        axis.barh(x, missing, left=correct + wrong, label="unlabeled")
        axis.set_yticks(x, CLASS_NAMES)
        axis.set(xlim=(0, 1), xlabel="fraction of GT points", title=name)
        axis.grid(axis="x", alpha=.2)
    axes[1].legend()
    fig.tight_layout()
    savefig(fig, output / "03_correct_wrong_unlabeled.png")

    bins = ("0-10m", "10-20m", "20-40m", "40-80m")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, field, title in zip(
        axes,
        ("fixed19_miou", "frequency_weighted_iou"),
        ("fixed-19 mIoU by range", "frequency-weighted IoU by range"),
    ):
        for name in ("v34", "v37 residual"):
            axis.plot(bins, [cases[name]["range"][key][field] for key in bins], marker="o", label=name)
        axis.set_title(title)
        axis.grid(alpha=.2)
        axis.legend()
    fig.tight_layout()
    savefig(fig, output / "04_range.png")

    fill_rows = [row for row in transitions["by_predicted_class"] if row["filled"]]
    fig, axis = plt.subplots(figsize=(12, 5))
    labels = [row["class_name"] for row in fill_rows]
    correct = np.asarray([row["correct"] for row in fill_rows])
    wrong = np.asarray([row["wrong"] for row in fill_rows])
    pos = np.arange(len(fill_rows))
    axis.bar(pos, correct, label="correct fill")
    axis.bar(pos, wrong, bottom=correct, label="wrong fill")
    axis.set_xticks(pos, labels, rotation=35, ha="right")
    axis.set(ylabel="official-valid points", title="Residual additions by predicted class")
    axis.grid(axis="y", alpha=.2)
    axis.legend()
    fig.tight_layout()
    savefig(fig, output / "05_residual_fill_errors.png")

    labels = ("surface build", "index build", "primary/project", "residual/apply", "evaluation")
    values = (
        timing["residual_surface_build_s"],
        timing["residual_index_build_s"],
        timing["primary_projection"]["mean_s"],
        timing["residual_apply"]["mean_s"],
        timing["evaluation"]["mean_s"],
    )
    fig, axis = plt.subplots(figsize=(10, 4.5))
    bars = axis.bar(np.arange(len(labels)), values)
    axis.bar_label(bars, fmt="%.4fs", fontsize=8)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    axis.set(
        ylabel="seconds",
        title="Single CPU decode; export sampling/build and index once, other stages per-frame mean",
    )
    axis.grid(axis="y", alpha=.2)
    fig.tight_layout()
    savefig(fig, output / "06_cpu_timing.png")


def render_readme(
    output: Path,
    cases: Mapping,
    transitions: Mapping,
    timing: Mapping,
    surface_artifacts: Mapping,
) -> None:
    old = cases["v34"]["semantic"]
    new = cases["v37 residual"]["semantic"]
    ray = cases["RayFronts 80m adapter"]["semantic"]
    lines = [
        "# Outdoor v37 — residual-only dense semantic-parent surface",
        "",
        "This report is restricted to SemanticKITTI sequence 08, frames 0--99, seed 0. "
        "It is a development decode of the frozen v34 map, not a full-sequence, held-out, "
        "online-remapping, or official-server result.",
        "",
        "v37 retains every v34 primary winner and packed instance ID. Only a primary semantic "
        "0.5 m miss may query a denser 2-sigma tangent grid from an occupied parent that already "
        "has semantic evidence. It does not label the other unobserved occupied components, rerun "
        "the network, alter fitted geometry, change the evaluation mask, or tune a threshold.",
        "",
        "| condition | fixed-19 mIoU | GT-present mIoU | f-mIoU | accuracy | unlabeled | 0.5m coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("v34", "v37 residual", "RayFronts 80m adapter"):
        row = cases[name]["semantic"]
        lines.append(
            f"| {name} | {row['fixed19_miou']:.5f} | {row['gt_present_miou']:.5f} | "
            f"{row['frequency_weighted_iou']:.5f} | {row['accuracy']:.5f} | "
            f"{row['unlabeled_fraction']:.5f} | {row['coverage']:.5f} |"
        )
    lines += [
        "",
        f"v37 recovers {transitions['official_valid_filled']:,} official-valid unknown points: "
        f"{transitions['correct']:,} receive the GT class and {transitions['wrong']:,} receive a "
        f"different class ({transitions['correct_fraction']:.2%} correct among filled points). "
        f"The unlabeled fraction falls from {old['unlabeled_fraction']:.2%} to "
        f"{new['unlabeled_fraction']:.2%}, while fixed-19 mIoU changes "
        f"{old['fixed19_miou']:.5f}→{new['fixed19_miou']:.5f}.",
        f"The frozen primary surface has {surface_artifacts['primary_points']:,} samples; "
        f"the residual surface has {surface_artifacts['residual_points']:,} samples "
        f"({surface_artifacts['residual_npz_bytes']:,} compressed NPZ bytes). Across every scan "
        f"point, it queries {surface_artifacts['queried_scan_points']:,} primary misses and "
        f"recovers {surface_artifacts['recovered_scan_points']:,}; the smaller count above is the "
        "official-valid subset used by semantic evaluation.",
        "",
        "![Metric comparison](01_metrics.png)",
        "",
        f"The result remains below the matched-range RayFronts adapter in fixed-19 mIoU "
        f"({new['fixed19_miou']:.5f} vs {ray['fixed19_miou']:.5f}). RayFronts here is its pinned "
        "released semantic backend with the local SemanticKITTI 80 m dataset adapter, not a "
        "verified reproduction of a complete official system. Its connected-component instance "
        "IDs are pseudo-instances and are excluded from the instance comparison.",
        "",
        "| condition | instance mIoU | F1@IoU .25 | F1@IoU .50 | F1@IoU .75 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("v34", "v37 residual"):
        row = cases[name]["instance"]
        lines.append(
            f"| {name} | {row['matched_instance_miou']:.5f} | {row['f1_25']:.5f} | "
            f"{row['f1_50']:.5f} | {row['f1_75']:.5f} |"
        )
    lines += [
        "",
        "These are scan-macro one-to-one F1 values at fixed IoU thresholds, not area-under-PR AP. "
        "The instance rows are identical because v37 copies the packed v34 instance field.",
        "",
        "## Class, range, and fill diagnostics",
        "",
        "![Class IoU](02_class_iou.png)",
        "",
        "![Correct, wrong, and unlabeled fractions](03_correct_wrong_unlabeled.png)",
        "",
        "![Range diagnostics](04_range.png)",
        "",
        "![Residual fill errors](05_residual_fill_errors.png)",
        "",
        "## Negative result retained",
        "",
        f"On the reconstructed FindAnything front-camera/10 m support, f-mIoU changes "
        f"{old['findanything_10m_fmiou']:.6f}→{new['findanything_10m_fmiou']:.6f}. "
        "The small decrease is retained; the reconstructed mask is not substituted for the official full scan.",
        "",
        "## CPU timing scope",
        "",
        f"Residual surface export sampling/build: {timing['residual_surface_build_s']:.4f}s once; index build: "
        f"{timing['residual_index_build_s']:.4f}s once. Per-frame means are primary projection "
        f"{timing['primary_projection']['mean_s']:.4f}s, residual apply "
        f"{timing['residual_apply']['mean_s']:.4f}s, and evaluation "
        f"{timing['evaluation']['mean_s']:.4f}s. First-frame cold and remaining-frame means are "
        "stored in `scene_wise.json`. This single shared-host CPU decode excludes mapping, network "
        "inference, IO outside the timed sections, and therefore does not establish online or end-to-end FPS.",
        "",
        "![CPU stage timing](06_cpu_timing.png)",
        "",
        "## Fixed qualitative views",
        "",
        "Both views use v34's frozen occupied/free ellipsoids and local modes as the geometry source; "
        "only the point predictions differ. They are fixed frames, not advantage-selected crops.",
        "",
        "![Frame 0](qualitative/07_range_qualitative_frame000.png)",
        "",
        "![Frame 99](qualitative/07_range_qualitative_frame099.png)",
        "",
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 \\",
        "  python scripts/evaluate-outdoor-residual-surface-dev.py",
        "PYTHONPATH=src python scripts/generate-outdoor-v37-residual-report.py",
        "```",
        "",
        "The generator refuses non-08/non-0:100/non-seed0 cases, validates the v37 input/output/code "
        "hashes, verifies r2 predictions against the preserved initial v37 output, and checks the "
        "RayFronts 80 m/0.5 m case. `manifest.json` records every report input and output hash.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    baseline, current = args.baseline.resolve(), args.current.resolve()
    initial, ray_root = args.initial_current.resolve(), args.rayfronts.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    validation = validate_run_cases(baseline, current, initial, ray_root)
    baseline_payload = read(baseline / "scene_metrics.json")["gmmap"]
    current_payload = read(current / "scene_metrics.json")["gmmap"]
    ray_payload = read(ray_root / "evaluation/metrics.json")
    cases = {
        "v34": {
            "run": str(baseline), "semantic": semantic_summary(baseline_payload),
            "instance": instance_summary(baseline_payload),
            "range": range_summary(baseline_payload), "role": "frozen source",
        },
        "v37 residual": {
            "run": str(current), "semantic": semantic_summary(current_payload),
            "instance": instance_summary(current_payload),
            "range": range_summary(current_payload), "role": "offline residual decode",
        },
        "RayFronts 80m adapter": {
            "run": str(ray_root), "semantic": semantic_summary(ray_payload),
            "instance": None, "range": None,
            "role": "released semantic backend plus local dataset adapter; no native instance row",
        },
    }
    transitions = fill_transitions(baseline_payload, current_payload)
    timing = current_payload["offline_cpu_timing"]
    residual_path = current / "raw_predictions/residual_parent_surface.npz"
    surface_artifacts = {
        "primary_points": int(current_payload["surface_points"]),
        "residual_points": int(current_payload["residual_surface_points"]),
        "residual_npz_bytes": residual_path.stat().st_size,
        "residual_npz_sha256": sha(residual_path),
        "queried_scan_points": int(current_payload["residual"]["queried"]),
        "recovered_scan_points": int(current_payload["residual"]["recovered"]),
    }
    scene = {
        "schema_version": 1,
        "scope": "SemanticKITTI seq08 frames0:100 seed0 development, retrospective final-map decode",
        "metric_scope": {
            "fixed19_miou": "mean of all 19 official class IoUs including absent-class zeros",
            "gt_present_miou": "repository semantic_official.miou over GT-present classes",
            "instance_f1": "one-to-one scan-macro F1 at a fixed IoU threshold; not PR-area AP",
            "findanything": "locally reconstructed front-camera/10m support",
        },
        "cases": cases,
        "v37_minus_v34": {
            key: cases["v37 residual"]["semantic"][key] - cases["v34"]["semantic"][key]
            for key in (
                "fixed19_miou", "gt_present_miou", "frequency_weighted_iou",
                "accuracy", "coverage", "unlabeled_fraction", "findanything_10m_fmiou",
            )
        },
        "residual_fill": transitions,
        "surface_artifacts": surface_artifacts,
        "offline_cpu_timing": timing,
        "failures": {"v34": [], "v37 residual": [], "RayFronts adapter": []},
        "uncertainty": (
            "One development sequence and seed: cross-scene variance, seed standard deviation, "
            "and generalizable bootstrap confidence intervals are not estimable."
        ),
    }
    write_json(output / "scene_wise.json", scene)
    aggregate = {
        "schema_version": 1,
        "development_scenes": 1,
        "seeds": [0],
        "aggregate_equals_single_scene": True,
        "metrics": {
            name: {
                "semantic": row["semantic"], "instance": row["instance"]
            }
            for name, row in cases.items()
        },
        "v37_minus_v34": scene["v37_minus_v34"],
        "residual_fill": transitions,
        "surface_artifacts": surface_artifacts,
        "range": {
            name: row["range"] for name, row in cases.items() if row["range"] is not None
        },
        "offline_cpu_timing": timing,
        "failures": scene["failures"],
        "uncertainty": scene["uncertainty"],
    }
    write_json(output / "aggregate.json", aggregate)
    plots(cases, transitions, timing, output)
    qualitative = output / "qualitative"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/visualize-outdoor-range-evidence.py"),
            "--baseline", str(baseline),
            "--current", str(current),
            "--geometry-source", str(baseline),
            "--baseline-name", "v34 primary",
            "--current-name", "v37 residual",
            "--output", str(qualitative),
        ],
        cwd=ROOT,
        check=True,
    )
    render_readme(output, cases, transitions, timing, surface_artifacts)
    input_files = {
        "v34_manifest": baseline / "manifest.json",
        "v34_scene_metrics": baseline / "scene_metrics.json",
        "v37_manifest": current / "manifest.json",
        "v37_scene_metrics": current / "scene_metrics.json",
        "v37_residual_surface": current / "raw_predictions/residual_parent_surface.npz",
        "initial_v37_manifest": initial / "manifest.json",
        "rayfronts_manifest": ray_root / "manifest.json",
        "rayfronts_metrics": ray_root / "evaluation/metrics.json",
        "rayfronts_surface": ray_root / "rayfronts_surface.npz",
        "generator": Path(__file__),
        "visualizer": ROOT / "scripts/visualize-outdoor-range-evidence.py",
    }
    output_files = sorted(
        path for path in output.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "selected_case": {"sequence": 8, "frames": list(EXPECTED_FRAMES), "seed": 0},
        "validation": {
            "v37_primary_semantic_mismatches": validation["v37_manifest"]["primary_equivalence"]["semantic_mismatches"],
            "v37_output_instance_mismatches": validation["v37_manifest"]["primary_equivalence"]["output_instance_mismatches"],
            "r2_matches_initial_prediction_sha256": validation["v37_prediction_tree"]["sha256"],
            "rayfronts_max_depth_m": validation["rayfronts_manifest"]["max_depth_m"],
            "rayfronts_voxel_m": validation["rayfronts_manifest"]["voxel_m"],
        },
        "inputs": {name: record(path) for name, path in input_files.items()},
        "outputs": {
            str(path.relative_to(output)): record(path) for path in output_files
        },
        "failures": [],
    }
    write_json(output / "manifest.json", manifest)
    print(output)


if __name__ == "__main__":
    main()
