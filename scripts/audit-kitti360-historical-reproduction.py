#!/usr/bin/env python3
"""Reproduce historical-v22 provenance and isolate projection-distance effects.

No fitting, network inference, label tuning or GT-fed mapping occurs here.
The 0.5 m condition is an explicit sensitivity diagnostic, NOT a new benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/data/external/kitti360Scripts"]
from gmmapro.evaluation.kitti360 import (  # noqa: E402
    discover_windows, read_window_points, write_ground_truth_list, _row_majority,
)
from gmmapro.outdoor.kitti360 import Kitti360Dataset, Kitti360DatasetConfig  # noqa: E402


def load(path):
    return json.loads(Path(path).read_text())


def finite_json(value):
    """Official absent/ignored-class NaNs become null, never a fake zero IoU."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def record(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def compare_arrays(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"archive schema changed: {first}")
        return {key: bool(a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]))
                for key in a.files}


def official_scores(run):
    sem = load(run / "official_predictions/gmmap/semantic/static/eval/resultPixelLevelSemanticLabeling.json")
    ins = load(run / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json")["averages"]
    return {"semantic_miou": sem["averageScoreClasses"], "category_miou": sem["averageScoreCategories"],
            "AP25": ins["allAp25%"], "AP50": ins["allAp50%"], "AP50_to_95": ins["allAp"],
            "per_class_semantic_iou": sem["classScores"]}


def projection_labels(neighbor_labels, distances, radius):
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("projection radius must be positive and finite")
    return _row_majority(neighbor_labels, distances <= radius, default=0).astype(np.uint8)


def main(args):
    if args.output.exists() or (args.report.exists() and any(args.report.iterdir())):
        raise FileExistsError("use new output/report paths; original artifacts are immutable")
    old, new = args.original, args.reproduced
    a, b = [load(p / "manifest.json") for p in (old, new)]
    for key in ("selected_frames", "prediction_cache_fingerprint", "eval_k", "eval_max_distance_m",
                "official_eval_windows", "gmmap_cuda"):
        if a[key] != b[key]:
            raise ValueError(f"frozen reproduction contract differs: {key}")
    ac, bc = [m["effective_gaussian_semantic_config"] for m in (a, b)]
    changed = {key: [value, bc.get(key)] for key, value in ac.items() if value != bc.get(key)}
    if changed:
        raise ValueError(f"existing runtime controls changed: {changed}")
    exact = {name: compare_arrays(old / name, new / name) for name in (
        "raw_predictions/gmmap.npz", "raw_predictions/gmmap_official_surface.npz",
        "raw_predictions/gmmap_ellipsoids.npz", "maps/gmmap/semantic_table.npz")}
    if not all(all(values.values()) for values in exact.values()):
        raise ValueError("historical output arrays were not reproduced exactly")
    result = {"schema": "outdoor-historical-reproduction-v1", "status": "running", "failures": [],
              "scope": "KITTI-360 sequence0000, 87 selected development frames, four static windows, seed0",
              "original": record(old / "manifest.json"), "reproduced": record(new / "manifest.json"),
              "new_default_fields": {key: value for key, value in bc.items() if key not in ac},
              "exact_arrays": exact, "old_scores": official_scores(old), "new_scores": official_scores(new),
              "sensitivity_not_a_new_headline": True, "projection_k": a["eval_k"],
              "surface_export": args.surface_export,
              "source_code": record(__file__), "seed_std": None, "scene_bootstrap_ci": None,
              "uncertainty_note": "One development drive/seed; overlapping windows are not independent scenes."}
    if result["old_scores"] != result["new_scores"]:
        raise ValueError("official scores were not reproduced")
    args.output.mkdir(parents=True)
    args.report.mkdir(parents=True, exist_ok=True)
    try:
        dataset = Kitti360Dataset(Kitti360DatasetConfig(root=args.dataset_root, start=0, end=1100, step=11))
        frames = load(old / "summary.json")["frames"]
        counts = np.asarray([f["valid_depth_pixels"] for f in frames])
        pixels = int(np.prod(dataset.image_size))
        result["input_density"] = {"source": "camera-projected sparse Velodyne, no dense depth",
            "height_width": list(dataset.image_size), "valid_pixels_mean": float(counts.mean()),
            "valid_fraction_mean": float(counts.mean() / pixels),
            "per_frame": [{"frame_id": f["frame_id"], "valid_pixels": f["valid_depth_pixels"]} for f in frames]}
        if args.surface_export in ("protocol", "raw"):
            surface_file = ("gmmap_official_surface.npz" if args.surface_export == "protocol" else "gmmap.npz")
            surface_path = new / "raw_predictions" / surface_file
            frozen_prediction_dir = old / "official_predictions/gmmap/semantic/static"
        else:
            baseline = Path("/runs/kitti360-baselines-seq0000-v1") / args.surface_export
            surface_path = baseline / "raw_predictions.npz"
            frozen_prediction_dir = baseline / "official_predictions/semantic"
            result["baseline_manifest"] = record(baseline / "manifest.json")
        with np.load(surface_path, allow_pickle=False) as surface:
            xyz, labels = surface["xyz"].copy(), surface["labels"].copy()
        result["surface_points"] = len(xyz)
        result["surface_artifact"] = record(surface_path)
        tree = cKDTree(xyz)
        windows = [w for w in discover_windows(args.dataset_root) if w.kind == "static"
                   and w.relative_path in a["official_eval_windows"]]
        if len(windows) != 4:
            raise ValueError("expected all four historical static windows")
        result["windows"] = []
        radii = (0.5, 2.0)
        for radius in radii:
            (args.output / f"radius-{radius:g}").mkdir()
        for window in windows:
            gt = read_window_points(window.path)
            distances, indices = tree.query(gt["xyz"], k=int(a["eval_k"]))
            adjacent = labels[indices]
            row = {"window": window.relative_path, "points": len(gt["xyz"]), "projection": {}}
            for radius in radii:
                predicted = projection_labels(adjacent, distances, radius)
                if radius == 2.0 and args.surface_export != "raw":
                    frozen = np.load(frozen_prediction_dir / f"{window.prediction_stem}.npy")
                    if not np.array_equal(predicted, frozen):
                        raise ValueError("2 m projection must match frozen official prediction exactly")
                np.save(args.output / f"radius-{radius:g}/{window.prediction_stem}.npy", predicted)
                row["projection"][str(radius)] = {"nonzero_fraction_all_gt_points": float(np.mean(predicted != 0)),
                    "within_support_fraction_all_gt_points": float(np.mean(distances[:, 0] <= radius))}
            result["windows"].append(row)
        result["projection_sensitivity"] = {}
        for radius in radii:
            directory = args.output / f"radius-{radius:g}"
            gt_list = write_ground_truth_list(windows, directory / "ground_truth_windows.txt")
            command = [sys.executable, str(ROOT / "scripts/run-kitti360-official-semantic-eval.py"),
                "--dataset-root", str(args.dataset_root), "--predictions-root", str(directory),
                "--ground-truth-list", str(gt_list), "--export-dir", str(directory / "eval"), "--quiet"]
            with (directory / "evaluation.log").open("w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            score = load(directory / "eval/resultPixelLevelSemanticLabeling.json")
            result["projection_sensitivity"][str(radius)] = {"semantic_miou": score["averageScoreClasses"],
                "category_miou": score["averageScoreCategories"], "per_class_iou": score["classScores"],
                "finite_class_count": int(sum(np.isfinite(v) for v in score["classScores"].values())),
                "evaluator_output": record(directory / "eval/resultPixelLevelSemanticLabeling.json")}
        result["status"] = "complete"
    except Exception as error:
        result.update(status="failed", failures=[{"type": type(error).__name__, "message": str(error)}])
        raise
    finally:
        result = finite_json(result)
        (args.output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    shutil.copy2(args.output / "audit.json", args.report / "audit.json")
    make_report(args.report, result)
    print(json.dumps({"status": result["status"], "density": result["input_density"]["valid_fraction_mean"],
                      "scores": result["new_scores"], "projection": result["projection_sensitivity"]}, indent=2))


def make_report(directory, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = result["projection_sensitivity"]
    classes = sorted(c for c, value in p["2.0"]["per_class_iou"].items() if value is not None)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    y = np.arange(len(classes))
    for i, radius in enumerate(("0.5", "2.0")):
        axes[0].barh(y + (i - .5) * .35, [p[radius]["per_class_iou"][c] for c in classes],
                     height=.35, label=f"{radius} m, frozen {result['surface_export']} export")
    axes[0].set_yticks(y, classes); axes[0].set_xlabel("Official class IoU, projection sensitivity only")
    axes[0].legend(fontsize=8)
    rows = result["input_density"]["per_frame"]
    pixels = np.prod(result["input_density"]["height_width"])
    axes[1].plot([r["frame_id"] for r in rows], [100 * r["valid_pixels"] / pixels for r in rows])
    axes[1].set_xlabel("KITTI-360 frame ID"); axes[1].set_ylabel("Valid projected depth pixels [%]")
    axes[1].set_title("Historical v22 used SPARSE input, not dense depth")
    fig.tight_layout(); fig.savefig(directory / "density_and_projection.png", dpi=160); plt.close(fig)
    if result.get("surface_export", "protocol") == "protocol":
        source = ROOT / "reports/latest/outdoor_kitti360_v21_instance_dev/window_0000_0000000002_0000000385.png"
        shutil.copy2(source, directory / "historical_ellipsoids.png")
        (directory / "figure_sources.json").write_text(json.dumps({"historical_ellipsoids.png": record(source)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("/runs/kitti360-v22-instance-dev/appearance-selected-clean/seq0000/seed-0"))
    parser.add_argument("--reproduced", type=Path, default=Path("/runs/kitti360-v22-current-code-repro-20260911/seq0000/seed-0"))
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--surface-export", choices=("protocol", "raw", "rayfronts", "naclip_3d", "ovi_sparse_adapter_eval"), default="protocol")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    main(parser.parse_args())
