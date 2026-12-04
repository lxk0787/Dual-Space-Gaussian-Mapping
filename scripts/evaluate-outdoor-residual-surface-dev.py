#!/usr/bin/env python3
"""Evaluate the frozen v34 map with a residual-only dense-parent surface.

This development evaluator never reruns mapping or a semantic network.  It
first reproduces every saved v34 semantic scan prediction from the persisted
primary surface, then lets the residual projector fill only primary 0.5 m
misses from occupied parents that already carry semantic evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(
    "/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0"
)
DEFAULT_OUTPUT_ROOT = Path("/runs/semantickitti-v37-residual-surface-dev100-r2")
EXPECTED_FRAMES = tuple(range(100))
SEQUENCE = 8
SEED = 0
SPACING_M = 0.5
EXTENT_SIGMA = 2.0
MAX_DISTANCE_M = 0.5
MAX_SAMPLES_PER_COMPONENT = 1_000_000
THING_RAW_IDS = (10, 11, 15, 18, 20, 30, 31, 32)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args(argv)


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def tree_record(root: Path, pattern: str) -> dict:
    root = Path(root).resolve()
    paths = sorted(path for path in root.glob(pattern) if path.is_file())
    digest = hashlib.sha256()
    total = 0
    for path in paths:
        relative = path.relative_to(root).as_posix()
        content = path.read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(content)
        total += len(content)
    return {
        "path": str(root),
        "pattern": pattern,
        "files": len(paths),
        "bytes": total,
        "sha256": digest.hexdigest(),
    }


def selected_files_record(paths: Sequence[Path], root: Path) -> dict:
    root = Path(root).resolve()
    paths = [Path(path).resolve() for path in paths]
    digest = hashlib.sha256()
    total = 0
    for path in paths:
        relative = path.relative_to(root).as_posix()
        content = path.read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(content)
        total += len(content)
    return {
        "root": str(root),
        "files": len(paths),
        "bytes": total,
        "sha256": digest.hexdigest(),
    }


def git_snapshot(root: Path) -> dict:
    def run(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "submodules": run("submodule", "status", "--recursive").splitlines(),
        "dirty_paths": run("status", "--short").splitlines(),
    }


def timing_summary(values: Sequence[float]) -> dict:
    values = np.asarray(values, np.float64)
    if not len(values):
        return {"frames": 0, "total_s": 0.0}
    return {
        "frames": int(len(values)),
        "total_s": float(values.sum()),
        "mean_s": float(values.mean()),
        "p50_s": float(np.percentile(values, 50)),
        "p95_s": float(np.percentile(values, 95)),
        "first_frame_cold_s": float(values[0]),
        "remaining_frames_mean_s": (
            float(values[1:].mean()) if len(values) > 1 else None
        ),
        "per_frame_s": values.tolist(),
    }


def validate_output_destination(source: Path, output: Path) -> None:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("source and output directories must not overlap")
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete":
            raise FileExistsError(f"refusing to overwrite completed run: {output}")


def validate_source(source: Path) -> tuple[dict, dict]:
    source = Path(source).resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    resolved = json.loads((source / "resolved_config.json").read_text(encoding="utf-8"))
    selected = tuple(int(value) for value in manifest.get("selected_frames", ()))
    if int(manifest.get("sequence", -1)) != SEQUENCE:
        raise ValueError("source must be SemanticKITTI sequence 08")
    if int(manifest.get("seed", -1)) != SEED:
        raise ValueError("source must be seed 0")
    if selected != EXPECTED_FRAMES:
        raise ValueError("source must contain exactly frames 0:100:1")
    if manifest.get("failures"):
        raise ValueError("source manifest contains non-empty failures")
    if not str(resolved.get("condition", "")).startswith("v34 "):
        raise ValueError("source resolved condition must be v34")
    dataset = resolved.get("dataset", {})
    evaluation = resolved.get("evaluation", {})
    gmmap = resolved.get("gmmap", {})
    locked = {
        "dataset_max_depth_m": float(dataset.get("max_depth_m", -1.0)),
        "official_max_distance_m": float(evaluation.get("official_max_distance_m", -1.0)),
        "surface_sample_spacing_m": float(gmmap.get("surface_sample_spacing_m", -1.0)),
        "surface_extent_sigma": float(gmmap.get("surface_extent_sigma", -1.0)),
        "surface_dominant_support": str(gmmap.get("surface_dominant_support", "")),
    }
    expected = {
        "dataset_max_depth_m": 80.0,
        "official_max_distance_m": MAX_DISTANCE_M,
        "surface_sample_spacing_m": SPACING_M,
        "surface_extent_sigma": EXTENT_SIGMA,
        "surface_dominant_support": "native_parent",
    }
    if locked != expected:
        raise ValueError(f"source protocol differs from locked v37 input: {locked!r}")
    required = (
        source / "raw_predictions/gmmap.npz",
        source / "raw_predictions/gmmap_ellipsoids.npz",
        source / "scene_metrics.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing frozen v34 artifacts: " + ", ".join(missing))
    return manifest, resolved


def aggregate_protocol(rows: Sequence[Mapping], class_count: int) -> dict:
    from gmmapro.evaluation.semantic_kitti import semantic_metrics_from_confusion

    confusion = np.zeros((class_count + 1, class_count + 1), np.int64)
    for row in rows:
        confusion += np.asarray(row["confusion"], np.int64)
    return semantic_metrics_from_confusion(confusion, class_count=class_count)


def add_fixed_class_metrics(summary: Mapping, class_count: int) -> dict:
    """Expose fixed-vocabulary means separately from GT-present repo metrics."""
    result = dict(summary)
    iou = np.asarray(result["class_iou"], np.float64)[:class_count]
    recall = np.asarray(result["class_recall"], np.float64)[:class_count]
    if len(iou) != class_count or len(recall) != class_count:
        raise ValueError("semantic summary does not contain the fixed vocabulary")
    result["fixed_class_miou"] = float(np.mean(iou))
    result["fixed_class_mean_accuracy"] = float(np.mean(recall))
    result["gt_present_miou"] = float(result["miou"])
    result["gt_present_mean_accuracy"] = float(result["mean_accuracy"])
    return result


def aggregate_instance_rows(rows: Sequence[Mapping]) -> dict:
    metric_keys = tuple(rows[0]["metrics"]) if rows else ()
    result = {
        key: float(np.mean([row["metrics"][key] for row in rows]))
        for key in metric_keys
    }
    result.update(
        {
            "matched_instance_miou": (
                float(np.mean([row["matched_instance_miou"] for row in rows]))
                if rows
                else 0.0
            ),
            "scan_macro_gt_instances": (
                float(np.mean([row["num_gt_instances"] for row in rows]))
                if rows
                else 0.0
            ),
            "scan_macro_predicted_instances": (
                float(np.mean([row["num_predicted_instances"] for row in rows]))
                if rows
                else 0.0
            ),
            "evaluated_points": int(sum(row["evaluated_points"] for row in rows)),
            "thing_points": int(sum(row["thing_points"] for row in rows)),
        }
    )
    return result


def render_readme(output: Path, source: Path, result: Mapping, manifest: Mapping) -> None:
    current = result["gmmap"]
    before = json.loads((source / "scene_metrics.json").read_text(encoding="utf-8"))["gmmap"]
    lines = [
        "# SemanticKITTI v37 residual-surface development result",
        "",
        "This is a deterministic offline decode of the frozen v34 sequence-08 frames 0--99 map. "
        "It is a development result, not a full-sequence or held-out result.",
        "",
        "The fallback is queried only where the persisted primary semantic surface has no neighbor "
        "within 0.5 m. It uses only occupied native parents that already have semantic evidence, "
        "keeps the v34 instance field bitwise unchanged, and does not infer labels for unobserved "
        "occupied parents. Ground truth is used only after predictions are frozen for evaluation.",
        "",
        "The repository's `semantic_official.miou` is a GT-present class mean. The fixed-19 "
        "column below explicitly averages all 19 official class slots, including absent classes.",
        "",
        "| condition | fixed-19 mIoU | GT-present mIoU | fwIoU | accuracy | 0.5 m coverage |",
        "|---|---:|---:|---:|---:|---:|",
        f"| v34 primary | {float(np.mean(before['semantic_official']['class_iou'])):.6f} | "
        f"{before['semantic_official']['miou']:.6f} | "
        f"{before['semantic_official']['frequency_weighted_iou']:.6f} | "
        f"{before['semantic_official']['accuracy']:.6f} | {before['coverage_within_knn']:.6f} |",
        f"| v37 residual | {current['semantic_official']['fixed_class_miou']:.6f} | "
        f"{current['semantic_official']['gt_present_miou']:.6f} | "
        f"{current['semantic_official']['frequency_weighted_iou']:.6f} | "
        f"{current['semantic_official']['accuracy']:.6f} | {current['coverage_within_knn']:.6f} |",
        "",
        f"Residual queries: {current['residual']['queried']:,}; recovered: "
        f"{current['residual']['recovered']:,}. Primary semantic equivalence mismatches: "
        f"{manifest['primary_equivalence']['semantic_mismatches']}.",
        "",
        "The reconstructed FindAnything mask remains front-camera and 10 m; official support remains "
        "the full scan, with fixed-19 and GT-present semantic means named separately. The same unchanged packed instance IDs are evaluated both with and "
        "without semantic-category gating. No official full-sequence script is run for this 100-frame subset.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> dict:
    source = args.source_run.resolve()
    output = args.output_root.resolve() / "seq08" / "seed-0"
    validate_output_destination(source, output)
    output.mkdir(parents=True, exist_ok=True)
    source_manifest, source_config = validate_source(source)

    sys.path.insert(0, str(ROOT / "src"))
    from gmmapro.evaluation.outdoor_continuous import (
        DEFAULT_RANGE_BINS_M,
        range_bin_masks,
        range_curve_summary,
    )
    from gmmapro.evaluation.semantic_kitti import (
        FINDANYTHING_RAW_CLASSES,
        SemanticKittiProtocol,
        SurfaceScanProjector,
        evaluate_instance_arrays,
        evaluate_semantic_arrays,
        protocol_point_mask,
        write_scan_prediction,
    )
    from gmmapro.outdoor.residual_surface import (
        ResidualSemanticProjector,
        build_residual_parent_surface,
    )
    from gmmapro.outdoor.semantic_kitti import (
        SemanticKittiDataset,
        SemanticKittiDatasetConfig,
        unpack_panoptic_labels,
    )

    dataset = SemanticKittiDataset(
        SemanticKittiDatasetConfig(
            root=args.dataset_root,
            sequence=SEQUENCE,
            start=0,
            end=100,
            step=1,
            max_depth_m=80.0,
            require_images=False,
        )
    )
    if tuple(dataset.selected_indices()) != EXPECTED_FRAMES:
        raise ValueError("dataset does not expose exactly the locked frames 0:100:1")

    primary_path = source / "raw_predictions/gmmap.npz"
    ellipsoid_path = source / "raw_predictions/gmmap_ellipsoids.npz"
    with np.load(primary_path, allow_pickle=False) as archive:
        primary_surface = {
            "xyz": np.asarray(archive["xyz"], np.float32),
            "labels": np.asarray(archive["labels"], np.uint16),
            "instance_ids": np.asarray(archive["instance_ids"], np.uint32),
        }
    with np.load(ellipsoid_path, allow_pickle=False) as archive:
        ellipsoids = {key: np.asarray(archive[key]) for key in archive.files}
    started = time.perf_counter()
    residual_surface = build_residual_parent_surface(
        ellipsoids,
        spacing_m=SPACING_M,
        extent_sigma=EXTENT_SIGMA,
        max_samples_per_component=MAX_SAMPLES_PER_COMPONENT,
    )
    residual_surface_build_s = time.perf_counter() - started
    residual_path = output / "raw_predictions/residual_parent_surface.npz"
    residual_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(residual_path, **residual_surface)

    primary_projector = SurfaceScanProjector(
        primary_surface["xyz"],
        primary_surface["labels"],
        primary_surface["instance_ids"],
    )
    started = time.perf_counter()
    residual_projector = ResidualSemanticProjector(residual_surface)
    residual_index_build_s = time.perf_counter() - started
    prediction_dir = (
        output / "official_predictions/gmmap/sequences/08/predictions"
    )
    metric_dir = output / "metrics/gmmap"
    official_rows, paper_rows = [], []
    official_instance_rows, paper_instance_rows = [], []
    official_category_rows, paper_category_rows = [], []
    range_names = tuple(name for name, _ in range_bin_masks(np.empty(0)))
    range_semantic_rows = {name: [] for name in range_names}
    range_instance_rows = {name: [] for name in range_names}
    range_category_rows = {name: [] for name in range_names}
    primary_coverage, residual_coverage = [], []
    total_queries = total_recovered = checked = mismatches = 0
    output_instance_mismatches = 0
    primary_projection_times = []
    residual_projection_times = []
    evaluation_times = []
    paper_depth_m = float(source_config["evaluation"].get("findanything_max_depth_m", 10.0))
    official_protocol = SemanticKittiProtocol("official")
    paper_protocol = SemanticKittiProtocol(
        "findanything_reconstructed", max_depth_m=paper_depth_m
    )

    for frame_id in EXPECTED_FRAMES:
        scan = dataset.read_scan(frame_id)
        world = dataset.scan_world_points(frame_id, scan)
        started = time.perf_counter()
        primary_semantic, _, primary_distance = primary_projector.project(
            world, max_distance_m=MAX_DISTANCE_M
        )
        primary_projection_times.append(time.perf_counter() - started)
        source_packed = np.fromfile(
            source
            / f"official_predictions/gmmap/sequences/08/predictions/{frame_id:06d}.label",
            dtype=np.uint32,
        )
        source_semantic, source_instance = unpack_panoptic_labels(source_packed)
        if len(source_semantic) != len(scan):
            raise ValueError(f"source prediction length mismatch for frame {frame_id}")
        frame_mismatches = int(np.count_nonzero(primary_semantic != source_semantic))
        checked += len(scan)
        mismatches += frame_mismatches
        if frame_mismatches:
            raise ValueError(
                f"primary surface does not reproduce saved semantic frame {frame_id}: "
                f"{frame_mismatches} mismatches"
            )
        started = time.perf_counter()
        semantic, distance, diagnostics = residual_projector.apply(
            world,
            primary_semantic,
            primary_distance,
            max_distance_m=MAX_DISTANCE_M,
        )
        residual_projection_times.append(time.perf_counter() - started)
        semantic = np.asarray(semantic, np.uint16)
        distance = np.asarray(distance, np.float32)
        if semantic.shape != source_semantic.shape or distance.shape != primary_distance.shape:
            raise ValueError("residual projector returned arrays with invalid shape")
        protected = ~((primary_semantic == 0) & (primary_distance > MAX_DISTANCE_M))
        if not np.array_equal(semantic[protected], primary_semantic[protected]):
            raise ValueError("residual projector changed a protected primary prediction")
        changed = (semantic != primary_semantic)
        if np.any(changed & (semantic == 0)):
            raise ValueError("residual projector erased a primary label")
        queried = int(diagnostics["queried"])
        recovered = int(diagnostics["recovered"])
        if queried != int(np.count_nonzero(~protected)):
            raise ValueError("residual queried count does not match the locked miss gate")
        if recovered != int(np.count_nonzero(changed)):
            raise ValueError("residual recovered count does not match changed predictions")
        total_queries += queried
        total_recovered += recovered
        prediction_path = prediction_dir / f"{frame_id:06d}.label"
        write_scan_prediction(prediction_path, semantic, source_instance)
        written_semantic, written_instance = unpack_panoptic_labels(
            np.fromfile(prediction_path, dtype=np.uint32)
        )
        if not np.array_equal(written_semantic, semantic):
            raise ValueError(f"written semantic prediction changed at frame {frame_id}")
        frame_instance_mismatches = int(
            np.count_nonzero(written_instance != source_instance)
        )
        output_instance_mismatches += frame_instance_mismatches
        if frame_instance_mismatches:
            raise ValueError(
                f"residual decode changed {frame_instance_mismatches} instance IDs "
                f"at frame {frame_id}"
            )

        started = time.perf_counter()
        gt_semantic, gt_instance = unpack_panoptic_labels(
            dataset.read_packed_labels(frame_id)
        )
        official_mask = protocol_point_mask(
            gt_semantic, None, None, None, official_protocol
        )
        paper_mask = protocol_point_mask(
            gt_semantic,
            dataset.scan_camera_points(scan),
            dataset.intrinsics,
            dataset.image_size,
            paper_protocol,
        )
        official_rows.append(
            evaluate_semantic_arrays(
                semantic, gt_semantic, official_mask, official_protocol
            )
        )
        paper_rows.append(
            evaluate_semantic_arrays(semantic, gt_semantic, paper_mask, paper_protocol)
        )
        official_instance_rows.append(
            evaluate_instance_arrays(
                semantic,
                source_instance,
                gt_semantic,
                gt_instance,
                official_mask,
                official_protocol,
                thing_raw_ids=THING_RAW_IDS,
                minimum_region_vertices=50,
            )
        )
        official_category_rows.append(
            evaluate_instance_arrays(
                semantic,
                source_instance,
                gt_semantic,
                gt_instance,
                official_mask,
                official_protocol,
                thing_raw_ids=THING_RAW_IDS,
                minimum_region_vertices=50,
                gate_prediction_by_semantic=False,
            )
        )
        paper_instance_rows.append(
            evaluate_instance_arrays(
                semantic,
                source_instance,
                gt_semantic,
                gt_instance,
                paper_mask,
                paper_protocol,
                thing_raw_ids=THING_RAW_IDS,
                minimum_region_vertices=50,
            )
        )
        paper_category_rows.append(
            evaluate_instance_arrays(
                semantic,
                source_instance,
                gt_semantic,
                gt_instance,
                paper_mask,
                paper_protocol,
                thing_raw_ids=THING_RAW_IDS,
                minimum_region_vertices=50,
                gate_prediction_by_semantic=False,
            )
        )
        scan_ranges = np.linalg.norm(np.asarray(scan[:, :3], np.float64), axis=1)
        for range_name, range_mask in range_bin_masks(scan_ranges):
            evaluation_mask = official_mask & range_mask
            range_semantic_rows[range_name].append(
                evaluate_semantic_arrays(
                    semantic, gt_semantic, evaluation_mask, official_protocol
                )
            )
            range_instance_rows[range_name].append(
                evaluate_instance_arrays(
                    semantic,
                    source_instance,
                    gt_semantic,
                    gt_instance,
                    evaluation_mask,
                    official_protocol,
                    thing_raw_ids=THING_RAW_IDS,
                    minimum_region_vertices=50,
                )
            )
            range_category_rows[range_name].append(
                evaluate_instance_arrays(
                    semantic,
                    source_instance,
                    gt_semantic,
                    gt_instance,
                    evaluation_mask,
                    official_protocol,
                    thing_raw_ids=THING_RAW_IDS,
                    minimum_region_vertices=50,
                    gate_prediction_by_semantic=False,
                )
            )
        primary_coverage.append(float(np.mean(primary_distance <= MAX_DISTANCE_M)))
        residual_coverage.append(float(np.mean(distance <= MAX_DISTANCE_M)))
        evaluation_times.append(time.perf_counter() - started)

    range_summary = {
        name: {
            "semantic": add_fixed_class_metrics(
                aggregate_protocol(range_semantic_rows[name], 19), 19
            ),
            "instance": aggregate_instance_rows(range_instance_rows[name]),
            "instance_category_agnostic": aggregate_instance_rows(
                range_category_rows[name]
            ),
        }
        for name in range_names
    }
    range_summary["curve"] = {
        "semantic_fixed19_miou": range_curve_summary(
            [
                range_summary[name]["semantic"]["fixed_class_miou"]
                for name in range_names
            ],
            DEFAULT_RANGE_BINS_M,
        ),
        "semantic_gt_present_miou": range_curve_summary(
            [range_summary[name]["semantic"]["miou"] for name in range_names],
            DEFAULT_RANGE_BINS_M,
        ),
        "semantic_fmiou": range_curve_summary(
            [
                range_summary[name]["semantic"]["frequency_weighted_iou"]
                for name in range_names
            ],
            DEFAULT_RANGE_BINS_M,
        ),
        "instance_f1_25": range_curve_summary(
            [
                range_summary[name]["instance"].get("one_to_one_f1_25", 0.0)
                for name in range_names
            ],
            DEFAULT_RANGE_BINS_M,
        ),
        "instance_f1_50": range_curve_summary(
            [
                range_summary[name]["instance"].get("one_to_one_f1_50", 0.0)
                for name in range_names
            ],
            DEFAULT_RANGE_BINS_M,
        ),
    }
    write_json(metric_dir / "per_scan_semantic_official.json", official_rows)
    write_json(metric_dir / "per_scan_semantic_findanything.json", paper_rows)
    write_json(metric_dir / "per_scan_instance_official.json", official_instance_rows)
    write_json(metric_dir / "per_scan_instance_official_category_agnostic.json", official_category_rows)
    write_json(metric_dir / "per_scan_instance_findanything.json", paper_instance_rows)
    write_json(metric_dir / "per_scan_instance_findanything_category_agnostic.json", paper_category_rows)
    write_json(metric_dir / "multiscale_range.json", range_summary)

    result = {
        "gmmap": {
            "semantic_official": add_fixed_class_metrics(
                aggregate_protocol(official_rows, 19), 19
            ),
            "semantic_findanything_reconstructed": aggregate_protocol(
                paper_rows, len(FINDANYTHING_RAW_CLASSES)
            ),
            "instance_scan_macro": aggregate_instance_rows(official_instance_rows),
            "instance_official_scan_macro": aggregate_instance_rows(
                official_instance_rows
            ),
            "instance_official_category_agnostic_scan_macro": aggregate_instance_rows(
                official_category_rows
            ),
            "instance_findanything_reconstructed_scan_macro": aggregate_instance_rows(
                paper_instance_rows
            ),
            "instance_findanything_category_agnostic_scan_macro": aggregate_instance_rows(
                paper_category_rows
            ),
            "multiscale_range": range_summary,
            "surface_points": int(len(primary_surface["xyz"])),
            "residual_surface_points": int(len(residual_surface["xyz"])),
            "coverage_within_knn": float(np.mean(residual_coverage)),
            "primary_coverage_within_knn": float(np.mean(primary_coverage)),
            "residual": {"queried": total_queries, "recovered": total_recovered},
            "offline_cpu_timing": {
                "residual_surface_build_s": residual_surface_build_s,
                "residual_index_build_s": residual_index_build_s,
                "primary_projection": timing_summary(primary_projection_times),
                "residual_apply": timing_summary(residual_projection_times),
                "evaluation": timing_summary(evaluation_times),
                "scope": (
                    "one cold build/index and one sequential 100-frame decode in one "
                    "process; first-frame and remaining-frame timing reported separately; "
                    "not end-to-end or online mapping FPS"
                ),
            },
            "official_api": {
                "ran": False,
                "reason": "development 100-frame subset; no full-sequence official invocation",
            },
        }
    }
    write_json(output / "scene_metrics.json", result)
    resolved_v37 = {
        "condition": "v37 residual-only dense semantic-parent surface development decode",
        "source_config": artifact_record(source / "resolved_config.json"),
        "sequence": SEQUENCE,
        "seed": SEED,
        "selected_frames": list(EXPECTED_FRAMES),
        "parameters": {
            "spacing_m": SPACING_M,
            "extent_sigma": EXTENT_SIGMA,
            "max_distance_m": MAX_DISTANCE_M,
            "max_samples_per_component": MAX_SAMPLES_PER_COMPONENT,
            "residual_only": True,
            "occupied_semantic_parents_only": True,
            "instance_ids_unchanged": True,
        },
    }
    write_json(output / "resolved_config.json", resolved_v37)
    manifest = {
        "schema_version": 1,
        "condition": resolved_v37["condition"],
        "status": "complete",
        "development_only": True,
        "sequence": SEQUENCE,
        "seed": SEED,
        "selected_frames": list(EXPECTED_FRAMES),
        "source_run": str(source),
        "source_failures": list(source_manifest.get("failures", ())),
        "failures": [],
        "primary_equivalence": {
            "checked_points": checked,
            "semantic_mismatches": mismatches,
            "output_instance_mismatches": output_instance_mismatches,
        },
        "residual": {"queried": total_queries, "recovered": total_recovered},
        "offline_cpu_timing": result["gmmap"]["offline_cpu_timing"],
        "runtime": {
            "thread_environment_allowlist": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OMP_NUM_THREADS",
                )
            },
            "repository": git_snapshot(ROOT),
        },
        "dataset_provenance": {
            "calibration_and_poses": selected_files_record(
                [dataset.sequence_dir / "calib.txt", dataset.sequence_dir / "poses.txt"],
                dataset.dataset_root,
            ),
            "selected_scans": selected_files_record(
                [dataset.velodyne_path(frame_id) for frame_id in EXPECTED_FRAMES],
                dataset.dataset_root,
            ),
            "selected_ground_truth": selected_files_record(
                [dataset.label_path(frame_id) for frame_id in EXPECTED_FRAMES],
                dataset.dataset_root,
            ),
            "reuse_statement": (
                "The offline decode reuses the exact selected scans, calibration, poses, "
                "and evaluation labels; no image, depth, network, or mapper stage is rerun."
            ),
        },
        "inputs": {
            "manifest": artifact_record(source / "manifest.json"),
            "resolved_config": artifact_record(source / "resolved_config.json"),
            "scene_metrics": artifact_record(source / "scene_metrics.json"),
            "primary_surface": artifact_record(primary_path),
            "ellipsoids": artifact_record(ellipsoid_path),
            "official_predictions": tree_record(
                source / "official_predictions/gmmap/sequences/08/predictions", "*.label"
            ),
        },
        "outputs": {
            "residual_surface": artifact_record(residual_path),
            "official_predictions": tree_record(prediction_dir, "*.label"),
            "scene_metrics": artifact_record(output / "scene_metrics.json"),
        },
        "source_code": {
            "evaluator": artifact_record(Path(__file__)),
            "residual_surface": artifact_record(
                ROOT / "src/gmmapro/outdoor/residual_surface.py"
            ),
            "semantic_kitti_dataset": artifact_record(
                ROOT / "src/gmmapro/outdoor/semantic_kitti.py"
            ),
            "semantic_kitti_evaluator": artifact_record(
                ROOT / "src/gmmapro/evaluation/semantic_kitti.py"
            ),
        },
    }
    write_json(output / "manifest.json", manifest)
    render_readme(output, source, result, manifest)
    print(json.dumps(json_ready({"output": str(output), **result}), indent=2))
    return result


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output = args.output_root.resolve() / "seq08" / "seed-0"
    validate_output_destination(args.source_run.resolve(), output)
    try:
        evaluate(args)
    except Exception as error:
        failure_dir = output / "failures"
        failure_dir.mkdir(parents=True, exist_ok=True)
        index = len(list(failure_dir.glob("attempt-*.json")))
        write_json(
            failure_dir / f"attempt-{index:04d}.json",
            {
                "status": "failed",
                "source_run": str(args.source_run.resolve()),
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
