#!/usr/bin/env python3
"""Audit raw benchmark leaves against the frozen indoor/outdoor matrix.

This script is intentionally read-only with respect to /runs.  It builds a
lightweight report under reports/latest from raw leaves and already validated
report payloads, while retaining missing/failed/blocked cells explicitly.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.aggregate import aggregate_scene_metrics
from gmmapro.evaluation.benchmark_matrix import (
    BenchmarkCell,
    filtered_source_manifest_sha256,
    read_scene_metrics,
    select_metrics,
    summarize_cells,
)


DEFAULT_CONFIG = ROOT / "configs/benchmark/unified_baseline_matrix_v1.json"
DEFAULT_OUTPUT = ROOT / "reports/latest/unified_baseline_matrix"
V7_INTEGRATION_COMMIT = "0c0dfb591666fa3098d0ab077c7cb0f367c70c9f"
V7_OVI_COMMIT = "3abd6de3839cd0acce77566029dd1347ebfb224c"
V7_GMMAP_COMMIT = "ac167a8f3460cb3a0d2ec41746b0d2f2726162b3"
V7_RUNTIME_SOURCE_SHA256 = "63a6cd2151ce1bfcc9dea3c8875d160066464b10743e01c53e02b7c6cb72f9d1"
OLD_CAUSAL_RUNTIME_SOURCE_SHA256 = (
    "892179297eaba12e426dcf6f843f3916423a8a04d762589235bb00d21299b963"
)
OLD_CAUSAL_OVI_COMMIT = "e3f0092d66994dc6d260155a26b3382983f516c1"
OLD_CAUSAL_GMMAP_COMMIT = "97324430abe81fba0bf8fbc1585696a276e27d4b"
OVI_BASELINE_COMMIT = "c40faa7374a4f2a4be6dd8bccec07b29e7a55cd8"


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def first_existing(paths: Iterable[Path]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def validate_v7_artifact(path: Path) -> str | None:
    """Return a protocol error when a leaf was not made by frozen v7 code."""
    run = path.parent
    source_manifest = run / "manifest/root-source.sha256"
    ovi_manifest = run / "manifest/git-OVI-MAP.txt"
    gmmap_manifest = run / "manifest/git-GMMap.txt"
    if not all(item.is_file() for item in (source_manifest, ovi_manifest, gmmap_manifest)):
        return "missing frozen source identity manifests"
    runtime_digest = filtered_source_manifest_sha256(
        source_manifest,
        include_prefixes=("src/",),
        include_paths=(
            "scripts/capture-run-manifest.sh",
            "scripts/run-replica-benchmark.py",
        ),
    )
    if runtime_digest != V7_RUNTIME_SOURCE_SHA256:
        return (
            "runtime source manifest does not match "
            f"indoor-online-v7@{V7_INTEGRATION_COMMIT[:7]}"
        )
    ovi_head = ovi_manifest.read_text().splitlines()[0]
    if ovi_head != f"head={V7_OVI_COMMIT}":
        return f"OVI source identity mismatch ({ovi_head})"
    gmmap_head = gmmap_manifest.read_text().splitlines()[0]
    if gmmap_head != f"head={V7_GMMAP_COMMIT}":
        return f"GMMap source identity mismatch ({gmmap_head})"
    return None


def validate_old_causal_artifact(path: Path) -> str | None:
    """Validate the exact source state recovered from the historical run."""
    run = path.parent
    source_manifest = run / "manifest/root-source.sha256"
    ovi_manifest = run / "manifest/git-OVI-MAP.txt"
    gmmap_manifest = run / "manifest/git-GMMap.txt"
    if not all(item.is_file() for item in (source_manifest, ovi_manifest, gmmap_manifest)):
        return "missing recovered old-causal source identity manifests"
    runtime_digest = filtered_source_manifest_sha256(
        source_manifest,
        include_prefixes=("src/",),
        include_paths=(
            "scripts/capture-run-manifest.sh",
            "scripts/run-replica-benchmark.py",
        ),
    )
    if runtime_digest != OLD_CAUSAL_RUNTIME_SOURCE_SHA256:
        return "integration runtime source does not match recovered old causal state"
    ovi_lines = ovi_manifest.read_text().splitlines()
    if not ovi_lines or ovi_lines[0] != f"head={OLD_CAUSAL_OVI_COMMIT}":
        return f"OVI source identity mismatch ({ovi_lines[0] if ovi_lines else 'empty'})"
    required_changes = {
        " M scripts/backend_runtime.py",
        " M scripts/panoptic_mapping_.py",
    }
    if not required_changes.issubset(set(ovi_lines)):
        return "OVI recovered runtime patch is not recorded in manifest"
    gmmap_lines = gmmap_manifest.read_text().splitlines()
    if not gmmap_lines or gmmap_lines[0] != f"head={OLD_CAUSAL_GMMAP_COMMIT}":
        return f"GMMap source identity mismatch ({gmmap_lines[0] if gmmap_lines else 'empty'})"
    return None


def validate_ovi_baseline_artifact(path: Path) -> str | None:
    """Reject mixed-source or degenerate OVI leaves before aggregation."""
    run = path.parent
    ovi_manifest = run / "manifest/git-OVI-MAP.txt"
    if not ovi_manifest.is_file():
        return "missing OVI source identity manifest"
    lines = ovi_manifest.read_text().splitlines()
    if not lines or lines[0] != f"head={OVI_BASELINE_COMMIT}":
        return f"OVI source identity mismatch ({lines[0] if lines else 'empty'})"
    row = load(path)
    metrics = row.get("metrics", {})
    if int(metrics.get("num_pred_instances") or 0) <= 0:
        return "degenerate OVI output has no predicted foreground instances"
    return None


def validate_ovi_label_oracle_artifact(path: Path) -> str | None:
    """Require a valid frozen OVI source before treating compression as an oracle."""
    row = load(path)
    source_metrics = row.get("source_metrics", {})
    if int(source_metrics.get("num_pred_instances") or 0) <= 0:
        return "frozen OVI source has no projected foreground instances"
    metrics = row.get("metrics", {})
    if int(metrics.get("num_pred_instances") or 0) <= 0:
        return "GMM oracle decode has no projected foreground instances"
    return None


def replica_candidates(method: str, scene: str, seed: int) -> list[Path]:
    if method == "ovi_tsdf":
        return [
            Path(
                f"/runs/unified-baselines-v1/replica-ovi-c40-recovery/"
                f"ovi_tsdf/{scene}/seed-{seed}/scene_metrics.json"
            ),
            Path(
                f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/"
                f"{scene}/seed-{seed}/scene_metrics.json"
            ),
            Path(
                f"/runs/replica-formal-accuracy/ovi_tsdf/"
                f"{scene}/seed-{seed}/scene_metrics.json"
            ),
        ]
    if method == "indoor_online_v7":
        roots = [
            Path("/runs/incremental-gmm-v7-serialized-three-scene200"),
            Path("/runs/unified-baselines-v1/replica-v7-frozen"),
            Path("/runs/unified-baselines-v1/replica-v7-frozen-gpu0"),
            Path("/runs/unified-baselines-v1/replica-v7-frozen-gpu3"),
            Path("/runs/unified-baselines-v1/replica-v7-frozen-gpu7"),
            Path("/runs/unified-baselines-v1/replica-v7-gpu2/dev-scenes"),
            Path("/runs/unified-baselines-v1/replica-v7-gpu2/heldout-scenes"),
            Path("/runs/unified-baselines-v1/replica-v7-gpu3/dev-scenes"),
            Path("/runs/unified-baselines-v1/replica-v7-gpu3/heldout-scenes"),
        ]
        return [
            root / "gmmap_ovi_instance_gmm" / scene / f"seed-{seed}" / "scene_metrics.json"
            for root in roots
        ]
    if method == "old_causal_gmmap":
        roots = [
            Path("/runs/gmmap-online-track-full200-locked-v1"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu0"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu0-slot2"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu0-slot3"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu1"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu3"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu5"),
            Path("/runs/unified-baselines-v1/replica-old-causal-recovered-gpu7"),
        ]
        return [
            root / "gmmap_struct_union" / scene / f"seed-{seed}" / "scene_metrics.json"
            for root in roots
        ]
    if method == "ovo_slam":
        return [
            Path(f"/runs/unified-baselines-v1/replica-ovo/ovo_slam/{scene}/seed-{seed}/scene_metrics.json")
        ]
    return []


def replica_oracle_candidates(scene: str, seed: int) -> list[Path]:
    """Return raw 2048-component OVI-label oracle leaves, oldest first.

    The original three-scene report was a presentation artifact and omitted a
    valid office1 execution.  The unified matrix must be regenerated from the
    raw per-budget metric leaves instead of inheriting that report's coverage.
    """
    roots = [
        Path("/runs/unified-baselines-v1/replica-ovi-label-gmm-c40-recovery")
        / scene
        / f"seed-{seed}",
        Path("/runs/gmm-compression-oracle/strict-common-support-sum-v1")
        / scene
        / f"seed-{seed}",
        Path("/runs/unified-baselines-v1/replica-ovi-label-gmm")
        / scene
        / f"seed-{seed}",
    ]
    # The focused v2 executions predate seed-nested output directories and
    # are explicitly seed 0 in their resolved configs.  Never alias them into
    # seeds 1/2 merely because their path lacks a seed component.
    if seed == 0:
        roots.insert(
            1, Path(f"/runs/gmm-compression-oracle/ovi-label-2048-{scene}-v2")
        )
    return [
        root / "ovi_label_oracle/budget-002048/metrics.json" for root in roots
    ]


def audit_replica(spec: dict[str, Any]) -> list[BenchmarkCell]:
    cells: list[BenchmarkCell] = []
    metric_names = spec["metrics"]
    for method in spec["methods"]:
        for scene in spec["scenes"]:
            for seed in spec["seeds"]:
                if method == "ovo_slam" and seed > 0:
                    cells.append(
                        BenchmarkCell(
                            "replica", method, scene, seed, "not_applicable",
                            reason=(
                                "pinned deterministic official execution; office0 seeds 0/1/2 "
                                "have byte-identical prediction artifacts and identical metrics"
                            ),
                        )
                    )
                    continue
                if method == "ovi_label_gmm_oracle":
                    invalid_artifacts: list[tuple[Path, str]] = []
                    path = None
                    for candidate in replica_oracle_candidates(scene, seed):
                        if not candidate.is_file():
                            continue
                        error = validate_ovi_label_oracle_artifact(candidate)
                        if error is not None:
                            invalid_artifacts.append((candidate, error))
                            continue
                        path = candidate
                        break
                    if path is None:
                        if invalid_artifacts:
                            artifact, reason = invalid_artifacts[0]
                            cells.append(
                                BenchmarkCell(
                                    "replica", method, scene, seed, "failed",
                                    artifact=str(artifact),
                                    reason=f"invalid oracle artifact: {reason}",
                                )
                            )
                        else:
                            cells.append(BenchmarkCell("replica", method, scene, seed, "missing"))
                    else:
                        row = load(path)
                        status = row.get("status", "failed")
                        cells.append(
                            BenchmarkCell(
                                "replica", method, scene, seed, status,
                                artifact=str(path),
                                metrics=(
                                    select_metrics(row["metrics"], metric_names)
                                    if status == "success"
                                    else {}
                                ),
                                reason=(None if status == "success" else row.get("error")),
                            )
                        )
                    continue
                invalid_artifacts: list[tuple[Path, str]] = []
                path = None
                for candidate in replica_candidates(method, scene, seed):
                    if not candidate.is_file():
                        continue
                    if method in {"ovi_tsdf", "indoor_online_v7", "old_causal_gmmap"}:
                        identity_error = (
                            validate_ovi_baseline_artifact(candidate)
                            if method == "ovi_tsdf"
                            else (
                                validate_v7_artifact(candidate)
                                if method == "indoor_online_v7"
                                else validate_old_causal_artifact(candidate)
                            )
                        )
                        if identity_error is not None:
                            invalid_artifacts.append((candidate, identity_error))
                            continue
                    path = candidate
                    break
                if path is None:
                    if invalid_artifacts:
                        artifact, reason = invalid_artifacts[0]
                        cells.append(
                            BenchmarkCell(
                                "replica", method, scene, seed, "failed",
                                artifact=str(artifact),
                                reason=f"invalid frozen-run identity: {reason}",
                            )
                        )
                    else:
                        cells.append(BenchmarkCell("replica", method, scene, seed, "missing"))
                    continue
                status, metrics = read_scene_metrics(path)
                if status == "success":
                    cells.append(
                        BenchmarkCell(
                            "replica", method, scene, seed, "success",
                            artifact=str(path), metrics=select_metrics(metrics, metric_names),
                        )
                    )
                else:
                    cells.append(
                        BenchmarkCell(
                            "replica", method, scene, seed, "failed", artifact=str(path),
                            reason=f"raw scene_metrics status={status}",
                        )
                    )
    return cells


def tartanground_rows() -> tuple[dict[str, Any], dict[str, Any]]:
    v17 = load(ROOT / "reports/latest/outdoor_tartanground_v17/scene_wise.json")
    v16 = load(ROOT / "reports/latest/outdoor_tartanground_v16/scene_wise.json")
    return v17, v16


def audit_tartanground(spec: dict[str, Any]) -> list[BenchmarkCell]:
    v17, v16 = tartanground_rows()
    source = ROOT / "reports/latest/outdoor_tartanground_v17/scene_wise.json"
    cells: list[BenchmarkCell] = []
    key_map = {
        "rayfronts": "rayfronts", "naclip_3d": "naclip_3d",
        "trident_3d": "trident_3d", "conceptfusion": "conceptfusion",
        "outdoor_v17_semantic": "v17_gmmap",
    }
    for method in spec["methods"]:
        for scene in spec["scenes"]:
            for seed in spec["seeds"]:
                if seed > 0 and method in key_map:
                    cells.append(
                        BenchmarkCell(
                            "tartanground", method, scene, seed, "not_applicable",
                            reason="pinned deterministic official/cache-to-map execution; seed-0 artifact is the fact source",
                        )
                    )
                    continue
                if method in key_map:
                    row = v17.get(scene, {}).get(key_map[method])
                    if row is None:
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "missing"))
                    else:
                        metrics = {
                            "semantic_miou": row.get("miou"),
                            "semantic_fmiou": row.get("fmiou"),
                            "semantic_accuracy": row.get("accuracy"),
                        }
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "success", artifact=str(source), metrics=metrics))
                    continue
                if method == "semantic_voxel_1m":
                    row = v16.get(scene, {}).get("same_input_voxel")
                    if seed > 0:
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "not_applicable", reason="deterministic same-input control"))
                    elif row is None:
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "missing"))
                    else:
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "success", artifact=str(ROOT / "reports/latest/outdoor_tartanground_v16/scene_wise.json"), metrics={"semantic_miou": row.get("miou"), "semantic_fmiou": row.get("fmiou"), "semantic_accuracy": row.get("accuracy")}))
                    continue
                if method == "ovi_adapted":
                    if seed > 0:
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "not_applicable", reason="pinned deterministic adapted OVI execution; seed-0 artifact is the fact source"))
                        continue
                    path = Path(
                        "/runs/unified-baselines-v1/tartanground-ovi/"
                        f"semantic-surface/{scene}/official_exact/summary.json"
                    )
                    legacy = Path("/runs/ovi-adapted-tartanground-v1/semantic-surface/Downtown/official_exact/summary.json") if scene == "Downtown" and seed == 0 else None
                    actual = first_existing([path] + ([legacy] if legacy else []))
                    if actual is None:
                        empty_map = Path(
                            "/runs/unified-baselines-v1/tartanground-ovi/"
                            f"ovi-tsdf/{scene}/serialized_map/map.ovi_tsdf"
                        )
                        if empty_map.is_file() and empty_map.stat().st_size <= 40:
                            cells.append(
                                BenchmarkCell(
                                    "tartanground", method, scene, seed, "failed",
                                    artifact=str(empty_map),
                                    reason=(
                                        "frozen OVI depth segmentation returned no usable "
                                        "segment in every selected frame; mapping produced "
                                        "an empty 40-byte map and the exporter rejected it"
                                    ),
                                )
                            )
                        else:
                            cells.append(BenchmarkCell("tartanground", method, scene, seed, "missing"))
                    else:
                        payload = load(actual)
                        row = payload.get("metrics", payload.get("methods", {}).get("ovi", {}))
                        cells.append(BenchmarkCell("tartanground", method, scene, seed, "success", artifact=str(actual), metrics={"semantic_miou": row.get("miou", row.get("semantic_miou")), "semantic_fmiou": row.get("fmiou", row.get("semantic_fmiou")), "semantic_accuracy": row.get("accuracy", row.get("semantic_accuracy"))}))
    return cells


def audit_kitti360(spec: dict[str, Any]) -> list[BenchmarkCell]:
    baseline_source = ROOT / "reports/latest/outdoor_kitti360_seq0000_baselines/aggregate.json"
    v22_source = ROOT / "reports/latest/outdoor_kitti360_v21_instance_dev/aggregate.json"
    baselines = load(baseline_source)["methods"]
    v22 = load(v22_source)["conditions"]
    method_map = {
        "rayfronts_adapted": (baselines.get("rayfronts"), baseline_source),
        "naclip_3d_adapted": (baselines.get("naclip_3d"), baseline_source),
        "ovi_sparse_adapted": (v22.get("OVI sparse adapted"), v22_source),
        "outdoor_v22": (v22.get("v22 appearance ellipsoid"), v22_source),
    }
    cells: list[BenchmarkCell] = []
    for method in spec["methods"]:
        for sequence in spec["sequences"]:
            for seed in spec["seeds"]:
                scene = f"sequence_{sequence:04d}"
                if method == "kitti360_public_reference":
                    cells.append(BenchmarkCell("kitti360", method, scene, seed, "not_applicable", reason="paper/leaderboard reference values remain separate from local execution cells"))
                    continue
                if seed > 0:
                    cells.append(BenchmarkCell("kitti360", method, scene, seed, "not_applicable", reason="pinned deterministic cache-to-map execution; seed-0 artifact is the fact source"))
                    continue
                if sequence in {2, 5}:
                    dataset = Path("/data/datasets/kitti360")
                    sequence_name = f"2013_05_28_drive_{sequence:04d}_sync"
                    installed = all((dataset / path).exists() for path in (
                        f"{sequence_name}/image_00/data_rect",
                        f"{sequence_name}/velodyne_points/data",
                        f"{sequence_name}/cam0_to_world.txt",
                        f"data_3d_semantics/train/{sequence_name}",
                    ))
                    if not installed:
                        cells.append(BenchmarkCell("kitti360", method, scene, seed, "blocked", reason="held-out RGB/LiDAR/pose/3D GT subset is not installed"))
                        continue
                    summary_paths = {
                        "outdoor_v22": Path(f"/runs/unified-baselines-v1/kitti360-v22/seq{sequence:04d}/seed-0/benchmark_summary.json"),
                        "rayfronts_adapted": Path(f"/runs/unified-baselines-v1/kitti360-baselines/seq{sequence:04d}/rayfronts/benchmark_summary.json"),
                        "naclip_3d_adapted": Path(f"/runs/unified-baselines-v1/kitti360-baselines/seq{sequence:04d}/naclip_3d/benchmark_summary.json"),
                        "ovi_sparse_adapted": Path(f"/runs/unified-baselines-v1/kitti360-baselines/seq{sequence:04d}/ovi_sparse/benchmark_summary.json"),
                    }
                    path = summary_paths[method]
                    if not path.is_file():
                        cells.append(BenchmarkCell("kitti360", method, scene, seed, "missing"))
                        continue
                    row = load(path)["metrics"]
                    cells.append(BenchmarkCell(
                        "kitti360", method, scene, seed, "success",
                        artifact=str(path), metrics=select_metrics(row, spec["metrics"]),
                    ))
                    continue
                row, source = method_map[method]
                if row is None:
                    cells.append(BenchmarkCell("kitti360", method, scene, seed, "missing"))
                    continue
                metrics = {
                    "semantic_miou": row.get("semantic_miou", row.get("miou", {}).get("mean") if isinstance(row.get("miou"), dict) else row.get("miou")),
                    "semantic_category_miou": row.get("semantic_category_miou"),
                    "instance_ap": row.get("ap"), "instance_ap25": row.get("ap25"),
                    "instance_ap50": row.get("ap50"), "instance_miou": row.get("instance_miou"),
                    "fragmentation_error": row.get("fragmentation_error"), "merge_error": row.get("merge_error"),
                    "foreground_unlabeled_fraction": row.get("foreground_unlabeled_fraction"),
                }
                cells.append(BenchmarkCell("kitti360", method, scene, seed, "success", artifact=str(source), metrics=metrics))
    return cells


def audit_scannet(spec: dict[str, Any]) -> list[BenchmarkCell]:
    reason = "authorized ScanNet 18-sequence files are absent at /data/ScanNet"
    return [
        BenchmarkCell("scannet", method, scene, seed, "blocked", reason=reason)
        for method in spec["methods"] for scene in spec["scenes"] for seed in spec["seeds"]
    ]


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Unified baseline matrix coverage", "",
        "This is an auditable coverage report, not a cross-protocol leaderboard. Metrics are only compared within the same protocol.", "",
        "| dataset | method | success | failed | missing | blocked | N/A | expected |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, methods in payload["summary"].items():
        for method, row in methods.items():
            c = row["status_counts"]
            lines.append(f"| {dataset} | {method} | {c['success']} | {c['failed']} | {c['missing']} | {c['blocked']} | {c['not_applicable']} | {row['expected_cells']} |")
    lines.extend([
        "", "## Protocol boundaries", "",
        "- Replica and ScanNet use OVI's instance/semantic protocol; TartanGround is semantic-only.",
        "- KITTI-360 uses sparse-LiDAR adapted local execution and static official GT windows; paper/leaderboard references remain separate.",
        "- Missing and blocked cells are retained in `coverage.json`; they are never converted to zeros or silently omitted.",
        "- ScanNet remains blocked until the authorized 18-sequence subset is supplied.",
    ])
    return "\n".join(lines) + "\n"


def aggregate_cells(
    cells: list[BenchmarkCell], expected_scenes: list[str], configured_seeds: list[int]
) -> dict[str, Any]:
    """Aggregate cells while excluding explicitly inapplicable seed repeats."""
    applicable_seeds = [
        seed for seed in configured_seeds
        if any(cell.seed == seed and cell.status != "not_applicable" for cell in cells)
    ]
    records = []
    for cell in cells:
        if cell.status == "not_applicable":
            continue
        record = {
            "scene": cell.scene,
            "seed": cell.seed,
            "status": cell.status,
            "metrics": {} if cell.metrics is None else dict(cell.metrics),
        }
        if cell.status != "success":
            record["failure"] = {
                "stage": "matrix_audit", "reason": cell.reason or cell.status
            }
        records.append(record)
    return aggregate_scene_metrics(
        records,
        expected_scenes,
        applicable_seeds,
        bootstrap_samples=10000,
        bootstrap_seed=20260814,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    config = load(args.config)
    datasets = config["datasets"]
    all_cells = {
        "replica": audit_replica(datasets["replica"]),
        "tartanground": audit_tartanground(datasets["tartanground"]),
        "kitti360": audit_kitti360(datasets["kitti360"]),
        "scannet": audit_scannet(datasets["scannet"]),
    }
    summary: dict[str, Any] = {}
    aggregates: dict[str, Any] = {}
    for dataset, cells in all_cells.items():
        grouped: dict[str, list[BenchmarkCell]] = defaultdict(list)
        for cell in cells:
            grouped[cell.method].append(cell)
        summary[dataset] = {method: summarize_cells(rows) for method, rows in sorted(grouped.items())}
        spec = datasets[dataset]
        scenes = spec.get("scenes")
        if scenes is None:
            scenes = [f"sequence_{value:04d}" for value in spec["sequences"]]
        aggregates[dataset] = {
            method: aggregate_cells(rows, list(scenes), list(spec["seeds"]))
            for method, rows in sorted(grouped.items())
        }
    payload = {
        "schema_version": 1,
        "config": str(args.config.resolve()),
        "summary": summary,
        "aggregates": aggregates,
        "cells": {dataset: [cell.as_dict() for cell in cells] for dataset, cells in all_cells.items()},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "coverage.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (args.output / "README.md").write_text(markdown(payload))
    print(json.dumps({"output": str(args.output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
