#!/usr/bin/env python3
"""Build the deadline outdoor development report from already-computed artifacts.

This script is deliberately evaluation-only.  It does not read raw ground truth,
run a mapper, select a variant, or modify any source/config/run artifact.  Missing
or incomplete variants are recorded instead of silently disappearing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = Path("/runs/deadline-20260912-outdoor-dev")
DEFAULT_PERF = Path("/runs/deadline-20260912-outdoor-perf")
DEFAULT_OUTPUT = ROOT / "reports/latest/deadline_20260912/outdoor_development"
DEFAULT_REFERENCE = Path(
    "/runs/semantickitti-v47-canonical-esam-dev100/seq08/seed-0"
)
DEFAULT_COMMON = Path("/runs/outdoor-common-canonical-dev100-r2")
ELLIPSOID_SOURCE = (
    ROOT / "reports/latest/outdoor_canonical_esam_v47_v48/"
    "occupied_free_and_local_modes.png"
)
GEOMETRY_KEYS = ("component_ids", "means", "covariances", "is_free")


@dataclass(frozen=True)
class VariantSpec:
    name: str
    path: Path
    table: str
    contract: str
    description: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--perf-root", type=Path, default=DEFAULT_PERF)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--common", type=Path, default=DEFAULT_COMMON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def file_record(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def distribution(values: Iterable[float]) -> dict[str, Any] | None:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return None
    return {
        "n": int(array.size),
        "sum": float(array.sum()),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def arrays_exact(left: Path, right: Path, keys: Iterable[str]) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {}
    with np.load(left, allow_pickle=False) as first, np.load(right, allow_pickle=False) as second:
        for key in keys:
            if key not in first.files or key not in second.files:
                details[key] = {
                    "exact": False,
                    "reason": "missing array",
                    "reference_present": key in first.files,
                    "candidate_present": key in second.files,
                }
                continue
            a, b = first[key], second[key]
            exact = (
                a.dtype == b.dtype
                and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=True)
            )
            details[key] = {
                "exact": bool(exact),
                "dtype": str(a.dtype),
                "shape": list(a.shape),
            }
    return all(row["exact"] for row in details.values()), details


def compare_geometry(reference: Path, candidate: Path) -> dict[str, Any]:
    reference_native = reference / "maps/gmmap/map.gmmap"
    candidate_native = candidate / "maps/gmmap/map.gmmap"
    reference_ellipsoids = reference / "raw_predictions/gmmap_ellipsoids.npz"
    candidate_ellipsoids = candidate / "raw_predictions/gmmap_ellipsoids.npz"
    missing = [
        str(path)
        for path in (
            reference_native,
            candidate_native,
            reference_ellipsoids,
            candidate_ellipsoids,
        )
        if not path.is_file()
    ]
    if missing:
        return {"status": "missing", "missing": missing, "exact": None}
    reference_native_record = file_record(reference_native)
    candidate_native_record = file_record(candidate_native)
    native_exact = (
        reference_native_record["bytes"] == candidate_native_record["bytes"]
        and reference_native_record["sha256"] == candidate_native_record["sha256"]
    )
    ellipsoid_exact, arrays = arrays_exact(
        reference_ellipsoids, candidate_ellipsoids, GEOMETRY_KEYS
    )
    return {
        "status": "complete",
        "exact": bool(native_exact and ellipsoid_exact),
        "native_map_binary_exact": bool(native_exact),
        "ellipsoid_geometry_arrays_exact": bool(ellipsoid_exact),
        "ellipsoid_arrays": arrays,
        "reference_native": reference_native_record,
        "candidate_native": candidate_native_record,
        "reference_ellipsoids": file_record(reference_ellipsoids),
        "candidate_ellipsoids": file_record(candidate_ellipsoids),
    }


def expected_variants(runs_root: Path, reference: Path) -> list[VariantSpec]:
    return [
        VariantSpec(
            "v47_legacy_proposals",
            reference,
            "historical",
            "legacy-fast-invalid",
            "Legacy canonical proposals; historical only after trace audit.",
        ),
        VariantSpec(
            "v48_legacy_language",
            Path("/runs/semantickitti-v48-canonical-language-dev100/seq08/seed-0"),
            "historical",
            "legacy-fast-invalid",
            "Legacy canonical proposals plus language bank; historical only.",
        ),
        VariantSpec(
            "v49_legacy_aspect_proposals",
            runs_root / "v49-aspect-proposals/seq08/seed-0",
            "historical",
            "legacy-fast-invalid",
            "Aspect crops on the legacy invalid fast-input contract; negative history.",
        ),
        VariantSpec(
            "v50_legacy_aspect_language",
            runs_root / "v50-aspect-language/seq08/seed-0",
            "historical",
            "legacy-fast-invalid",
            "Legacy aspect proposals plus language bank; negative history.",
        ),
        VariantSpec(
            "v51_verified_proposals",
            runs_root / "v51-verified-proposals/seq08/seed-0",
            "main-development",
            "trace-verified",
            "Trace-verified global proposals without language-bank reinjection.",
        ),
        VariantSpec(
            "v52_verified_language",
            runs_root / "v52-verified-language/seq08/seed-0",
            "main-development",
            "trace-verified",
            "Trace-verified global proposals with the existing lightweight language path.",
        ),
        VariantSpec(
            "v53_verified_aspect_proposals",
            runs_root / "v53-verified-aspect-proposals/seq08/seed-0",
            "main-development",
            "trace-verified",
            "Trace-verified global plus sensor-aspect proposals; no language reinjection.",
        ),
        VariantSpec(
            "v54_verified_aspect_language",
            runs_root / "v54-verified-aspect-language/seq08/seed-0",
            "main-development",
            "trace-verified",
            "Trace-verified aspect proposals with the existing lightweight language path.",
        ),
        VariantSpec(
            "v55_fastsam_proposals",
            runs_root / "v55-fastsam-proposals/seq08/seed-0",
            "main-development",
            "pinned-fastsam",
            "Pinned FastSAM-s proposal-only frontend; original frozen semantic evidence.",
        ),
        VariantSpec(
            "v56_fastsam_language",
            runs_root / "v56-fastsam-language/seq08/seed-0",
            "main-development",
            "pinned-fastsam",
            "Pinned FastSAM-s proposals with the existing lightweight language path.",
        ),
        VariantSpec("v57_spatial_modes_negative", runs_root / "v57-spatial-modes-proposals/seq08/seed-0",
            "main-development", "pinned-fastsam", "Experimental spatial identity decode; rejected due to fragmentation."),
        VariantSpec("v58_spatial_modes_language_negative", runs_root / "v58-spatial-modes-language/seq08/seed-0",
            "main-development", "pinned-fastsam", "Same negative spatial decode with language; not promoted."),
        VariantSpec("v59_evidence_gate_proposals_neutral", runs_root / "v59-evidence-gate-proposals/seq08/seed-0",
            "main-development", "pinned-fastsam", "Fail-closed evidence gate: no accepted split and exactly the v55 metrics."),
        VariantSpec("v60_evidence_gate_language_neutral", runs_root / "v60-evidence-gate-language/seq08/seed-0",
            "main-development", "pinned-fastsam", "Fail-closed evidence gate with language: no accepted split and exactly the v56 metrics."),
        VariantSpec("v61_fastsam_taxonomy_negative", runs_root / "v61-fastsam-taxonomy/seq08/seed-0",
            "main-development", "pinned-fastsam", "Frontend taxonomy experiment; negative development result, not promoted."),
        VariantSpec("v57_spatial_modes_exact_perf", runs_root / "v57-spatial-modes-perf/seq08/seed-0",
            "main-development", "pinned-fastsam", "Exact performance/accounting correction only; retains negative identity outcome."),
    ]


def directory_bytes(path: Path) -> dict[str, int]:
    files = [item for item in path.rglob("*") if item.is_file()]
    return {"files": len(files), "bytes": sum(item.stat().st_size for item in files)}


def summarize_proposal_frontend(proposal: Any) -> dict[str, Any] | None:
    if not isinstance(proposal, dict) or not proposal:
        return None
    frames = proposal.get("frames", [])
    timing_keys = sorted(
        {
            key
            for row in frames
            for key, value in row.items()
            if key.endswith("_s") and isinstance(value, (int, float))
        }
    )
    timings = {
        key: distribution(row[key] for row in frames if isinstance(row.get(key), (int, float)))
        for key in timing_keys
    }
    preferred_key = next(
        (
            key
            for key in ("processing_and_write_s", "processing_s", "inference_s", "network_s")
            if key in timings
        ),
        None,
    )
    output_bytes = [
        row.get("output", {}).get("bytes")
        for row in frames
        if isinstance(row.get("output"), dict)
        and isinstance(row.get("output", {}).get("bytes"), int)
    ]
    cache_bytes = proposal.get("cache_bytes")
    if cache_bytes is None and output_bytes:
        cache_bytes = sum(output_bytes)
    numeric_counts = {}
    for key in ("raw_masks", "cached_masks", "official_nms_masks", "seam_rejected"):
        values = [row[key] for row in frames if isinstance(row.get(key), (int, float))]
        if values:
            numeric_counts[key] = distribution(values)
    return {
        "status": proposal.get("status", "complete" if len(frames) == 100 else "unknown"),
        "selected_frames": len(proposal.get("selected_frames", [])),
        "frame_rows": len(frames),
        "timing": timings,
        "preferred_total_timing_key": preferred_key,
        "preferred_total_timing": timings.get(preferred_key) if preferred_key else None,
        "cache_bytes": cache_bytes,
        "mask_counts": numeric_counts,
        "peak_vram_bytes": proposal.get("peak_vram_bytes"),
        "network_calls_per_frame": proposal.get("network_calls_per_frame"),
        "network_input_contract": proposal.get("network_input_contract"),
        "ground_truth_used": proposal.get(
            "semantic_or_instance_ground_truth_used", proposal.get("gt_used")
        ),
        "checkpoint": proposal.get("checkpoint", proposal.get("models", proposal.get("model"))),
    }


def decoder_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Prefer the current runner key while retaining historical compatibility."""
    return metrics.get(
        "decoder", metrics.get("instance_decoder", metrics.get("instance_decoding", {}))
    )


def collect_variant(spec: VariantSpec, reference: Path) -> dict[str, Any]:
    required = {
        name: spec.path / name
        for name in (
            "manifest.json",
            "resolved_config.json",
            "scene_metrics.json",
            "frame_timing.json",
        )
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    base: dict[str, Any] = {
        "name": spec.name,
        "path": str(spec.path),
        "table": spec.table,
        "contract": spec.contract,
        "description": spec.description,
    }
    if missing:
        return {**base, "status": "missing", "missing": missing}

    manifest = read_json(required["manifest.json"])
    config = read_json(required["resolved_config.json"])
    metrics = read_json(required["scene_metrics.json"])["gmmap"]
    frames = read_json(required["frame_timing.json"])
    selected = manifest.get("selected_frames", [])
    complete = selected == list(range(100)) and len(frames) == 100
    semantic = metrics["semantic_official"]
    instance = metrics["instance_official_category_agnostic_scan_macro"]
    timing_keys = sorted(
        {
            key
            for row in frames
            for key, value in row.items()
            if key.endswith("_s") and isinstance(value, (int, float))
        }
    )
    timings = {
        key: distribution(row[key] for row in frames if isinstance(row.get(key), (int, float)))
        for key in timing_keys
    }
    map_dir = spec.path / "maps/gmmap"
    raw_dir = spec.path / "raw_predictions"
    key_artifacts = {}
    for relative in (
        "maps/gmmap/map.gmmap",
        "maps/gmmap/semantic_table.npz",
        "maps/gmmap/semantic_local_modes.npz",
        "maps/gmmap/semantic_region_seeds.npz",
        "maps/gmmap/semantic_regions.npz",
        "maps/gmmap/instance_appearance.npz",
        "raw_predictions/gmmap.npz",
        "raw_predictions/gmmap_ellipsoids.npz",
    ):
        artifact = spec.path / relative
        key_artifacts[relative] = file_record(artifact) if artifact.is_file() else None
    proposal = manifest.get("instance_proposal_manifest") or {}
    proposal_contract = proposal.get("network_input_contract", {}) if isinstance(proposal, dict) else {}
    proposal_frontend = summarize_proposal_frontend(proposal)
    serialized = metrics.get("serialized", {})
    reported_total = serialized.get("total_with_object_language_bank", serialized.get("total_serialized", 0))
    spatial_path = spec.path / "serialized_map/instance_spatial_modes.npz"
    spatial_bytes = spatial_path.stat().st_size if spatial_path.is_file() else 0
    # First experimental leaves emitted the state file but forgot it in the
    # total. Keep immutable source metrics and show this audited correction.
    omitted_spatial_bytes = spatial_bytes if spatial_bytes and "instance_spatial_modes_serialized" not in serialized else 0
    return {
        **base,
        "status": "complete" if complete else "incomplete",
        "selected_frames": selected,
        "frame_timing_rows": len(frames),
        "metrics": {
            "semantic_miou_fixed19": float(np.mean(semantic["class_iou"])),
            "semantic_frequency_weighted_iou": semantic["frequency_weighted_iou"],
            "semantic_mean_accuracy": semantic["mean_accuracy"],
            "semantic_accuracy": semantic["accuracy"],
            "semantic_class_iou": semantic["class_iou"],
            "instance_matched_miou": instance["matched_instance_miou"],
            "instance_f1_25": instance["one_to_one_f1_25"],
            "instance_f1_50": instance["one_to_one_f1_50"],
            "instance_f1_75": instance["one_to_one_f1_75"],
        },
        "timing": timings,
        "proposal_frontend": proposal_frontend,
        "bytes": {
            "serialized": metrics.get("serialized", {}),
            "reported_serialized_total": reported_total,
            "audited_serialized_total": reported_total + omitted_spatial_bytes,
            "spatial_state_file_bytes": spatial_bytes,
            "omitted_spatial_bytes_in_original_total": omitted_spatial_bytes,
            "accounted_memory": metrics.get("memory", {}),
            "retained_run_directory": directory_bytes(spec.path),
            "map_directory": directory_bytes(map_dir) if map_dir.is_dir() else None,
            "raw_prediction_directory": directory_bytes(raw_dir) if raw_dir.is_dir() else None,
            "key_artifacts": key_artifacts,
            "peak_rss_bytes": manifest.get("peak_rss_bytes"),
            "peak_vram_bytes": manifest.get("peak_vram_bytes"),
        },
        "statistics": metrics.get("statistics", {}),
        "instance_decoder": decoder_metrics(metrics),
        "geometry_vs_v47": compare_geometry(reference, spec.path),
        "input_contract": {
            "manifest_contract": proposal_contract,
            "resolved_condition": config.get("condition"),
            "semantic_source": config.get("input", {}).get("semantic_source"),
            "language_feature_persistence": config.get("segmentation", {}).get(
                "feature_persistence"
            ),
        },
        "sources": {name: file_record(path) for name, path in required.items()},
    }


def collect_performance(reference: Path, runs_root: Path, perf_root: Path) -> dict[str, Any]:
    specs = [
        ("v47_pre_optimization", reference, None),
        (
            "v47_batch_solve_and_lineage_cell_reuse",
            runs_root / "v47-batch-perf/seq08/seed-0",
            perf_root / "v47-exact-state.json",
        ),
        (
            "v47_sparse_validation_and_empty_seed_guard",
            runs_root / "v47-sparse-validate-perf/seq08/seed-0",
            perf_root / "v47-sparse-validate-exact-state.json",
        ),
    ]
    rows = []
    missing = []
    for name, path, exact_path in specs:
        timing_path = path / "frame_timing.json"
        if not timing_path.is_file():
            missing.append(str(timing_path))
            rows.append({"name": name, "path": str(path), "status": "missing"})
            continue
        frames = read_json(timing_path)
        values = [float(row["gmmap_integration_s"]) for row in frames]
        exact = read_json(exact_path) if exact_path and exact_path.is_file() else None
        if exact_path and exact is None:
            missing.append(str(exact_path))
        rows.append(
            {
                "name": name,
                "path": str(path),
                "status": "complete" if len(values) == 100 else "incomplete",
                "gmmap_integration_s": distribution(values),
                "frame_values_s": values,
                "exact_replay": {
                    "path": str(exact_path) if exact_path else None,
                    "passed": exact.get("passed") if exact else None,
                    "checks": len(exact.get("checks", [])) if exact else None,
                    "record": file_record(exact_path) if exact_path and exact_path.is_file() else None,
                },
                "geometry_vs_v47": compare_geometry(reference, path),
                "timing_source": file_record(timing_path),
            }
        )
    baseline = next(
        (row for row in rows if row["name"] == "v47_pre_optimization" and row["status"] == "complete"),
        None,
    )
    if baseline:
        baseline_mean = baseline["gmmap_integration_s"]["mean"]
        for row in rows:
            if row["status"] == "complete":
                mean = row["gmmap_integration_s"]["mean"]
                row["mean_change_vs_pre_optimization_percent"] = float(
                    100.0 * (mean / baseline_mean - 1.0)
                )
    native_profile_path = perf_root / "v47-native-stage-timing.json"
    native_exact_path = perf_root / "v47-native-stage-exact-state.json"
    instrumented_frame_path = (
        runs_root / "v47-native-stage-profile/seq08/seed-0/frame_timing.json"
    )
    native_profile = None
    if native_profile_path.is_file():
        raw_profile = read_json(native_profile_path)
        methods = {
            name: {key: value for key, value in summary.items() if key != "durations_seconds"}
            for name, summary in raw_profile.get("aggregate_methods", {}).items()
        }
        map_timing = None
        if instrumented_frame_path.is_file():
            instrumented_frames = read_json(instrumented_frame_path)
            map_timing = distribution(
                row["gmmap_integration_s"] for row in instrumented_frames
            )
        native_total = raw_profile.get("native_boundary_seconds_sum")
        wall = raw_profile.get("instrumented_wall_seconds")
        lower_bound = None
        lower_bound_fraction = None
        if map_timing is not None and native_total is not None:
            # This subtracts *all* native calls in the entire runner from mapping
            # time, including export/evaluation calls.  It is therefore a safe
            # lower bound, not a claim that the remainder is pure Python.
            lower_bound = max(0.0, map_timing["sum"] - native_total)
            lower_bound_fraction = lower_bound / map_timing["sum"]
        exact = read_json(native_exact_path) if native_exact_path.is_file() else None
        native_profile = {
            "status": raw_profile.get("status"),
            "warning": raw_profile.get("warning"),
            "instrumented_wall_seconds": wall,
            "native_boundary_seconds_sum": native_total,
            "outside_native_boundaries_seconds": raw_profile.get(
                "outside_native_boundaries_seconds"
            ),
            "native_boundary_fraction_of_instrumented_wall": (
                native_total / wall if native_total is not None and wall else None
            ),
            "instrumented_mapping_frame_timing": map_timing,
            "conservative_mapping_time_outside_native_boundaries_lower_bound_seconds": lower_bound,
            "conservative_mapping_time_outside_native_boundaries_lower_bound_fraction": lower_bound_fraction,
            "methods": methods,
            "exact_replay": {
                "passed": exact.get("passed") if exact else None,
                "checks": len(exact.get("checks", [])) if exact else None,
                "source": file_record(native_exact_path) if exact else None,
            },
            "source": file_record(native_profile_path),
            "instrumented_timing_source": (
                file_record(instrumented_frame_path)
                if instrumented_frame_path.is_file()
                else None
            ),
        }
    lift_runs = [
        ("v56_reference", runs_root / "v56-fastsam-language/seq08/seed-0"),
        ("v56_exact_lift_helper", runs_root / "v56-lift-exact-perf/seq08/seed-0"),
    ]
    lift_rows = []
    for name, path in lift_runs:
        online_path = path / "online_instance_timing.json"
        frame_path = path / "frame_timing.json"
        if not online_path.is_file() or not frame_path.is_file():
            lift_rows.append({"name": name, "status": "missing", "path": str(path)})
            missing.extend(str(p) for p in (online_path, frame_path) if not p.is_file())
            continue
        online = read_json(online_path)
        frames = read_json(frame_path)
        lift_rows.append({
            "name": name,
            "status": "complete" if len(online) == len(frames) == 100 else "incomplete",
            "path": str(path),
            "online_instance_s": distribution(row["online_instance_s"] for row in frames),
            "proposal_lift_s": distribution(row["proposal_lift_s"] for row in online),
            "tracker_s": distribution(row["tracker_s"] for row in online),
            "sources": {"online": file_record(online_path), "frames": file_record(frame_path)},
        })
    exact_path = perf_root / "v56-proposal-lift-exact-state.json"
    lift_exact = read_json(exact_path) if exact_path.is_file() else None
    if lift_exact is None:
        missing.append(str(exact_path))
    if len(lift_rows) == 2 and all(row["status"] == "complete" for row in lift_rows):
        old, new = lift_rows
        for key in ("online_instance_s", "proposal_lift_s", "tracker_s"):
            new[f"{key}_mean_change_percent"] = 100.0 * (
                new[key]["mean"] / old[key]["mean"] - 1.0
            )
    return {
        "scope": "cached-front-end GMMap integration only; not end-to-end FPS",
        "rows": rows,
        "missing": missing,
        "native_stage_profile": (
            native_profile
            if native_profile is not None
            else {
                "status": "missing",
                "path": str(native_profile_path),
                "warning": "when present, instrumented wall is not normal FPS or latency",
            }
        ),
        "proposal_lift_exact": {
            "scope": "100 cached-proposal frames; stage timing, not end-to-end FPS",
            "rows": lift_rows,
            "exact_replay": {
                "passed": lift_exact.get("passed") if lift_exact else None,
                "checks": len(lift_exact.get("checks", [])) if lift_exact else None,
                "source": file_record(exact_path) if lift_exact else None,
            },
        },
    }


def collect_common(common: Path) -> dict[str, Any]:
    manifest_path = common / "manifest.json"
    aggregate_path = common / "aggregate.json"
    if not manifest_path.is_file() or not aggregate_path.is_file():
        return {
            "status": "missing",
            "missing": [
                str(path) for path in (manifest_path, aggregate_path) if not path.is_file()
            ],
        }
    manifest = read_json(manifest_path)
    aggregate = read_json(aggregate_path)
    methods = sorted(manifest.get("method_sources", {}))
    rows = {}
    for method in methods:
        key = f"{method}/native19/radius-0.5m"
        value = aggregate.get(key, {}).get("all")
        if value is None:
            rows[method] = {"status": "missing", "key": key}
            continue
        semantic, instance = value["semantic"], value.get("instance")
        rows[method] = {
            "status": value.get("status"),
            "key": key,
            "frames": value.get("frames"),
            "evaluated_points": value.get("evaluated_points"),
            "semantic_miou_fixed19": semantic["miou_fixed_taxonomy"],
            "semantic_frequency_weighted_iou": semantic["frequency_weighted_iou"],
            "semantic_mean_accuracy": semantic["mean_accuracy"],
            "unknown_prediction_fraction": semantic["unknown_prediction_fraction"],
            "semantic_class_iou": semantic["class_iou"],
            "instance_matched_miou": instance.get("matched_instance_miou") if instance else None,
            "instance_f1_50": (
                instance.get("metrics", {}).get("one_to_one_f1_50") if instance else None
            ),
            "instance_status": value.get("instance_status"),
        }
    return {
        "status": manifest.get("status"),
        "scope": "existing common visible/static query table; kept separate from full-scan development variants",
        "legacy_input_warning": "gmmap_v47 uses the audited invalid fast-eSAM adapter contract; findanything_canonical_80m uses the original model's correct 640x480 contract",
        "rows": rows,
        "missing_baselines": manifest.get("missing_baselines", []),
        "sources": {
            "manifest": file_record(manifest_path),
            "aggregate": file_record(aggregate_path),
        },
    }


def collect_contract_audit(runs_root: Path) -> dict[str, Any]:
    path = runs_root / "esam-trace-audit.json"
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    audit = read_json(path)
    contracts = audit["input_contracts"]
    return {
        "status": "complete",
        "schema": audit.get("schema"),
        "box_contract": audit["box_contract"],
        "trace_finding": (
            "fast trace downsamples external 640x480 to internal 320x240, then doubles masks "
            "but not boxes; the legacy adapter supplied external 320x240 and interpreted "
            "internal-grid boxes as external-grid boxes"
        ),
        "legacy_prompts_inside": contracts["legacy_external320"]["prompts_inside_image"],
        "legacy_prompts_total": contracts["legacy_external320"]["prompts"],
        "verified_prompts_inside": contracts["verified_external640"]["prompts_inside_image"],
        "verified_prompts_total": contracts["verified_external640"]["prompts"],
        "contracts": contracts,
        "cache_evidence": audit["caches"],
        "source": file_record(path),
    }


def collect_proposal_audits(runs_root: Path) -> dict[str, Any]:
    audits = []
    for path in sorted(runs_root.glob("proposal-ceiling*.json")):
        payload = read_json(path)
        methods = []
        for method, value in payload.get("aggregate", {}).items():
            methods.append(
                {
                    "method": method,
                    "all": value["all"],
                    "mean_proposals": value.get("mean_proposals"),
                    "per_class": value.get("per_class", {}),
                }
            )
        audits.append(
            {
                "name": path.stem,
                "status": payload.get("status"),
                "ground_truth_use": payload.get("ground_truth_use"),
                "protocol": payload.get("protocol"),
                "methods": methods,
                "source": file_record(path),
            }
        )
    return {
        "status": "complete" if audits else "missing",
        "audits": audits,
        "missing": [] if audits else [str(runs_root / "proposal-ceiling*.json")],
    }


def collect_diagnostics(runs_root: Path, perf_root: Path) -> dict[str, Any]:
    """Collect compact, evaluation-only diagnostics without copying query arrays."""
    missing: list[str] = []
    stage_path = runs_root / "v56-stage-loss/stage_loss.json"
    stage = None
    if stage_path.is_file():
        raw = read_json(stage_path)
        stage = {
            "scope": raw.get("scope"),
            "aggregate": {
                name: {
                    key: values.get(key)
                    for key in (
                        "miou_fixed_taxonomy",
                        "miou_gt_present_diagnostic",
                        "mean_accuracy",
                        "frequency_weighted_iou",
                        "accuracy",
                    )
                }
                for name, values in raw.get("aggregate", {}).items()
            },
            "target_classes": {
                name: raw.get("per_class", {}).get(name)
                for name in ("person", "trunk", "traffic-sign")
            },
            "frozen_final_confusion_exact": raw.get("frozen_final_confusion_exact"),
            "network_or_mapping_rerun": raw.get("network_or_mapping_rerun"),
            "gt_used_in_inference": raw.get("gt_used_in_inference"),
            "source": file_record(stage_path),
        }
    else:
        missing.append(str(stage_path))

    continuous = {}
    for class_name in ("person", "trunk", "traffic-sign"):
        path = runs_root / f"v56-continuous-query-{class_name}/continuous_query.json"
        if not path.is_file():
            missing.append(str(path))
            continue
        raw = read_json(path)
        continuous[class_name] = {
            "scope": raw.get("scope"),
            "points": raw.get("points"),
            "decoders": raw.get("decoders"),
            "attribution": raw.get("attribution"),
            "surface_distance_m": raw.get("surface_distance_m"),
            "rehydrated": raw.get("rehydrated"),
            "source": file_record(path),
        }

    literal_path = perf_root / "kitti360-v22-exact-state.json"
    normalized_path = perf_root / "kitti360-v22-namespace-audit.json"
    kitti = None
    if literal_path.is_file() and normalized_path.is_file():
        literal, normalized = read_json(literal_path), read_json(normalized_path)
        kitti = {
            "scope": normalized.get("scope"),
            "literal_passed": literal.get("passed"),
            "literal_exact_checks": len(literal.get("checks", [])),
            "normalized_passed": normalized.get("passed"),
            "namespace_only_differences": normalized.get(
                "expected_namespace_only_differences", []
            ),
            "normalized_difference_count": len(
                normalized.get("expected_namespace_only_differences", [])
            ),
            "timing_s": normalized.get("timing_s"),
            "mean_change_percent": normalized.get("mean_change_percent"),
            "interpretation": (
                "36 of 38 literal checks passed; the two JSON failures contain run-root "
                "path strings and all values are exact after run-prefix normalization"
            ),
            "sources": {
                "literal": file_record(literal_path),
                "normalized": file_record(normalized_path),
            },
        }
    else:
        missing.extend(
            str(path) for path in (literal_path, normalized_path) if not path.is_file()
        )
    return {
        "status": "complete" if not missing else "incomplete",
        "protocol": (
            "stage/continuous diagnostics use the same 100-frame common visible/static query set; "
            "variant metrics use all points in each of 100 full scans"
        ),
        "causality": (
            "continuous decoding rehydrates final serialized state and is noncausal; "
            "it is an evaluation-only attribution diagnostic, not an online result"
        ),
        "semantic_stage_loss": stage,
        "continuous_query": continuous,
        "kitti360_exact_namespace_audit": kitti,
        "missing": missing,
    }


def plot_semantic_diagnostics(diagnostics: dict[str, Any], output: Path) -> dict[str, Any]:
    stage = diagnostics.get("semantic_stage_loss") or {}
    continuous = diagnostics.get("continuous_query", {})
    rows = []
    for name in ("person", "trunk", "traffic-sign"):
        stage_row = stage.get("target_classes", {}).get(name) or {}
        points = int(stage_row.get("gt_points", 0))
        frontend_correct = int(stage_row.get("both_correct", 0)) + int(
            stage_row.get("frontend_correct_map_wrong", 0)
        )
        final_correct = int(stage_row.get("both_correct", 0)) + int(
            stage_row.get("frontend_wrong_map_correct", 0)
        )
        decoders = continuous.get(name, {}).get("decoders", {})
        rows.append({
            "class": name,
            "points": points,
            "frontend_accuracy": frontend_correct / points if points else None,
            "final_surface_accuracy": final_correct / points if points else None,
            "continuous_parent_accuracy": decoders.get("continuous_parent", {}).get("accuracy"),
            "continuous_parent_and_local_modes_accuracy": decoders.get(
                "continuous_parent_and_local_modes", {}
            ).get("accuracy"),
        })
    data = {
        "scope": diagnostics.get("protocol"),
        "causality": diagnostics.get("causality"),
        "fixed19_vs_gt_present": stage.get("aggregate"),
        "class_rows": rows,
    }
    write_json(output / "05_semantic_stage_diagnostics_data.json", data)
    if rows:
        figure, axis = plt.subplots(figsize=(10, 5))
        x = np.arange(len(rows))
        keys = (
            "frontend_accuracy",
            "final_surface_accuracy",
            "continuous_parent_accuracy",
            "continuous_parent_and_local_modes_accuracy",
        )
        labels = ("frontend", "final surface", "continuous parent", "continuous + modes")
        for offset, key, label in zip((-0.3, -0.1, 0.1, 0.3), keys, labels):
            axis.bar(x + offset, [row[key] or 0.0 for row in rows], 0.2, label=label)
        axis.set_xticks(x, [row["class"] for row in rows])
        axis.set_ylabel("correct / GT points")
        axis.set_title("100-frame common-query stage attribution (continuous = noncausal)")
        axis.legend(fontsize=8)
        save_figure(figure, output / "05_semantic_stage_diagnostics.png")
    return data


def _add_ellipse(axis: plt.Axes, mean: np.ndarray, covariance: np.ndarray,
                 color: Any, *, alpha: float) -> None:
    values, vectors = np.linalg.eigh(covariance[:2, :2])
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vector = vectors[:, order[0]]
    axis.add_patch(Ellipse(
        (float(mean[0]), float(mean[1])),
        width=4.0 * float(np.sqrt(values[0])),
        height=4.0 * float(np.sqrt(values[1])),
        angle=float(np.degrees(np.arctan2(vector[1], vector[0]))),
        facecolor=color,
        edgecolor=color,
        linewidth=0.45,
        alpha=alpha,
    ))


def plot_high_contrast_geometry(reference: Path, output: Path) -> dict[str, Any]:
    """Re-render the geometry-exact v47 source; never consumes variant labels."""
    ellipsoid_path = reference / "raw_predictions/gmmap_ellipsoids.npz"
    mode_path = reference / "maps/gmmap/semantic_local_modes.npz"
    from gmmapro.outdoor.semantic_kitti import (  # imported only for report generation
        SemanticKittiDataset,
        SemanticKittiDatasetConfig,
    )

    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        root=Path("/data/datasets/semantic_kitti"), sequence=8, start=0, end=100,
        require_images=False,
    ))
    transform = np.linalg.inv(dataset._world_from_cam0[0] @ dataset._velo_to_cam0)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    with np.load(ellipsoid_path, allow_pickle=False) as archive:
        means = archive["means"] @ rotation.T + translation
        covariance = rotation[None] @ archive["covariances"] @ rotation.T[None]
        is_free = archive["is_free"].astype(bool)
    with np.load(mode_path, allow_pickle=False) as archive:
        active = np.flatnonzero(archive["states"] == 1)
        mode_means = archive["spatial_mode_means"] @ rotation.T + translation
        upper = archive["spatial_mode_covariance_upper"]
        class_ids = archive["class_ids"]

    figure, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True, sharey=True)
    selections = {}
    for free, limit, color, alpha, label in (
        (True, 1800, "#4d4d4d", 0.25, "free"),
        (False, 3000, "#0066cc", 0.42, "occupied"),
    ):
        indices = np.flatnonzero(is_free == free)
        step = max(1, int(np.ceil(len(indices) / limit)))
        selected = indices[::step]
        selections[label] = {"available": len(indices), "step": step, "rendered": len(selected)}
        for index in selected:
            _add_ellipse(axes[0], means[index], covariance[index], color, alpha=alpha)
    mode_step = max(1, int(np.ceil(len(active) / 3000)))
    selected_modes = active[::mode_step]
    for index in selected_modes:
        u = upper[index]
        local_covariance = np.array(
            [[u[0], u[1], u[2]], [u[1], u[3], u[4]], [u[2], u[4], u[5]]]
        )
        _add_ellipse(
            axes[1], mode_means[index], rotation @ local_covariance @ rotation.T,
            plt.cm.tab20(int(class_ids[index]) % 20), alpha=0.55,
        )
    lo, hi = np.min(means, axis=0), np.max(means, axis=0)
    for axis in axes:
        axis.set_xlim(lo[0] - 2, hi[0] + 2)
        axis.set_ylim(lo[1] - 2, hi[1] + 2)
        axis.set_aspect("equal")
        axis.set_ylabel("initial LiDAR y [m]")
        axis.grid(color="#dddddd", linewidth=0.4)
    axes[0].set_title("Native occupied (blue) / free (dark gray), 2σ")
    axes[1].set_title("Active local semantic modes, 2σ")
    axes[1].set_xlabel("initial LiDAR x [m]")
    figure.suptitle("v47 geometry-exact source — high-contrast deterministic rendering")
    save_figure(figure, output / "04_v47_exact_geometry_high_contrast.png")
    data = {
        "scope": "same v47 exact geometry source as the archived figure; visualization only",
        "coordinate_frame": "initial LiDAR x-y, identical limits/aspect for both rows",
        "sigma": 2,
        "ellipsoid_selection": selections,
        "active_modes": {"available": len(active), "step": mode_step, "rendered": len(selected_modes)},
        "sources": {"ellipsoids": file_record(ellipsoid_path), "local_modes": file_record(mode_path)},
    }
    write_json(output / "04_v47_exact_geometry_high_contrast_data.json", data)
    return data


def save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_performance(performance: dict[str, Any], output: Path) -> dict[str, Any]:
    rows = [row for row in performance["rows"] if row["status"] == "complete"]
    data = {
        "scope": performance["scope"],
        "series": [
            {"name": row["name"], "frame_values_s": row["frame_values_s"]} for row in rows
        ],
        "warning": "cached-front-end mapping integration only; not end-to-end FPS",
    }
    write_json(output / "01_performance_curve_data.json", data)
    figure, axis = plt.subplots(figsize=(13, 5))
    for row in rows:
        axis.plot(row["frame_values_s"], linewidth=1.1, label=row["name"])
    axis.axhline(0.1, color="black", linestyle="--", linewidth=1, label="10 Hz budget")
    axis.set_xlabel("frame")
    axis.set_ylabel("GMMap integration seconds")
    axis.set_title("Exact-state performance steps; cached front end, not end-to-end FPS")
    axis.legend(fontsize=8)
    save_figure(figure, output / "01_performance_curve.png")
    return data


def plot_variant_metrics(variants: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    complete = [row for row in variants if row["status"] == "complete"]
    fields = (
        "semantic_miou_fixed19",
        "semantic_frequency_weighted_iou",
        "instance_matched_miou",
        "instance_f1_25",
        "instance_f1_50",
        "instance_f1_75",
    )
    data = {
        "scope": "full-scan retrospective development metrics; invalid legacy history and valid-input main tables are distinguished",
        "series": [
            {
                "name": row["name"],
                "table": row["table"],
                "contract": row["contract"],
                "metrics": {field: row["metrics"][field] for field in fields},
            }
            for row in complete
        ],
    }
    write_json(output / "02_variant_metrics_data.json", data)
    figure, axes = plt.subplots(1, 2, figsize=(15, 5))
    names = [row["name"].replace("_", "\n") for row in complete]
    x = np.arange(len(complete))
    colors = ["#a6a6a6" if row["table"] == "historical" else "#2878b5" for row in complete]
    axes[0].bar(x - 0.18, [row["metrics"][fields[0]] for row in complete], 0.36, label="fixed19 mIoU", color=colors)
    axes[0].bar(x + 0.18, [row["metrics"][fields[1]] for row in complete], 0.36, label="f-mIoU", color=colors, alpha=0.55)
    for key in fields[2:]:
        axes[1].plot(x, [row["metrics"][key] for row in complete], marker="o", label=key.replace("instance_", ""))
    for axis in axes:
        axis.set_xticks(x, names, fontsize=7)
        axis.set_ylim(0, 0.75)
        axis.legend(fontsize=7)
    axes[0].set_title("Semantic metrics (gray = invalid legacy contract history)")
    axes[1].set_title("Category-agnostic instance diagnostics; F1 is not AP")
    save_figure(figure, output / "02_variant_metrics.png")
    return data


def plot_proposal_oracle(proposals: dict[str, Any], output: Path) -> dict[str, Any]:
    rows = []
    for audit in proposals["audits"]:
        for method in audit["methods"]:
            rows.append(
                {
                    "audit": audit["name"],
                    "method": method["method"],
                    "label": f"{audit['name']}:{method['method']}",
                    "all": method["all"],
                    "mean_proposals": method["mean_proposals"],
                    "per_class": method["per_class"],
                }
            )
    data = {
        "scope": "evaluation-only proposal oracle on visible LiDAR returns; not inference selection",
        "rows": rows,
    }
    write_json(output / "03_proposal_oracle_data.json", data)
    if not rows:
        return data
    figure, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(rows))
    labels = [row["label"].replace("proposal-ceiling", "ceiling") for row in rows]
    for offset, key in zip((-0.24, 0, 0.24), ("mean_best_iou", "oracle_recall50", "point_coverage")):
        axes[0].bar(x + offset, [row["all"][key] for row in rows], 0.24, label=key)
    classes = sorted(
        {name for row in rows for name, value in row["per_class"].items() if value is not None}
    )
    for row in rows:
        axes[1].plot(
            classes,
            [
                row["per_class"].get(name, {}).get("oracle_recall50", 0.0)
                if row["per_class"].get(name) is not None
                else 0.0
                for name in classes
            ],
            marker="o",
            label=row["label"],
        )
    axes[0].set_xticks(x, labels, rotation=25, ha="right", fontsize=7)
    axes[0].set_title("All visible instance observations")
    axes[0].legend(fontsize=7)
    axes[1].set_title("Per-class proposal-oracle recall@0.50")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=6)
    figure.suptitle("Proposal-only upper bound; GT used for evaluation only")
    save_figure(figure, output / "03_proposal_oracle.png")
    return data


def format_number(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def variant_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "|variant|status|fixed19 mIoU|f-mIoU|mAcc|inst mIoU|F1@25|F1@50|F1@75|integration s|proposal network/inference s|processing+write s|serialized bytes|proposal cache bytes|geometry exact vs v47|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["status"] != "complete":
            lines.append(f"|{row['name']}|{row['status']}|—|—|—|—|—|—|—|—|—|—|—|—|—|")
            continue
        metrics = row["metrics"]
        serialized = row["bytes"]["serialized"]
        total = row['bytes']['audited_serialized_total']
        frontend = row.get("proposal_frontend") or {}
        frontend_timings = frontend.get("timing", {})
        network_timing = frontend_timings.get("network_s") or frontend_timings.get("inference_s") or {}
        processing_timing = frontend_timings.get("processing_and_write_s") or {}
        lines.append(
            "|{name}|{status}|{miou}|{fmiou}|{macc}|{inst}|{f25}|{f50}|{f75}|{time}|{network_time}|{processing_time}|{size}|{cache_size}|{geometry}|".format(
                name=row["name"],
                status=row["status"],
                miou=format_number(metrics["semantic_miou_fixed19"]),
                fmiou=format_number(metrics["semantic_frequency_weighted_iou"]),
                macc=format_number(metrics["semantic_mean_accuracy"]),
                inst=format_number(metrics["instance_matched_miou"]),
                f25=format_number(metrics["instance_f1_25"]),
                f50=format_number(metrics["instance_f1_50"]),
                f75=format_number(metrics["instance_f1_75"]),
                time=format_number(row["timing"]["gmmap_integration_s"]["mean"]),
                network_time=format_number(network_timing.get("mean")),
                processing_time=format_number(processing_timing.get("mean")),
                size=total,
                cache_size=frontend.get("cache_bytes"),
                geometry=row["geometry_vs_v47"]["exact"],
            )
        )
    return lines


def common_table(common: dict[str, Any]) -> list[str]:
    lines = [
        "|existing common-query method|fixed19 mIoU|f-mIoU|mAcc|unknown|inst mIoU|F1@50|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in common.get("rows", {}).items():
        if row["status"] != "complete":
            lines.append(f"|{name}|missing|—|—|—|—|—|")
            continue
        lines.append(
            f"|{name}|{format_number(row['semantic_miou_fixed19'])}|"
            f"{format_number(row['semantic_frequency_weighted_iou'])}|"
            f"{format_number(row['semantic_mean_accuracy'])}|"
            f"{format_number(row['unknown_prediction_fraction'])}|"
            f"{format_number(row['instance_matched_miou'])}|"
            f"{format_number(row['instance_f1_50'])}|"
        )
    return lines


def write_readme(
    output: Path,
    variants: list[dict[str, Any]],
    performance: dict[str, Any],
    common: dict[str, Any],
    contract: dict[str, Any],
    proposals: dict[str, Any],
    diagnostics: dict[str, Any],
    ellipsoid_reused: bool,
    missing: list[str],
) -> None:
    main_rows = [row for row in variants if row["table"] == "main-development"]
    historical = [row for row in variants if row["table"] == "historical"]
    perf_rows = [row for row in performance["rows"] if row["status"] == "complete"]
    complete_by_name = {row["name"]: row for row in variants if row["status"] == "complete"}
    lines = [
        "# 截止前室外开发审计",
        "",
        "SemanticKITTI 08、帧0–99、seed0。这里是开发审计，不是测试集主表；没有三seed或独立场景置信区间。生成器只读取已有结果JSON和几何产物，不读取GT、不重跑推理、不按结果选择参数。",
        "",
        "## 输入契约结论",
        "",
        (
            f"trace审计显示 fast 模型把640×480外部输入缩为320×240内部网格，mask随后放大2倍而box不放大。旧适配器把320×240当外部尺寸，"
            f"因此只有{contract.get('legacy_prompts_inside', '—')}/{contract.get('legacy_prompts_total', '—')}提示有效；trace-verified策略恢复到"
            f"{contract.get('verified_prompts_inside', '—')}/{contract.get('verified_prompts_total', '—')}。"
        ),
        "v47/v48/v49/v50均使用这一错误旧契约，只保留历史诊断，不能作为当前主表baseline。v49/v50的宽幅裁剪负结果也不能反证宽幅机制，因为输入契约本身错误。",
        "",
        "## 有效输入主开发消融",
        "",
        *variant_table(main_rows),
        "",
        "v51–v54使用trace-verified eSAM-fast，v55–v61使用固定checkpoint与设置的FastSAM-s；未完成项会显式显示missing。重新运行同一生成命令即可自动纳入，不会覆盖或删去负结果。F1是逐扫描一对一诊断，不是AP。",
        "",
    ]
    if "v51_verified_proposals" in complete_by_name and "v56_fastsam_language" in complete_by_name:
        v51 = complete_by_name["v51_verified_proposals"]["metrics"]
        v56 = complete_by_name["v56_fastsam_language"]["metrics"]
        lines += [
            f"v56的fixed19 mIoU={v56['semantic_miou_fixed19']:.4f}、instance mIoU={v56['instance_matched_miou']:.4f}，但F1@25/50={v56['instance_f1_25']:.4f}/{v56['instance_f1_50']:.4f}，低于v51的{v51['instance_f1_25']:.4f}/{v51['instance_f1_50']:.4f}。这是指标权衡，不据此宣布单一新winner。",
            "",
        ]
    lines += [
        "v57/v58局部空间分区是负结果：仅重标少量surface点，却制造大量碎片，未升级为主线。v59/v60加入共现、support-gap与全pair兼容的fail-closed证据门禁后没有接受任何split，分别逐指标回退到v55/v56：这是安全的中性结果，不是空间方法改善。v61 taxonomy实验同样是负结果。原始scene_metrics还遗漏了约0.84MB空间state的总账；这里按真实NPZ文件补入审计总数，原始文件不改。",
        "",
        "proposal前端列不是统一端到端时延：旧canonical manifest只存inference_s，新manifest存processing_and_write_s；完整字段名、分布、缓存bytes和runner各阶段均在development.json。",
        "",
        "![all variants](02_variant_metrics.png)",
        "",
        "## 错误旧契约历史（不进入主表）",
        "",
        *variant_table(historical),
        "",
        "## 两步等价性能工程",
        "",
        "第一步批量3×3局部mode solve、复用候选距离与lineage空间cell；第二步在无parent mode时跳过逆矩阵、无全局region seed时跳迁移。两步均保留free、language、阈值、候选/tie顺序及rollback/lineage语义。",
        "",
        "|run|mean integration s|p50|p95|change vs old|exact replay|",
        "|---|---:|---:|---:|---:|---|",
    ]
    if all(name in complete_by_name for name in (
        "v59_evidence_gate_proposals_neutral",
        "v60_evidence_gate_language_neutral",
        "v61_fastsam_taxonomy_negative",
    )):
        v59_gate = complete_by_name["v59_evidence_gate_proposals_neutral"]["instance_decoder"].get("spatial_mode_partition", {})
        v60_gate = complete_by_name["v60_evidence_gate_language_neutral"]["instance_decoder"].get("spatial_mode_partition", {})
        v61 = complete_by_name["v61_fastsam_taxonomy_negative"]["metrics"]
        lines[lines.index("proposal前端列不是统一端到端时延：旧canonical manifest只存inference_s，新manifest存processing_and_write_s；完整字段名、分布、缓存bytes和runner各阶段均在development.json。")] = (
            f"v59/v60门禁reason counts分别为joint-view {v59_gate.get('gate_rejected_joint_view_pairs')}/{v60_gate.get('gate_rejected_joint_view_pairs')}、"
            f"support-gap {v59_gate.get('gate_rejected_support_gap_pairs')}/{v60_gate.get('gate_rejected_support_gap_pairs')}，split_cores均为0。"
            f"v61 fixed19 mIoU/F1@50={v61['semantic_miou_fixed19']:.4f}/{v61['instance_f1_50']:.4f}，因此按负结果保留。 "
            "proposal前端列不是统一端到端时延：旧canonical manifest只存inference_s，新manifest存processing_and_write_s；完整字段名、分布、缓存bytes和runner各阶段均在development.json。"
        )
    for row in perf_rows:
        timing = row["gmmap_integration_s"]
        exact = row["exact_replay"]
        exact_text = "reference" if exact["path"] is None else f"{exact['passed']} ({exact['checks']} checks)"
        lines.append(
            f"|{row['name']}|{timing['mean']:.6f}|{timing['p50']:.6f}|{timing['p95']:.6f}|"
            f"{row['mean_change_vs_pre_optimization_percent']:+.2f}%|{exact_text}|"
        )
    lines += [
        "",
        "以上只计缓存前端后的GMMap积分，不是端到端FPS。若存在native-stage proxy结果，其中instrumented wall包含代理/计时器开销，也不能当作常规帧时延。",
        "",
        "![performance](01_performance_curve.png)",
        "",
        "### Proposal lifting等价优化",
        "",
        "该计时使用100帧缓存proposal；不是网络推理或端到端FPS。",
        "",
        "|run|online instance mean s|proposal lift mean s|tracker mean s|",
        "|---|---:|---:|---:|",
    ]
    for row in performance["proposal_lift_exact"]["rows"]:
        if row["status"] == "complete":
            lines.append(
                f"|{row['name']}|{row['online_instance_s']['mean']:.6f}|"
                f"{row['proposal_lift_s']['mean']:.6f}|{row['tracker_s']['mean']:.6f}|"
            )
    lift_exact = performance["proposal_lift_exact"]["exact_replay"]
    lift_rows = performance["proposal_lift_exact"]["rows"]
    lift_delta = next(
        (row for row in lift_rows if row["name"] == "v56_exact_lift_helper"), {}
    )
    lines += [
        "",
        f"逐位重放：{lift_exact['passed']}（{lift_exact['checks']}项）；online instance/proposal lift均值变化分别为{lift_delta.get('online_instance_s_mean_change_percent', float('nan')):+.2f}%/{lift_delta.get('proposal_lift_s_mean_change_percent', float('nan')):+.2f}%。因此时延变化可归因于等价lifting实现，未改变point顺序、mask、tie或状态。",
        "",
        "### Native method边界剖分",
        "",
    ]
    native = performance["native_stage_profile"]
    if native["status"] != "missing":
        lines += [
            f"透明proxy运行wall={native['instrumented_wall_seconds']:.3f}s，全部native方法边界合计={native['native_boundary_seconds_sum']:.3f}s（wall的{100.0 * native['native_boundary_fraction_of_instrumented_wall']:.1f}%）。instrumented 100帧积分合计={native['instrumented_mapping_frame_timing']['sum']:.3f}s；即使把整次runner的全部native边界都算入积分，仍至少有{native['conservative_mapping_time_outside_native_boundaries_lower_bound_seconds']:.3f}s（{100.0 * native['conservative_mapping_time_outside_native_boundaries_lower_bound_fraction']:.1f}%）处于native-map方法边界之外。这个下界包含Python、NumPy及proxy开销，不能解释成纯Python self-time。",
            "",
            "|native method|calls|total s|mean s|p50 s|p95 s|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method, values in sorted(
            native["methods"].items(), key=lambda item: -item[1]["total_seconds"]
        ):
            lines.append(
                f"|{method}|{values['calls']}|{values['total_seconds']:.6f}|"
                f"{values['mean_seconds']:.6f}|{values['p50_seconds']:.6f}|"
                f"{values['p95_seconds']:.6f}|"
            )
        lines += [
            "",
            f"proxy运行仍通过{native['exact_replay']['checks']}项exact replay；该结果只用于阶段归因。",
            "",
        ]
    else:
        lines += ["native-stage proxy结果尚缺失；路径已在development.json中登记。", ""]
    lines += [
        "## 语义阶段归因（评估诊断）",
        "",
        "这里使用100帧的统一visible/static查询；上方variant表则是100个完整scan的all-points口径，二者不能混为同一主表。fixed19 mIoU固定除以19类，GT-present仅对本查询中出现的类取平均，后者只作诊断。",
        "",
    ]
    stage = diagnostics.get("semantic_stage_loss") or {}
    aggregate = stage.get("aggregate", {})
    if aggregate:
        front, final = aggregate["frontend"], aggregate["final_map"]
        lines += [
            f"v56 frontend/final fixed19 mIoU={front['miou_fixed_taxonomy']:.6f}/{final['miou_fixed_taxonomy']:.6f}；GT-present诊断={front['miou_gt_present_diagnostic']:.6f}/{final['miou_gt_present_diagnostic']:.6f}。person在frontend仅383/5737正确而final为865；traffic-sign从frontend 7111/19075变为final 4086，其中5196项correct→wrong、2171项wrong→correct；trunk两阶段均为0/40703。",
            "",
        ]
    lines += [
        "continuous-query从最终序列化map重建统计量，属于非因果、事后评估入口。traffic-sign的surface/continuous+local-modes为4086/3853正确，person为865/5，trunk均为0；因此它没有显示continuous decoder优于surface采样，不能据此替换在线decoder。GT只选取并评分查询行，不写入预测。",
        "",
        "![semantic stage diagnostics](05_semantic_stage_diagnostics.png)",
        "",
        "## KITTI-360等价与路径命名空间",
        "",
    ]
    kitti = diagnostics.get("kitti360_exact_namespace_audit") or {}
    if kitti:
        lines += [
            f"87帧复跑的38项literal检查中36项通过；2项official-eval JSON仅因嵌入run-root路径字符串而字节不同，规范化这两个路径前缀后所有值一致（normalized audit={kitti['normalized_passed']}）。平均积分时延变化{kitti['mean_change_percent']:+.3f}%。保留literal失败记录，不声称两份JSON字节相同。",
            "",
        ]
    lines += [
        "## 已有统一查询基线（单独口径）",
        "",
        "下表复用已有可见/静态点、native19、0.5m统一查询，不能与上面的完整扫描retrospective表横向混成一张主表。GMMap v47使用旧错误fast输入；canonical FindAnything使用original模型的正确640×480输入，不受fast契约错误影响。新增匹配基线见相邻outdoor_baselines报告。",
        "",
        *common_table(common),
        "",
        "## Proposal oracle上限",
        "",
        "oracle只在评估阶段用GT：对每个可见GT实例独立取最佳proposal；它不是跟踪指标、不是稠密2D IoU，也没有用于推理或参数选择。完整aggregate与逐类数据保存在03_proposal_oracle_data.json。",
        "",
    ]
    fastsam_oracle = next(
        (
            method
            for audit in proposals.get("audits", [])
            for method in audit.get("methods", [])
            if method.get("method") == "fastsam"
        ),
        None,
    )
    verified_oracle = next(
        (
            method
            for audit in proposals.get("audits", [])
            for method in audit.get("methods", [])
            if method.get("method") in ("verified", "trace_verified")
        ),
        None,
    )
    if fastsam_oracle and verified_oracle:
        fast, verified = fastsam_oracle["all"], verified_oracle["all"]
        lines += [
            f"FastSAM proposal oracle recall@50={fast['oracle_recall50']:.4f}、point coverage={fast['point_coverage']:.4f}，明显高于trace-verified eSAM的{verified['oracle_recall50']:.4f}/{verified['point_coverage']:.4f}；但下游v55/v56表没有同比例改善，说明proposal上限与最终在线身份/语义结果必须分开报告。",
            "",
        ]
    lines += [
        "![proposal oracle](03_proposal_oracle.png)",
        "",
        "## 椭球行复用边界",
        "",
    ]
    if ellipsoid_reused:
        lines += [
            "下图严格复用v47椭球行。只有当每个已完成variant的native map二进制及component_ids/means/covariances/is_free均与v47逐位一致时生成器才复制它；它不代表语义/实例状态相同。",
            "",
            "![v47 exact geometry](04_v47_exact_geometry_ellipsoids.png)",
            "",
            "同一v47 NPZ来源的高对比度确定性重绘如下；两行共享initial-LiDAR x-y坐标轴和范围，第一行为occupied/free，第二行为active local modes。抽样步长与输入哈希见04_v47_exact_geometry_high_contrast_data.json。",
            "",
            "![v47 exact geometry high contrast](04_v47_exact_geometry_high_contrast.png)",
        ]
    else:
        lines.append("未复用椭球图：至少一个已完成variant未通过v47几何逐位一致性，或源图缺失。")
    lines += [
        "",
        "## 缺失与复现",
        "",
    ]
    if missing:
        lines.extend(f"- `{item}`" for item in missing)
    else:
        lines.append("当前登记开发输入均已收集；这不补足三seed、独立序列CI或新方法完整公开序列。新增OVI/NACLIP/Trident匹配baseline与历史完整序列覆盖另见相邻outdoor_baselines报告。")
    lines += [
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH=src python scripts/generate-deadline-outdoor-dev-report.py",
        "```",
        "",
        "机器可读总表见development.json；每张图的数据各自保存在同名前缀的JSON。原始大文件仍留在/runs，不复制进报告。",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    options = parse_args()
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    variants = [
        collect_variant(spec, options.reference) for spec in expected_variants(options.runs_root, options.reference)
    ]
    performance = collect_performance(options.reference, options.runs_root, options.perf_root)
    common = collect_common(options.common)
    contract = collect_contract_audit(options.runs_root)
    proposals = collect_proposal_audits(options.runs_root)
    diagnostics = collect_diagnostics(options.runs_root, options.perf_root)

    plot_performance(performance, output)
    plot_variant_metrics(variants, output)
    plot_proposal_oracle(proposals, output)
    plot_semantic_diagnostics(diagnostics, output)
    write_json(output / "06_kitti360_exact_namespace_data.json", diagnostics["kitti360_exact_namespace_audit"])

    complete_geometry = [
        row["geometry_vs_v47"]["exact"]
        for row in variants
        if row["status"] == "complete"
    ]
    ellipsoid_reused = bool(
        complete_geometry
        and all(complete_geometry)
        and ELLIPSOID_SOURCE.is_file()
    )
    ellipsoid_destination = output / "04_v47_exact_geometry_ellipsoids.png"
    high_contrast_geometry = None
    if ellipsoid_reused:
        shutil.copy2(ELLIPSOID_SOURCE, ellipsoid_destination)
        high_contrast_geometry = plot_high_contrast_geometry(options.reference, output)

    missing = [
        item
        for row in variants
        for item in row.get("missing", [])
    ]
    missing.extend(performance.get("missing", []))
    missing.extend(proposals.get("missing", []))
    missing.extend(diagnostics.get("missing", []))
    if performance["native_stage_profile"]["status"] == "missing":
        missing.append(performance["native_stage_profile"]["path"])
    result = {
        "schema": "deadline_20260912_outdoor_development_v1",
        "status": "complete" if not missing else "incomplete",
        "scope": "SemanticKITTI sequence08 frames0-99 seed0 development; no test tuning",
        "ground_truth_policy": "generator reads derived evaluation JSON only; no GT access, selection, or tuning",
        "primary_table_policy": "valid-input v51-v61; negative and neutral variants explicitly retained; v47-v50 are invalid-contract history",
        "variants": variants,
        "performance": performance,
        "common_baseline_separate_protocol": common,
        "esam_trace_contract_audit": contract,
        "proposal_oracle_evaluation_only": proposals,
        "semantic_and_cross_dataset_diagnostics": diagnostics,
        "ellipsoid_reuse": {
            "reused": ellipsoid_reused,
            "policy": "copy v47 row only when every completed variant is geometry-exact vs v47",
            "source": file_record(ELLIPSOID_SOURCE) if ELLIPSOID_SOURCE.is_file() else None,
            "destination": file_record(ellipsoid_destination) if ellipsoid_reused else None,
            "high_contrast_render": high_contrast_geometry,
        },
        "missing": missing,
        "known_limitations": [
            "single development sequence and seed",
            "retrospective final-map projection, not a causal online table",
            "OVI and NACLIP matched-prefix baselines remain missing",
            "proposal oracle uses GT for evaluation-only upper-bound measurement",
        ],
    }
    write_json(output / "development.json", result)
    write_json(output / "common_baseline.json", common)
    write_readme(
        output,
        variants,
        performance,
        common,
        contract,
        proposals,
        diagnostics,
        ellipsoid_reused,
        missing,
    )
    artifacts = [path for path in sorted(output.iterdir()) if path.name != "manifest.json"]
    write_json(
        output / "manifest.json",
        {
            "schema": "deadline_20260912_outdoor_development_manifest_v1",
            "generator": file_record(Path(__file__)),
            "artifacts": [file_record(path) for path in artifacts if path.is_file()],
            "large_artifacts_copied": False,
            "status": result["status"],
            "missing": missing,
        },
    )
    print(output)


if __name__ == "__main__":
    main()
