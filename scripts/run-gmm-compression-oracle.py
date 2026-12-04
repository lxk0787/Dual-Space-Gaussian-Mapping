#!/usr/bin/env python3
"""Run the frozen-surface per-instance GMM compression architecture oracle."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = PROJECT_ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(OVI_ROOT))

from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    allocations_for_budgets,
    assert_same_surface,
    decode_model,
    fit_per_instance_hierarchies,
    fragmentation_merge_diagnostics,
    instance_to_semantic_mapping,
    model_for_budget,
    representation_fidelity,
    save_model,
    semantic_labels_from_instances,
    surface_labels,
    surface_positions,
    write_labeled_surface,
)


def parse_source(values):
    if len(values) != 4:
        raise argparse.ArgumentTypeError(
            "source requires NAME INSTANCE_PLY SEMANTIC_PLY OBJECT_TABLE"
        )
    name, instance, semantic, object_table = values
    return {
        "name": name,
        "instance": Path(instance).resolve(),
        "semantic": None if semantic == "-" else Path(semantic).resolve(),
        "object_table": None if object_table == "-" else Path(object_table).resolve(),
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, np.generic):
        return finite_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as destination:
        json.dump(
            finite_json(value),
            destination,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )


def write_compact_semantic_table(path, mapping):
    """Serialize the frozen final instance->semantic result in one common schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.Struct("<8sII")
    record = struct.Struct("<IH2x")
    with path.open("wb") as destination:
        destination.write(header.pack(b"SEMIDV1\0", 1, len(mapping)))
        for instance_id, semantic_id in sorted(mapping.items()):
            destination.write(record.pack(int(instance_id), int(semantic_id)))
    return {
        "path": str(path.resolve()),
        "actual_serialized_bytes": int(path.stat().st_size),
        "header_bytes": header.size,
        "bytes_per_instance": record.size,
        "instance_count": len(mapping),
        "sha256": sha256(path),
    }


def run_official_evaluation(
    scene,
    seed,
    gt_instance,
    gt_semantic,
    predicted_instance,
    predicted_semantic,
    output_directory,
):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output = output_directory / "scene_metrics.json"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate-ovi-scene.py"),
        "--scene",
        scene,
        "--seed",
        str(seed),
        "--gt-instance",
        str(gt_instance),
        "--gt-semantic",
        str(gt_semantic),
        "--pred-instance",
        str(predicted_instance),
        "--pred-semantic",
        str(predicted_semantic),
        "--work-dir",
        str(output_directory / "work"),
        "--output",
        str(output),
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, text=True, capture_output=True)
    (output_directory / "evaluation.stdout.log").write_text(completed.stdout)
    (output_directory / "evaluation.stderr.log").write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError(
            "official evaluation failed with code {}: {}".format(
                completed.returncode, completed.stderr[-2000:]
            )
        )
    result = json.loads(output.read_text())
    result["oracle_evaluation_seconds"] = float(time.perf_counter() - started)
    write_json(output, result)
    return result


def semantic_output(
    template,
    source_instance_labels,
    source_semantic_ply,
    decoded_labels,
    output_path,
):
    source_semantic_labels = surface_labels(source_semantic_ply)
    mapping = instance_to_semantic_mapping(
        source_instance_labels, source_semantic_labels
    )
    reconstructed_source = semantic_labels_from_instances(
        source_instance_labels, mapping
    )
    mismatch = float(np.mean(reconstructed_source != source_semantic_labels))
    decoded_semantics = semantic_labels_from_instances(decoded_labels, mapping)
    write_labeled_surface(
        template,
        decoded_semantics,
        output_path,
        "Frozen source instance-to-semantic mapping; no VLM rerun",
        color_by_label=False,
    )
    return mapping, mismatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gt-instance", required=True)
    parser.add_argument("--gt-semantic", required=True)
    parser.add_argument(
        "--fitting-surface",
        default=None,
        help=(
            "Frozen common surface on which source labels are fitted and decoded. "
            "Defaults to the GT evaluation surface only for the auxiliary "
            "postprocessed-label-field oracle."
        ),
    )
    parser.add_argument("--projection-distance-threshold-m", type=float, default=0.05)
    parser.add_argument("--source", action="append", nargs=4, required=True)
    parser.add_argument(
        "--allow-source-subset",
        action="store_true",
        help=(
            "Allow a focused fitter/decoder ablation or the locked "
            "stable_track_gmm condition."
        ),
    )
    parser.add_argument("--budgets", default="128,256,512,1024,2048,4096")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--reference-ovi-map", default=None)
    parser.add_argument("--reference-ovi-object-table", default=None)
    parser.add_argument("--covariance-floor-m", type=float, default=0.01)
    parser.add_argument("--support-sigma", type=float, default=3.0)
    parser.add_argument("--minimum-points-per-component", type=int, default=8)
    parser.add_argument("--split-refinement-steps", type=int, default=3)
    parser.add_argument("--budget-size-exponent", type=float, default=0.5)
    parser.add_argument("--candidate-components", type=int, default=128)
    parser.add_argument(
        "--score-mode",
        choices=(
            "normalized_likelihood",
            "occupancy_support",
            "max_occupancy_support",
            "mahalanobis_support",
            "max_mahalanobis_support",
        ),
        default="normalized_likelihood",
    )
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.8)
    args = parser.parse_args()

    sources = [parse_source(value) for value in args.source]
    names = [item["name"] for item in sources]
    if len(names) != len(set(names)):
        raise ValueError("source names must be unique")
    required_names = {
        "ovi_label_oracle",
        "gt_instance_upper",
        "current_association_lower",
    }
    focused_names = required_names | {"stable_track_gmm"}
    if not args.allow_source_subset and set(names) != required_names:
        raise ValueError(
            "sources must be exactly {}".format(",".join(sorted(required_names)))
        )
    if args.allow_source_subset and not set(names).issubset(focused_names):
        raise ValueError(
            "focused source names must be an oracle condition or stable_track_gmm"
        )
    budgets = sorted(set(int(value) for value in args.budgets.split(",") if value))
    if not budgets or budgets[0] <= 0:
        raise ValueError("budgets must be positive")
    if args.support_sigma <= 0.0 or args.covariance_floor_m <= 0.0:
        raise ValueError("support sigma and covariance floor must be positive")
    if args.projection_distance_threshold_m <= 0.0:
        raise ValueError("projection distance threshold must be positive")

    if args.device != "cpu":
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise RuntimeError("CUDA runs require CUDA_DEVICE_ORDER=PCI_BUS_ID")
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError(
                "CUDA runs require an explicitly selected CUDA_VISIBLE_DEVICES"
            )
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_per_process_memory_fraction(
            float(args.gpu_memory_fraction), device=0
        )
        probe = torch.ones(1, device=args.device)
        del probe
        cuda_name = torch.cuda.get_device_name(0)
    else:
        cuda_name = None

    gt_instance_path = Path(args.gt_instance).resolve()
    gt_semantic_path = Path(args.gt_semantic).resolve()
    gt_instance = PlyData.read(str(gt_instance_path))
    gt_semantic = PlyData.read(str(gt_semantic_path))
    assert_same_surface(gt_instance, gt_semantic)
    gt_labels = surface_labels(gt_instance)
    gt_points = surface_positions(gt_instance)
    fitting_surface_path = (
        Path(args.fitting_surface).resolve()
        if args.fitting_surface is not None
        else gt_instance_path
    )
    fitting_surface = PlyData.read(str(fitting_surface_path))
    points = surface_positions(fitting_surface)
    unique_points, unique_inverse = np.unique(
        points, axis=0, return_inverse=True
    )
    if (
        points.shape == gt_points.shape
        and np.array_equal(points, gt_points)
    ):
        projection_distances = np.zeros(len(gt_points), dtype=np.float32)
        projection_indices = np.arange(len(gt_points), dtype=np.int64)
    else:
        projection_distances, projection_indices = cKDTree(points).query(
            gt_points, k=1, workers=args.workers
        )
    projection_matched = (
        projection_distances < args.projection_distance_threshold_m
    )

    def project_to_evaluation_surface(source_values):
        values = np.asarray(source_values)
        if len(values) != len(points):
            raise ValueError("source values differ from fitting-surface vertices")
        projected = np.zeros(len(gt_points), dtype=values.dtype)
        projected[projection_matched] = values[
            projection_indices[projection_matched]
        ]
        return projected

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "manifest"
    subprocess.run(
        [str(PROJECT_ROOT / "scripts" / "capture-run-manifest.sh"), str(manifest)],
        check=True,
    )

    reference_ovi_map = (
        Path(args.reference_ovi_map).resolve() if args.reference_ovi_map else None
    )
    reference_ovi_object = (
        Path(args.reference_ovi_object_table).resolve()
        if args.reference_ovi_object_table
        else None
    )
    reference_ovi_total = sum(
        path.stat().st_size
        for path in (reference_ovi_map, reference_ovi_object)
        if path is not None
    )
    resolved = {
        "schema_version": 1,
        "oracle_scope": (
            "per-instance label/support-only compression on a frozen common "
            "surface, followed by the official 5 cm 1-NN projection; excludes "
            "surface geometry from GMM bytes"
            if fitting_surface_path != gt_instance_path
            else (
                "auxiliary label/support-only compression on the frozen "
                "postprocessed GT evaluation surface; excludes surface geometry"
            )
        ),
        "scene": args.scene,
        "seed": args.seed,
        "budgets": budgets,
        "covariance_floor_m": args.covariance_floor_m,
        "support_sigma": args.support_sigma,
        "minimum_points_per_component": args.minimum_points_per_component,
        "split_refinement_steps": args.split_refinement_steps,
        "budget_size_exponent": args.budget_size_exponent,
        "candidate_components": args.candidate_components,
        "score_mode": args.score_mode,
        "chunk_size": args.chunk_size,
        "workers": args.workers,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_name": cuda_name,
        "cuda_deterministic_algorithms": args.device != "cpu",
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "gt_instance": str(gt_instance_path),
        "gt_instance_sha256": sha256(gt_instance_path),
        "gt_semantic": str(gt_semantic_path),
        "gt_semantic_sha256": sha256(gt_semantic_path),
        "fitting_surface": str(fitting_surface_path),
        "fitting_surface_sha256": sha256(fitting_surface_path),
        "frozen_surface_vertices": int(len(points)),
        "unique_frozen_surface_vertices": int(len(unique_points)),
        "evaluation_surface_vertices": int(len(gt_points)),
        "frozen_surface_file_bytes_external_not_counted": int(
            fitting_surface_path.stat().st_size
        ),
        "projection_distance_threshold_m": args.projection_distance_threshold_m,
        "projection_matched_vertices": int(np.count_nonzero(projection_matched)),
        "projection_matched_fraction": float(np.mean(projection_matched)),
        "reference_ovi_map": (
            str(reference_ovi_map) if reference_ovi_map is not None else None
        ),
        "reference_ovi_map_sha256": (
            sha256(reference_ovi_map) if reference_ovi_map is not None else None
        ),
        "reference_ovi_object_table": (
            str(reference_ovi_object)
            if reference_ovi_object is not None
            else None
        ),
        "reference_ovi_object_table_sha256": (
            sha256(reference_ovi_object)
            if reference_ovi_object is not None
            else None
        ),
        "reference_ovi_total_serialized_bytes_context_only": int(reference_ovi_total),
        "sources": [],
        "metric_note": (
            "OVI released AP aliases are single operating-point precision at "
            "the requested IoU threshold; the unchanged official evaluator is used."
        ),
    }
    for source in sources:
        for key in ("instance", "semantic", "object_table"):
            path = source[key]
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
        resolved["sources"].append(
            {
                "name": source["name"],
                "instance": str(source["instance"]),
                "instance_sha256": sha256(source["instance"]),
                "semantic": (
                    str(source["semantic"]) if source["semantic"] is not None else None
                ),
                "semantic_sha256": (
                    sha256(source["semantic"])
                    if source["semantic"] is not None
                    else None
                ),
                "object_table": (
                    str(source["object_table"])
                    if source["object_table"] is not None
                    else None
                ),
                "object_table_bytes": (
                    int(source["object_table"].stat().st_size)
                    if source["object_table"] is not None
                    else 0
                ),
                "object_table_sha256": (
                    sha256(source["object_table"])
                    if source["object_table"] is not None
                    else None
                ),
            }
        )
    with (output_root / "config.resolved.yaml").open("w") as destination:
        yaml.safe_dump(resolved, destination, sort_keys=False)

    all_records = []
    summary = {
        "schema_version": 1,
        "scene": args.scene,
        "seed": args.seed,
        "status": "running",
        "conditions": {},
        "failures": [],
    }
    write_json(output_root / "summary.json", summary)

    for source in sources:
        condition_started = time.perf_counter()
        name = source["name"]
        condition_root = output_root / name
        condition_root.mkdir(parents=True, exist_ok=True)
        source_instance = PlyData.read(str(source["instance"]))
        assert_same_surface(fitting_surface, source_instance)
        source_labels = surface_labels(source_instance)
        if source["semantic"] is None:
            raise ValueError("{} has no frozen semantic surface".format(name))
        source_semantic = PlyData.read(str(source["semantic"]))
        assert_same_surface(gt_instance, source_semantic)
        projected_source_labels = project_to_evaluation_surface(source_labels)
        source_semantic_labels = surface_labels(source_semantic)
        mapping = instance_to_semantic_mapping(
            projected_source_labels, source_semantic_labels
        )
        reconstructed_source_semantic = semantic_labels_from_instances(
            projected_source_labels, mapping
        )
        semantic_source_mismatch = float(
            np.mean(reconstructed_source_semantic != source_semantic_labels)
        )
        source_projected_instance = (
            condition_root / "source_projected" / "instance_map_gt.ply"
        )
        source_projected_semantic = (
            condition_root / "source_projected" / "semantic_map_gt.ply"
        )
        write_labeled_surface(
            gt_instance,
            projected_source_labels,
            source_projected_instance,
            "Frozen source labels projected by official 1-NN distance rule",
        )
        write_labeled_surface(
            gt_instance,
            reconstructed_source_semantic,
            source_projected_semantic,
            "Frozen source instance-to-semantic mapping; no VLM rerun",
            color_by_label=False,
        )
        write_json(
            condition_root / "frozen_instance_to_semantic.json",
            {
                "mapping": {str(key): value for key, value in sorted(mapping.items())},
                "source_semantic_reconstruction_mismatch_fraction": (
                    semantic_source_mismatch
                ),
                "source_semantic_sha256": sha256(source["semantic"]),
                "vlm_rerun": False,
            },
        )
        compact_semantics = write_compact_semantic_table(
            condition_root / "frozen_semantic_labels.bin", mapping
        )
        baseline_eval = run_official_evaluation(
            args.scene,
            args.seed,
            gt_instance_path,
            gt_semantic_path,
            source_projected_instance,
            source_projected_semantic,
            condition_root / "source_evaluation",
        )
        baseline_diagnostics = fragmentation_merge_diagnostics(
            gt_labels, projected_source_labels
        )
        allocations = allocations_for_budgets(
            source_labels,
            budgets,
            minimum_points_per_component=args.minimum_points_per_component,
            size_exponent=args.budget_size_exponent,
        )
        fit_started = time.perf_counter()
        hierarchies = fit_per_instance_hierarchies(
            points,
            source_labels,
            allocations,
            covariance_floor_m=args.covariance_floor_m,
            minimum_points_per_component=args.minimum_points_per_component,
            split_refinement_steps=args.split_refinement_steps,
        )
        fit_seconds = float(time.perf_counter() - fit_started)
        condition = {
            "source_instance_path": str(source["instance"]),
            "source_semantic_path": str(source["semantic"]),
            "source_object_table_path": (
                str(source["object_table"])
                if source["object_table"] is not None
                else None
            ),
            "source_instance_count": int(len(hierarchies)),
            "source_unlabeled_fraction": float(np.mean(source_labels == 0)),
            "source_metrics": baseline_eval["metrics"],
            "source_diagnostics": baseline_diagnostics,
            "source_semantic_reconstruction_mismatch_fraction": (
                semantic_source_mismatch
            ),
            "compact_final_semantic_table": compact_semantics,
            "fitting_seconds_shared_across_budgets": fit_seconds,
            "budgets": [],
        }
        object_table_bytes = (
            int(source["object_table"].stat().st_size)
            if source["object_table"] is not None
            else 0
        )
        for budget in budgets:
            budget_started = time.perf_counter()
            budget_root = condition_root / "budget-{:06d}".format(budget)
            budget_root.mkdir(parents=True, exist_ok=True)
            model = model_for_budget(
                hierarchies,
                allocations[budget],
                requested_budget=budget,
                covariance_floor_m=args.covariance_floor_m,
                support_sigma=args.support_sigma,
            )
            serialization = save_model(model, budget_root / "map.gmmoracle")
            decoding_started = time.perf_counter()
            decoded_labels, decoder_audit = decode_model(
                model,
                unique_points,
                candidate_components=args.candidate_components,
                chunk_size=args.chunk_size,
                workers=args.workers,
                device=args.device,
                source_labels_for_audit=None,
                score_mode=args.score_mode,
            )
            decoded_labels = decoded_labels[unique_inverse]
            decode_seconds = float(time.perf_counter() - decoding_started)
            predicted_common_instance = (
                budget_root / "predictions" / "common_surface_instance.ply"
            )
            write_labeled_surface(
                fitting_surface,
                decoded_labels,
                predicted_common_instance,
                (
                    "Per-instance GMM oracle, budget {}, sigma {:.3g}; "
                    "no cross-instance component fusion"
                ).format(budget, args.support_sigma),
            )
            projected_decoded_labels = project_to_evaluation_surface(decoded_labels)
            projected_decoded_semantics = semantic_labels_from_instances(
                projected_decoded_labels, mapping
            )
            predicted_instance = budget_root / "predictions" / "instance_map_gt.ply"
            predicted_semantic = budget_root / "predictions" / "semantic_map_gt.ply"
            write_labeled_surface(
                gt_instance,
                projected_decoded_labels,
                predicted_instance,
                "Per-instance GMM labels projected by official 1-NN distance rule",
            )
            write_labeled_surface(
                gt_instance,
                projected_decoded_semantics,
                predicted_semantic,
                "Frozen source instance-to-semantic mapping; no VLM rerun",
                color_by_label=False,
            )
            mismatch = semantic_source_mismatch
            official = run_official_evaluation(
                args.scene,
                args.seed,
                gt_instance_path,
                gt_semantic_path,
                predicted_instance,
                predicted_semantic,
                budget_root / "evaluation",
            )
            fidelity = representation_fidelity(source_labels, decoded_labels)
            diagnostics = fragmentation_merge_diagnostics(
                gt_labels, projected_decoded_labels
            )
            total_serialized = (
                int(serialization["actual_serialized_bytes"]) + object_table_bytes
            )
            primary_oracle_bytes = (
                int(serialization["actual_serialized_bytes"])
                + int(compact_semantics["actual_serialized_bytes"])
            )
            record = {
                "schema_version": 1,
                "scene": args.scene,
                "seed": args.seed,
                "method": name,
                "status": "success",
                "component_budget_requested": int(budget),
                "component_count_actual": int(model.component_count),
                "per_instance_allocation": {
                    str(key): int(value)
                    for key, value in sorted(allocations[budget].items())
                },
                "metrics": official["metrics"],
                "source_metrics": baseline_eval["metrics"],
                "representation_fidelity": fidelity,
                "diagnostics": diagnostics,
                "decoder_audit": decoder_audit,
                "serialization": {
                    **serialization,
                    "frozen_object_table_bytes": object_table_bytes,
                    "frozen_object_table_bytes_context_only_mixed_schema": (
                        object_table_bytes
                    ),
                    "support_plus_frozen_object_serialized_bytes": total_serialized,
                    "compact_final_semantic_bytes": int(
                        compact_semantics["actual_serialized_bytes"]
                    ),
                    "oracle_support_plus_final_semantic_bytes": primary_oracle_bytes,
                    "dense_uint16_source_label_bytes": int(2 * len(source_labels)),
                    "frozen_surface_file_bytes_external_not_counted": int(
                        fitting_surface_path.stat().st_size
                    ),
                    "reference_ovi_total_bytes_context_only": int(reference_ovi_total),
                    "context_ratio_ovi_total_over_support_plus_object": (
                        float(reference_ovi_total / total_serialized)
                        if reference_ovi_total and total_serialized
                        else None
                    ),
                    "context_ratio_ovi_total_over_oracle_support_plus_final_semantic": (
                        float(reference_ovi_total / primary_oracle_bytes)
                        if reference_ovi_total and primary_oracle_bytes
                        else None
                    ),
                    "dense_label_compression_ratio": float(
                        2 * len(source_labels)
                        / serialization["actual_serialized_bytes"]
                    ),
                },
                "timing": {
                    "shared_fit_seconds": fit_seconds,
                    "decode_seconds": decode_seconds,
                    "budget_total_seconds": float(time.perf_counter() - budget_started),
                },
                "semantic": {
                    "frozen_instance_to_semantic": True,
                    "vlm_rerun": False,
                    "source_reconstruction_mismatch_fraction": mismatch,
                },
                "inputs": {
                    "source_instance": str(source["instance"]),
                    "source_semantic": str(source["semantic"]),
                    "gt_instance": str(gt_instance_path),
                    "gt_semantic": str(gt_semantic_path),
                },
                "outputs": {
                    "model": str((budget_root / "map.gmmoracle").resolve()),
                    "decoded_common_surface": str(
                        predicted_common_instance.resolve()
                    ),
                    "predicted_instance": str(predicted_instance.resolve()),
                    "predicted_semantic": str(predicted_semantic.resolve()),
                    "official_metrics": str(
                        (budget_root / "evaluation" / "scene_metrics.json").resolve()
                    ),
                },
            }
            write_json(budget_root / "metrics.json", record)
            condition["budgets"].append(record)
            all_records.append(record)
            write_json(
                output_root / "metrics_per_scene.json", {"records": all_records}
            )
            summary["conditions"][name] = condition
            write_json(output_root / "summary.json", summary)
            print(
                "[{}] {} budget={} actual={} mIoU={:.4f} AP25/50/75="
                "{:.4f}/{:.4f}/{:.4f} unlabeled={:.4f} bytes={}".format(
                    args.scene,
                    name,
                    budget,
                    model.component_count,
                    official["metrics"]["instance_miou"],
                    official["metrics"]["instance_ap25"],
                    official["metrics"]["instance_ap50"],
                    official["metrics"]["instance_ap75"],
                    fidelity["unlabeled_fraction"],
                    serialization["actual_serialized_bytes"],
                ),
                flush=True,
            )
        condition["condition_total_seconds"] = float(
            time.perf_counter() - condition_started
        )
        summary["conditions"][name] = condition
        write_json(output_root / "summary.json", summary)

    summary["status"] = "success"
    summary["elapsed_seconds"] = float(
        sum(
            item["condition_total_seconds"]
            for item in summary["conditions"].values()
        )
    )
    write_json(output_root / "summary.json", summary)
    write_json(output_root / "metrics_per_scene.json", {"records": all_records})
    with (output_root / "budget_sweep.csv").open("w", newline="") as destination:
        fields = [
            "scene",
            "condition",
            "budget",
            "components",
            "instance_miou",
            "instance_ap25",
            "instance_ap50",
            "instance_ap75",
            "unlabeled_fraction",
            "source_foreground_id_accuracy",
            "fragmentation_error",
            "merge_error",
            "gmm_bytes",
            "gmm_plus_object_bytes",
            "gmm_plus_final_semantic_bytes",
        ]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for record in all_records:
            writer.writerow(
                {
                    "scene": record["scene"],
                    "condition": record["method"],
                    "budget": record["component_budget_requested"],
                    "components": record["component_count_actual"],
                    "instance_miou": record["metrics"]["instance_miou"],
                    "instance_ap25": record["metrics"]["instance_ap25"],
                    "instance_ap50": record["metrics"]["instance_ap50"],
                    "instance_ap75": record["metrics"]["instance_ap75"],
                    "unlabeled_fraction": record["representation_fidelity"][
                        "unlabeled_fraction"
                    ],
                    "source_foreground_id_accuracy": record[
                        "representation_fidelity"
                    ]["source_foreground_id_accuracy"],
                    "fragmentation_error": record["diagnostics"][
                        "fragmentation_error"
                    ],
                    "merge_error": record["diagnostics"]["merge_error"],
                    "gmm_bytes": record["serialization"]["actual_serialized_bytes"],
                    "gmm_plus_object_bytes": record["serialization"][
                        "support_plus_frozen_object_serialized_bytes"
                    ],
                    "gmm_plus_final_semantic_bytes": record["serialization"][
                        "oracle_support_plus_final_semantic_bytes"
                    ],
                }
            )


if __name__ == "__main__":
    main()
