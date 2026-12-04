#!/usr/bin/env python3
"""Run shared-input outdoor mapping on SemanticKITTI.

The runner writes one official packed prediction per input scan and evaluates
the same prediction tree under both the public SemanticKITTI policy and the
explicitly reconstructed FindAnything paper policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import re
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = (
    "car", "bicycle", "motorcycle", "truck", "other vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk", "other ground",
    "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic sign",
)
LABEL_IDS = (10, 11, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 70, 71, 72, 80, 81)


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--semantic-kitti-api", type=Path, default=Path("/data/external/semantic-kitti-api"))
    parser.add_argument("--rayfronts-root", type=Path, default=Path("/data/external/RayFronts"))
    parser.add_argument("--four-d-stop-root", type=Path, default=Path("/data/external/4D-StOP"))
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--methods", default="semantic_voxel,gmmap")
    parser.add_argument("--semantic-source", choices=("constant", "cached", "naradio", "proposal_clip", "san"))
    parser.add_argument("--prediction-cache", type=Path)
    parser.add_argument(
        "--reuse-existing-frozen-cache", action="store_true",
        help=(
            "With semantic-source=naradio, load already written frame NPZs from "
            "this run root and infer only missing frames."
        ),
    )
    parser.add_argument("--depth-source", choices=("lidar", "cache"))
    parser.add_argument("--depth-cache", type=Path)
    parser.add_argument(
        "--instance-proposal-cache", type=Path,
        help="FindAnything/eSAM overlapping proposal cache; enables causal online identity",
    )
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gmmap-cuda", action="store_true")
    parser.add_argument(
        "--gmmap-native-build-dir", type=Path,
        help="Explicit isolated GMMap build; loaded binding path/SHA are recorded and verified",
    )
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--skip-official-scripts", action="store_true")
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_native_binding_location(module, build_dir: Path) -> None:
    """Reject an already imported or fallback binding from another build."""
    expected = (build_dir / "python").resolve()
    actual = Path(module.__file__).resolve()
    if actual.parent != expected:
        raise RuntimeError(f"native binding {actual} does not belong to requested build {expected}")


def predict_with_optional_cache(frame, provider, cache_provider, cache_path: Path):
    """Return a frozen prediction when present, otherwise call the live provider."""
    if cache_provider is not None and cache_path.is_file():
        # A cached semantic frame has no corresponding live region embedding.
        # Clear the provider side channel so a preceding keyframe cannot leak.
        if hasattr(provider, "last_region_features"):
            provider.last_region_features = ()
        return cache_provider.predict(frame), True
    return provider.predict(frame), False


def iter_timed_inputs(iterable, clock=time.perf_counter):
    """Yield each item with only the corresponding ``next`` latency.

    The timer deliberately excludes all processing between yields, so dataset
    decoding/I/O remains disjoint from per-frame mapping wall time.  Keeping
    this as a transparent iterator also preserves dataset order and exceptions.
    """

    iterator = iter(iterable)
    while True:
        started = clock()
        try:
            item = next(iterator)
        except StopIteration:
            return
        yield item, clock() - started


def compact_tracker_spatial_summaries(tracker):
    """Read only xyz reductions from existing coresets at serialization time.

    This integration adapter intentionally does not add persistence or behavior
    to the causal tracker and never copies its point arrays into the bank.
    """

    summaries = {}
    for track in sorted(
        tracker._tracks.values(), key=lambda item: int(item.track_id)
    ):
        points = np.asarray(track.points, np.float32)
        if not len(points):
            continue
        summaries[int(track.track_id)] = {
            "centroid": np.asarray(np.mean(points, axis=0), np.float32),
            "aabb_min": np.asarray(np.min(points, axis=0), np.float32),
            "aabb_max": np.asarray(np.max(points, axis=0), np.float32),
            "coreset_points": int(len(points)),
        }
    return summaries


def git_snapshot(path: Path):
    return {
        "commit": subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip(),
        "status": subprocess.check_output(["git", "-C", str(path), "status", "--short"], text=True).splitlines(),
    }


def fingerprint(directory: Path):
    digest = hashlib.sha256()
    files = sorted(Path(directory).glob("*.npz"))
    total = 0
    for path in files:
        total += path.stat().st_size
        digest.update(path.name.encode())
        digest.update(str(path.stat().st_size).encode())
    return {"files": len(files), "bytes": total, "sha256_names_sizes": digest.hexdigest()}


def source_fingerprint(root: Path):
    """Hash loaded Python sources, including dirty and untracked files."""
    paths = sorted((root / "src" / "gmmapro").rglob("*.py"))
    paths.append(Path(__file__).resolve())
    records = []
    combined = hashlib.sha256()
    for path in sorted(set(paths)):
        relative = str(path.relative_to(root))
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        records.append({"path": relative, "bytes": len(content), "sha256": digest})
        combined.update(relative.encode("utf-8") + b"\0")
        combined.update(content)
    return {"sha256": combined.hexdigest(), "files": records}


def aggregate_protocol(rows, class_count):
    confusion = np.zeros((class_count + 1, class_count + 1), np.int64)
    for row in rows:
        confusion += np.asarray(row["confusion"], np.int64)
    from gmmapro.evaluation.semantic_kitti import semantic_metrics_from_confusion
    return semantic_metrics_from_confusion(confusion, class_count=class_count)


def aggregate_instance_rows(rows):
    metric_keys = tuple(rows[0]["metrics"]) if rows else ()
    result = {
        key: float(np.mean([row["metrics"][key] for row in rows]))
        for key in metric_keys
    }
    result.update({
        "matched_instance_miou": float(np.mean([
            row["matched_instance_miou"] for row in rows
        ])) if rows else 0.0,
        "scan_macro_gt_instances": float(np.mean([
            row["num_gt_instances"] for row in rows
        ])) if rows else 0.0,
        "scan_macro_predicted_instances": float(np.mean([
            row["num_predicted_instances"] for row in rows
        ])) if rows else 0.0,
        "evaluated_points": int(sum(row["evaluated_points"] for row in rows)),
        "thing_points": int(sum(row["thing_points"] for row in rows)),
    })
    return result


def official_scripts(api: Path, four_d_root: Path, dataset_root: Path, predictions: Path, output: Path, sequence: int):
    import yaml
    # Full-length runs reach this path only after all online integration and
    # local per-scan metrics have completed.  Create the method-specific root
    # before writing the resolved evaluator config so a first official run does
    # not discard an otherwise valid map at the reporting boundary.
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((api / "config" / "semantic-kitti.yaml").read_text(encoding="utf-8"))
    config["split"]["valid"] = [int(sequence)]
    resolved = output / "official_eval_config.yaml"
    resolved.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
    semantic_output = output / "semantic"
    panoptic_output = output / "panoptic"
    semantic_output.mkdir(parents=True, exist_ok=True)
    panoptic_output.mkdir(parents=True, exist_ok=True)
    commands = [
        [sys.executable, str(api / "evaluate_semantics.py"), "-d", str(dataset_root), "-p", str(predictions), "-s", "valid", "-dc", str(resolved), "--codalab", str(semantic_output)],
        [sys.executable, str(api / "evaluate_panoptic.py"), "-d", str(dataset_root), "-p", str(predictions), "-s", "valid", "-dc", str(resolved), "--output", str(panoptic_output)],
        [sys.executable, str(four_d_root / "utils" / "evaluate_4dpanoptic.py"), "-d", str(dataset_root), "-p", str(predictions), "-s", "valid", "-dc", str(resolved)],
    ]
    records = []
    for command in commands:
        completed = subprocess.run(command, text=True, capture_output=True)
        records.append({"command": command, "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr})
    write_json(output / "commands.json", records)
    scores = {}
    for name, directory in (("semantic", semantic_output), ("panoptic", panoptic_output)):
        path = directory / "scores.txt"
        if not path.is_file():
            scores[name] = None
            continue
        values = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            try:
                values[key.strip()] = float(value.strip())
            except ValueError:
                values[key.strip()] = value.strip()
        scores[name] = values
    scores["four_d_panoptic"] = None
    if len(records) >= 3 and records[2]["returncode"] == 0:
        patterns = {
            "lstq": r"LSTQ:\s*([0-9.eE+-]+)",
            "association_quality": r"S_assoc \(LAQ\):\s*([0-9.eE+-]+)",
            "classification_quality": r"S_cls \(LSQ\):\s*([0-9.eE+-]+)",
            "things_iou": r"things_iou:\s*([0-9.eE+-]+)",
            "stuff_iou": r"stuff_iou:\s*([0-9.eE+-]+)",
        }
        parsed = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, records[2]["stdout"])
            if match:
                parsed[key] = float(match.group(1))
        scores["four_d_panoptic"] = parsed or None
    result = {"commands": records, "scores": scores}
    write_json(output / "summary.json", result)
    return result


def main(args=None, adapter=None):
    run_wall_started = time.perf_counter()
    args = arguments() if args is None else args
    np.random.seed(args.seed)
    # Freeze this before importing or executing experiment code.  Long runs may
    # overlap documentation-only commits; an end-of-run snapshot alone would
    # then falsely attribute the loaded process to a newer revision.
    integration_repository_at_start = git_snapshot(ROOT)
    python_source_at_start = source_fingerprint(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    from gmmapro.backends.gmmap_instance import load_native_module, native_config_from_camera
    from gmmapro.evaluation.kitti360 import partition_surface_components_with_track_cores
    from gmmapro.evaluation.execution_manifest import (
        build_execution_metadata,
        capture_cuda_mapping,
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
    from gmmapro.evaluation.outdoor_continuous import (
        DEFAULT_RANGE_BINS_M,
        range_bin_masks,
        range_curve_summary,
    )
    from gmmapro.outdoor import (
        GaussianSemanticMap,
        SemanticKittiDataset,
        SemanticKittiDatasetConfig,
        SemanticPrediction,
        SparseVoxelSemanticMap,
        gaussian_semantic_config_from_mapping,
        load_extended_benchmark_json,
        organized_lidar_config_from_mapping,
        unpack_panoptic_labels,
    )
    from gmmapro.outdoor.ellipsoid_instances import (
        HierarchicalEllipsoidInstanceConfig,
        OnlineEllipsoidInstanceGraph,
        OnlineEllipsoidInstanceGraphConfig,
        cluster_surface_instances_hierarchical_ellipsoid,
        merge_instance_cores_by_entity_evidence,
    )
    from gmmapro.outdoor.instance_tracks import (
        CausalOutdoorInstanceTracker,
        OutdoorProjectionContext,
        OutdoorTrackConfig,
        OutdoorTrackObservation,
    )
    from gmmapro.outdoor.instance_spatial_modes import (
        InstanceSpatialModeConfig,
        ReversibleInstanceSpatialModes,
    )
    from gmmapro.outdoor.object_language_bank import (
        TrackLanguageBank,
        TrackLanguageObservation,
    )
    from gmmapro.outdoor.proposals import (
        lift_proposal_masks_to_world,
        load_proposal_frame,
        rasterize_stable_proposal_entities,
    )
    from gmmapro.outdoor.semantic_map import depth_to_world
    from gmmapro.outdoor.segmentation import (
        CachedSemanticProvider,
        NARadioSemanticProvider,
        ProposalCLIPSemanticProvider,
        KeyframeSemanticProvider,
        CityscapesSegFormerProvider,
        HybridLightweightSemanticProvider,
    )

    config = load_extended_benchmark_json(args.config)
    if adapter is not None:
        config = adapter.resolve(config)
    class_names = CLASS_NAMES if adapter is None else adapter.class_names
    label_ids = LABEL_IDS if adapter is None else adapter.label_ids
    feature_persistence = str(
        (config.get("segmentation") or {}).get("feature_persistence", "none")
    )
    dataset_config = dict(config["dataset"])
    gmmap_mapping = dict(config.get("gmmap", {}))
    organized_lidar = organized_lidar_config_from_mapping(
        gmmap_mapping,
        default_max_range_m=float(dataset_config.get("max_depth_m", 10.0)),
    )
    frame_range = dict(dataset_config["frame_range"])
    for key, value in (("start", args.start), ("end", args.end), ("step", args.step)):
        if value is not None:
            frame_range[key] = value
    source = args.semantic_source or config.get("input", {}).get("semantic_source", "naradio")
    if (
        args.reuse_existing_frozen_cache
        and feature_persistence == "object_language_bank"
    ):
        raise ValueError(
            "object_language_bank cannot reuse the class-only frozen cache: "
            "cached frames do not contain current-frame region embeddings"
        )
    if args.reuse_existing_frozen_cache and source != "naradio":
        raise ValueError("existing frozen-cache reuse requires semantic-source=naradio")
    depth_source = args.depth_source or dataset_config.get("depth_source", "lidar")
    cuda_requested = source in {"naradio", "proposal_clip", "san"} or args.gmmap_cuda
    if cuda_requested and args.gpu is None:
        raise ValueError("explicit --gpu is required")
    if args.gpu is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cuda_mapping = capture_cuda_mapping(
        args.gpu, cuda_requested=cuda_requested,
    )
    build_dir = args.gmmap_native_build_dir or (
        ROOT / "third_party" / "GMMap" / ("build-cuda" if args.gmmap_cuda else "build-cpu")
    )
    sys.path.insert(0, str(build_dir.resolve() / "python"))
    dataset = adapter.make_dataset(organized_lidar) if adapter is not None else SemanticKittiDataset(
        SemanticKittiDatasetConfig(
            root=args.dataset_root,
            sequence=args.sequence,
            camera=int(dataset_config.get("camera", 2)),
            start=int(frame_range.get("start", 0)),
            end=None if frame_range.get("end") is None else int(frame_range["end"]),
            step=int(frame_range.get("step", 1)),
            max_depth_m=float(dataset_config.get("max_depth_m", 10.0)),
            depth_source=depth_source,
            depth_cache=args.depth_cache,
            organized_lidar=organized_lidar,
        )
    )
    output = args.runs_root / f"seq{args.sequence:02d}" / f"seed-{args.seed}" if adapter is None else adapter.output
    output.mkdir(parents=True, exist_ok=True)
    frozen_cache = output / "frozen_predictions"
    write_frozen_cache = source != "cached"
    if write_frozen_cache:
        frozen_cache.mkdir(exist_ok=True)
    if source == "cached":
        if args.prediction_cache is None:
            raise ValueError("cached source requires --prediction-cache")
        provider = CachedSemanticProvider(args.prediction_cache, int(config.get("input", {}).get("semantic_evidence_top_k", 1)))
    elif source == "naradio":
        resolution = tuple(((int(value) + 15) // 16) * 16 for value in dataset.image_size)
        provider = NARadioSemanticProvider(
            class_names, args.rayfronts_root, label_ids,
            model_version=config.get("segmentation", {}).get("model", "radio_v2.5-l"),
            device="cuda", input_resolution=resolution,
            prompt_denoising_threshold=float(config.get("segmentation", {}).get("prompt_denoising_threshold", 0.5)),
            prediction_threshold=float(config.get("segmentation", {}).get("prediction_threshold", 0.1)),
        )
    elif source == "san":
        if args.instance_proposal_cache is None:
            raise ValueError("SAN object readout requires the controlled proposal cache")
        from gmmapro.outdoor.san_frontend import SANSemanticProvider
        san_config = dict(config["segmentation"]["san"])
        provider = KeyframeSemanticProvider(SANSemanticProvider(
            class_names, label_ids, args.instance_proposal_cache,
            checkpoint=san_config["checkpoint"], upstream_root=san_config["upstream_root"],
            maximum_regions=int(san_config["maximum_regions"]),
            persist_region_features=feature_persistence == "object_language_bank", device="cuda",
        ), stride=int(san_config["keyframe_stride"]))
    elif source == "proposal_clip":
        if args.instance_proposal_cache is None:
            raise ValueError("proposal_clip requires --instance-proposal-cache")
        lightweight = dict((config.get("segmentation") or {}).get("lightweight", {}))
        provider = ProposalCLIPSemanticProvider(
            class_names, args.instance_proposal_cache, label_ids,
            model_name=str(lightweight.get("model", "ViT-B-32")),
            pretrained=str(lightweight.get("pretrained", "laion2b_s34b_b79k")),
            cache_dir=Path(lightweight.get("cache_dir", "/checkpoints/open_clip")),
            device="cuda",
            maximum_regions=int(lightweight.get("maximum_regions", 48)),
            minimum_confidence=float(lightweight.get("minimum_confidence", 0.10)),
            persist_region_features=(
                feature_persistence == "object_language_bank"
            ),
            crop_box_policy=str(lightweight.get("crop_box_policy", "metadata")),
            retain_region_class_scores=bool(lightweight.get("retain_region_class_scores", False)),
            region_descriptor_provider=str(lightweight.get("region_descriptor_provider", "masked_crop")),
            region_pooling_policy=str(lightweight.get("region_pooling_policy", "full_mask")),
            dense_gaussian_sigma=float(lightweight.get("dense_gaussian_sigma", 5.0)),
            dense_local_completion=bool(lightweight.get("dense_local_completion", False)),
            local_prompt_overrides=lightweight.get("local_prompt_overrides"),
            local_encoder_provider=str(lightweight.get("local_encoder_provider", "shared_openclip")),
            local_encoder_checkpoint=lightweight.get("local_encoder_checkpoint"),
            local_encoder_sliding=bool(lightweight.get("local_encoder_sliding", False)),
        )
        provider = KeyframeSemanticProvider(
            provider, stride=int(lightweight.get("keyframe_stride", 2))
        )
        if lightweight.get("structure_model"):
            structure = CityscapesSegFormerProvider(
                class_names, label_ids,
                model_name=str(lightweight["structure_model"]),
                cache_dir=Path(lightweight.get("structure_cache_dir", "/checkpoints/huggingface")),
                device="cuda",
                taxonomy_policy=str(lightweight.get("structure_taxonomy_policy", "exact")),
            )
            provider = HybridLightweightSemanticProvider(
                structure, provider,
                proposal_label_ids=tuple(
                    int(value) for value in lightweight.get(
                        "proposal_override_label_ids", (10, 11, 15, 18, 20, 30, 31, 32)
                    )
                ),
                override_margin=float(lightweight.get("proposal_override_margin", 0.10)),
                fusion_policy=str(lightweight.get("fusion_policy", "legacy_confidence_margin")),
                region_override_policy=str(lightweight.get("region_override_policy", "legacy_confidence_margin")),
                minimum_log_likelihood_ratio=float(lightweight.get("minimum_log_likelihood_ratio", np.log(2.0))),
                require_unique_region_winner=bool(lightweight.get("require_unique_region_winner", False)),
                require_complete_taxonomy=bool(lightweight.get("require_complete_taxonomy", False)),
                local_support_policy=str(lightweight.get("local_support_policy", "proposal_union")),
                local_parent_taxonomy=lightweight.get("local_parent_taxonomy"),
                recent_fine_support=lightweight.get("recent_fine_support"),
            )
            if lightweight.get("structure_taxonomy_policy") == "coarse_unknown_only_v2":
                from gmmapro.outdoor.coarse_completion import CoarseUnknownCompletion
                provider = CoarseUnknownCompletion(provider, structure)
    else:
        provider = None
    cache_provider = (
        CachedSemanticProvider(
            frozen_cache,
            int(config.get("input", {}).get("semantic_evidence_top_k", 1)),
        )
        if args.reuse_existing_frozen_cache else None
    )

    language_bank = None
    if feature_persistence == "object_language_bank":
        if args.instance_proposal_cache is None:
            raise ValueError("object_language_bank requires --instance-proposal-cache")
        if provider is None or not hasattr(provider, "last_region_features"):
            raise ValueError(
                "object_language_bank requires a live object-region language provider"
            )
        provenance = getattr(provider, "feature_provenance", None)
        if not provenance:
            raise ValueError("language feature provenance is unavailable")
        language_config = dict(config.get("object_language_bank", {}))
        language_bank = TrackLanguageBank(
            minimum_observations=int(
                language_config.get("minimum_observations", 2)
            ),
            retraction_window_frames=int(
                language_config.get("retraction_window_frames", 8)
            ),
            feature_provenance=provenance,
        )
    elif feature_persistence not in (
        "none", "none; only class ID and scalar confidence cross the frontend boundary"
    ):
        raise ValueError(f"unknown feature_persistence mode: {feature_persistence}")

    methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    if set(methods) - {"semantic_voxel", "gmmap"}:
        raise ValueError("methods must be semantic_voxel and/or gmmap")
    if language_bank is not None and "gmmap" not in methods:
        raise ValueError("object_language_bank requires the gmmap track-association path")
    maps = {}
    native_module = None
    instance_tracker = None
    online_instance_graph = None
    instance_spatial_modes = None
    online_instance_records = []
    semantic_stride = int(config.get("input", {}).get("semantic_stride", 1))
    if "semantic_voxel" in methods:
        maps["semantic_voxel"] = SparseVoxelSemanticMap(0.5, semantic_stride)
    if "gmmap" in methods:
        gm = gmmap_mapping
        module = load_native_module()
        verify_native_binding_location(module, build_dir)
        native_module = module
        native = native_config_from_camera(
            height=dataset.geometry_image_size[0], width=dataset.geometry_image_size[1], intrinsics=dataset.geometry_intrinsics,
            max_depth_m=float(gm.get("max_depth_m", 10.0)), num_threads=args.num_threads,
            use_cuda=args.gmmap_cuda, hellinger_occupied_scale=float(gm.get("hellinger_occupied_scale", 5.0)),
            hellinger_free=float(gm.get("hellinger_free_squared", 0.4)),
            hellinger_oversized=float(gm.get("hellinger_oversized_squared", 0.4)),
            min_gaussian_length=float(gm.get("min_gaussian_length_m", 0.6)),
            frame_max_scale=float(gm.get("frame_max_scale", 4.0)), fusion_max_scale=float(gm.get("fusion_max_scale", 10.0)),
            minimum_pixels=int(gm.get("minimum_pixels", 6)), minimum_lines=int(gm.get("minimum_lines", 3)),
            preserve_details_far_objects=bool(gm.get("preserve_details_far_objects", False)),
            preserve_details_min_range_m=float(gm.get("preserve_details_min_range_m", 0.0)),
            adaptive_threshold_scale=float(gm.get("adaptive_threshold_scale", 1.0)), noise_threshold=float(gm.get("noise_threshold_m", 0.2)),
            native_module=module,
        )
        maps["gmmap"] = GaussianSemanticMap(module.InstanceMap(native), gaussian_semantic_config_from_mapping(gm, semantic_stride=semantic_stride))
        if args.instance_proposal_cache is not None:
            track_mapping = dict(config.get("outdoor_instance_tracker", {}))
            graph_mapping = dict(config.get("evaluation", {}).get("online_instance_graph", {}))
            tracker_keys = set(OutdoorTrackConfig.__dataclass_fields__)
            graph_keys = set(OnlineEllipsoidInstanceGraphConfig.__dataclass_fields__)
            instance_tracker = CausalOutdoorInstanceTracker(
                OutdoorTrackConfig(**{
                    key: value for key, value in track_mapping.items() if key in tracker_keys
                })
            )
            online_instance_graph = OnlineEllipsoidInstanceGraph(
                OnlineEllipsoidInstanceGraphConfig(**{
                    key: value for key, value in graph_mapping.items() if key in graph_keys
                })
            )
            spatial_mapping = dict(graph_mapping.get("spatial_mode_partition") or {})
            if spatial_mapping.get("enabled", False):
                spatial_keys = set(InstanceSpatialModeConfig.__dataclass_fields__)
                spatial_mapping.setdefault(
                    "minimum_committed_views",
                    online_instance_graph.config.minimum_committed_views,
                )
                instance_spatial_modes = ReversibleInstanceSpatialModes(
                    InstanceSpatialModeConfig(**{
                        key: value for key, value in spatial_mapping.items()
                        if key in spatial_keys
                    })
                )

    selected_frames = list(dataset.selected_indices())
    execution = build_execution_metadata(
        args,
        [sys.executable, *sys.argv],
        selected_frames,
        {
            "start": int(frame_range.get("start", 0)),
            "end": (
                None if frame_range.get("end") is None
                else int(frame_range["end"])
            ),
            "step": int(frame_range.get("step", 1)),
        },
        effective_values={
            "semantic_source": source,
            "depth_source": depth_source,
            "methods": methods,
            "feature_persistence": feature_persistence,
            "gmmap_native_build": str(build_dir.resolve()),
            "num_threads": int(args.num_threads),
        },
        cuda_mapping=cuda_mapping,
        native_module=native_module,
    )
    # Persist startup provenance before the first input frame is consumed so a
    # failed run still leaves the exact environment and loaded binding hashes.
    write_json(output / "execution.json", execution)

    # A single observer boundary for the opt-in representation experiment.
    # Existing configurations select a no-op and preserve the legacy pipeline.
    from gmmapro.outdoor.field_observer import NullFieldObserver
    field_observer = (adapter.make_observer(config, provider, online_instance_graph)
                      if adapter is not None and hasattr(adapter, 'make_observer') else NullFieldObserver())
    provider = field_observer.wrap_provider(provider)
    integration = {name: [] for name in maps}
    segmentation = []
    semantic_cache_hits = 0
    semantic_cache_misses = 0
    frame_records = []
    prediction_writer = None
    if write_frozen_cache and config.get("runtime", {}).get("async_prediction_cache", False):
        from gmmapro.outdoor.prediction_writer import BoundedPredictionWriter
        prediction_writer = BoundedPredictionWriter(maximum_pending=2)
    for selected_frame_index, (frame, frame_input_s) in enumerate(
        iter_timed_inputs(dataset)
    ):
        frame_processing_started = time.perf_counter()
        started = time.perf_counter()
        if provider is None:
            valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
            prediction = SemanticPrediction(np.full(frame.depth_m.shape, 40, np.uint16), valid.astype(np.float32))
            cache_hit = False
        else:
            prediction, cache_hit = predict_with_optional_cache(
                frame, provider, cache_provider,
                frozen_cache / f"{frame.frame_id:06d}.npz",
            )
        semantic_cache_hits += int(cache_hit)
        semantic_cache_misses += int(not cache_hit)
        segmentation.append(time.perf_counter() - started)
        frozen_cache_write_s = 0.0
        if write_frozen_cache and not cache_hit:
            cache_write_started = time.perf_counter()
            cache_path = frozen_cache / f"{frame.frame_id:06d}.npz"
            if prediction_writer is None:
                np.savez_compressed(cache_path, **prediction.cache_arrays())
            else:
                prediction_writer.submit(cache_path, prediction.cache_arrays())
            frozen_cache_write_s = time.perf_counter() - cache_write_started
        row = {
            "frame_id": frame.frame_id,
            "valid_depth_pixels": int(np.count_nonzero(np.isfinite(frame.depth_m))),
            "geometry_views": int(len(frame.geometry_views) or 1),
            "valid_geometry_pixels": int(
                sum(
                    np.count_nonzero(
                        np.isfinite(view.depth_m) & (view.depth_m > 0.0)
                    )
                    for view in frame.geometry_views
                )
                if frame.geometry_views
                else np.count_nonzero(
                    np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
                )
            ),
            "segmentation_s": segmentation[-1],
            "semantic_cache_hit": bool(cache_hit),
            "frame_input_s": frame_input_s,
            "frozen_cache_write_s": frozen_cache_write_s,
        }
        if hasattr(provider, "routing_statistics"):
            routing = provider.routing_statistics()
            row["semantic_routed_pixels_cumulative"] = routing["pixels_routed"]
        for name, mapper in maps.items():
            started = time.perf_counter()
            mapper.integrate(frame, prediction)
            integration[name].append(time.perf_counter() - started)
            row[f"{name}_integration_s"] = integration[name][-1]
            if name == "gmmap":
                current_statistics = mapper.native_map.component_statistics()
                row["gmmap_occupied_components"] = int(
                    current_statistics["occupied_components"]
                )
                row["gmmap_free_components"] = int(
                    current_statistics["free_components"]
                )
            if name == "gmmap" and online_instance_graph is not None:
                graph_started = time.perf_counter()
                stage_started = graph_started
                proposal_path = args.instance_proposal_cache / f"{frame.frame_id:06d}.npz"
                cache_load_started = time.perf_counter()
                proposals = load_proposal_frame(
                    proposal_path, image_shape=frame.depth_m.shape
                )
                proposal_cache_load_s = time.perf_counter() - cache_load_started
                geometry_lift_started = time.perf_counter()
                depth_valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
                world = depth_to_world(frame)
                pixel_budget = int(track_mapping.get("proposal_mask_pixel_budget", 4096))
                if pixel_budget <= 0:
                    raise ValueError("proposal_mask_pixel_budget must be positive")
                include_mask_pixels = (
                    instance_tracker.config.projection_affinity_weight > 0.0
                    or instance_tracker.config.projection_rescue_only
                )
                lifted_proposals = lift_proposal_masks_to_world(
                    proposals.masks,
                    depth_valid,
                    world,
                    maximum_mask_pixels=pixel_budget,
                    include_mask_pixels=include_mask_pixels,
                )
                proposal_geometry_lift_s = (
                    time.perf_counter() - geometry_lift_started
                )
                observations = [
                    OutdoorTrackObservation(
                        item.entity_id, item.points_world, item.mask_pixels_rc
                    )
                    for item in lifted_proposals
                ]
                proposal_lift_s = time.perf_counter() - stage_started
                stage_started = time.perf_counter()
                assignments = instance_tracker.update(
                    selected_frame_index, observations,
                    OutdoorProjectionContext(
                        frame.intrinsics, frame.world_from_camera, frame.depth_m
                    ),
                )
                tracker_s = time.perf_counter() - stage_started
                local_to_track = {
                    assignment.entity_id: assignment.track_id for assignment in assignments
                }
                if language_bank is not None:
                    language_started = time.perf_counter()
                    language_summary = language_bank.update_frame(
                        selected_frame_index,
                        [
                            TrackLanguageObservation(
                                track_id=local_to_track[region.entity_id],
                                feature=region.feature,
                                weight=region.weight,
                            )
                            for region in provider.last_region_features
                            if region.entity_id in local_to_track
                        ],
                    )
                    row["object_language_bank_s"] = (
                        time.perf_counter() - language_started
                    )
                    row["object_language_bank_tracks_updated"] = int(
                        language_summary["tracks_updated"]
                    )
                # FindAnything gives small segments priority.  Preserve that rule
                # while retaining overlap in the proposal cache for audit/replay.
                rasterize_started = time.perf_counter()
                stable_entities = rasterize_stable_proposal_entities(
                    lifted_proposals, local_to_track, frame.depth_m.shape
                )
                proposal_rasterize_s = time.perf_counter() - rasterize_started
                stage_started = time.perf_counter()
                online_instance_graph.migrate_lineage_events(
                    mapper.last_occupied_lineage_events()
                )
                if instance_spatial_modes is not None:
                    instance_spatial_modes.migrate_lineage_events(
                        mapper.last_occupied_lineage_events()
                    )
                lineage_s = time.perf_counter() - stage_started
                stage_started = time.perf_counter()
                entity_evidence, occupied_ids = mapper.component_entity_evidence(
                    frame, stable_entities
                )
                component_evidence_s = time.perf_counter() - stage_started
                stage_started = time.perf_counter()
                online_instance_graph.update(
                    selected_frame_index, entity_evidence,
                    occupied_component_ids=occupied_ids,
                )
                spatial_observations = ()
                if instance_spatial_modes is not None:
                    spatial_observations = mapper.component_entity_spatial_evidence(
                        frame,
                        stable_entities,
                        maximum_points_per_pair=(
                            instance_spatial_modes.config.maximum_points_per_mode
                        ),
                    )
                    instance_spatial_modes.update(
                        selected_frame_index,
                        spatial_observations,
                        occupied_component_ids=occupied_ids,
                    )
                graph_update_s = time.perf_counter() - stage_started
                row.update(field_observer.observe(frame=frame,index=selected_frame_index,mapper=mapper,
                    stable_entities=stable_entities,assignments=assignments,provider=provider,graph=online_instance_graph))
                elapsed = time.perf_counter() - graph_started
                row["online_instance_s"] = elapsed
                online_instance_records.append({
                    "frame_id": int(frame.frame_id),
                    "proposal_masks": int(len(proposals.masks)),
                    "lifted_observations": int(len(observations)),
                    "track_assignments": int(len(assignments)),
                    "assignments": [assignment.__dict__ for assignment in assignments],
                    "component_entity_observations": int(len(entity_evidence)),
                    "component_entity_spatial_observations": int(
                        len(spatial_observations)
                    ),
                    "proposal_lift_s": proposal_lift_s,
                    "proposal_cache_load_s": proposal_cache_load_s,
                    "proposal_geometry_lift_s": proposal_geometry_lift_s,
                    "proposal_rasterize_s": proposal_rasterize_s,
                    "tracker_s": tracker_s,
                    "lineage_s": lineage_s,
                    "component_evidence_s": component_evidence_s,
                    "graph_update_s": graph_update_s,
                    "elapsed_s": elapsed,
                })
        row["frame_processing_wall_s"] = (
            time.perf_counter() - frame_processing_started
        )
        frame_records.append(row)
        if adapter is not None and len(frame_records) % 50 == 0:
            write_json(output / 'progress.json', dict(mapped_frames=len(frame_records), expected_frames=len(selected_frames)))
            print('mapped',len(frame_records),flush=True)
    if prediction_writer is not None:
        prediction_writer.close()
        write_json(output / "prediction_writer.json", prediction_writer.statistics())
    field_observer.close()
    write_json(output / "frame_timing.json", frame_records)

    evaluation_config = dict(config["evaluation"])
    instance_labels = tuple(int(value) for value in evaluation_config["instance_label_ids"])
    raw_dir = output / "raw_predictions"
    raw_dir.mkdir(exist_ok=True)
    results = {}
    spatial_mode_serialization = None
    for name, mapper in maps.items():
        postprocess_started = time.perf_counter()
        stage_timing = {}
        geometry_fallback_instance_ids = None
        identity_projector = None
        identity_surface_points = 0
        language_bank_record = None
        object_support_record = None
        residual_projector = None
        residual_diagnostics = {"enabled": False, "queried": 0, "recovered": 0}
        if name == "gmmap":
            started = time.perf_counter()
            xyz, labels, confidence = mapper.surface()
            stage_timing["surface_export_s"] = time.perf_counter() - started
            started = time.perf_counter()
            ellipsoids = mapper.ellipsoids()
            np.savez_compressed(raw_dir / "gmmap_ellipsoids.npz", **ellipsoids)
            stage_timing["ellipsoid_export_s"] = time.perf_counter() - started
            occupied = ~np.asarray(ellipsoids["is_free"], bool)
            mapping = dict(evaluation_config["hierarchical_ellipsoid"])
            mapping["core_radius_by_label"] = tuple(sorted((int(key), float(value)) for key, value in mapping["core_radius_by_label"].items()))
            mapping["structure_labels"] = tuple(int(value) for value in mapping.get("structure_labels", ()))
            started = time.perf_counter()
            instance_ids, decoder_diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
                xyz, labels, ellipsoids["means"][occupied], ellipsoids["covariances"][occupied], ellipsoids["semantic_labels"][occupied],
                ellipsoids["appearance_mean"][occupied], ellipsoids["appearance_variance"][occupied], ellipsoids["appearance_weight"][occupied],
                instance_label_ids=instance_labels, config=HierarchicalEllipsoidInstanceConfig(**mapping), return_diagnostics=True,
            )
            stage_timing["geometry_instance_decode_s"] = time.perf_counter() - started
            geometry_fallback_instance_ids = instance_ids.copy()
            if online_instance_graph is not None:
                started = time.perf_counter()
                component_ids = mapper.assign_occupied_component_ids(xyz)
                graph_ids = online_instance_graph.decode(component_ids)
                graph_mapping = dict(evaluation_config.get("online_instance_graph", {}))
                merge_keys = {
                    "minimum_core_support_fraction", "minimum_entity_purity",
                    "minimum_entity_margin", "minimum_cores_per_merge",
                    "require_same_semantic_label",
                }
                # Export once for GT-free decoder-only ablations; does not feed
                # back into mapping or change the normal prediction path.
                np.savez_compressed(
                    raw_dir / "gmmap_instance_decode_inputs.npz",
                    xyz=xyz, labels=labels, confidence=confidence,
                    core_ids=instance_ids, entity_ids=graph_ids,
                    occupied_component_ids=component_ids,
                )
                from gmmapro.outdoor.identity_core_partition import decode_identity_cores
                instance_ids, graph_decoder = decode_identity_cores(
                    xyz, instance_ids, labels, graph_ids, component_ids,
                    graph_mapping=graph_mapping,
                    radius_by_label=dict(mapping['core_radius_by_label']),
                )
                spatial_partition_diagnostics = {"enabled": False}
                if instance_spatial_modes is not None:
                    committed_rows = online_instance_graph.committed_support_rows(
                        np.unique(component_ids), instance_spatial_modes.entity_ids()
                    )
                    instance_ids, spatial_partition_diagnostics = (
                        instance_spatial_modes.partition(
                            xyz,
                            instance_ids,
                            component_ids,
                            committed_rows,
                            return_diagnostics=True,
                        )
                    )
                    spatial_partition_diagnostics["state"] = (
                        instance_spatial_modes.statistics()
                    )
                track_xyz, track_ids, track_statistics = instance_tracker.support(
                    minimum_observation_frames=int(
                        graph_mapping.get("minimum_track_observation_frames", 2)
                    )
                )
                partition_diagnostics = {"enabled": False}
                if graph_mapping.get("track_surface_partition", False) and len(track_xyz):
                    from scipy.spatial import cKDTree
                    track_distance, track_nearest = cKDTree(xyz).query(track_xyz, k=1)
                    track_semantic = np.where(
                        track_distance <= float(graph_mapping.get("track_semantic_radius_m", 1.0)),
                        labels[track_nearest], 0,
                    )
                    before_count = int(np.unique(instance_ids[instance_ids > 0]).size)
                    instance_ids = partition_surface_components_with_track_cores(
                        xyz, instance_ids, track_xyz, track_ids,
                        support_radius_m=float(graph_mapping.get("track_partition_radius_m", 0.75)),
                        minimum_component_fraction=float(
                            graph_mapping.get("track_partition_minimum_fraction", 0.10)
                        ),
                        minimum_independent_cores=int(
                            graph_mapping.get("track_partition_minimum_cores", 2)
                        ),
                        surface_semantic=labels,
                        track_semantic=track_semantic,
                    )
                    partition_diagnostics = {
                        "enabled": True,
                        "input_instances": before_count,
                        "output_instances": int(np.unique(instance_ids[instance_ids > 0]).size),
                        "track_cores": int(len(track_xyz)),
                        "semantic_consistent_track_cores": int(np.count_nonzero(track_semantic > 0)),
                    }
                decoder_diagnostics = {
                    "geometry": decoder_diagnostics,
                    "online_component_identity": graph_decoder,
                    "identity_graph": online_instance_graph.statistics(),
                    "spatial_mode_partition": spatial_partition_diagnostics,
                    "tracker": track_statistics,
                    "track_surface_partition": partition_diagnostics,
                }
                stage_timing["online_identity_decode_s"] = time.perf_counter() - started
                if graph_mapping.get("direct_track_surface_identity", False):
                    started = time.perf_counter()
                    occupied_component_ids = np.asarray(
                        ellipsoids["component_ids"][occupied], np.uint64
                    )
                    occupied_track_ids = online_instance_graph.decode(
                        occupied_component_ids
                    )
                    tracked_component_ids = occupied_component_ids[
                        occupied_track_ids > 0
                    ]
                    identity_xyz, identity_component_ids = mapper.occupied_surface(
                        tracked_component_ids
                    )
                    identity_track_ids = online_instance_graph.decode(
                        identity_component_ids
                    )
                    has_identity = identity_track_ids > 0
                    identity_xyz = identity_xyz[has_identity]
                    identity_track_ids = identity_track_ids[has_identity]
                    identity_surface_points = int(len(identity_xyz))
                    if identity_surface_points:
                        identity_projector = SurfaceScanProjector(
                            identity_xyz,
                            np.zeros(identity_surface_points, np.uint16),
                            identity_track_ids,
                        )
                    np.savez_compressed(
                        raw_dir / "gmmap_track_identity_surface.npz",
                        xyz=identity_xyz,
                        instance_ids=identity_track_ids,
                    )
                    stage_timing["track_identity_surface_s"] = (
                        time.perf_counter() - started
                    )
            started = time.perf_counter()
            serialized = mapper.save(output / "maps" / name)
            if instance_spatial_modes is not None:
                spatial_path = (
                    output / "serialized_map" / "instance_spatial_modes.npz"
                )
                spatial_mode_serialization = instance_spatial_modes.save(spatial_path)
                spatial_mode_serialization["sha256"] = hashlib.sha256(
                    spatial_path.read_bytes()
                ).hexdigest()
                serialized["instance_spatial_modes"] = spatial_mode_serialization
                serialized["instance_spatial_modes_serialized"] = int(
                    spatial_mode_serialization["bytes"]
                )
                serialized["total_serialized_without_instance_spatial_modes"] = int(
                    serialized["total_serialized"]
                )
                serialized["total_serialized"] = int(
                    serialized["total_serialized"]
                    + spatial_mode_serialization["bytes"]
                )
            stage_timing["map_serialize_s"] = time.perf_counter() - started
            statistics = mapper.statistics()
            memory = mapper.memory_bytes()
            if language_bank is not None:
                started = time.perf_counter()
                language_track_ids = {
                    int(record["track_id"])
                    for record in language_bank.records(stable_only=False)
                }
                for track_id, summary in compact_tracker_spatial_summaries(
                    instance_tracker
                ).items():
                    if track_id not in language_track_ids:
                        continue
                    language_bank.set_track_spatial_summary(
                        track_id,
                        centroid=summary["centroid"],
                        minimum=summary["aabb_min"],
                        maximum=summary["aabb_max"],
                        point_count=summary["coreset_points"],
                    )
                language_bank_record = language_bank.save(
                    output / "maps" / name / "object_language_bank.npz"
                )
                stage_timing["object_language_bank_serialize_s"] = (
                    time.perf_counter() - started
                )
                serialized["object_language_bank_serialized"] = int(
                    language_bank_record["serialized_bytes"]
                )
                serialized["total_with_object_language_bank"] = int(
                    serialized["total_serialized"]
                    + language_bank_record["serialized_bytes"]
                )
                if config.get("object_language_bank", {}).get("publish_occupied_support", False):
                    from gmmapro.outdoor.object_support_index import ObjectSupportIndex
                    support_started = time.perf_counter()
                    support_index = ObjectSupportIndex.from_graph(
                        online_instance_graph,
                        occupied_component_ids=ellipsoids["component_ids"][occupied],
                        stable_track_ids=[record["track_id"] for record in language_bank.records()],
                    )
                    object_support_record = support_index.save(
                        output / "maps" / name / "object_support_index.npz",
                        native_map=output / "maps" / name / "map.gmmap",
                        language_bank=output / "maps" / name / "object_language_bank.npz",
                        frame_index=len(frame_records) - 1,
                    )
                    serialized["object_support_index_serialized"] = object_support_record["serialized_bytes"]
                    serialized["total_with_object_language_bank"] += object_support_record["serialized_bytes"]
                    stage_timing["object_support_index_s"] = time.perf_counter() - support_started
        else:
            from gmmapro.evaluation.kitti360 import cluster_surface_instances
            started = time.perf_counter()
            xyz, labels = mapper.surface()
            stage_timing["surface_export_s"] = time.perf_counter() - started
            confidence = np.ones(len(labels), np.float32)
            started = time.perf_counter()
            instance_ids = cluster_surface_instances(
                xyz, labels, instance_label_ids=instance_labels,
                radius_m=1.0, min_points=int(evaluation_config.get("instance_min_points", 5)),
                radius_by_label={int(k): float(v) for k, v in evaluation_config["instance_radius_by_label"].items()},
            )
            stage_timing["geometry_instance_decode_s"] = time.perf_counter() - started
            decoder_diagnostics = None
            map_dir = output / "maps" / name
            map_dir.mkdir(parents=True, exist_ok=True)
            map_file = map_dir / "semantic_voxels.npz"
            started = time.perf_counter()
            np.savez_compressed(map_file, xyz=xyz, labels=labels)
            stage_timing["map_serialize_s"] = time.perf_counter() - started
            serialized = {"total_serialized": map_file.stat().st_size}
            statistics = {"semantic_voxels": len(xyz)}
            memory = {"total_accounted": mapper.memory_bytes()}
        if name == 'gmmap':
            xyz, labels, confidence, instance_ids, field_export = field_observer.export(
                mapper,xyz,labels,confidence,instance_ids,
                reference_core_ids=geometry_fallback_instance_ids,
                graph_mapping=dict(evaluation_config.get('online_instance_graph',{})),
                radii=dict(mapping['core_radius_by_label']))
            if field_export:
                decoder_diagnostics['differentiable_field']=field_export
                field_bytes=sum(field_export.get('files',{}).values())
                serialized['field_artifact_bytes']=field_bytes
                serialized['total_with_field_artifacts']=serialized.get('total_with_object_language_bank',serialized['total_serialized'])+field_bytes
        np.savez_compressed(raw_dir / f"{name}.npz", xyz=xyz, labels=labels, confidence=confidence, instance_ids=instance_ids)
        if adapter is not None:
            results[name] = dict(
                validation=adapter.evaluate(raw_dir / f'{name}.npz',selected_frames),
                serialized=serialized, memory=memory, statistics=statistics,
                decoder=decoder_diagnostics, object_language_bank=language_bank_record,
                postprocess_s=stage_timing, surface_points=len(xyz),
                integration_s=dict(mean=float(np.mean(integration[name])),p95=float(np.percentile(integration[name],95))),
            )
            continue
        if geometry_fallback_instance_ids is not None and online_instance_graph is not None:
            np.savez_compressed(
                raw_dir / "gmmap_geometry_fallback.npz",
                xyz=xyz,
                labels=labels,
                confidence=confidence,
                instance_ids=geometry_fallback_instance_ids,
            )
        projector = SurfaceScanProjector(xyz, labels, instance_ids)
        residual_config = evaluation_config.get("residual_semantic_surface", {})
        if residual_config.get("enabled", False) and name == "gmmap":
            from gmmapro.outdoor.residual_surface import (
                ResidualSemanticProjector, build_residual_parent_surface,
            )
            started = time.perf_counter()
            residual_surface = build_residual_parent_surface(
                ellipsoids,
                spacing_m=mapper.config.surface_sample_spacing_m,
                extent_sigma=mapper.config.surface_extent_sigma,
                max_samples_per_component=int(
                    residual_config.get("max_samples_per_component", 1_000_000)
                ),
            )
            residual_projector = ResidualSemanticProjector(residual_surface)
            residual_path = raw_dir / "gmmap_residual_parent_surface.npz"
            np.savez_compressed(residual_path, **residual_surface)
            residual_diagnostics.update({
                "enabled": True,
                "policy": "native_metric_primary_distance_miss_only",
                "surface_points": int(len(residual_surface["xyz"])),
                "surface_sha256": hashlib.sha256(residual_path.read_bytes()).hexdigest(),
                "surface_serialized_bytes": residual_path.stat().st_size,
                "surface_array_bytes": sum(array.nbytes for array in residual_surface.values()),
                "spacing_m": mapper.config.surface_sample_spacing_m,
                "extent_sigma": mapper.config.surface_extent_sigma,
                "instance_ids_modified": False,
                "free_or_unlabelled_parent_semantics_created": False,
            })
            serialized["residual_query_surface_serialized"] = residual_path.stat().st_size
            # Auxiliary query artifact, not an increase to native compact map
            # bytes.  The old primary surface/tracker also remain necessary.
            stage_timing["residual_surface_export_and_index_s"] = time.perf_counter() - started
        prediction_root = output / "official_predictions" / name
        prediction_dir = prediction_root / "sequences" / f"{args.sequence:02d}" / "predictions"
        official_rows, paper_rows = [], []
        official_instance_rows, paper_instance_rows = [], []
        official_category_instance_rows, paper_category_instance_rows = [], []
        range_names = tuple(name for name, _ in range_bin_masks(np.empty(0)))
        range_semantic_rows = {range_name: [] for range_name in range_names}
        range_instance_rows = {range_name: [] for range_name in range_names}
        range_category_instance_rows = {
            range_name: [] for range_name in range_names
        }
        projection_timing = []
        projection_coverage = []
        for frame_id in dataset.selected_indices():
            scan = dataset.read_scan(frame_id)
            started = time.perf_counter()
            scan_world = dataset.scan_world_points(frame_id, scan)
            pred_semantic, pred_instance, distance = projector.project(
                scan_world,
                max_distance_m=float(evaluation_config.get("official_max_distance_m", 0.5)),
            )
            if identity_projector is not None:
                _, track_instance, track_distance = identity_projector.project(
                    scan_world,
                    max_distance_m=float(
                        evaluation_config.get("official_max_distance_m", 0.5)
                    ),
                )
                # The two projectors compact IDs independently.  Offset the
                # semantic-core fallback so direct track IDs never collide.
                fallback = pred_instance > 0
                pred_instance[fallback] += len(identity_projector.instance_id_map)
                direct = track_instance > 0
                pred_instance[direct] = track_instance[direct]
            if residual_projector is not None:
                pred_semantic, distance, residual_row = residual_projector.apply(
                    scan_world, pred_semantic, distance,
                    max_distance_m=float(evaluation_config.get("official_max_distance_m", 0.5)),
                )
                residual_diagnostics["queried"] += residual_row["queried"]
                residual_diagnostics["recovered"] += residual_row["recovered"]
            projection_timing.append(time.perf_counter() - started)
            projection_coverage.append(float(np.mean(np.isfinite(distance) & (distance <= float(evaluation_config.get("official_max_distance_m", 0.5))))))
            write_scan_prediction(prediction_dir / f"{frame_id:06d}.label", pred_semantic, pred_instance)
            gt_semantic, gt_instance = unpack_panoptic_labels(dataset.read_packed_labels(frame_id))
            official_protocol = SemanticKittiProtocol("official")
            official_mask = protocol_point_mask(gt_semantic, None, None, None, official_protocol)
            official_rows.append(evaluate_semantic_arrays(pred_semantic, gt_semantic, official_mask, official_protocol))
            scan_ranges = np.linalg.norm(np.asarray(scan[:, :3], np.float64), axis=1)
            for range_name, range_mask in range_bin_masks(scan_ranges):
                evaluation_mask = official_mask & range_mask
                range_semantic_rows[range_name].append(
                    evaluate_semantic_arrays(
                        pred_semantic, gt_semantic, evaluation_mask, official_protocol
                    )
                )
                range_instance_rows[range_name].append(
                    evaluate_instance_arrays(
                        pred_semantic, pred_instance, gt_semantic, gt_instance,
                        evaluation_mask, official_protocol,
                        thing_raw_ids=instance_labels, minimum_region_vertices=50,
                    )
                )
                range_category_instance_rows[range_name].append(
                    evaluate_instance_arrays(
                        pred_semantic, pred_instance, gt_semantic, gt_instance,
                        evaluation_mask, official_protocol,
                        thing_raw_ids=instance_labels,
                        minimum_region_vertices=50,
                        gate_prediction_by_semantic=False,
                    )
                )
            paper_protocol = SemanticKittiProtocol("findanything_reconstructed", max_depth_m=float(evaluation_config.get("findanything_max_depth_m", 10.0)))
            paper_mask = protocol_point_mask(gt_semantic, dataset.scan_camera_points(scan), dataset.intrinsics, dataset.image_size, paper_protocol)
            paper_rows.append(evaluate_semantic_arrays(pred_semantic, gt_semantic, paper_mask, paper_protocol))
            official_instance_rows.append(evaluate_instance_arrays(
                pred_semantic, pred_instance, gt_semantic, gt_instance,
                official_mask, official_protocol,
                thing_raw_ids=instance_labels, minimum_region_vertices=50,
            ))
            official_category_instance_rows.append(evaluate_instance_arrays(
                pred_semantic, pred_instance, gt_semantic, gt_instance,
                official_mask, official_protocol,
                thing_raw_ids=instance_labels, minimum_region_vertices=50,
                gate_prediction_by_semantic=False,
            ))
            paper_instance_rows.append(evaluate_instance_arrays(
                pred_semantic, pred_instance, gt_semantic, gt_instance,
                paper_mask, paper_protocol,
                thing_raw_ids=instance_labels, minimum_region_vertices=50,
            ))
            paper_category_instance_rows.append(evaluate_instance_arrays(
                pred_semantic, pred_instance, gt_semantic, gt_instance,
                paper_mask, paper_protocol,
                thing_raw_ids=instance_labels, minimum_region_vertices=50,
                gate_prediction_by_semantic=False,
            ))
        official_summary = aggregate_protocol(official_rows, 19)
        paper_summary = aggregate_protocol(paper_rows, len(FINDANYTHING_RAW_CLASSES))
        official_instance_summary = aggregate_instance_rows(official_instance_rows)
        paper_instance_summary = aggregate_instance_rows(paper_instance_rows)
        official_category_instance_summary = aggregate_instance_rows(
            official_category_instance_rows
        )
        paper_category_instance_summary = aggregate_instance_rows(
            paper_category_instance_rows
        )
        range_summary = {
            range_name: {
                "semantic": aggregate_protocol(range_semantic_rows[range_name], 19),
                "instance": aggregate_instance_rows(range_instance_rows[range_name]),
                "instance_category_agnostic": aggregate_instance_rows(
                    range_category_instance_rows[range_name]
                ),
            }
            for range_name in range_names
        }
        range_summary["curve"] = {
            "semantic_miou": range_curve_summary(
                [range_summary[name]["semantic"]["miou"] for name in range_names],
                DEFAULT_RANGE_BINS_M,
            ),
            "semantic_fmiou": range_curve_summary(
                [range_summary[name]["semantic"]["frequency_weighted_iou"] for name in range_names],
                DEFAULT_RANGE_BINS_M,
            ),
            "instance_ap25": range_curve_summary(
                [range_summary[name]["instance"].get("one_to_one_f1_25", 0.0) for name in range_names],
                DEFAULT_RANGE_BINS_M,
            ),
            "instance_ap50": range_curve_summary(
                [range_summary[name]["instance"].get("one_to_one_f1_50", 0.0) for name in range_names],
                DEFAULT_RANGE_BINS_M,
            ),
        }
        write_json(output / "metrics" / name / "per_scan_semantic_official.json", official_rows)
        write_json(output / "metrics" / name / "per_scan_semantic_findanything.json", paper_rows)
        write_json(output / "metrics" / name / "per_scan_instance_official.json", official_instance_rows)
        write_json(output / "metrics" / name / "per_scan_instance_findanything.json", paper_instance_rows)
        write_json(output / "metrics" / name / "per_scan_instance_official_category_agnostic.json", official_category_instance_rows)
        write_json(output / "metrics" / name / "per_scan_instance_findanything_category_agnostic.json", paper_category_instance_rows)
        write_json(output / "metrics" / name / "multiscale_range.json", range_summary)
        pre_official_elapsed = time.perf_counter() - postprocess_started
        label_count = len(list(dataset.label_dir.glob("*.label")))
        official_records = None
        if not args.skip_official_scripts and len(dataset.selected_indices()) == label_count:
            official_records = official_scripts(
                args.semantic_kitti_api, args.four_d_stop_root,
                dataset.dataset_root, prediction_root,
                output / "metrics" / name / "official_api", args.sequence,
            )
        results[name] = {
            "semantic_official": official_summary,
            "semantic_findanything_reconstructed": paper_summary,
            "multiscale_range": range_summary,
            # Backward-compatible alias of the former full-scan condition.
            "instance_scan_macro": official_instance_summary,
            "instance_official_scan_macro": official_instance_summary,
            "instance_findanything_reconstructed_scan_macro": paper_instance_summary,
            "instance_official_category_agnostic_scan_macro": official_category_instance_summary,
            "instance_findanything_category_agnostic_scan_macro": paper_category_instance_summary,
            "surface_points": len(xyz),
            "track_identity_surface_points": identity_surface_points,
            "predicted_instances": len(projector.instance_id_map),
            "coverage_within_knn": float(np.mean(projection_coverage)) if projection_coverage else 0.0,
            "integration_s": {"mean": float(np.mean(integration[name])), "p50": float(np.percentile(integration[name], 50)), "p95": float(np.percentile(integration[name], 95))},
            "projection_s": {"mean": float(np.mean(projection_timing)), "p95": float(np.percentile(projection_timing, 95))},
            "postprocess_s": {
                **stage_timing,
                "projection_total_s": float(np.sum(projection_timing)),
                "total_before_official_api_s": pre_official_elapsed,
                "official_api_s": time.perf_counter()
                - postprocess_started
                - pre_official_elapsed,
            },
            "serialized": serialized,
            "memory": memory,
            "statistics": statistics,
            "decoder": decoder_diagnostics,
            "object_language_bank": language_bank_record,
            "object_support_index": object_support_record,
            "residual_semantic_surface": residual_diagnostics,
            "online_instance_s": (
                {
                    "mean": float(np.mean([row["elapsed_s"] for row in online_instance_records])),
                    "p95": float(np.percentile([row["elapsed_s"] for row in online_instance_records], 95)),
                    "stages_mean": {
                        key: float(np.mean([row[key] for row in online_instance_records]))
                        for key in (
                            "proposal_lift_s", "proposal_cache_load_s",
                            "proposal_geometry_lift_s", "proposal_rasterize_s",
                            "tracker_s", "lineage_s", "component_evidence_s",
                            "graph_update_s",
                        )
                    },
                }
                if name == "gmmap" and online_instance_records else None
            ),
            "official_api_ran": bool(official_records),
            "official_api": official_records,
        }
        if name == "gmmap" and frame_records:
            component_counts = np.asarray(
                [
                    row["gmmap_occupied_components"]
                    + row["gmmap_free_components"]
                    for row in frame_records
                ],
                np.float64,
            )
            geometry_pixels = int(
                sum(row["valid_geometry_pixels"] for row in frame_records)
            )
            results[name]["representation_scaling"] = {
                "geometry_views_per_sensor_frame": int(
                    frame_records[0]["geometry_views"]
                ),
                "integrated_geometry_pixels": geometry_pixels,
                "components_per_million_geometry_pixels": float(
                    component_counts[-1] * 1.0e6 / max(geometry_pixels, 1)
                ),
                "component_growth_per_sensor_frame": float(
                    np.polyfit(np.arange(len(component_counts)), component_counts, 1)[0]
                    if len(component_counts) > 1 else component_counts[0]
                ),
            }
    write_json(output / "scene_metrics.json", results)
    write_json(output / "resolved_config.json", config)
    resolved_config_path = output / "resolved_config.json"
    manifest = {
        "schema_version": 1,
        "dataset": "SemanticKITTI" if adapter is None else adapter.dataset_name,
        "sequence": args.sequence if adapter is None else adapter.scope.get('sequence'),
        "seed": args.seed,
        "selected_frames": selected_frames,
        "execution": execution,
        "depth_source": depth_source,
        "semantic_source": source,
        "methods": methods,
        "integration_repository": integration_repository_at_start,
        "integration_repository_at_completion": git_snapshot(ROOT),
        "semantic_kitti_api": git_snapshot(args.semantic_kitti_api),
        "four_d_panoptic_evaluator": git_snapshot(args.four_d_stop_root),
        "prediction_cache": fingerprint(
            frozen_cache if write_frozen_cache else args.prediction_cache
        ),
        "prediction_cache_source": str(
            (frozen_cache if write_frozen_cache else args.prediction_cache).resolve()
        ),
        "prediction_cache_written": (
            str(frozen_cache.resolve()) if write_frozen_cache else None
        ),
        "prediction_cache_reuse": {
            "enabled": bool(args.reuse_existing_frozen_cache),
            "hits": int(semantic_cache_hits),
            "misses": int(semantic_cache_misses),
        },
        "feature_persistence": feature_persistence,
        "semantic_routing": provider.routing_statistics() if hasattr(provider, "routing_statistics") else None,
        "region_ownership": provider.ownership_statistics() if hasattr(provider, "ownership_statistics") else None,
        "tracker_geometry_cache_array_bytes": instance_tracker.geometry_cache_bytes() if instance_tracker is not None else 0,
        "object_language_bank": (
            language_bank.statistics() if language_bank is not None else None
        ),
        "source_fingerprint": {
            **python_source_at_start,
            "captured": "before experiment imports and mapping",
            "resolved_config_sha256": hashlib.sha256(
                resolved_config_path.read_bytes()
            ).hexdigest(),
        },
        "cache_fingerprint_limitation": (
            "prediction_cache.sha256_names_sizes covers names and sizes, not file contents"
        ),
        "instance_proposal_cache": (
            str(args.instance_proposal_cache.resolve())
            if args.instance_proposal_cache is not None else None
        ),
        "instance_proposal_manifest": (
            json.loads((args.instance_proposal_cache / "manifest.json").read_text(encoding="utf-8"))
            if args.instance_proposal_cache is not None else None
        ),
        "instance_spatial_modes": spatial_mode_serialization,
        "geometry_source": str(
            gmmap_mapping.get("geometry_source", "camera_projected_depth")
        ),
        "organized_lidar_config": (
            json_ready(vars(organized_lidar))
            if organized_lidar is not None else None
        ),
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "failures": [],
    }
    if adapter is not None:
        manifest['unified_contract'] = adapter.contract
    if cuda_requested:
        try:
            import torch
            manifest["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
        except Exception:
            manifest["peak_vram_bytes"] = None
    else:
        manifest["peak_vram_bytes"] = 0
    manifest["wall_timing"] = {
        "run_wall_s_until_manifest_write": time.perf_counter() - run_wall_started,
        "frame_input_s_sum": float(
            sum(row["frame_input_s"] for row in frame_records)
        ),
        "frame_processing_wall_s_sum": float(
            sum(row["frame_processing_wall_s"] for row in frame_records)
        ),
        "frozen_cache_write_s_sum": float(
            sum(row["frozen_cache_write_s"] for row in frame_records)
        ),
        "scope": (
            "Monotonic enclosing wall from main entry through metrics/config and "
            "manifest construction; excludes manifest/timing JSON writes and final "
            "stdout serialization. Frame input measures dataset iterator next() only; "
            "frame processing begins after input delivery. Nested stage sums overlap."
        ),
        "instrumented_wall_is_not_regular_fps": True,
    }
    write_json(output / "manifest.json", manifest)
    if online_instance_records:
        write_json(output / "online_instance_timing.json", online_instance_records)
    print(json.dumps(json_ready(results), indent=2))


if __name__ == "__main__":
    main()
