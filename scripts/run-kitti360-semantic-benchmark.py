#!/usr/bin/env python3
"""Run a controlled KITTI-360 semantic/instance mapping benchmark.

All map backends consume identical low-dimensional 2D class IDs/confidence.
Dense VLM features, if used, are discarded before integration and are never
stored in GMMap Gaussians.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Dict, Iterable, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KITTI360_CLASS_NAMES = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)
KITTI360_LABEL_IDS = (
    7,
    8,
    11,
    12,
    13,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    31,
    32,
    33,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--config-is-resolved", action="store_true",
        help="Use an archived expanded runtime JSON without following its old extends path.",
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/kitti360")
    )
    parser.add_argument(
        "--rayfronts-root", type=Path, default=Path("/data/external/RayFronts")
    )
    parser.add_argument(
        "--kitti360-scripts-root",
        type=Path,
        default=Path("/data/external/kitti360Scripts"),
    )
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--methods", default="semantic_voxel,gmmap")
    parser.add_argument(
        "--semantic-source", choices=("constant", "cached", "naradio", "proposal_clip"), default=None
    )
    parser.add_argument("--prediction-cache", type=Path)
    parser.add_argument(
        "--reuse-existing-frozen-cache", action="store_true",
        help=(
            "With semantic-source=naradio, reuse frame NPZs already present "
            "under this run root and infer only missing frames."
        ),
    )
    parser.add_argument("--constant-label-id", type=int, default=7)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gmmap-cuda", action="store_true")
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--official-eval", action="store_true")
    parser.add_argument("--eval-overlap-only", action="store_true", default=True)
    parser.add_argument("--eval-k", type=int, default=5)
    parser.add_argument("--eval-max-distance-m", type=float, default=2.0)
    parser.add_argument("--instance-radius-m", type=float)
    parser.add_argument("--instance-min-points", type=int)
    parser.add_argument(
        "--instance-decoder",
        choices=(
            "connected_components",
            "hierarchical_ellipsoid",
            "online_ellipsoid_graph",
        ),
    )
    parser.add_argument(
        "--instance-entity-cache",
        type=Path,
        help="ordered uint16 category-agnostic online entity masks",
    )
    parser.add_argument(
        "--instance-proposal-cache",
        type=Path,
        help=(
            "frame-ID keyed FindAnything/eSAM overlapping proposals; enables "
            "the causal outdoor tracker before component evidence integration"
        ),
    )
    parser.add_argument(
        "--surface-decode-strategy",
        choices=("class_modes", "native_partition"),
    )
    parser.add_argument("--surface-sample-spacing-m", type=float)
    parser.add_argument("--surface-extent-sigma", type=float)
    parser.add_argument("--surface-max-samples-per-mode", type=int)
    parser.add_argument(
        "--native-partition-export-local-modes",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--region-surface-local-override",
        action="store_true",
        default=None,
    )
    return parser.parse_args()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()


def repository_snapshot(path: Path) -> Dict[str, object]:
    status = subprocess.check_output(["git", "status", "--short"], cwd=path, text=True)
    diff = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--binary"], cwd=path
    )
    return {
        "commit": revision(path),
        "dirty": bool(status.strip()),
        "status_short": status.splitlines(),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def directory_fingerprint(directory: Path) -> Dict[str, object]:
    paths = sorted(
        tuple(Path(directory).glob("*.npz")) + tuple(Path(directory).glob("*.npy"))
    )
    digest = hashlib.sha256()
    total = 0
    for path in paths:
        size = path.stat().st_size
        total += size
        digest.update(path.name.encode("utf-8"))
        digest.update(str(size).encode("ascii"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return {"files": len(paths), "bytes": total, "sha256": digest.hexdigest()}


def gpu_snapshot(physical_id: int):
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={physical_id}",
                "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        fields = [item.strip() for item in output.split(",")]
        return {
            "physical_id": int(fields[0]),
            "name": fields[1],
            "uuid": fields[2],
            "driver_version": fields[3],
            "memory_total_mib": int(fields[4]),
            "memory_used_mib": int(fields[5]),
            "utilization_percent": int(fields[6]),
        }
    except Exception as error:
        return {"physical_id": physical_id, "query_error": repr(error)}


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def predict_with_optional_cache(frame, provider, cache_provider, cache_path: Path):
    if cache_provider is not None and cache_path.is_file():
        return cache_provider.predict(frame), True
    return provider.predict(frame), False


def overlapping_windows(windows: Iterable, selected_frames: Sequence[int]):
    if not selected_frames:
        return tuple()
    first = min(int(frame) for frame in selected_frames)
    last = max(int(frame) for frame in selected_frames)
    return tuple(
        window
        for window in windows
        if int(window.end_frame) >= first and int(window.start_frame) <= last
    )


def run_official(command: Sequence[str]) -> Dict[str, object]:
    completed = subprocess.run(command, text=True, capture_output=True, check=True)
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"stdout": completed.stdout, "stderr": completed.stderr}


def main() -> None:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    np.random.seed(args.seed)
    integration_repository_at_start = repository_snapshot(PROJECT_ROOT)
    gpu_at_start = gpu_snapshot(args.gpu) if args.gpu is not None else None
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from gmmapro.outdoor import (
        load_extended_benchmark_json,
        organized_lidar_config_from_mapping,
    )

    config = load_extended_benchmark_json(args.config, resolved=args.config_is_resolved)
    evaluation_config = dict(config.get("evaluation", {}))
    instance_radius_m = float(
        args.instance_radius_m
        if args.instance_radius_m is not None
        else evaluation_config.get("instance_radius_m", 2.0)
    )
    instance_min_points = int(
        args.instance_min_points
        if args.instance_min_points is not None
        else evaluation_config.get("instance_min_points", 20)
    )
    instance_radius_by_label = {
        int(label): float(radius)
        for label, radius in evaluation_config.get(
            "instance_radius_by_label", {}
        ).items()
    }
    instance_decoder = str(
        args.instance_decoder
        or evaluation_config.get("instance_decoder", "connected_components")
    )
    export_identity = str(evaluation_config.get("instance_export_identity", "per_surface_clustering"))
    if export_identity not in ("per_surface_clustering", "raw_class_compatible_transfer"):
        raise ValueError("unknown instance_export_identity")
    if export_identity == "raw_class_compatible_transfer" and (
        instance_decoder != "hierarchical_ellipsoid"
        or config.get("gmmap", {}).get("official_surface_projection") != "protocol_voxel_centers"
    ):
        raise ValueError("raw identity transfer requires hierarchical_ellipsoid and protocol_voxel_centers")
    if (
        instance_decoder == "online_ellipsoid_graph"
        and args.instance_entity_cache is None
        and args.instance_proposal_cache is None
    ):
        raise ValueError(
            "online ellipsoid graph requires --instance-entity-cache or "
            "--instance-proposal-cache"
        )
    if args.instance_entity_cache is not None and args.instance_proposal_cache is not None:
        raise ValueError("entity and proposal caches are mutually exclusive")
    if instance_radius_m <= 0.0 or instance_min_points <= 0:
        raise ValueError("instance decoder radius and minimum points must be positive")
    source_name = args.semantic_source or config.get("input", {}).get(
        "semantic_source", "constant"
    )
    if args.reuse_existing_frozen_cache and source_name != "naradio":
        raise ValueError("existing frozen-cache reuse requires semantic-source=naradio")
    if (source_name in {"naradio", "proposal_clip"} or args.gmmap_cuda) and args.gpu is None:
        raise ValueError("--gpu is required for NARADIO or --gmmap-cuda")
    if args.gpu is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(args.kitti360_scripts_root))
    native_build = "build-cuda" if args.gmmap_cuda else "build-cpu"
    sys.path.insert(
        0, str(PROJECT_ROOT / "third_party" / "GMMap" / native_build / "python")
    )

    from gmmapro.backends.gmmap_instance import (
        load_native_module,
        native_config_from_camera,
    )
    from gmmapro.evaluation.kitti360 import (
        cluster_surface_instances,
        discover_windows,
        read_window_points,
        write_ground_truth_list,
        write_instance_predictions,
        write_semantic_predictions,
    )
    from gmmapro.outdoor import (
        GaussianSemanticMap,
        Kitti360Dataset,
        Kitti360DatasetConfig,
        SemanticPrediction,
        SparseVoxelSemanticMap,
        aggregate_rayfronts_voxel_labels,
        gaussian_semantic_config_from_mapping,
        load_proposal_frame,
    )
    from gmmapro.outdoor.instance_tracks import (
        CausalOutdoorInstanceTracker,
        OutdoorProjectionContext,
        OutdoorTrackConfig,
        OutdoorTrackObservation,
    )
    from gmmapro.outdoor.semantic_map import depth_to_world
    from gmmapro.outdoor.surface_identity import transfer_surface_identity
    from gmmapro.outdoor.segmentation import (
        CachedSemanticProvider,
        NARadioSemanticProvider,
        ProposalCLIPSemanticProvider,
        KeyframeSemanticProvider,
        CityscapesSegFormerProvider,
        HybridLightweightSemanticProvider,
    )
    from gmmapro.outdoor.ellipsoid_instances import (
        HierarchicalEllipsoidInstanceConfig,
        OnlineEllipsoidInstanceGraph,
        OnlineEllipsoidInstanceGraphConfig,
        aggregate_entity_ids_to_protocol_surface,
        cluster_surface_instances_hierarchical_ellipsoid,
        merge_instance_cores_by_entity_evidence,
    )

    dataset_config = config["dataset"]
    gmmap_mapping = dict(config.get("gmmap", {}))
    organized_lidar = organized_lidar_config_from_mapping(
        gmmap_mapping,
        default_max_range_m=float(dataset_config["max_depth_m"]),
    )
    frame_range = dict(dataset_config["frame_range"])
    if args.start is not None:
        frame_range["start"] = args.start
    if args.end is not None:
        frame_range["end"] = args.end
    if args.step is not None:
        frame_range["step"] = args.step
    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(
            root=args.dataset_root,
            sequence=args.sequence,
            camera=int(dataset_config["camera"]),
            start=int(frame_range["start"]),
            end=int(frame_range["end"]),
            step=int(frame_range["step"]),
            max_depth_m=float(dataset_config["max_depth_m"]),
            organized_lidar=organized_lidar,
        )
    )
    output = args.runs_root / f"seq{args.sequence:04d}" / f"seed-{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    prediction_cache = output / "frozen_predictions"
    write_prediction_cache = source_name != "cached"
    if write_prediction_cache:
        prediction_cache.mkdir(parents=True, exist_ok=True)

    if source_name == "cached":
        if args.prediction_cache is None:
            raise ValueError("--prediction-cache is required for cached predictions")
        provider = CachedSemanticProvider(
            args.prediction_cache,
            int(config.get("input", {}).get("semantic_evidence_top_k", 1)),
        )
    elif source_name == "naradio":
        encoder_resolution = tuple(
            int(((int(value) + 15) // 16) * 16) for value in dataset.image_size
        )
        provider = NARadioSemanticProvider(
            KITTI360_CLASS_NAMES,
            args.rayfronts_root,
            output_label_ids=KITTI360_LABEL_IDS,
            model_version=config.get("segmentation", {}).get("model", "radio_v2.5-l"),
            device="cuda",
            input_resolution=encoder_resolution,
            prompt_denoising_threshold=float(
                config.get("segmentation", {}).get("prompt_denoising_threshold", 0.5)
            ),
            prediction_threshold=float(
                config.get("segmentation", {}).get("prediction_threshold", 0.1)
            ),
        )
    elif source_name == "proposal_clip":
        if args.instance_proposal_cache is None:
            raise ValueError("proposal_clip requires --instance-proposal-cache")
        lightweight = dict((config.get("segmentation") or {}).get("lightweight", {}))
        provider = ProposalCLIPSemanticProvider(
            KITTI360_CLASS_NAMES,
            args.instance_proposal_cache,
            KITTI360_LABEL_IDS,
            model_name=str(lightweight.get("model", "ViT-B-32")),
            pretrained=str(lightweight.get("pretrained", "laion2b_s34b_b79k")),
            cache_dir=Path(lightweight.get("cache_dir", "/checkpoints/open_clip")),
            device="cuda",
            maximum_regions=int(lightweight.get("maximum_regions", 48)),
            minimum_confidence=float(lightweight.get("minimum_confidence", 0.10)),
            crop_box_policy=str(lightweight.get("crop_box_policy", "metadata")),
            retain_region_class_scores=bool(lightweight.get("retain_region_class_scores", False)),
            region_descriptor_provider=str(lightweight.get("region_descriptor_provider", "masked_crop")),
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
                KITTI360_CLASS_NAMES, KITTI360_LABEL_IDS,
                model_name=str(lightweight["structure_model"]),
                cache_dir=Path(lightweight.get("structure_cache_dir", "/checkpoints/huggingface")),
                device="cuda",
            )
            provider = HybridLightweightSemanticProvider(
                structure, provider,
                proposal_label_ids=tuple(
                    int(value) for value in lightweight.get(
                        "proposal_override_label_ids", (24, 25, 26, 27, 28, 31, 32, 33)
                    )
                ),
                override_margin=float(lightweight.get("proposal_override_margin", 0.10)),
                fusion_policy=str(lightweight.get("fusion_policy", "legacy_confidence_margin")),
                minimum_log_likelihood_ratio=float(lightweight.get("minimum_log_likelihood_ratio", np.log(2.0))),
                require_unique_region_winner=bool(lightweight.get("require_unique_region_winner", False)),
                require_complete_taxonomy=bool(lightweight.get("require_complete_taxonomy", False)),
                local_support_policy=str(lightweight.get("local_support_policy", "proposal_union")),
                local_parent_taxonomy=lightweight.get("local_parent_taxonomy"),
                recent_fine_support=lightweight.get("recent_fine_support"),
            )
    else:
        provider = None
    cache_provider = (
        CachedSemanticProvider(
            prediction_cache,
            int(config.get("input", {}).get("semantic_evidence_top_k", 1)),
        )
        if args.reuse_existing_frozen_cache else None
    )

    methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    unsupported = set(methods) - {"semantic_voxel", "gmmap"}
    if unsupported:
        raise ValueError(f"unsupported methods: {sorted(unsupported)}")
    maps = {}
    online_instance_graph = None
    instance_tracker = None
    instance_graph_frame_records = []
    semantic_stride = int(config.get("input", {}).get("semantic_stride", 1))
    eval_voxel_m = float(config.get("evaluation", {}).get("voxel_m", 1.0))
    if "semantic_voxel" in methods:
        maps["semantic_voxel"] = SparseVoxelSemanticMap(eval_voxel_m, semantic_stride)
    if "gmmap" in methods:
        gm = gmmap_mapping
        module = load_native_module()
        native_config = native_config_from_camera(
            height=int(dataset.geometry_image_size[0]),
            width=int(dataset.geometry_image_size[1]),
            intrinsics=dataset.geometry_intrinsics,
            max_depth_m=float(gm.get("max_depth_m", dataset_config["max_depth_m"])),
            num_threads=args.num_threads,
            use_cuda=bool(args.gmmap_cuda),
            hellinger_occupied_scale=float(gm.get("hellinger_occupied_scale", 5.0)),
            hellinger_free=float(gm.get("hellinger_free_squared", 0.4)),
            hellinger_oversized=float(gm.get("hellinger_oversized_squared", 0.4)),
            min_gaussian_length=float(gm.get("min_gaussian_length_m", 0.05)),
            frame_max_scale=float(gm.get("frame_max_scale", 4.0)),
            fusion_max_scale=float(gm.get("fusion_max_scale", 10.0)),
            minimum_pixels=int(gm.get("minimum_pixels", 6)),
            minimum_lines=int(gm.get("minimum_lines", 3)),
            preserve_details_far_objects=bool(
                gm.get("preserve_details_far_objects", False)
            ),
            preserve_details_min_range_m=float(
                gm.get("preserve_details_min_range_m", 0.0)
            ),
            adaptive_threshold_scale=float(gm.get("adaptive_threshold_scale", 1.0)),
            noise_threshold=float(gm.get("noise_threshold_m", 0.2)),
            native_module=module,
        )
        semantic_overrides = {
            key: value
            for key, value in {
                "surface_decode_strategy": args.surface_decode_strategy,
                "surface_sample_spacing_m": args.surface_sample_spacing_m,
                "surface_extent_sigma": args.surface_extent_sigma,
                "surface_max_samples_per_mode": args.surface_max_samples_per_mode,
                "native_partition_export_local_modes": args.native_partition_export_local_modes,
                "region_surface_local_override": args.region_surface_local_override,
            }.items()
            if value is not None
        }
        maps["gmmap"] = GaussianSemanticMap(
            module.InstanceMap(native_config),
            gaussian_semantic_config_from_mapping(
                gm,
                semantic_stride=semantic_stride,
                overrides=semantic_overrides,
            ),
        )
        if instance_decoder == "online_ellipsoid_graph":
            graph_mapping = dict(evaluation_config.get("online_instance_graph", {}))
            track_mapping = dict(config.get("outdoor_instance_tracker", {}))
            graph_keys = (
                "top_k_instances_per_component",
                "minimum_component_weight",
                "minimum_committed_views",
                "minimum_dominant_fraction",
                "minimum_dominant_margin",
                "negative_evidence_scale",
            )
            online_instance_graph = OnlineEllipsoidInstanceGraph(
                OnlineEllipsoidInstanceGraphConfig(
                    **{
                        key: graph_mapping[key]
                        for key in graph_keys
                        if key in graph_mapping
                    }
                )
            )
            if args.instance_proposal_cache is not None:
                tracker_keys = set(OutdoorTrackConfig.__dataclass_fields__)
                instance_tracker = CausalOutdoorInstanceTracker(
                    OutdoorTrackConfig(
                        **{
                            key: value
                            for key, value in track_mapping.items()
                            if key in tracker_keys
                        }
                    )
                )

    segmentation_timings = []
    semantic_cache_hits = 0
    semantic_cache_misses = 0
    timings = {name: [] for name in maps}
    frame_records = []
    for selected_frame_index, frame in enumerate(dataset):
        started = time.perf_counter()
        if provider is None:
            valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
            prediction = SemanticPrediction(
                np.full(frame.depth_m.shape, args.constant_label_id, np.uint16),
                valid.astype(np.float32),
            )
            cache_hit = False
        else:
            prediction, cache_hit = predict_with_optional_cache(
                frame, provider, cache_provider,
                prediction_cache / f"{frame.frame_id:06d}.npz",
            )
        semantic_cache_hits += int(cache_hit)
        semantic_cache_misses += int(not cache_hit)
        segmentation_timings.append(time.perf_counter() - started)
        if write_prediction_cache and not cache_hit:
            np.savez_compressed(
                prediction_cache / f"{frame.frame_id:06d}.npz",
                **prediction.cache_arrays(),
            )
        record = {
            "frame_id": int(frame.frame_id),
            "valid_depth_pixels": int(
                np.count_nonzero(np.isfinite(frame.depth_m) & (frame.depth_m > 0.0))
            ),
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
            "segmentation_s": segmentation_timings[-1],
            "semantic_cache_hit": bool(cache_hit),
        }
        for name, mapper in maps.items():
            started = time.perf_counter()
            mapper.integrate(frame, prediction)
            elapsed = time.perf_counter() - started
            timings[name].append(elapsed)
            record[f"{name}_integration_s"] = elapsed
            if name == "gmmap":
                current_statistics = mapper.native_map.component_statistics()
                record["gmmap_occupied_components"] = int(
                    current_statistics["occupied_components"]
                )
                record["gmmap_free_components"] = int(
                    current_statistics["free_components"]
                )
            if name == "gmmap" and online_instance_graph is not None:
                graph_started = time.perf_counter()
                proposal_masks = None
                track_assignments = None
                if args.instance_entity_cache is not None:
                    entity_path = (
                        args.instance_entity_cache / f"{selected_frame_index:06d}.npy"
                    )
                    if not entity_path.is_file():
                        raise FileNotFoundError(entity_path)
                    entity_ids = np.load(entity_path)
                    identity_input = str(entity_path)
                else:
                    proposal_path = (
                        args.instance_proposal_cache / f"{frame.frame_id:06d}.npz"
                    )
                    if not proposal_path.is_file():
                        raise FileNotFoundError(proposal_path)
                    proposals = load_proposal_frame(
                        proposal_path, image_shape=frame.depth_m.shape
                    )
                    proposal_masks = int(len(proposals.masks))
                    depth_valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
                    world = depth_to_world(frame)
                    observations = []
                    pixel_budget = int(
                        track_mapping.get("proposal_mask_pixel_budget", 4096)
                    )
                    if pixel_budget <= 0:
                        raise ValueError("proposal_mask_pixel_budget must be positive")
                    for entity_id, mask in enumerate(proposals.masks, start=1):
                        mask = np.asarray(mask, bool)
                        valid = mask & depth_valid
                        if not np.any(valid):
                            continue
                        mask_pixels = np.column_stack(np.nonzero(mask)).astype(
                            np.float32
                        )
                        if len(mask_pixels) > pixel_budget:
                            keep = np.linspace(
                                0, len(mask_pixels) - 1, pixel_budget, dtype=np.int64
                            )
                            mask_pixels = mask_pixels[keep]
                        observations.append(
                            OutdoorTrackObservation(
                                entity_id, world[valid], mask_pixels
                            )
                        )
                    assignments = instance_tracker.update(
                        selected_frame_index,
                        observations,
                        OutdoorProjectionContext(
                            frame.intrinsics,
                            frame.world_from_camera,
                            frame.depth_m,
                        ),
                    )
                    track_assignments = int(len(assignments))
                    local_to_track = {
                        assignment.entity_id: assignment.track_id
                        for assignment in assignments
                    }
                    entity_ids = np.zeros(frame.depth_m.shape, np.int64)
                    areas = np.asarray(proposals.masks).reshape(
                        len(proposals.masks), -1
                    ).sum(1)
                    for local_index in sorted(
                        range(len(proposals.masks)),
                        key=lambda index: (int(areas[index]), index),
                    ):
                        track_id = local_to_track.get(local_index + 1)
                        if track_id is None:
                            continue
                        mask = np.asarray(proposals.masks[local_index], bool)
                        entity_ids[mask & (entity_ids == 0)] = track_id
                    identity_input = str(proposal_path)
                online_instance_graph.migrate_lineage_events(
                    mapper.last_occupied_lineage_events()
                )
                observations, occupied_ids = mapper.component_entity_evidence(
                    frame, entity_ids
                )
                online_instance_graph.update(
                    selected_frame_index,
                    observations,
                    occupied_component_ids=occupied_ids,
                )
                graph_elapsed = time.perf_counter() - graph_started
                record["online_instance_graph_s"] = graph_elapsed
                instance_graph_frame_records.append(
                    {
                        "frame_id": int(frame.frame_id),
                        "identity_input": identity_input,
                        "proposal_masks": proposal_masks,
                        "track_assignments": track_assignments,
                        "observations": len(observations),
                        "occupied_candidates": len(occupied_ids),
                        "elapsed_s": graph_elapsed,
                    }
                )
        frame_records.append(record)

    raw_predictions = output / "raw_predictions"
    raw_predictions.mkdir(parents=True, exist_ok=True)
    scene_metrics = {}
    official_records = {}
    selected = dataset.selected_indices()
    windows = discover_windows(args.dataset_root, args.sequence, "train")
    if args.eval_overlap_only:
        windows = overlapping_windows(windows, selected)
    nonempty_windows = []
    empty_windows = []
    for window in windows:
        if len(read_window_points(window.path)["xyz"]) == 0:
            empty_windows.append(window)
        else:
            nonempty_windows.append(window)
    windows = tuple(nonempty_windows)
    for name, mapper in maps.items():
        if name == "gmmap":
            xyz, labels, confidence = mapper.surface()
            gm = dict(config.get("gmmap", {}))
            official_projection = str(
                gm.get("official_surface_projection", "raw_samples")
            )
            official_weighting = str(gm.get("official_surface_weighting", "uniform"))
            confidence_power = float(gm.get("official_surface_confidence_power", 1.0))
            if official_weighting == "uniform":
                projection_weights = np.ones(len(labels), np.float64)
            elif official_weighting == "confidence":
                if confidence_power <= 0.0:
                    raise ValueError(
                        "gmmap.official_surface_confidence_power must be positive"
                    )
                projection_weights = (
                    np.maximum(np.asarray(confidence, np.float64), 1.0e-6)
                    ** confidence_power
                )
            else:
                raise ValueError(
                    "gmmap.official_surface_weighting must be "
                    "'uniform' or 'confidence'"
                )
            if official_projection == "protocol_voxel_centers":
                official_xyz, official_labels, official_confidence = (
                    aggregate_rayfronts_voxel_labels(
                        xyz,
                        labels,
                        projection_weights,
                        float(config.get("evaluation", {}).get("voxel_m", 1.0)),
                    )
                )
            elif official_projection == "raw_samples":
                official_xyz, official_labels, official_confidence = (
                    xyz,
                    labels,
                    confidence,
                )
            else:
                raise ValueError(
                    "gmmap.official_surface_projection must be "
                    "'raw_samples' or 'protocol_voxel_centers'"
                )
            np.savez_compressed(
                raw_predictions / "gmmap_official_surface.npz",
                xyz=official_xyz,
                labels=official_labels.astype(np.uint8, copy=False),
                confidence=official_confidence,
            )
            ellipsoid_payload = mapper.ellipsoids()
            np.savez_compressed(
                raw_predictions / "gmmap_ellipsoids.npz", **ellipsoid_payload
            )
            serialized = mapper.save(output / "maps" / name)
            statistics = mapper.statistics()
            memory = mapper.memory_bytes()
        else:
            xyz, labels = mapper.surface()
            confidence = np.ones(len(labels), np.float32)
            official_projection = "native_voxel_centers"
            official_weighting = "uniform"
            confidence_power = 1.0
            official_xyz, official_labels, official_confidence = (
                xyz,
                labels,
                confidence,
            )
            map_path = output / "maps" / name
            map_path.mkdir(parents=True, exist_ok=True)
            artifact = map_path / "semantic_voxels.npz"
            np.savez_compressed(artifact, xyz=xyz, labels=labels)
            serialized = {"total_serialized": artifact.stat().st_size}
            statistics = {"semantic_voxels": int(len(xyz))}
            memory = {"total_accounted": mapper.memory_bytes()}
        instance_ids = cluster_surface_instances(
            xyz,
            labels,
            radius_m=instance_radius_m,
            min_points=instance_min_points,
            radius_by_label=instance_radius_by_label,
        )
        official_instance_ids = None
        if not (name == "gmmap" and export_identity == "raw_class_compatible_transfer"):
            official_instance_ids = cluster_surface_instances(
                official_xyz, official_labels, radius_m=instance_radius_m,
                min_points=instance_min_points, radius_by_label=instance_radius_by_label,
            )
        hierarchical_diagnostics = None
        if name == "gmmap" and instance_decoder == "hierarchical_ellipsoid":
            mapping = dict(evaluation_config.get("hierarchical_ellipsoid", {}))
            if "core_radius_by_label" in mapping:
                mapping["core_radius_by_label"] = tuple(
                    sorted(
                        (int(key), float(value))
                        for key, value in mapping["core_radius_by_label"].items()
                    )
                )
            if "structure_labels" in mapping:
                mapping["structure_labels"] = tuple(
                    int(value) for value in mapping["structure_labels"]
                )
            hierarchical_config = HierarchicalEllipsoidInstanceConfig(**mapping)
            occupied = ~np.asarray(ellipsoid_payload["is_free"], bool)
            support = (
                ellipsoid_payload["means"][occupied],
                ellipsoid_payload["covariances"][occupied],
                ellipsoid_payload["semantic_labels"][occupied],
                ellipsoid_payload["appearance_mean"][occupied],
                ellipsoid_payload["appearance_variance"][occupied],
                ellipsoid_payload["appearance_weight"][occupied],
            )
            instance_ids, raw_diagnostics = (
                cluster_surface_instances_hierarchical_ellipsoid(
                    xyz,
                    labels,
                    *support,
                    config=hierarchical_config,
                    return_diagnostics=True,
                )
            )
            if export_identity == "raw_class_compatible_transfer":
                official_instance_ids = transfer_surface_identity(
                    xyz, labels, instance_ids, projection_weights, official_xyz, official_labels,
                    float(evaluation_config.get("voxel_m", 1.0)),
                )
                official_diagnostics = {"identity_source": export_identity,
                    "new_instance_ids_created": int(len(set(official_instance_ids[official_instance_ids > 0]) - set(instance_ids)))}
            else:
                official_instance_ids, official_diagnostics = (
                    cluster_surface_instances_hierarchical_ellipsoid(
                        official_xyz,
                        official_labels,
                        *support,
                        config=hierarchical_config,
                        return_diagnostics=True,
                    )
                )
            hierarchical_diagnostics = {
                "raw": raw_diagnostics,
                "official": official_diagnostics,
            }
        if name == "gmmap" and online_instance_graph is not None:
            raw_component_ids = mapper.assign_occupied_component_ids(xyz)
            graph_ids = online_instance_graph.decode(raw_component_ids)
            raw_valid = graph_ids > 0
            official_graph_ids = aggregate_entity_ids_to_protocol_surface(
                xyz, graph_ids, official_xyz, eval_voxel_m
            )
            official_valid = official_graph_ids > 0
            graph_mapping = dict(evaluation_config.get("online_instance_graph", {}))
            merge_kwargs = {
                key: graph_mapping[key]
                for key in (
                    "minimum_core_support_fraction",
                    "minimum_entity_purity",
                    "minimum_entity_margin",
                    "minimum_cores_per_merge",
                )
                if key in graph_mapping
            }
            instance_ids, raw_core_diagnostics = (
                merge_instance_cores_by_entity_evidence(
                    instance_ids,
                    labels,
                    graph_ids,
                    return_diagnostics=True,
                    **merge_kwargs,
                )
            )
            official_instance_ids, official_core_diagnostics = (
                merge_instance_cores_by_entity_evidence(
                    official_instance_ids,
                    official_labels,
                    official_graph_ids,
                    return_diagnostics=True,
                    **merge_kwargs,
                )
            )
        np.savez_compressed(
            raw_predictions / f"{name}.npz",
            xyz=xyz,
            labels=labels.astype(np.uint8, copy=False),
            confidence=confidence,
            instance_ids=instance_ids,
        )
        graph_timing = (
            [item["elapsed_s"] for item in instance_graph_frame_records]
            if name == "gmmap" and online_instance_graph is not None
            else [0.0] * len(timings[name])
        )
        full_mapping_timing = [
            base + graph for base, graph in zip(timings[name], graph_timing)
        ]
        end_to_end_timing = [
            segmentation + mapping
            for segmentation, mapping in zip(segmentation_timings, full_mapping_timing)
        ]
        metrics = {
            "timing_s": {
                "mean": float(np.mean(timings[name])),
                "p50": percentile(timings[name], 50),
                "p95": percentile(timings[name], 95),
            },
            "end_to_end_timing_s": {
                "mean": float(np.mean(end_to_end_timing)),
                "p50": percentile(end_to_end_timing, 50),
                "p95": percentile(end_to_end_timing, 95),
            },
            "mapping_plus_instance_timing_s": {
                "mean": float(np.mean(full_mapping_timing)),
                "p50": percentile(full_mapping_timing, 50),
                "p95": percentile(full_mapping_timing, 95),
            },
            "surface_points": int(len(xyz)),
            "official_surface_points": int(len(official_xyz)),
            "instance_export_identity": export_identity if name == "gmmap" else "per_surface_clustering",
            "official_surface_projection": official_projection,
            "official_surface_weighting": official_weighting,
            "official_surface_confidence_power": float(confidence_power),
            "predicted_instances": int(
                len(set(int(value) for value in instance_ids if value > 0))
            ),
            "official_predicted_instances": int(
                len(set(int(value) for value in official_instance_ids if value > 0))
            ),
            "statistics": statistics,
            "memory_bytes": memory,
            "serialized_bytes": serialized,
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
            metrics["representation_scaling"] = {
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
        if name == "gmmap" and online_instance_graph is not None:
            metrics["online_instance_graph"] = {
                **online_instance_graph.statistics(),
                "tracker": (
                    instance_tracker.statistics()
                    if instance_tracker is not None
                    else None
                ),
                "timing_s": {
                    "mean": float(np.mean(graph_timing)) if graph_timing else 0.0,
                    "p50": percentile(graph_timing, 50),
                    "p95": percentile(graph_timing, 95),
                },
                "tracked_raw_surface_fraction": (
                    float(np.mean(raw_valid)) if len(raw_valid) else 0.0
                ),
                "tracked_official_surface_fraction": (
                    float(np.mean(official_valid)) if len(official_valid) else 0.0
                ),
                "raw_core_merge": raw_core_diagnostics,
                "official_core_merge": official_core_diagnostics,
            }
        if hierarchical_diagnostics is not None:
            metrics["hierarchical_ellipsoid"] = hierarchical_diagnostics
        if args.official_eval:
            pred_dir = output / "official_predictions" / name
            by_kind = {
                kind: tuple(window for window in windows if window.kind == kind)
                for kind in ("static", "dynamic")
            }
            official_records[name] = {}
            for kind, kind_windows in by_kind.items():
                if not kind_windows:
                    continue
                semantic_dir = pred_dir / "semantic" / kind
                instance_dir = pred_dir / "instance" / kind
                semantic_summary = write_semantic_predictions(
                    kind_windows,
                    official_xyz,
                    official_labels.astype(np.uint8, copy=False),
                    semantic_dir,
                    k=args.eval_k,
                    max_distance_m=args.eval_max_distance_m,
                )
                instance_summary = write_instance_predictions(
                    kind_windows,
                    official_xyz,
                    official_instance_ids,
                    official_labels.astype(np.uint8, copy=False),
                    instance_dir,
                    k=args.eval_k,
                    max_distance_m=args.eval_max_distance_m,
                )
                semantic_gt = write_ground_truth_list(
                    kind_windows, semantic_dir / "ground_truth_windows.txt"
                )
                instance_gt = write_ground_truth_list(
                    kind_windows, instance_dir / "ground_truth_windows.txt"
                )
                semantic_eval = run_official(
                    [
                        sys.executable,
                        str(
                            PROJECT_ROOT
                            / "scripts/run-kitti360-official-semantic-eval.py"
                        ),
                        "--dataset-root",
                        str(args.dataset_root),
                        "--predictions-root",
                        str(semantic_dir),
                        "--ground-truth-list",
                        str(semantic_gt),
                        "--export-dir",
                        str(semantic_dir / "eval"),
                        "--quiet",
                    ]
                )
                instance_eval = run_official(
                    [
                        sys.executable,
                        str(
                            PROJECT_ROOT
                            / "scripts/run-kitti360-official-instance-eval.py"
                        ),
                        "--dataset-root",
                        str(args.dataset_root),
                        "--predictions-root",
                        str(instance_dir),
                        "--ground-truth-list",
                        str(instance_gt),
                        "--export-dir",
                        str(instance_dir / "eval"),
                        "--quiet",
                    ]
                )
                official_records[name][kind] = {
                    "semantic_projection": semantic_summary,
                    "instance_projection": instance_summary,
                    "semantic_eval": semantic_eval,
                    "instance_eval": instance_eval,
                }
            metrics["official_eval_by_kind"] = official_records[name]
        scene_metrics[name] = metrics

    resolved = dict(config)
    resolved["resolved"] = {
        "integration_repo": str(integration_repository_at_start["commit"]),
        "integration_repository_snapshot": integration_repository_at_start,
        "integration_repository_at_completion": repository_snapshot(PROJECT_ROOT),
        "dataset_root": str(args.dataset_root),
        "kitti360_scripts_root": str(args.kitti360_scripts_root),
        "kitti360_scripts_revision": revision(args.kitti360_scripts_root),
        "sequence": int(args.sequence),
        "selected_frames": list(selected),
        "methods": methods,
        "semantic_source": source_name,
        "prediction_cache_written": (
            str(prediction_cache) if write_prediction_cache else None
        ),
        "prediction_cache_source": str(
            prediction_cache if write_prediction_cache else args.prediction_cache
        ),
        "prediction_cache_fingerprint": directory_fingerprint(
            prediction_cache if write_prediction_cache else args.prediction_cache
        ),
        "gpu": args.gpu,
        "gpu_at_start": gpu_at_start,
        "prediction_cache_reuse": {
            "enabled": bool(args.reuse_existing_frozen_cache),
            "hits": int(semantic_cache_hits),
            "misses": int(semantic_cache_misses),
        },
        "gmmap_cuda": bool(args.gmmap_cuda),
        "official_eval": bool(args.official_eval),
        "official_eval_windows": [window.relative_path for window in windows],
        "official_eval_empty_windows_skipped": [
            window.relative_path for window in empty_windows
        ],
        "eval_overlap_only": bool(args.eval_overlap_only),
        "eval_k": int(args.eval_k),
        "eval_max_distance_m": float(args.eval_max_distance_m),
        "instance_radius_m": instance_radius_m,
        "instance_min_points": instance_min_points,
        "instance_radius_by_label": instance_radius_by_label,
        "instance_decoder": instance_decoder,
        "instance_entity_cache": (
            str(args.instance_entity_cache)
            if args.instance_entity_cache is not None
            else None
        ),
        "instance_entity_cache_fingerprint": (
            directory_fingerprint(args.instance_entity_cache)
            if args.instance_entity_cache is not None
            else None
        ),
        "instance_proposal_cache": (
            str(args.instance_proposal_cache)
            if args.instance_proposal_cache is not None
            else None
        ),
        "instance_proposal_cache_fingerprint": (
            directory_fingerprint(args.instance_proposal_cache)
            if args.instance_proposal_cache is not None
            else None
        ),
        "effective_outdoor_instance_tracker_config": (
            json_ready(vars(instance_tracker.config))
            if instance_tracker is not None
            else None
        ),
        "effective_online_instance_graph_config": (
            json_ready(vars(online_instance_graph.config))
            if online_instance_graph is not None
            else None
        ),
        "effective_gaussian_semantic_config": (
            json_ready(vars(maps["gmmap"].config)) if "gmmap" in maps else None
        ),
        "geometry_source": str(
            gmmap_mapping.get("geometry_source", "camera_projected_depth")
        ),
        "organized_lidar_config": (
            json_ready(vars(organized_lidar))
            if organized_lidar is not None else None
        ),
    }
    summary = {
        "condition": "KITTI-360 controlled outdoor semantic/instance mapping",
        "config": str(args.config),
        "resolved_config": str(output / "resolved_config.json"),
        "manifest": str(output / "manifest.json"),
        "scene_metrics": scene_metrics,
        "frames": frame_records,
        "segmentation_timing_s": {
            "mean": float(np.mean(segmentation_timings)),
            "p50": percentile(segmentation_timings, 50),
            "p95": percentile(segmentation_timings, 95),
        },
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": sys.version,
        "platform": platform.platform(),
    }
    (output / "resolved_config.json").write_text(
        json.dumps(json_ready({key: value for key, value in resolved.items()
                               if key != "extends"}), indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "manifest.json").write_text(
        json.dumps(json_ready(resolved["resolved"]), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output / "scene_metrics.json").write_text(
        json.dumps(json_ready(scene_metrics), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output / "summary.json").write_text(
        json.dumps(json_ready(summary), indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            json_ready({"output": str(output), "metrics": scene_metrics}),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
