#!/usr/bin/env python3
"""Run a controlled TartanGround semantic voxel-vs-GMMap experiment."""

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
import threading
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--rayfronts-root", type=Path, default=Path("/data/external/RayFronts"))
    parser.add_argument("--clean-labels", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--semantic-source", choices=("gt_oracle", "cached", "naradio"), default=None)
    parser.add_argument("--prediction-cache", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--gmmap-cuda", action="store_true")
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--methods", default="semantic_voxel,gmmap")
    parser.add_argument("--end", type=int)
    parser.add_argument("--semantic-mode-min-relative-evidence", type=float)
    parser.add_argument("--semantic-frame-evidence-power", type=float)
    parser.add_argument("--semantic-component-competition-power", type=float)
    parser.add_argument(
        "--semantic-component-competition-scope",
        choices=("all", "local_modes"),
    )
    parser.add_argument("--semantic-assignment-components", type=int)
    parser.add_argument("--semantic-assignment-temperature", type=float)
    parser.add_argument("--semantic-assignment-min-responsibility", type=float)
    parser.add_argument("--semantic-cosine-prototype-blend", type=float)
    parser.add_argument("--semantic-cosine-prototype-view-power", type=float)
    parser.add_argument("--semantic-cosine-prototype-min-views", type=int)
    parser.add_argument("--semantic-evidence-top-k", type=int)
    parser.add_argument("--semantic-secondary-evidence-scale", type=float)
    parser.add_argument("--surface-sample-spacing-m", type=float)
    parser.add_argument("--surface-extent-sigma", type=float)
    parser.add_argument("--surface-max-samples-per-mode", type=int)
    parser.add_argument(
        "--mode-activation-use-baseline", action="store_true", default=None
    )
    parser.add_argument("--mode-activation-baseline-m", type=float)
    parser.add_argument("--gmmap-frame-max-scale", type=float)
    parser.add_argument("--gmmap-fusion-max-scale", type=float)
    return parser.parse_args()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_fingerprint(directory: Path):
    directory = Path(directory)
    paths = sorted(path for path in directory.glob("*.npz") if path.is_file())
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


def percentile(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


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


class GpuMonitor:
    """In-process NVML sampler that also sees native C++ CUDA allocations."""

    def __init__(self, physical_id: int, period_s: float = 0.25) -> None:
        self.physical_id = physical_id
        self.period_s = period_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(physical_id)
            self._initialization_error = None
        except Exception as error:
            self._pynvml = None
            self._handle = None
            self._initialization_error = repr(error)

    def _loop(self):
        while not self._stop.is_set():
            if self._pynvml is None:
                self.samples.append({"query_error": self._initialization_error})
            else:
                try:
                    memory = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                    utilization = self._pynvml.nvmlDeviceGetUtilizationRates(
                        self._handle
                    )
                    self.samples.append(
                        {
                            "memory_used_mib": int(memory.used // (1024 * 1024)),
                            "utilization_percent": int(utilization.gpu),
                        }
                    )
                except Exception as error:
                    self.samples.append({"query_error": repr(error)})
            self._stop.wait(self.period_s)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=max(1.0, 4.0 * self.period_s))
        if self._pynvml is not None:
            self._pynvml.nvmlShutdown()
        valid = [sample for sample in self.samples if "query_error" not in sample]
        if not valid:
            return {"samples": len(self.samples), "query_error": "no valid samples"}
        memory = [sample["memory_used_mib"] for sample in valid]
        utilization = [sample["utilization_percent"] for sample in valid]
        return {
            "samples": len(valid),
            "period_s": self.period_s,
            "memory_used_mib_min": min(memory),
            "memory_used_mib_max": max(memory),
            "memory_used_mib_delta": max(memory) - min(memory),
            "utilization_percent_max": max(utilization),
        }


def write_failure(output: Path, failures, stage: str, error: Exception, frame_id=None):
    failures.append(
        {"stage": stage, "frame_id": frame_id, "error": repr(error)}
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "failures.json").write_text(
        json.dumps(failures, indent=2, sort_keys=True), encoding="utf-8"
    )


def main():
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    np.random.seed(args.seed)
    gpu_at_start = gpu_snapshot(args.gpu)
    gpu_monitor = GpuMonitor(args.gpu)
    gpu_monitor.start()
    # CUDA's default FASTEST_FIRST order differs from nvidia-smi on this
    # mixed Ada/Blackwell host.  Pin PCI ordering before torch is imported so
    # --gpu always means the physical nvidia-smi index recorded in manifests.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    native_build = "build-cuda" if args.gmmap_cuda else "build-cpu"
    sys.path.insert(
        0, str(PROJECT_ROOT / "third_party" / "GMMap" / native_build / "python")
    )

    from gmmapro.backends.gmmap_instance import (
        load_native_module,
        native_config_from_camera,
    )
    from gmmapro.outdoor import (
        GaussianSemanticConfig,
        GaussianSemanticMap,
        SemanticPrediction,
        SparseVoxelSemanticMap,
        TartanGroundDataset,
        TartanGroundDatasetConfig,
        align_prediction_knn,
        semantic_metrics,
    )
    from gmmapro.outdoor.segmentation import (
        CachedSemanticProvider,
        GroundTruthOracleProvider,
        NARadioSemanticProvider,
    )

    with args.config.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    frame_config = dict(config["frames"])
    if args.end is not None:
        frame_config["end"] = args.end
    source_name = args.semantic_source or config["input"]["semantic_source"]
    semantic_evidence_top_k = int(
        args.semantic_evidence_top_k
        if args.semantic_evidence_top_k is not None
        else config["input"].get("semantic_evidence_top_k", 1)
    )
    if semantic_evidence_top_k <= 0:
        raise ValueError("semantic evidence top-k must be positive")
    output = args.runs_root / args.scene / f"seed-{args.seed}"
    prediction_cache = output / "frozen_predictions"
    prediction_cache.mkdir(parents=True, exist_ok=True)
    failures = []
    dataset = TartanGroundDataset(TartanGroundDatasetConfig(
        root=args.dataset_root,
        scene=args.scene,
        sequence=args.sequence,
        start=int(frame_config["start"]),
        end=int(frame_config["end"]),
        step=int(frame_config["step"]),
        max_depth_m=float(config["input"]["max_depth_m"]),
        cleaned_labels=args.clean_labels,
        output_resolution=tuple(config["input"]["resolution"]),
    ))
    try:
        if source_name == "gt_oracle":
            provider = GroundTruthOracleProvider()
        elif source_name == "cached":
            if args.prediction_cache is None:
                raise ValueError("--prediction-cache is required for cached predictions")
            provider = CachedSemanticProvider(
                args.prediction_cache,
                semantic_evidence_top_k,
            )
        else:
            provider = NARadioSemanticProvider(
                dataset.class_names[1:],
                args.rayfronts_root,
                model_version=config["segmentation"]["model"],
                device="cuda",
                prompt_denoising_threshold=float(
                    config["segmentation"]["prompt_denoising_threshold"]
                ),
                prediction_threshold=float(
                    config["segmentation"]["prediction_threshold"]
                ),
            )
    except Exception as error:
        write_failure(output, failures, "semantic_provider_initialization", error)
        raise
    methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    unsupported = set(methods) - {"semantic_voxel", "gmmap"}
    if unsupported:
        raise ValueError(f"unsupported methods: {sorted(unsupported)}")
    maps = {}
    semantic_stride = int(config["input"]["semantic_stride"])
    if "semantic_voxel" in methods:
        maps["semantic_voxel"] = SparseVoxelSemanticMap(
            float(config["evaluation"]["voxel_m"]), semantic_stride
        )
    if "gmmap" in methods:
        gm = config["gmmap"]
        surface_sample_spacing_m = float(
            args.surface_sample_spacing_m
            if args.surface_sample_spacing_m is not None
            else gm["surface_sample_spacing_m"]
        )
        surface_extent_sigma = float(
            args.surface_extent_sigma
            if args.surface_extent_sigma is not None
            else gm["surface_extent_sigma"]
        )
        surface_max_samples_per_mode = int(
            args.surface_max_samples_per_mode
            if args.surface_max_samples_per_mode is not None
            else gm["surface_max_samples_per_mode"]
        )
        module = load_native_module()
        native_config = native_config_from_camera(
            height=int(config["input"]["resolution"][0]),
            width=int(config["input"]["resolution"][1]),
            intrinsics=dataset.intrinsics,
            max_depth_m=float(gm["max_depth_m"]),
            num_threads=args.num_threads,
            use_cuda=args.gmmap_cuda,
            hellinger_occupied_scale=float(gm["hellinger_occupied_scale"]),
            hellinger_free=float(gm["hellinger_free_squared"]),
            hellinger_oversized=float(gm["hellinger_oversized_squared"]),
            min_gaussian_length=float(gm["min_gaussian_length_m"]),
            frame_max_scale=float(
                args.gmmap_frame_max_scale
                if args.gmmap_frame_max_scale is not None
                else gm["frame_max_scale"]
            ),
            fusion_max_scale=float(
                args.gmmap_fusion_max_scale
                if args.gmmap_fusion_max_scale is not None
                else gm["fusion_max_scale"]
            ),
            minimum_pixels=int(gm["minimum_pixels"]),
            minimum_lines=int(gm["minimum_lines"]),
            adaptive_threshold_scale=float(gm["adaptive_threshold_scale"]),
            noise_threshold=float(gm["noise_threshold_m"]),
            native_module=module,
        )
        maps["gmmap"] = GaussianSemanticMap(
            module.InstanceMap(native_config),
            GaussianSemanticConfig(
                semantic_stride=semantic_stride,
                candidate_components=int(gm["candidate_components"]),
                support_sigma=float(gm["support_sigma"]),
                top_k_classes=int(gm["top_k_classes"]),
                semantic_frame_evidence_power=float(
                    args.semantic_frame_evidence_power
                    if args.semantic_frame_evidence_power is not None
                    else gm.get("semantic_frame_evidence_power", 1.0)
                ),
                semantic_component_competition_power=float(
                    args.semantic_component_competition_power
                    if args.semantic_component_competition_power is not None
                    else gm.get("semantic_component_competition_power", 0.0)
                ),
                semantic_component_competition_scope=str(
                    args.semantic_component_competition_scope
                    if args.semantic_component_competition_scope is not None
                    else gm.get("semantic_component_competition_scope", "all")
                ),
                semantic_assignment_components=int(
                    args.semantic_assignment_components
                    if args.semantic_assignment_components is not None
                    else gm.get("semantic_assignment_components", 1)
                ),
                semantic_assignment_temperature=float(
                    args.semantic_assignment_temperature
                    if args.semantic_assignment_temperature is not None
                    else gm.get("semantic_assignment_temperature", 1.0)
                ),
                semantic_assignment_min_responsibility=float(
                    args.semantic_assignment_min_responsibility
                    if args.semantic_assignment_min_responsibility is not None
                    else gm.get("semantic_assignment_min_responsibility", 0.05)
                ),
                semantic_cosine_prototype_blend=float(
                    args.semantic_cosine_prototype_blend
                    if args.semantic_cosine_prototype_blend is not None
                    else gm.get("semantic_cosine_prototype_blend", 0.0)
                ),
                semantic_cosine_prototype_view_power=float(
                    args.semantic_cosine_prototype_view_power
                    if args.semantic_cosine_prototype_view_power is not None
                    else gm.get("semantic_cosine_prototype_view_power", 0.0)
                ),
                semantic_cosine_prototype_min_views=int(
                    args.semantic_cosine_prototype_min_views
                    if args.semantic_cosine_prototype_min_views is not None
                    else gm.get("semantic_cosine_prototype_min_views", 2)
                ),
                semantic_view_consensus_power=float(
                    gm.get("semantic_view_consensus_power", 0.0)
                ),
                semantic_secondary_evidence_scale=float(
                    args.semantic_secondary_evidence_scale
                    if args.semantic_secondary_evidence_scale is not None
                    else gm.get("semantic_secondary_evidence_scale", 1.0)
                ),
                semantic_mode_min_relative_evidence=float(
                    args.semantic_mode_min_relative_evidence
                    if args.semantic_mode_min_relative_evidence is not None
                    else gm["semantic_mode_min_relative_evidence"]
                ),
                surface_sample_spacing_m=surface_sample_spacing_m,
                surface_extent_sigma=surface_extent_sigma,
                surface_max_samples_per_mode=surface_max_samples_per_mode,
                surface_decode_strategy=str(
                    gm.get("surface_decode_strategy", "class_modes")
                ),
                surface_protocol_projection=str(
                    gm.get("surface_protocol_projection", "raw_samples")
                ),
                surface_orientation_source=str(
                    gm.get("surface_orientation_source", "parent_tangent")
                ),
                native_partition_export_local_modes=bool(
                    gm.get("native_partition_export_local_modes", False)
                ),
                native_partition_compete_with_parent=bool(
                    gm.get("native_partition_compete_with_parent", False)
                ),
                native_partition_override_margin=float(
                    gm.get("native_partition_override_margin", 0.0)
                ),
                adaptive_spatial_modes=bool(
                    gm.get("adaptive_spatial_modes", False)
                ),
                mode_batch_cell_m=float(gm.get("mode_batch_cell_m", 0.5)),
                mode_frame_evidence_power=float(
                    gm.get("mode_frame_evidence_power", 1.0)
                ),
                mode_prior_observation_power=float(
                    gm.get("mode_prior_observation_power", 1.0)
                ),
                mode_secondary_update_scale=float(
                    gm.get("mode_secondary_update_scale", 0.0)
                ),
                mode_match_sigma=float(gm.get("mode_match_sigma", 2.5)),
                mode_match_max_distance_m=float(
                    gm.get("mode_match_max_distance_m", 1.25)
                ),
                mode_covariance_floor_m=float(
                    gm.get("mode_covariance_floor_m", 0.20)
                ),
                mode_support_sigma=float(gm.get("mode_support_sigma", 2.5)),
                mode_min_likelihood=float(
                    gm.get("mode_min_likelihood", 1.0e-4)
                ),
                mode_prior_power=float(gm.get("mode_prior_power", 0.25)),
                mode_activation_observations=int(
                    gm.get("mode_activation_observations", 2)
                ),
                mode_activation_view_bins=int(
                    gm.get("mode_activation_view_bins", 2)
                ),
                mode_activation_use_baseline=bool(
                    args.mode_activation_use_baseline
                    if args.mode_activation_use_baseline is not None
                    else gm.get("mode_activation_use_baseline", False)
                ),
                mode_activation_baseline_m=float(
                    args.mode_activation_baseline_m
                    if args.mode_activation_baseline_m is not None
                    else gm.get("mode_activation_baseline_m", 0.75)
                ),
                mode_azimuth_bins=int(gm.get("mode_azimuth_bins", 16)),
                mode_index_cell_m=float(gm.get("mode_index_cell_m", 1.25)),
                mode_min_per_component_class=int(
                    gm.get("mode_min_per_component_class", 16)
                ),
                mode_max_per_component_class=int(
                    gm.get("mode_max_per_component_class", 16)
                ),
                mode_budget_area_m2=float(
                    gm.get("mode_budget_area_m2", 1.0)
                ),
                mode_merge_max_distance_m=float(
                    gm.get("mode_merge_max_distance_m", 1.25)
                ),
                mode_merge_max_hellinger=float(
                    gm.get("mode_merge_max_hellinger", 0.65)
                ),
                mode_surface_min_parent_evidence=float(
                    gm.get("mode_surface_min_parent_evidence", 0.02)
                ),
                mode_surface_parent_prior_power=float(
                    gm.get("mode_surface_parent_prior_power", 0.10)
                ),
                mode_surface_min_observations=int(
                    gm.get("mode_surface_min_observations", 2)
                ),
                mode_surface_minority_min_observations=int(
                    gm.get("mode_surface_minority_min_observations", 4)
                ),
                mode_surface_adaptive_minority=bool(
                    gm.get("mode_surface_adaptive_minority", False)
                ),
                mode_surface_minority_min_mean_weight=float(
                    gm.get("mode_surface_minority_min_mean_weight", 5.0)
                ),
                mode_surface_minority_max_area_m2=float(
                    gm.get("mode_surface_minority_max_area_m2", 0.50)
                ),
                mode_conflict_consensus_enabled=bool(
                    gm.get("mode_conflict_consensus_enabled", False)
                ),
                mode_conflict_consensus_radius_m=float(
                    gm.get("mode_conflict_consensus_radius_m", 0.50)
                ),
                mode_conflict_consensus_hellinger_max=float(
                    gm.get("mode_conflict_consensus_hellinger_max", 0.25)
                ),
                mode_conflict_consensus_min_ratio=float(
                    gm.get("mode_conflict_consensus_min_ratio", 2.0)
                ),
                mode_conflict_consensus_min_view_bins=int(
                    gm.get("mode_conflict_consensus_min_view_bins", 2)
                ),
                mode_tentative_max_age_frames=int(
                    gm.get("mode_tentative_max_age_frames", 10)
                ),
                mode_retain_rolled_back=bool(
                    gm.get("mode_retain_rolled_back", True)
                ),
                semantic_graph_refinement=bool(
                    gm.get("semantic_graph_refinement", False)
                ),
                semantic_global_balance_power=float(
                    gm.get("semantic_global_balance_power", 0.0)
                ),
                semantic_global_balance_max_gain=float(
                    gm.get("semantic_global_balance_max_gain", 4.0)
                ),
                graph_neighbors=int(gm.get("graph_neighbors", 8)),
                graph_iterations=int(gm.get("graph_iterations", 2)),
                graph_alpha=float(gm.get("graph_alpha", 0.35)),
                graph_normal_cosine=float(
                    gm.get("graph_normal_cosine", 0.80)
                ),
                graph_support_scale=float(gm.get("graph_support_scale", 1.25)),
                graph_max_plane_gap_m=float(
                    gm.get("graph_max_plane_gap_m", 0.35)
                ),
                graph_confidence_power=float(
                    gm.get("graph_confidence_power", 1.0)
                ),
                semantic_region_prototypes=bool(
                    gm.get("semantic_region_prototypes", False)
                ),
                region_secondary_evidence_modes=bool(
                    gm.get("region_secondary_evidence_modes", False)
                ),
                region_secondary_evidence_scale=float(
                    gm.get("region_secondary_evidence_scale", 0.20)
                ),
                region_retain_pruned_modes=bool(
                    gm.get("region_retain_pruned_modes", True)
                ),
                region_neighbor_radius_m=float(
                    gm.get("region_neighbor_radius_m", 1.50)
                ),
                region_max_neighbors=int(
                    gm.get("region_max_neighbors", 16)
                ),
                region_normal_cosine=float(
                    gm.get("region_normal_cosine", 0.80)
                ),
                region_max_plane_gap_m=float(
                    gm.get("region_max_plane_gap_m", 0.35)
                ),
                region_min_modes=int(gm.get("region_min_modes", 2)),
                region_min_components=int(
                    gm.get("region_min_components", 2)
                ),
                region_min_total_observations=int(
                    gm.get("region_min_total_observations", 16)
                ),
                region_min_view_bins=int(
                    gm.get("region_min_view_bins", 2)
                ),
                region_seed_max_per_component_class=int(
                    gm.get("region_seed_max_per_component_class", 64)
                ),
                region_surface_local_override=bool(
                    gm.get("region_surface_local_override", False)
                ),
                region_surface_override_margin=float(
                    gm.get("region_surface_override_margin", 0.10)
                ),
            ),
        )

    gt_map = SparseVoxelSemanticMap(float(config["evaluation"]["voxel_m"]), 1)
    timings = {name: [] for name in maps}
    segmentation_timings = []
    frame_ids = []
    for frame in dataset:
        frame_ids.append(frame.frame_id)
        try:
            started = time.perf_counter()
            prediction = provider.predict(frame)
            segmentation_timings.append(time.perf_counter() - started)
            np.savez_compressed(
                prediction_cache / f"{frame.frame_id:06d}.npz",
                labels=prediction.labels,
                confidence=prediction.confidence,
            )
            gt_labels = np.asarray(frame.ground_truth_labels, np.uint16)
            gt_map.integrate(
                frame,
                SemanticPrediction(gt_labels, (gt_labels > 0).astype(np.float32)),
            )
            for name, mapper in maps.items():
                started = time.perf_counter()
                mapper.integrate(frame, prediction)
                timings[name].append(time.perf_counter() - started)
        except Exception as error:
            write_failure(output, failures, "frame_processing", error, frame.frame_id)
            raise

    gt_xyz, gt_labels = gt_map.surface()
    raw_predictions = output / "raw_predictions"
    raw_predictions.mkdir(parents=True, exist_ok=True)
    scene_metrics = {}
    for name, mapper in maps.items():
        grid_prediction, grid_confidence = mapper.predict(gt_xyz)
        if name == "gmmap":
            visualization_xyz, visualization_labels, visualization_confidence = (
                mapper.surface()
            )
            prediction_xyz, surface_labels, surface_confidence = (
                mapper.protocol_surface(float(config["evaluation"]["voxel_m"]))
            )
        else:
            prediction_xyz, surface_labels = mapper.surface()
            surface_confidence = np.ones(len(surface_labels), np.float32)
        prediction = align_prediction_knn(
            gt_xyz,
            prediction_xyz,
            surface_labels,
            int(config["evaluation"]["knn_k"]),
        )
        np.savez_compressed(
            raw_predictions / f"{name}.npz",
            xyz=gt_xyz,
            labels=prediction,
            prediction_surface_xyz=prediction_xyz,
            prediction_surface_labels=surface_labels,
            prediction_surface_confidence=surface_confidence,
            **(
                {
                    "visualization_surface_xyz": visualization_xyz,
                    "visualization_surface_labels": visualization_labels,
                    "visualization_surface_confidence": visualization_confidence,
                }
                if name == "gmmap"
                else {}
            ),
            grid_decode_labels=grid_prediction,
            grid_decode_confidence=grid_confidence,
            ground_truth=gt_labels,
        )
        metrics = semantic_metrics(gt_labels, prediction, len(dataset.class_names))
        metrics["grid_decode_diagnostic"] = semantic_metrics(
            gt_labels, grid_prediction, len(dataset.class_names)
        )
        method_timing = timings[name]
        metrics["timing_s"] = {
            "mean": float(np.mean(method_timing)),
            "p50": percentile(method_timing, 50),
            "p95": percentile(method_timing, 95),
        }
        combined = [
            segmentation + backend
            for segmentation, backend in zip(segmentation_timings, method_timing)
        ]
        metrics["end_to_end_timing_s"] = {
            "definition": "semantic frontend plus this backend; controls are executed sequentially",
            "mean": float(np.mean(combined)),
            "p50": percentile(combined, 50),
            "p95": percentile(combined, 95),
            "fps_from_mean": 1.0 / max(float(np.mean(combined)), 1.0e-12),
        }
        metrics["instance_metrics"] = None
        metrics["instance_metrics_reason"] = config["input"]["instance_metrics"]
        if name == "gmmap":
            metrics["statistics"] = mapper.statistics()
            metrics["memory_bytes"] = mapper.memory_bytes()
            metrics["serialized_bytes"] = mapper.save(output / "maps" / name)
            np.savez_compressed(
                raw_predictions / "gmmap_ellipsoids.npz", **mapper.ellipsoids()
            )
        else:
            xyz, labels = mapper.surface()
            map_path = output / "maps" / name
            map_path.mkdir(parents=True, exist_ok=True)
            artifact = map_path / "semantic_voxels.npz"
            np.savez_compressed(artifact, xyz=xyz, labels=labels)
            metrics["statistics"] = {"semantic_voxels": len(xyz)}
            metrics["memory_bytes"] = {"total_accounted": mapper.memory_bytes()}
            metrics["serialized_bytes"] = {"total_serialized": artifact.stat().st_size}
        scene_metrics[name] = metrics

    resolved = dict(config)
    resolved["resolved"] = {
        "scene": args.scene,
        "sequence": args.sequence,
        "frames": frame_ids,
        "gpu_physical_id": args.gpu,
        "gmmap_cuda": args.gmmap_cuda,
        "gmmap_frame_max_scale": float(
            args.gmmap_frame_max_scale
            if args.gmmap_frame_max_scale is not None
            else config["gmmap"]["frame_max_scale"]
        ),
        "gmmap_fusion_max_scale": float(
            args.gmmap_fusion_max_scale
            if args.gmmap_fusion_max_scale is not None
            else config["gmmap"]["fusion_max_scale"]
        ),
        "semantic_source": source_name,
        "semantic_evidence_top_k": int(
            semantic_evidence_top_k
        ),
        "methods": methods,
        "semantic_mode_min_relative_evidence": (
            args.semantic_mode_min_relative_evidence
            if args.semantic_mode_min_relative_evidence is not None
            else config["gmmap"]["semantic_mode_min_relative_evidence"]
        ),
        "semantic_frame_evidence_power": float(
            args.semantic_frame_evidence_power
            if args.semantic_frame_evidence_power is not None
            else config["gmmap"].get("semantic_frame_evidence_power", 1.0)
        ),
        "semantic_component_competition_power": float(
            args.semantic_component_competition_power
            if args.semantic_component_competition_power is not None
            else config["gmmap"].get(
                "semantic_component_competition_power", 0.0
            )
        ),
        "semantic_component_competition_scope": str(
            args.semantic_component_competition_scope
            if args.semantic_component_competition_scope is not None
            else config["gmmap"].get(
                "semantic_component_competition_scope", "all"
            )
        ),
        "semantic_cosine_prototype_blend": float(
            args.semantic_cosine_prototype_blend
            if args.semantic_cosine_prototype_blend is not None
            else config["gmmap"].get("semantic_cosine_prototype_blend", 0.0)
        ),
        "semantic_cosine_prototype_view_power": float(
            args.semantic_cosine_prototype_view_power
            if args.semantic_cosine_prototype_view_power is not None
            else config["gmmap"].get("semantic_cosine_prototype_view_power", 0.0)
        ),
        "semantic_cosine_prototype_min_views": int(
            args.semantic_cosine_prototype_min_views
            if args.semantic_cosine_prototype_min_views is not None
            else config["gmmap"].get("semantic_cosine_prototype_min_views", 2)
        ),
        "semantic_view_consensus_power": float(
            config["gmmap"].get("semantic_view_consensus_power", 0.0)
        ),
        "semantic_secondary_evidence_scale": float(
            args.semantic_secondary_evidence_scale
            if args.semantic_secondary_evidence_scale is not None
            else config["gmmap"].get("semantic_secondary_evidence_scale", 1.0)
        ),
        "semantic_assignment_components": int(
            args.semantic_assignment_components
            if args.semantic_assignment_components is not None
            else config["gmmap"].get("semantic_assignment_components", 1)
        ),
        "semantic_assignment_temperature": float(
            args.semantic_assignment_temperature
            if args.semantic_assignment_temperature is not None
            else config["gmmap"].get("semantic_assignment_temperature", 1.0)
        ),
        "semantic_assignment_min_responsibility": float(
            args.semantic_assignment_min_responsibility
            if args.semantic_assignment_min_responsibility is not None
            else config["gmmap"].get("semantic_assignment_min_responsibility", 0.05)
        ),
        "surface_sample_spacing_m": (
            args.surface_sample_spacing_m
            if args.surface_sample_spacing_m is not None
            else config["gmmap"]["surface_sample_spacing_m"]
        ),
        "surface_extent_sigma": (
            args.surface_extent_sigma
            if args.surface_extent_sigma is not None
            else config["gmmap"]["surface_extent_sigma"]
        ),
        "surface_max_samples_per_mode": (
            args.surface_max_samples_per_mode
            if args.surface_max_samples_per_mode is not None
            else config["gmmap"]["surface_max_samples_per_mode"]
        ),
        "surface_decode_strategy": config["gmmap"].get(
            "surface_decode_strategy", "class_modes"
        ),
        "native_partition_export_local_modes": bool(
            config["gmmap"].get("native_partition_export_local_modes", False)
        ),
        "native_partition_compete_with_parent": bool(
            config["gmmap"].get("native_partition_compete_with_parent", False)
        ),
        "native_partition_override_margin": float(
            config["gmmap"].get("native_partition_override_margin", 0.0)
        ),
        "surface_protocol_projection": config["gmmap"].get(
            "surface_protocol_projection", "raw_samples"
        ),
        "adaptive_spatial_modes": bool(
            config["gmmap"].get("adaptive_spatial_modes", False)
        ),
        "adaptive_spatial_mode_parameters": {
            key: config["gmmap"].get(key)
            for key in (
                "mode_batch_cell_m",
                "mode_frame_evidence_power",
                "mode_prior_observation_power",
                "mode_secondary_update_scale",
                "mode_match_sigma",
                "mode_match_max_distance_m",
                "mode_covariance_floor_m",
                "mode_support_sigma",
                "mode_min_likelihood",
                "mode_prior_power",
                "mode_activation_observations",
                "mode_activation_view_bins",
                "mode_activation_use_baseline",
                "mode_activation_baseline_m",
                "mode_azimuth_bins",
                "mode_index_cell_m",
                "mode_min_per_component_class",
                "mode_max_per_component_class",
                "mode_budget_area_m2",
                "mode_merge_max_distance_m",
                "mode_merge_max_hellinger",
                "mode_surface_min_parent_evidence",
                "mode_surface_parent_prior_power",
                "mode_surface_min_observations",
                "mode_surface_minority_min_observations",
                "mode_surface_adaptive_minority",
                "mode_surface_minority_min_mean_weight",
                "mode_surface_minority_max_area_m2",
                "mode_conflict_consensus_enabled",
                "mode_conflict_consensus_radius_m",
                "mode_conflict_consensus_hellinger_max",
                "mode_conflict_consensus_min_ratio",
                "mode_conflict_consensus_min_view_bins",
                "mode_tentative_max_age_frames",
                "mode_retain_rolled_back",
                "surface_orientation_source",
                "semantic_graph_refinement",
                "semantic_global_balance_power",
                "semantic_global_balance_max_gain",
                "graph_neighbors",
                "graph_iterations",
                "graph_alpha",
                "graph_normal_cosine",
                "graph_support_scale",
                "graph_max_plane_gap_m",
                "graph_confidence_power",
                "semantic_region_prototypes",
                "region_secondary_evidence_modes",
                "region_secondary_evidence_scale",
                "region_retain_pruned_modes",
                "region_neighbor_radius_m",
                "region_max_neighbors",
                "region_normal_cosine",
                "region_max_plane_gap_m",
                "region_min_modes",
                "region_min_components",
                "region_min_total_observations",
                "region_min_view_bins",
                "region_seed_max_per_component_class",
                "region_surface_local_override",
                "region_surface_override_margin",
            )
        },
    }
    resolved["resolved"]["adaptive_spatial_mode_parameters"][
        "mode_activation_use_baseline"
    ] = bool(
        args.mode_activation_use_baseline
        if args.mode_activation_use_baseline is not None
        else config["gmmap"].get("mode_activation_use_baseline", False)
    )
    resolved["resolved"]["adaptive_spatial_mode_parameters"][
        "mode_activation_baseline_m"
    ] = float(
        args.mode_activation_baseline_m
        if args.mode_activation_baseline_m is not None
        else config["gmmap"].get("mode_activation_baseline_m", 0.75)
    )
    import torch

    checkpoint = Path(config["segmentation"].get("checkpoint_path", ""))
    checkpoint_manifest = None
    if source_name == "naradio":
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"resolved NARADIO checkpoint is missing: {checkpoint}"
            )
        checkpoint_manifest = {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": sha256(checkpoint),
        }
    input_prediction_manifest = None
    if source_name == "cached":
        provider_manifest_path = args.prediction_cache / "manifest.json"
        if provider_manifest_path.is_file():
            input_prediction_manifest = json.loads(
                provider_manifest_path.read_text(encoding="utf-8")
            )
            cached_frames = input_prediction_manifest.get("selected_frames")
            if cached_frames is not None and list(cached_frames) != frame_ids:
                raise ValueError(
                    "cached prediction manifest frames differ from the run"
                )
            cached_classes = input_prediction_manifest.get("class_names")
            if cached_classes is not None and list(cached_classes) != list(
                dataset.class_names
            ):
                raise ValueError(
                    "cached prediction manifest classes differ from the dataset"
                )
            cached_top_k = input_prediction_manifest.get(
                "semantic_evidence_top_k"
            )
            if cached_top_k is not None and int(cached_top_k) < semantic_evidence_top_k:
                raise ValueError(
                    "cached prediction manifest has insufficient top-k evidence"
                )
    gpu_monitor_summary = gpu_monitor.stop()
    manifest = {
        "schema_version": 1,
        "integration_commit": revision(PROJECT_ROOT),
        "gmmap_commit": revision(PROJECT_ROOT / "third_party" / "GMMap"),
        "ovi_commit": revision(PROJECT_ROOT / "third_party" / "OVI-MAP"),
        "rayfronts_commit": revision(args.rayfronts_root),
        "tartanairpy_commit": revision(Path("/data/external/tartanairpy")),
        "semantic_label_mapping": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for name, path in sorted(dataset.label_mapping_paths.items())
        },
        "clean_label_sha256": sha256(args.clean_labels),
        "dataset_root": str(args.dataset_root),
        "selected_frames": frame_ids,
        "prediction_cache": str(prediction_cache),
        "prediction_cache_fingerprint": directory_fingerprint(prediction_cache),
        "input_prediction_cache": (
            {
                "path": str(args.prediction_cache),
                "fingerprint": directory_fingerprint(args.prediction_cache),
                "provider_manifest": input_prediction_manifest,
            }
            if source_name == "cached"
            else None
        ),
        "semantic_checkpoint": checkpoint_manifest,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "gpu_at_start": gpu_at_start,
        "gpu_at_end": gpu_snapshot(args.gpu),
        "gpu_monitor": gpu_monitor_summary,
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * 1024,
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        ),
        "peak_cuda_reserved_bytes": (
            int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
        ),
        "failures": failures,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    summary = {
        "scene": args.scene,
        "seed": args.seed,
        "frames": len(frame_ids),
        "semantic_source": source_name,
        "segmentation_timing_s": {
            "mean": float(np.mean(segmentation_timings)),
            "p50": percentile(segmentation_timings, 50),
            "p95": percentile(segmentation_timings, 95),
        },
        "methods": scene_metrics,
        "failures": failures,
    }
    (output / "scene_metrics.json").write_text(
        json.dumps(json_ready(summary), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(summary), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
