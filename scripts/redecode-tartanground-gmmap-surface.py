#!/usr/bin/env python3
"""Replay only the deterministic GMMap semantic surface decoder.

The script consumes a completed benchmark's serialized low-dimensional map and
stable-ID ellipsoid export.  It never re-runs RGB-D integration, the semantic
frontend, or native Gaussian fusion, so surface ablations share an identical
online map state.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor import (
    GaussianSemanticConfig,
    GaussianSemanticMap,
    align_prediction_knn,
    semantic_metrics,
)
from gmmapro.outdoor.semantic_map import _LocalSemanticMode, _SemanticRegionSeed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--surface-decode-strategy",
        choices=("class_modes", "native_partition"),
    )
    parser.add_argument(
        "--native-partition-export-local-modes",
        action="store_true",
        help="Replay the KITTI-style native partition plus eligible local support.",
    )
    parser.add_argument(
        "--native-partition-compete-with-parent",
        action="store_true",
        help="Require a local mode to beat the native parent-class posterior.",
    )
    parser.add_argument("--native-partition-override-margin", type=float)
    parser.add_argument("--semantic-view-consensus-power", type=float)
    parser.add_argument("--mode-conflict-consensus", action="store_true")
    parser.add_argument("--mode-conflict-consensus-radius-m", type=float)
    parser.add_argument("--mode-conflict-consensus-hellinger-max", type=float)
    parser.add_argument("--mode-conflict-consensus-min-ratio", type=float)
    parser.add_argument("--mode-conflict-consensus-min-view-bins", type=int)
    parser.add_argument("--mode-surface-min-parent-evidence", type=float)
    parser.add_argument("--mode-surface-parent-prior-power", type=float)
    parser.add_argument("--mode-surface-min-observations", type=int)
    parser.add_argument("--mode-surface-minority-min-observations", type=int)
    parser.add_argument("--mode-surface-adaptive-minority", action="store_true")
    parser.add_argument("--mode-surface-minority-min-mean-weight", type=float)
    parser.add_argument("--mode-surface-minority-max-area-m2", type=float)
    parser.add_argument("--surface-max-samples-per-mode", type=int)
    parser.add_argument("--surface-extent-sigma", type=float)
    parser.add_argument("--surface-sample-spacing-m", type=float)
    parser.add_argument(
        "--surface-protocol-projection",
        choices=("raw_samples", "hierarchical_density"),
    )
    parser.add_argument(
        "--surface-orientation-source",
        choices=("parent_tangent", "local_mode", "semantic_mode"),
    )
    parser.add_argument(
        "--disable-semantic-graph-refinement",
        action="store_true",
        help="Surface-only ablation; leaves the frozen online evidence unchanged.",
    )
    parser.add_argument("--graph-alpha", type=float)
    parser.add_argument("--semantic-global-balance-power", type=float)
    parser.add_argument("--semantic-global-balance-max-gain", type=float)
    parser.add_argument(
        "--region-surface-local-override",
        action="store_true",
        help="Relabel only coarse parent samples within committed seed support.",
    )
    parser.add_argument("--region-surface-override-margin", type=float)
    parser.add_argument("--protocol-voxel-m", type=float, default=1.0)
    parser.add_argument("--official-gt-cache", type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def covariance_from_upper(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float64).reshape(-1, 6)
    covariance = np.empty((len(values), 3, 3), np.float64)
    covariance[:, 0, 0] = values[:, 0]
    covariance[:, 0, 1] = covariance[:, 1, 0] = values[:, 1]
    covariance[:, 0, 2] = covariance[:, 2, 0] = values[:, 2]
    covariance[:, 1, 1] = values[:, 3]
    covariance[:, 1, 2] = covariance[:, 2, 1] = values[:, 4]
    covariance[:, 2, 2] = values[:, 5]
    return covariance


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


class FrozenNativeMap:
    def __init__(self, components):
        self.components = tuple(components)

    def query_components(self, lower, upper, occupied):
        return [
            component
            for component in self.components
            if bool(occupied) != bool(component["is_free"])
        ]

    def component_statistics(self):
        return {
            "occupied_components": sum(
                not component["is_free"] for component in self.components
            ),
            "free_components": sum(
                component["is_free"] for component in self.components
            ),
        }


def main() -> None:
    args = parse_args()
    run = args.input_run
    resolved_path = run / "resolved_config.json"
    ellipsoid_path = run / "raw_predictions" / "gmmap_ellipsoids.npz"
    raw_path = run / "raw_predictions" / "gmmap.npz"
    table_path = run / "maps" / "gmmap" / "semantic_table.npz"
    prototype_path = run / "maps" / "gmmap" / "semantic_cosine_prototypes.npz"
    mode_path = run / "maps" / "gmmap" / "semantic_local_modes.npz"
    required = (resolved_path, ellipsoid_path, raw_path, table_path, mode_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"surface replay artifacts are missing: {missing}")

    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    gm = dict(resolved["gmmap"])
    overrides = {
        "surface_decode_strategy": args.surface_decode_strategy,
        "native_partition_export_local_modes": (
            True if args.native_partition_export_local_modes else None
        ),
        "native_partition_compete_with_parent": (
            True if args.native_partition_compete_with_parent else None
        ),
        "native_partition_override_margin": (
            args.native_partition_override_margin
        ),
        "semantic_view_consensus_power": args.semantic_view_consensus_power,
        "mode_conflict_consensus_enabled": (
            True if args.mode_conflict_consensus else None
        ),
        "mode_conflict_consensus_radius_m": args.mode_conflict_consensus_radius_m,
        "mode_conflict_consensus_hellinger_max": (
            args.mode_conflict_consensus_hellinger_max
        ),
        "mode_conflict_consensus_min_ratio": args.mode_conflict_consensus_min_ratio,
        "mode_conflict_consensus_min_view_bins": (
            args.mode_conflict_consensus_min_view_bins
        ),
        "mode_surface_min_parent_evidence": args.mode_surface_min_parent_evidence,
        "mode_surface_parent_prior_power": args.mode_surface_parent_prior_power,
        "mode_surface_min_observations": args.mode_surface_min_observations,
        "mode_surface_minority_min_observations": (
            args.mode_surface_minority_min_observations
        ),
        "mode_surface_adaptive_minority": (
            True if args.mode_surface_adaptive_minority else None
        ),
        "mode_surface_minority_min_mean_weight": (
            args.mode_surface_minority_min_mean_weight
        ),
        "mode_surface_minority_max_area_m2": (
            args.mode_surface_minority_max_area_m2
        ),
        "surface_max_samples_per_mode": args.surface_max_samples_per_mode,
        "surface_extent_sigma": args.surface_extent_sigma,
        "surface_sample_spacing_m": args.surface_sample_spacing_m,
        "surface_protocol_projection": args.surface_protocol_projection,
        "surface_orientation_source": args.surface_orientation_source,
        "semantic_graph_refinement": (
            False if args.disable_semantic_graph_refinement else None
        ),
        "graph_alpha": args.graph_alpha,
        "semantic_global_balance_power": args.semantic_global_balance_power,
        "semantic_global_balance_max_gain": args.semantic_global_balance_max_gain,
        "region_surface_local_override": (
            True if args.region_surface_local_override else None
        ),
        "region_surface_override_margin": args.region_surface_override_margin,
    }
    gm.update({key: value for key, value in overrides.items() if value is not None})
    valid_fields = {field.name for field in fields(GaussianSemanticConfig)}
    config = GaussianSemanticConfig(
        **{key: value for key, value in gm.items() if key in valid_fields}
    )

    ellipsoids = np.load(ellipsoid_path)
    if "component_ids" not in ellipsoids.files:
        raise ValueError("ellipsoid export predates stable component IDs")
    components = [
        {
            "component_id": int(component_id),
            "mean": mean,
            "covariance": covariance,
            "is_free": bool(is_free),
        }
        for component_id, mean, covariance, is_free in zip(
            ellipsoids["component_ids"],
            ellipsoids["means"],
            ellipsoids["covariances"],
            ellipsoids["is_free"],
        )
    ]
    mapper = GaussianSemanticMap(FrozenNativeMap(components), config)
    occupied_means = np.asarray(
        [component["mean"] for component in components if not component["is_free"]]
    )
    mapper._map_min = occupied_means.min(axis=0)
    mapper._map_max = occupied_means.max(axis=0)

    table = np.load(table_path)
    table_covariance = covariance_from_upper(
        table["spatial_mode_covariance_upper"]
    )
    for component_id, class_id, weight, mean, covariance in zip(
        table["component_ids"],
        table["class_ids"],
        table["weights"],
        table["spatial_mode_means"],
        table_covariance,
    ):
        component_id = int(component_id)
        class_id = int(class_id)
        weight = float(weight)
        mean = np.asarray(mean, np.float64)
        mapper._evidence.setdefault(component_id, {})[class_id] = weight
        mapper._semantic_sums.setdefault(component_id, {})[class_id] = mean * weight
        mapper._semantic_outer_sums.setdefault(component_id, {})[class_id] = (
            covariance + np.outer(mean, mean)
        ) * weight

    if prototype_path.is_file():
        prototype = np.load(prototype_path)
        for component_id, class_id, score, weight, views in zip(
            prototype["component_ids"],
            prototype["class_ids"],
            prototype["scores"],
            prototype["cumulative_weights"],
            prototype["independent_views"],
        ):
            component_id = int(component_id)
            mapper._cosine_prototypes.setdefault(component_id, {})[
                int(class_id)
            ] = float(score)
            mapper._cosine_prototype_weights[component_id] = float(weight)
            mapper._cosine_prototype_views[component_id] = int(views)

    mode_archive = np.load(mode_path)
    modes = {name: mode_archive[name] for name in mode_archive.files}
    mode_covariance = covariance_from_upper(
        modes["spatial_mode_covariance_upper"]
    )
    state_names = ("tentative", "active", "rolled_back")
    for index in range(len(modes["mode_ids"])):
        weight = float(modes["weights"][index])
        mean = np.asarray(modes["spatial_mode_means"][index], np.float64)
        covariance = mode_covariance[index]
        mode = _LocalSemanticMode(
            mode_id=int(modes["mode_ids"][index]),
            parent_component_id=int(modes["parent_component_ids"][index]),
            class_id=int(modes["class_ids"][index]),
            weight=weight,
            coordinate_sum=mean * weight,
            outer_sum=(covariance + np.outer(mean, mean)) * weight,
            observations=int(modes["observations"][index]),
            last_frame_id=int(modes["last_update_steps"][index]),
            last_update_step=int(modes["last_update_steps"][index]),
            view_mask=int(modes["view_masks"][index]),
            camera_min=np.asarray(modes["camera_min"][index], np.float64),
            camera_max=np.asarray(modes["camera_max"][index], np.float64),
            state=state_names[int(modes["states"][index])],
            revision=int(modes["revisions"][index]),
            rollback_reason=str(modes["rollback_reasons"][index]),
        )
        mapper._local_modes[mode.mode_id] = mode
        if mode.state != "rolled_back":
            mapper._parent_mode_ids.setdefault(mode.parent_component_id, set()).add(
                mode.mode_id
            )

    seed_path = run / "maps" / "gmmap" / "semantic_region_seeds.npz"
    seed_replay_counts = {"serialized": 0, "eligible_loaded": 0}
    if seed_path.is_file():
        seed_archive = np.load(seed_path)
        seeds = {name: seed_archive[name] for name in seed_archive.files}
        seed_covariance = covariance_from_upper(
            seeds["spatial_mode_covariance_upper"]
        )
        view_bytes = np.ascontiguousarray(seeds["view_masks"]).view(np.uint8)
        view_counts = np.unpackbits(
            view_bytes.reshape(-1, np.dtype(np.uint64).itemsize), axis=1
        ).sum(axis=1)
        eligible = (
            np.asarray(seeds["observations"])
            >= config.mode_surface_minority_min_observations
        ) & (view_counts >= config.region_min_view_bins)
        eligible_indices = np.flatnonzero(eligible)
        seed_replay_counts = {
            "serialized": int(len(seeds["seed_ids"])),
            "eligible_loaded": int(len(eligible_indices)),
        }
        for index in eligible_indices:
            weight = float(seeds["weights"][index])
            mean = np.asarray(
                seeds["spatial_mode_means"][index], np.float64
            )
            covariance = seed_covariance[index]
            seed = _SemanticRegionSeed(
                seed_id=int(seeds["seed_ids"][index]),
                parent_component_id=int(
                    seeds["parent_component_ids"][index]
                ),
                class_id=int(seeds["class_ids"][index]),
                weight=weight,
                coordinate_sum=mean * weight,
                outer_sum=(covariance + np.outer(mean, mean)) * weight,
                observations=int(seeds["observations"][index]),
                last_frame_id=int(seeds["last_frame_ids"][index]),
                view_mask=int(seeds["view_masks"][index]),
                camera_min=np.asarray(
                    seeds["camera_min"][index], np.float64
                ),
                camera_max=np.asarray(
                    seeds["camera_max"][index], np.float64
                ),
                revision=int(seeds["revisions"][index]),
            )
            mapper._region_seeds[seed.seed_id] = seed
            mapper._region_seed_key_to_id[
                mapper._region_seed_key(
                    seed.parent_component_id, seed.class_id, seed.center
                )
            ] = seed.seed_id
            mapper._region_seed_ids_by_parent_class.setdefault(
                (seed.parent_component_id, seed.class_id), set()
            ).add(seed.seed_id)
            mapper._region_seed_ids_by_parent.setdefault(
                seed.parent_component_id, set()
            ).add(seed.seed_id)
        mapper._next_region_seed_id = (
            max(mapper._region_seeds, default=0) + 1
        )
        mapper._invalidate_regions()

    visualization_xyz, visualization_labels, visualization_confidence = (
        mapper.surface()
    )
    prediction_xyz, prediction_labels, prediction_confidence = (
        mapper.protocol_surface(args.protocol_voxel_m)
    )
    raw = np.load(raw_path)
    prediction = align_prediction_knn(
        raw["xyz"],
        prediction_xyz,
        prediction_labels,
        int(resolved["evaluation"]["knn_k"]),
    )
    class_count = len(resolved.get("resolved", {}).get("class_names", ()))
    if class_count <= 1:
        class_count = int(max(np.max(raw["ground_truth"]), np.max(prediction))) + 1
    metrics = semantic_metrics(raw["ground_truth"], prediction, class_count)
    official_metrics = None
    official_ground_truth = None
    official_prediction = None
    if args.official_gt_cache is not None:
        import torch

        try:
            official = torch.load(
                args.official_gt_cache, map_location="cpu", weights_only=True
            )
        except TypeError:
            official = torch.load(args.official_gt_cache, map_location="cpu")
        official_xyz = np.asarray(official["semseg_gt_xyz"].cpu(), np.float32)
        official_ground_truth = np.asarray(
            official["semseg_gt_label"].cpu(), np.uint16
        )
        official_prediction = align_prediction_knn(
            official_xyz,
            prediction_xyz,
            prediction_labels,
            int(resolved["evaluation"]["knn_k"]),
        )
        official_class_count = int(
            max(
                np.max(official_ground_truth, initial=0),
                np.max(official_prediction, initial=0),
            )
        ) + 1
        official_metrics = semantic_metrics(
            official_ground_truth, official_prediction, official_class_count
        )
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "gmmap_surface_redecode.npz",
        xyz=raw["xyz"],
        labels=prediction,
        ground_truth=raw["ground_truth"],
        prediction_surface_xyz=prediction_xyz,
        prediction_surface_labels=prediction_labels,
        prediction_surface_confidence=prediction_confidence,
        visualization_surface_xyz=visualization_xyz,
        visualization_surface_labels=visualization_labels,
        visualization_surface_confidence=visualization_confidence,
        **(
            {
                "official_ground_truth": official_ground_truth,
                "official_prediction": official_prediction,
            }
            if official_ground_truth is not None
            else {}
        ),
    )
    summary = {
        "schema_version": 1,
        "condition": "deterministic surface-only replay; online map state frozen",
        "input_run": str(run),
        "input_artifacts": {
            str(path.relative_to(run)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in (
                *required,
                *((prototype_path,) if prototype_path.is_file() else ()),
                *((seed_path,) if seed_path.is_file() else ()),
            )
        },
        "surface_config": {
            key: getattr(config, key)
            for key in (
                "surface_decode_strategy",
                "native_partition_export_local_modes",
                "native_partition_compete_with_parent",
                "native_partition_override_margin",
                "semantic_view_consensus_power",
                "mode_conflict_consensus_enabled",
                "mode_conflict_consensus_radius_m",
                "mode_conflict_consensus_hellinger_max",
                "mode_conflict_consensus_min_ratio",
                "mode_conflict_consensus_min_view_bins",
                "surface_sample_spacing_m",
                "surface_extent_sigma",
                "surface_max_samples_per_mode",
                "mode_surface_min_parent_evidence",
                "mode_surface_parent_prior_power",
                "mode_surface_min_observations",
                "mode_surface_minority_min_observations",
                "mode_surface_adaptive_minority",
                "mode_surface_minority_min_mean_weight",
                "mode_surface_minority_max_area_m2",
                "surface_protocol_projection",
                "surface_orientation_source",
                "region_surface_local_override",
                "region_surface_override_margin",
                "semantic_graph_refinement",
                "graph_alpha",
                "semantic_global_balance_power",
                "semantic_global_balance_max_gain",
            )
        },
        "region_seed_replay": seed_replay_counts,
        "protocol_voxel_m": args.protocol_voxel_m,
        "prediction_surface_points": len(prediction_xyz),
        "visualization_surface_points": len(visualization_xyz),
        "metrics": metrics,
        "official_rayfronts_metrics": official_metrics,
        "official_gt_cache": (
            {
                "path": str(args.official_gt_cache),
                "bytes": args.official_gt_cache.stat().st_size,
                "sha256": sha256(args.official_gt_cache),
            }
            if args.official_gt_cache is not None
            else None
        ),
    }
    summary = json_ready(summary)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
