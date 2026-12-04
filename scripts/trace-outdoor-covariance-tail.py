#!/usr/bin/env python3
"""Bounded read-only snapshot audit for selected native GMMap covariance tails."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np

from gmmapro.backends.gmmap_instance import load_native_module
from gmmapro.outdoor.lidar_geometry import organized_lidar_config_from_mapping
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig


def record(path: Path) -> dict:
    data = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component-id", type=int, action="append", required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--frames", type=int, default=100)
    return parser.parse_args()


def unbiased_axis_bound(max_observation_radius_m: float, trajectory_diameter_m: float,
                        measurement_count: int) -> Optional[float]:
    """Conditional 2σ bound for an unbiased covariance of bounded observations."""
    if measurement_count <= 1:
        return None
    diameter = 2.0 * max_observation_radius_m + trajectory_diameter_m
    return float(diameter * np.sqrt(measurement_count / (measurement_count - 1)))


def maximum_unprojected_radius(dataset: SemanticKittiDataset) -> tuple[float, int]:
    maximum = 0.0
    count = 0
    for frame in dataset:
        for view in frame.geometry_views:
            depth = np.asarray(view.depth_m)
            valid = np.isfinite(depth) & (depth > 0)
            yy, xx = np.nonzero(valid)
            z = depth[valid].astype(np.float64)
            intrinsics = np.asarray(view.intrinsics, np.float64)
            x = (xx - intrinsics[0, 2]) * z / intrinsics[0, 0]
            y = (yy - intrinsics[1, 2]) * z / intrinsics[1, 1]
            maximum = max(maximum, float(np.max(np.sqrt(x * x + y * y + z * z))))
            count += len(z)
    return maximum, count


def main() -> None:
    options = arguments()
    native_path = options.run / "maps/gmmap/map.gmmap"
    ellipsoid_path = options.run / "raw_predictions/gmmap_ellipsoids.npz"
    resolved_path = options.run / "resolved_config.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    dataset_mapping = resolved["dataset"]
    gmmap_mapping = resolved["gmmap"]
    organized = organized_lidar_config_from_mapping(
        gmmap_mapping, default_max_range_m=float(dataset_mapping["max_depth_m"])
    )
    if organized is None:
        raise ValueError("trace requires the configured organized_lidar_atlas")
    module = load_native_module()
    config = module.MapConfig()
    config.use_cuda = False
    native = module.InstanceMap(config)
    native.load(str(native_path))

    with np.load(ellipsoid_path, allow_pickle=False) as archive:
        ids = archive["component_ids"]
        means = archive["means"]
        exported_covariance = archive["covariances"]
        lookup = {int(value): index for index, value in enumerate(ids)}

    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        root=options.dataset_root, sequence=options.sequence, start=0,
        end=options.frames, require_images=False,
        max_depth_m=float(dataset_mapping["max_depth_m"]), organized_lidar=organized,
    ))
    poses = np.asarray([
        (dataset._world_from_cam0[index] @ dataset._velo_to_cam0)[:3, 3]
        for index in dataset.selected_indices()
    ])
    trajectory_diameter = float(np.max(np.linalg.norm(poses[:, None] - poses[None], axis=2)))
    empirical_unprojected_radius, projected_points = maximum_unprojected_radius(dataset)
    support_diameter_bound = 2.0 * empirical_unprojected_radius + trajectory_diameter

    snapshots = []
    for component_id in options.component_id:
        index = lookup[component_id]
        center = np.asarray(means[index], np.float32)
        # A point query at the exported mean is bounded and must intersect the
        # component's own covariance-derived native BBox.
        candidates = native.query_components(center, center, True)
        matches = [row for row in candidates if int(row["component_id"]) == component_id]
        if len(matches) != 1:
            raise RuntimeError(f"component {component_id}: expected one snapshot, got {len(matches)}")
        row = matches[0]
        covariance = np.asarray(row["covariance"], np.float64)
        eigenvalues = np.linalg.eigvalsh(covariance)
        count = int(row["measurement_count"])
        component_axis_bound = unbiased_axis_bound(
            empirical_unprojected_radius, trajectory_diameter, count
        )
        snapshots.append({
            "component_id": component_id,
            "point_query_candidates": len(candidates),
            "measurement_count": count,
            "mixture_weight": float(row["mixture_weight"]),
            "mean": np.asarray(row["mean"]).tolist(),
            "covariance": covariance.tolist(),
            "eigenvalues_m2": eigenvalues.tolist(),
            "axis_2sigma_m": float(2.0 * np.sqrt(max(eigenvalues[-1], 0.0))),
            "bounds_min": np.asarray(row["bounds_min"]).tolist(),
            "bounds_max": np.asarray(row["bounds_max"]).tolist(),
            "exported_covariance_exact": bool(np.array_equal(
                np.asarray(row["covariance"], np.float32), exported_covariance[index]
            )),
            "nearest_sensor_range_m": float(np.min(np.linalg.norm(poses - center, axis=1))),
            "conditional_unbiased_2sigma_axis_bound_m": component_axis_bound,
            "exceeds_conditional_bound": bool(component_axis_bound is not None and 2.0 * np.sqrt(max(eigenvalues[-1], 0.0)) > component_axis_bound),
        })
    payload = {
        "schema": "outdoor_native_covariance_tail_snapshot_v1",
        "status": "complete",
        "read_only": True,
        "gpu_used": False,
        "limits": "saved final snapshot only; no birth/fusion history exists in the serialized map",
        "support_bound": {
            "configured_organized_lidar_radial_gate_m": [organized.min_range_m, organized.max_range_m],
            "empirical_max_pixel_center_unprojected_radius_m": empirical_unprojected_radius,
            "projected_depth_points_checked": projected_points,
            "sensor_trajectory_diameter_m": trajectory_diameter,
            "all_observation_pair_diameter_upper_bound_m": support_diameter_bound,
            "derivation": "triangle inequality using measured pixel-center unprojection; unbiased sample correction is applied per component",
            "condition": "bound applies to empirical sample covariance before any native LLT degeneracy regularization; exceeding it localizes the issue to moment/covariance/regularization state, not necessarily moment arithmetic alone"
        },
        "snapshots": snapshots,
        "sources": {"native_map": record(native_path), "exported_ellipsoids": record(ellipsoid_path), "resolved_config": record(resolved_path)},
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
