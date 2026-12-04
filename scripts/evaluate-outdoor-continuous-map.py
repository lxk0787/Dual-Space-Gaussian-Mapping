#!/usr/bin/env python3
"""Evaluate native GMMap occupied/free queries on causal LiDAR rays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", choices=("kitti360", "semantickitti"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--maximum-rays", type=int, default=100_000)
    parser.add_argument("--free-samples-per-ray", type=int, default=3)
    parser.add_argument("--query-counts", default="100000,1000000")
    parser.add_argument("--num-threads", type=int, default=10)
    return parser.parse_args()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    args = arguments()
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "third_party/GMMap/build-cpu/python"))
    from gmmapro.backends.gmmap_instance import load_native_module, native_config_from_camera
    from gmmapro.evaluation.outdoor_continuous import occupancy_metrics
    from gmmapro.outdoor import (
        Kitti360Dataset,
        Kitti360DatasetConfig,
        SemanticKittiDataset,
        SemanticKittiDatasetConfig,
        load_extended_benchmark_json,
        organized_lidar_config_from_mapping,
    )

    resolved_path = args.run / "resolved_config.json"
    config = json.loads(resolved_path.read_text())
    dataset_mapping = dict(config["dataset"])
    gm = dict(config["gmmap"])
    manifest = json.loads((args.run / "manifest.json").read_text())
    selected = tuple(int(value) for value in manifest.get("selected_frames", ()))
    if not selected:
        raise ValueError("resolved config has no selected frames")
    frame_range = {
        "start": min(selected),
        "end": max(selected) + 1,
        "step": int(dataset_mapping.get("frame_range", {}).get("step", 1)),
    }
    organized = organized_lidar_config_from_mapping(
        gm, default_max_range_m=float(dataset_mapping["max_depth_m"])
    )
    if args.dataset == "kitti360":
        dataset = Kitti360Dataset(Kitti360DatasetConfig(
            root=args.dataset_root, sequence=args.sequence,
            camera=int(dataset_mapping.get("camera", 0)),
            max_depth_m=float(dataset_mapping["max_depth_m"]),
            organized_lidar=organized, **frame_range,
        ))
        scan_and_pose = lambda frame_id: (
            dataset.read_velodyne(dataset._velodyne_path(frame_id)),
            dataset._world_from_camera[frame_id] @ dataset._velo_to_camera,
        )
    else:
        dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
            root=args.dataset_root, sequence=args.sequence,
            camera=int(dataset_mapping.get("camera", 2)),
            max_depth_m=float(dataset_mapping["max_depth_m"]),
            organized_lidar=organized, **frame_range,
        ))
        scan_and_pose = lambda frame_id: (
            dataset.read_scan(frame_id),
            dataset._world_from_cam0[frame_id] @ dataset._velo_to_cam0,
        )
    module = load_native_module()
    native = native_config_from_camera(
        height=dataset.geometry_image_size[0], width=dataset.geometry_image_size[1],
        intrinsics=dataset.geometry_intrinsics,
        max_depth_m=float(gm.get("max_depth_m", dataset_mapping["max_depth_m"])),
        num_threads=args.num_threads, use_cuda=False,
        hellinger_occupied_scale=float(gm.get("hellinger_occupied_scale", 5.0)),
        hellinger_free=float(gm.get("hellinger_free_squared", 0.4)),
        hellinger_oversized=float(gm.get("hellinger_oversized_squared", 0.4)),
        min_gaussian_length=float(gm.get("min_gaussian_length_m", 0.6)),
        frame_max_scale=float(gm.get("frame_max_scale", 4.0)),
        fusion_max_scale=float(gm.get("fusion_max_scale", 10.0)),
        minimum_pixels=int(gm.get("minimum_pixels", 6)),
        minimum_lines=int(gm.get("minimum_lines", 3)),
        preserve_details_far_objects=bool(gm.get("preserve_details_far_objects", False)),
        preserve_details_min_range_m=float(gm.get("preserve_details_min_range_m", 0.0)),
        native_module=module,
    )
    native_map = module.InstanceMap(native)
    native_map.load(str(args.run / "maps/gmmap/map.gmmap"))

    endpoints, origins = [], []
    remaining = args.maximum_rays
    for frame_id in selected:
        scan, world_from_lidar = scan_and_pose(frame_id)
        xyz = np.asarray(scan[:, :3], np.float64)
        radial = np.linalg.norm(xyz, axis=1)
        valid = np.all(np.isfinite(xyz), axis=1) & (radial >= 1.0)
        valid &= radial <= float(gm.get("max_depth_m", 80.0))
        xyz = xyz[valid]
        if not len(xyz):
            continue
        take = min(len(xyz), max(1, remaining // max(len(selected), 1)))
        indices = np.linspace(0, len(xyz) - 1, take, dtype=np.int64)
        homogeneous = np.ones((take, 4), np.float64)
        homogeneous[:, :3] = xyz[indices]
        endpoints.append((world_from_lidar @ homogeneous.T).T[:, :3])
        origins.append(np.repeat(world_from_lidar[None, :3, 3], take, axis=0))
        remaining -= take
        if remaining <= 0:
            break
    occupied = np.concatenate(endpoints, axis=0)[: args.maximum_rays]
    origin = np.concatenate(origins, axis=0)[: len(occupied)]
    fractions = np.linspace(
        1.0 / (args.free_samples_per_ray + 1),
        args.free_samples_per_ray / (args.free_samples_per_ray + 1),
        args.free_samples_per_ray,
    )
    free = (origin[:, None, :] + fractions[None, :, None] * (occupied - origin)[:, None, :]).reshape(-1, 3)
    query = np.concatenate((occupied, free), axis=0).astype(np.float32)
    target = np.r_[np.ones(len(occupied), bool), np.zeros(len(free), bool)]
    started = time.perf_counter()
    probability, variance = native_map.query_occupancy_batch(query)
    elapsed = time.perf_counter() - started
    result = {
        "protocol": "causal LiDAR endpoints occupied; interior ray samples free",
        "metrics": occupancy_metrics(probability, target),
        "query": {
            "samples": int(len(query)), "seconds": elapsed,
            "queries_per_second": float(len(query) / max(elapsed, 1.0e-12)),
            "mean_variance": float(np.mean(variance)),
        },
        "throughput": {},
    }
    lower = query.min(axis=0)
    upper = query.max(axis=0)
    rng = np.random.RandomState(0)
    for count in (int(value) for value in args.query_counts.split(",") if value):
        random_query = rng.uniform(lower, upper, size=(count, 3)).astype(np.float32)
        started = time.perf_counter()
        native_map.query_occupancy_batch(random_query)
        duration = time.perf_counter() - started
        result["throughput"][str(count)] = {
            "seconds": duration,
            "queries_per_second": float(count / max(duration, 1.0e-12)),
        }
    write_json(args.run / "continuous_map_metrics.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
