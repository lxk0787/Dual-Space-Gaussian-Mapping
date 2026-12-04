#!/usr/bin/env python3
"""Run a small KITTI-360 online mapping smoke test.

This smoke uses deterministic constant semantic evidence by default.  It proves
RGB/LiDAR/pose loading, native GMMap integration, surface export, timing, and
artifact writing.  It is not a semantic benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--methods", default="semantic_voxel,gmmap")
    parser.add_argument("--semantic-source", choices=("constant",), default="constant")
    parser.add_argument("--constant-label-id", type=int, default=7)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gmmap-cuda", action="store_true")
    parser.add_argument("--num-threads", type=int, default=10)
    return parser.parse_args()


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def percentile(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def main() -> None:
    args = parse_args()
    if args.gmmap_cuda:
        if args.gpu is None:
            raise ValueError("--gpu is required with --gmmap-cuda")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    native_build = "build-cuda" if args.gmmap_cuda else "build-cpu"
    sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "GMMap" / native_build / "python"))

    from gmmapro.backends.gmmap_instance import load_native_module, native_config_from_camera
    from gmmapro.outdoor import (
        GaussianSemanticConfig,
        GaussianSemanticMap,
        Kitti360Dataset,
        Kitti360DatasetConfig,
        SemanticPrediction,
        SparseVoxelSemanticMap,
    )

    with args.config.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    dataset_config = config["dataset"]
    frame_range = dict(dataset_config["frame_range"])
    if args.start is not None:
        frame_range["start"] = args.start
    if args.end is not None:
        frame_range["end"] = args.end
    if args.step is not None:
        frame_range["step"] = args.step
    output = args.runs_root / f"seq{args.sequence:04d}" / "constant-smoke"
    output.mkdir(parents=True, exist_ok=True)
    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(
            root=args.dataset_root,
            sequence=args.sequence,
            camera=int(dataset_config["camera"]),
            start=int(frame_range["start"]),
            end=int(frame_range["end"]),
            step=int(frame_range["step"]),
            max_depth_m=float(dataset_config["max_depth_m"]),
        )
    )
    methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    unsupported = set(methods) - {"semantic_voxel", "gmmap"}
    if unsupported:
        raise ValueError(f"unsupported methods: {sorted(unsupported)}")
    maps = {}
    if "semantic_voxel" in methods:
        maps["semantic_voxel"] = SparseVoxelSemanticMap(voxel_m=1.0, semantic_stride=1)
    if "gmmap" in methods:
        module = load_native_module()
        native_config = native_config_from_camera(
            height=int(dataset.image_size[0]),
            width=int(dataset.image_size[1]),
            intrinsics=dataset.intrinsics,
            max_depth_m=float(dataset_config["max_depth_m"]),
            num_threads=args.num_threads,
            use_cuda=bool(args.gmmap_cuda),
            hellinger_occupied_scale=5.0,
            hellinger_free=0.4,
            hellinger_oversized=0.4,
            min_gaussian_length=0.05,
            frame_max_scale=4.0,
            fusion_max_scale=10.0,
            minimum_pixels=6,
            minimum_lines=3,
            adaptive_threshold_scale=1.0,
            noise_threshold=0.2,
            native_module=module,
        )
        maps["gmmap"] = GaussianSemanticMap(
            module.InstanceMap(native_config),
            GaussianSemanticConfig(
                semantic_stride=1,
                candidate_components=8,
                support_sigma=3.0,
                top_k_classes=2,
                semantic_mode_min_relative_evidence=0.02,
                surface_sample_spacing_m=1.0,
                surface_extent_sigma=2.0,
                surface_max_samples_per_mode=25,
            ),
        )

    timings = {name: [] for name in maps}
    frame_records = []
    for frame in dataset:
        valid = np.isfinite(frame.depth_m)
        prediction = SemanticPrediction(
            np.full(frame.depth_m.shape, args.constant_label_id, np.uint16),
            valid.astype(np.float32),
        )
        record = {
            "frame_id": int(frame.frame_id),
            "valid_depth_pixels": int(np.count_nonzero(valid)),
        }
        for name, mapper in maps.items():
            started = time.perf_counter()
            mapper.integrate(frame, prediction)
            elapsed = time.perf_counter() - started
            timings[name].append(elapsed)
            record[f"{name}_integration_s"] = elapsed
        frame_records.append(record)

    raw = output / "raw_predictions"
    raw.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, mapper in maps.items():
        if name == "gmmap":
            xyz, labels, confidence = mapper.surface()
            np.savez_compressed(raw / "gmmap_surface.npz", xyz=xyz, labels=labels, confidence=confidence)
            np.savez_compressed(raw / "gmmap_ellipsoids.npz", **mapper.ellipsoids())
            map_summary = mapper.save(output / "maps" / "gmmap")
            statistics = mapper.statistics()
            memory = mapper.memory_bytes()
        else:
            xyz, labels = mapper.surface()
            np.savez_compressed(raw / "semantic_voxel_surface.npz", xyz=xyz, labels=labels)
            map_dir = output / "maps" / "semantic_voxel"
            map_dir.mkdir(parents=True, exist_ok=True)
            artifact = map_dir / "semantic_voxels.npz"
            np.savez_compressed(artifact, xyz=xyz, labels=labels)
            map_summary = {"total_serialized": artifact.stat().st_size}
            statistics = {"semantic_voxels": int(len(xyz))}
            memory = {"total_accounted": mapper.memory_bytes()}
        values = timings[name]
        metrics[name] = {
            "timing_s": {"mean": float(np.mean(values)), "p50": percentile(values, 50), "p95": percentile(values, 95)},
            "surface_points": int(len(xyz)),
            "statistics": statistics,
            "memory_bytes": memory,
            "serialized_bytes": map_summary,
        }
    summary = {
        "condition": "KITTI-360 online mapping smoke with constant semantic evidence; not a semantic metric",
        "config": str(args.config),
        "dataset_root": str(args.dataset_root),
        "sequence": args.sequence,
        "selected_frames": dataset.selected_indices(),
        "methods": methods,
        "semantic_source": args.semantic_source,
        "constant_label_id": args.constant_label_id,
        "gmmap_cuda": bool(args.gmmap_cuda),
        "gpu": args.gpu,
        "python": sys.version,
        "platform": platform.platform(),
        "integration_repo": revision(PROJECT_ROOT),
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "frames": frame_records,
        "metrics": metrics,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(output), "frames": len(frame_records), "metrics": metrics}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
