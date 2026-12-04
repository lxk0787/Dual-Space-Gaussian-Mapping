#!/usr/bin/env python3
"""Evaluate instance-free semantic evidence on a frozen occupied GMMap."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "OVI-MAP"))

from gmmapro.backends.gmmap_instance import GMMapInstanceBackend  # noqa: E402
from gmmapro.evaluation.direct_semantic import (  # noqa: E402
    decode_direct_semantics,
    fit_direct_semantics,
    native_occupied_components,
)
from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    surface_labels,
    surface_positions,
    write_labeled_surface,
)
from scripts.eval_sem_seg import eval_per_class_IoU  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def observed_gt_vertices(
    scene_dir: Path,
    gt_points: np.ndarray,
    *,
    frame_start: int,
    frame_stop: int,
    frame_stride: int,
    pixel_stride: int,
    knn_threshold_m: float,
) -> tuple[np.ndarray, dict]:
    """Rasterize perfect semantic observations through the frozen RGB-D poses."""
    with (scene_dir.parent / "cam_params.json").open() as source:
        camera = json.load(source)["camera"]
    poses = np.loadtxt(scene_dir / "traj.txt").reshape(-1, 4, 4)
    tree = cKDTree(gt_points)
    observed = np.zeros(len(gt_points), dtype=bool)
    matched_samples = 0
    valid_samples = 0
    used_frames = []
    rows = np.arange(0, int(camera["h"]), pixel_stride)
    columns = np.arange(0, int(camera["w"]), pixel_stride)
    vv, uu = np.meshgrid(rows, columns, indexing="ij")
    vv, uu = vv.reshape(-1), uu.reshape(-1)
    for frame_id in range(frame_start, frame_stop, frame_stride):
        depth_path = scene_dir / "results" / f"depth{frame_id:06d}.png"
        if frame_id >= len(poses) or not depth_path.is_file():
            continue
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth = depth_raw[vv, uu].astype(np.float64) / float(camera["scale"])
        valid = np.isfinite(depth) & (depth > 0)
        if not np.any(valid):
            continue
        z = depth[valid]
        x = (uu[valid] - float(camera["cx"])) * z / float(camera["fx"])
        y = (vv[valid] - float(camera["cy"])) * z / float(camera["fy"])
        camera_points = np.column_stack((x, y, z))
        pose = poses[frame_id]
        world_points = camera_points @ pose[:3, :3].T + pose[:3, 3]
        distances, indices = tree.query(
            world_points, k=1, distance_upper_bound=knn_threshold_m
        )
        matched = np.isfinite(distances) & (indices < len(gt_points))
        observed[indices[matched]] = True
        valid_samples += int(len(world_points))
        matched_samples += int(np.count_nonzero(matched))
        used_frames.append(frame_id)
    metadata = {
        "frame_ids": used_frames,
        "frame_count": len(used_frames),
        "pixel_stride": pixel_stride,
        "knn_threshold_m": knn_threshold_m,
        "valid_depth_samples": valid_samples,
        "matched_depth_samples": matched_samples,
        "unique_observed_gt_vertices": int(np.count_nonzero(observed)),
        "gt_vertex_coverage": float(np.mean(observed)),
    }
    return np.flatnonzero(observed), metadata


def finite_json(value):
    if isinstance(value, dict):
        return {str(key): finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--gt-semantic", required=True)
    parser.add_argument("--replica-root", default="/data/Replica")
    parser.add_argument(
        "--source", choices=("gt3d", "trajectory-gt-semantic"), required=True
    )
    parser.add_argument("--support-sigma", type=float, default=3.0)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-stop", type=int, default=2000)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--pixel-stride", type=int, default=8)
    parser.add_argument("--knn-threshold-m", type=float, default=0.05)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    map_path = Path(args.map).resolve()
    gt_path = Path(args.gt_semantic).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_surface = PlyData.read(str(gt_path))
    gt_points = surface_positions(gt_surface)
    gt_labels = surface_labels(gt_surface).astype(np.uint16)

    if args.source == "gt3d":
        source_indices = np.flatnonzero(gt_labels != 0)
        source_metadata = {
            "source": "complete frozen GT semantic surface",
            "unique_observed_gt_vertices": int(len(source_indices)),
            "gt_vertex_coverage": float(np.mean(gt_labels != 0)),
        }
    else:
        source_indices, source_metadata = observed_gt_vertices(
            Path(args.replica_root) / args.scene,
            gt_points,
            frame_start=args.frame_start,
            frame_stop=args.frame_stop,
            frame_stride=args.frame_stride,
            pixel_stride=args.pixel_stride,
            knn_threshold_m=args.knn_threshold_m,
        )
        source_indices = source_indices[gt_labels[source_indices] != 0]
        source_metadata["labeled_observed_gt_vertices"] = int(len(source_indices))
    if not len(source_indices):
        raise RuntimeError("semantic source produced no labeled vertices")

    backend = GMMapInstanceBackend.from_saved_native_map(str(map_path))
    lower = np.full(3, -1.0e6, dtype=np.float32)
    upper = np.full(3, 1.0e6, dtype=np.float32)
    native_records = backend._map.query_components(lower, upper, True)
    components = native_occupied_components(native_records)
    model = fit_direct_semantics(
        components,
        gt_points[source_indices],
        gt_labels[source_indices],
        top_k=args.top_k,
        support_sigma=args.support_sigma,
    )
    np.savez_compressed(
        output_dir / "direct_semantic_model.npz",
        component_ids=model.component_ids,
        means=model.means,
        covariances=model.covariances,
        occupancy=model.occupancy,
        labels=model.labels,
        evidence=model.evidence,
        source_counts=model.source_counts,
        support_sigma=np.asarray(model.support_sigma, dtype=np.float32),
    )

    _, class_names, _, valid_ids = init_label_colormap("Replica")
    conditions = {}
    for mode in ("winner", "sum"):
        predicted, confidence = decode_direct_semantics(model, gt_points, mode=mode)
        prediction_path = output_dir / f"pred_semantic_{mode}.ply"
        write_labeled_surface(
            gt_surface,
            predicted,
            prediction_path,
            comment=(
                "GMMap direct semantic oracle; no instance IDs; "
                f"source={args.source}; decode={mode}"
            ),
        )
        work_dir = output_dir / f"eval_{mode}"
        work_dir.mkdir(exist_ok=True)
        metrics = eval_per_class_IoU(
            [{"sem_mesh_f": str(gt_path), "res_folder": str(work_dir)}],
            [{"sem_mesh_f": str(prediction_path), "res_folder": str(work_dir)}],
            valid_ids,
            class_names,
        )
        conditions[mode] = {
            "metrics": metrics,
            "unlabeled_fraction_all_vertices": float(np.mean(predicted == 0)),
            "unlabeled_fraction_gt_foreground": float(
                np.mean(predicted[gt_labels != 0] == 0)
            ),
            "mean_nonzero_confidence": float(
                np.mean(confidence[confidence > 0]) if np.any(confidence > 0) else 0
            ),
            "prediction": str(prediction_path),
        }

    result = {
        "schema_version": 1,
        "scene": args.scene,
        "status": "success",
        "oracle_name": (
            "GT-3D semantic -> fixed online GMMap support"
            if args.source == "gt3d"
            else "trajectory GT semantic -> fixed online GMMap support"
        ),
        "interpretation": (
            "Instance-free compact class-evidence capacity of the existing occupied "
            "GMMap geometry. This is not an open-vocabulary/SigLIP result."
        ),
        "config": vars(args),
        "source": source_metadata,
        "model": {
            "occupied_components": model.component_count,
            "labeled_components": model.labeled_component_count,
            "semantic_payload_bytes": model.semantic_payload_bytes,
            "semantic_payload_bytes_per_component": (
                model.semantic_payload_bytes / max(1, model.component_count)
            ),
            "native_serialized_bytes": int(backend._map.serialized_size_bytes()),
            "free_components_with_semantics": 0,
        },
        "conditions": conditions,
        "elapsed_seconds": time.perf_counter() - started,
        "inputs": {
            "map": str(map_path),
            "map_sha256": sha256(map_path),
            "gt_semantic": str(gt_path),
            "gt_semantic_sha256": sha256(gt_path),
        },
    }
    with (output_dir / "metrics.json").open("w") as destination:
        json.dump(finite_json(result), destination, indent=2, sort_keys=True)
    with (output_dir / "resolved_config.json").open("w") as destination:
        json.dump(vars(args), destination, indent=2, sort_keys=True)
    print(json.dumps(finite_json(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
