#!/usr/bin/env python3
"""Export a sensor-only SemanticKITTI sequence into OVI's ScanNet layout.

OVI's public loader enumerates dense integer frame indices.  This adapter
therefore preserves a one-to-one manifest between OVI index and odometry frame
without exporting SemanticKITTI labels.  Depth is sparse, camera-projected
Velodyne depth encoded in centimetres; it is deliberately not completed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.outdoor import SemanticKittiDataset, SemanticKittiDatasetConfig  # noqa: E402
from gmmapro.outdoor.ovi_adapter import OviOutdoorProtocol, encode_depth_uint16, sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="seq08")
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--allow-full-sequence", action="store_true")
    parser.add_argument("--full-job",type=Path)
    parser.add_argument("--max-depth-m", type=float, default=80.0)
    parser.add_argument("--depth-units-per-m", type=float, default=100.0)
    parser.add_argument("--tsdf-voxel-size-m", type=float, default=0.20)
    parser.add_argument("--visible-area-threshold-pixels", type=int, default=256)
    parser.add_argument("--view-bbox-voxel-m", type=float, default=0.20)
    return parser.parse_args()


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    np.savetxt(path, np.asarray(matrix), fmt="%.9g")


def main() -> None:
    args = parse_args()
    full_job=json.loads(args.full_job.read_text()) if args.full_job else None
    if full_job:
        if full_job['dataset']!='semantickitti' or full_job['step']!=1:raise ValueError('wrong frozen job')
        args.sequence=full_job['sequence'];args.start=full_job['start'];args.end=full_job['end']
    if not full_job and (args.sequence != 8 or args.start != 0 or args.end not in ((100, 4071) if args.allow_full_sequence else (100,))):
        raise ValueError("registered seq08 prefix, or explicit full 4071-frame scope required")
    protocol = OviOutdoorProtocol(
        max_depth_m=args.max_depth_m, depth_units_per_m=args.depth_units_per_m,
        tsdf_voxel_size_m=args.tsdf_voxel_size_m,
        visible_area_threshold_pixels=args.visible_area_threshold_pixels,
        view_bbox_voxel_m=args.view_bbox_voxel_m,
    )
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        root=args.dataset_root, sequence=args.sequence, camera=2, start=args.start,
        end=args.end, step=1, max_depth_m=args.max_depth_m, depth_source="lidar",
    ))
    expected = list(range(args.start, args.end))
    if list(dataset.selected_indices()) != expected:
        raise RuntimeError("dataset does not expose every requested frame")
    scene = args.output / args.scene
    folders = {name: scene / name for name in ("color", "depth", "pose", "intrinsic")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    intrinsic4 = np.eye(4, dtype=np.float64)
    intrinsic4[:3, :3] = dataset.intrinsics
    write_matrix(folders["intrinsic"] / "intrinsic_color.txt", intrinsic4)
    write_matrix(folders["intrinsic"] / "intrinsic_depth.txt", intrinsic4)
    records = []
    for ovi_index, frame in enumerate(dataset):
        if frame.frame_id != expected[ovi_index]:
            raise RuntimeError(f"unexpected source frame {frame.frame_id} at OVI index {ovi_index}")
        color_path = folders["color"] / f"{ovi_index}.jpg"
        depth_path = folders["depth"] / f"{ovi_index}.png"
        pose_path = folders["pose"] / f"{ovi_index}.txt"
        if not cv2.imwrite(str(color_path), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"failed to write {color_path}")
        encoded = encode_depth_uint16(frame.depth_m, protocol)
        if not cv2.imwrite(str(depth_path), encoded):
            raise RuntimeError(f"failed to write {depth_path}")
        write_matrix(pose_path, frame.world_from_camera)
        records.append({"ovi_index": ovi_index, "source_frame_id": int(frame.frame_id),
                        "valid_depth_pixels": int(np.count_nonzero(encoded)),
                        "color_sha256": sha256_file(color_path), "depth_sha256": sha256_file(depth_path),
                        "pose_sha256": sha256_file(pose_path)})
    manifest = {"schema_version": 1,
                "adapter": "SemanticKITTI RGB/projected-Velodyne/odometry-pose -> OVI ScanNet layout",
                "semantic_or_instance_ground_truth_exported": False,
                "integration_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source": {"dataset_root": str(args.dataset_root.resolve()), "sequence": args.sequence,
                           "camera": 2, "start": args.start, "end": args.end, "step": 1},
                "dense_ovi_indices": list(range(len(expected))), "source_frame_ids": expected,
                "resolution": list(dataset.image_size), "intrinsics": dataset.intrinsics.tolist(),
                "protocol": {**protocol.ovi_arguments(), "depth_resolution_m": protocol.depth_resolution_m},
                "disclosure": "Sensor-only OVI adapter: RGB, sparse projected Velodyne depth, and odometry poses only; no labels, depth completion, or offline label oracle.",
                "records": records}
    path = scene / "ovi_adapter_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(path), "frames": len(records), "resolution": manifest["resolution"]}, indent=2))


if __name__ == "__main__":
    main()
