#!/usr/bin/env python3
"""Export a semantic-label-free ScanNet-layout cache for adapted OVI-MAP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.outdoor import TartanGroundDataset, TartanGroundDatasetConfig  # noqa: E402
from gmmapro.outdoor.ovi_adapter import (  # noqa: E402
    OviOutdoorProtocol,
    encode_depth_uint16,
    sha256_file,
)
from gmmapro.outdoor.unified_candidate import SensorOnlyDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--clean-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-depth-m", type=float, default=100.0)
    parser.add_argument("--depth-units-per-m", type=float, default=100.0)
    parser.add_argument("--tsdf-voxel-size-m", type=float, default=0.20)
    parser.add_argument("--visible-area-threshold-pixels", type=int, default=256)
    parser.add_argument("--view-bbox-voxel-m", type=float, default=0.20)
    return parser.parse_args()


def write_matrix(path: Path, matrix: np.ndarray) -> None:
    np.savetxt(path, np.asarray(matrix), fmt="%.9g")


def main() -> None:
    args = parse_args()
    protocol = OviOutdoorProtocol(
        max_depth_m=args.max_depth_m,
        depth_units_per_m=args.depth_units_per_m,
        tsdf_voxel_size_m=args.tsdf_voxel_size_m,
        visible_area_threshold_pixels=args.visible_area_threshold_pixels,
        view_bbox_voxel_m=args.view_bbox_voxel_m,
    )
    dataset = TartanGroundDataset(
        TartanGroundDatasetConfig(
            root=args.dataset_root,
            scene=args.scene,
            sequence=args.sequence,
            start=args.start,
            end=args.end,
            step=args.step,
            max_depth_m=args.max_depth_m,
            cleaned_labels=args.clean_labels,
            output_resolution=(args.height, args.width),
        )
    )
    scene_output = args.output / args.scene
    if scene_output.exists():
        raise FileExistsError('refusing to overwrite a frozen OVI input cache: '+str(scene_output))
    directories = {
        name: scene_output / name for name in ("color", "depth", "pose", "intrinsic")
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    intrinsic4 = np.eye(4, dtype=np.float64)
    intrinsic4[:3, :3] = dataset.intrinsics
    write_matrix(directories["intrinsic"] / "intrinsic_color.txt", intrinsic4)
    write_matrix(directories["intrinsic"] / "intrinsic_depth.txt", intrinsic4)

    records = []
    for frame in SensorOnlyDataset(dataset,dataset.selected_indices()):
        frame_id = int(frame.frame_id)
        color_path = directories["color"] / f"{frame_id}.jpg"
        depth_path = directories["depth"] / f"{frame_id}.png"
        pose_path = directories["pose"] / f"{frame_id}.txt"
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(color_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"failed to write {color_path}")
        encoded_depth = encode_depth_uint16(frame.depth_m, protocol)
        if not cv2.imwrite(str(depth_path), encoded_depth):
            raise RuntimeError(f"failed to write {depth_path}")
        write_matrix(pose_path, frame.world_from_camera)
        records.append(
            {
                "frame_id": frame_id,
                "valid_depth_pixels": int(np.count_nonzero(encoded_depth)),
                "color_sha256": sha256_file(color_path),
                "depth_sha256": sha256_file(depth_path),
                "pose_sha256": sha256_file(pose_path),
            }
        )

    manifest = {
        "schema_version": 1,
        "adapter": "TartanGround RGB-D/pose -> OVI ScanNet layout",
        "semantic_ground_truth_exported": False,
        "semantic_ground_truth_images_read": False,
        "rgb_encoding": "JPEG quality95, existing OVI adapter convention; not bitwise-identical PNG sensor pixels",
        "integration_commit": subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source": {
            "dataset_root": str(args.dataset_root.resolve()),
            "scene": args.scene,
            "sequence": args.sequence,
            "clean_labels_sha256": sha256_file(args.clean_labels),
        },
        "frames": {
            "start": args.start,
            "end": args.end,
            "step": args.step,
            "selected": [record["frame_id"] for record in records],
        },
        "resolution": [args.height, args.width],
        "intrinsics": dataset.intrinsics.tolist(),
        "protocol": {
            **protocol.ovi_arguments(),
            "depth_resolution_m": protocol.depth_resolution_m,
        },
        "records": records,
    }
    manifest_path = scene_output / "ovi_adapter_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "frames": len(records), "protocol": manifest["protocol"]}, indent=2))


if __name__ == "__main__":
    main()
