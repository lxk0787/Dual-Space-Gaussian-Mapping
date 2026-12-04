#!/usr/bin/env python3
"""Precompute the frozen OVI depth-geometric segmentation cache."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = PROJECT_ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(OVI_ROOT / "scripts"))
sys.path.insert(0, str(OVI_ROOT / "mapping_ros_ws" / "devel" / "lib"))

import depth_segmentation_py  # noqa: E402
from utils.common_scannet_nyu import SegmentsGenerator  # noqa: E402
from utils.data_loaders import ReplicaLoader, ScannetLoader  # noqa: E402


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("replica", "scannet_nyu"), required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=2000)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument(
        "--resume", action="store_true",
        help="reuse already valid depth-segmentation masks",
    )
    args = parser.parse_args()
    if args.step <= 0 or args.end <= args.start:
        raise ValueError("invalid frame range")

    scene_folder = Path(args.data_root).resolve() / args.scene
    if args.dataset == "replica":
        loader = ReplicaLoader(str(scene_folder), False, False)
    else:
        loader = ScannetLoader(str(scene_folder), False, False)
    height, width = loader.depth_h, loader.depth_w
    intrinsics = loader.getDepthCameraMatrix()
    segmentor = depth_segmentation_py.DepthSegmentation_py(
        height, width, cv2.CV_32FC1, intrinsics
    )
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    generator = SegmentsGenerator(
        None,
        segmentor,
        None,
        save_geometrics=True,
        geometrics_folder=str(output),
    )

    records = []
    for frame_id in range(args.start, args.end, args.step):
        path = output / (str(frame_id).zfill(5) + "_mask.png")
        if args.resume and path.is_file():
            labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if labels is not None and labels.ndim == 2:
                records.append(
                    {
                        "frame_id": frame_id,
                        "status": "success",
                        "cache_status": "reused",
                        "segments": int(
                            len(np.unique(labels)) - int(np.any(labels == 0))
                        ),
                        "latency_s": 0.0,
                        "file": str(path),
                        "sha256": file_sha256(path),
                    }
                )
                continue
        rgb, depth_m, pose = loader.getDataFromIndex(frame_id)
        if rgb is None or depth_m is None or pose is None:
            status = (
                "skipped_invalid_pose"
                if frame_id in loader.indexes
                else "missing_input"
            )
            records.append({"frame_id": frame_id, "status": status})
            continue
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        started = time.perf_counter()
        generator.SegmentDepth(depth_m, rgb, frame_id)
        if not path.is_file():
            raise RuntimeError("depth segmentation did not create {}".format(path))
        labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        records.append(
            {
                "frame_id": frame_id,
                "status": "success",
                "cache_status": "generated",
                "segments": int(len(np.unique(labels)) - int(np.any(labels == 0))),
                "latency_s": time.perf_counter() - started,
                "file": str(path),
                "sha256": file_sha256(path),
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset": args.dataset,
        "scene": args.scene,
        "scene_folder": str(scene_folder),
        "start": args.start,
        "end": args.end,
        "step": args.step,
        "intrinsics": np.asarray(intrinsics).tolist(),
        "height": height,
        "width": width,
        "records": records,
    }
    with (output / "depth_segments_manifest.json").open("w") as destination:
        json.dump(manifest, destination, indent=2, sort_keys=True)
    failures = [record for record in records if record["status"] == "missing_input"]
    print(json.dumps({"frames": len(records), "failures": failures}, indent=2))
    if failures:
        raise RuntimeError("one or more depth-cache frames failed")


if __name__ == "__main__":
    main()
