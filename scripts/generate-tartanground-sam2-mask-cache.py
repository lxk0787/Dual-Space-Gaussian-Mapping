#!/usr/bin/env python3
"""Generate compact class-agnostic SAM2 masks for TartanGround frames.

Run in the OVO Python 3.11 environment with explicit CUDA visibility. Only
packed masks and scalar quality metadata persist; embeddings are discarded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.outdoor.mask_refinement import pack_binary_masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/tartanground")
    )
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1125)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/checkpoints/OVO/sam_ckpts/sam2.1_hiera_large.pt"),
    )
    parser.add_argument(
        "--sam-root",
        type=Path,
        default=Path("/data/external/OVO/thirdParty/segment-anything-2"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--predicted-iou-threshold", type=float, default=0.80)
    parser.add_argument("--stability-threshold", type=float, default=0.95)
    parser.add_argument("--minimum-region-area", type=int, default=64)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    sys.path.insert(0, str(args.sam_root))
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    if not torch.cuda.is_available():
        raise RuntimeError("SAM2 cache requires an explicitly selected CUDA device")
    device_name = torch.cuda.get_device_name(0)
    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(args.checkpoint),
        device="cuda",
        mode="eval",
        apply_postprocessing=False,
    )
    generator = SAM2AutomaticMaskGenerator(
        model=model,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.predicted_iou_threshold,
        stability_score_thresh=args.stability_threshold,
        min_mask_region_area=args.minimum_region_area,
        output_mode="binary_mask",
        use_m2m=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    frames = list(range(args.start, args.end, args.step))
    timings, counts, failures = [], [], []
    for frame_id in frames:
        image_path = (
            args.dataset_root
            / args.scene
            / "Data_omni"
            / args.sequence
            / "image_lcam_front"
            / f"{frame_id:06d}_lcam_front.png"
        )
        try:
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(image_path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(
                rgb, (args.width, args.height), interpolation=cv2.INTER_LINEAR
            )
            started = time.perf_counter()
            records = generator.generate(rgb)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
            records = sorted(
                records,
                key=lambda item: (
                    int(item["area"]),
                    -float(item["predicted_iou"]),
                    -float(item["stability_score"]),
                    tuple(float(value) for value in item["bbox"]),
                ),
            )
            masks = np.asarray(
                [item["segmentation"] for item in records], bool
            ).reshape(-1, args.height, args.width)
            packed, shape = pack_binary_masks(masks)
            np.savez_compressed(
                args.output / f"{frame_id:06d}.npz",
                packed_masks=packed,
                mask_shape=shape,
                areas=np.asarray(
                    [item["area"] for item in records], np.int32
                ),
                predicted_iou=np.asarray(
                    [item["predicted_iou"] for item in records], np.float32
                ),
                stability=np.asarray(
                    [item["stability_score"] for item in records], np.float32
                ),
                boxes_xywh=np.asarray(
                    [item["bbox"] for item in records], np.float32
                ).reshape(-1, 4),
            )
            counts.append(len(records))
        except Exception as error:
            failures.append(
                {"frame_id": frame_id, "error": f"{type(error).__name__}: {error}"}
            )
            raise
    manifest = {
        "schema_version": 1,
        "provider": "official SAM2.1 Hiera-L automatic class-agnostic masks",
        "scene": args.scene,
        "sequence": args.sequence,
        "selected_frames": frames,
        "resolution": [args.height, args.width],
        "physical_gpu": args.physical_gpu,
        "visible_cuda_device": device_name,
        "checkpoint": {
            "path": str(args.checkpoint),
            "bytes": args.checkpoint.stat().st_size,
            "sha256": sha256(args.checkpoint),
        },
        "sam2_commit": revision(args.sam_root),
        "config": {
            "points_per_side": args.points_per_side,
            "predicted_iou_threshold": args.predicted_iou_threshold,
            "stability_threshold": args.stability_threshold,
            "minimum_region_area": args.minimum_region_area,
            "use_m2m": False,
        },
        "mask_count": {
            "total": int(sum(counts)),
            "mean": float(np.mean(counts)),
            "minimum": int(min(counts)),
            "maximum": int(max(counts)),
        },
        "timing_s": {
            "mean": float(np.mean(timings)),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        },
        "dense_image_embeddings_persisted": False,
        "failures": failures,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
