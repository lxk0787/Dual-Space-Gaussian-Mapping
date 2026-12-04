#!/usr/bin/env python3
"""Cache FindAnything's lightweight eSAM proposals on KITTI-360 RGB frames.

The cache is category agnostic and contains no semantic or instance ground
truth.  Frame IDs, model digest, exact selection and timing are recorded so the
same proposals can be replayed by voxel and GMMap backends.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/kitti360")
    )
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/checkpoints/FindAnything/esam-model-fast.pt"),
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--network-input", choices=("native","traced-canonical","trace-verified"), default="native")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--max-depth-m", type=float, default=80.0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--minimum-area", type=int, default=32)
    parser.add_argument("--maximum-area-fraction", type=float, default=0.75)
    parser.add_argument("--duplicate-iou", type=float, default=0.90)
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    args = arguments()
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(ROOT / "src"))

    import torch

    from gmmapro.outdoor import (
        Kitti360Dataset,
        Kitti360DatasetConfig,
        OutdoorProposalConfig,
        findanything_official_nms,
        save_proposal_frame,
        select_overlapping_proposals,
    )

    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(
            root=args.dataset_root,
            sequence=args.sequence,
            camera=args.camera,
            start=args.start,
            end=args.end,
            step=args.step,
            max_depth_m=args.max_depth_m,
            require_velodyne=False,
        )
    )
    from gmmapro.outdoor.esam_input_contract import EsamInputAdapter
    input_adapter = EsamInputAdapter(digest(args.model), args.network_input)
    model = torch.jit.load(str(args.model), map_location="cuda").eval()
    dummy = torch.zeros((*(input_adapter.size or dataset.image_size), 3), dtype=torch.uint8, device="cuda")
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(dummy)
        torch.cuda.synchronize()
    selection = OutdoorProposalConfig(
        minimum_score=0.5,
        minimum_area=args.minimum_area,
        maximum_area_fraction=args.maximum_area_fraction,
        duplicate_iou=args.duplicate_iou,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    total_bytes = 0
    with torch.inference_mode():
        for frame in dataset:
            preprocess_start = time.perf_counter()
            image = torch.from_numpy(np.ascontiguousarray(input_adapter.prepare(frame.rgb))).to("cuda")
            input_prepare_s = time.perf_counter() - preprocess_start
            started = time.perf_counter()
            raw_masks, raw_boxes = model(image)
            torch.cuda.synchronize()
            inference_s = time.perf_counter() - started
            raw_masks = raw_masks.squeeze(-1).detach().cpu().numpy().astype(bool)
            raw_boxes = raw_boxes.detach().cpu().numpy().astype(np.float32)
            raw_count = len(raw_masks)
            retained = findanything_official_nms(raw_boxes, args.nms_iou)
            raw_masks, raw_boxes = input_adapter.restore(
                raw_masks[retained], raw_boxes[retained], frame.rgb.shape[:2])
            proposals = select_overlapping_proposals(
                raw_masks,
                np.ones(len(retained), np.float32),
                raw_boxes,
                None,
                selection,
                source="FindAnything official eSAM TorchScript + official NMS",
            )
            path = args.output / f"{frame.frame_id:06d}.npz"
            total_bytes += save_proposal_frame(path, proposals)
            records.append(
                {
                    "frame_id": int(frame.frame_id),
                "raw_masks": int(raw_count),
                "input_prepare_s": input_prepare_s,
                    "official_nms_masks": int(len(retained)),
                    "cached_masks": int(len(proposals.masks)),
                    "inference_s": inference_s,
                }
            )
    times = np.asarray([row["inference_s"] for row in records], np.float64)
    manifest = {
        "schema_version": 1,
        "dataset": "KITTI-360",
        "sequence": args.sequence,
        "camera": args.camera,
        "selected_frames": list(dataset.selected_indices()),
        "model": str(args.model.resolve()),
        "model_sha256": digest(args.model),
        "network_input_contract": input_adapter.manifest(),
        "findanything_commit": subprocess.check_output(
            ["git", "-C", "/data/external/OKVIS2-X", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "selection": vars(selection),
        "official_nms_iou": args.nms_iou,
        "semantic_or_instance_ground_truth_used": False,
        "frames": records,
        "timing_s": {
            "mean": float(times.mean()),
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
        },
        "cache_bytes": total_bytes,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in ("sequence", "timing_s", "cache_bytes")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
