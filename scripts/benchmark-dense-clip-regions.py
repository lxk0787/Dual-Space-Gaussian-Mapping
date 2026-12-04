#!/usr/bin/env python3
"""GPU microbenchmark for old crop and experimental dense proposal descriptors.

This script reads one RGB frame plus its already-frozen proposal cache.  It
does not evaluate labels or modify a map.  An explicit CUDA device is required
so the caller can first verify that GPU is free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gmmapro.outdoor.proposals import load_proposal_frame
from gmmapro.outdoor.segmentation import ProposalCLIPSemanticProvider


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--frame-id", type=int, required=True)
    parser.add_argument("--class-names-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Explicit device, e.g. cuda:2")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--maximum-regions", type=int, default=48)
    return parser.parse_args()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synchronize(device):
    torch.cuda.synchronize(device)


def measure(provider, frame, warmup, repetitions, device):
    for _ in range(warmup):
        provider.predict(frame)
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        provider.predict(frame)
        synchronize(device)
        samples.append(time.perf_counter() - start)
    return {
        "seconds": samples,
        "mean_seconds": float(np.mean(samples)),
        "median_seconds": float(np.median(samples)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "feature_provenance": provider.feature_provenance,
    }


def main():
    args = parse_args()
    if not args.device.startswith("cuda:"):
        raise ValueError("benchmark requires an explicit cuda:N device")
    if args.warmup < 0 or args.repetitions <= 0:
        raise ValueError("warmup must be nonnegative and repetitions positive")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), np.uint8)
    proposal_path = args.proposal_cache / f"{args.frame_id:06d}.npz"
    proposals = load_proposal_frame(proposal_path, image_shape=rgb.shape[:2])
    class_names = json.loads(args.class_names_json.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class-names JSON must be a nonempty string list")
    output_ids = tuple(range(1, len(class_names) + 1))
    frame = SimpleNamespace(frame_id=args.frame_id, rgb=rgb, depth_m=np.ones(rgb.shape[:2], np.float32))
    result = {
        "instrumented_microbenchmark_not_mapping_fps": True,
        "inputs": {
            "rgb": str(args.rgb.resolve()),
            "rgb_sha256": digest(args.rgb),
            "proposal_cache": str(proposal_path.resolve()),
            "proposal_sha256": digest(proposal_path),
            "image_shape": list(rgb.shape),
            "proposal_count": int(len(proposals.masks)),
            "device": str(device),
        },
        "settings": {
            "warmup": args.warmup,
            "repetitions": args.repetitions,
            "maximum_regions": args.maximum_regions,
        },
        "variants": {},
    }
    for name, descriptor in (
        ("v56_masked_crop", "masked_crop"),
        ("dense_mask_naclip_reduced_kk_gaussian_v1", "dense_mask_naclip_reduced_kk_gaussian_v1"),
    ):
        provider = ProposalCLIPSemanticProvider(
            class_names,
            args.proposal_cache,
            output_ids,
            device=str(device),
            maximum_regions=args.maximum_regions,
            region_descriptor_provider=descriptor,
            dense_gaussian_sigma=5.0,
        )
        result["variants"][name] = measure(
            provider, frame, args.warmup, args.repetitions, device
        )
        del provider
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
