#!/usr/bin/env python3
"""Generate disjoint SAM2 entity masks for the frozen KITTI-360 frames.

The output deliberately matches OVI/CropFormer's uint16 entity-PNG contract so
the downstream causal association and GMMap surface decoder remain unchanged.
SAM2 embeddings are never persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from contextlib import nullcontext

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ovi-cache", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, required=True)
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
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--predicted-iou-threshold", type=float, default=0.80)
    parser.add_argument("--stability-threshold", type=float, default=0.95)
    parser.add_argument("--minimum-region-area", type=int, default=100)
    parser.add_argument("--maximum-image-fraction", type=float, default=0.85)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--amp-dtype", choices=("none", "bf16"), default="none")
    return parser.parse_args()


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def disjoint_entity_map(
    records: list[dict],
    shape: tuple[int, int],
    *,
    minimum_area: int,
    maximum_image_fraction: float,
) -> tuple[np.ndarray, list[dict]]:
    """Resolve nested automatic masks without a semantic or GT signal.

    Large regions are painted first and compact regions last.  This retains a
    coherent background object while allowing higher-resolution local masks to
    preserve small outdoor objects.  Empty residual masks are removed and IDs
    are deterministically reindexed.
    """

    height, width = shape
    maximum_area = maximum_image_fraction * height * width
    accepted = [
        record
        for record in records
        if minimum_area <= int(record["area"]) <= maximum_area
    ]
    accepted.sort(
        key=lambda item: (
            -int(item["area"]),
            -float(item["predicted_iou"]),
            -float(item["stability_score"]),
            tuple(float(value) for value in item["bbox"]),
        )
    )
    raw = np.zeros((height, width), np.uint16)
    if len(accepted) >= np.iinfo(np.uint16).max:
        raise RuntimeError("SAM2 produced too many entity masks")
    for entity_id, record in enumerate(accepted, start=1):
        raw[np.asarray(record["segmentation"], bool)] = entity_id
    present, counts = np.unique(raw[raw > 0], return_counts=True)
    keep = present[counts >= minimum_area]
    output = np.zeros_like(raw)
    metadata = []
    for new_id, old_id in enumerate(keep.tolist(), start=1):
        output[raw == old_id] = new_id
        source = accepted[old_id - 1]
        metadata.append(
            {
                "entity_id": new_id,
                "area": int(np.count_nonzero(raw == old_id)),
                "source_area": int(source["area"]),
                "predicted_iou": float(source["predicted_iou"]),
                "stability": float(source["stability_score"]),
                "bbox_xywh": [float(value) for value in source["bbox"]],
            }
        )
    return output, metadata


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not 0.0 < args.maximum_image_fraction <= 1.0:
        raise ValueError("maximum image fraction must be in (0, 1]")
    source = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    indices = [int(value) for value in source["dense_ovi_indices"]]
    if args.limit is not None:
        indices = indices[: args.limit]
    sys.path.insert(0, str(args.sam_root))
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    if not torch.cuda.is_available():
        raise RuntimeError("SAM2 requires an explicitly selected CUDA device")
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
    timings, frame_records, failures = [], [], []
    for frame_index in indices:
        image_path = args.ovi_cache / "color" / f"{frame_index}.jpg"
        try:
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(image_path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            started = time.perf_counter()
            precision = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if args.amp_dtype == "bf16"
                else nullcontext()
            )
            with torch.inference_mode(), precision:
                records = generator.generate(rgb)
            torch.cuda.synchronize()
            timing = time.perf_counter() - started
            entity_map, metadata = disjoint_entity_map(
                records,
                rgb.shape[:2],
                minimum_area=args.minimum_region_area,
                maximum_image_fraction=args.maximum_image_fraction,
            )
            output_path = args.output / f"{frame_index}.png"
            if not cv2.imwrite(str(output_path), entity_map):
                raise RuntimeError(f"failed to write {output_path}")
            timings.append(timing)
            frame_records.append(
                {
                    "frame_index": frame_index,
                    "image": str(image_path),
                    "image_sha256": sha256(image_path),
                    "entity_png_sha256": sha256(output_path),
                    "raw_masks": len(records),
                    "retained_entities": len(metadata),
                    "entities": metadata,
                    "timing_s": timing,
                }
            )
        except Exception as error:
            failures.append(
                {
                    "frame_index": frame_index,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            raise
    manifest = {
        "schema_version": 1,
        "provider": "official SAM2.1 Hiera-L automatic masks resolved to disjoint category-agnostic entities",
        "source_cache_manifest": str(args.cache_manifest),
        "source_cache_manifest_sha256": sha256(args.cache_manifest),
        "selected_ovi_indices": indices,
        "physical_gpu": args.physical_gpu,
        "visible_cuda_device": torch.cuda.get_device_name(0),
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
            "maximum_image_fraction": args.maximum_image_fraction,
            "overlap_resolution": "large first; compact masks overwrite; remove small residuals",
            "use_m2m": False,
            "amp_dtype": args.amp_dtype,
        },
        "timing_s": {
            "mean": float(np.mean(timings)),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        },
        "dense_image_embeddings_persisted": False,
        "frames": frame_records,
        "failures": failures,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
