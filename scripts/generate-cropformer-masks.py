#!/usr/bin/env python3
"""Generate the frozen CropFormer class-agnostic entity-mask cache."""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_predictor(cropformer_root, config, checkpoint):
    sys.path.insert(0, str(cropformer_root))
    sys.path.insert(0, str(cropformer_root / "demo_cropformer"))
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config
    from predictor import CropFormerPredictor

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(str(config))
    cfg.MODEL.WEIGHTS = str(checkpoint)
    cfg.MODEL.DEVICE = "cuda"
    cfg.freeze()
    return CropFormerPredictor(cfg)


def instance_id_map(predictions, threshold):
    instances = predictions["instances"].to("cpu")
    selected = instances.scores >= threshold
    scores = np.asarray(instances.scores[selected], dtype=np.float32)
    masks = np.asarray(instances.pred_masks[selected], dtype=bool)
    if len(masks) > np.iinfo(np.uint16).max:
        raise RuntimeError("CropFormer produced more instances than uint16 can encode")
    height, width = instances.image_size
    output = np.zeros((height, width), dtype=np.uint16)
    # Low confidence first, so high-confidence masks deterministically own
    # overlap pixels. IDs retain the predictor's selected-query order + 1.
    for index in np.argsort(scores, kind="stable"):
        output[masks[index]] = int(index) + 1
    return output, scores


def trailing_frame_id(path):
    """Return the trailing decimal frame id used by Replica/ScanNet names."""
    match = re.search(r"(\d+)$", Path(path).stem)
    if match is None:
        raise ValueError("input image has no trailing frame id: {}".format(path))
    return int(match.group(1))


def select_frame_images(paths, start, end, step):
    """Return ScanNet/Replica inputs in deterministic numeric frame order."""
    frame_images = sorted(
        ((trailing_frame_id(path), path) for path in paths),
        key=lambda item: (item[0], item[1]),
    )
    return [
        (frame_id, path)
        for frame_id, path in frame_images
        if frame_id >= start
        and (end is None or frame_id < end)
        and (frame_id - start) % step == 0
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="image path or glob")
    parser.add_argument("--output", required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument(
        "--resume", action="store_true",
        help="reuse already valid uint16 masks and rebuild the manifest",
    )
    parser.add_argument(
        "--entity-root", default="/data/external/Entity"
    )
    parser.add_argument(
        "--checkpoint",
        default="/checkpoints/CropFormer/CropFormer_hornet_3x_03823a.pth",
    )
    args = parser.parse_args()
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise ValueError("confidence threshold must lie in [0, 1]")
    if args.start < 0 or args.step <= 0:
        raise ValueError("start must be non-negative and step must be positive")
    if args.end is not None and args.end <= args.start:
        raise ValueError("end must be greater than start")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("select a free physical GPU with CUDA_VISIBLE_DEVICES")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError(
            "set CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA_VISIBLE_DEVICES matches nvidia-smi"
        )

    entity_root = Path(args.entity_root).resolve()
    cropformer_root = entity_root / "Entityv2" / "CropFormer"
    config = (
        cropformer_root
        / "configs/entityv2/entity_segmentation/cropformer_hornet_3x.yaml"
    )
    checkpoint = Path(args.checkpoint).resolve()
    images = sorted(glob.glob(os.path.expanduser(args.input)))
    if not images and Path(args.input).is_file():
        images = [args.input]
    if not images:
        raise FileNotFoundError("no input images matched")
    images = select_frame_images(images, args.start, args.end, args.step)
    if not images:
        raise FileNotFoundError("no input images remained after frame filtering")
    output_directory = Path(args.output).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    predictor = None
    records = []
    for frame_id, image_path in images:
        output_path = output_directory / (Path(image_path).stem + ".png")
        if args.resume and output_path.is_file():
            labels = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            if labels is not None and labels.dtype == np.uint16 and labels.ndim == 2:
                records.append(
                    {
                        "frame_id": frame_id,
                        "input": str(Path(image_path).resolve()),
                        "output": str(output_path),
                        "height": int(labels.shape[0]),
                        "width": int(labels.shape[1]),
                        "instances": int(len(np.unique(labels)) - int(np.any(labels == 0))),
                        "labeled_pixels": int(np.count_nonzero(labels)),
                        "latency_s": 0.0,
                        "peak_vram_bytes": 0,
                        "sha256": sha256(output_path),
                        "status": "reused",
                    }
                )
                continue
        if predictor is None:
            predictor = load_predictor(cropformer_root, config, checkpoint)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("failed to read image: {}".format(image_path))
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        prediction = predictor(image)
        torch.cuda.synchronize()
        labels, scores = instance_id_map(prediction, args.confidence_threshold)
        temporary_path = output_directory / ("." + Path(image_path).stem + ".tmp.png")
        if not cv2.imwrite(str(temporary_path), labels):
            raise RuntimeError("failed to write mask: {}".format(temporary_path))
        temporary_path.replace(output_path)
        roundtrip = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
        if roundtrip is None or roundtrip.dtype != np.uint16:
            raise RuntimeError("CropFormer cache did not preserve uint16 IDs")
        records.append(
            {
                "frame_id": frame_id,
                "input": str(Path(image_path).resolve()),
                "output": str(output_path),
                "height": int(labels.shape[0]),
                "width": int(labels.shape[1]),
                "instances": int(len(scores)),
                "labeled_pixels": int(np.count_nonzero(labels)),
                "latency_s": time.perf_counter() - started,
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                "sha256": sha256(output_path),
                "status": "generated",
            }
        )

    cache_digest = hashlib.sha256()
    for record in records:
        cache_digest.update(Path(record["output"]).name.encode("utf-8"))
        cache_digest.update(bytes.fromhex(record["sha256"]))
    manifest = {
        "schema_version": 1,
        "entity_commit": subprocess.check_output(
            ["git", "-C", str(entity_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "config": str(config),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "confidence_threshold": args.confidence_threshold,
        "start": args.start,
        "end": args.end,
        "step": args.step,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"],
        "cuda_device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cache_sha256": cache_digest.hexdigest(),
        "records": records,
    }
    with (output_directory / "cropformer_manifest.json").open("w") as destination:
        json.dump(manifest, destination, indent=2, sort_keys=True)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
