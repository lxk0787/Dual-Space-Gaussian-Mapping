#!/usr/bin/env python3
"""Generate an auditable low-dimensional RADSeg prediction cache.

Dense language-aligned features exist only while one frame is inferred.  The
cache contains class IDs and scalar confidence, never language embeddings, so
all map backends can consume byte-identical 2-D evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import types

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIGLIP2_MODEL_BLOB_SHA256 = (
    "11a61a2068800d5f4f35cb041c1fea25de86ce87725e4c97a9ed046d0b22c076"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--rayfronts-root", type=Path, required=True)
    parser.add_argument("--clean-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--end", type=int)
    parser.add_argument("--prompt-denoising-threshold", type=float)
    parser.add_argument("--prediction-threshold", type=float)
    parser.add_argument("--slide-crop", type=int)
    parser.add_argument("--semantic-evidence-top-k", type=int)
    parser.add_argument("--sam-refinement", action="store_true")
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--sam-coarse-threshold", type=float)
    parser.add_argument("--sam-minimal-area", type=int)
    parser.add_argument("--sam-mask-coefficient", type=float)
    parser.add_argument("--sam-iou-threshold", type=float)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()


def cache_fingerprint(directory: Path):
    paths = sorted(Path(directory).glob("*.npz"))
    digest = hashlib.sha256()
    total = 0
    for path in paths:
        size = path.stat().st_size
        total += size
        digest.update(path.name.encode("utf-8"))
        digest.update(str(size).encode("ascii"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return {"files": len(paths), "bytes": total, "sha256": digest.hexdigest()}


def radseg_prediction(probability, labels, top_k: int = 1):
    """Return validated uint16 IDs and confidence from RADSeg output tensors."""
    probability = np.asarray(probability)
    labels = np.asarray(labels)
    if probability.ndim != 3 or labels.ndim != 2:
        raise ValueError("expected CxHxW probabilities and HxW labels")
    if probability.shape[1:] != labels.shape:
        raise ValueError("RADSeg probability and label resolutions differ")
    if np.any(labels < 0) or np.any(labels >= probability.shape[0]):
        raise ValueError("RADSeg emitted an out-of-range class ID")
    if top_k <= 0 or top_k >= probability.shape[0]:
        raise ValueError("invalid RADSeg evidence top-k")
    confidence = np.take_along_axis(
        probability, labels[None].astype(np.int64), axis=0
    )[0]
    confidence = np.where(labels > 0, confidence, 0.0)
    class_probability = probability[1:]
    topk_labels = (
        np.argsort(-class_probability, axis=0, kind="stable")[:top_k] + 1
    )
    topk_confidence = np.take_along_axis(
        class_probability, topk_labels - 1, axis=0
    )
    topk_labels = np.moveaxis(topk_labels, 0, -1)
    topk_confidence = np.moveaxis(topk_confidence, 0, -1)
    ignored = labels == 0
    topk_confidence[ignored] = 0.0
    return (
        labels.astype(np.uint16),
        confidence.astype(np.float32),
        topk_labels.astype(np.uint16),
        topk_confidence.astype(np.float32),
    )


def main():
    args = parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(args.rayfronts_root.resolve()))

    # RayFronts imports its optional Rerun visualizer at package import time.
    # Cache generation is headless, and recent rerun-sdk wheels use Python
    # 3.9 collection annotations that fail in the pinned GMMap Python 3.8
    # environment.  Isolate that unused optional dependency without changing
    # RADSeg or any semantic inference code.
    if sys.version_info < (3, 9):
        sys.modules.setdefault("rerun", types.ModuleType("rerun"))

    import torch

    from gmmapro.outdoor import TartanGroundDataset, TartanGroundDatasetConfig
    from rayfronts.image_encoders.radseg import RADSegEncoder

    with args.config.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    frames = dict(config["frames"])
    if args.end is not None:
        frames["end"] = args.end
    segmentation = config["segmentation"]
    if segmentation.get("provider") != "radseg":
        raise ValueError("config segmentation.provider must be 'radseg'")
    evidence_top_k = int(
        args.semantic_evidence_top_k
        if args.semantic_evidence_top_k is not None
        else config["input"].get("semantic_evidence_top_k", 1)
    )
    prompt_denoising_threshold = float(
        args.prompt_denoising_threshold
        if args.prompt_denoising_threshold is not None
        else segmentation["prompt_denoising_threshold"]
    )
    prediction_threshold = float(
        args.prediction_threshold
        if args.prediction_threshold is not None
        else segmentation["prediction_threshold"]
    )
    slide_crop = int(
        args.slide_crop
        if args.slide_crop is not None
        else segmentation.get("slide_crop", 0)
    )
    sam_refinement = bool(
        args.sam_refinement or segmentation.get("sam_refinement", False)
    )
    sam_checkpoint = (
        args.sam_checkpoint
        if args.sam_checkpoint is not None
        else Path(segmentation.get("sam_checkpoint_path", ""))
    )
    sam_coarse_threshold = float(
        args.sam_coarse_threshold
        if args.sam_coarse_threshold is not None
        else segmentation.get("sam_coarse_threshold", 0.10)
    )
    sam_minimal_area = int(
        args.sam_minimal_area
        if args.sam_minimal_area is not None
        else segmentation.get("sam_minimal_area", 225)
    )
    sam_mask_coefficient = float(
        args.sam_mask_coefficient
        if args.sam_mask_coefficient is not None
        else segmentation.get("sam_mask_coefficient", 0.005)
    )
    sam_iou_threshold = float(
        args.sam_iou_threshold
        if args.sam_iou_threshold is not None
        else segmentation.get("sam_iou_threshold", 0.90)
    )
    if sam_refinement and not sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM refinement checkpoint is missing: {sam_checkpoint}")

    dataset = TartanGroundDataset(
        TartanGroundDatasetConfig(
            root=args.dataset_root,
            scene=args.scene,
            sequence=args.sequence,
            start=int(frames["start"]),
            end=int(frames["end"]),
            step=int(frames["step"]),
            max_depth_m=float(config["input"]["max_depth_m"]),
            cleaned_labels=args.clean_labels,
            output_resolution=tuple(config["input"]["resolution"]),
        )
    )
    seed = int(segmentation.get("seed", 17))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ``predict=True`` encodes many prompt templates during construction.
    # RayFronts' official evaluator constructs the encoder inside its
    # @torch.no_grad run method.  Preserve that detail here; otherwise one
    # autograd graph per class remains live and exhausts a 48 GiB GPU.
    with torch.inference_mode():
        encoder = RADSegEncoder(
            device="cuda",
            model_version=segmentation["model"],
            lang_model=segmentation["language_adaptor"],
            return_radio_features=True,
            compile=bool(segmentation.get("compile", False)),
            amp=bool(segmentation.get("amp", True)),
            predict=True,
            classes=list(dataset.class_names[1:]),
            text_query_mode="labels",
            prediction_thresh=prediction_threshold,
            prompt_denoising_thresh=prompt_denoising_threshold,
            scra_scaling=float(segmentation.get("scra_scaling", 10.0)),
            scga_scaling=float(segmentation.get("scga_scaling", 10.0)),
            slide_crop=slide_crop,
            slide_stride=int(segmentation.get("slide_stride", 224)),
            sam_refinement=sam_refinement,
            sam_ckpt=str(sam_checkpoint),
            coarse_thresh=sam_coarse_threshold,
            minimal_area=sam_minimal_area,
            sam_mask_coff=sam_mask_coefficient,
            sam_iou_thresh=sam_iou_threshold,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    selected_frames = []
    timings = []
    label_histogram = np.zeros(len(dataset.class_names), np.int64)
    with torch.inference_mode():
        for frame in dataset:
            image = (
                torch.from_numpy(np.asarray(frame.rgb))
                .to(encoder.device, dtype=torch.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
                / 255.0
            )
            started = time.perf_counter()
            probability, labels = encoder.encode_image_to_feat_map(
                image,
                orig_img_size=frame.depth_m.shape,
                return_preds=True,
                ignore_label=True,
            )
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
            output_labels, confidence, topk_labels, topk_confidence = radseg_prediction(
                probability.squeeze(0).float().cpu().numpy(),
                labels.squeeze(0).squeeze(0).cpu().numpy(),
                evidence_top_k,
            )
            np.savez_compressed(
                args.output / f"{frame.frame_id:06d}.npz",
                labels=output_labels,
                confidence=confidence,
                topk_labels=topk_labels,
                topk_confidence=topk_confidence,
            )
            selected_frames.append(frame.frame_id)
            label_histogram += np.bincount(
                output_labels.reshape(-1), minlength=len(dataset.class_names)
            )

    checkpoint = Path(segmentation["checkpoint_path"])
    siglip_blob = Path(segmentation["language_checkpoint_path"])
    if not checkpoint.is_file() or not siglip_blob.is_file():
        raise FileNotFoundError("resolved RADSeg checkpoint is missing")
    if siglip_blob.name != SIGLIP2_MODEL_BLOB_SHA256:
        raise ValueError("unexpected SigLIP2 blob identity")
    fingerprint = cache_fingerprint(args.output)
    manifest = {
        "schema_version": 1,
        "provider": "rayfronts_radseg_lowdim_frame_prediction",
        "dense_features_persisted": False,
        "semantic_evidence_top_k": evidence_top_k,
        "resolved_segmentation": {
            "prompt_denoising_threshold": prompt_denoising_threshold,
            "prediction_threshold": prediction_threshold,
            "slide_crop": slide_crop,
            "slide_stride": int(segmentation.get("slide_stride", 224)),
            "sam_refinement": sam_refinement,
            "sam_coarse_threshold": sam_coarse_threshold,
            "sam_minimal_area": sam_minimal_area,
            "sam_mask_coefficient": sam_mask_coefficient,
            "sam_iou_threshold": sam_iou_threshold,
        },
        "integration_commit": revision(PROJECT_ROOT),
        "rayfronts_commit": revision(args.rayfronts_root),
        "scene": args.scene,
        "sequence": args.sequence,
        "selected_frames": selected_frames,
        "class_names": list(dataset.class_names),
        "label_histogram": label_histogram.tolist(),
        "config_path": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "clean_label_sha256": sha256(args.clean_labels),
        "checkpoint": {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": sha256(checkpoint),
        },
        "language_checkpoint": {
            "path": str(siglip_blob),
            "bytes": siglip_blob.stat().st_size,
            "sha256": SIGLIP2_MODEL_BLOB_SHA256,
        },
        "sam_checkpoint": (
            {
                "path": str(sam_checkpoint),
                "bytes": sam_checkpoint.stat().st_size,
                "sha256": sha256(sam_checkpoint),
            }
            if sam_refinement
            else None
        ),
        "cache_fingerprint": fingerprint,
        "timing_s": {
            "mean": float(np.mean(timings)),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "gpu_physical_id": args.gpu,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
