#!/usr/bin/env python3
"""Generate frame-aligned, low-dimensional RADSeg evidence for Replica."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import types

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OVI = ROOT / "third_party" / "OVI-MAP"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _topk(probability, prediction, top_k):
    probability = np.asarray(probability, np.float32)
    prediction = np.asarray(prediction, np.uint16)
    foreground = probability[1:]
    indices = np.argsort(-foreground, axis=0, kind="stable")[:top_k]
    confidence = np.take_along_axis(foreground, indices, axis=0)
    labels = np.moveaxis(indices + 1, 0, -1).astype(np.uint16)
    confidence = np.moveaxis(confidence, 0, -1).astype(np.float32)
    confidence[prediction == 0] = 0.0
    return labels, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/Replica"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rayfronts-root", type=Path,
                        default=Path("/data/external/RayFronts"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=2000)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--prompt-denoising-threshold", type=float, default=0.5)
    parser.add_argument("--prediction-threshold", type=float, default=0.0)
    parser.add_argument("--slide-crop", type=int, default=0)
    args = parser.parse_args()
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TORCH_HOME", "/checkpoints/torch-hub")
    sys.path.insert(0, str(args.rayfronts_root.resolve()))
    sys.path.insert(0, str(OVI))
    sys.path.insert(0, str(OVI / "scripts"))
    if sys.version_info < (3, 9):
        sys.modules.setdefault("rerun", types.ModuleType("rerun"))

    import torch
    from rayfronts.image_encoders.radseg import RADSegEncoder
    # Importing OVI's full loader/evaluation stack pulls in h5py, Open3D and
    # other mapping-only dependencies.  RADSeg cache generation needs neither;
    # keep this frontend runnable in RayFronts' newer Python environment.
    from utils.semantic_const import REPLICA_51

    semantic_names = list(REPLICA_51)
    class_names = ["background"] + semantic_names
    scene_root = args.data_root / args.scene
    result_root = scene_root / "results"
    selected = list(range(args.start, args.end, args.step))
    missing = [
        frame_id for frame_id in selected
        if not (result_root / f"frame{frame_id:06d}.jpg").is_file()
        or not (result_root / f"depth{frame_id:06d}.png").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Replica selected frames are missing: {missing[:8]}")
    seed = 17
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with torch.inference_mode():
        encoder = RADSegEncoder(
            device="cuda", model_version="c-radio_v3-b", lang_model="siglip2",
            return_radio_features=True, compile=False, amp=True, predict=True,
            # RADSeg inserts ignore/background as channel zero when requested;
            # prompting it again as a semantic class would shift every Replica
            # label by one.
            classes=semantic_names, text_query_mode="labels",
            prediction_thresh=args.prediction_threshold,
            prompt_denoising_thresh=args.prompt_denoising_threshold,
            scra_scaling=10.0, scga_scaling=10.0,
            slide_crop=args.slide_crop, slide_stride=224,
            sam_refinement=False,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    timings = []
    encoder_input_sizes = set()
    for frame_id in selected:
        rgb = cv2.imread(
            str(result_root / f"frame{frame_id:06d}.jpg"),
            cv2.IMREAD_COLOR,
        )
        depth = cv2.imread(
            str(result_root / f"depth{frame_id:06d}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        if rgb is None or depth is None:
            raise RuntimeError(f"Replica image read failed at frame {frame_id}")
        if rgb.shape[:2] != depth.shape:
            raise ValueError(
                f"Replica RGB/depth shape mismatch at frame {frame_id}: "
                f"{rgb.shape[:2]} != {depth.shape}"
            )
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(
            encoder.device, dtype=torch.float32
        ) / 255.0
        supported = encoder.get_nearest_size(*image.shape[-2:])
        if hasattr(supported, "height"):
            encoder_size = (int(supported.height), int(supported.width))
        else:
            encoder_size = (int(supported[0]), int(supported[1]))
        encoder_input_sizes.add(encoder_size)
        if tuple(image.shape[-2:]) != encoder_size:
            image = torch.nn.functional.interpolate(
                image, size=encoder_size, mode="bilinear",
                align_corners=False, antialias=True,
            )
        started = time.perf_counter()
        with torch.inference_mode():
            probability, prediction = encoder.encode_image_to_feat_map(
                image, orig_img_size=depth.shape,
                return_preds=True, ignore_label=True,
            )
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - started)
        probability = probability[0].float().cpu().numpy()
        prediction = prediction[0, 0].cpu().numpy().astype(np.uint16)
        topk_labels, topk_confidence = _topk(
            probability, prediction, args.top_k
        )
        np.savez_compressed(
            args.output / f"{frame_id:06d}.npz",
            labels=prediction,
            topk_labels=topk_labels,
            topk_confidence=topk_confidence,
        )
    files = sorted(args.output.glob("*.npz"))
    manifest = {
        "schema_version": 1,
        "provider": "official RayFronts RADSeg low-dimensional cache",
        "scene": args.scene,
        "selected_frames": selected,
        "class_names": list(class_names),
        "top_k": args.top_k,
        "model": "c-radio_v3-b",
        "language_adaptor": "siglip2",
        "scra_scaling": 10.0,
        "scga_scaling": 10.0,
        "slide_crop": args.slide_crop,
        "encoder_input_sizes": [list(value) for value in sorted(encoder_input_sizes)],
        "prediction_output_size": "native depth/RGB resolution",
        "prompt_denoising_threshold": args.prompt_denoising_threshold,
        "prediction_threshold": args.prediction_threshold,
        "dense_features_persisted": False,
        "gpu_physical_id": args.gpu,
        "timing_s": {
            "mean": float(np.mean(timings)),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        },
        "files": len(files),
        "bytes": int(sum(path.stat().st_size for path in files)),
        "file_sha256": {path.name: _sha256(path) for path in files},
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in manifest.items()
                      if key != "file_sha256"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
