#!/usr/bin/env python3
"""Refine a frozen low-dimensional semantic cache with SAM2 mask interiors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.outdoor import TartanGroundDataset, TartanGroundDatasetConfig
from gmmapro.outdoor.mask_refinement import (
    MaskRefinementConfig,
    refine_with_class_agnostic_masks,
    unpack_binary_masks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-cache", type=Path, required=True)
    parser.add_argument("--mask-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/tartanground")
    )
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1125)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--minimum-mask-purity", type=float, default=0.82)
    parser.add_argument("--minimum-winner-margin", type=float, default=0.18)
    parser.add_argument("--maximum-override-confidence", type=float, default=0.70)
    parser.add_argument("--minimum-pixel-likelihood-ratio", type=float, default=0.75)
    parser.add_argument("--maximum-area-fraction", type=float, default=0.50)
    parser.add_argument("--top2-scale", type=float, default=0.0)
    parser.add_argument("--erosion-pixels", type=int, default=2)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(directory: Path) -> dict:
    files = sorted(path for path in directory.glob("*.npz") if path.is_file())
    digest = hashlib.sha256()
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        digest.update(path.name.encode("utf-8"))
        digest.update(str(size).encode("ascii"))
        digest.update(sha256(path).encode("ascii"))
    return {"files": len(files), "bytes": total, "sha256": digest.hexdigest()}


def update_confusion(
    matrix: np.ndarray, ground_truth: np.ndarray, prediction: np.ndarray
) -> None:
    class_count = len(matrix)
    valid = (
        (ground_truth > 0)
        & (ground_truth < class_count)
        & (prediction >= 0)
        & (prediction < class_count)
    )
    matrix += np.bincount(
        ground_truth[valid].astype(np.int64) * class_count
        + prediction[valid].astype(np.int64),
        minlength=class_count * class_count,
    ).reshape(class_count, class_count)


def confusion_metrics(matrix: np.ndarray, class_names: tuple[str, ...]) -> dict:
    true_positive = np.diag(matrix)[1:].astype(np.float64)
    false_negative = matrix[1:, :].sum(axis=1) - true_positive
    false_positive = matrix[:, 1:].sum(axis=0) - true_positive
    support = matrix[1:, :].sum(axis=1)
    union = true_positive + false_negative + false_positive
    iou = np.divide(
        true_positive,
        union,
        out=np.full_like(true_positive, np.nan),
        where=union > 0,
    )
    accuracy = np.divide(
        true_positive,
        support,
        out=np.full_like(true_positive, np.nan),
        where=support > 0,
    )
    return {
        "miou": float(np.nanmean(iou)),
        "macc": float(np.nanmean(accuracy)),
        "accuracy": float(true_positive.sum() / max(support.sum(), 1)),
        "per_class_iou": {
            class_names[index + 1]: (None if np.isnan(value) else float(value))
            for index, value in enumerate(iou)
        },
        "per_class_accuracy": {
            class_names[index + 1]: (None if np.isnan(value) else float(value))
            for index, value in enumerate(accuracy)
        },
    }


def main() -> None:
    args = parse_args()
    input_manifest = json.loads(
        (args.input_cache / "manifest.json").read_text(encoding="utf-8")
    )
    mask_manifest = json.loads(
        (args.mask_cache / "manifest.json").read_text(encoding="utf-8")
    )
    dataset = TartanGroundDataset(
        TartanGroundDatasetConfig(
            root=args.dataset_root,
            scene=args.scene,
            sequence=args.sequence,
            start=args.start,
            end=args.end,
            step=args.step,
            max_depth_m=100.0,
            output_resolution=(480, 640),
        )
    )
    frames = list(dataset.selected_indices())
    if input_manifest.get("selected_frames") != frames:
        raise ValueError("semantic cache frames differ from requested frames")
    if mask_manifest.get("selected_frames") != frames:
        raise ValueError("mask cache frames differ from requested frames")
    config = MaskRefinementConfig(
        minimum_mask_purity=args.minimum_mask_purity,
        minimum_winner_margin=args.minimum_winner_margin,
        maximum_override_confidence=args.maximum_override_confidence,
        minimum_pixel_likelihood_ratio=args.minimum_pixel_likelihood_ratio,
        maximum_area_fraction=args.maximum_area_fraction,
        top2_scale=args.top2_scale,
        erosion_pixels=args.erosion_pixels,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    class_count = len(dataset.class_names)
    native_confusion = np.zeros((class_count, class_count), np.int64)
    refined_confusion = np.zeros_like(native_confusion)
    totals = {
        "masks": 0,
        "accepted_masks": 0,
        "rejected_quality": 0,
        "rejected_consensus": 0,
        "changed_pixels": 0,
    }
    failures = []
    for frame in dataset:
        try:
            with np.load(args.input_cache / f"{frame.frame_id:06d}.npz") as semantic:
                labels = np.asarray(semantic["labels"], np.uint16)
                confidence = np.asarray(semantic["confidence"], np.float32)
                topk_labels = np.asarray(semantic["topk_labels"], np.uint16)
                topk_confidence = np.asarray(
                    semantic["topk_confidence"], np.float32
                )
            with np.load(args.mask_cache / f"{frame.frame_id:06d}.npz") as masks:
                binary = unpack_binary_masks(
                    masks["packed_masks"], masks["mask_shape"]
                )
                predicted_iou = masks["predicted_iou"]
                stability = masks["stability"]
            refined_labels, refined_confidence, statistics = (
                refine_with_class_agnostic_masks(
                    labels,
                    confidence,
                    binary,
                    predicted_iou,
                    stability,
                    config,
                    valid_geometry=np.isfinite(frame.depth_m),
                    topk_labels=topk_labels,
                    topk_confidence=topk_confidence,
                )
            )
            np.savez_compressed(
                args.output / f"{frame.frame_id:06d}.npz",
                labels=refined_labels,
                confidence=refined_confidence,
            )
            update_confusion(native_confusion, frame.ground_truth_labels, labels)
            update_confusion(
                refined_confusion, frame.ground_truth_labels, refined_labels
            )
            for key in totals:
                totals[key] += statistics[key]
        except Exception as error:
            failures.append(
                {
                    "frame_id": frame.frame_id,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            raise
    native_metrics = confusion_metrics(native_confusion, dataset.class_names)
    refined_metrics = confusion_metrics(refined_confusion, dataset.class_names)
    manifest = {
        "schema_version": 1,
        "provider": "RADSeg low-dimensional labels + class-agnostic SAM2 interior consensus",
        "scene": args.scene,
        "sequence": args.sequence,
        "selected_frames": frames,
        "class_names": list(dataset.class_names),
        "semantic_evidence_top_k": 1,
        "ground_truth_use": "development evaluation only; never read by refinement",
        "refinement_config": config.__dict__,
        "input_semantic_cache": {
            "path": str(args.input_cache),
            "fingerprint": fingerprint(args.input_cache),
            "manifest_sha256": sha256(args.input_cache / "manifest.json"),
        },
        "input_mask_cache": {
            "path": str(args.mask_cache),
            "manifest_sha256": sha256(args.mask_cache / "manifest.json"),
            "sam2_commit": mask_manifest["sam2_commit"],
            "checkpoint": mask_manifest["checkpoint"],
        },
        "statistics": totals,
        "development_2d_metrics": {
            "native": native_metrics,
            "refined": refined_metrics,
            "delta": {
                key: refined_metrics[key] - native_metrics[key]
                for key in ("miou", "macc", "accuracy")
            },
        },
        "dense_features_persisted": False,
        "failures": failures,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
