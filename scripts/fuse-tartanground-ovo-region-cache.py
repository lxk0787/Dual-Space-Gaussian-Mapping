#!/usr/bin/env python3
"""Fuse frozen RADSeg, SAM2, and OVO region caches without rerunning models."""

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
from gmmapro.outdoor.mask_refinement import unpack_binary_masks
from gmmapro.outdoor.region_semantic_fusion import (
    RegionSemanticFusionConfig,
    fuse_radseg_ovo_regions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-cache", type=Path, required=True)
    parser.add_argument("--mask-cache", type=Path, required=True)
    parser.add_argument("--region-score-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/tartanground")
    )
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1125)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--minimum-predicted-iou", type=float, default=0.88)
    parser.add_argument("--minimum-stability", type=float, default=0.95)
    parser.add_argument("--radseg-secondary-scale", type=float, default=0.20)
    parser.add_argument("--ovo-exponent", type=float, default=0.50)
    parser.add_argument("--minimum-region-rank", type=float, default=0.10)
    parser.add_argument("--maximum-override-confidence", type=float, default=0.80)
    parser.add_argument("--output-confidence-scale", type=float, default=0.50)
    parser.add_argument("--erosion-pixels", type=int, default=0)
    parser.add_argument(
        "--output-evidence-top-k", type=int, choices=(1, 2), default=1
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(directory: Path) -> dict:
    files = sorted(directory.glob("*.npz"))
    digest = hashlib.sha256()
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        digest.update(path.name.encode("utf-8"))
        digest.update(str(size).encode("ascii"))
        digest.update(sha256(path).encode("ascii"))
    return {"files": len(files), "bytes": total, "sha256": digest.hexdigest()}


def update_confusion(matrix: np.ndarray, truth: np.ndarray, prediction: np.ndarray) -> None:
    class_count = len(matrix)
    valid = (
        (truth > 0)
        & (truth < class_count)
        & (prediction >= 0)
        & (prediction < class_count)
    )
    matrix += np.bincount(
        truth[valid].astype(np.int64) * class_count
        + prediction[valid].astype(np.int64),
        minlength=class_count * class_count,
    ).reshape(class_count, class_count)


def confusion_metrics(matrix: np.ndarray, class_names: tuple[str, ...]) -> dict:
    true_positive = np.diag(matrix)[1:].astype(np.float64)
    support = matrix[1:, :].sum(axis=1)
    false_negative = support - true_positive
    false_positive = matrix[:, 1:].sum(axis=0) - true_positive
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
            class_names[index + 1]: None if np.isnan(value) else float(value)
            for index, value in enumerate(iou)
        },
        "per_class_accuracy": {
            class_names[index + 1]: None if np.isnan(value) else float(value)
            for index, value in enumerate(accuracy)
        },
    }


def main() -> None:
    args = parse_args()
    semantic_manifest = json.loads(
        (args.semantic_cache / "manifest.json").read_text(encoding="utf-8")
    )
    mask_manifest = json.loads(
        (args.mask_cache / "manifest.json").read_text(encoding="utf-8")
    )
    score_manifest = json.loads(
        (args.region_score_cache / "manifest.json").read_text(encoding="utf-8")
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
    for name, manifest in (
        ("semantic", semantic_manifest),
        ("mask", mask_manifest),
        ("region score", score_manifest),
    ):
        if manifest.get("selected_frames") != frames:
            raise ValueError(f"{name} cache frames differ from requested frames")
        if manifest.get("class_names", list(dataset.class_names)) != list(
            dataset.class_names
        ):
            raise ValueError(f"{name} class vocabulary differs")
    config = RegionSemanticFusionConfig(
        minimum_predicted_iou=args.minimum_predicted_iou,
        minimum_stability=args.minimum_stability,
        radseg_secondary_scale=args.radseg_secondary_scale,
        ovo_exponent=args.ovo_exponent,
        minimum_region_rank=args.minimum_region_rank,
        maximum_override_confidence=args.maximum_override_confidence,
        output_confidence_scale=args.output_confidence_scale,
        erosion_pixels=args.erosion_pixels,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    class_count = len(dataset.class_names)
    native_confusion = np.zeros((class_count, class_count), np.int64)
    fused_confusion = np.zeros_like(native_confusion)
    totals = {
        "regions": 0,
        "accepted_regions": 0,
        "rejected_quality": 0,
        "rejected_support": 0,
        "rejected_evidence": 0,
        "candidate_pixels": 0,
        "changed_pixels": 0,
    }
    failures = []
    for frame in dataset:
        try:
            with np.load(
                args.semantic_cache / f"{frame.frame_id:06d}.npz"
            ) as semantic:
                labels = np.asarray(semantic["labels"], np.uint16)
                confidence = np.asarray(semantic["confidence"], np.float32)
                topk_labels = np.asarray(semantic["topk_labels"], np.uint16)
                topk_confidence = np.asarray(
                    semantic["topk_confidence"], np.float32
                )
            with np.load(args.mask_cache / f"{frame.frame_id:06d}.npz") as masks:
                binary_masks = unpack_binary_masks(
                    masks["packed_masks"], masks["mask_shape"]
                )
                predicted_iou = np.asarray(masks["predicted_iou"], np.float32)
                stability = np.asarray(masks["stability"], np.float32)
            with np.load(
                args.region_score_cache / f"{frame.frame_id:06d}.npz"
            ) as scores:
                class_scores = np.asarray(scores["class_scores"], np.float32)
            fused_labels, fused_confidence, statistics = fuse_radseg_ovo_regions(
                labels,
                confidence,
                topk_labels,
                topk_confidence,
                binary_masks,
                predicted_iou,
                stability,
                class_scores,
                config,
                valid_geometry=np.isfinite(frame.depth_m),
            )
            output_payload = {
                "labels": fused_labels,
                "confidence": fused_confidence,
            }
            if args.output_evidence_top_k == 2:
                changed = fused_labels != labels
                second_labels = np.asarray(topk_labels[..., 1], np.uint16).copy()
                second_confidence = np.asarray(
                    topk_confidence[..., 1], np.float32
                ).copy()
                # A region override is explicitly reversible: retain the
                # original dense label as the alternative instead of erasing
                # it.  Unchanged pixels retain the frozen RADSeg runner-up.
                second_labels[changed] = labels[changed]
                second_confidence[changed] = confidence[changed]
                duplicate = second_labels == fused_labels
                second_labels[duplicate] = 0
                second_confidence[duplicate] = 0.0
                output_payload["topk_labels"] = np.stack(
                    (fused_labels, second_labels), axis=2
                )
                output_payload["topk_confidence"] = np.stack(
                    (fused_confidence, second_confidence), axis=2
                )
            np.savez_compressed(
                args.output / f"{frame.frame_id:06d}.npz", **output_payload
            )
            update_confusion(native_confusion, frame.ground_truth_labels, labels)
            update_confusion(
                fused_confusion, frame.ground_truth_labels, fused_labels
            )
            for key in totals:
                totals[key] += statistics[key]
        except Exception as error:
            failures.append(
                {"frame_id": frame.frame_id, "error": f"{type(error).__name__}: {error}"}
            )
            raise
    native_metrics = confusion_metrics(native_confusion, dataset.class_names)
    fused_metrics = confusion_metrics(fused_confusion, dataset.class_names)
    manifest = {
        "schema_version": 1,
        "provider": "RADSeg x OVO low-dimensional region product-of-experts",
        "scene": args.scene,
        "sequence": args.sequence,
        "selected_frames": frames,
        "class_names": list(dataset.class_names),
        "semantic_evidence_top_k": args.output_evidence_top_k,
        "ground_truth_use": "Downtown development evaluation only; never read by fusion",
        "fusion_config": config.__dict__,
        "input_semantic_cache": {
            "path": str(args.semantic_cache),
            "fingerprint": fingerprint(args.semantic_cache),
            "manifest_sha256": sha256(args.semantic_cache / "manifest.json"),
        },
        "input_mask_cache": {
            "path": str(args.mask_cache),
            "manifest_sha256": sha256(args.mask_cache / "manifest.json"),
            "sam2_commit": mask_manifest["sam2_commit"],
        },
        "input_region_score_cache": {
            "path": str(args.region_score_cache),
            "fingerprint": fingerprint(args.region_score_cache),
            "manifest_sha256": sha256(args.region_score_cache / "manifest.json"),
            "ovo_commit": score_manifest["ovo_commit"],
        },
        "statistics": totals,
        "development_2d_metrics": {
            "native": native_metrics,
            "fused": fused_metrics,
            "delta": {
                key: fused_metrics[key] - native_metrics[key]
                for key in ("miou", "macc", "accuracy")
            },
        },
        "dense_features_persisted": False,
        "failures": failures,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["development_2d_metrics"], indent=2))


if __name__ == "__main__":
    main()
