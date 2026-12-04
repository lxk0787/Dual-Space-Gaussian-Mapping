"""Low-dimensional product-of-experts fusion for outdoor object regions.

The fusion deliberately separates geometry from semantics.  SAM-style masks
provide a class-agnostic support region, RADSeg contributes dense top-k class
evidence, and OVO contributes one class-score vector per region.  Dense image
or language embeddings are neither accepted nor returned by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class RegionSemanticFusionConfig:
    minimum_area: int = 64
    maximum_area_fraction: float = 1.0
    erosion_pixels: int = 0
    minimum_support_pixels: int = 32
    minimum_predicted_iou: float = 0.88
    minimum_stability: float = 0.95
    radseg_secondary_scale: float = 0.20
    ovo_exponent: float = 0.50
    minimum_region_rank: float = 0.10
    maximum_override_confidence: float = 0.80
    output_confidence_scale: float = 0.50

    def __post_init__(self) -> None:
        if self.minimum_area <= 0 or self.minimum_support_pixels <= 0:
            raise ValueError("region support thresholds must be positive")
        if self.erosion_pixels < 0:
            raise ValueError("erosion_pixels must be non-negative")
        for value in (
            self.maximum_area_fraction,
            self.minimum_predicted_iou,
            self.minimum_stability,
            self.maximum_override_confidence,
            self.output_confidence_scale,
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("region fusion probabilities must be in [0, 1]")
        if self.radseg_secondary_scale < 0.0:
            raise ValueError("radseg_secondary_scale must be non-negative")
        if self.ovo_exponent < 0.0 or self.minimum_region_rank < 0.0:
            raise ValueError("region fusion ranks must be non-negative")


def _interior(mask: np.ndarray, erosion_pixels: int) -> np.ndarray:
    if erosion_pixels == 0:
        return np.asarray(mask, bool)
    radius = int(erosion_pixels)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.erode(
        np.asarray(mask, np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def fuse_radseg_ovo_regions(
    labels: np.ndarray,
    confidence: np.ndarray,
    topk_labels: np.ndarray,
    topk_confidence: np.ndarray,
    masks: np.ndarray,
    predicted_iou: np.ndarray,
    stability: np.ndarray,
    ovo_class_scores: np.ndarray,
    config: RegionSemanticFusionConfig,
    *,
    valid_geometry: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Fuse dense and region evidence through a bounded product of experts.

    RADSeg evidence is pooled inside each region.  It is multiplied by the
    OVO score raised to ``ovo_exponent``; therefore OVO can disambiguate a
    region but cannot introduce a class for which RADSeg supplied no regional
    evidence.  Overlapping masks compete by a quality-weighted normalized
    winner margin.  Native high-confidence pixels are never overwritten.
    """
    labels = np.asarray(labels, np.uint16)
    confidence = np.asarray(confidence, np.float32)
    topk_labels = np.asarray(topk_labels, np.uint16)
    topk_confidence = np.asarray(topk_confidence, np.float32)
    masks = np.asarray(masks, bool)
    predicted_iou = np.asarray(predicted_iou, np.float32).reshape(-1)
    stability = np.asarray(stability, np.float32).reshape(-1)
    ovo_class_scores = np.asarray(ovo_class_scores, np.float32)
    if labels.shape != confidence.shape:
        raise ValueError("labels and confidence must share H x W")
    if (
        topk_labels.shape != topk_confidence.shape
        or topk_labels.ndim != 3
        or topk_labels.shape[:2] != labels.shape
    ):
        raise ValueError("top-k evidence must have shape H x W x K")
    if masks.ndim != 3 or masks.shape[1:] != labels.shape:
        raise ValueError("masks must have shape N x H x W")
    if not (
        len(masks)
        == len(predicted_iou)
        == len(stability)
        == len(ovo_class_scores)
    ):
        raise ValueError("region arrays differ in length")
    class_count = ovo_class_scores.shape[1] + 1
    if ovo_class_scores.ndim != 2 or class_count <= 1:
        raise ValueError("OVO scores must have shape N x (C - 1)")
    if np.any(topk_labels >= class_count):
        raise ValueError("top-k label lies outside OVO class vocabulary")
    if valid_geometry is None:
        valid_geometry = np.ones(labels.shape, bool)
    else:
        valid_geometry = np.asarray(valid_geometry, bool)
        if valid_geometry.shape != labels.shape:
            raise ValueError("valid_geometry shape differs")

    candidate_label = np.zeros(labels.shape, np.uint16)
    candidate_rank = np.zeros(labels.shape, np.float32)
    candidate_confidence = np.zeros(labels.shape, np.float32)
    image_area = labels.size
    accepted_regions = 0
    rejected_quality = 0
    rejected_support = 0
    rejected_evidence = 0
    # Input order is the deterministic tie break: an equal-ranked later mask
    # cannot overwrite an earlier candidate because comparison is strict.
    for mask_index, raw_mask in enumerate(masks):
        area = int(np.count_nonzero(raw_mask))
        if (
            area < config.minimum_area
            or area > config.maximum_area_fraction * image_area
            or predicted_iou[mask_index] < config.minimum_predicted_iou
            or stability[mask_index] < config.minimum_stability
        ):
            rejected_quality += 1
            continue
        support = _interior(raw_mask, config.erosion_pixels)
        support &= valid_geometry & (labels > 0)
        if np.count_nonzero(support) < config.minimum_support_pixels:
            rejected_support += 1
            continue
        support_labels = topk_labels[support]
        support_weights = topk_confidence[support].astype(np.float64)
        if support_weights.shape[1] > 1:
            support_weights[:, 1:] *= config.radseg_secondary_scale
        radseg_evidence = np.bincount(
            support_labels.reshape(-1),
            weights=support_weights.reshape(-1),
            minlength=class_count,
        ).astype(np.float64)
        radseg_evidence[0] = 0.0
        total_radseg = float(radseg_evidence.sum())
        if total_radseg <= 0.0:
            rejected_evidence += 1
            continue
        radseg_probability = radseg_evidence / total_radseg
        ovo_probability = np.maximum(ovo_class_scores[mask_index], 1.0e-6)
        combined = radseg_probability[1:] * np.power(
            ovo_probability, config.ovo_exponent
        )
        total_combined = float(combined.sum())
        if total_combined <= 0.0:
            rejected_evidence += 1
            continue
        order = np.argsort(combined, kind="stable")
        winner_offset = int(order[-1])
        winner = winner_offset + 1
        winner_probability = float(combined[winner_offset] / total_combined)
        runner_probability = (
            float(combined[order[-2]] / total_combined)
            if len(order) > 1
            else 0.0
        )
        quality = float(predicted_iou[mask_index] * stability[mask_index])
        rank = quality * winner_probability * max(
            winner_probability - runner_probability, 0.0
        )
        if rank < config.minimum_region_rank:
            rejected_evidence += 1
            continue
        # The geometric mean is calibrated as semantic agreement between the
        # two experts.  SAM quality discounts spatial reliability; the scale
        # controls how strongly changed pixels enter temporal map fusion.
        semantic_confidence = quality * np.sqrt(
            float(radseg_probability[winner])
            * float(ovo_probability[winner_offset])
        )
        semantic_confidence = float(
            np.clip(
                semantic_confidence * config.output_confidence_scale,
                0.0,
                1.0,
            )
        )
        take = support & (rank > candidate_rank)
        candidate_label[take] = winner
        candidate_rank[take] = rank
        candidate_confidence[take] = semantic_confidence
        accepted_regions += 1

    changed = (
        (candidate_label > 0)
        & (candidate_label != labels)
        & (confidence <= config.maximum_override_confidence)
    )
    fused_labels = labels.copy()
    fused_confidence = confidence.copy()
    fused_labels[changed] = candidate_label[changed]
    fused_confidence[changed] = candidate_confidence[changed]
    return fused_labels, fused_confidence, {
        "regions": int(len(masks)),
        "accepted_regions": int(accepted_regions),
        "rejected_quality": int(rejected_quality),
        "rejected_support": int(rejected_support),
        "rejected_evidence": int(rejected_evidence),
        "candidate_pixels": int(np.count_nonzero(candidate_label)),
        "changed_pixels": int(np.count_nonzero(changed)),
    }
