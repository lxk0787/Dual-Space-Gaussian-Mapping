"""Class-agnostic 2D region refinement for outdoor semantic evidence.

The module consumes only low-dimensional class IDs/confidences and binary
masks. Image embeddings are neither accepted nor stored. High-quality mask
interiors may pool top-k evidence, while boundaries and high-confidence
contradictory pixels retain the native prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class MaskRefinementConfig:
    minimum_area: int = 64
    maximum_area_fraction: float = 0.50
    erosion_pixels: int = 2
    minimum_support_pixels: int = 32
    minimum_mask_purity: float = 0.82
    minimum_winner_margin: float = 0.18
    maximum_override_confidence: float = 0.70
    minimum_pixel_likelihood_ratio: float = 0.75
    top2_scale: float = 0.25
    minimum_predicted_iou: float = 0.88
    minimum_stability: float = 0.95

    def __post_init__(self) -> None:
        if self.minimum_area <= 0 or self.minimum_support_pixels <= 0:
            raise ValueError("mask support thresholds must be positive")
        if self.erosion_pixels < 0:
            raise ValueError("erosion_pixels must be non-negative")
        for value in (
            self.maximum_area_fraction,
            self.minimum_mask_purity,
            self.minimum_winner_margin,
            self.maximum_override_confidence,
            self.minimum_predicted_iou,
            self.minimum_stability,
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("mask refinement probabilities must be in [0, 1]")
        if self.minimum_pixel_likelihood_ratio < 0.0 or self.top2_scale < 0.0:
            raise ValueError("semantic evidence scales must be non-negative")


def pack_binary_masks(masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack ``N x H x W`` masks and return packed rows plus original shape."""
    masks = np.asarray(masks, bool)
    if masks.ndim != 3:
        raise ValueError("binary masks must have shape N x H x W")
    return (
        np.packbits(masks.reshape(len(masks), masks.shape[1] * masks.shape[2]), axis=1),
        np.asarray(masks.shape, np.int32),
    )


def unpack_binary_masks(packed: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Invert :func:`pack_binary_masks`, including non-byte-aligned images."""
    shape = tuple(int(value) for value in np.asarray(shape).reshape(-1))
    if len(shape) != 3 or any(value < 0 for value in shape):
        raise ValueError("invalid packed mask shape")
    packed = np.asarray(packed, np.uint8)
    if packed.ndim != 2 or len(packed) != shape[0]:
        raise ValueError("packed mask rows differ from shape")
    pixels = shape[1] * shape[2]
    unpacked = np.unpackbits(packed, axis=1, count=pixels)
    return unpacked.reshape(shape).astype(bool, copy=False)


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
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def refine_with_class_agnostic_masks(
    labels: np.ndarray,
    confidence: np.ndarray,
    masks: np.ndarray,
    predicted_iou: np.ndarray,
    stability: np.ndarray,
    config: MaskRefinementConfig,
    *,
    valid_geometry: Optional[np.ndarray] = None,
    topk_labels: Optional[np.ndarray] = None,
    topk_confidence: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Pool low-dimensional semantic evidence inside stable mask interiors.

    Masks are processed from small/high-quality to large/low-quality. A pixel
    can change at most once. The winner must be pure, have a runner-up margin,
    occur in that pixel's supplied top-k list, and not overwrite a
    high-confidence native label.
    """
    labels = np.asarray(labels, np.uint16)
    confidence = np.asarray(confidence, np.float32)
    masks = np.asarray(masks, bool)
    predicted_iou = np.asarray(predicted_iou, np.float32).reshape(-1)
    stability = np.asarray(stability, np.float32).reshape(-1)
    if labels.shape != confidence.shape or masks.shape[1:] != labels.shape:
        raise ValueError("semantic prediction and masks must share H x W")
    if len(masks) != len(predicted_iou) or len(masks) != len(stability):
        raise ValueError("mask quality arrays differ from mask count")
    if valid_geometry is None:
        valid_geometry = np.ones(labels.shape, bool)
    else:
        valid_geometry = np.asarray(valid_geometry, bool)
        if valid_geometry.shape != labels.shape:
            raise ValueError("valid_geometry shape differs")
    if (topk_labels is None) != (topk_confidence is None):
        raise ValueError("top-k labels and confidence must be supplied together")
    if topk_labels is None:
        topk_labels = labels[..., None]
        topk_confidence = confidence[..., None]
    else:
        topk_labels = np.asarray(topk_labels, np.uint16)
        topk_confidence = np.asarray(topk_confidence, np.float32)
        if (
            topk_labels.shape != topk_confidence.shape
            or topk_labels.shape[:2] != labels.shape
        ):
            raise ValueError("top-k semantic arrays must have shape H x W x K")

    refined_labels = labels.copy()
    refined_confidence = confidence.copy()
    changed = np.zeros(labels.shape, bool)
    image_area = labels.size
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    order = np.lexsort((-stability, -predicted_iou, areas))
    accepted_masks = 0
    rejected_quality = 0
    rejected_consensus = 0
    class_count = int(max(labels.max(initial=0), topk_labels.max(initial=0))) + 1
    for mask_index in order:
        area = int(areas[mask_index])
        if (
            area < config.minimum_area
            or area > config.maximum_area_fraction * image_area
            or predicted_iou[mask_index] < config.minimum_predicted_iou
            or stability[mask_index] < config.minimum_stability
        ):
            rejected_quality += 1
            continue
        support = _interior(masks[mask_index], config.erosion_pixels)
        support &= valid_geometry & (labels > 0)
        if np.count_nonzero(support) < config.minimum_support_pixels:
            rejected_quality += 1
            continue
        support_labels = topk_labels[support]
        support_confidence = topk_confidence[support].astype(np.float64)
        if support_confidence.shape[1] > 1:
            support_confidence[:, 1:] *= config.top2_scale
        evidence = np.bincount(
            support_labels.reshape(-1),
            weights=support_confidence.reshape(-1),
            minlength=class_count,
        ).astype(np.float64)
        evidence[0] = 0.0
        total = float(evidence.sum())
        if total <= 0.0:
            rejected_consensus += 1
            continue
        ranked = np.argsort(evidence, kind="stable")
        winner = int(ranked[-1])
        winner_evidence = float(evidence[winner])
        runner_up = float(evidence[ranked[-2]]) if len(ranked) > 1 else 0.0
        purity = winner_evidence / total
        margin = (winner_evidence - runner_up) / total
        if (
            purity < config.minimum_mask_purity
            or margin < config.minimum_winner_margin
        ):
            rejected_consensus += 1
            continue
        winner_likelihood = np.max(
            np.where(topk_labels == winner, topk_confidence, 0.0), axis=2
        )
        current_likelihood = np.max(
            np.where(topk_labels == labels[..., None], topk_confidence, 0.0),
            axis=2,
        )
        eligible = (
            support
            & ~changed
            & (labels != winner)
            & (confidence <= config.maximum_override_confidence)
            & (winner_likelihood > 0.0)
            & (
                winner_likelihood
                >= current_likelihood * config.minimum_pixel_likelihood_ratio
            )
        )
        if not np.any(eligible):
            continue
        mask_score = float(
            min(1.0, purity * predicted_iou[mask_index] * stability[mask_index])
        )
        refined_labels[eligible] = winner
        # Predicted-IoU/stability describe mask geometry, not class certainty.
        # Treat them as an evidential reliability discount on the semantic
        # likelihood; promoting every changed pixel to the mask-quality score
        # over-counts a small number of wrong regions during online fusion.
        refined_confidence[eligible] = (
            winner_likelihood[eligible] * mask_score
        ).astype(np.float32)
        changed[eligible] = True
        accepted_masks += 1
    return refined_labels, refined_confidence, {
        "masks": int(len(masks)),
        "accepted_masks": int(accepted_masks),
        "rejected_quality": int(rejected_quality),
        "rejected_consensus": int(rejected_consensus),
        "changed_pixels": int(np.count_nonzero(changed)),
    }
