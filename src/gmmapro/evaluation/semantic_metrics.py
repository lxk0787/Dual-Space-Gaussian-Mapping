"""Supplemental semantic metrics used by the controlled map evaluations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def ovi_semantic_summary(
    gt_labels: np.ndarray,
    predicted_labels: np.ndarray,
    valid_ids: Sequence[int],
) -> dict[str, float | int]:
    """Return RayFronts-style f-mIoU on an OVI-labelled evaluation surface.

    RayFronts computes per-class IoU over every aligned surface point, weights
    it by ``(tp + fn) / sum(tp + fn)``, and therefore includes class 0 in
    f-mIoU when background GT is present.  Its accuracy alone excludes class 0.
    Replica IDs are sparse rather than ``0..C-1``, so this implementation loops
    over ``valid_ids`` while otherwise preserving that exact definition.
    """
    gt = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    predicted = np.asarray(predicted_labels, dtype=np.int64).reshape(-1)
    if gt.shape != predicted.shape:
        raise ValueError(
            f"GT and prediction shapes differ: {gt.shape} != {predicted.shape}"
        )

    class_ids = np.asarray([int(label_id) for label_id in valid_ids], dtype=np.int64)
    evaluated = np.isin(gt, class_ids)
    gt = gt[evaluated]
    predicted = predicted[evaluated].copy()
    if gt.size == 0:
        return {
            "semantic_fmiou": 0.0,
            "semantic_accuracy": 0.0,
            "semantic_evaluated_vertices": 0,
        }

    predicted[~np.isin(predicted, class_ids)] = 0
    weighted_iou = 0.0
    for label_id in class_ids:
        gt_class = gt == label_id
        support = int(np.count_nonzero(gt_class))
        if support == 0:
            continue
        predicted_class = predicted == label_id
        intersection = int(np.count_nonzero(gt_class & predicted_class))
        union = int(np.count_nonzero(gt_class | predicted_class))
        iou = intersection / union if union else 0.0
        weighted_iou += support / gt.size * iou

    foreground = gt != 0
    return {
        "semantic_fmiou": float(weighted_iou),
        "semantic_accuracy": float(
            np.count_nonzero(gt[foreground] == predicted[foreground])
            / max(1, np.count_nonzero(foreground))
        ),
        "semantic_evaluated_vertices": int(gt.size),
    }
