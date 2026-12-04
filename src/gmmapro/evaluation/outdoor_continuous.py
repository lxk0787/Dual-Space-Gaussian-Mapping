"""Protocol utilities for continuous outdoor map and range evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np


DEFAULT_RANGE_BINS_M = (0.0, 10.0, 20.0, 40.0, 80.0)


def range_bin_masks(
    ranges_m: np.ndarray,
    edges_m: Sequence[float] = DEFAULT_RANGE_BINS_M,
) -> Tuple[Tuple[str, np.ndarray], ...]:
    ranges = np.asarray(ranges_m, np.float64).reshape(-1)
    edges = np.asarray(edges_m, np.float64)
    if len(edges) < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("range bins require at least two finite edges")
    if np.any(np.diff(edges) <= 0.0) or edges[0] < 0.0:
        raise ValueError("range-bin edges must be non-negative and increasing")
    return tuple(
        (
            f"{edges[index]:g}-{edges[index + 1]:g}m",
            np.isfinite(ranges)
            & (ranges >= edges[index])
            & (ranges < edges[index + 1]),
        )
        for index in range(len(edges) - 1)
    )


def _binary_average_precision(scores: np.ndarray, target: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    positive = target[order].astype(np.float64)
    count = int(np.count_nonzero(positive))
    if count == 0:
        return 0.0
    precision = np.cumsum(positive) / np.arange(1, len(positive) + 1)
    return float(np.sum(precision * positive) / count)


def _binary_roc_auc(scores: np.ndarray, target: np.ndarray) -> float:
    positive = np.flatnonzero(target)
    negative = np.flatnonzero(~target)
    if not len(positive) or not len(negative):
        return 0.0
    # Pairwise definition with half credit for ties is deterministic and
    # avoids a dependency on a particular sklearn version.
    sorted_scores = np.sort(scores[negative], kind="mergesort")
    lower = np.searchsorted(sorted_scores, scores[positive], side="left")
    upper = np.searchsorted(sorted_scores, scores[positive], side="right")
    return float(np.mean((lower + upper) * 0.5 / len(negative)))


def occupancy_metrics(
    occupancy_probability: np.ndarray,
    occupied_target: np.ndarray,
    *,
    threshold: float = 0.5,
) -> Dict[str, float]:
    probability = np.asarray(occupancy_probability, np.float64).reshape(-1)
    target = np.asarray(occupied_target, bool).reshape(-1)
    if len(probability) != len(target):
        raise ValueError("occupancy predictions and targets must align")
    valid = np.isfinite(probability)
    probability, target = probability[valid], target[valid]
    if not len(probability):
        return {
            "samples": 0,
            "occupied_pr_auc": 0.0,
            "occupied_roc_auc": 0.0,
            "occupied_recall": 0.0,
            "free_recall": 0.0,
            "false_clearance_rate": 0.0,
        }
    predicted = probability >= threshold
    occupied_count = max(int(np.count_nonzero(target)), 1)
    free_count = max(int(np.count_nonzero(~target)), 1)
    false_clearance = np.count_nonzero(~predicted & target) / occupied_count
    return {
        "samples": int(len(probability)),
        "occupied_pr_auc": _binary_average_precision(probability, target),
        "occupied_roc_auc": _binary_roc_auc(probability, target),
        "occupied_recall": float(np.count_nonzero(predicted & target) / occupied_count),
        "free_recall": float(np.count_nonzero(~predicted & ~target) / free_count),
        "false_clearance_rate": float(false_clearance),
    }


def semantic_metrics_for_ids(
    prediction: np.ndarray,
    target: np.ndarray,
    class_ids: Sequence[int],
) -> Dict[str, object]:
    """Class-balanced and frequency-weighted metrics for arbitrary label IDs."""
    prediction = np.asarray(prediction, np.int64).reshape(-1)
    target = np.asarray(target, np.int64).reshape(-1)
    classes = np.asarray(class_ids, np.int64)
    if prediction.shape != target.shape:
        raise ValueError("semantic prediction and target must align")
    if len(np.unique(classes)) != len(classes):
        raise ValueError("semantic class IDs must be unique")
    iou = np.full(len(classes), np.nan, np.float64)
    recall = np.full(len(classes), np.nan, np.float64)
    frequency = np.zeros(len(classes), np.float64)
    evaluated = np.isin(target, classes)
    total = max(int(np.count_nonzero(evaluated)), 1)
    for index, class_id in enumerate(classes):
        gt = target == class_id
        pred = prediction == class_id
        intersection = np.count_nonzero(gt & pred)
        union = np.count_nonzero((gt | pred) & evaluated)
        positives = np.count_nonzero(gt)
        if union:
            iou[index] = intersection / union
        if positives:
            recall[index] = intersection / positives
            frequency[index] = positives / total
    return {
        "miou": float(np.nanmean(iou)) if np.any(np.isfinite(iou)) else 0.0,
        "macc": float(np.nanmean(recall)) if np.any(np.isfinite(recall)) else 0.0,
        "frequency_weighted_iou": float(np.nansum(frequency * iou)),
        "accuracy": float(np.mean(prediction[evaluated] == target[evaluated])) if np.any(evaluated) else 0.0,
        "target_points": int(np.count_nonzero(evaluated)),
        "class_iou": iou.tolist(),
        "class_recall": recall.tolist(),
    }


def range_curve_summary(
    values: Sequence[float], edges_m: Sequence[float] = DEFAULT_RANGE_BINS_M
) -> Dict[str, float]:
    values = np.asarray(values, np.float64)
    edges = np.asarray(edges_m, np.float64)
    if len(values) != len(edges) - 1:
        raise ValueError("one range value is required per bin")
    centers = 0.5 * (edges[:-1] + edges[1:])
    valid = np.isfinite(values)
    if not np.any(valid):
        return {"range_auc": 0.0, "degradation_per_10m": 0.0}
    normalized_x = centers[valid] / edges[-1]
    if len(normalized_x) == 1:
        area = float(values[valid][0])
        slope = 0.0
    else:
        area = float(
            np.trapz(values[valid], normalized_x)
            / max(normalized_x[-1] - normalized_x[0], 1.0e-12)
        )
        slope = float(np.polyfit(centers[valid], values[valid], 1)[0] * 10.0)
    return {"range_auc": area, "degradation_per_10m": slope}
