"""Supplemental one-to-one instance partition diagnostics.

The released OVI category-agnostic AP aliases are preserved unchanged.  These
diagnostics make fragmentation explicit and prevent multiple predictions from
being counted as independent true positives for one GT object.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .gmm_compression import fragmentation_merge_diagnostics


def _retained_ids(labels: np.ndarray, minimum_region_vertices: int):
    values, counts = np.unique(labels, return_counts=True)
    return np.asarray(
        [
            int(value)
            for value, count in zip(values, counts)
            if int(value) != 0 and int(count) >= minimum_region_vertices
        ],
        dtype=np.uint32,
    )


def instance_iou_matrix(
    gt_labels: np.ndarray,
    predicted_labels: np.ndarray,
    minimum_region_vertices: int = 10,
):
    gt = np.asarray(gt_labels, dtype=np.uint32).reshape(-1)
    predicted = np.asarray(predicted_labels, dtype=np.uint32).reshape(-1)
    if gt.shape != predicted.shape:
        raise ValueError("GT and predicted instance labels differ in shape")
    gt_ids = _retained_ids(gt, minimum_region_vertices)
    predicted_ids = _retained_ids(predicted, minimum_region_vertices)
    matrix = np.zeros((len(gt_ids), len(predicted_ids)), dtype=np.float64)
    gt_areas = {int(value): int(np.count_nonzero(gt == value)) for value in gt_ids}
    pred_areas = {
        int(value): int(np.count_nonzero(predicted == value)) for value in predicted_ids
    }
    pred_index = {int(value): index for index, value in enumerate(predicted_ids)}
    for gt_index, gt_id in enumerate(gt_ids):
        mask = gt == gt_id
        values, intersections = np.unique(predicted[mask], return_counts=True)
        for pred_id, intersection in zip(values, intersections):
            pred_id = int(pred_id)
            if pred_id == 0 or pred_id not in pred_index:
                continue
            union = gt_areas[int(gt_id)] + pred_areas[pred_id] - int(intersection)
            matrix[gt_index, pred_index[pred_id]] = int(intersection) / max(union, 1)
    return gt_ids, predicted_ids, matrix


def _maximum_cardinality_at_threshold(matrix: np.ndarray, threshold: float):
    if not matrix.size:
        return []
    valid = matrix >= float(threshold)
    # A valid edge dominates any IoU tie-break, so Hungarian maximizes match
    # cardinality first and total IoU second.
    score = valid.astype(np.float64) * 2.0 + matrix * 1.0e-3
    rows, columns = linear_sum_assignment(-score)
    return [
        (int(row), int(column), float(matrix[row, column]))
        for row, column in zip(rows, columns)
        if valid[row, column]
    ]


def instance_partition_diagnostics(
    gt_labels: np.ndarray,
    predicted_labels: np.ndarray,
    thresholds: Sequence[float] = (0.25, 0.50, 0.75),
    minimum_region_vertices: int = 10,
) -> Dict[str, object]:
    gt_ids, predicted_ids, matrix = instance_iou_matrix(
        gt_labels, predicted_labels, minimum_region_vertices
    )
    metrics = {}
    matches = {}
    for threshold in thresholds:
        pairs = _maximum_cardinality_at_threshold(matrix, float(threshold))
        count = len(pairs)
        precision = count / len(predicted_ids) if len(predicted_ids) else 0.0
        recall = count / len(gt_ids) if len(gt_ids) else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0
            else 0.0
        )
        suffix = str(int(round(float(threshold) * 100)))
        metrics["one_to_one_precision" + suffix] = float(precision)
        metrics["one_to_one_recall" + suffix] = float(recall)
        metrics["one_to_one_f1_" + suffix] = float(f1)
        matches[suffix] = [
            {
                "gt_instance": int(gt_ids[row]),
                "predicted_instance": int(predicted_ids[column]),
                "iou": iou,
            }
            for row, column, iou in pairs
        ]
    diagnostics = fragmentation_merge_diagnostics(gt_labels, predicted_labels)
    return {
        "definitions": {
            "one_to_one": (
                "maximum-cardinality bipartite matching at each IoU threshold; "
                "one prediction and one GT instance can each be used at most once"
            ),
            "multiple_gaussians_one_instance": (
                "all Gaussian components carrying the same object ID decode to one "
                "predicted mask and are therefore not instance fragments"
            ),
        },
        "num_gt_instances": int(len(gt_ids)),
        "num_predicted_instances": int(len(predicted_ids)),
        "metrics": metrics,
        "matches": matches,
        "fragmentation_merge": diagnostics,
    }
