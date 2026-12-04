"""Explicit metric values for a completely empty instance prediction."""

from __future__ import annotations

import numpy as np


def zero_instance_prediction_metrics(
    gt_labels: np.ndarray, minimum_region_size: int = 10
) -> dict[str, float | int]:
    labels = np.asarray(gt_labels)
    if minimum_region_size <= 0:
        raise ValueError("minimum_region_size must be positive")
    _, counts = np.unique(labels[labels > 0], return_counts=True)
    num_gt = int(np.count_nonzero(counts >= minimum_region_size))
    return {
        "instance_miou": 0.0,
        "instance_weighted_iou": 0.0,
        "instance_ap75": 0.0,
        "instance_ap50": 0.0,
        "instance_ap25": 0.0,
        "instance_mp75": 0.0,
        "instance_mp50": 0.0,
        "instance_mp25": 0.0,
        "instance_recall75": 0.0,
        "instance_recall50": 0.0,
        "instance_recall25": 0.0,
        "num_gt_instances": num_gt,
        "num_pred_instances": 0,
    }
