import numpy as np
import pytest

from gmmapro.evaluation.zero_prediction import zero_instance_prediction_metrics


def test_empty_prediction_metrics_keep_eligible_ground_truth_count():
    labels = np.asarray([0] * 3 + [1] * 10 + [2] * 9 + [3] * 14)
    metrics = zero_instance_prediction_metrics(labels)
    assert metrics["num_gt_instances"] == 2
    assert metrics["num_pred_instances"] == 0
    for name, value in metrics.items():
        if name not in {"num_gt_instances", "num_pred_instances"}:
            assert value == 0.0


def test_empty_prediction_metrics_validate_region_size():
    with pytest.raises(ValueError):
        zero_instance_prediction_metrics(np.zeros(3), minimum_region_size=0)
