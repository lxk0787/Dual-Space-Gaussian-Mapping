import numpy as np
import pytest

from gmmapro.evaluation.outdoor_continuous import (
    occupancy_metrics,
    range_bin_masks,
    range_curve_summary,
    semantic_metrics_for_ids,
)


def test_range_bins_are_non_overlapping_and_half_open():
    bins = range_bin_masks(np.asarray([0, 9.9, 10, 39.9, 40, 79.9, 80]))
    assert [name for name, _ in bins] == ["0-10m", "10-20m", "20-40m", "40-80m"]
    membership = np.stack([mask for _, mask in bins])
    assert np.all(membership.sum(axis=0) <= 1)
    assert membership[:, -1].sum() == 0


def test_occupancy_metrics_reward_separated_free_and_occupied_support():
    perfect = occupancy_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert perfect["occupied_pr_auc"] == pytest.approx(1.0)
    assert perfect["occupied_roc_auc"] == pytest.approx(1.0)
    assert perfect["false_clearance_rate"] == pytest.approx(0.0)
    wrong = occupancy_metrics([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    assert wrong["occupied_roc_auc"] == pytest.approx(0.0)
    assert wrong["false_clearance_rate"] == pytest.approx(1.0)


def test_range_curve_reports_normalized_area_and_decline():
    result = range_curve_summary([0.8, 0.7, 0.5, 0.3])
    assert 0.3 < result["range_auc"] < 0.8
    assert result["degradation_per_10m"] < 0.0


def test_semantic_metrics_support_non_contiguous_official_ids():
    result = semantic_metrics_for_ids([7, 7, 26, 0], [7, 8, 26, 8], [7, 8, 26])
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["class_iou"][0] == pytest.approx(0.5)
    assert result["class_iou"][2] == pytest.approx(1.0)
