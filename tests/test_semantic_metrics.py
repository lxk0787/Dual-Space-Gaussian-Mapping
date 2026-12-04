import numpy as np
import pytest

from gmmapro.evaluation.semantic_metrics import ovi_semantic_summary


def test_ovi_semantic_summary_matches_rayfronts_frequency_weighting():
    # GT class 9 is excluded. RayFronts f-mIoU includes background; invalid
    # prediction 8 maps to background. Accuracy excludes background.
    gt = np.asarray([0, 1, 1, 2, 2, 2, 9])
    predicted = np.asarray([1, 1, 2, 2, 8, 1, 9])
    result = ovi_semantic_summary(gt, predicted, [0, 1, 2])

    # class 0 IoU = 0/2; class 1 = 1/4; class 2 = 1/4. Frequencies 1/6,2/6,3/6.
    assert result["semantic_fmiou"] == pytest.approx(5 / 24)
    assert result["semantic_accuracy"] == pytest.approx(2 / 5)
    assert result["semantic_evaluated_vertices"] == 6


def test_ovi_semantic_summary_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shapes differ"):
        ovi_semantic_summary(np.zeros(2), np.zeros(3), [0, 1])


def test_ovi_semantic_summary_handles_no_evaluated_vertices():
    result = ovi_semantic_summary(np.full(3, 9), np.ones(3), [0, 1])
    assert result == {
        "semantic_fmiou": 0.0,
        "semantic_accuracy": 0.0,
        "semantic_evaluated_vertices": 0,
    }
