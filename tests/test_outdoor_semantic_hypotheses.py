import numpy as np
import pytest

from gmmapro.outdoor import reversible_top2_hypotheses


def test_reversible_hypotheses_keep_disagreement_without_double_counting():
    primary = np.asarray([[1, 2], [0, 3]], np.uint16)
    alternative = np.asarray([[1, 1], [2, 0]], np.uint16)
    topk_labels, topk_confidence = reversible_top2_hypotheses(
        primary,
        np.full((2, 2), 0.6, np.float32),
        alternative,
        np.full((2, 2), 0.8, np.float32),
    )
    assert np.array_equal(topk_labels[..., 0], primary)
    assert np.array_equal(topk_labels[..., 1], [[0, 1], [2, 0]])
    assert np.array_equal(topk_confidence[..., 1] > 0, [[False, True], [True, False]])


def test_reversible_hypotheses_reject_shape_mismatch():
    with pytest.raises(ValueError, match="share H x W"):
        reversible_top2_hypotheses(
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
        )
