import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("visible_audit", Path(__file__).parents[1] / "scripts/audit-outdoor-visible-evidence.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_correctness_transitions_orientation_ignore_and_all_outcomes():
    target = np.array([0, 19, 19, 19, 19, 2])
    original = np.array([1, 0, 0, 19, 19, 2])
    final = np.array([1, 0, 19, 0, 19, 2])
    counts = module.correctness_transitions(target, original, final)
    np.testing.assert_array_equal(counts[18], [[1, 1], [1, 1]])
    assert counts.sum() == 5
    assert counts[1, 1, 1] == 1
    for order in (np.arange(6)[::-1], np.array([2, 4, 0, 5, 3, 1])):
        np.testing.assert_array_equal(counts, module.correctness_transitions(target[order], original[order], final[order]))


@pytest.mark.parametrize("bad", [np.array([20]), np.array([-1]), np.array([1.]), np.array([[1]])])
def test_reject_invalid_official_ids(bad):
    with pytest.raises(ValueError):
        module.correctness_transitions(np.array([1]), bad, np.array([1]))


def test_class_ious_keep_car_first_and_unknown_last():
    confusion = np.zeros((20, 20), np.int64)
    confusion[0, 0] = 5  # car, official learning ID 1
    confusion[18, 18] = 3  # traffic-sign, official learning ID 19
    confusion[19, 18] = 7  # unknown prediction on a traffic-sign GT
    ious = module.official_class_ious({"confusion": confusion.tolist()})
    assert len(ious) == 19
    assert ious[0] == 1.
    assert ious[-1] == pytest.approx(.3)
    assert ious.mean() == pytest.approx(1.3/19)
