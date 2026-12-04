import numpy as np
import pytest
from gmmapro.evaluation.surface_error_audit import SurfaceErrorAudit, class_category_counts


def test_exhaustive_errors_and_correct_class_competition():
    xyz = np.array([[0,0,0], [.2,0,0], [2,0,0]])
    audit = SurfaceErrorAudit(xyz, np.array([1,2,1]), .5)
    query = np.array([[0,0,0], [0,0,0], [2,0,0], [4,0,0], [0,0,0]])
    gt = np.array([1,2,2,2,0])
    codes, predicted, _ = audit.classify(query, gt)
    assert codes.tolist() == [1,3,4,2,0]
    assert predicted.tolist() == [1,1,1,0,1]
    counts = class_category_counts(gt, codes)
    assert counts.sum() == 4
    assert counts[0].tolist() == [1,0,0,0]
    assert counts[1].tolist() == [0,1,1,1]


def test_empty_map_closed_radius_and_gt_does_not_change_predictions():
    audit = SurfaceErrorAudit(np.zeros((1,3)), np.array([1]), .5)
    xyz = np.array([[.5,0,0], [.50001,0,0]])
    a = audit.classify(xyz, np.array([1,1]))
    b = audit.classify(xyz, np.array([2,2]))
    assert a[0].tolist() == [1,2]
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    empty = SurfaceErrorAudit(np.empty((0,3)), np.empty(0,np.uint16), .5)
    assert empty.classify(xyz, np.array([1,1]))[0].tolist() == [2,2]


def test_invalid_labels_or_accounting_rejected():
    with pytest.raises(ValueError):
        SurfaceErrorAudit(np.zeros((1,3)), np.array([20]), .5)
    with pytest.raises(ValueError):
        class_category_counts(np.array([0]), np.array([1]))
