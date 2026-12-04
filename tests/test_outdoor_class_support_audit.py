import importlib.util
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / 'scripts/audit-outdoor-class-support.py'
    spec = importlib.util.spec_from_file_location('class_support_audit', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_confusion_orientation_and_unknown():
    cm = np.array([[3, 2, 0], [1, 4, 0], [6, 0, 0]])
    rows = module().confusion_destinations(cm, ('a', 'b'), (10, 6))
    assert rows[0]['destinations'][0] == dict(predicted_class='unknown', count=6, fraction=.6)
    assert rows[0]['precision'] == .6
    assert rows[0]['prediction_gt_origins'][0] == dict(gt_class='a', count=3, fraction=.6)
    assert rows[1]['correct_query_count'] == 4
    with pytest.raises(ValueError, match='column totals'):
        module().confusion_destinations(cm.T, ('a', 'b'), (10, 6))


def test_empty_class_not_perfect_score():
    row = module().confusion_destinations(np.zeros((2, 2)), ('absent',), (0,))[0]
    assert row['gt_query_count'] == 0
    assert all(d['fraction'] is None for d in row['destinations'])
