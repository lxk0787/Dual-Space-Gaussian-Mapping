import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gmmapro.evaluation.semantic_kitti import semantic_metrics_from_confusion

spec = importlib.util.spec_from_file_location("graph_report", Path(__file__).parents[1] / "scripts/generate-outdoor-v39-graph-report.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_report_keeps_unknown_false_negatives_and_separates_accuracy_conventions():
    confusion = np.zeros((20, 20), np.int64)
    confusion[0, 0] = 2
    confusion[1, 0] = 1
    confusion[19, 0] = 7
    summary = semantic_metrics_from_confusion(confusion, class_count=19)
    actual = module.semantic_brief(summary)
    assert actual["fixed19_miou"] == pytest.approx(.2/19)
    assert actual["accuracy_all_valid_gt"] == .2
    assert actual["api_accuracy_nonignored_predictions"] == pytest.approx(2/3)
    assert actual["unlabeled"] == .7
    assert actual["valid_points"] == 10


def test_report_rejects_differently_filtered_confusion():
    summary = semantic_metrics_from_confusion(np.eye(19), class_count=19)
    with pytest.raises(ValueError, match="LAST unknown"):
        module.semantic_brief(summary)
