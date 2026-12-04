from pathlib import Path
import importlib.util
import numpy as np
import pytest


def test_raw_lsq_denominator_is_not_fixed_vocabulary_and_inputs_unchanged():
    script=Path(__file__).resolve().parents[1]/"scripts/generate-outdoor-density-report.py"
    spec=importlib.util.spec_from_file_location("density_report",script)
    report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    # Two evaluated classes, last bin unknown. GT only class1; an unknown and
    # a class2 prediction each contribute false negatives to class1.
    confusion=np.array([[1,0,0],[1,0,0],[1,0,0]])
    copy=confusion.copy()
    audit=report.four_d_stop_lsq_audit(confusion)
    assert audit["union_positive_class_count_including_unknown"]==3
    assert audit["reproduced_raw_four_d_stop_lsq"]==pytest.approx(1/9)
    assert audit["fixed_class_lsq_diagnostic"]==pytest.approx(1/6)
    assert np.array_equal(confusion,copy)
    confusion[2,2]=1
    with pytest.raises(ValueError): report.four_d_stop_lsq_audit(confusion)
