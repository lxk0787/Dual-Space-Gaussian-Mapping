import importlib.util
from pathlib import Path

import numpy as np
import pytest


def module():
    p=Path(__file__).resolve().parents[1]/'scripts/report-outdoor-road-confusions.py'
    spec=importlib.util.spec_from_file_location('road_confusions',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_orientation_unknown_and_fractional_mass_preserved():
    m=module();cm=np.array([[7.5,1.,1.5],[2.,6.,2.],[0.,0.,0.]])
    a,_=m.decompose(cm,[0,1],['road','car'],prediction_rows=False,unknown_indices=(2,))
    b,_=m.decompose(cm.T,[0,1],['road','car'],prediction_rows=True,unknown_indices=(2,))
    assert a==b
    assert a[0]['recall']==.75 and a[0]['unknown_fraction']==.15
    assert a[0]['wrong_known_fraction']==.1
    assert a[0]['tp']==7.5
    assert a[1]['top_confusions'][0]['pred_index']==0
    assert a[0]['top_false_positive_sources'][0]['gt_index']==1
    assert a[0]['top_false_positive_sources'][0]['mass']==2.


def test_missing_class_does_not_invent_recall():
    rows,_=module().decompose(np.zeros((2,2)),[0],['absent'],prediction_rows=False,unknown_indices=(1,))
    assert rows[0]['recall'] is None
    with pytest.raises(ValueError):module().decompose([[-1]], [0], ['x'],prediction_rows=False,unknown_indices=())
