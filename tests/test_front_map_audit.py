import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_paired_correctness_excludes_ignored_gt_but_not_unknown_prediction():
    path=Path(__file__).resolve().parents[1]/'scripts/audit-semantic-kitti-front-map.py'
    spec=importlib.util.spec_from_file_location('front_map_audit',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    result=m.paired_correctness([1,1,0,0,1],[1,0,1,0,1],[1,1,1,1,0],class_count=2)
    np.testing.assert_array_equal(result,[[1,1,1,1],[0,0,0,0]])
    with pytest.raises(ValueError):m.paired_correctness([1],[],[1])
