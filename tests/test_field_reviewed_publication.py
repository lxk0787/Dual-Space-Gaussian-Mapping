import importlib.util
from pathlib import Path

import pytest

p = Path(__file__).resolve().parents[1]/'scripts/publish-field-reviewed-report.py'
s = importlib.util.spec_from_file_location('reviewed_publication', p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


def test_gt_eligibility_is_independent_of_predictions():
    result = m.gt_eligible({'no_gt': [0, 0, 0], 'gt': [3, 3, 3]})
    assert result['no_gt'] == {'eligible': False, 'gt_object_observations': 0}
    assert result['gt']['eligible']


@pytest.mark.parametrize('counts', [[1, 2], [], [-1], [True], [1.5]])
def test_gt_eligibility_rejects_mismatched_or_invalid_counts(counts):
    with pytest.raises(ValueError):
        m.gt_eligible({'scene': counts})
