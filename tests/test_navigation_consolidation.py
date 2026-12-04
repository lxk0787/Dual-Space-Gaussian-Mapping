import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope='module')
def reporter():
    path = Path(__file__).resolve().parents[1]/'scripts/consolidate-navigation-results.py'
    spec = importlib.util.spec_from_file_location('navigation_consolidation', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('error,solver,success,expected', [
    (None, True, True, 'success'),
    ("ValueError('endpoint_occupied_or_outside')", False, False, 'endpoint'),
    ("ValueError('endpoint_connector_blocked')", False, False, 'endpoint'),
    ("ValueError('no_grid_path')", False, False, 'connectivity'),
    ("TimeoutError('common 30s query budget')", False, False, 'timeout'),
    (None, False, False, 'optimizer'),
    (None, True, False, 'validation'),
    ("RuntimeError('unclassified')", False, False, 'other'),
])
def test_first_failed_stage(reporter, error, solver, success, expected):
    assert reporter.stage(dict(error=error, solver_success=solver, success=success)) == expected


def test_preserve_missing_values_and_reject_metric_drift(reporter):
    assert reporter.flatten({'x': {'mean': None, 'n': 0}}) == {'x.mean': None, 'x.n': 0}
    reporter.assert_same_summary({'rate': .3, 'missing': None}, {'rate': .3, 'missing': None})
    with pytest.raises(AssertionError):
        reporter.assert_same_summary({'rate': .4}, {'rate': .3})
    with pytest.raises(AssertionError):
        reporter.assert_same_summary({'missing': 0}, {'missing': None})


def test_flat_csv_retains_all_fields(reporter, tmp_path):
    import csv
    path = tmp_path/'table.csv'
    reporter.write_csv(path, [{'scene': 'a', 'error': 'no,path'}, {'scene': 'b', 'metric': .4}])
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]['error'] == 'no,path'
    assert rows[0]['metric'] == ''
    assert rows[1]['metric'] == '0.4'
