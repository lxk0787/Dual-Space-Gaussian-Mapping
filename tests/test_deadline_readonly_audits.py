"""Read-only diagnostic helpers must not normalize away scientific changes."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_output_namespace_is_removed(tmp_path):
    module = load_script('audit-kitti360-exact-performance')
    payload = {'perImageScores': {str(tmp_path / 'predictions/frame1.label'): {'iou': .25}},
               'meanIoU': .4, 'classScores': {'unknown': float('nan')}}
    normalized = module.normalize_per_image_paths(payload, tmp_path)
    assert normalized['perImageScores'] == {'predictions/frame1.label': {'iou': .25}}
    assert normalized['meanIoU'] == .4
    assert np.isnan(normalized['classScores']['unknown'])
    assert str(tmp_path / 'predictions/frame1.label') in payload['perImageScores']


def test_namespace_audit_rejects_unrelated_output_root(tmp_path):
    module = load_script('audit-kitti360-exact-performance')
    with pytest.raises(ValueError, match='unexpected'):
        module.normalize_per_image_paths({'perImageScores': {'/unrelated/frame.label': 1}}, tmp_path)


def test_continuous_audit_covariance_order_and_moments():
    module = load_script('audit-outdoor-continuous-semantic-query')
    covariance = module.covariance_from_upper([[4, .2, .3, 5, .4, 6]])[0]
    expected = np.array([[4, .2, .3], [.2, 5, .4], [.3, .4, 6]])
    np.testing.assert_array_equal(covariance, expected)
    mean = np.array([12., -3., 2.])
    coordinate_sum, outer_sum = module._moment(3., mean, covariance)
    np.testing.assert_allclose(coordinate_sum / 3., mean)
    np.testing.assert_allclose(outer_sum / 3. - np.outer(mean, mean), covariance)


def test_continuous_audit_never_queries_free_components():
    module = load_script('audit-outdoor-continuous-semantic-query')
    native = module._FrozenComponents([{'component_id': 2, 'is_free': False}])
    assert native.query_components([-1]*3, [1]*3, False) == []
    assert native.query_components([-1]*3, [1]*3, True)[0]['component_id'] == 2
