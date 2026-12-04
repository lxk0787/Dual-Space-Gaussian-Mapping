import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load_script():
    path = Path(__file__).resolve().parents[1] / 'scripts/replay-outdoor-native-geometry.py'
    spec = importlib.util.spec_from_file_location('native_geometry_replay', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_options_preserve_explicit_zero_false_and_frozen_defaults():
    module = load_script()
    options = module.native_options({'max_depth_m': 80., 'noise_threshold_m': 0.,
        'minimum_pixels': 14, 'preserve_details_far_objects': False})
    assert options['max_depth_m'] == 80.
    assert options['noise_threshold'] == 0.
    assert options['minimum_pixels'] == 14
    assert options['preserve_details_far_objects'] is False
    assert options['fusion_max_scale'] == 10.
    assert 'semantic' not in repr(options)


def test_component_tail_is_sorted_deterministically_and_reports_semi_axes():
    module = load_script()
    rows = [dict(component_id=key, measurement_count=14, mean=np.zeros(3),
        covariance=np.diag([.01, .01, 4.])) for key in [7, 3]]
    result = module.summarize_components(rows)
    assert result['max_axis_2sigma_m'] == 4.
    assert [row['component_id'] for row in result['tail']] == [3, 7]
    assert result['count_above_10m'] == 0
    assert result['negative_eigenvalue_count'] == 0
    assert module.summarize_components([])['count'] == 0


def test_invalid_covariance_is_not_silently_filtered():
    module = load_script()
    rows = [dict(component_id=3, measurement_count=14, mean=np.zeros(3),
        covariance=np.full((3, 3), np.nan))]
    with pytest.raises(ValueError, match='nonfinite'):
        module.summarize_components(rows)
