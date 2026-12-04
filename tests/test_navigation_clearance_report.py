import importlib.util
from pathlib import Path
import pytest
import numpy as np


def test_budget_success_and_directness_include_failed_requests():
    path = Path(__file__).resolve().parents[1]/'scripts/report-free-clearance-navigation.py'
    spec = importlib.util.spec_from_file_location('clearance_report_test', path)
    report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
    def row(success, seconds, arc):
        return dict(scene='test', method='test', seed=0, task=0, success=success,
            solver_success=True, model_success=success, query_s=seconds,
            path_length_m=arc, straight_distance_m=1., details={}, equations={}, phases={},
            quality=dict(arc_length_m=arc, sampled_surface_clearance_min_m=.015))
    result = report.stats([row(True, .2, 2.), row(False, .1, 1.)])
    assert result['success_rate'] == .5
    assert result['success_weighted_directness'] == pytest.approx(.25)
    assert result['budget_success']['0.1'] == 0.
    assert result['budget_success']['0.25'] == .5
    assert result['physical_with_sampled_clearance']['0.01'] == .5
    assert result['physical_with_sampled_clearance']['0.02'] == 0.
    assert result['matrix_bytes_mean'] is None


def test_geometric_curvature_is_scale_and_translation_correct():
    path = Path(__file__).resolve().parents[1]/'scripts/report-free-clearance-navigation.py'
    spec = importlib.util.spec_from_file_location('clearance_geometry_test', path)
    report = importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
    cp = np.array([[[0., 0., 0.], [.5, 0., 0.], [1., 1., 0.]]])
    a = report.geometric_turning(cp, None)
    b = report.geometric_turning(cp*3+np.array([4., -2., 10.]), None)
    assert a['total_turn_rad'] > 0
    assert b['total_turn_rad'] == pytest.approx(a['total_turn_rad'], rel=1e-12)
    assert b['curvature_energy_per_m'] == pytest.approx(a['curvature_energy_per_m']/3, rel=1e-12)
    poly = report.geometric_turning(None, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert poly['total_turn_rad'] == pytest.approx(np.pi/2)
    assert poly['curvature_energy_per_m'] is None
