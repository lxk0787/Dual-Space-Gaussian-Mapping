import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest


def load():
    path = Path(__file__).resolve().parents[1]/'scripts/summarize-navigation-comparison.py'
    spec = importlib.util.spec_from_file_location('summary_only', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_goal_metric_does_not_confuse_rejected_path_with_endpoint_failure():
    module = load()
    blob = json.dumps(dict(success=False, endpoint_errors_m=[1e-7, 2e-7]), indent=2).encode()
    error, success = module.endpoint(blob, 'splat_ground', None)
    assert error == 2e-7 and not success
    blob = json.dumps(dict(success=False, path=[[0, 0, 0], [1, 2, 3]])).encode()
    error, success = module.endpoint(blob, 'ground_rrt_uncapped', dict(goal=[1, 2, 3]))
    assert error == 0 and not success
    with pytest.raises(ValueError):
        module.endpoint(b'{}', 'splat_ground', None)


def test_scene_interval_is_deterministic_and_not_pooled_vertex_weighted():
    module = load()
    assert module.interval([1., 2., 3.]) == module.interval([1., 2., 3.])
    assert module.interval([1., 2., 3.])['mean'] == 2.
    assert module.interval([0.]*30)['ci95'] == [0., 0.]
