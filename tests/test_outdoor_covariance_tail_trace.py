import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/trace-outdoor-covariance-tail.py"


def load_module():
    spec = importlib.util.spec_from_file_location("covariance_tail_trace", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_unbiased_axis_bound_includes_trajectory_and_sample_correction():
    trace = load_module()
    assert trace.unbiased_axis_bound(80.0, 35.0, 1) is None
    assert np.isclose(
        trace.unbiased_axis_bound(80.0, 35.0, 14),
        195.0 * np.sqrt(14.0 / 13.0),
    )


def test_maximum_unprojected_radius_uses_pixel_centers():
    trace = load_module()
    depth = np.array([[2.0, np.nan], [0.0, 2.0]], dtype=np.float32)
    intrinsics = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    dataset = [[SimpleNamespace(geometry_views=(SimpleNamespace(
        depth_m=depth, intrinsics=intrinsics
    ),))]]
    radius, count = trace.maximum_unprojected_radius(dataset[0])
    assert count == 2
    assert np.isclose(radius, np.sqrt(6.0))
