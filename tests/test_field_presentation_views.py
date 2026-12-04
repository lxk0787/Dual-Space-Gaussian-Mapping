import importlib.util
from pathlib import Path

import numpy as np
import pytest

p = Path(__file__).resolve().parents[1]/'scripts/render-field-presentation-views.py'
s = importlib.util.spec_from_file_location('presentation_views', p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


def test_projection_uses_geometry_and_preserves_axis_directions():
    points = np.array([[0., -3., 0.], [100., -4., 200.]])
    assert m.plane_axes(points) == (0, 2)
    np.testing.assert_array_equal(points[:, m.plane_axes(points)], [[0, 0], [100, 200]])
    assert m.plane_axes([[0, 0, 0], [1, 1, 1]]) == (0, 1)
    assert m.packet_axes([{'query_xyz': points}]) == (0, 2)


def test_projection_rejects_empty_geometry():
    with pytest.raises(ValueError):
        m.plane_axes(np.zeros((0, 3)))


def test_off_taxonomy_prediction_has_explicit_fallback_color():
    assert m.label_colors([1, 25], {1: 'blue'}) == ['blue', (.2, .2, .2, 1.)]
