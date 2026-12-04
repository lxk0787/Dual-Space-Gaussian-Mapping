import numpy as np
import pytest

from gmmapro.outdoor.field_support import GeometrySnapshot, EllipsoidSupportIndex


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('budget', [1, 128])
def test_coherent_query_exact_including_fallback_and_shuffle(threads, budget):
    rng = np.random.default_rng(47)
    cov = np.array([np.diag([1., .02, .1])] * 130)
    snap = GeometrySnapshot(0, np.arange(1, 131), rng.normal(size=(130, 3)), cov)
    index = EllipsoidSupportIndex(snap, engine='native')
    for points in (rng.normal(size=(301, 3)), np.empty((0, 3)), np.zeros((17, 3)), [[1e6, 1e6, 1e6]]):
        a = index.native.query_values(points, threads)
        b = index.native.query_values_coherent(points, threads, block_size=16, candidate_budget=budget)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)
    with pytest.raises(RuntimeError, match='memory budget'):
        index.native.query_values_coherent(np.zeros((30, 3)), threads, 1)
    with pytest.raises(ValueError):
        index.native.query_values_coherent([[float('nan'), 0, 0]])
    with pytest.raises(ValueError):
        index.native.query_values_coherent([[0, 0, 0]], block_size=0)


def test_roundoff_aabb_and_finite_sigma_boundary():
    snap = GeometrySnapshot(0, [1], [[0, 0, 0]], [np.eye(3)])
    index = EllipsoidSupportIndex(snap, engine='native')
    radius = 3. * np.sqrt(1. + 1e-5)
    points = np.array([[radius, 0, 0], [np.nextafter(radius, 4.), 0, 0], [0, 0, 0]])
    for a, b in zip(index.native.query_values(points), index.native.query_values_coherent(points)):
        np.testing.assert_array_equal(a, b)
