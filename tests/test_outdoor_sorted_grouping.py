import math

import numpy as np
import pytest

from gmmapro.outdoor.semantic_map import _unique_sorted_rows


@pytest.mark.parametrize('dtype', [np.int64, np.uint64])
@pytest.mark.parametrize('count', [0, 1, 7000])
def test_sorted_grouping_is_exact_including_moment_accumulation(dtype, count):
    rng = np.random.RandomState(71)
    rows = rng.randint(0, 9, (count, 5)).astype(dtype)
    if dtype == np.uint64:
        rows[:, 0] += np.uint64(2**63)
    else:
        rows[:, 0] -= 20
    order = np.lexsort(tuple(rows[:, i] for i in reversed(range(5))))
    rows = rows[order]
    unique, inverse = _unique_sorted_rows(rows)
    expected, expected_inverse = np.unique(rows, axis=0, return_inverse=True)
    np.testing.assert_array_equal(unique, expected)
    np.testing.assert_array_equal(inverse, expected_inverse)
    # Bincount input order must not be changed by the optimization.
    weights = rng.rand(count)
    np.testing.assert_array_equal(np.bincount(inverse, weights=weights),
                                  np.bincount(expected_inverse, weights=weights))


def test_scalar_norm_and_cells_preserve_exact_numpy_reference_at_boundaries():
    rng = np.random.RandomState(72)
    vectors = np.r_[rng.randn(1000, 3), [[0., 0., 0.], [0.8, 0., 0.]]]
    for vector in vectors:
        assert math.sqrt(float(vector.dot(vector))) == float(np.linalg.norm(vector))
    values = np.r_[np.arange(-20., 20.), np.nextafter(np.arange(-20., 20.), np.inf),
                   np.nextafter(np.arange(-20., 20.), -np.inf)]
    for cell in (.1, .5, .8, 1.0):
        np.testing.assert_array_equal([math.floor(float(v) / cell) for v in values],
                                      np.floor(values / cell).astype(np.int64))


def test_sorted_grouping_requires_matrix():
    with pytest.raises(ValueError, match='sorted rows'):
        _unique_sorted_rows(np.arange(5))
