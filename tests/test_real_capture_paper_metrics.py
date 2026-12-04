import os
import numpy as np
import pytest
from gmmapro.real_capture.paper_metrics import file_inventory, scalar_query_field, summary


def test_serialization_inventory_counts_real_files_not_aliases(tmp_path):
    original = tmp_path/'a'; original.write_bytes(b'abc')
    alias = tmp_path/'b'; alias.symlink_to(original)
    hard = tmp_path/'c'; os.link(original, hard)
    other = tmp_path/'d'; other.write_bytes(b'12345')
    result = file_inventory(dict(core=[original, alias], extra=[hard, other]))
    assert result['group_bytes'] == dict(core=3, extra=5)
    assert result['unique_serialized_bytes'] == 8
    assert sum(r['counted'] for r in result['files']) == 2
    with pytest.raises(FileNotFoundError): file_inventory(dict(core=[tmp_path/'missing']))


def test_query_color_uses_sparse_mixture_never_free_or_unknown_features():
    features = np.array([[1., 0], [0, 1], [0, 0]])
    result = scalar_query_field([0, 2, 3, 4, 4], [0, 1, 2, 0], [1., 3, 1, 2],
                                [10, 20, 30], [10, 20, 30], features, [1., 0],
                                is_free=[False, False, True, False])
    assert result[0] == .25
    assert np.isnan(result[1:]).all()
    # Input feature table remains unchanged: rendering cannot change identity.
    np.testing.assert_array_equal(features, [[1., 0], [0, 1], [0, 0]])


@pytest.mark.parametrize('mass', [[-1.], [np.inf]])
def test_invalid_sparse_responsibilities_rejected(mass):
    with pytest.raises(ValueError):
        scalar_query_field([0, 1], [0], mass, [1], [1], [[1., 0]], [1., 0])


def test_timing_summary_does_not_discard_slow_or_failed_attempts():
    result = summary([1., 2, 300])
    assert result['n'] == 3 and result['mean'] == 101
    assert result['max'] == 300
    with pytest.raises(ValueError): summary([])
