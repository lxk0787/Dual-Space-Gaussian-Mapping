import numpy as np
import pytest
from gmmapro.evaluation.matched_export import common_grid_surface


def test_permutation_and_joint_tie_and_unknown():
    xyz = np.array([[.1, 0, 0], [.11, 0, 0], [.12, 0, 0], [.13, 0, 0], [1, 0, 0]])
    labels = np.array([2, 2, 1, 1, 0])
    ids = np.array([4, 4, 8, 8, 0])
    a = common_grid_surface(xyz, labels, ids)
    b = common_grid_surface(xyz[::-1], labels[::-1], ids[::-1])
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert a['labels'].tolist() == [1, 0]
    assert a['instance_ids'].tolist() == [8, 0]


def test_no_interpolation_or_voxel_expansion():
    r = common_grid_surface(np.array([[0., 0, 0], [4., 0, 0]]), np.array([1, 2]))
    assert len(r['xyz']) == 2
    np.testing.assert_array_equal(r['xyz'][:, 0], [0, 4])


def test_round_even_matches_official_grid():
    r = common_grid_surface(np.array([[-.25, 0, 0], [.25, 0, 0], [.75, 0, 0]]), np.array([1, 1, 2]))
    np.testing.assert_array_equal(r['xyz'][:, 0], [0, 1])


def test_idempotent():
    r = common_grid_surface(np.random.RandomState(0).randn(100, 3), np.ones(100, np.int64))
    rr = common_grid_surface(**r)
    for key in r:
        np.testing.assert_array_equal(r[key], rr[key])


def test_semantics_independent_of_instance_fragmentation():
    xyz=np.zeros((7,3));labels=np.array([1,1,1,1,2,2,2]);ids=np.array([10,10,11,11,20,20,20])
    semantic_only=common_grid_surface(xyz,labels)
    native=common_grid_surface(xyz,labels,ids)
    assert native['labels'].tolist()==semantic_only['labels'].tolist()==[1]
    assert native['instance_ids'].tolist()==[10]
    # Reproduce and identify the flaw in the preliminary joint-mode adapter.
    assert common_grid_surface(xyz,labels,ids,vote_policy='joint_mode')['labels'].tolist()==[2]


@pytest.mark.parametrize('spacing', [0, -1, float('nan')])
def test_invalid_spacing(spacing):
    with pytest.raises(ValueError):
        common_grid_surface(np.zeros((1, 3)), np.ones(1, np.int64), spacing_m=spacing)
