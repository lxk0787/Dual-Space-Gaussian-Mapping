import sys
from types import SimpleNamespace
import numpy as np
import pytest
from gmmapro.navigation.ground_splat_free import UPSTREAM
from gmmapro.navigation.sparse_free_spline import official_sparse_matrices, clearance_hinges, SparseFreeSplineEquations


def upstream():
    pytest.importorskip('clarabel')
    torch = pytest.importorskip('torch')
    sys.path.insert(0, str(UPSTREAM))
    from splatplan.spline_utils import SplinePlanner, get_qp_matrices
    return torch, SplinePlanner, get_qp_matrices


@pytest.mark.parametrize('n,degree', [(2, 3), (3, 6), (7, 6)])
def test_sparse_matrix_entries_exactly_match_pinned_official(n, degree):
    torch, SplinePlanner, reference = upstream()
    spline = SplinePlanner(spline_deg=degree, device='cpu')
    rng = np.random.default_rng(72)
    polys = [(torch.tensor(rng.normal(size=(m, 3)), dtype=torch.float32),
              torch.tensor(rng.uniform(1, 5, m), dtype=torch.float32)) for m in range(6, 6+n)]
    a = torch.tensor([.1, -.2, .55]); b = torch.tensor([2., 1., .55])
    basis = [[spline.time_pts[key]]*n for key in
             ['time_pts', 'd_time_pts', 'dd_time_pts', 'ddd_time_pts', 'dddd_time_pts']]
    expected = reference(*basis, polys, a, b, 'cpu')
    actual = official_sparse_matrices(spline.time_pts, polys, a, b)
    for ref, got in zip(expected, actual):
        got = got.toarray() if hasattr(got, 'toarray') else got
        np.testing.assert_array_equal(got, ref.numpy())


def test_hinges_have_correct_sign_scaling_and_never_alter_hard_planes():
    A = np.array([[2., 0, 0], [-1., 0, 0], [0, 0, 0]])
    b = np.array([2., 1., 0.]); old = A.copy()
    H, hb, alpha = clearance_hinges([(A, b)], {id(A): ([0, 1, 2], np.zeros(3))}, 6, .1, 100.)
    z = np.zeros(21); z[:7] = .95
    violation = np.maximum(H@z-hb, 0)
    assert sorted(set(np.round(violation, 8))) == [0., .05]
    assert alpha@violation**2 == pytest.approx(.125)
    np.testing.assert_array_equal(A, old)
    H0, _, alpha0 = clearance_hinges([(A, b)], {}, 6, .1, 100.)
    assert H0.shape == (0, 21) and len(alpha0) == 0
    with pytest.raises(ValueError):
        clearance_hinges([(A, b)], {}, 6, -.1, 1.)


def test_clearance_moves_trajectory_without_relaxing_collision_or_endpoints():
    torch, SplinePlanner, _ = upstream()
    from gmmapro.navigation.ground_benchmark import FlatGroundDomain
    from gmmapro.navigation.se3_body import EllipsoidBody
    from gmmapro.navigation.free_conic_splat import ConicFreeAtlas
    spline = SplinePlanner(spline_deg=6, device='cpu')
    planner = SimpleNamespace(spline_planner=spline,
        get_polytope_from_outputs=lambda data: data['poly'],
        gsplat_voxel=SimpleNamespace(create_path=lambda a, b: None))
    domain = FlatGroundDomain(EllipsoidBody([.23]*3), [-5, -5, 0], [5, 5, 3])
    atlas = ConicFreeAtlas(np.empty((0, 3)), np.empty((0, 3, 3)),
        np.empty((0, 3)), np.empty((0, 3, 3)), np.empty(0, int), domain.lo, domain.hi, height=.55)
    free = dict(component_ids=[], means=[], covariances=[])
    eq = SparseFreeSplineEquations(planner, atlas, dict(enabled=True), free, domain,
                                  clearance_margin=.1, clearance_weight=0.)
    A = torch.tensor([[0., 1, 0], [0, -1., 0], [1., 0, 0], [-1., 0, 0], [0, 0, 1.], [0, 0, -1.]])
    b = torch.tensor([.01, 2., 3., 3., .55, -.55])
    eq.occupied_planes[id(A)] = ([0], np.array([0, 0, .55]))
    a = torch.tensor([-1., 0, .55]); end = torch.tensor([1., 0, .55])
    old, ok = eq.calculate([(A, b)]*2, a, end); assert ok
    eq.clearance_weight = 100.
    new, ok = eq.calculate([(A, b)]*2, a, end); assert ok
    assert new[:, 1, :].mean() < old[:, 1, :].mean()-.02
    for cp in new:
        assert np.max(A.numpy()@cp-b.numpy()[:, None]) < 1e-6
    np.testing.assert_allclose(new[0, :, 0], a.numpy(), atol=1e-6)
    np.testing.assert_allclose(new[-1, :, -1], end.numpy(), atol=1e-6)
    assert eq.last['clearance_auxiliaries'] == 14
    assert eq.last['equality_residual_max'] < 1e-6


def test_invalid_or_empty_sparse_inputs():
    with pytest.raises(ValueError):
        official_sparse_matrices({}, [], [0]*3, [1]*3)
