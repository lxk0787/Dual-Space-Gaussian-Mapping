"""Executable demonstration: official continuous kernels need no voxel map."""
import importlib.util
from pathlib import Path
import pytest


def kernel():
    torch = pytest.importorskip('torch')
    path = Path('/data/external/navigation_references/splatnav/ellipsoids/intersection_utils.py')
    if not path.exists():
        pytest.skip('Pinned Splat-Nav source absent')
    spec = importlib.util.spec_from_file_location('official_intersections', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return torch, mod


def test_continuous_edge_hits_ellipsoid_despite_clear_endpoints():
    torch, mod = kernel()
    rot = torch.eye(3).repeat(2, 1, 1)
    axes = torch.tensor([[1., .5, .25], [1., .5, .25]])
    means = torch.tensor([[0., 0, 0], [0., 0, 0]])
    start, goal = torch.tensor([-2., 0, 0]), torch.tensor([2., 0, 0])
    parameter = torch.linspace(0, 1, 100)[1:-1].reshape(1, -1, 1)
    for point in [start, goal]:
        separated, _ = mod.gs_sphere_intersection_test(rot, axes, .12, means, point, parameter)
        assert separated.all()
    result = mod.compute_intersection_linear_motion(start, goal-start, rot, axes, means,
        S_B=.12, collision_type='sphere', mode='bisection', N=10)
    assert not result['is_not_intersect'].any()


def test_parallel_segment_with_robot_clearance_is_free_without_grid():
    torch, mod = kernel()
    rot = torch.eye(3).repeat(2, 1, 1)
    axes = torch.tensor([[1., .5, .25], [1., .5, .25]])
    means = torch.zeros(2, 3)
    result = mod.compute_intersection_linear_motion(torch.tensor([-2., 1., 0]),
        torch.tensor([4., 0, 0]), rot, axes, means, S_B=.12,
        collision_type='sphere', mode='bisection', N=10)
    assert result['is_not_intersect'].all()
