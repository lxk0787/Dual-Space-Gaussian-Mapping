import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gmmapro.navigation.free_conic_splat import ConicFreeAtlas,FreeSplineEquations
from gmmapro.navigation.ground_splat_free import GroundFreeAtlas,install_ground_adapter,UPSTREAM
from gmmapro.navigation.ground_benchmark import FlatGroundDomain
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision


def data(obstacle=False):
    return (np.array([[1.8,0,.55]]) if obstacle else np.empty((0,3)),
            np.array([np.eye(3)*.1**2]) if obstacle else np.empty((0,3,3)),
            np.array([[0,0,.55]]),np.array([np.diag([4/9,1/9,.1])]),np.array([7]))


def test_full_domain_not_inscribed_box_and_no_expanded_ring_label_leak():
    args=data();new=ConicFreeAtlas(*args,[-5,-5,0],[5,5,3],height=.55)
    old=GroundFreeAtlas(*args,[-5,-5,0],[5,5,3])
    assert new.containing_segment([1.7,0,.55],[1.8,0,.55]) is not None
    assert old.containing_segment([1.7,0,.55],[1.8,0,.55]) is None
    occupied=ConicFreeAtlas(*data(True),[-5,-5,0],[5,5,3],height=.55)
    assert occupied.cells[0].obstacle_ids.tolist()==[0]
    assert occupied.containing_segment([1.7,0,.55],[1.8,0,.55]) is None
    assert occupied.containing_segment([0,0,.55],[0,0,.8]) is None


def test_conic_clipping_full_sphere_and_determinism():
    args=data(True);a=ConicFreeAtlas(*args,[-5,-5,0],[5,5,3],height=.55)
    c=a.cells[0];rng=np.random.default_rng(45);p=np.c_[rng.uniform(-2,2,(300,2)),np.full(300,.55)];p=p[c.contains(p)]
    check=SE3Collision(EllipsoidBody([.23]*3),args[0],args[1])
    assert all(check(np.r_[v,[0,0,0,1]]) for v in p)
    b=ConicFreeAtlas(*args,[-5,-5,0],[5,5,3],height=.55)
    assert a.fingerprint==b.fingerprint
    np.testing.assert_array_equal(a.cells[0].A,b.cells[0].A)


def test_invalid_occupied_geometry_is_not_silently_omitted():
    args=list(data(True));args[1]=np.full((1,3,3),np.nan)
    with pytest.raises(ValueError):ConicFreeAtlas(*args,[-5,-5,0],[5,5,3],height=.55)


def test_qp_cost_and_soc_with_official_matrices():
    pytest.importorskip('clarabel');torch=pytest.importorskip('torch');sys.path.insert(0,str(UPSTREAM))
    from splatplan.spline_utils import SplinePlanner
    domain=FlatGroundDomain(EllipsoidBody([.23]*3),[-5,-5,0],[5,5,3]);atlas=ConicFreeAtlas(*data(),domain.lo,domain.hi,height=.55)
    cell=atlas.cells[0];free=dict(component_ids=np.array([7]),means=np.array([[0,0,.55]]),covariances=np.array([np.diag([4/9,1/9,.1])]))
    spline=SplinePlanner(spline_deg=6,device='cpu');planner=SimpleNamespace(spline_planner=spline,
        get_polytope_from_outputs=lambda d:d['poly'],gsplat_voxel=SimpleNamespace(create_path=lambda a,b:None))
    eq=FreeSplineEquations(planner,atlas,dict(enabled=True),free,domain,metric_weight=.1,conic=True)
    A=torch.tensor(np.vstack([np.eye(3),-np.eye(3)]),dtype=torch.float32)
    b=torch.tensor([4.,4.,.55,4.,4.,-.55],dtype=torch.float32)
    eq.records[id(A)]=(A,b,cell)
    a=torch.tensor([-1.,.1,.55]);z=torch.tensor([1.,.1,.55]);coeff,ok=eq.calculate([(A,b)]*2,a,z)
    assert ok and eq.last['soc_constraints']==14 and eq.last['metric_segments']==2
    assert eq.last['cone_residual_max']<1e-6
    np.testing.assert_allclose(coeff[0,:,0],a.numpy(),atol=1e-6)
    np.testing.assert_allclose(coeff[-1,:,-1],z.numpy(),atol=1e-6)
    assert all(cell.contains(cp.T).all() for cp in coeff)


def test_zero_weight_without_cones_delegates_and_restores_skip_function():
    pytest.importorskip('clarabel');torch=pytest.importorskip('torch');sys.path.insert(0,str(UPSTREAM))
    import splatplan.splatplan as upstream
    from splatplan.spline_utils import SplinePlanner
    domain=FlatGroundDomain(EllipsoidBody([.23]*3),[-5,-5,0],[5,5,3]);atlas=ConicFreeAtlas(*data(),domain.lo,domain.hi,height=.55)
    planner=SimpleNamespace(spline_planner=SplinePlanner(device='cpu'),get_polytope_from_outputs=lambda d:d['poly'],gsplat_voxel=SimpleNamespace(create_path=lambda a,b:None))
    free=dict(component_ids=data()[4],means=data()[2],covariances=data()[3])
    eq=FreeSplineEquations(planner,atlas,dict(enabled=True),free,domain,metric_weight=0,conic=True)
    A=torch.tensor(np.vstack([np.eye(3),-np.eye(3)]),dtype=torch.float32);b=torch.ones(6)*4
    eq.records[id(A)]=(A,b,atlas.cells[0]);original=upstream.compute_segment_in_polytope
    with pytest.raises(RuntimeError):
        with eq.routing_context():
            assert not upstream.compute_segment_in_polytope(A,b,torch.tensor([[0,0,.55],[3,0,.55]]))
            raise RuntimeError('check context rollback')
    assert upstream.compute_segment_in_polytope is original
    eq.conic=False;a=torch.tensor([-1.,0,.55]);z=torch.tensor([1.,0,.55])
    result,ok=eq.calculate([(A,b)]*2,a,z)
    assert ok and eq.last['used_original_qp']
