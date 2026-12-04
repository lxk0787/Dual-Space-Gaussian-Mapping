import numpy as np
import pytest
from gmmapro.real_capture.measured_stairs import MeasuredStepDomain,MeasuredStepRoadmap,StepPolicy
from gmmapro.real_capture.ground_surface import SurfaceDomain,IndexedCollision
from gmmapro.navigation.se3_body import EllipsoidBody


def state(p):return np.r_[p,[0,0,0,1]]


def domain(centers,**kw):
    return MeasuredStepDomain(EllipsoidBody([.05]*3),[-3]*3,[3]*3,centers,
        view_counts=np.full(len(centers),3),**kw)


def test_measured_step_connects_small_rise_without_erasing_occupied_treads():
    centers=np.array([[0,0,.4],[.4,0,.6],[.8,0,.8]])
    d=domain(centers);base=SurfaceDomain(d.body,d.lo,d.hi,centers)
    assert not base.segment(state(centers[0]),state(centers[-1]))
    assert len(d.step_pairs)==2 and d.segment(state(centers[0]),state(centers[-1]))
    # Actual occupied treads remain obstacles; the body is above them.
    q=np.tile(np.diag([.2**2,.15**2,.01**2]),(3,1,1))
    c=IndexedCollision(d.body,centers-[0,0,.4],q)
    path=MeasuredStepRoadmap(d,c).route(centers[0],centers[-1])
    assert all(c(state(a),state(b)) for a,b in zip(path[:-1],path[1:]))
    assert d.manifest['collision_obstacles_removed']==0


def test_tilted_prism_is_not_its_enclosing_aabb_in_all_interfaces():
    d=domain([[0,0,0],[.4,0,.2]])
    outside=np.array([.2,0,-.1])
    assert np.all(outside>=d.region_lower[-1]) and np.all(outside<=d.region_upper[-1])
    assert not d(state(outside)) and not d.intervals(state(outside),state(outside))
    assert not d.control_hull_supported(np.tile(state(outside),(7,1)))
    with pytest.raises(ValueError):d.region_for(outside,outside)
    poses=np.array([state([0,0,0]),state([.4,0,.2])]);split,planes=d.split_support_route(poses)
    for a,b,(A,rhs) in zip(split[:-1],split[1:],planes):assert np.all(A@np.array([a[:3],b[:3]]).T<=rhs[:,None]+1e-8)
    assert any(np.count_nonzero(abs(A[:,2])>.1)>0 and np.any((abs(A[:,0])>.1)&(abs(A[:,2])>.1)) for A,b in planes)


@pytest.mark.parametrize('centers',[
    [[0,0,0],[.4,0,1.]],[[0,0,0],[1.,0,.2]],[[0,0,0],[.2,0,.23]]])
def test_large_rise_unobserved_gap_and_excessive_slope_are_rejected(centers):
    d=domain(centers)
    assert not len(d.step_pairs)


def test_wall_still_blocks_and_view_evidence_is_required():
    centers=np.array([[0,0,.4],[.4,0,.6]])
    d=domain(centers);c=IndexedCollision(d.body,[[.2,0,.5]],[np.diag([.04,.16,1.])])
    with pytest.raises(ValueError):MeasuredStepRoadmap(d,c).route(centers[0],centers[1])
    d2=MeasuredStepDomain(d.body,d.lo,d.hi,centers,view_counts=[3,1]);assert not len(d2.step_pairs)


def test_deterministic_halfspace_queries_and_interval_coverage():
    centers=np.array([[0,0,0],[.4,0,.2],[.8,0,.4]]);a,b=domain(centers),domain(centers)
    np.testing.assert_array_equal(a.region_A,b.region_A);np.testing.assert_array_equal(a.region_b,b.region_b)
    rng=np.random.default_rng(43)
    for _ in range(100):
        x=rng.uniform([-.1,-.1,-.1],[.9,.1,.5]);y=x+rng.normal(size=3)*.04
        if a.segment(state(x),state(y)):
            assert all(a(state(x+(y-x)*t)) for t in np.linspace(0,1,101))
    with pytest.raises(ValueError):StepPolicy(maximum_rise_m=float('nan'))


def test_interior_overlap_splitting_survives_float32_world_coordinates():
    centers=np.array([[8.,-60.7,.1],[8.,-61.1,.3],[8.,-61.5,.5]])
    d=MeasuredStepDomain(EllipsoidBody([.13]*3),[-100]*3,[100]*3,centers,view_counts=[3]*3)
    route,planes=d.split_support_route(np.array([state(centers[0]),state(centers[-1])]))
    for a,b in zip(route[:-1],route[1:]):
        A,rhs=d.region_for(a[:3].astype(np.float32),b[:3].astype(np.float32))
        assert np.all(A@np.array([a[:3],b[:3]]).T<=rhs[:,None]+1e-9)


def test_float32_halfspaces_only_shrink_original_true_prism():
    from gmmapro.real_capture.measured_stairs import inward_float32_planes
    d=domain([[0,0,0],[.4,0,.2]]);A,b=d.region_A[-1],d.region_b[-1]
    Ah,bh=inward_float32_planes(A,b,d.lo,d.hi)
    bound=abs(Ah.astype(float)-A)@np.maximum(abs(d.lo),abs(d.hi))
    assert np.all(bh.astype(float)+bound<=b)


def test_full_official_stair_corridor_uses_double_precision(monkeypatch):
    pytest.importorskip('clarabel')
    import torch
    from gmmapro.real_capture.refined_navigation import make_planner
    from gmmapro.navigation.pose_spline_contract import certify_spans
    centers=np.array([[8.,-60.7,.4],[8.,-61.1,.6],[8.,-61.5,.8]])
    d=MeasuredStepDomain(EllipsoidBody([.13]*3),[-100]*3,[100]*3,centers,view_counts=[3]*3)
    occupied=dict(means=centers-[0,0,.4],covariances=np.tile(np.diag([.15**2,.15**2,.005**2]),(3,1,1)))
    free=dict(means=np.empty((0,3)),covariances=np.empty((0,3,3)),component_ids=np.empty(0,np.uint64))
    c=IndexedCollision(d.body,occupied['means'],occupied['covariances']*4);road=MeasuredStepRoadmap(d,c)
    # The unmodified official pipeline synchronizes CUDA even on CPU. Only
    # this CPU unit fixture replaces that synchronization; math is unchanged.
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    planner,eq,state,spline,atlas=make_planner(occupied,free,d,road,'cpu')
    planner.save_polytope=lambda *a,**k:None
    assert planner.coordinate_dtype==torch.float64
    with eq.routing_context():planner.generate_path(torch.tensor(centers[0]),torch.tensor(centers[-1]))
    cp=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
    assert certify_spans(spans,c,domain=d)['valid']
