import numpy as np
from gmmapro.real_capture.native_ramp_planner import rasterize_support,grid_spec,clear_with_free_certificates


class Domain:
    region_lower=np.array([[0.,0,0]])
    region_upper=np.array([[1.,1,1.]])
    region_A=np.array([np.r_[np.eye(3),-np.eye(3)]])
    region_b=np.array([[1,1,1,0,0,0]],float)


def test_tilted_ramp_rasterization_is_not_an_aabb_fill():
    d=Domain();d.region_A=d.region_A.copy();d.region_b=d.region_b.copy()
    d.region_A[0,2]=[-.5,0,1];d.region_A[0,5]=[.5,0,-1]
    d.region_b[0,2]=.3;d.region_b[0,5]=0
    m=rasterize_support(d,np.array([.1,.1,.1]),np.array([.2]*3),[5]*3)
    assert m[1,1,1] and not m[0,0,4]
    # All eight voxel corners are inside the same tilted prism.
    for i in np.argwhere(m):
        p=.1+i*.2
        vertices=p+np.array([[a,b,c] for a in [-.1,.1] for b in [-.1,.1] for c in [-.1,.1]])
        assert np.all(vertices@d.region_A[0].T<=d.region_b[0]+1e-9)


def test_grid_centers_preserve_metric_phase_and_no_missing_support_filled():
    lo,hi,shape=grid_spec(np.array([[0.,0,0],[1,1,1]]))
    np.testing.assert_allclose((lo+np.array([.1,.1,.06])/2)/[.1,.1,.06],np.round((lo+np.array([.1,.1,.06])/2)/[.1,.1,.06]))
    d=Domain();d.region_lower=np.array([[0,0,0],[2,0,0.]])
    d.region_upper=d.region_lower+1;d.region_A=np.repeat(Domain.region_A,2,axis=0)
    d.region_b=np.r_[np.c_[d.region_upper,-d.region_lower]]
    m=rasterize_support(d,np.array([.25,.25,.25]),np.array([.5]*3),[6,2,2])
    assert not m[2:4].any()


def test_free_clearance_requires_body_occupied_planes_not_free_support_alone():
    from types import SimpleNamespace
    cell=SimpleNamespace(lower=np.array([-1.]*3),upper=np.array([1.]*3),center=np.zeros(3),transform=np.eye(3),
        A=np.array([[1.,0,0]]),b=np.array([-.2]))
    atlas=SimpleNamespace(cells=[cell]);mask=np.ones((3,1,1),bool);support=mask.copy()
    out,count=clear_with_free_certificates(mask,support,np.array([-.4,0,0]),np.array([.2]*3),atlas)
    assert not out[0,0,0] and out[1,0,0] and out[2,0,0] and count==1
    assert mask.all()


def test_batched_analytic_sphere_test_preserves_exact_occupied_boundary():
    from gmmapro.real_capture.native_ramp_planner import sphere_separated,exact_center_mask
    m=np.zeros((4,3));Q=np.repeat(np.eye(3)[None]*.2**2,4,axis=0)
    points=np.array([[.5,0,0],[.33,0,0],[.32,0,0],[0,0,0]])
    np.testing.assert_array_equal(sphere_separated(points,m,Q,.13),[True,False,False,False])
    support=np.ones((4,1,1),bool);before=support.copy()
    result,stats=exact_center_mask(support,np.zeros(3),np.array([.2]*3),m[:1],Q[:1],.13,'cpu')
    np.testing.assert_array_equal(result[:,0,0],[True,True,False,False]);np.testing.assert_array_equal(support,before)


def test_center_support_is_only_a_proposal_never_fills_missing_gap():
    d=Domain();d.region_lower=np.array([[0,0,0],[2,0,0.]])
    d.region_upper=d.region_lower+1;d.region_A=np.repeat(Domain.region_A,2,axis=0);d.region_b=np.c_[d.region_upper,-d.region_lower]
    m=rasterize_support(d,np.array([.25,.25,.25]),np.array([.5]*3),[6,2,2],whole_voxel=False)
    assert not m[2:4].any()


def test_genuine_official_grid_and_best_socp_on_cpu_ramp(monkeypatch):
    import pytest
    pytest.importorskip('clarabel')
    import torch
    from gmmapro.real_capture.native_ramp_planner import make_native_planner
    from gmmapro.real_capture.measured_ramps import MeasuredRampDomain
    from gmmapro.real_capture.refined_navigation import sphere_body
    from gmmapro.real_capture.ground_surface import IndexedCollision
    from gmmapro.navigation.pose_spline_contract import certify_spans
    points=np.array([[.1+i*.2,.1+j*.2,.4+.1*i] for i in range(4) for j in range(3)])
    body=sphere_body(.13);d=MeasuredRampDomain(body,[-3]*3,[3]*3,points,view_counts=np.full(12,4))
    occupied=dict(means=points-[0,0,.4],covariances=np.tile(np.diag([.07**2,.07**2,.003**2]),(12,1,1)))
    free=dict(means=np.empty((0,3)),covariances=np.empty((0,3,3)),component_ids=np.empty(0,np.uint64))
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    planner,eq,spline,_,stats,_,_=make_native_planner(occupied,free,d,'cpu')
    from initialization.grid_utils import GSplatVoxel
    assert isinstance(planner.gsplat_voxel,GSplatVoxel)
    assert planner.gsplat_voxel.__class__.__mro__[1] is GSplatVoxel
    with eq.routing_context():planner.generate_path(torch.tensor(points[0]),torch.tensor(points[-1]))
    cp=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
    collision=IndexedCollision(body,occupied['means'],occupied['covariances']*4)
    assert certify_spans(spans,collision,domain=d)['valid']
