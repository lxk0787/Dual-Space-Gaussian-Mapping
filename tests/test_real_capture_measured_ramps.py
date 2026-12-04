import numpy as np
import pytest
from gmmapro.real_capture.measured_ramps import fit_ramp_tiles,MeasuredRampDomain,RampPolicy
from gmmapro.navigation.se3_body import EllipsoidBody


def cloud():
    return np.array([[.1+i*.2,.1+j*.2,.4+.1*i] for i in range(4) for j in range(3)])


def test_tread_ramp_is_fitted_with_separate_heldout_cells():
    points=cloud();models,receipt=fit_ramp_tiles(points,np.full(12,4))
    assert models and receipt['missing_footprint_cells_filled']==0
    r=models[0];assert set(r['training_indices']).isdisjoint(r['heldout_indices'])
    assert r['heldout_residual_max_m']<1e-10
    np.testing.assert_allclose(r['plane'],[.5,0,.35],atol=1e-10)


def test_two_flat_layers_are_not_invented_as_a_diagonal_ramp():
    p=cloud();p[:,2]=.4;p=np.r_[p,p+[0,0,.4]]
    models,_=fit_ramp_tiles(p,np.full(24,4));assert not models


def test_missing_footprint_steep_height_and_low_view_count_are_rejected():
    p=cloud();assert not fit_ramp_tiles(p[:-1],np.full(11,4))[0]
    assert not fit_ramp_tiles(p,np.ones(12,int))[0]
    p[:,2]*=4;assert not fit_ramp_tiles(p,np.full(12,4))[0]


def test_ramp_does_not_mutate_measured_cells_or_authorize_its_aabb():
    p=cloud();before=p.copy();d=MeasuredRampDomain(EllipsoidBody([.13]*3),[-3]*3,[3]*3,p,view_counts=np.full(12,4))
    np.testing.assert_array_equal(p,before);assert d.ramp_models
    i=d.ramp_region_start;A,b=d.region_A[i],d.region_b[i]
    outside=np.array([d.region_upper[i,0]-.01,.3,d.region_lower[i,2]+.01])
    assert np.any(A@outside>b)
    assert not d._containing([outside]).tolist()
    models2,_=fit_ramp_tiles(p,np.full(12,4));assert models2==d.ramp_models


def test_two_sloping_modes_remain_separate():
    p=cloud();p=np.r_[p,p+[0,0,.4]];models,_=fit_ramp_tiles(p,np.full(24,4))
    intercept=sorted(set(round(r['plane'][2],6) for r in models))
    assert .35 in intercept and .75 in intercept


def test_full_official_pipeline_and_independent_curve_check_on_ramp(monkeypatch):
    pytest.importorskip('clarabel')
    import torch
    from gmmapro.real_capture.refined_navigation import make_planner
    from gmmapro.real_capture.ground_surface import IndexedCollision
    from gmmapro.real_capture.measured_ramps import MeasuredRampRoadmap
    from gmmapro.navigation.pose_spline_contract import certify_spans
    p=cloud();body=EllipsoidBody([.13]*3)
    d=MeasuredRampDomain(body,[-3]*3,[3]*3,p,view_counts=np.full(12,4))
    occ=dict(means=p-[0,0,.4],covariances=np.tile(np.diag([.07**2,.07**2,.003**2]),(12,1,1)))
    free=dict(means=np.empty((0,3)),covariances=np.empty((0,3,3)),component_ids=np.empty(0,np.uint64))
    collision=IndexedCollision(body,occ['means'],occ['covariances']*4);road=MeasuredRampRoadmap(d,collision)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    planner,eq,state,spline,atlas=make_planner(occ,free,d,road,'cpu');planner.save_polytope=lambda *a,**k:None
    with eq.routing_context():planner.generate_path(torch.tensor(p[0]),torch.tensor(p[-1]))
    cp=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
    assert certify_spans(spans,collision,domain=d)['valid']
