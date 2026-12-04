from dataclasses import replace
import numpy as np
import pytest

from gmmapro.core.observed_surface import ObservedSurfaceBank, ObservedSupportConfig, FiniteSurfaceQuery
from gmmapro.core.conditional_depth import common_depth_disagreement


def grid(offset=0.):
    xy=np.indices((7,7)).reshape(2,-1).T*.02+.1
    return np.column_stack((xy,np.full(len(xy),offset)))


def test_finite_plane_keeps_holes_and_separates_thin_parallel_objects():
    cfg=ObservedSupportConfig(cell_m=.5,radius_m=.2,normal_floor_m=.005)
    points=np.r_[grid(),grid(.06)]
    bank=ObservedSurfaceBank(cfg)
    for f in (0,1):bank.update(f,points,np.repeat([7,8],49))
    query=bank.query_index()
    labels,_,_=query.decode([[.15,.15,0],[.15,.15,.06],[1.,1.,0]])
    assert labels.tolist()==[7,8,0]
    assert query.planar.all()


def test_no_density_prior_and_deterministic_permutation():
    points=grid(); cfg=ObservedSupportConfig(radius_m=.2)
    a,b=ObservedSurfaceBank(cfg),ObservedSurfaceBank(cfg)
    for f in (0,1):
        a.update(f,points,np.full(len(points),7))
        b.update(f,np.repeat(points[::-1],4,axis=0),np.full(4*len(points),7))
    x=np.array([[.15,.15,0],[.21,.21,0]])
    np.testing.assert_allclose(a.query_index().decode(x)[1],b.query_index().decode(x)[1],atol=1e-12)


def test_retract_resolve_and_free_rejection():
    bank=ObservedSurfaceBank()
    for f in (0,1):bank.update(f,grid(),np.full(49,7))
    assert bank.resolve({7:15}).decode([[.15,.15,0]])[0].tolist()==[15]
    assert bank.resolve({}).decode([[.15,.15,0]])[0].tolist()==[0]
    assert bank.resolve({7:8}).decode([[.15,.15,0]])[0].tolist()==[8]
    with pytest.raises(ValueError,match='free'):bank.update(2,grid(),np.full(49,7),is_free=np.ones(49))
    assert bank.latest==1
    with pytest.raises(ValueError,match='causal'):bank.update(1,grid(),np.full(49,7))


def test_region_ids_and_unknown_are_not_forced_into_thing_ids():
    bank=ObservedSurfaceBank(); region=2**40+5
    bank.update(0,grid(),np.full(49,region));assert not len(bank.query_index().entities)
    bank.update(1,grid(),np.full(49,region))
    assert bank.query_index().decode([[.15,.15,0]])[0].tolist()==[region]


def test_ambiguous_competing_planes_abstain_and_invalid_covariance_rejected():
    cfg=ObservedSupportConfig()
    query=FiniteSurfaceQuery([7,8],[[0,0,0],[0,0,0]],np.tile(np.diag([.1,.1,0]),(2,1,1)),cfg)
    assert query.decode([[0,0,0]])[0].tolist()==[0]
    with pytest.raises(ValueError,match='covariance'):
        FiniteSurfaceQuery([7],[[0,0,0]],[-np.eye(3)],cfg)
    with pytest.raises(ValueError,match='budget'):
        bank=ObservedSurfaceBank(replace(cfg,maximum_cells=1))
        bank.update(0,[[0,0,0],[2,0,0]],[7,7])


def test_same_plane_crop_shift_is_not_depth_uncertainty():
    k=np.array([[100.,0,50],[0,100,50],[0,0,1.]])
    a=np.array([0.,0,5.]); b=a+[.15,0,0]
    cov=np.diag([.2,.15,0.])
    assert common_depth_disagreement(a,cov,b,cov,np.eye(4),k)==0.
    assert common_depth_disagreement(a,cov,a+[0,0,1],cov,np.eye(4),k)==pytest.approx(1.)
    assert common_depth_disagreement(a,cov,a+[10,0,0],cov,np.eye(4),k) is None


def test_observed_cell_gate_preserves_small_hole_inside_radius():
    cfg=ObservedSupportConfig(cell_m=.1,radius_m=.4,require_observed_cell=True)
    query=FiniteSurfaceQuery([7],[[.05,.05,0]],[np.diag([.02,.02,0])],cfg)
    assert query.decode([[.05,.05,0],[.15,.05,0]])[0].tolist()==[7,0]


def test_segmented_score_reduction_equals_pairwise_maximum():
    cfg=ObservedSupportConfig(radius_m=2.,neighbors=8)
    rng=np.random.default_rng(7)
    means=rng.normal(size=(20,3))*.1
    cov=np.tile(np.diag([.2,.2,0]),(20,1,1))
    query=FiniteSurfaceQuery(np.tile([1,2,3,4],5),means,cov,cfg)
    points=rng.normal(size=(50,3))*.1
    distances,ids=query.tree.query(points,k=8,distance_upper_bound=2.)
    expected=np.zeros((50,4))
    for i in range(50):
        for distance,j in zip(distances[i],ids[i]):
            delta=points[i]-means[j];normal=delta@query.normals[j]
            d=normal**2/query.normal_variance[j]+max(0.,distance**2-normal**2)/4.
            expected[i,query.entities[j]-1]=max(expected[i,query.entities[j]-1],np.exp(-.5*d))
    np.testing.assert_array_equal(query.query(points).scores.toarray(),expected)


def test_common_depth_survives_rigid_world_transform():
    theta=.4;r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=[100.,-70.,20.]
    k=np.diag([100.,100.,1]);a=np.array([0,0,5]);b=a+[0,0,.3];cov=np.diag([.2,.1,.001])
    original=common_depth_disagreement(a,cov,b,cov,np.eye(4),k)
    transformed=common_depth_disagreement(r@a+pose[:3,3],r@cov@r.T,r@b+pose[:3,3],r@cov@r.T,pose,k)
    assert original==pytest.approx(transformed,abs=1e-12)
