import numpy as np
import pytest
from gmmapro.navigation.ellipsoid_planner import (
    DualSpace, CertifiedFreeGraph, DualCertificateGraph, Roadmap, erode_free, minkowski_outer,
    covered_intervals, segment_minimum, overlap_portal)
from gmmapro.navigation.retrieval import rank_objects


def space():
    return DualSpace(np.array([[0.,0.]]),np.array([np.eye(2)*.3**2]),
        np.array([[-1.,0.],[-.5,.8],[.5,.8],[1.,0.]]),np.repeat((np.eye(2)*.9**2)[None],4,0),np.eye(2)*.08**2)


def test_minkowski_contains_sum_for_random_directions():
    rng=np.random.RandomState(1);a=np.diag([.1,2.,.4]);b=np.diag([.3,.2,.8]);q=minkowski_outer(a[None],b)[0]
    n=rng.normal(size=(2000,3))
    support=np.sqrt(np.einsum('ni,ij,nj->n',n,a,n))+np.sqrt(np.einsum('ni,ij,nj->n',n,b,n))
    assert np.all(support<=np.sqrt(np.einsum('ni,ij,nj->n',n,q,n))+1e-12)


def test_robot_erosion_containment():
    q=np.diag([3.,1.,.3]);r=np.diag([.2,.03,.01]);eroded,keep=erode_free(q[None],r);assert keep[0]
    rng=np.random.RandomState(4);a=rng.normal(size=(3000,3));a/=np.linalg.norm(a,axis=1)[:,None]
    b=rng.normal(size=(3000,3));b/=np.linalg.norm(b,axis=1)[:,None]
    points=a@np.linalg.cholesky(eroded[0]).T+b@np.linalg.cholesky(r).T
    assert np.max(np.einsum('ni,ij,nj->n',points,np.linalg.inv(q),points))<=1+1e-10


def test_free_union_rejects_unsampled_tiny_gap():
    centers=np.array([[0.,0.],[2.0001,0.]])
    inv=np.repeat(np.eye(2)[None],2,0)
    assert not covered_intervals(np.array([0.,0.]),np.array([2.0001,0.]),centers,inv)
    centers[1,0]=1.99
    assert covered_intervals(np.array([0.,0.]),np.array([1.99,0.]),centers,inv)


def test_segment_checks_interior_not_only_endpoints():
    s=space();assert not s.edge_valid(np.array([-1.,0.]),np.array([1.,0.]))
    assert segment_minimum([-1,0],[1,0],np.array([[0,0]]),np.eye(2)[None])[0]==0


def test_intersection_portal_and_disjoint():
    a=np.array([0.,0.]);q=np.diag([2.,.3]);b=np.array([1.,.2]);p=overlap_portal(a,q,b,q)
    assert p is not None
    assert (p-a)@np.linalg.inv(q)@(p-a)<=1+1e-9
    assert overlap_portal(a,q,np.array([10.,0.]),q) is None


def test_certified_cells_do_not_intersect_occupied_outer_bound():
    s=space();c,q,_=s.certify_cells();rng=np.random.RandomState(6)
    for center,shape in zip(c,q):
        u=rng.normal(size=(2000,2));u/=np.linalg.norm(u,axis=1)[:,None]
        x=center+u@np.linalg.cholesky(shape).T
        assert np.all(np.einsum('ni,ij,nj->n',x-s.oc[0],s.oi[0],x-s.oc[0])>1)


def test_planners_deterministic_and_continuously_checked():
    s=space();p=Roadmap(s,([-2,-1],[2,2]),seed=0,max_nodes=120)
    a=p.plan(np.array([-1.,0.]),np.array([1.,0.]));b=p.plan(np.array([-1.,0.]),np.array([1.,0.]))
    assert a.success and b.success
    np.testing.assert_array_equal(a.path,b.path)
    assert all(s.edge_valid(x,y) for x,y in zip(a.path[:-1],a.path[1:]))


def test_unsupported_start_fails_not_silently_snapped():
    p=CertifiedFreeGraph(space());r=p.plan(np.array([50.,0.]),np.array([1.,0.]))
    assert not r.success and r.reason=='invalid_or_unknown_endpoint'


def test_changed_map_rejects_stale_graph():
    p=CertifiedFreeGraph(space());new=space();new.fingerprint='lineage-remove-fuse-update';p.space=new
    with pytest.raises(ValueError,match='stale'):p.plan([-1.,0.],[1.,0.])


def test_nonpositive_covariance_rejected():
    with pytest.raises(ValueError,match='positive definite'):
        DualSpace(np.zeros((1,2)),np.zeros((1,2,2)),np.zeros((1,2)),np.eye(2)[None],np.eye(2))


def test_frozen_map_disallows_untracked_mutation():
    with pytest.raises(ValueError):space().oc[0,0]=8


def test_dual_certificate_graph_is_deterministic_and_does_not_skip_checks():
    s=space();p=DualCertificateGraph(s)
    a=p.plan([-1.,0.],[1.,0.]);b=p.plan([-1.,0.],[1.,0.])
    assert a.success and b.success
    np.testing.assert_array_equal(a.path,b.path)
    assert all(s.edge_valid(x,y) for x,y in zip(a.path[:-1],a.path[1:]))


def test_retrieval_id_tie_break_unknown_exclusion_no_mutation():
    f=np.array([[1.,0.],[1.,0.],[0.,0.]]);old=f.copy()
    r=rank_objects([8,3,1],f,np.array([1.,0.]),top_k=3)
    assert [x['object_id'] for x in r]==[3,8]
    np.testing.assert_array_equal(f,old)


def test_retrieval_rejects_different_language_space_dimensions():
    with pytest.raises(ValueError,match='dimensions'):rank_objects([1],np.ones((1,512)),np.ones(1024))


def test_object_goal_stops_outside_object_and_keeps_geometry_semantic_free():
    from gmmapro.navigation.object_goal import approach_object
    s=space();p=DualCertificateGraph(s);fingerprint=s.fingerprint
    result=approach_object(p,np.array([-1.,0.]),np.array([[0.,0.]]),standoff=(.4,1.2))
    assert result['success'] and result['distance_to_predicted_support_m']>=.4
    assert s.fingerprint==fingerprint


def test_empty_object_goal_fails():
    from gmmapro.navigation.object_goal import approach_object
    assert not approach_object(DualCertificateGraph(space()),[-1.,0.],np.empty((0,2)))['success']


def test_portfolio_repairs_trace_bound_for_thin_large_ellipsoid():
    args=(np.array([[0.,0.]]),np.array([np.diag([100.,.0001])]),np.array([[0.,1.]]),np.array([np.eye(2)*4]),np.eye(2)*.01)
    trace=DualSpace(*args,envelope='trace');portfolio=DualSpace(*args,envelope='portfolio')
    assert not trace.edge_valid([0.,.5],[.1,.5],require_free=False)
    assert portfolio.edge_valid([0.,.5],[.1,.5],require_free=False)
    assert not portfolio.edge_valid([0.,0.],[.1,0.],require_free=False)
