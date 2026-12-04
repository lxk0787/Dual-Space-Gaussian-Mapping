import numpy as np
import pytest
from gmmapro.navigation.se3_body import SE3Collision,EllipsoidBody
from gmmapro.real_capture.ground_surface import IndexedCollision,SphereIndexedCollision,SurfaceDomain,SurfaceRoadmap


def test_index_broad_phase_is_complete_including_a_giant_anisotropic_component():
    rng=np.random.default_rng(42);means=rng.normal(size=(400,3))*10;a=rng.normal(size=(400,3,3));q=a@a.transpose(0,2,1)*.01+np.eye(3)*1e-5
    q[0]=np.diag([10000.,.001,.001]);body=EllipsoidBody((.19,.19,.19))
    old=SE3Collision(body,means,q);new=IndexedCollision(body,means,q)
    for _ in range(100):
        a,b=rng.normal(size=(2,3))*10
        np.testing.assert_array_equal(new.candidates(a,b),old.candidates(a,b))


def test_ground_domain_cannot_fly_between_two_floors_or_across_unobserved_gap():
    body=EllipsoidBody((.05,.05,.05));d=SurfaceDomain(body,[-3,-3,-3],[3,3,4],[[0,0,0],[0,0,2]],spacing=.2)
    assert not d.segment(np.r_[[0,0,0],[0,0,0,1]],np.r_[[0,0,2],[0,0,0,1]])
    assert not d.segment(np.r_[[0,0,0],[0,0,0,1]],np.r_[[1,0,0],[0,0,0,1]])


def test_global_floor_graph_can_detour_without_any_observed_reference_route():
    x,y=np.meshgrid(np.arange(-1.,1.01,.2),np.arange(-1.,1.01,.2));centers=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    body=EllipsoidBody((.05,.05,.05));domain=SurfaceDomain(body,[-2,-2,-2],[2,2,2],centers)
    collision=IndexedCollision(body,np.array([[0.,0,0]]),np.array([np.diag([.2**2,.6**2,.1**2])]))
    graph=SurfaceRoadmap(domain,collision);a=np.array([-.8,0,0]);b=np.array([.8,0,0]);path=graph.route(a,b,timeout=10.)
    assert abs(path[:,1]).max()>.4
    np.testing.assert_allclose(path[0],a);np.testing.assert_allclose(path[-1],b)
    assert all(graph.edge(a,b) for a,b in zip(path[:-1],path[1:]))
    np.testing.assert_array_equal(graph.route(a,b,timeout=10.),path)


def test_merged_floor_certificate_is_a_subset_of_original_observed_union():
    from gmmapro.navigation.stair_domain import StairSupportDomain
    x,y=np.meshgrid((np.arange(10)+.5)*.2,(np.arange(5)+.5)*.2);centers=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    # Leave one unseen floor cell in one tile; never fill this hole.
    centers=np.delete(centers,12,axis=0);body=EllipsoidBody((.05,.05,.05))
    domain=SurfaceDomain(body,[-2,-2,-2],[4,4,4],centers)
    original=StairSupportDomain(body,domain.lo,domain.hi,[dict(lower=p-domain.half,upper=p+domain.half) for p in centers])
    assert domain.merged_regions==1
    for xyz in np.random.default_rng(0).uniform([0,0,-.2],[2,1,.2],size=(500,3)):
        p=np.r_[xyz,[0,0,0,1]];assert domain(p)==original(p)


def test_center_free_certificate_keeps_ground_and_snapshot_constraints():
    from gmmapro.navigation.free_conic_splat import ConicFreeAtlas
    body=EllipsoidBody((.19,.19,.19));x,y=np.meshgrid(np.arange(-.9,1,.2),np.arange(-.9,1,.2));centers=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    domain=SurfaceDomain(body,[-2,-2,-2],[2,2,2],centers)
    collision=IndexedCollision(body,np.empty((0,3)),np.empty((0,3,3)));road=SurfaceRoadmap(domain,collision)
    free=dict(means=np.zeros((1,3)),covariances=np.array([np.eye(3)]),component_ids=np.array([1],np.uint64))
    atlas=ConicFreeAtlas(collision.means,collision.shapes,free['means'],free['covariances'],free['component_ids'],domain.lo,domain.hi,radius=.19)
    road.bind_free_atlas(atlas,free)
    assert road.state(np.zeros(3)) and road.edge(np.array([-.4,0,0]),np.array([.4,0,0]))
    assert road.free_states and road.free_edges and not collision.calls
    assert not road.state(np.array([1.5,0,0]))  # Free cannot fabricate floor.
    other=ConicFreeAtlas(np.ones((1,3)),np.array([np.eye(3)*.01]),free['means'],free['covariances'],free['component_ids'],domain.lo,domain.hi,radius=.19)
    with pytest.raises(ValueError,match='fingerprints'):road.bind_free_atlas(other,free)


def test_scale_bucket_free_queries_equal_full_scan_including_giant_ellipsoid():
    from gmmapro.navigation.free_conic_splat import ConicFreeAtlas
    rng=np.random.default_rng(13);means=rng.uniform(-15,15,(200,3));q=np.array([np.eye(3)*.03]*200);q[0]=np.diag([100.,.1,.1]);means[0]=0
    atlas=ConicFreeAtlas(np.empty((0,3)),np.empty((0,3,3)),means,q,np.arange(200),[-100]*3,[100]*3,radius=.19,max_cells=200)
    ordered=sorted(atlas.cells,key=lambda c:c.component_id)
    for a in np.r_[means,rng.uniform(-20,20,(100,3))]:
        b=a+rng.normal(size=3)*.02
        expected=next((c.component_id for c in ordered if c.contains([a,b]).all()),None)
        found=atlas.containing_segment(a,b)
        assert (found.component_id if found is not None else None)==expected


def test_height_lattice_explores_existing_support_without_enlarging_it():
    body=EllipsoidBody((.05,.05,.05));centers=np.array([(x,0.,0.) for x in np.arange(-1.,1.01,.2)])
    domain=SurfaceDomain(body,[-2,-2,-2],[2,2,2],centers)
    means=np.array([[0,0,-.02]]);q=np.array([np.diag([.3**2,.4**2,.01**2])]);collision=IndexedCollision(body,means,q)
    a,b=np.array([-.8,0,0.]),np.array([.8,0,0.])
    with pytest.raises(ValueError,match='No certified path'):SurfaceRoadmap(domain,collision).route(a,b,timeout=5.)
    graph=SurfaceRoadmap(domain,collision,sample_support_height=True);path=graph.route(a,b,timeout=5.)
    assert abs(path[:,2]).max()>.05  # Both higher and lower supported stance are valid.
    assert all(domain(np.r_[p,[0,0,0,1]]) for p in graph.points)
    assert all(graph.edge(x,y) for x,y in zip(path[:-1],path[1:]))
    np.testing.assert_allclose(path[0],a);np.testing.assert_allclose(path[-1],b)


def test_exhaustive_component_cache_reuses_failures_not_timeouts():
    body=EllipsoidBody((.05,.05,.05));domain=SurfaceDomain(body,[-2,-2,-2],[2,2,2],[[x,0,0] for x in np.arange(-1.,1.01,.2)])
    collision=IndexedCollision(body,np.array([[0.,0,0]]),np.array([np.diag([.05**2,.5**2,.5**2])]))
    graph=SurfaceRoadmap(domain,collision)
    start=np.array([-.9,0,0.])
    with pytest.raises(ValueError,match='No certified path'):graph.route(start,np.array([.9,0,0.]))
    assert graph.full_component_tree is not None
    with pytest.raises(ValueError,match='cached exhaustive'):graph.route(start,np.array([.7,0,0.]))
    assert graph.last['component_cache_hit']
    path=graph.route(start,np.array([-.7,0,0.]));assert graph.last['component_cache_hit']
    np.testing.assert_allclose(path[-1],[-.7,0,0])
    fresh=SurfaceRoadmap(domain,collision)
    with pytest.raises(TimeoutError):fresh.route(start,np.array([.9,0,0.]),timeout=0.)
    assert fresh.full_component_tree is None


def test_sphere_support_certificates_agree_with_independent_general_contact():
    rng=np.random.default_rng(8);means=rng.normal(size=(20,3));A=rng.normal(size=(20,3,3));q=A@A.transpose(0,2,1)*.02+np.eye(3)*.001
    body=EllipsoidBody((.19,.19,.19));reference=IndexedCollision(body,means,q,max_depth=18);fast=SphereIndexedCollision(body,means,q)
    for _ in range(40):
        a=np.r_[rng.normal(size=3),[0,0,0,1]];b=a.copy();b[:3]+=rng.normal(size=3)*.1
        assert fast(a)==reference(a)
        if fast(a,b):assert reference(a,b)
    # Near a huge, flat occupied ellipsoid, center-radial normals are poor.
    mean=np.zeros((1,3));shape=np.array([np.diag([100.,100.,1e-4])]);fast=SphereIndexedCollision(body,mean,shape)
    assert fast(np.array([3,0,.3,0,0,0,1.]),np.array([3.2,0,.3,0,0,0,1.]))
    assert not fast(np.array([3,0,.1,0,0,0,1.]))


def test_infinite_goal_heuristic_never_caches_partial_start_component():
    body=EllipsoidBody((.05,.05,.05));domain=SurfaceDomain(body,[-2,-2,-2],[2,2,2],[[-.9,0,0],[-.7,0,0],[.7,0,0],[.9,0,0]])
    graph=SurfaceRoadmap(domain,IndexedCollision(body,np.empty((0,3)),np.empty((0,3,3))))
    with pytest.raises(ValueError,match='support-only'):graph.route(np.array([-.9,0,0]),np.array([.9,0,0]))
    assert graph.full_component_tree is None
    path=graph.route(np.array([-.9,0,0]),np.array([-.7,0,0]));np.testing.assert_allclose(path[-1],[-.7,0,0])
