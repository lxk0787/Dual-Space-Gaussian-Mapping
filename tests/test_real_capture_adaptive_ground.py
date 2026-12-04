import numpy as np
import pytest
from gmmapro.real_capture.ground_surface import SurfaceDomain,SurfaceRoadmap,SphereIndexedCollision
from gmmapro.real_capture.adaptive_ground import AdaptiveSurfaceRoadmap
from gmmapro.navigation.se3_body import EllipsoidBody


def setup():
    body=EllipsoidBody([.05]*3);centers=np.array([(x,0.,0.) for x in np.arange(-.9,1.,.2)])
    domain=SurfaceDomain(body,[-2]*3,[2]*3,centers)
    means=np.array([[0,-.51,0],[0,.63,0]])
    collision=SphereIndexedCollision(body,means,np.array([np.diag([.06**2,.5**2,2.**2])]*2))
    return domain,collision


def test_continuous_narrow_portal_is_not_declared_impossible_from_center_lattice():
    domain,collision=setup();start=np.array([-.8,0.,0.]);goal=np.array([.8,0.,0.])
    with pytest.raises(ValueError,match='No certified path'):SurfaceRoadmap(domain,collision,sample_support_height=True).route(start,goal)
    road=AdaptiveSurfaceRoadmap(domain,collision,sample_support_height=True,cut_cell_cap=4)
    path=road.route(start,goal)
    assert road.round>0 and road.adaptation and abs(path[:,1]).max()>.02
    assert all(domain(np.r_[p,[0,0,0,1]]) for p in road.points)
    assert all(road.edge(a,b) for a,b in zip(path[:-1],path[1:]))
    np.testing.assert_allclose(path[[0,-1]],[start,goal])


def test_free_means_propose_but_cannot_fabricate_support_or_remove_obstacles():
    domain,collision=setup();road=AdaptiveSurfaceRoadmap(domain,collision,free_means=np.array([[0,.06,5.],[30,0,0],[0,-.1,0]]),refinement_rounds=0)
    assert np.array_equal(collision.means,np.array([[0,-.51,0],[0,.63,0]]))
    assert not road.state(np.array([30,0,0])) and not road.state(np.array([0,-.1,0]))
    assert all(domain(np.r_[p,[0,0,0,1]]) for p in road.points)


def test_new_nodes_invalidate_negative_cache_but_keep_unchanged_edge_certificates():
    domain,collision=setup();road=AdaptiveSurfaceRoadmap(domain,collision,refinement_rounds=0)
    with pytest.raises(ValueError):road.route(np.array([-.8,0,0]),np.array([.8,0,0]))
    assert road.full_component_tree is not None
    prior=dict(road.edge_cache);road.add_native_proposals(np.array([[0,.06,0]]),10)
    assert road.full_component_tree is None and all(road.edge_cache[k]==v for k,v in prior.items())
