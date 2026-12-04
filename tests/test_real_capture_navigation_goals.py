import numpy as np
from gmmapro.real_capture.navigation_goals import approach_goals,object_support_distance,support_approach_goals
import pytest


def test_saved_view_side_is_preferred_without_asserting_safety_or_semantics():
    class Road:
        points=np.array([[.6,0,0],[-1.5,0,0],[-1.5,.7,0],[-1.5,-.7,0],[0,1.,0]])
        def state(self,p):return p[1]>=0
    goals,record=approach_goals(Road(),[0,0,0],[[-3,0,0]])
    assert len(goals)==2 and all(p[0]<0 and p[1]>=0 for p in goals)
    assert record['blocked_states_rejected']==1 and record['view_conditioned']
    assert all(.5<=np.linalg.norm(p)<=2.5 for p in goals)


def test_ellipsoid_distance_matches_spheres_and_rotation_equivariance():
    points=np.array([[0,0,0],[2,0,0],[0,0,4],[1,2,3]],float)
    d=object_support_distance(points,[[0,0,0]],[np.eye(3)*.25],sigma=2)
    np.testing.assert_allclose(d,np.maximum(0,np.linalg.norm(points,axis=1)-1),atol=1e-10)
    R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    cov=np.diag([4.,.04,.09]);mu=np.array([1.,.2,0]);t=np.array([4.,-2.,1.])
    a=object_support_distance(points,[mu],[cov],sigma=1.)
    b=object_support_distance(points@R.T+t,[R@mu+t],[R@cov@R.T],sigma=1.)
    np.testing.assert_allclose(a,b,atol=1e-10)
    assert object_support_distance([[3.,0,0]],[[0,0,0]],[cov],sigma=1.)[0]==pytest.approx(1.)


def test_support_distance_rejects_invalid_geometry():
    for cov in [np.diag([-1,1,1]),np.zeros((3,3)),np.eye(3)*np.nan]:
        with pytest.raises(ValueError):object_support_distance([[1,0,0]],[[0,0,0]],[cov])
    with pytest.raises(ValueError):object_support_distance([[1,0,0]],[[0,0,0]],[np.eye(3)],sigma=0)


def test_surface_standoff_uses_extent_without_relaxing_collision_or_asserting_visibility():
    class Road:
        points=np.array([[-3.,0,0],[-3.,.7,0],[-3.,-.7,0],[3.,0,0]])
        def state(self,p):return p[1]>=0
    args=(Road(),[0,0,0],[[-4,0,0]],[[0,0,0]],[np.diag([1.,.04,.04])])
    a,record=support_approach_goals(*args,sigma=1.)
    b,_=support_approach_goals(*args,sigma=1.)
    np.testing.assert_array_equal(a,b)
    assert len(a)==2 and record['blocked_states_rejected']==1
    assert all(np.linalg.norm(p)>2.5 for p in a)  # deliberately DIFFERENT target-region definition
    assert all(.5<=d<=2.5 for d in record['selected_support_distance_m'])
    assert not record['visibility_certificate'] and all(p[0]<0 and p[1]>=0 for p in a)
    empty,record=support_approach_goals(Road(),[0,0,0],[],[[0,0,0]],[np.eye(3)])
    assert not empty and not record['view_conditioned']
