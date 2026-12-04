import numpy as np
import pytest
from gmmapro.navigation.ground_domain import BodyFrame,ContinuousSphereCheck,GroundSupport,GroundRoadmap,tangent_metric,metric_control_hessian


def test_affine_robot_is_exact_sphere():
    b=BodyFrame();q=b.covariances(np.array([np.diag(b.axes**2)]))[0]
    np.testing.assert_allclose(q,np.eye(3)*b.radius**2,atol=1e-15)
    np.testing.assert_allclose(b.world(b.points([1,2,3])),[1,2,3])


def test_sphere_ellipsoid_point_segment_and_far_midpoint():
    c=ContinuousSphereCheck([[0,0,0]],[np.diag([1,.04,.01])],radius=.1)
    assert not c([0,.29,0]);assert c([0,.31,0])
    assert not c([-3,0,0],[3,0,0]);assert c([-3,.4,0],[3,.4,0])
    # Segment endpoints alone must not pass through an obstacle in between.
    assert c([-3,0,0]) and c([3,0,0])


def test_rotated_anisotropic_support():
    th=.6;R=np.array([[np.cos(th),-np.sin(th),0],[np.sin(th),np.cos(th),0],[0,0,1]])
    c=ContinuousSphereCheck([[0,0,0]],[R@np.diag([4,.01,.01])@R.T],radius=.1)
    assert c(R@np.array([0,.25,0]))
    assert not c(R@np.array([0,.15,0]))


def test_ground_support_rejects_flying_and_missing_floor():
    x,y=np.meshgrid(np.arange(-1,1,.04),np.arange(-1,1,.04));p=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    g=GroundSupport(p)
    assert g.supported([[0,0,.48]])[0]
    assert not g.supported([[0,0,.8]])[0]
    assert not g.supported([[3,0,.48]])[0]


def test_metric_psd_gradient_and_no_vertical_attraction():
    m=tangent_metric(np.diag([9.,1.,.1]));assert m[0,0]<m[1,1]
    H=metric_control_hessian([m]);assert np.linalg.eigvalsh(H).min()>-1e-12
    x=np.arange(21,dtype=float)/10;direction=np.sin(x);eps=1e-6
    fun=lambda z:.5*z@H@z
    assert (fun(x+eps*direction)-fun(x-eps*direction))/(2*eps)==pytest.approx(direction@H@x,abs=1e-8)
    shift=np.tile([3.],7).tolist()+np.tile([-2.],7).tolist()+np.tile([8.],7).tolist()
    np.testing.assert_allclose(H@np.array(shift),0,atol=1e-12)
