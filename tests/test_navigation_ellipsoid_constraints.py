import numpy as np
import pytest
from gmmapro.navigation.ellipsoid_constraints import (
    contact_value,optimized_contact,pose_contact,pose_overlap,certify_pose_segment,
    bezier_body_envelope,certify_bezier,rotation_yaw)


def difference(fun,x):
    eps=1e-6;eye=np.eye(len(x))*eps
    return np.array([(fun(x+e)-fun(x-e))/(2*eps) for e in eye])


def test_optimized_contact_matches_sphere_minkowski_radius():
    a=np.eye(3)*.7**2;b=np.eye(3)*1.3**2;d=np.array([2.,1.,-.2])
    out=optimized_contact(d,a,b)
    np.testing.assert_allclose(out['value'],d@d/(.7+1.3)**2,rtol=1e-10)
    np.testing.assert_allclose(out['gamma'],np.log(1.3/.7),atol=1e-10)


def test_contact_against_independent_convex_epigraph_problem():
    from scipy.optimize import minimize
    rng=np.random.RandomState(72)
    for _ in range(16):
        z=rng.randn(3,3);a=z@z.T+np.eye(3)*.2
        z=rng.randn(3,3);b=z@z.T+np.eye(3)*.2;d=rng.randn(3)*2
        ia,ib=np.linalg.inv(a),np.linalg.inv(b)
        def constraint(v):
            x=v[:3];return np.array([v[3]-x@ia@x,v[3]-(x-d)@ib@(x-d)])
        def jac(v):return np.array([np.r_[-2*ia@v[:3],1],np.r_[-2*ib@(v[:3]-d),1]])
        out=minimize(lambda v:v[3],np.r_[d/2,10.],jac=lambda v:np.array([0,0,0,1.]),
            constraints=[dict(type='ineq',fun=constraint,jac=jac)],method='SLSQP',
            options={'ftol':1e-11,'maxiter':300})
        assert out.success
        np.testing.assert_allclose(optimized_contact(d,a,b)['value'],out.fun,rtol=2e-6,atol=2e-8)


def test_joint_gamma_and_pose_derivatives():
    a=np.diag([.8,.12,.09]);b=np.diag([.21,.9,.3]);d=np.array([1.,2.,.5]);g=.3
    value,gradient,dg=contact_value(d,a,b,g)
    np.testing.assert_allclose(difference(lambda v:contact_value(v[:3],a,b,v[3])[0],np.r_[d,g]),np.r_[gradient,dg],rtol=1e-5)
    pose=np.array([1.,2.,.5,.4]);offset=np.array([.3,.05,0])
    value,jac,_=pose_contact(pose,offset,a,np.zeros(3),b)
    np.testing.assert_allclose(difference(lambda p:pose_contact(p,offset,a,np.zeros(3),b)[0],pose),jac,rtol=2e-5,atol=2e-6)


@pytest.mark.parametrize('mode',['normalized','foci_legacy'])
def test_overlap_includes_covariance_rotation_and_offset_derivative(mode):
    pose=np.array([.3,.2,-.1,.6]);a=np.diag([.2,.04,.1]);offset=np.array([.4,.1,.02])
    means=np.array([[1.,0,.2],[-.5,.7,.1]]);covs=np.array([np.diag([.1,.3,.2]),np.eye(3)*.2]);weights=np.array([.3,.7])
    fun=lambda p:pose_overlap(p,offset,a,means,covs,weights,mode)
    value,jac=fun(pose)
    np.testing.assert_allclose(difference(lambda p:fun(p)[0],pose),jac,rtol=2e-5,atol=1e-6)
    v,g=pose_overlap(pose,offset,a,np.repeat(means,2,axis=0),np.repeat(covs,2,axis=0),np.repeat(weights/2,2),mode)
    np.testing.assert_allclose(v,value);np.testing.assert_allclose(g,jac)


def test_swept_checker_rejects_rotation_collision_between_clear_endpoints():
    shape=np.diag([.8**2,.1**2,.1**2]);ob=np.array([.55,.55,0]);oq=np.eye(3)*.08**2
    a=np.zeros(4);b=np.array([0,0,0,np.pi/2])
    assert pose_contact(a,np.zeros(3),shape,ob,oq)[0]>1
    assert pose_contact(b,np.zeros(3),shape,ob,oq)[0]>1
    out=certify_pose_segment(a,b,[np.zeros(3)],[shape],[ob],[oq])
    assert not out.certified and out.reason=='midpoint_collision'


def test_swept_checker_rejects_translational_tunneling_and_unknown_free():
    a=np.array([-2,0,0,0.]);b=np.array([2,0,0,0.]);q=np.eye(3)*.1**2
    assert not certify_pose_segment(a,b,[np.zeros(3)],[q],[[0,0,0]],[q]).certified
    assert certify_pose_segment(a,b,[np.zeros(3)],[q],[[0,2,0]],[q]).certified
    assert not certify_pose_segment(a,b,[np.zeros(3)],[q],[],[],[],[],require_free=True,max_depth=4).certified
    assert certify_pose_segment(a,b,[np.zeros(3)],[q],[],[],[[0,0,0]],[np.eye(3)*16],require_free=True).certified


def test_depth_limit_never_accepts_ambiguous_swept_envelope():
    # Midpoint broad envelope crosses the obstacle; small subdivisions avoid it.
    a=np.array([-2,0,0,0.]);b=np.array([2,0,0,0.]);q=np.eye(3)*.01
    fail=certify_pose_segment(a,b,[[0,0,0]],[q],[[0,1,0]],[q],max_depth=0)
    assert not fail.certified and fail.reason=='uncertified_at_depth_limit'
    assert certify_pose_segment(a,b,[[0,0,0]],[q],[[0,1,0]],[q]).certified


def test_bezier_envelope_contains_rotating_offset_body_and_curve():
    rng=np.random.RandomState(9);control=rng.randn(4,4);offset=np.array([.3,.1,0]);q=np.diag([.4,.1,.03])
    c,sweep=bezier_body_envelope(control,offset,q);inverse=np.linalg.inv(sweep)
    for t in np.linspace(0,1,101):
        pose=np.array([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3])@control
        r,_=rotation_yaw(pose[3]);directions=rng.randn(16,3);directions/=np.linalg.norm(directions,axis=1)[:,None]
        pts=pose[:3]+(offset+directions@np.linalg.cholesky(q).T)@r.T
        assert np.max(np.einsum('ni,ij,nj->n',pts-c,inverse,pts-c))<=1+1e-10


def test_bezier_checker_checks_curve_not_straight_chord():
    cp=np.array([[-2,0,0,0],[-1,3,0,0],[1,3,0,0],[2,0,0,0.]])
    q=np.eye(3)*.01
    assert certify_bezier(cp,[[0,0,0]],[q],[[0,0,0]],[q]).certified
    # t=.5 reaches [0,2.25,0], although the straight endpoint chord is clear.
    assert not certify_bezier(cp,[[0,0,0]],[q],[[0,2.25,0]],[q]).certified


def test_spline_prototype_preserves_exact_endpoints_and_height():
    from gmmapro.navigation.pose_spline import refine_pose_spline
    cp=np.zeros((5,4));cp[:,0]=np.linspace(-2,2,5);cp[:,2]=.4
    result=refine_pose_spline(cp,[[0,0,0]],[np.eye(3)*.01],[],[],geometry_contract='bounded_solids',height=.4,outer_iterations=1,num_samples=7)
    assert result.accepted and result.diagnostics['endpoint_error']<1e-12
    np.testing.assert_allclose(result.samples[:,2],.4)


def test_native_statistical_support_cannot_silently_enter_solid_planner():
    from gmmapro.navigation.pose_spline import refine_pose_spline
    with pytest.raises(ValueError,match='native evidence-to-risk'):
        refine_pose_spline(np.zeros((5,4)),[[0,0,0]],[np.eye(3)],[],[],geometry_contract='native_evidence')


@pytest.mark.parametrize('bezier',[False,True])
def test_nonfinite_obstacle_center_is_not_silently_certified(bezier):
    q=np.eye(3);oc=[[np.nan,0,0]]
    with pytest.raises(ValueError,match='finite'):
        if bezier:certify_bezier(np.zeros((4,4)),[[0,0,0]],[q],oc,[q])
        else:certify_pose_segment(np.zeros(4),np.ones(4),[[0,0,0]],[q],oc,[q])
