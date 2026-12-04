"""Run in both pinned planner environments; dependency-specific tests may skip."""
import sys
import os
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision
from gmmapro.navigation.pose_spline_contract import pose7,pose6,unwrap_poses,bernstein_matrix,certify_spans,bspline_to_bezier,WorkspacePoseDomain
from gmmapro.navigation.se3_planner import SE3MeshValidator

FOCI=Path('/data/external/navigation_references/foci')
SPLAT=Path('/data/external/navigation_references/splatnav')


class Domain:
    lo=np.array([-3.,-3.,-3.]);hi=np.array([3.,3.,3.])
    def __call__(self,p):return bool(np.all(p[:3]>self.lo)&np.all(p[:3]<self.hi))
    def segment(self,a,b):return self(a) and self(b)


def test_exp_coordinates_cross_pi_continuously():
    path=np.array([np.r_[np.zeros(3),Rotation.from_euler('z',a).as_quat()] for a in [3.,3.1,3.2,3.3]])
    unwrapped=unwrap_poses(path)
    assert np.allclose(unwrapped[:,5],[3,3.1,3.2,3.3])
    for p,v in zip(path,unwrapped):assert np.allclose(Rotation.from_quat(p[3:]).as_matrix(),Rotation.from_quat(pose7(v)[3:]).as_matrix())


def test_actual_spline_collision_not_chord_collision():
    body=EllipsoidBody();check=SE3Collision(body,[[0,1.125,0]],[np.eye(3)*.08**2])
    cp=np.array([[-1,0,0,0,0,0],[-.3,1.5,0,0,0,0],[.3,1.5,0,0,0,0],[1,0,0,0,0,0]])
    assert check(pose7(cp[0]),pose7(cp[-1]))
    assert not certify_spans([cp],check)['valid']
    tri=np.array([[[0,1.1,-.1],[0,1.2,-.1],[0,1.125,.1]]])
    mesh=SE3MeshValidator(tri,body,[-3]*3,[3]*3)
    assert not certify_spans([cp],check,mesh=mesh)['valid']


def test_continuous_spline_rotation_not_just_endpoint_attitude():
    body=EllipsoidBody((.3,.04,.04));check=SE3Collision(body,[[-.18,.18,0]],[np.eye(3)*.03**2])
    cp=np.zeros((4,6));cp[1:3,5]=np.pi
    assert check(pose7(cp[0]),pose7(cp[-1]))
    assert not certify_spans([cp],check)['valid']


def test_global_support_taylor_bound_for_arbitrary_rotations():
    from gmmapro.navigation.se3_refinement import left_jacobian
    body=EllipsoidBody((.3,.07,.11));rng=np.random.default_rng(7)
    L=body.reach**2/body.axes.min()+body.reach
    for _ in range(100):
        ref=rng.uniform(-5,5,3);d=rng.normal(size=3)*.5;n=rng.normal(size=3)
        g,J=body.plane_constraints(pose7(np.r_[np.zeros(3),ref]),[n],[0])
        upper=g[0]+(J[0,3:]@left_jacobian(ref))@d+.5*L*np.linalg.norm(n)*np.dot(d,d)
        actual=body.support(pose7(np.r_[np.zeros(3),ref+d]),[n])[0]
        assert actual<=upper+1e-10


def test_foci_complete_bspline_intervals_and_derivative_hulls():
    pytest.importorskip('casadi');sys.path.insert(0,str(FOCI))
    from foci.splines.bsplines import spline_eval,get_minvo_hulls,basis_function,spline_eval_at_s
    rng=np.random.default_rng(4);cp=rng.normal(size=(9,6));spans=bspline_to_bezier(cp,basis_function)
    assert len(spans)==6
    assert np.allclose(spans[-1,-1],np.asarray(spline_eval(cp,11))[-1])
    for derivative in range(4):assert len(get_minvo_hulls(cp,derivative))==6
    for t in [.2,1.5,3.8,5.9]:
        eps=1e-5
        for derivative in [1,2,3]:
            numeric=(spline_eval_at_s(cp,t+eps,derivative-1)-spline_eval_at_s(cp,t-eps,derivative-1))/(2*eps)
            assert np.allclose(numeric,spline_eval_at_s(cp,t,derivative),atol=1e-7)


def test_foci_warp_dynamic_covariance_six_dimensional_jacobian():
    pytest.importorskip('casadi');pytest.importorskip('warp');sys.path.insert(0,str(FOCI))
    from foci.convolution.gaussian_body_so3 import ConvolutionBodySO3
    means=np.array([[.4,.3,.2],[-.2,.1,.5]]);cov=np.array([np.diag([.1,.3,.2]),np.diag([.2,.1,.3])])
    shape=np.diag(np.array([.3,.08,.12])**2)
    callback=ConvolutionBodySO3('test_pose_overlap',2,means,cov,shape,device='cpu')
    x=np.array([[.2,.1,.1,.3,.5,.7],[-.2,.3,.4,.1,-.4,.2]])
    value,gradient=callback.value_gradient(x)
    def reference(y):
        total=0
        for p in y:
            R=Rotation.from_rotvec(p[3:]).as_matrix();C=cov+R@shape@R.T;d=p[:3]-means
            total+=np.sum(1000/np.linalg.det(C)*np.exp(-.5*np.einsum('ni,nij,nj->n',d,np.linalg.inv(C),d)))
        return total/(len(y)*len(means))
    assert np.isclose(value,reference(x),rtol=2e-6)
    for i in range(2):
        for j in range(6):
            plus=x.copy();minus=x.copy();plus[i,j]+=1e-5;minus[i,j]-=1e-5
            numeric=(reference(plus)-reference(minus))/2e-5
            assert np.isclose(gradient[i,j],numeric,rtol=2e-5,atol=.002)
    import casadi as cas
    symbol=cas.MX.sym('poses',2,6)
    jac=cas.Function('pose_jacobian',[symbol],[cas.jacobian(callback(symbol),symbol)])
    assert np.allclose(np.asarray(jac(x)),gradient.T.reshape(1,-1),rtol=2e-6)


def test_foci_certified_sample_elimination_preserves_uncertified_gradient():
    pytest.importorskip('casadi');pytest.importorskip('warp');sys.path.insert(0,str(FOCI))
    from foci.convolution.gaussian_body_so3 import ConvolutionBodySO3
    means=np.array([[.4,.3,.2],[-.2,.1,.5]]);cov=np.tile(np.eye(3)*.2,(2,1,1));body=np.diag([.09,.01,.04])
    x=np.array([[.2,.1,.1,.3,.5,.7],[-.2,.3,.4,.1,-.4,.2]])
    full=ConvolutionBodySO3('unmasked',2,means,cov,body,'cpu')
    masked=ConvolutionBodySO3('masked',2,means,cov,body,'cpu',active_samples=[1])
    single=ConvolutionBodySO3('single',1,means,cov,body,'cpu')
    value,grad=masked.value_gradient(x);ref,refgrad=single.value_gradient(x[1:])
    assert np.isclose(value,ref/2) and np.allclose(grad[1],refgrad[0]/2)
    assert np.array_equal(grad[0],np.zeros(6)) and np.allclose(grad[1],full.value_gradient(x)[1][1])
    empty=ConvolutionBodySO3('all_certified',2,means,cov,body,'cpu',active_samples=[])
    assert empty.value_gradient(x)[0]==0 and np.array_equal(empty.value_gradient(x)[1],np.zeros_like(x))


def test_foci_partial_free_coverage_preserves_original_problem():
    pytest.importorskip('casadi');pytest.importorskip('warp');sys.path.insert(0,str(FOCI))
    from foci.planners.planner_so3 import PlannerSO3
    from gmmapro.navigation.certified_free import CertifiedFreeAtlas
    body=EllipsoidBody();means=np.array([[0.,2,0]]);cov=np.array([np.eye(3)*.01])
    atlas=CertifiedFreeAtlas(means,cov,[[-.8,0,0]],[np.diag([.12,.5,.5])],[-3]*3,[3]*3,radius=0,proposal_sigma=3)
    check=SE3Collision(body,means,cov,atlas=atlas)
    planner=PlannerSO3(check,WorkspacePoseDomain(body,[-3]*3,[3]*3),num_control_points=8,num_samples=20)
    _,info=planner.plan(pose7(np.array([-1.,0,0,0,0,0])),pose7(np.array([1.,0,0,0,0,0])))
    assert info['proposed_free_hulls']>0 and info['free_hulls']==0 and not info['free_fast_problem']
    assert info['soft_overlap_samples']==20 and info['certified_overlap_samples']==0
    assert info['solver_success'] and info['native_spline_certificate']['valid']


@pytest.mark.parametrize('free',[False,True])
@pytest.mark.parametrize('rotate_only',[False,True])
def test_splat_official_pipeline_optimizes_nonzero_three_axis_attitude(free,rotate_only):
    pytest.importorskip('cvxpy');pytest.importorskip('clarabel');pytest.importorskip('torch')
    sys.path.insert(0,str(SPLAT))
    from splatplan.splatplan_so3 import SplatPlanSO3
    from gmmapro.navigation.splatnav_comparison import gsplat
    from gmmapro.navigation.certified_free import CertifiedFreeAtlas
    body=EllipsoidBody((.12,.08,.06));means=np.array([[0,2,1.]])
    cov=np.array([np.eye(3)*.05**2]);atlas=None
    if free:atlas=CertifiedFreeAtlas(means,cov,[[0,0,0]],[np.eye(3)],[-3]*3,[3]*3,radius=0,proposal_sigma=3.)
    check=SE3Collision(body,means,cov,atlas=atlas)
    planner=SplatPlanSO3(gsplat(means,cov),check,WorkspacePoseDomain(body,[-3]*3,[3]*3))
    start=pose7(np.array([-.5,0,-.3,.1,.2,.3]));goal=pose7(np.array([.5,0,.4,.5,-.3,.7]))
    if rotate_only:goal[:3]=start[:3]
    path,details=planner.generate_path(start,goal)
    assert details['solver_success'] and details['native_spline_certificate']['valid']
    assert np.allclose(path[[0,-1],:3],[start[:3],goal[:3]],atol=1e-5)
    assert np.linalg.norm(pose6(path[-1])[3:]-pose6(path[0])[3:])>.4
    assert details['initializer']=='PoseAStar' and 'SplatPlanSO3' in details['upstream_entry']
    assert details['free_corridors']>0 if free else details['free_corridors']==0
    assert np.allclose(planner.evaluate_x(planner.max_time()),path[-1])
    assert planner.evaluate_dx(planner.max_time()/2).shape==(6,)


@pytest.mark.parametrize('free',[False,True])
@pytest.mark.parametrize('rotate_only',[False,True])
def test_foci_official_solver_end_to_end_rotating_body(free,rotate_only):
    pytest.importorskip('casadi');pytest.importorskip('warp');sys.path.insert(0,str(FOCI))
    from foci.planners.planner_so3 import PlannerSO3
    from gmmapro.navigation.certified_free import CertifiedFreeAtlas
    body=EllipsoidBody((.12,.08,.06));means=np.array([[0,2,1.]])
    cov=np.array([np.eye(3)*.05**2]);atlas=None
    if free:atlas=CertifiedFreeAtlas(means,cov,[[0,0,0]],[np.eye(3)],[-3]*3,[3]*3,radius=0,proposal_sigma=3.)
    collision=SE3Collision(body,means,cov,atlas=atlas)
    planner=PlannerSO3(collision,WorkspacePoseDomain(body,[-3]*3,[3]*3),device='cpu',num_control_points=8,num_samples=20)
    start=pose7(np.array([-.5,0,-.3,.1,.2,.3]));goal=pose7(np.array([.5,0,.4,.5,-.3,.7]))
    if rotate_only:goal[:3]=start[:3]
    path,details=planner.plan(start,goal)
    assert details['solver_success'] and details['native_spline_certificate']['valid'],details
    assert details['constraint_violation']<1e-5
    assert np.allclose(path[[0,-1],:3],[start[:3],goal[:3]],atol=1e-5)
    assert np.allclose(pose6(path[-1]),pose6(goal),atol=1e-5)
    assert details['initializer']=='PoseAStar'
    assert np.allclose(planner.evaluate_x(planner.max_time()),path[-1])
    assert planner.evaluate_dx(planner.max_time()/2).shape==(6,)
    assert details['free_hulls']>0 if free else details['free_hulls']==0


def test_workspace_checks_full_rotating_body_not_only_centers():
    body=EllipsoidBody((.3,.04,.05));domain=WorkspacePoseDomain(body,[-1,-.1,-1],[1,.1,1])
    start=pose7(np.zeros(6));goal=pose7(np.array([0,0,0,0,0,np.pi]))
    assert domain(start) and domain(goal)
    assert not domain.segment(start,goal)


@pytest.mark.parametrize('wall_count',[1,2])
def test_splat_rotated_body_planes_preserve_narrow_passage(wall_count):
    pytest.importorskip('cvxpy');pytest.importorskip('torch');sys.path.insert(0,str(SPLAT))
    import torch
    from splatplan.splatplan_so3 import SplatPlanSO3
    from gmmapro.navigation.splatnav_comparison import gsplat
    body=EllipsoidBody((.25,.035,.06));means=np.array([[0,.14,0],[0,-.14,0]])
    shapes=np.array([np.diag([1.,.035**2,1.])]*2)
    means,shapes=means[:wall_count],shapes[:wall_count]
    check=SE3Collision(body,means,shapes)
    planner=SplatPlanSO3(gsplat(means,shapes),check,WorkspacePoseDomain(body,[-3]*3,[3]*3))
    segment=np.array([[-.4,0,0],[.4,0,0]])
    data=planner.collision_set.compute_set_one_step(torch.tensor(segment,dtype=torch.float64))
    assert len(data['primitive_ids'])==wall_count
    data.update(body_rotation=torch.eye(3,dtype=torch.float64),body_scales=torch.tensor(body.axes))
    A,b=planner.get_polytope_from_outputs(data);A,b=A.numpy(),b.numpy()
    for point in segment:
        assert np.max(body.plane_constraints(pose7(np.r_[point,[0,0,0]]),A,b)[0])<0
    # A circumsphere would be wider than this passage; true support must fit.
    assert .25>.14-.035


def test_time_evaluation_world_angular_velocity():
    from gmmapro.navigation.pose_spline_contract import evaluate_pose_spline
    cp=np.linspace([0,0,0,.2,-.3,.5],[1,2,3,.7,.4,-.2],7)[None]
    p,v=evaluate_pose_spline(cp,4.,1.7);eps=1e-5
    a,_=evaluate_pose_spline(cp,4.,1.7-eps);b,_=evaluate_pose_spline(cp,4.,1.7+eps)
    numeric=(Rotation.from_quat(b[3:])*Rotation.from_quat(a[3:]).inv()).as_rotvec()/(2*eps)
    assert np.allclose(numeric,v[3:],atol=1e-9)
    assert np.allclose((b[:3]-a[:3])/(2*eps),v[:3],atol=1e-9)


@pytest.mark.skipif(os.environ.get('GMMAP_SO3_CUDA_TEST')!='1',reason='requires explicitly selected idle GPU')
def test_warp_cpu_cuda_value_and_six_coordinate_gradient_agreement():
    pytest.importorskip('casadi');pytest.importorskip('warp');sys.path.insert(0,str(FOCI))
    from foci.convolution.gaussian_body_so3 import ConvolutionBodySO3
    rng=np.random.default_rng(11);means=rng.normal(size=(20,3));shape=np.diag([.04,.01,.02])
    cov=np.tile(np.diag([.1,.2,.3]),(20,1,1));poses=rng.normal(size=(8,6))
    cpu=ConvolutionBodySO3('cpu_compare',8,means,cov,shape,'cpu').value_gradient(poses)
    gpu=ConvolutionBodySO3('gpu_compare',8,means,cov,shape,'cuda:0').value_gradient(poses)
    assert np.allclose(cpu[0],gpu[0],rtol=2e-6,atol=1e-4)
    assert np.allclose(cpu[1],gpu[1],rtol=3e-5,atol=.003)
