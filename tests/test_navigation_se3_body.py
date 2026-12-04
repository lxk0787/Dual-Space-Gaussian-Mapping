import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,pose,interpolate,angular_distance
from gmmapro.navigation.se3_planner import SE3MeshValidator,triangle_distance_to_origin,plan_se3
from gmmapro.navigation.certified_free import CertifiedFreeAtlas


def state(x=(0,0,0),angles=(0,0,0)):
    return np.r_[x,Rotation.from_euler('xyz',angles).as_quat()]


def shifted(p,i,step):
    p=p.copy()
    if i<3:p[i]+=step
    else:p[3:]=(Rotation.from_rotvec(np.eye(3)[i-3]*step)*Rotation.from_quat(p[3:])).as_quat()
    return p


def test_quaternion_validation_shortest_arc_and_sign():
    a=state(angles=(.4,.3,3.1));b=state(angles=(.4,.3,-3.1));negative=b.copy();negative[3:]*=-1
    assert angular_distance(a,b)<.1
    assert np.allclose(interpolate(a,b,.5),interpolate(a,negative,.5))
    for q in [[0]*7,[0]*6,[np.nan]*7]:
        with pytest.raises(ValueError):pose(q)


def test_arbitrary_roll_pitch_yaw_not_circumsphere():
    body=EllipsoidBody((.3,.06,.08));p=state(angles=(.43,.77,.21))
    R=Rotation.from_quat(p[3:]).as_matrix()
    assert np.allclose(body.shape(p),R@np.diag(body.axes**2)@R.T)
    obstacle=R@np.array([0,.12,0])
    check=SE3Collision(body,[obstacle],[np.eye(3)*.02**2])
    assert check(p)
    assert np.linalg.norm(obstacle)<body.reach+.02  # circumsphere would reject
    aligned=state(angles=Rotation.from_matrix(R@Rotation.from_euler('z',np.pi/2).as_matrix()).as_euler('xyz'))
    assert not check(aligned)


def test_rotation_midpoint_collision_with_clear_endpoints():
    body=EllipsoidBody((.3,.05,.05));obs=np.array([[.19,.19,0.]])
    check=SE3Collision(body,obs,[np.eye(3)*.035**2])
    a,b=state(),state(angles=(0,0,np.pi/2))
    assert check(a) and check(b)
    assert not check(a,b)


def test_full_3d_pitch_rotation_and_swept_mesh():
    body=EllipsoidBody((.3,.05,.07));a=state();b=state(angles=(0,np.pi/2,0))
    tri=np.array([[[.19,-.03,-.22],[.19,.03,-.22],[.19,0,-.16]]])
    mesh=SE3MeshValidator(tri,body,[-2]*3,[2]*3)
    assert mesh.segment(a,a) and mesh.segment(b,b)
    assert not mesh.segment(a,b)
    assert mesh.segment(state((1,0,0)),state((1,0,0),(1,1,1)))


def test_support_and_overlap_gradients_all_six_dofs():
    body=EllipsoidBody((.3,.12,.08));p=state((.3,.2,.1),(.5,.7,.4))
    A=np.array([[1,2,3.],[-2,1,1.],[0,1,0.]])
    b=np.ones(3);value,jac=body.plane_constraints(p,A,b)
    means=np.array([[.2,-.1,.5],[.1,.3,.1]])
    cov=np.array([np.diag([.2,.3,.1]),np.diag([.1,.15,.2])])
    cost,g=body.overlap(p,means,cov)
    for i in range(6):
        plus,minus=shifted(p,i,1e-6),shifted(p,i,-1e-6)
        numeric=(body.plane_constraints(plus,A,b)[0]-body.plane_constraints(minus,A,b)[0])/2e-6
        assert np.allclose(jac[:,i],numeric,atol=1e-7)
        numeric=(body.overlap(plus,means,cov)[0]-body.overlap(minus,means,cov)[0])/2e-6
        assert np.isclose(g[i],numeric,atol=1e-7)
    assert np.any(abs(g[3:])>1e-3)


def test_free_cells_use_actual_body_support_not_point_membership():
    body=EllipsoidBody((.3,.05,.05))
    atlas=CertifiedFreeAtlas(np.empty((0,3)),np.empty((0,3,3)),[[0,0,0]],[np.diag([.01,.64,.64])],[-2]*3,[2]*3,radius=0)
    check=SE3Collision(body,[],np.empty((0,3,3)),atlas=atlas)
    assert not check._free_envelope(np.zeros(3),body.shape(state()))
    assert check._free_envelope(np.zeros(3),body.shape(state(angles=(0,0,np.pi/2))))
    atlas.invalidate()
    assert not check._free_envelope(np.zeros(3),body.shape(state(angles=(0,0,np.pi/2))))
    with pytest.raises(ValueError,match='match exactly'):
        SE3Collision(body,[[0,0,0]],[np.eye(3)],atlas=atlas)


def test_triangle_distance_and_empty_scene():
    triangles=np.array([[[1,-1,-1],[1,1,-1],[1,0,1]],[[2,0,0]]*3])
    assert np.allclose(triangle_distance_to_origin(triangles),[1,2])
    body=EllipsoidBody();check=SE3Collision(body,[],np.empty((0,3,3)))
    assert check(state(),state((1,1,1),(1.2,.8,.6)))


def test_rrt_returns_actual_rotating_poses_and_is_deterministic():
    body=EllipsoidBody();check=SE3Collision(body,[],np.empty((0,3,3)))
    class Domain:
        def segment(self,a,b):return True
    start=state();goal=state((1,1,1),(.3,.4,.5))
    path,_=plan_se3(start,goal,check,Domain())
    assert path.shape==(2,7) and angular_distance(*path)>.5
    assert np.allclose(path,plan_se3(start,goal,check,Domain())[0])
    with pytest.raises(ValueError):plan_se3(start,goal,check,Domain(),rotate=False)


def test_swept_no_false_accept_against_dense_pose_checks():
    rng=np.random.default_rng(9);body=EllipsoidBody((.24,.11,.06))
    for _ in range(15):
        check=SE3Collision(body,rng.uniform(-.4,.4,(5,3)),np.tile(np.eye(3)*.04**2,(5,1,1)))
        a=np.r_[rng.uniform(-.5,.5,3),Rotation.random(random_state=rng).as_quat()]
        b=np.r_[rng.uniform(-.5,.5,3),Rotation.random(random_state=rng).as_quat()]
        if check(a,b):assert all(check(interpolate(a,b,t)) for t in np.linspace(0,1,51))


def test_so3_refinement_uses_full_lie_increment_and_preserves_endpoints():
    from gmmapro.navigation.se3_refinement import refine_se3,left_jacobian
    w=np.array([.2,-.3,.1]);R=Rotation.from_rotvec(w)
    for k in range(3):
        eps=1e-6;shift=Rotation.from_rotvec(w+eps*np.eye(3)[k])*R.inv()
        assert np.allclose(shift.as_rotvec()/eps,left_jacobian(w)[:,k],atol=1e-6)
    body=EllipsoidBody();check=SE3Collision(body,[],np.empty((0,3,3)))
    class Domain:
        def segment(self,a,b):return True
    path=np.array([state(),state((.5,.2,.1),(.2,.3,.4)),state((1,0,0),(.4,.6,.8))])
    new,details=refine_se3(path,check,Domain())
    assert details['accepted'] and details['objective_after']<details['objective_before']
    assert np.allclose(new[[0,-1]],path[[0,-1]])
    assert all(check(a,b) for a,b in zip(new[:-1],new[1:]))
