import numpy as np
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision
from gmmapro.navigation.certified_free import CertifiedFreeAtlas
from gmmapro.navigation.pose_spline_contract import pose7,bernstein_matrix,span_envelope
from gmmapro.navigation.free_pose_support import select_free_hull,support_majorant,occupied_initializer_collision


def test_long_thin_curve_uses_directional_support_not_enclosing_ball():
    body=EllipsoidBody((.12,.06,.05));means=np.array([[0.,2,0]])
    Q=np.array([np.eye(3)*.01])
    atlas=CertifiedFreeAtlas(means,Q,[[0,0,0]],[np.diag([4.,.04,.04])],[-5]*3,[5]*3,radius=0,proposal_sigma=3)
    check=SE3Collision(body,means,Q,atlas=atlas)
    cp=np.linspace([-2,0,0,0,0,0],[2,0,0,0,0,0],7)
    cell,anchor=select_free_hull(cp,check)
    p,envelope,*_=span_envelope(cp,body)
    assert np.any(cell.A@p[:3]+np.sqrt(np.einsum('ni,ij,nj->n',cell.A,envelope,cell.A))>=cell.b)
    for six in bernstein_matrix(6,np.linspace(0,1,201))@cp:
        assert np.all(body.plane_constraints(pose7(six),cell.A,cell.b)[0]<0)
    assert occupied_initializer_collision(check).atlas is None
    atlas.invalidate()
    assert select_free_hull(cp,check) is None


def test_majorant_bounds_full_polynomial_with_varying_three_axis_rotation():
    rng=np.random.default_rng(42);body=EllipsoidBody((.3,.06,.12))
    A=rng.normal(size=(12,3));b=np.ones(12)*5
    for _ in range(20):
        cp=rng.normal(size=(7,6))*.3
        bounds,_=support_majorant(cp,body,A,b)
        for t in np.linspace(0,1,21):
            weights=bernstein_matrix(6,[t])[0]
            actual=body.plane_constraints(pose7(weights@cp),A,b)[0]
            assert np.all(actual<=weights@bounds+1e-10)


def test_collision_free_shortcut_does_not_change_occupied_veto():
    body=EllipsoidBody();means=np.array([[0.,0,0]])
    Q=np.array([np.eye(3)*.04])
    atlas=CertifiedFreeAtlas(means,Q,[[1,0,0]],[np.eye(3)*.25],[-3]*3,[3]*3,radius=0,proposal_sigma=3)
    a=SE3Collision(body,means,Q,atlas=atlas);b=occupied_initializer_collision(a)
    rng=np.random.default_rng(2)
    for _ in range(20):
        start=pose7(np.r_[rng.uniform(-1,1,3),rng.uniform(-.3,.3,3)])
        goal=pose7(np.r_[rng.uniform(-1,1,3),rng.uniform(-.3,.3,3)])
        assert a(start,goal)==b(start,goal)


def test_batched_ground_support_matches_original_sample_contract():
    from gmmapro.navigation.ground_domain import GroundSupport
    from gmmapro.navigation.se3_planner import GroundPoseDomain
    from gmmapro.navigation.se3_body import angular_distance,interpolate
    xy=np.stack(np.meshgrid(np.linspace(-2,2,71),np.linspace(-2,2,71)),-1).reshape(-1,2)
    support=GroundSupport(np.c_[xy,np.zeros(len(xy))]);body=EllipsoidBody()
    domain=GroundPoseDomain(support,body,[-3]*3,[3]*3)
    rng=np.random.default_rng(42)
    for _ in range(40):
        a=pose7(np.r_[rng.uniform(-2.2,2.2,2),support.z,rng.uniform(-.12,.12,2),rng.uniform(-3,3)])
        b=pose7(np.r_[rng.uniform(-2.2,2.2,2),support.z,rng.uniform(-.12,.12,2),rng.uniform(-3,3)])
        n=max(2,int(np.ceil((np.linalg.norm(b[:3]-a[:3])+body.reach*angular_distance(a,b))/.04))+1)
        original=all(domain(interpolate(a,b,t)) for t in np.linspace(0,1,n))
        assert domain.segment(a,b)==original


def test_initializer_preserves_frozen_orientation_graph_route():
    from gmmapro.navigation.pose_spline_contract import PoseAStar,WorkspacePoseDomain
    body=EllipsoidBody();check=SE3Collision(body,[[0,0,0]],[np.eye(3)*.2**2])
    domain=WorkspacePoseDomain(body,[-2]*3,[2]*3)
    start=pose7(np.array([-1.,0,0,0,0,0]));goal=pose7(np.array([1.,0,0,0,0,0]))
    route=PoseAStar(check,domain,spacing=.4,timeout=20).create_path(start,goal)
    # Golden from integration 47e1b7a PoseAStar with identical collision/domain.
    expected=np.array([[-1,0,0],[-.2,-.2,-.2],[.6,-.2,-.2],[1,0,0]])
    assert route.shape==(4,7) and np.allclose(route[:,:3],expected,atol=1e-12)
    assert np.array_equal(route[:,3:],np.tile([0.,0.,0.,1.],(4,1)))
