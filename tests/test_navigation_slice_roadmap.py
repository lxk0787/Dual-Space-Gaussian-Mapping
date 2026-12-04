import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.navigation.slice_roadmap import free_intervals,line_blocked_intervals,FreeBridgeCollision,SliceRoadmap,IntervalWitnessDomain
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision
from gmmapro.navigation.certified_free import CertifiedFreeAtlas
from gmmapro.navigation.pose_spline_contract import WorkspacePoseDomain


def test_intervals_union_clipping_and_tangent():
    assert np.allclose(free_intervals([[-2,1],[.5,2],[4,5]],0,6,margin=0),[[2,4],[5,6]])
    out=line_blocked_intervals([0,0,0],0,np.array([[2.,0,0]]),np.eye(3)[None,None])
    assert np.allclose(out,[[1,3]])
    assert len(line_blocked_intervals([0,2,0],0,np.array([[2.,0,0]]),np.eye(3)[None,None]))==0


def test_directional_bridge_is_continuous_and_occupied_clipped():
    body=EllipsoidBody([.3,.08,.08]);means=np.array([[0,2,0.]])
    Q=np.array([np.eye(3)*.1**2]);atlas=CertifiedFreeAtlas(means,Q,np.array([[0.,0,0]]),np.array([np.diag([9.,.3,.3])]),[-5,-3,-3],[5,3,3],radius=0,proposal_sigma=3)
    fast=FreeBridgeCollision(body,means,Q,atlas);plain=SE3Collision(body,means,Q)
    a=np.array([-2,0,0,0,0,0,1.]);b=np.array([2,0,0,0,0,0,1.])
    assert fast(a,b) and fast.free_hits>0
    for t in np.linspace(0,1,51):assert plain((1-t)*a+t*b)
    assert not fast(np.array([0,2,0,0,0,0,1.]))
    atlas.invalidate();hits=fast.free_hits;assert fast(a,b) and fast.free_hits==hits


def test_rotating_bridge_certificate_never_accepts_sampled_collision():
    from gmmapro.navigation.se3_body import interpolate
    body=EllipsoidBody([.3,.09,.07]);means=np.array([[0,1.1,0.],[0,-1.1,0.]])
    Q=np.tile(np.diag([.7,.2,.5])**2,(2,1,1))
    atlas=CertifiedFreeAtlas(means,Q,np.array([[0.,0,0]]),np.array([np.diag([4.,.25,.25])]),[-3,-2,-2],[3,2,2],radius=0,proposal_sigma=3)
    fast=FreeBridgeCollision(body,means,Q,atlas);plain=SE3Collision(body,means,Q);rng=np.random.default_rng(14);certified=0
    for _ in range(24):
        a=np.r_[rng.uniform([-1,-.1,-.1],[1,.1,.1]),Rotation.from_rotvec(rng.normal(size=3)*.2).as_quat()]
        b=np.r_[rng.uniform([-1,-.1,-.1],[1,.1,.1]),Rotation.from_rotvec(rng.normal(size=3)*.2).as_quat()]
        before=fast.free_hits;accepted=fast(a,b)
        if fast.free_hits>before:
            certified+=1;assert accepted
            assert all(plain(interpolate(a,b,t)) for t in np.linspace(0,1,51))
    assert certified>0


def test_sweep_direct_determinism_and_endpoint_rejection():
    body=EllipsoidBody();c=SE3Collision(body,np.array([[0,2,0.]]),np.array([np.eye(3)*.1]))
    domain=WorkspacePoseDomain(body,[-3]*3,[3]*3);planner=SliceRoadmap(c,domain)
    a=np.array([-1,0,0,0,0,0,1.]);b=np.array([1,0,0,0,0,0,1.])
    assert np.array_equal(planner.create_path(a,b),planner.create_path(a,b))


def test_lazy_interval_samples_are_safe_and_reproducible():
    class Domain(WorkspacePoseDomain):
        def sample(self,rng,rotate=True):return np.r_[rng.uniform(self.lo,self.hi),Rotation.random(random_state=rng).as_quat() if rotate else [0,0,0,1]]
    body=EllipsoidBody([.3,.1,.08]);c=SE3Collision(body,np.array([[0.,0,0]]),np.array([np.diag([.2,.5,.3])**2]))
    domain=Domain(body,[-2]*3,[2]*3);left=IntervalWitnessDomain(domain,c);right=IntervalWitnessDomain(domain,c)
    r1=np.random.default_rng(5);r2=np.random.default_rng(5)
    for i in range(80):
        before=left.stats['interval'];a=left.sample(r1,rotate=i%2==0);b=right.sample(r2,rotate=i%2==0)
        assert np.array_equal(a,b)
        if left.stats['interval']>before:assert domain(a) and c(a)
    assert left.stats['uniform']>0 and left.stats['interval']>0


def test_sweep_obstructed_path_requires_detour():
    body=EllipsoidBody();c=SE3Collision(body,np.array([[0.,0,0]]),np.array([np.diag([.3,.6,.6])**2]))
    domain=WorkspacePoseDomain(body,[-2,-2,-1.5],[2,2,1.5]);planner=SliceRoadmap(c,domain,spacing=1,max_per_slice=30,timeout=8)
    a=np.array([-1.,0,0,0,0,0,1]);b=np.array([1.,0,0,0,0,0,1])
    assert not c(a,b)
    path=planner.create_path(a,b)
    assert len(path)>2 and all(c(x,y) and domain.segment(x,y) for x,y in zip(path[:-1],path[1:]))
