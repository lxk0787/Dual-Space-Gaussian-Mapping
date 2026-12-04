import numpy as np
from gmmapro.real_capture.depth_region_free import DepthFreeFrustum


def fixture(depth):return DepthFreeFrustum(depth,np.array([[50.,0,32],[0,50.,32],[0,0,1]]),np.eye(4))


def test_whole_box_not_just_center_must_be_observed_free():
    depth=np.full((64,64),5.);f=fixture(depth)
    assert f.boxes([[-.1,-.1,1]],[[.1,.1,2]])[0]
    assert not f.boxes([[-.1,-.1,1]],[[.1,.1,5.1]])[0]
    assert not f.boxes([[5,0,1]],[[6,1,2]])[0]
    depth[30:34,30:34]=0;assert not fixture(depth).boxes([[-.1,-.1,1]],[[.1,.1,2]])[0]
    depth[30:34,30:34]=1;assert not fixture(depth).boxes([[-.1,-.1,1]],[[.1,.1,2]])[0]


def test_min_pool_bound_implies_all_covered_pixel_rays_are_free():
    rng=np.random.default_rng(9);depth=rng.uniform(3,6,(64,64));f=fixture(depth)
    low=rng.uniform([-.15,-.15,.6],[.05,.05,1.2],(100,3));high=low+[.1,.1,.2]
    accepted=f.boxes(low,high)
    for a,b in zip(low[accepted],high[accepted]):
        points=rng.uniform(a,b,(300,3));uv=points[:,:2]/points[:,2:]*50+32;ij=np.rint(uv).astype(int)
        assert np.all(depth[ij[:,1],ij[:,0]]>points[:,2]+.135+.02*points[:,2])
