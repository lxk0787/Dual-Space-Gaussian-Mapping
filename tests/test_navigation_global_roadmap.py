import numpy as np
from gmmapro.navigation.global_roadmap import RadiusBucketIndex,IndexedDualSpace,FixedNodeRoadmap
from gmmapro.navigation.ellipsoid_planner import DualSpace


def test_radius_buckets_equal_exhaustive_candidates_across_scales():
    rng=np.random.RandomState(11);c=rng.randn(800,3)*50;r=10**rng.uniform(-3,3,800)
    index=RadiusBucketIndex(c,r)
    for _ in range(30):
        a,b=rng.randn(2,3)*100;mid=(a+b)/2;half=np.linalg.norm(a-b)/2
        expected=np.flatnonzero(np.linalg.norm(c-mid,axis=1)<=r+half+1e-10)
        np.testing.assert_array_equal(index.segment(a,b),expected)


def test_indexed_edge_matches_existing_checker():
    args=(np.array([[1.,0,0]]),np.eye(3)[None]*.1,np.array([[0.,0,0]]),np.eye(3)[None]*100,np.eye(3)*.01)
    a,b=DualSpace(*args),IndexedDualSpace(*args)
    rng=np.random.RandomState(0)
    for p,q in rng.randn(40,2,3)*4:assert a.edge_valid(p,q)==b.edge_valid(p,q)
    nodes=np.array([[-2.,0,0],[-2,1,0],[0,2,0],[2,2,0]])
    graph=FixedNodeRoadmap(b,nodes,3)
    result=graph.plan(nodes[0],nodes[-1])
    assert result.success
    assert all(a.edge_valid(p,q) for p,q in zip(result.path[:-1],result.path[1:]))
