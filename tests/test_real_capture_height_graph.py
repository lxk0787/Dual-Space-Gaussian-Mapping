import numpy as np
from gmmapro.real_capture.height_graph import plane_pair_residual,verify_overlap


def test_matched_plane_does_not_force_fixed_body_height():
    A=np.eye(4);B=np.eye(4);B[:3,3]=[1,2,.2]
    assert abs(plane_pair_residual(A,B,[0,0,1],.4,.6))<1e-12
    assert abs(plane_pair_residual(A,B,[0,0,1],.4,.4)-.2)<1e-12


def test_depth_patch_overlap_rejects_parallel_but_distinct_levels():
    points=np.array([(x,y,-.4) for x in np.linspace(-1,1,10) for y in np.linspace(-1,1,10)])
    a=dict(normal=np.array([0,0,1.]),offset=.4,points=points)
    assert verify_overlap(a,a,np.eye(4))['accepted']
    T=np.eye(4);T[2,3]=.2
    assert not verify_overlap(a,a,T)['accepted']
    T=np.eye(4);T[0,3]=10
    assert not verify_overlap(a,a,T)['accepted']
