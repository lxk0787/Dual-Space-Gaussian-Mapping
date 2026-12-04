import numpy as np
from gmmapro.real_capture.depth_consistency import conservative_depth,free_contradictions


def check(depth):
    K=np.array([[50.,0,32],[0,50,24],[0,0,1]]);d,v=conservative_depth(depth)
    return free_contradictions(np.array([[0.,0,1.]]),K,np.eye(4),[(np.eye(4),d,v,t) for t in [0.,1.,2.]])[0][0]


def test_only_observed_farther_background_can_remove_a_source_surface():
    assert check(np.full((48,64),2.))
    assert not check(np.full((48,64),1.))
    assert not check(np.full((48,64),.5))  # Occlusion is NOT observed free space.
    assert not check(np.zeros((48,64)))   # Missing depth is NOT free space.


def test_mixed_depth_boundary_and_invalid_neighbors_never_count_as_free():
    depth=np.full((48,64),2.);depth[24,31]=.5;assert not check(depth)
    depth[24,31]=0;assert not check(depth)


def test_correlated_instantaneous_votes_do_not_establish_a_transient_surface():
    d,v=conservative_depth(np.full((48,64),2.));K=np.array([[50.,0,32],[0,50,24],[0,0,1]])
    mask,_=free_contradictions([[0.,0,1]],K,np.eye(4),[(np.eye(4),d,v,t) for t in [0.,.1,.2]])
    assert not mask[0]
