import numpy as np
from gmmapro.real_capture.complete_ground import horizontal_samples


def test_horizontal_samples_are_actual_floor_points_and_no_invalid_fill():
    h,w=100,100;K=np.array([[80,0,50],[0,80,50],[0,0,1.]])
    rr=np.arange(h)[:,None];depth=np.broadcast_to(.65*80/np.maximum(rr-50,1),(h,w)).copy()
    T=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,.65],[0,0,0,1.]])
    points=horizontal_samples(depth,K,T)
    assert len(points)>50
    np.testing.assert_allclose(points[:,2],0,atol=1e-12)
    assert not len(horizontal_samples(np.zeros_like(depth),K,T))


def test_vertical_wall_is_not_ground():
    K=np.array([[80,0,50],[0,80,50],[0,0,1.]])
    T=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,.65],[0,0,0,1.]])
    assert not len(horizontal_samples(np.ones((100,100)),K,T))
