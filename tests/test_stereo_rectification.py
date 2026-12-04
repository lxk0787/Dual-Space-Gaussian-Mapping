import numpy as np
import pytest

from gmmapro.outdoor.stereo_depth import RectifiedStereoCalibration
from gmmapro.outdoor.stereo_rectification import StereoPairRectification


def pair():
    k=np.array([[80.,0,110.],[0,80.,39.],[0,0,1.]])
    tl=np.array([.061,-.0014,.0062]);tr=tl+np.array([-.535,.00331,-.00288])
    return np.c_[k,k@tl],np.c_[k,k@tr]


def test_actual_yz_translation_is_rectified_not_ignored():
    left,right=pair()
    with pytest.raises(ValueError,match='along rectified x'):
        RectifiedStereoCalibration.from_projection(left,right)
    rect=StereoPairRectification.from_projection(left,right,(80,240))
    xyz=np.array([[-1,.3,4],[1,-.2,6],[0,0,10.]])
    xr=xyz+rect.translation_right_from_left
    a=(xyz@rect.rotation_left.T)@rect.projection_left[:,:3].T
    b=(xr@rect.rotation_right.T)@rect.projection_right[:,:3].T
    a=a[:,:2]/a[:,2:];b=b[:,:2]/b[:,2:]
    assert np.allclose(a[:,1],b[:,1],atol=1e-10)
    z=rect.calibration.focal_x*rect.calibration.baseline_m/(a[:,0]-b[:,0])
    assert np.allclose(z,(xyz@rect.rotation_left.T)[:,2],atol=1e-10)


def test_restored_depth_is_original_left_camera_z_and_invalid_is_not_filled():
    rect=StereoPairRectification.from_projection(*pair(),(80,240))
    yy,xx=np.indices((80,240),dtype=np.float64)
    ray=np.stack((xx,yy,np.ones_like(xx)),axis=-1)@np.linalg.inv(rect.projection_left[:,:3]).T
    original_ray=ray@rect.rotation_left
    # Analytic frontoparallel plane in ORIGINAL left camera, not rectified z.
    rect_z=5./original_ray[:,:,2]
    native=rect.restore_depth(rect_z,max_depth_m=10.)
    assert np.isfinite(native[10:-10,10:-10]).all()
    assert np.allclose(native[10:-10,10:-10],5.,atol=.002)
    invalid=rect.restore_depth(np.full((80,240),np.nan),max_depth_m=10.)
    assert np.isnan(invalid).all()
    with pytest.raises(ValueError):
        rect.restore_depth(np.zeros((10,10)),max_depth_m=10.)
