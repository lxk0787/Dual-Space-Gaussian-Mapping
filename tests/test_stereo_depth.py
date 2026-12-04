import numpy as np
import pytest
from gmmapro.outdoor.stereo_depth import RectifiedStereoCalibration


def projections():
    left=np.array([[100,0,60,20],[0,100,40,0],[0,0,1,0]],float)
    right=np.array([[100,0,58,-30],[0,100,40,0],[0,0,1,0]],float)
    return left,right


def test_metric_depth_accounts_for_nonzero_left_translation_and_principal_offset():
    c=RectifiedStereoCalibration.from_projection(*projections())
    assert c.baseline_m==.5 and c.principal_x_offset==2
    # z=10 has uL-uR=100*.5/10 + (60-58)=7, not 5.
    assert c.depth(np.array([[7.]]),remove_invisible=False)[0,0]==10.
    assert c.depth(np.array([[3.5]]),scale=.5,remove_invisible=False)[0,0]==10.


def test_visibility_nonpositive_disparity_and_range():
    c=RectifiedStereoCalibration.from_projection(*projections())
    d=np.full((1,12),7.)
    depth=c.depth(d,max_depth_m=10.)
    assert np.isnan(depth[0,:7]).all() and (depth[0,7:]==10.).all()
    assert np.isnan(c.depth(d,max_depth_m=9.)).all()
    assert np.isnan(c.depth(np.array([[0.,2.,np.nan,np.inf]]),remove_invisible=False)).all()


def test_reversed_or_nonrectified_calibration_rejected():
    left,right=projections()
    with pytest.raises(ValueError): RectifiedStereoCalibration.from_projection(right,left)
    right[1,3]=1
    with pytest.raises(ValueError): RectifiedStereoCalibration.from_projection(left,right)


def test_ray_reconstruction_matches_rectified_projections():
    left,right=projections()
    point=np.array([1.,.4,5.,1.])
    pl,pr=left@point,right@point
    d=pl[0]/pl[2]-pr[0]/pr[2]
    c=RectifiedStereoCalibration.from_projection(left,right)
    assert c.depth(np.array([[d]]),remove_invisible=False)[0,0]==pytest.approx(5.)


def test_invalid_direct_calibration_and_overflow_depth_rejected():
    with pytest.raises(ValueError):
        RectifiedStereoCalibration(100., 0., 0.)
    with pytest.raises(ValueError):
        RectifiedStereoCalibration(100., .5, np.nan)
    c = RectifiedStereoCalibration(100., .5, 0.)
    assert np.isnan(c.depth(np.array([[1e-300]]), remove_invisible=False)).all()
