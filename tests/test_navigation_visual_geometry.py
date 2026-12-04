import numpy as np
import pytest
from gmmapro.navigation.visual_geometry import ellipsoid_surface,select_object_geometry


def test_surface_is_original_covariance_isosurface():
    q=np.array([[2.,.4,0],[.4,.8,0],[0,0,.05]]);m=np.array([1.,2.,3.])
    p=(ellipsoid_surface(m,q)-m).reshape(-1,3)
    np.testing.assert_allclose(np.einsum('ni,ij,nj->n',p,np.linalg.inv(q),p),4,atol=1e-10)


def test_visual_ownership_requires_stored_id_not_overlapping_position():
    m=np.zeros((3,3));q=np.repeat(np.eye(3)[None],3,axis=0)
    _,_,ids=select_object_geometry(m,q,[4,8,4],4)
    assert ids.tolist()==[0,2]


def test_invalid_visual_covariance_rejected():
    with pytest.raises(ValueError):ellipsoid_surface(np.zeros(3),np.zeros((3,3)))
