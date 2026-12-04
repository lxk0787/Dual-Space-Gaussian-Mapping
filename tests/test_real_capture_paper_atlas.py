import numpy as np
import pytest
from gmmapro.real_capture.paper_atlas import ellipsoid_vertices, projected_roi, mapxy, rgb_for_means


def test_filled_mesh_preserves_full_anisotropic_shape_and_no_sigma_shrink():
    mean=np.array([1.,2,3]);cov=np.diag([.1,.2,.3])**2
    v,faces=ellipsoid_vertices(mean,cov,sigma=2)
    delta=v-mean
    np.testing.assert_allclose(np.sum(delta**2/np.diag(cov),axis=1),4,atol=1e-12)
    assert faces.shape[1]==3 and faces.max()<len(v)
    with pytest.raises(ValueError):ellipsoid_vertices(mean,np.diag([1.,0,1]))


def test_rgb_never_invents_color_for_unobserved_gaussians():
    colors,known=rgb_for_means(np.array([[0.,0,0],[2,0,0]]),np.array([[.01,0,0]]),np.array([[1.,0,0]]))
    np.testing.assert_allclose(colors[0],[1,0,0]);np.testing.assert_allclose(colors[1],[.66]*3)
    np.testing.assert_array_equal(known,[True,False])


def test_projection_roi_clips_image_and_never_wraps_behind_camera():
    K=np.array([[100.,0,100],[0,100,80],[0,0,1]])
    box=projected_roi(np.array([[0.,0,2]]),np.array([np.eye(3)*.04]),np.eye(4),K,(160,200,3))
    assert box is not None and 0<=box[0]<box[2]<=200 and 0<=box[1]<box[3]<=160
    assert projected_roi(np.array([[0.,0,-2]]),np.array([np.eye(3)*.04]),np.eye(4),K,(160,200,3)) is None
    assert projected_roi(np.array([[0.,0,.3]]),np.array([np.eye(3)*.04]),np.eye(4),K,(160,200,3)) is None


def test_map_rotation_keeps_distances_and_does_not_flip_handedness():
    p=np.array([[1.,2,3],[3,4,5]]);xy=mapxy(p)
    np.testing.assert_array_equal(xy,[[-2,1],[-4,3]])
    np.testing.assert_allclose(np.linalg.norm(np.diff(xy,axis=0)),np.linalg.norm(np.diff(p[:,:2],axis=0)))
    assert np.linalg.det(np.array([[0,-1],[1,0]]))==1


def test_retrieval_preview_geometry_must_match_actual_object_support(tmp_path):
    from gmmapro.real_capture.paper_atlas import checked_candidate_geometry
    p=tmp_path/'support.npz';means=np.array([[1.,2,3]]);cov=np.array([np.eye(3)]);weights=np.array([.5])
    np.savez(p,means=means,covariances=cov,weights=weights)
    candidate=dict(object_id=7,geometry=str(p));support=lambda obj:(means.copy(),cov.copy(),weights.copy())
    m,c=checked_candidate_geometry(candidate,support);np.testing.assert_array_equal(m,means)
    np.savez(p,means=means+1,covariances=cov,weights=weights)
    with pytest.raises(AssertionError):checked_candidate_geometry(candidate,support)
