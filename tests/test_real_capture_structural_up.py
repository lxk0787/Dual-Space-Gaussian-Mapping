import numpy as np
import pytest
from gmmapro.real_capture.structural_up import align_vector,floor_plane


def test_structural_up_rotation_is_proper_and_does_not_impose_height():
    a=np.array([.1,.2,.97]);a/=np.linalg.norm(a);r=align_vector(a,[0,0,1])
    np.testing.assert_allclose(r@a,[0,0,1],atol=1e-10)
    np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-10)
    assert np.linalg.det(r)==pytest.approx(1.)


def test_floor_fit_rejects_vertical_wall_and_measures_actual_floor():
    h,w=400,640;K=np.array([[306.,0,316],[0,306,197],[0,0,1.]])
    wall=np.full((h,w),2.,float)
    assert floor_plane(wall,K,np.array([0.,-1,0])) is None
    rr,_=np.mgrid[:h,:w];depth=np.zeros((h,w),float);valid=rr>220
    depth[valid]=.7*306/(rr[valid]-197)
    observed=floor_plane(depth,K,np.array([0.,-1,0]));assert observed is not None
    np.testing.assert_allclose(observed['normal_camera'],[0,-1,0],atol=1e-5)
    assert observed['camera_height_m']==pytest.approx(.7,abs=1e-5)


def test_reference_rebase_preserves_verified_relative_camera_transform(tmp_path):
    import json
    from gmmapro.real_capture.pose_revisions import rebase_localization
    from gmmapro.real_capture.io import sha256
    old,new,loc,out=[tmp_path/n for n in ['old','new','localization','updated']]
    for p in [old,new,loc]:p.mkdir()
    a=np.eye(4);b=np.eye(4);b[:3,3]=[3,4,5];query=np.eye(4);query[0,3]=.7
    np.savez(old/'trajectory.npz',frame_ids=[10],world_from_camera=a[None]);np.savez(new/'trajectory.npz',frame_ids=[10],world_from_camera=b[None])
    np.savez(loc/'trajectory.npz',frame_ids=[7],timestamps_s=[.3],world_from_camera=query[None],intrinsics=np.eye(3))
    (loc/'pose_manifest.json').write_text(json.dumps(dict(reference_trajectory_sha256=sha256(old/'trajectory.npz'),pose_quality=[dict(frame_id=7,reference_frame_id=10)])))
    rebase_localization(loc,old,new,out);result=np.load(out/'trajectory.npz')['world_from_camera'][0]
    np.testing.assert_allclose(np.linalg.inv(b)@result,np.linalg.inv(a)@query,atol=1e-10)
