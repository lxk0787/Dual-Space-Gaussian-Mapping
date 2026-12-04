import numpy as np
from gmmapro.real_capture.odometry import PoseConfig,solve_relative,unproject


def test_depth_projection_and_relative_direction():
    k=np.array([[300.,0,320],[0,300,200],[0,0,1]])
    rng=np.random.default_rng(5);xyz=rng.uniform([-1.,-.8,2],[1.,.8,5],size=(120,3))
    rel=np.eye(4);rel[:3,3]=[.06,-.01,.02];target=xyz+rel[:3,3]
    uv=(target@k.T);uv=uv[:,:2]/uv[:,2:]
    descriptors=rng.uniform(0,1,(len(xyz),128)).astype(np.float32)
    a=dict(des=descriptors,xyz=xyz);b=dict(des=descriptors.copy(),xyz=target,uv=uv)
    result=solve_relative(a,b,k,PoseConfig())
    assert result is not None
    np.testing.assert_allclose(result[0],rel,atol=1e-5)
    assert result[1]['depth_agreement']==1


def test_target_depth_disagreement_rejects_apparent_match():
    k=np.array([[300.,0,320],[0,300,200],[0,0,1]])
    rng=np.random.default_rng(5);xyz=rng.uniform([-1.,-.8,2],[1.,.8,5],size=(120,3))
    uv=xyz@k.T;uv=uv[:,:2]/uv[:,2:];des=rng.uniform(0,1,(len(xyz),128)).astype(np.float32)
    assert solve_relative(dict(des=des,xyz=xyz),dict(des=des,xyz=xyz+[0,0,2],uv=uv),k,PoseConfig()) is None


def test_unproject_zero_depth_is_not_moved_to_valid_surface():
    d=np.array([[0.,2.],[4.,0.]])
    p=unproject([[0,0],[1,0]],d,np.eye(3))
    np.testing.assert_allclose(p,[[0,0,0],[2,0,2]])


def test_dense_official_open3d_identity_and_depth_verification():
    import open3d as o3d
    from gmmapro.real_capture.odometry import dense_relative
    rng=np.random.default_rng(6)
    rgb=rng.integers(0,255,(200,320,3),dtype=np.uint8)
    depth=np.full((200,320),3,np.float32)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),
        o3d.geometry.Image(depth),depth_scale=1.,depth_trunc=12.)
    frame=dict(rgbd=rgbd);k=np.array([[300.,0,320],[0,300,200],[0,0,1.]])
    result=dense_relative(frame,frame,k,np.eye(4),PoseConfig())
    assert result is not None
    np.testing.assert_allclose(result[0],np.eye(4),atol=1e-5)
    assert result[1]['depth_agreement']>.99


def test_exact_recorded_sample_survives_invalid_predecessor_but_no_gap_fill():
    from gmmapro.real_capture.rtabmap import recorded_body_pose
    records=[dict(stamp_ns=100,valid=False),dict(stamp_ns=200,valid=True,xyzw=[0,0,0,1],xyz=[1,2,3],cov_max=.01)]
    stamps=np.array([100,200],np.int64)
    assert recorded_body_pose(records,stamps,150) is None
    assert recorded_body_pose(records,stamps,201) is None
    np.testing.assert_allclose(recorded_body_pose(records,stamps,200)[0][:3,3],[1,2,3])


def test_fragment_correction_never_interpolates_or_publishes_unanchored_reset():
    from gmmapro.real_capture.rtabmap import correct_fragment_poses
    raw=np.repeat(np.eye(4)[None],6,0);times=np.arange(6,dtype=float);fragments=np.array([0,0,1,1,2,2])
    nodes=np.repeat(np.eye(4)[None],2,0);nodes[0,0,3]=10;nodes[1,0,3]=30
    corrected,keep=correct_fragment_poses(raw,times,np.array([0,4]),nodes,fragments)
    np.testing.assert_array_equal(keep,[1,1,0,0,1,1])
    np.testing.assert_allclose(corrected[[0,1],0,3],10)
    np.testing.assert_allclose(corrected[[4,5],0,3],30)
