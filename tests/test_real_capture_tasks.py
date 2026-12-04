import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from gmmapro.real_capture.navigation import ObservedRoute,planning_geometry,observed_viewpoint_indices
from gmmapro.real_capture.motion import apply_confirmed_masks
from gmmapro.real_capture.io import sha256


def test_observed_route_does_not_bridge_reset_jump():
    r=ObservedRoute(np.array([[0.,0,0],[.1,0,0],[10.,0,0],[10.1,0,0]]),[0,.2,.4,.6],lambda *args:True)
    assert len(r.rejected_edges)==1
    with pytest.raises(ValueError,match='No collision-certified'):r.route(3)
    np.testing.assert_allclose(r.route(1),[[0,0,0],[.1,0,0]])


def test_observed_route_never_moves_blocked_capture_start():
    r=ObservedRoute(np.array([[0.,0,0],[.2,0,0]]),[0,.2],lambda p,*args:p[0]>.1)
    with pytest.raises(ValueError,match='Capture-start'):r.route(1)


def test_native_psd_interface_keeps_every_occupied_and_only_inflates_roundoff():
    c=np.repeat(np.eye(3)[None],4,axis=0);c[0,0,0]=-1e-11;c[2,0,0]=0
    native=dict(means=np.zeros((4,3)),covariances=c,component_ids=np.arange(4),is_free=np.array([False,False,True,True]))
    before=c.copy();occ,free,receipt=planning_geometry(native)
    np.testing.assert_array_equal(c,before)
    assert occ['component_ids'].tolist()==[0,1] and free['component_ids'].tolist()==[3]
    assert np.linalg.eigvalsh(occ['covariances']).min()>0
    assert np.linalg.eigvalsh(occ['covariances']-c[:2]).min()>=0
    assert receipt['occupied_obstacles_deleted']==0
    assert receipt['omitted_degenerate_free_component_ids']==[2]
    assert len(receipt['occupied_psd_roundoff_inflations'])==1


def test_native_psd_interface_rejects_materially_invalid_geometry():
    c=np.eye(3)[None];c[0,0,0]=-.01
    with pytest.raises(ValueError,match='Materially indefinite'):
        planning_geometry(dict(means=np.zeros((1,3)),covariances=c,component_ids=np.array([1]),is_free=np.array([False])))


def test_viewpoint_goal_requires_saved_source_observation_and_keeps_its_rank():
    target=dict(observations=[dict(source_frame_id=42),dict(source_frame_id=3),dict(source_frame_id=999),dict(source_frame_id=42)],
        unverified_context=[dict(source_frame_id=5)])
    assert observed_viewpoint_indices(target,[3,5,42])==[2,0]
    assert observed_viewpoint_indices(dict(observations=[]),[3,5,42])==[]


def test_motion_revision_keeps_original_rgb_depth_and_pose_immutable(tmp_path):
    original=tmp_path/'original';folder=original/'outdoor'
    for name in ['color','depth','quality','pose']:(folder/name).mkdir(parents=True)
    cv2.imwrite(str(folder/'color/0.jpg'),np.zeros((4,5,3),np.uint8))
    cv2.imwrite(str(folder/'depth/0.png'),np.full((4,5),2000,np.uint16))
    cv2.imwrite(str(folder/'quality/0.png'),np.zeros((4,5),np.uint8))
    np.savetxt(folder/'pose/0.txt',np.eye(4))
    p=original/'profiles.json';r=dict(frame_id=0,source_frame_id=42,rgb=str(folder/'color/0.jpg'),depth=str(folder/'depth/0.png'),quality_mask=str(folder/'quality/0.png'))
    p.write_text(json.dumps(dict(profiles=dict(outdoor=dict(root=str(folder),frames=[r])))))
    audit=tmp_path/'audit';(audit/'confirmed_masks').mkdir(parents=True);mask=np.zeros((4,5),np.uint8);mask[1:3,1:3]=255
    cv2.imwrite(str(audit/'confirmed_masks/000042.png'),mask)
    (audit/'audit.json').write_text(json.dumps(dict(source_profiles_sha256=sha256(p))))
    before=sha256(folder/'depth/0.png');new=apply_confirmed_masks(p,audit/'audit.json',tmp_path/'revision')
    assert sha256(folder/'depth/0.png')==before
    d=cv2.imread(new['profiles']['outdoor']['frames'][0]['depth'],-1)
    assert (d[mask>0]==0).all() and (d[mask==0]==2000).all()
    assert len(new['motion_revision']['changes'])==1


def test_object_view_requires_observed_depth_not_only_projection(tmp_path):
    from gmmapro.real_capture.tasks import object_observations
    path=tmp_path/'depth.png';cv2.imwrite(str(path),np.zeros((10,10),np.uint16))
    frame=dict(frame_id=0,source_frame_id=0,elapsed_s=0,rgb='unused',depth=str(path),world_from_camera=np.eye(4).tolist())
    profile=dict(intrinsics=[[10,0,5],[0,10,5],[0,0,1]],image_size=[10,10],frames=[frame])
    assert not object_observations(np.array([[0.,0,2.]]),np.eye(3)[None],np.ones(1),profile)


def test_official_graph_optimizer_preserves_constraint_direction_and_rejects_island(tmp_path):
    import os,subprocess
    binary=Path('/runs/go2w_full_pipeline_20261106/tools/go2w_graph_optimize-v1')
    if not binary.exists():pytest.skip('Optional pinned official RTAB-Map adapter not installed')
    poses={99:np.eye(4),1:np.eye(4),2:np.eye(4),3:np.eye(4)};poses[1][0,3]=1.1;poses[2][0,3]=2.1
    nodes=tmp_path/'nodes.tsv';edges=tmp_path/'edges.tsv';out=tmp_path/'optimized.tsv'
    nodes.write_text(''.join(str(n)+'\t'+'\t'.join(map(str,T[:3].ravel()))+'\n' for n,T in poses.items()))
    T=np.eye(4);T[0,3]=1.;I=np.eye(6)*100
    edges.write_text(''.join('\t'.join(map(str,[a,b,4,*T[:3].ravel(),*I.ravel()]))+'\n' for a,b in [(99,1),(1,2)]))
    env=dict(os.environ,LD_LIBRARY_PATH='/opt/ros/noetic/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/lib/x86_64-linux-gnu')
    subprocess.run([str(binary),str(nodes),str(edges),str(out),'99'],env=env,check=True,capture_output=True)
    rows={int(v[0]):np.array(v[1:],float).reshape(3,4) for line in out.read_text().splitlines() for v in [line.split()]}
    assert 3 not in rows
    assert rows[1][0,3]==pytest.approx(1.,abs=1e-5)
    assert rows[2][0,3]==pytest.approx(2.,abs=1e-5)


def test_pose_only_revision_reuses_identical_sensor_pixels(tmp_path):
    from gmmapro.real_capture.mapping import repose_profiles
    root=tmp_path/'original';folder=root/'indoor'
    for name in ['color','depth','quality','pose']:(folder/name).mkdir(parents=True)
    cv2.imwrite(str(folder/'color/0.jpg'),np.zeros((4,5,3),np.uint8))
    cv2.imwrite(str(folder/'depth/0.png'),np.full((4,5),1000,np.uint16));cv2.imwrite(str(folder/'quality/0.png'),np.zeros((4,5),np.uint8))
    r=dict(frame_id=0,source_frame_id=42,world_from_camera=np.eye(4).tolist(),rgb=str(folder/'color/0.jpg'),depth=str(folder/'depth/0.png'),quality_mask=str(folder/'quality/0.png'))
    p=root/'profiles.json';p.write_text(json.dumps(dict(profiles=dict(indoor=dict(root=str(folder),frames=[r])))))
    trajectory=tmp_path/'poses';trajectory.mkdir();new_pose=np.eye(4);new_pose[0,3]=3
    np.savez(trajectory/'trajectory.npz',frame_ids=[42],world_from_camera=new_pose[None])
    result=repose_profiles(p,trajectory,tmp_path/'revision');new=result['profiles']['indoor']['frames'][0]
    assert all(sha256(r[k])==sha256(new[k]) for k in ['rgb','depth','quality_mask'])
    assert new['source_frame_id']==42 and new['frame_id']==0 and new['world_from_camera'][0][3]==3
    np.testing.assert_allclose(np.loadtxt(tmp_path/'revision/indoor/pose/0.txt'),new_pose)
