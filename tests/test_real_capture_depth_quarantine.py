import copy
import cv2
import numpy as np
import pytest
from gmmapro.real_capture.io import sha256
from gmmapro.real_capture.depth_quarantine import verified_quarantine


def fixture(tmp_path):
    path=tmp_path/'depth.png';cv2.imwrite(str(path),np.full((64,64),5000,np.uint16))
    K=[[50.,0,32],[0,50.,32],[0,0,1]];rows=[];proofs=[]
    for i,x in enumerate([-.3,0.,.3]):
        T=np.eye(4);T[0,3]=x
        rows.append(dict(source_frame_id=i,elapsed_s=i*.3,world_from_camera=T.tolist(),depth=str(path)))
        proofs.append(dict(source_frame_id=i,elapsed_s=i*.3,camera=T[:3,3].tolist(),depth_sha256=sha256(path)))
    packet=dict(component_ids=np.array([13],np.uint64),means=np.array([[0.,0,1.5]]),covariances=np.array([np.eye(3)*.001]),
        is_free=np.array([False]),bounds_min=np.array([[-.07,-.07,1.43]]),bounds_max=np.array([[.07,.07,1.57]]))
    audit=dict(support_sigma=2.,minimum_independent_views=3,minimum_pairwise_time_s=.2,minimum_view_baseline_m=.25,
        depth_margin_m=.135,relative_depth_margin=.02,pixel_padding=2,
        records=[dict(quarantine_candidate=True,component_id=13,mean=[0.,0,1.5],proofs=proofs)])
    profile=dict(profiles=dict(indoor=dict(intrinsics=K,frames=rows)))
    return path,packet,audit,profile


def test_all_three_whole_support_proofs_are_reread_and_source_is_unmodified(tmp_path):
    path,packet,audit,profile=fixture(tmp_path);before={k:v.copy() for k,v in packet.items()}
    np.testing.assert_array_equal(verified_quarantine(packet,audit,profile),[0])
    for k in before:np.testing.assert_array_equal(packet[k],before[k])
    cv2.imwrite(str(path),np.full((64,64),1000,np.uint16))
    with pytest.raises(ValueError,match='Changed depth'):verified_quarantine(packet,audit,profile)
    for proof in audit['records'][0]['proofs']:proof['depth_sha256']=sha256(path)
    with pytest.raises(ValueError,match='Whole support'):verified_quarantine(packet,audit,profile)


def test_free_stale_ids_missing_and_duplicate_views_cannot_be_excluded(tmp_path):
    _,packet,audit,profile=fixture(tmp_path)
    for mutate in ['free','id','few','duplicate','pose']:
        p,a,r=copy.deepcopy(packet),copy.deepcopy(audit),copy.deepcopy(profile)
        if mutate=='free':p['is_free'][0]=True
        elif mutate=='id':a['records'][0]['component_id']=99
        elif mutate=='few':a['records'][0]['proofs'].pop()
        elif mutate=='duplicate':a['records'][0]['proofs'][1]=a['records'][0]['proofs'][0]
        elif mutate=='pose':r['profiles']['indoor']['frames'][0]['world_from_camera'][0][3]+=.1
        with pytest.raises(ValueError):verified_quarantine(p,a,r)
