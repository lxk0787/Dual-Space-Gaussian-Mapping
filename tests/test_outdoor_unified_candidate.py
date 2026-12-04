import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gmmapro.outdoor import load_extended_benchmark_json
from gmmapro.outdoor.unified_candidate import (
    BASES, ROOT, CITY_NAMES, CITY_IDS, SK_NAMES, SK_IDS, SensorOnlyDataset,
    resolve_policy, validate_proposals,
)
from gmmapro.outdoor.semantic_map import SemanticFrame


def config(names,ids,dataset,depth=80):
    base=load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES['U1'])
    return resolve_policy(base,names,ids,dict(max_depth_m=depth,start=0,end=100,step=1,
        evaluation='native scoring only'),dataset,'U1')


def test_same_algorithm_except_sensor_and_named_ids():
    a=config(CITY_NAMES,CITY_IDS,'kitti360')
    b=config(SK_NAMES,SK_IDS,'semantickitti')
    # Every geometry and semantic integration threshold must be identical.
    for c in (a,b):c['gmmap'].pop('instance_appearance_label_ids')
    assert a['gmmap']==b['gmmap']
    assert a['object_language_bank']==b['object_language_bank']
    assert a['runtime']==b['runtime']
    for c in (a,b):
        for key in ('proposal_override_label_ids','local_parent_taxonomy','local_prompt_overrides','recent_fine_support'):
            c['segmentation']['lightweight'].pop(key,None)
    assert a['segmentation']==b['segmentation']
    assert 'development_record' not in a
    assert 'prediction_cache_sha256' not in a['input']


@pytest.mark.parametrize('names,ids,dataset', [(CITY_NAMES,CITY_IDS,'kitti360'),(SK_NAMES,SK_IDS,'semantickitti')])
def test_owned_language_ablation_changes_only_pooling_policy(names, ids, dataset):
    scope=dict(max_depth_m=80.,start=0,end=100,step=1,evaluation='native scoring only')
    configs=[]
    for candidate in ('U7','U17'):
        base=load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[candidate])
        value=resolve_policy(base,names,ids,scope,dataset,candidate)
        for key in ('condition','provenance','protocol'):
            value.pop(key,None)
        configs.append(value)
    assert configs[1]['segmentation']['lightweight'].pop('region_pooling_policy')=='exclusive_support'
    assert configs[0]==configs[1]


@pytest.mark.parametrize('names,ids,dataset', [(CITY_NAMES,CITY_IDS,'kitti360'),(SK_NAMES,SK_IDS,'semantickitti')])
def test_u18_ablation_changes_only_region_override_policy(names, ids, dataset):
    scope=dict(max_depth_m=80.,start=0,end=100,step=1,evaluation='native scoring only')
    configs=[]
    for candidate in ('U7','U18'):
        base=load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[candidate])
        value=resolve_policy(base,names,ids,scope,dataset,candidate)
        for key in ('condition','provenance','protocol'):
            value.pop(key,None)
        configs.append(value)
    assert configs[1]['segmentation']['lightweight'].pop('region_override_policy')=='within_clip_odds'
    assert configs[0]==configs[1]


def test_id_translation_does_not_modify_class_scale():
    a=config(SK_NAMES,SK_IDS,'semantickitti')
    shifted=tuple(i+1000 for i in SK_IDS)
    b=config(SK_NAMES,shifted,'semantickitti')
    ra=a['evaluation']['instance_radius_by_label'];rb=b['evaluation']['instance_radius_by_label']
    assert {str(int(k)+1000):v for k,v in ra.items()}==rb
    assert [x+1000 for x in a['gmmap']['instance_appearance_label_ids']]==b['gmmap']['instance_appearance_label_ids']


def test_rgbd_changes_only_sensor_geometry():
    a=config(CITY_NAMES,CITY_IDS,'kitti360',100)
    b=config(CITY_NAMES,CITY_IDS,'tartanground',100)
    for c in (a,b):
        c['gmmap'].pop('geometry_source');c['gmmap'].pop('organized_lidar',None)
    assert a['gmmap']==b['gmmap']
    assert a['segmentation']==b['segmentation']


def test_sensor_only_rejects_gt():
    f=SemanticFrame(0,np.zeros((2,2,3),np.uint8),np.ones((2,2)),np.eye(4),np.eye(3),np.zeros((2,2)))
    class Data:
        intrinsics=np.eye(3)
        def __iter__(self):yield f
    with pytest.raises(ValueError,match='GT'):list(SensorOnlyDataset(Data(),[0]))


def test_tartan_sensor_only_never_opens_semantic_png(tmp_path):
    import cv2
    path=tmp_path/'rgb.png';cv2.imwrite(str(path),np.zeros((2,2,3),np.uint8))
    class Data:
        intrinsics=np.eye(3);_poses=[np.eye(4)];image_size=(2,2)
        config=SimpleNamespace(max_depth_m=100.)
        def _image_path(self,fid,modality,suffix):
            assert modality in ('image','depth')
            return path
        def _decode_depth(self,path):return np.ones((2,2),np.float32)
        def _decode_semantics(self,path):raise AssertionError('must not load GT')
    f=list(SensorOnlyDataset(Data(),[0]))[0]
    assert f.ground_truth_labels is None
    assert f.rgb.shape==(2,2,3)


@pytest.mark.parametrize('key,value',[('gt_used',True),('confidence',.3),('status','running')])
def test_reject_different_or_incomplete_frontend(key,value):
    m=dict(status='complete',schema='outdoor_fastsam_proposals_v1',gt_used=False,
        semantic_labels_used=False,ultralytics_version='8.3.40',image_size=1024,
        confidence=.4,nms_iou=.9,retina_masks=True,seed=0)
    m[key]=value
    with pytest.raises(ValueError,match=key):validate_proposals(m,{},None,Path('/unused'),'kitti360')


def test_new_right_camera_layout_does_not_shadow_left(tmp_path,monkeypatch):
    from gmmapro.outdoor.kitti360 import Kitti360Dataset,Kitti360DatasetConfig,sequence_name
    left=tmp_path/sequence_name(0)/'image_00/data_rect'
    right=tmp_path/'data_2d_raw'/sequence_name(0)/'image_01/data_rect'
    left.mkdir(parents=True);right.mkdir(parents=True)
    monkeypatch.setattr(Kitti360Dataset,'_load_intrinsics',lambda self:(np.eye(3),(2,2),np.eye(4)))
    monkeypatch.setattr(Kitti360Dataset,'_load_camera_poses',lambda self:{0:np.eye(4)})
    monkeypatch.setattr(Kitti360Dataset,'_load_velodyne_to_rectified_camera',lambda self:np.eye(4))
    assert Kitti360Dataset(Kitti360DatasetConfig(tmp_path,camera=0)).image_dir==left
    assert Kitti360Dataset(Kitti360DatasetConfig(tmp_path,camera=1)).image_dir==right
