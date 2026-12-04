import json
from pathlib import Path

import numpy as np
import pytest

from gmmapro.outdoor.common_environments import aliased_name_map, verify_palette


def test_aliases_preserve_all_class_ordinals():
    raw = dict(ground=1,instancedfoliageactor=2,tree=3,treetrunk=4)
    mapped = aliased_name_map(raw,dict(instancedfoliageactor='foliage',treetrunk='tree trunk'))
    assert mapped == {'ground':1,'foliage':2,'tree':3,'tree trunk':4}
    with pytest.raises(ValueError,match='one-to-one'):
        aliased_name_map(raw,dict(instancedfoliageactor='tree'))


def test_palette_equality_is_required_for_native_evaluator():
    colors = np.zeros((4,3),int)
    colors[1,2],colors[2,2] = 11,29
    verify_palette(dict(a=1,b=2),dict(a=11,b=29),colors)
    with pytest.raises(ValueError,match='palette differ'):
        verify_palette(dict(a=1,b=2),dict(a=11,b=30),colors)


def test_common_scope_is_heldout_and_preserves_failures():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root/'configs/benchmark/outdoor_common_environments_v1.json').read_text())
    assert set(cfg['scenes']) == set(cfg['new_heldout'])
    assert not cfg['persistent_instance_gt']
    assert {'ConstructionSite','AbandonedCable'} <= set(cfg['retained_history'])
    for e in cfg['scenes'].values():
        assert len(range(cfg['start'],e['end'],cfg['step'])) == e['expected_frames']


def test_native_lanes_share_taxonomy_and_full_frames():
    import importlib.util
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('common_lane',root/'scripts/run-common-outdoor-lane.py')
    lane=importlib.util.module_from_spec(spec);spec.loader.exec_module(lane)
    suite=root/'configs/benchmark/outdoor_common_environments_v1.json'
    cfg=json.loads(suite.read_text())
    for scene,e in cfg['scenes'].items():
        plan=dict(lane.scene_plan(cfg,suite,scene,3))
        assert f'dataset.path={cfg["prepared_root"]}' in plan['rayfronts']
        assert 'dataset.frame_skip=10' in plan['rayfronts']
        for stage in ('proposals','find_input','find_text'):
            assert plan[stage][plan[stage].index('--dataset-root')+1]==cfg['prepared_root']
        assert plan['u3'][plan['u3'].index('--candidate')+1]=='U3'
        assert plan['find_native'][plan['find_native'].index('--expected-frames')+1]==str(e['expected_frames'])
        assert plan['find_evaluate'][plan['find_evaluate'].index('--class-count')+1]==str(e['expected_classes']+1)
    assert 'py311' not in lane.environment('proposals',3,Path('/runs/test'))['PYTHONPATH']
    assert 'py311' in lane.environment('rayfronts',3,Path('/runs/test'))['PYTHONPATH']


def test_u5_changes_only_frontend_cadence_not_geometry_or_density_decoder():
    from gmmapro.outdoor.config import load_extended_benchmark_json
    root=Path(__file__).resolve().parents[1]/'configs/benchmark'
    u3=load_extended_benchmark_json(root/'outdoor_unified_u3_missing_taxonomy_v1.json')
    u5=load_extended_benchmark_json(root/'outdoor_unified_u5_full_rate_v1.json')
    assert u3['gmmap']==u5['gmmap']
    assert u3['evaluation']==u5['evaluation']
    a=u3['segmentation']['lightweight'].copy();b=u5['segmentation']['lightweight'].copy()
    assert a.pop('keyframe_stride')==2 and b.pop('keyframe_stride')==1
    assert a==b


def test_ovi_common_lane_preserves_native_rgbd_flow_and_query_protocol():
    import importlib.util
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('common_ovi_lane',root/'scripts/run-common-ovi-lane.py')
    lane=importlib.util.module_from_spec(spec);spec.loader.exec_module(lane)
    cfg=json.loads((root/'configs/benchmark/outdoor_common_environments_v1.json').read_text())
    for scene,e in cfg['scenes'].items():
        plan=dict(lane.plan(cfg,scene));mapping=plan['mapping']
        assert mapping[mapping.index('--map_backend')+1]=='ovi_tsdf'
        assert mapping[mapping.index('--entity_geometry_source')+1]=='ovi_depth'
        assert mapping[mapping.index('--end')+1]==str(e['end'])
        assert mapping[mapping.index('--step')+1]=='11'
        assert mapping[mapping.index('--raycast_max_depth_m')+1]=='100'
        assert '--save_temp_geometrics' in mapping  # native fusion loads these from disk
        assert plan['evaluate'][plan['evaluate'].index('--class-count')+1]==str(e['expected_classes']+1)
        retry=dict(lane.plan(cfg,scene,2))
        assert retry['input']==plan['input'] and retry['cropformer']==plan['cropformer']
        assert retry['mapping'][retry['mapping'].index('--result_folder')+1].endswith('-r2')


def test_u6_is_only_the_registered_native_geometry_cross_control():
    from gmmapro.outdoor.config import load_extended_benchmark_json
    root=Path(__file__).resolve().parents[1]/'configs/benchmark'
    u3=load_extended_benchmark_json(root/'outdoor_unified_u3_missing_taxonomy_v1.json')
    u6=load_extended_benchmark_json(root/'outdoor_unified_u6_native_scale_v1.json')
    assert u3['segmentation']==u6['segmentation']
    assert u3['evaluation']==u6['evaluation']
    difference={k:v for k,v in u6['gmmap'].items() if u3['gmmap'].get(k)!=v}
    assert difference==dict(frame_max_scale=10,fusion_max_scale=20,minimum_pixels=200,minimum_lines=8,noise_threshold_m=.5)
