import importlib.util
from pathlib import Path
import numpy as np


def load(script):
    path=Path(__file__).resolve().parents[1]/'scripts'/script
    spec=importlib.util.spec_from_file_location(script,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_small_lane_uses_existing_small_and_complete_scope():
    stages=dict(load('run-findanything-kitti-small-lane.py').plan(3))
    for name in ('stereo_smoke','stereo_full'):
        cmd=stages[name]
        assert cmd[cmd.index('--checkpoint')+1]=='/checkpoints/FoundationStereo/11-33-40'
        assert cmd[cmd.index('--gpu')+1]=='3'
    assert '--allow-full-sequence' in stages['stereo_full']
    assert stages['stereo_full'][stages['stereo_full'].index('--kitti360-frame-count')+1]=='955'
    assert '--reuse-cache' in stages['stereo_full']
    assert stages['native'][stages['native'].index('--expected-frames')+1]=='955'


def test_missing_class_is_not_zero():
    m=load('report-outdoor-unified-candidate.py')
    assert m.finite({'class_iou':[.5,float('nan')],'pending':None})=={'class_iou':[.5,None],'pending':None}


def test_report_keeps_counters_but_not_massive_raw_traces():
    m=load('report-outdoor-unified-candidate.py')
    v=m.compact_resources(dict(bytes=42,tracks=list(range(1000))))
    assert v['bytes']==42 and v['tracks']['record_count']==1000


def test_birds_eye_ellipsoids_are_finite(tmp_path):
    run=tmp_path/'run';(run/'raw_predictions').mkdir(parents=True)
    np.savez(run/'raw_predictions/gmmap_ellipsoids.npz',means=np.zeros((2,3)),
        covariances=np.stack([np.eye(3),np.eye(3)]),is_free=[False,True])
    load('report-outdoor-unified-candidate.py').plot_ellipsoids('kitti360',run,tmp_path)
    assert (tmp_path/'ellipsoids-kitti360.png').stat().st_size>1000


def test_extra_tartan_scenes_keep_official_step_and_base_methods():
    from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter
    module=load('run-tartanground-unified-extra.py')
    assert module.ExtraTartanAdapter.resolve is UnifiedCandidateAdapter.resolve
    assert module.ExtraTartanAdapter.make_dataset is UnifiedCandidateAdapter.make_dataset
    assert module.ExtraTartanAdapter.evaluate is UnifiedCandidateAdapter.evaluate
    plan=dict(load('run-unified-tartan-extra-lane.py').scene_plan('ConstructionSite',621,6))
    assert 'dataset.frame_skip=10' in plan['rayfronts']
    assert plan['proposals'][plan['proposals'].index('--step')+1]=='11'
    assert '--smoke-frames' in plan['smoke'] and '--smoke-frames' not in plan['u1_full']


def test_extra_lane_isolates_python_abis(monkeypatch):
    monkeypatch.setenv('PYTHONPATH','/runs/rayfronts-py311-deps')
    lane=load('run-unified-tartan-extra-lane.py')
    for name in ('proposals','smoke','u1_full'):
        env=lane.stage_environment(name,6)
        assert 'py311' not in env['PYTHONPATH']
        assert env['CUDA_VISIBLE_DEVICES']=='6'
    assert '/data/python-deps/fastsam' in lane.stage_environment('proposals',6)['PYTHONPATH']
    assert 'py311' in lane.stage_environment('rayfronts',6)['PYTHONPATH']


def test_tartan_aggregate_never_drops_missing_scene():
    module=load('report-unified-tartan-three.py')
    metric={k:.5 for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')}
    rows=[dict(scene=s,method='U1',metrics=metric) for s in ('a','b')]
    assert module.scene_aggregate(rows,['a','b','c'])['U1']['status']=='incomplete'
    rows.append(dict(scene='c',method='U1',metrics=metric))
    score=module.scene_aggregate(rows,['a','b','c'])['U1']
    assert score['metrics']['semantic_miou']['scene_bootstrap95']==[.5,.5]
    assert score['seed_std'] is None


def test_findanything_extra_tartan_rejects_old_step12():
    import pytest
    m=load('export-findanything-outdoor-surface.py')
    for scene,end in [('ConstructionSite',621),('AbandonedCable',1587)]:
        info=dict(status='complete',gt_semantics_instances_accessed=False,dataset='TartanGround',
            scene=scene,trajectory='Data_omni/P0000',max_depth_m=100,
            frames=[dict(frame_id=f) for f in range(0,end,11)])
        assert m.validate(info,'tartanground_'+scene+'_P0000')==len(range(0,end,11))
        info['frames']=[dict(frame_id=f) for f in range(0,end,12)]
        with pytest.raises(ValueError):m.validate(info,'tartanground_'+scene+'_P0000')


def test_overview_gate_requires_all_and_identical_policy():
    import pytest
    m=load('report-unified-outdoor-overview.py')
    c=dict(candidate='U1',base_resolved_sha='base',policy_sha='policy',smoke_frames=0,gt_in_mapping=False)
    assert m.contract_gate([c],5)['status']=='pending_full_runs'
    assert m.contract_gate([c]*5,5)['status']=='complete_same_candidate'
    with pytest.raises(ValueError):m.contract_gate([c]*4+[dict(c,policy_sha='different')],5)
