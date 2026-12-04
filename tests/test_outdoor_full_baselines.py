import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
from gmmapro.evaluation.outdoor_full import cc26, confidence_table, ap_events, average_precision, digest, write_json, panoptic_counts, panoptic_summary

ROOT=Path(__file__).resolve().parents[1]
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/name)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_cc26_same_class_only_no_ground_truth_or_stuff_instances():
    xyz=np.array([[0,0,0],[.5,.5,.5],[1,1,1],[3,0,0],[3.5,0,0],[4,0,0]])
    labels=np.array([26,26,11,26,7,26]);ids=cc26(xyz,labels,[11,26])
    assert ids[0]==ids[1]>0
    assert ids[2]!=ids[1] and ids[2]>0
    assert ids[3]!=ids[5] and ids[4]==0
    perm=np.array([5,3,1,0,2,4]);again=cc26(xyz[perm],labels[perm],[26,11])
    np.testing.assert_array_equal(again,ids[perm])

def test_cc26_empty_duplicate_offgrid():
    assert cc26(np.empty((0,3)),np.array([],int),[26]).size==0
    with pytest.raises(ValueError):cc26(np.zeros((2,3)),np.array([26,26]),[26])
    with pytest.raises(ValueError):cc26(np.array([[.1,0,0]]),np.array([26]),[26])

def test_confidence_means_ignore_zero():
    assert confidence_table(np.array([0,2,2,3]),np.array([1,.1,.3,.8]))=={2:.2,3:.8}

def test_ap_known_examples_score_ties_missing_gt():
    assert average_precision([],0) is None
    assert average_precision([],2)==0
    assert average_precision([[.9,1],[.8,1]],2)==1
    assert average_precision([[.9,0],[.8,1]],1)==.5
    assert average_precision([[.9,1],[.9,0]],1)==.5
    assert average_precision([[.9,0],[.9,1]],1)==.5

def test_panoptic_stuff_not_claimed_as_object_and_strict_threshold():
    sem=np.array([7]*4+[26]*4);ids=np.array([0]*4+[2]*4)
    counts=panoptic_counts(sem,ids,sem,ids,{7:'road',26:'car'},[26],minimum=1)
    result=panoptic_summary(counts,[26]);assert result['pq']==result['pq_stuff']==result['pq_things']==1
    pred=np.array([0]*4+[4,4,5,5])
    counts=panoptic_counts(sem,ids,sem,pred,{7:'road',26:'car'},[26],minimum=1)
    assert counts['26']==dict(tp=0,fp=2,fn=1,iou_sum=0.)

def test_ap_instances_one_to_one_not_f1_alias():
    gt=np.array([1,1,1,1,2,2,2,2]);pred=np.array([10,10,11,11,20,20,20,20])
    events=ap_events(gt,pred,np.zeros(8),{10:.9,11:.8,20:.7},[.5,.75],minimum=1)
    assert events['0.5']['gt_count']==2
    assert events['0.5']['events']==[[.9,1],[.8,0],[.7,1]]
    assert average_precision(events['0.5']['events'],2)==pytest.approx(5/6)
    assert average_precision(events['0.75']['events'],2)==pytest.approx(1/6)

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_confidence_unavailable_not_fake_zero_or_dropped_instance(bad):
    result=ap_events(np.array([1,1,2,2]),np.array([3,3,4,4]),np.zeros(4),{3:.9,4:bad},[.25,.5],minimum=1)
    for value in result.values():
        assert value['gt_count']==2 and value['unavailable']
        assert value['invalid_instances']==[4] and value['events']==[]
        json.dumps(value,allow_nan=False)

def test_unqueried_invalid_component_does_not_invalidate_finite_rankings():
    result=ap_events(np.array([1,1]),np.array([3,3]),np.zeros(2),{3:.9,4:float('nan')},[.5],minimum=1)
    assert result['0.5']==dict(gt_count=1,events=[[.9,1]])

def test_recovery_cli_relative_script_path_and_frozen_scope(tmp_path):
    m=module('recover-outdoor-baselines-full.py');m.__file__='scripts/recover-outdoor-baselines-full.py'
    write_json(tmp_path/'source_lock.json',dict(files={},upstream={}))
    result=m.verify(tmp_path)
    assert len(result)==5 and all(Path(p).is_absolute() for p in result)
    with pytest.raises(ValueError):m.verify(tmp_path,dict(recovery_code={}))

def test_publication_keeps_unavailable_distinct_from_zero():
    m=module('publish-outdoor-baselines-full.py')
    assert m.val('') is None and m.val('0')==0
    assert m.fmt(None)=='N/A' and m.fmt(0)=='0.0000'

def test_chat_tables_require_complete_coverage_and_equal_scene_weight(tmp_path):
    m=module('export-outdoor-baseline-chat-tables.py')
    write_json(tmp_path/'report/coverage.json',dict(validated_evaluations=299,failures=[],validation_errors=[]))
    with pytest.raises(ValueError,match='not complete'):m.main(tmp_path)
    rows=[dict(sequence='0',metric='.2')]*3+[dict(sequence='1',metric='.8')]*3
    assert m.macro(rows,'metric')==pytest.approx(.5)

def test_surface_semantic_vote_and_confidence_independent_of_instance_split(tmp_path):
    m=module('evaluate-outdoor-full-baseline.py')
    xyz=np.array([[0,0,0],[0,0,0],[0,0,0],[0,0,0],[.5,0,0]],float)
    src=tmp_path/'source.npz';out=tmp_path/'export.npz'
    np.savez(src,xyz=xyz,labels=[26,26,26,11,26],instance_ids=[1,2,3,4,1],confidence=[.6,.7,.8,.99,.9])
    surface,ids,confidence=m.export_surface(src,'kitti360',out)
    np.testing.assert_array_equal(surface['labels'],[26,26]);assert ids[0]==ids[1]>0
    np.testing.assert_allclose(confidence,[.7,.9])

def test_resume_detects_changed_predictions(tmp_path):
    m=module('evaluate-outdoor-full-baseline.py');pred=tmp_path/'pred.npz';np.savez(pred,x=[1])
    meta=tmp_path/'row.json';write_json(meta,dict(quality={},ap={},prediction=dict(path=str(pred),sha256=digest(pred))))
    assert m.complete_frame([meta])
    assert not m.complete_frame([meta,tmp_path/'missing'])
    np.savez(pred,x=[2])
    with pytest.raises(ValueError):m.complete_frame([meta])

def test_frozen_scorer_lock_unchanged():
    module('evaluate-outdoor-full-baseline.py').validate_scoring_lock()

def test_macro_bootstrap_not_frame_bootstrap():
    m=module('report-outdoor-baselines-full.py')
    assert m.stats([.5])['scene_bootstrap_95_ci'] is None
    assert m.stats([.2,.8])['mean']==.5
    assert m.stats([.2,.8])==m.stats([.2,.8])

def test_suite_excludes_own_method_and_hidden_gt():
    cfg=json.loads((ROOT/'configs/benchmark/outdoor_baselines_full_v4.json').read_text())
    assert cfg['methods']==['OVI','RayFronts','NACLIP-3D','Trident-3D','ConceptFusion']
    assert cfg['no_own_method'] and cfg['seeds']==[0,1,2]
    assert set(cfg['kitti360_sequences'])=={0,2,3,4,5,6,7,9,10}
    assert cfg['semantickitti_sequences']==list(range(11))

def test_queue_claim_respects_query_mapping_dependencies(tmp_path):
    m=module('run-outdoor-baselines-full.py')
    tasks=[dict(id='eval-m',kind='evaluation',status='pending',depends='m',scene='s',attempts=0),
           dict(id='query-s',kind='query',status='pending',scene='s',attempts=0),
           dict(id='m',kind='mapping',status='pending',scene='s',method='RayFronts',attempts=0)]
    write_json(tmp_path/'plan.json',dict(tasks=[t['id'] for t in tasks]))
    for t in tasks:write_json(tmp_path/'tasks'/f"{t['id']}.json",t)
    assert m.claim(tmp_path,'cpu',None)['id']=='query-s'
    assert m.claim(tmp_path,'cpu',None) is None
    for t in tasks[1:]:t['status']='complete';write_json(tmp_path/'tasks'/f"{t['id']}.json",t)
    assert m.claim(tmp_path,'cpu',None)['id']=='eval-m'
