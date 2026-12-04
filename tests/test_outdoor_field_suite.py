import importlib.util
import json
from pathlib import Path

import pytest

from gmmapro.evaluation.field_suite import admissibility,prepare,VARIANTS,DEV
from gmmapro.outdoor.field_dataset import validate_sensor_job


def test_development_gate_is_paired_not_macro_rescue():
    b=dict(semantic_miou=.4,ap50=.5,fragment=.1,merge=.1,unlabeled=.2)
    assert admissibility(b,dict(b,semantic_miou=.401))
    assert not admissibility(b,dict(b,ap50=.489))
    assert not admissibility(b,dict(b,merge=.111))
    assert not admissibility(b,dict(b,ap50=None))
    assert len(DEV)==2 and VARIANTS['D3']==('D',.3)


def test_readiness_cannot_be_bypassed_by_boolean(tmp_path):
    proof=tmp_path/'proof.json';proof.write_text(json.dumps(dict(status='passed',online_replay_parity_both_datasets=False)))
    with pytest.raises(ValueError,match='readiness'):prepare(tmp_path/'queue',proof)


def test_mapping_sensor_manifest_rejects_gt_paths():
    sensor=dict(schema='outdoor_field_sensor_v1',dataset='kitti360',sequence=0,root='/data/datasets/kitti360',
        start=0,end=100,step=11,selected_frames=[22,88],seed=0,input_hash='abc')
    assert validate_sensor_job(sensor)==sensor
    with pytest.raises(ValueError,match='GT/evaluation'):validate_sensor_job(dict(sensor,query_frames=[22]))
    with pytest.raises(ValueError,match='GT/evaluation'):validate_sensor_job(dict(sensor,ground_truth='/data/gt'))


def test_bootstrap_averages_seeds_before_scenes():
    file=Path(__file__).resolve().parents[1]/'scripts/report-outdoor-field.py'
    spec=importlib.util.spec_from_file_location('field_report_test',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for scene,values in [('a',[0.,1.,.5]),('b',[1.,1.,1.])]:
        for seed,x in enumerate(values):rows.append(dict(dataset='d',method='m',identity='native',vocabulary='native',radius_m=.5,range='all',scene=scene,seed=seed,metrics=dict(miou=x)))
    result=module.bootstrap(rows)[0]['metrics'][0]
    assert result['mean']==pytest.approx(.75) and result['scenes']==2
