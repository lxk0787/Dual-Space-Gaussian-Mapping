import importlib.util
from pathlib import Path

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json,digest


SCRIPT=Path(__file__).parents[1]/'scripts/audit-field-semantic-ap-availability.py'
spec=importlib.util.spec_from_file_location('semantic_ap_audit',SCRIPT)
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def availability(gt,unavailable=0,thresholds=('0.25','0.5',*audit.APALL_THRESHOLDS[1:])):
    return {threshold:dict(gt_count=gt,unavailable_observations=unavailable) for threshold in thresholds}


def values(value,thresholds=('0.25','0.5',*audit.APALL_THRESHOLDS[1:])):
    return {threshold:value for threshold in thresholds}


def test_gt_present_null_or_unavailable_nulls_macro_but_absent_class_is_excluded():
    ap={'1':values(None),'2':values(.4),'7':values(None)}
    available={'1':availability(10,3),'2':availability(5),'7':availability(0)}
    value,detail=audit.strict_semantic_ap(ap,available,(1,2,7),('0.5',))
    assert value is None and detail['status']=='unavailable'
    assert next(row for row in detail['classes'] if row['class_id']=='7')['status']=='excluded_no_gt'


def test_absent_class_does_not_change_complete_finite_macro():
    ap={'1':values(.2),'2':values(.6),'7':values(None)}
    available={'1':availability(4),'2':availability(3),'7':availability(0)}
    value,detail=audit.strict_semantic_ap(ap,available,(1,2,7),('0.5',))
    assert value==.4 and detail['status']=='available'


def test_apall_requires_every_threshold_for_each_gt_class():
    ap={'1':{threshold:.5 for threshold in audit.APALL_THRESHOLDS if threshold!='0.75'}}
    available={'1':availability(2,thresholds=audit.APALL_THRESHOLDS)}
    value,detail=audit.strict_semantic_ap(ap,available,(1,),audit.APALL_THRESHOLDS)
    assert value is None
    assert any(issue['threshold']=='0.75' and issue['reason']=='missing_or_nonfinite_ap'
               for issue in detail['classes'][0]['issues'])


def test_apall_averages_thresholds_within_class_then_classes():
    first={threshold:value for threshold,value in zip(audit.APALL_THRESHOLDS,np.arange(10)/10)}
    second={threshold:.8 for threshold in audit.APALL_THRESHOLDS}
    available={'1':availability(2,thresholds=audit.APALL_THRESHOLDS),
               '2':availability(8,thresholds=audit.APALL_THRESHOLDS)}
    value,detail=audit.strict_semantic_ap({'1':first,'2':second},available,(1,2),audit.APALL_THRESHOLDS)
    assert np.isclose(value,(np.mean(np.arange(10)/10)+.8)/2) and detail['status']=='available'


def test_verified_score_rejects_manifest_bound_ap_mutation(tmp_path):
    evaluation=tmp_path/'evaluation';evaluation.mkdir();ap=evaluation/'ap_aggregate.json'
    available=evaluation/'ap_availability.json';manifest=evaluation/'manifest.json'
    atomic_json(ap,{'x':1});atomic_json(available,{'x':2})
    atomic_json(manifest,dict(status='complete',ap=dict(path=str(ap),sha256=digest(ap)),
        ap_availability=dict(path=str(available),sha256=digest(available))))
    receipt=dict(manifest=str(manifest),sha256=digest(manifest))
    assert audit.verified_score(receipt)[0]=={'x':1}
    atomic_json(ap,{'x':3})
    try:audit.verified_score(receipt)
    except ValueError as error:assert 'ap manifest record mismatch' in str(error)
    else:raise AssertionError('mutated AP aggregate accepted')


def test_verified_score_rejects_manifest_itself_being_changed(tmp_path):
    evaluation=tmp_path/'evaluation';evaluation.mkdir();ap=evaluation/'ap_aggregate.json'
    available=evaluation/'ap_availability.json';manifest=evaluation/'manifest.json'
    atomic_json(ap,{});atomic_json(available,{})
    atomic_json(manifest,dict(status='complete',ap=dict(path=str(ap),sha256=digest(ap)),
        ap_availability=dict(path=str(available),sha256=digest(available))))
    receipt=dict(manifest=str(manifest),sha256=digest(manifest))
    atomic_json(manifest,dict(status='failed'))
    try:audit.verified_score(receipt)
    except ValueError as error:assert 'manifest changed' in str(error)
    else:raise AssertionError('mutated score manifest accepted')


def test_correct_rows_preserves_finite_roundoff_and_propagates_unavailability(monkeypatch):
    receipt=dict(scene='semantickitti-0008',seed=0,method='selected',cohort='selected')
    monkeypatch.setattr(audit,'verified_score',lambda value: ({},{},{}))
    monkeypatch.setattr(audit,'strict_metrics',lambda *args: (
        dict(semantic_instance_ap50=.4+1e-16,semantic_instance_apall=None),
        dict(semantic_instance_ap50={},semantic_instance_apall={'status':'unavailable'})))
    row=dict(dataset='semantickitti',scene=receipt['scene'],seed=0,method='selected',
             identity='native',vocabulary='native',radius_m=.5,range='all',
             metrics=dict(semantic_instance_ap50=.4,semantic_instance_apall=.2,ap50=.6))
    corrected,changes,_=audit.correct_rows([row],[receipt],[dict(key=receipt['scene'])])
    assert corrected[0]['metrics']==dict(semantic_instance_ap50=.4,semantic_instance_apall=None,ap50=.6)
    assert len(changes)==1 and changes[0]['metric']=='semantic_instance_apall'
    assert row['metrics']['semantic_instance_apall']==.2  # Original report stays untouched.


def test_legacy_aggregate_gt_presence_does_not_skip_null_gt_class(tmp_path):
    ap=tmp_path/'ap_aggregate.json'; aggregate=tmp_path/'aggregate.json';manifest=tmp_path/'manifest.json'
    atomic_json(ap,{'native-native-0.5m':{'all':{'1':values(None),'2':values(.6),'7':values(None)}}})
    atomic_json(aggregate,{'native-native-0.5m':{'all':{'instance_by_class':{
        '1':{'gt_objects':10},'2':{'gt_objects':5},'7':{'gt_objects':0}}}}})
    atomic_json(manifest,dict(status='complete',ap=dict(path=str(ap),sha256=digest(ap)),
        aggregate=dict(path=str(aggregate),sha256=digest(aggregate))))
    scores,availability,provenance=audit.verified_score(dict(manifest=str(manifest),sha256=digest(manifest)))
    value,details=audit.strict_semantic_ap(scores['native-native-0.5m']['all'],
        availability['native-native-0.5m']['all'],(1,2,7),('0.5',))
    assert value is None and details['status']=='unavailable'
    assert 'legacy_gt_presence' in provenance
    assert 'unavailable_observations' not in availability['native-native-0.5m']['all']['1']['0.5']
    value,_=audit.strict_semantic_ap(scores['native-native-0.5m']['all'],
        availability['native-native-0.5m']['all'],(2,7),('0.5',))
    assert value==.6
