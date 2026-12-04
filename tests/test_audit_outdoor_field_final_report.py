import importlib.util
from pathlib import Path

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json,digest


SCRIPT=Path(__file__).parents[1]/'scripts/audit-outdoor-field-final-report.py'
spec=importlib.util.spec_from_file_location('field_final_audit',SCRIPT)
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def row(scene,seed,value):
    return dict(dataset='d',scene=scene,method='selected',seed=seed,identity='native',
        vocabulary='native',radius_m=.5,range='all',metrics=dict(m=value))


def one_spec():
    return [dict(dataset='d',method='selected',identity='native',vocabulary='native',radius_m=.5,range='all')]


def test_seed_average_precedes_scene_bootstrap():
    scenes=[dict(dataset='d',key='a'),dict(dataset='d',key='b')]
    rows=[row('a',seed,value) for seed,value in enumerate((1.,2.,3.))]
    rows += [row('b',seed,value) for seed,value in enumerate((3.,4.,5.))]
    metric=audit.summarize(rows,scenes,specs=one_spec(),metrics=('m',),resamples=200)[0]['metrics'][0]
    assert metric['headline_eligible'] and metric['missing_cells']==[]
    assert metric['full_cohort']['mean']==3.
    np.testing.assert_allclose(metric['full_cohort']['std'],np.sqrt(2.))


def test_missing_seed_or_nonfinite_nulls_headline_but_keeps_diagnostic():
    scenes=[dict(dataset='d',key='a')]
    rows=[row('a',0,1.),row('a',1,np.nan)]
    metric=audit.summarize(rows,scenes,specs=one_spec(),metrics=('m',),resamples=20)[0]['metrics'][0]
    assert metric['full_cohort'] is None and not metric['headline_eligible']
    assert metric['available_case']['mean']==1. and len(metric['missing_cells'])==2
    assert '不得作为主结果' in metric['note']


def test_duplicate_seed_row_is_rejected():
    scenes=[dict(dataset='d',key='a')];rows=[row('a',0,1.),row('a',0,2.)]
    try:audit.summarize(rows,scenes,specs=one_spec(),metrics=('m',),resamples=10)
    except ValueError as error:assert 'duplicate' in str(error)
    else:raise AssertionError('duplicate row accepted')


def test_score_guard_accepts_nested_signature_and_detects_ap_mutation(tmp_path):
    scene='kitti360-0000';frames=[1,2];job=tmp_path/'job.json';query=tmp_path/'query.json'
    atomic_json(job,dict(key=scene,seed=0,method='selected',query_frames=frames));atomic_json(query,dict(status='complete'))
    evaluation=tmp_path/'evaluation';evaluation.mkdir();aggregate=evaluation/'aggregate.json';ap=evaluation/'ap_aggregate.json'
    atomic_json(aggregate,dict(x=1));atomic_json(ap,dict(x=2))
    atomic_json(evaluation/'manifest.json',dict(status='complete',evaluated_frames=2,
        signature=dict(job_sha256=digest(job),queries=dict(path=str(query),sha256=digest(query))),
        aggregate=dict(path=str(aggregate),sha256=digest(aggregate)),ap=dict(path=str(ap),sha256=digest(ap))))
    assert audit.score_issue(evaluation,job,scene,0,'selected',query,frames)==[]
    atomic_json(ap,dict(x=3))
    assert any(issue['reason']=='ap_hash_or_path_mismatch' for issue in
               audit.score_issue(evaluation,job,scene,0,'selected',query,frames))


def test_metric_payload_matches_frozen_field_names():
    quality=dict(semantic=dict(miou=.1,frequency_weighted_iou=.2,mean_accuracy=.3,accuracy=.4),
        instance=dict(miou=.5,f_miou=.6),diagnostics=dict(fragment_error_frame_mean=.7,
        merge_error_frame_mean=.8,unlabeled_thing_frame_mean=.9),panoptic=dict(pq=.11,sq=.12,rq=.13),points=14)
    aggregate={'native-native-0.5m':{'all':quality}}
    ap={'native-native-0.5m':{'all':{'agnostic':{'0.25':.21,'0.5':.22,'0.75':.23},
        'car':{'0.25':.31,'0.5':.32,**{str(round(x,2)):.4 for x in np.arange(.55,.96,.05)}}}}}
    value=audit.metric_payload(aggregate,ap,'native','native','0.5','all')
    assert value['semantic_miou']==.1 and value['ap50']==.22 and value['points']==14


def test_markdown_never_promotes_available_case():
    group=dict(**one_spec()[0],metrics=[dict(metric=metric,full_cohort=None) for metric in audit.PRIMARY_METRICS])
    text=audit.markdown([group],dict(status='incomplete',selected_validated=0,baseline_validated=0),
                        identities={'selected':('native',)})
    assert 'null（不完整）' in text and 'available-case' in text and '不得替代' in text


def test_structural_inventory_returns_only_missing_list_for_empty_inputs(tmp_path):
    scenes,missing,selected,baseline=audit.structural_inventory(
        tmp_path/'root',tmp_path/'report',tmp_path/'baseline')
    assert scenes is None and selected==[] and baseline==[]
    assert {row['reason'] for row in missing}=={
        'missing_root_plan','missing_baseline_plan','missing_frozen_report_manifest','missing_frozen_scene_rows'}


def test_missing_report_source_artifact_is_an_issue_not_an_exception(tmp_path):
    directory=tmp_path/'evaluation';directory.mkdir()
    issue=audit.report_source_issue(directory,dict(aggregate_sha256='x',ap_sha256='y'))
    assert issue['reason']=='frozen_report_source_artifact_missing'
    assert len(issue['missing'])==2


def test_recursive_equivalence_treats_nan_as_same_missing_state_only():
    assert audit.recursively_equivalent({'x':[float('nan'),None]}, {'x':[float('nan'),None]})
    assert not audit.recursively_equivalent({'x':float('nan')}, {'x':None})
    assert not audit.recursively_equivalent({'x':1.}, {'x':2.})


def test_runtime_missing_mapping_task_is_recorded(tmp_path):
    result=audit.runtime_rows(tmp_path,[dict(key='d-0')])
    assert len(result['rows'])==3
    assert all(row['status']=='missing' and row['scene_metrics.json'] is None
               and row['manifest.json'] is None and row['measured_process_peak_rss_bytes'] is None
               and row['full_process_gpu_peak_vram_bytes'] is None for row in result['rows'])


def test_runtime_extracts_scoped_measurements_timing_and_classification(tmp_path):
    output=tmp_path/'attempt';output.mkdir();tasks=tmp_path/'tasks';tasks.mkdir()
    wall=dict(scope='nested stages overlap',frame_input_s_sum=3.,
              frame_processing_wall_s_sum=7.,instrumented_wall_is_not_regular_fps=True)
    atomic_json(output/'manifest.json',dict(peak_rss_bytes=9789366272,
        peak_vram_bytes=904968192,wall_timing=wall))
    atomic_json(output/'frame_timing.json',[
        dict(frame_input_s=1.,frame_processing_wall_s=2.,field_observer_s=.25,frame_index=1),
        dict(frame_input_s=3.,frame_processing_wall_s=6.,field_observer_s=.75,frame_index=2)])
    atomic_json(output/'field_resolved_config.json',dict(capture_regions=True,
        settings=dict(support_engine='native')))
    replay=output/'replay';replay.mkdir();atomic_json(replay/'manifest.json',dict(status='complete'))
    sidecar=tmp_path/'runtime.json';atomic_json(sidecar,dict(schema='field_runtime_attempt_v1',
        runtime_family='v2_native_incremental',runtime_family_sha256='abc',
        timing_scope='v2 only',execution_flags=dict(capture_regions=True,replay_capture=True)))
    atomic_json(tasks/'map-d-0-s0.json',dict(status='complete',output=str(output),
        runtime_attempt_receipt=str(sidecar)))
    row=audit.runtime_rows(tmp_path,[dict(key='d-0')])['rows'][0]
    assert row['measured_process_peak_rss_bytes']==9789366272
    assert row['measured_torch_peak_allocated_bytes']==904968192
    assert row['full_process_gpu_peak_vram_bytes'] is None and row['end_to_end_fps'] is None
    assert row['wall_timing']==wall and row['manifest.json']['sha256']==digest(output/'manifest.json')
    timing=row['frame_timing.json']['summary']
    assert timing['fields']['frame_input_s']==dict(samples=2,missing_or_nonfinite=0,mean=2.,p50=2.,p95=2.9)
    assert timing['fields']['frame_processing_wall_s']['mean']==4.
    assert 'frame_index' not in timing['fields'] and '不得相加' in timing['scope']
    classification=row['runtime_classification']
    assert classification['pooling_key']==dict(support_engine='native',capture_regions=True,
        replay_capture=True,runtime_family='v2_native_incremental',runtime_family_sha256='abc')
    assert row['runtime_attempt.json']['sha256']==digest(sidecar)
    assert 'native CUDA' in row['measurement_scope']['measured_torch_peak_allocated_bytes']


def test_runtime_missing_optional_measurements_remain_null_and_unpoolable(tmp_path):
    output=tmp_path/'attempt';output.mkdir();tasks=tmp_path/'tasks';tasks.mkdir()
    atomic_json(output/'manifest.json',dict(status='complete'))
    atomic_json(tasks/'map-d-0-s0.json',dict(status='complete',output=str(output)))
    row=audit.runtime_rows(tmp_path,[dict(key='d-0')])['rows'][0]
    assert row['measured_process_peak_rss_bytes'] is None
    assert row['measured_torch_peak_allocated_bytes'] is None
    assert row['wall_timing'] is None and row['frame_timing.json'] is None
    assert row['runtime_attempt.json'] is None
    assert row['runtime_classification']['pooling_key'] is None


def test_runtime_mapping_without_output_does_not_read_working_directory(tmp_path):
    tasks=tmp_path/'tasks';tasks.mkdir()
    atomic_json(tasks/'map-d-0-s0.json',dict(status='pending'))
    row=audit.runtime_rows(tmp_path,[dict(key='d-0')])['rows'][0]
    assert row['missing_output'] and row['manifest.json'] is None
    assert row['wall_timing'] is None and row['runtime_classification'] is None
