import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json,digest


SCRIPT=Path(__file__).parents[1]/'scripts/report-field-final-visual-summary.py'
spec=importlib.util.spec_from_file_location('visual_summary',SCRIPT)
summary=importlib.util.module_from_spec(spec);spec.loader.exec_module(summary)


def test_scene_summary_requires_all_three_seeds_and_keeps_identities_separate():
    rows=[]
    for identity in ('native','cc26'):
        for seed in range(3):
            rows.append(dict(dataset='d',scene='d-0',method='selected',identity=identity,
                vocabulary='native',radius_m=.5,range='all',seed=seed,
                metrics=dict(semantic_miou=seed+.1,ap50=seed+.2)))
    rows[-1]['metrics']['ap50']=None
    result=summary.scene_rows(rows);native=next(row for row in result if row['identity']=='native')
    cc26=next(row for row in result if row['identity']=='cc26')
    assert native['semantic_miou']==1.1 and native['ap50']==1.2
    assert cc26['semantic_miou']==1.1 and cc26['ap50'] is None
    assert cc26['ap50_missing_seeds']==[2]


def test_scene_summary_omits_development_only_methods():
    rows=[dict(dataset='d',scene='d-0',method='Q',identity='native',vocabulary='native',
        radius_m=.5,range='all',seed=0,metrics=dict(semantic_miou=.1,ap50=.1))]
    assert summary.scene_rows(rows)==[]


def test_runtime_uses_exact_export_bytes_and_never_infers_missing_gpu_or_fps(tmp_path):
    metrics=tmp_path/'scene_metrics.json';export=tmp_path/'field_export.json'
    core=tmp_path/'maps/gmmap';field=tmp_path/'field_map';core.mkdir(parents=True);field.mkdir()
    core_sizes={name:i+1 for i,name in enumerate(summary.CORE_MAP_FILES)}
    field_sizes={name:i+10 for i,name in enumerate(summary.FIELD_PACKAGE_FILES)}
    for name,size in core_sizes.items():(core/name).write_bytes(b'x'*size)
    for name,size in field_sizes.items():(field/name).write_bytes(b'y'*size)
    (core/'unlisted.cache').write_bytes(b'z'*1000)
    (tmp_path/'raw_predictions').mkdir();(tmp_path/'raw_predictions/cache.bin').write_bytes(b'z'*1000)
    core_total=sum(core_sizes.values());field_total=sum(field_sizes.values())
    core_without_bank=core_total-core_sizes['object_language_bank.npz']
    core_declared={key:core_sizes[name] for name,key in summary.CORE_SERIALIZED_KEYS.items()}
    atomic_json(metrics,dict(gmmap=dict(serialized=dict(field_artifact_bytes=field_total,
        **core_declared,total_serialized=core_without_bank,
        total_with_object_language_bank=core_total,total_with_field_artifacts=core_total+field_total),
        memory=dict(total_accounted=50,native_total=20),
        statistics=dict(occupied_components=7,free_components=3))))
    atomic_json(export,dict(files=field_sizes))
    row=dict(scene='d-0',seed=0,status='complete',measured_process_peak_rss_bytes=100,
        measured_torch_peak_allocated_bytes=25,runtime_classification=dict(pooling_key=dict(
            support_engine='native',capture_regions=True,replay_capture=False,
            runtime_family='v1',runtime_family_sha256='x')),
        **{'scene_metrics.json':dict(path=str(metrics),sha256=digest(metrics)),
           'field_export.json':dict(path=str(export),sha256=digest(export))})
    sources={};value=summary.runtime_rows(dict(rows=[row]),sources)[0]
    assert value['physical_core_map_language_bytes']==core_total
    assert value['physical_field_package_bytes']==field_total
    assert value['physical_combined_core_and_field_bytes']==core_total+field_total
    assert value['physical_field_query_bytes']==field_sizes['field_query.npz']
    assert value['physical_field_resume_archive_bytes']==field_sizes['field_resume.json']
    assert value['exact_field_artifact_bytes']==field_total and value['field_artifact_byte_match'] is True
    assert value['field_export_manifest_scope_valid'] and value['core_allowlist_complete']
    assert value['field_allowlist_complete']
    assert all(value['field_export_per_file_match'].values())
    assert value['core_map_file_match'] and value['core_without_language_match']
    assert value['core_with_language_match'] and value['combined_physical_match']
    assert all(value['core_serialized_per_file_match'].values())
    assert 'unlisted.cache' not in value['physical_core_map_language_files']
    assert 'raw_predictions' in value['physical_scope']['excluded']
    assert value['occupied_components']==7 and value['free_components']==3
    assert value['full_process_gpu_peak_vram_bytes'] is None and value['end_to_end_fps'] is None
    assert 'family=v1' in value['runtime_group'] and len(sources)==2


def test_runtime_hash_mismatch_is_rejected(tmp_path):
    path=tmp_path/'scene_metrics.json';atomic_json(path,dict(gmmap={}))
    row={'scene':'d','seed':0,'scene_metrics.json':dict(path=str(path),sha256='bad'),
         'field_export.json':None,'runtime_classification':None}
    try:summary.runtime_rows(dict(rows=[row]),{})
    except ValueError as error:assert 'hash/path mismatch' in str(error)
    else:raise AssertionError('changed runtime source accepted')


def test_balanced_ellipsoid_sample_is_deterministic_and_contains_both_classes():
    flags=np.array([False]*100+[True]*20)
    first=summary.balanced_indices(flags,maximum=10);second=summary.balanced_indices(flags,maximum=10)
    np.testing.assert_array_equal(first,second)
    assert len(first)==10 and set(flags[first])=={False,True}


def test_completed_audit_hash_guard(tmp_path):
    audit=tmp_path/'audit';report=tmp_path/'report';audit.mkdir();report.mkdir()
    scene=report/'scene_wise.json';atomic_json(scene,[])
    atomic_json(audit/'full_cohort.json',[])
    atomic_json(audit/'completeness.json',dict(status='complete',report_scene_wise_sha256='bad'))
    try:summary.audit_inputs(audit,report)
    except ValueError as error:assert 'scene_wise hash' in str(error)
    else:raise AssertionError('changed frozen report accepted')


def test_semantickitti_strict_mask_remaps_raw_and_removes_void_and_range():
    packet=dict(query_xyz=np.arange(21,dtype=float).reshape(7,3),
        gt_semantic_raw=np.array([40,0,40,40,10,40,40]),
        observed_mask=np.array([1,1,1,1,1,0,1],bool),
        static_mask=np.array([1,1,1,1,1,1,0],bool),ranges_m=np.array([5.,5.,-.1,80.1,80.,5.,5.]))
    xyz,gt,pred,keep,tax=summary.strict_qualitative_mask(
        'semantickitti',packet,np.array([40,40,40,40,10,40,40]))
    np.testing.assert_array_equal(np.flatnonzero(keep),[0,4])
    np.testing.assert_array_equal(gt[keep],[9,1]);np.testing.assert_array_equal(pred[keep],[9,1])
    assert tax[9]=='road' and len(xyz)==7


def test_prediction_receipt_is_bound_to_query_and_frame_metric_hashes(tmp_path):
    query=tmp_path/'query.json';job=tmp_path/'job.json';evaluation=tmp_path/'evaluation';evaluation.mkdir()
    atomic_json(query,dict(status='complete'));atomic_json(job,
        dict(key='d-0',seed=0,method='M',query_frames=[1,2,3]))
    atomic_json(evaluation/'manifest.json',dict(status='complete',evaluated_frames=3,
        job_sha256=digest(job),queries=dict(path=str(query),sha256=digest(query))))
    for frame in (1,3):
        prediction=evaluation/'predictions/native'/f'{frame:06d}-0.5m.npz';prediction.parent.mkdir(parents=True,exist_ok=True)
        np.savez(prediction,semantic=np.array([40]))
        metric=evaluation/'frame_metrics/native-native-0.5m'/f'{frame:06d}.json';metric.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(metric,dict(prediction=dict(path=str(prediction),sha256=digest(prediction))))
    sources={};receipt=summary.evaluation_receipt(
        evaluation,job,query,[1,2,3],[1,3],'d-0','M','native',sources)
    assert [row['frame'] for row in receipt['predictions']]==[1,3]
    assert not (evaluation/'predictions/native/000002-0.5m.npz').exists()


def test_mock_package_renders_all_figures_without_point_clouds(tmp_path,monkeypatch):
    audit=tmp_path/'audit';report=tmp_path/'report';root=tmp_path/'root';output=tmp_path/'output'
    audit.mkdir();report.mkdir();(root/'tasks').mkdir(parents=True)
    scene_rows=[]
    for identity in ('native','cc26'):
        for seed in range(3):
            scene_rows.append(dict(dataset='d',scene='d-0',method='selected',identity=identity,
                vocabulary='native',radius_m=.5,range='all',seed=seed,
                metrics=dict(semantic_miou=.4+seed*.01,ap50=.2+seed*.01)))
    atomic_json(report/'scene_wise.json',scene_rows)
    groups=[]
    for identity in ('native','cc26'):
        for scope in ('all',*summary.RANGES):
            groups.append(dict(dataset='d',method='selected',identity=identity,vocabulary='native',
                radius_m=.5,range=scope,metrics=[
                    dict(metric='semantic_miou',full_cohort=dict(mean=.4,ci95=[.3,.5])),
                    dict(metric='ap50',full_cohort=dict(mean=.2,ci95=[.1,.3]))]))
    atomic_json(audit/'full_cohort.json',groups);atomic_json(audit/'runtime.json',dict(rows=[]))
    atomic_json(audit/'completeness.json',dict(status='complete',
        report_scene_wise_sha256=digest(report/'scene_wise.json')))
    attempt=tmp_path/'attempt';(attempt/'raw_predictions').mkdir(parents=True)
    np.savez(attempt/'raw_predictions/gmmap_ellipsoids.npz',means=np.array([[0.,0.,0.],[2.,1.,0.]]),
        covariances=np.repeat(np.eye(3)[None],2,axis=0),is_free=np.array([False,True]))
    atomic_json(root/'tasks/map-d-0-s0.json',dict(status='complete',output=str(attempt)))
    monkeypatch.setattr(summary,'qualitative_receipts',lambda *args: [])
    assert summary.build(Namespace(audit=audit,report=report,root=root,
        baseline_root=tmp_path/'baseline',output=output))==0
    assert len(list((output/'figures').glob('*.png')))==5
    manifest=summary.read(output/'manifest.json')
    assert manifest['status']=='complete' and manifest['ellipsoid_receipts'][0]['scene']=='d-0'
    assert summary.read(output/'runtime_summary.json')==[]
