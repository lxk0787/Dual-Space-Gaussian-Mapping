import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location('static_metrics_export',
    Path(__file__).parents[1]/'scripts/export-outdoor-static-metrics.py')
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


def test_protocol_lock_detects_changes(tmp_path):
    path = tmp_path/'protocol.json'
    path.write_text('{"radius":0.5}')
    lock = {'files': {'protocol.json': EXPORT.sha(path)}}
    EXPORT.validate_lock(tmp_path,lock)
    path.write_text('{"radius":2.0}')
    with pytest.raises(ValueError,match='Frozen protocol'):
        EXPORT.validate_lock(tmp_path,lock)


def test_missing_metrics_not_zero():
    assert EXPORT.mean_defined([None,None]) is None
    assert EXPORT.mean_defined([None,0.,1.]) == .5
    assert all(v is None for v in EXPORT.summarize_extra([{'instance':None}]).values())
    assert all(v is None for v in EXPORT.class_instance([None,None]).values())


def test_mixed_native_instance_availability_rejected():
    with pytest.raises(ValueError,match='Inconsistent'):
        EXPORT.summarize_extra([{'instance':None},{'instance':{}}])
    with pytest.raises(ValueError,match='Missing per-class'):
        EXPORT.class_instance([None,{}])


def test_csv_preserves_na_and_zero(tmp_path):
    p=tmp_path/'metrics.csv'
    EXPORT.csv_write(p,[{'metric':None},{'metric':0.0}])
    assert p.read_text().splitlines() == ['metric','N/A','0.0']
    assert b'\r' not in p.read_bytes()


def test_hash_verification_rejects_tampering(tmp_path):
    path=tmp_path/'frame.json'
    path.write_text('{}')
    rec=dict(path=str(path),sha256=EXPORT.sha(path))
    EXPORT.verify_record(rec)
    path.write_text('{"score":1}')
    with pytest.raises(ValueError,match='Artifact hash'):
        EXPORT.verify_record(rec)


def test_table_missing_key_is_error_not_na():
    with pytest.raises(KeyError):
        EXPORT.table([{'score':1.}], ['misspelled_score'])
    assert 'N/A' in EXPORT.table([{'score':None}], ['score'])[-1]


def test_f1_column_matches_source():
    metrics={f'one_to_one_{prefix}{t}': .4 for t in (25,50,75) for prefix in ('precision','recall','f1_')}
    r=EXPORT.class_instance([dict(gt_objects=1,gt_object_points=50,predicted_objects=2,
        matched_iou_sum=.4,size_weighted_iou_sum=20,precision_recall_f1=metrics)])
    assert r['instance_f1_50_frame_mean'] == .4
    assert r['instance_precision50_frame_mean'] == .4
