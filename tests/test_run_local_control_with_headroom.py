import importlib.util
from pathlib import Path

import pytest

from gmmapro.outdoor.field_replay import atomic_json,digest


SCRIPT=Path(__file__).parents[1]/'scripts/run-local-control-with-headroom.py'
spec=importlib.util.spec_from_file_location('local_headroom',SCRIPT)
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)


def test_headroom_boundaries_are_explicit():
    assert control.headroom(48*1024*1024,95.,128)['ready']
    assert not control.headroom(48*1024*1024-1,1.,128)['ready']
    assert not control.headroom(48*1024*1024,96.,128)['ready']
    with pytest.raises(ValueError):control.headroom(-1,1.,128)


def test_resource_snapshot_reads_memavailable_and_normalized_load(tmp_path):
    memory=tmp_path/'meminfo';load=tmp_path/'loadavg'
    memory.write_text('MemTotal: 100000000 kB\nMemAvailable: 60000000 kB\n')
    load.write_text('64.00 2.00 1.00 1/2 3\n')
    result=control.resource_snapshot(memory,load,128)
    assert result['ready'] and result['load_percent']==50.


def test_superseded_receipt_is_hash_bound_and_scheduling_only(tmp_path):
    old=tmp_path/'old';old.mkdir();atomic_json(old/'controller.json',dict(pid=123))
    atomic_json(old/'plan.json',dict(condition='local_only_publication_v1',scenes=list(control.DEV),seeds=[0]))
    atomic_json(old/'status.json',dict(status='waiting',full_replays_ready=True))
    receipt=control.superseded_receipt(old,tmp_path/'new')
    assert receipt['pid']==123 and receipt['plan_sha256']==digest(old/'plan.json')
    assert 'scheduling-only' in receipt['scope']


def test_publication_requires_exact_r_and_all_source_hashes(tmp_path):
    scene=control.DEV[0];source={}
    for key in ('F','R','reference'):
        source[key]=tmp_path/key;source[key].mkdir()
    (source['F']/'field_map').mkdir();(source['F']/'manifest.json').write_bytes(b'f')
    (source['F']/'field_map/field_query.npz').write_bytes(b'q')
    (source['R']/'raw_predictions').mkdir();(source['R']/'manifest.json').write_bytes(b'r')
    (source['R']/'raw_predictions/gmmap.npz').write_bytes(b'control')
    (source['reference']/'replay').mkdir();(source['reference']/'startup_resolved_config.json').write_bytes(b'c')
    (source['reference']/'replay/manifest.json').write_bytes(b'm')
    out=tmp_path/'out';(out/'raw_predictions').mkdir(parents=True);raw=out/'raw_predictions/gmmap.npz';raw.write_bytes(b'x')
    atomic_json(out/'resolved_config.json',dict(x=1))
    paths=[source['F']/'manifest.json',source['F']/'field_map/field_query.npz',source['R']/'manifest.json',
           source['R']/'raw_predictions/gmmap.npz',source['reference']/'startup_resolved_config.json',
           source['reference']/'replay/manifest.json']
    frames=len(control.expected_job(scene)['query_frames'])
    atomic_json(out/'manifest.json',dict(status='complete',condition='local_only_publication_v1',frames=frames,
        paired_R_control_bitwise_equal=True,prediction_sha256=digest(raw),source_hashes={str(p):digest(p) for p in paths}))
    assert control.validate_publication(out,scene,source)
    (source['R']/'raw_predictions/gmmap.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed publication source'):
        control.validate_publication(out,scene,source)


def test_exact_job_method_is_frozen():
    for scene in control.DEV:
        job=control.expected_job(scene)
        assert job['method']=='Field-local-F' and job['seed']==0
