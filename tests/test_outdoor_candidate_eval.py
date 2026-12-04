import numpy as np
import pytest

from gmmapro.evaluation.outdoor_candidate import frozen_scorer, score_observation
from gmmapro.evaluation.outdoor_full import taxonomy
from gmmapro.evaluation.outdoor_static import score_packet


def test_candidate_scores_identical_to_frozen_native_functions():
    scorer = frozen_scorer()
    tax, things, fn = taxonomy('kitti360')
    sem = np.r_[np.full(60, 26), np.full(60, 7)]
    ids = np.r_[np.full(60, 1001), np.zeros(60)].astype(np.uint32)
    packet = dict(gt_semantic=fn(sem), gt_instance=ids, ranges_m=np.full(120, 5.),
                  observed_mask=np.ones(120, bool), static_mask=np.ones(120, bool))
    row = score_observation(packet, fn(sem), ids, tax, things, {1001: .8})
    assert row['quality'] == score_packet(packet, fn(sem), ids, tax, things, True)
    assert row['ap'] == scorer.add_ap(packet, fn(sem), ids, tax, things, {1001: .8})
    assert row['ap']['all']['agnostic']['0.5']['events'] == [[.8, 1]]


def test_candidate_nonfinite_ap_is_not_repaired():
    tax, things, fn = taxonomy('kitti360')
    sem = fn(np.full(60, 26)); ids = np.full(60, 9)
    packet = dict(gt_semantic=sem, gt_instance=ids, ranges_m=np.full(60, 2.),
                  observed_mask=np.ones(60, bool), static_mask=np.ones(60, bool))
    row = score_observation(packet, sem, ids, tax, things, {9: float('nan')})
    assert row['ap']['all']['agnostic']['0.5']['unavailable']


def test_candidate_complete_scorer_matches_ovi_fixture(tmp_path,monkeypatch):
    import json,sys
    from gmmapro.evaluation.outdoor_candidate import evaluate
    from gmmapro.outdoor.field_replay import atomic_json
    from gmmapro.outdoor.findanything_gt_input import record
    xyz=np.column_stack((np.arange(120)*.51,np.zeros(120),np.zeros(120))).astype(np.float32)
    sem=np.r_[np.full(60,26),np.full(60,7)].astype(np.uint16)
    ids=np.r_[np.full(60,26001),np.zeros(60)].astype(np.uint32)
    surface=tmp_path/'map.npz';np.savez_compressed(surface,xyz=xyz,labels=sem,instance_ids=ids,confidence=np.ones(120)*.8)
    queries=tmp_path/'queries';queries.mkdir();packet=queries/'000000.npz'
    np.savez_compressed(packet,query_xyz=xyz,gt_semantic_raw=sem,gt_instance=ids,ranges_m=np.full(120,5.),observed_mask=np.ones(120,bool),static_mask=np.ones(120,bool))
    atomic_json(queries/'manifest.json',dict(status='complete',input_hash='fixture',frames=[0],packets=[record(packet)]))
    job=tmp_path/'job.json';atomic_json(job,dict(dataset='kitti360',method='OVI',query_frames=[0],input_hash='fixture',seed=0))
    scorer=frozen_scorer()
    monkeypatch.setattr(sys,'argv',['evaluate-outdoor-full-baseline.py','--job',str(job),'--queries',str(queries),'--surface',str(surface),'--output',str(tmp_path/'baseline')])
    scorer.main()
    atomic_json(job,dict(dataset='kitti360',method='Field-fixture',query_frames=[0],input_hash='fixture',seed=0))
    evaluate(job,queries,surface,tmp_path/'candidate',native_instances=True,neighbor_cache=tmp_path/'neighbors')
    for name in ('aggregate.json','ap_aggregate.json','ap_availability.json'):
        assert json.loads((tmp_path/'baseline'/name).read_text())==json.loads((tmp_path/'candidate'/name).read_text())
    evaluate(job,queries,surface,tmp_path/'primary',native_instances=True,
             neighbor_cache=tmp_path/'neighbors',primary_only=True)
    for name in ('aggregate.json','ap_aggregate.json','ap_availability.json'):
        full=json.loads((tmp_path/'baseline'/name).read_text())
        selected=json.loads((tmp_path/'primary'/name).read_text())
        assert selected=={'native-native-0.5m':full['native-native-0.5m']}
    manifest=json.loads((tmp_path/'primary/manifest.json').read_text())
    assert manifest['signature']['scope']=='native-native-0.5m'
    import runpy
    from pathlib import Path
    report=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/report-unified-query-development.py'))
    metrics,_,_=report['extract'](tmp_path/'primary')
    assert metrics['all']['ap50']==1.
    assert metrics['all']['evaluated_semantic_instance_classes']==['26']
    assert '11' in metrics['all']['absent_instance_gt_classes']
    assert metrics['all']['semantic_instance_ap50']==1.
    with pytest.raises(ValueError,match='changed candidate evaluation'):
        evaluate(job,queries,surface,tmp_path/'primary',native_instances=True)
