"""Queue safety contracts, without large datasets or external models."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def runner():
    path = Path(__file__).resolve().parents[1] / 'scripts/run-converged-full-evaluation.py'
    spec = importlib.util.spec_from_file_location('converged_full_evaluation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_array_fingerprint_binds_ids_dtype_shape_and_semantics():
    m = runner()
    values = dict(xyz=np.zeros((3, 3), np.float32), instance_ids=np.array([1, 2, 3]), labels=np.array([4, 5, 6]))
    assert m.array_fingerprint(values) == m.array_fingerprint(dict(reversed(list(values.items()))))
    for key in values:
        changed = {k: v.copy() for k, v in values.items()}
        changed[key].flat[0] += 1
        assert m.array_fingerprint(values) != m.array_fingerprint(changed)
    assert m.array_fingerprint(values) != m.array_fingerprint(dict(values, xyz=values['xyz'].astype(np.float64)))
    assert m.array_fingerprint(values) != m.array_fingerprint(dict(values, xyz=values['xyz'].reshape(-1)))


def test_mutated_prediction_cannot_resume_as_complete(tmp_path):
    m = runner()
    dest = tmp_path / 'tasks/case'; dest.mkdir(parents=True)
    prediction = dest / 'candidate.npz'; prediction.write_bytes(b'original')
    rec = m.record(prediction)
    (dest / 'decode.json').write_text(json.dumps(dict(status='complete', result=dict(prediction=rec))))
    prediction.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed artifact'):
        m.worker(tmp_path, dict(id='case', domain='outdoor'), 'decode')


def test_worker_records_failure_without_creating_success(tmp_path, monkeypatch):
    m = runner()
    def fail(*args):
        raise ValueError('missing original semantic input')
    monkeypatch.setattr(m, 'indoor_decode', fail)
    with pytest.raises(ValueError, match='missing original'):
        m.worker(tmp_path, dict(id='case', domain='indoor'), 'decode')
    status = json.loads((tmp_path / 'tasks/case/decode.json').read_text())
    assert status['status'] == 'failed'
    assert 'missing original' in status['error']


def test_scoring_requires_complete_decoded_map(tmp_path):
    m = runner()
    dest = tmp_path / 'tasks/case'; dest.mkdir(parents=True)
    (dest / 'decode.json').write_text(json.dumps(dict(status='failed')))
    with pytest.raises(ValueError, match='decode prerequisite incomplete'):
        m.worker(tmp_path, dict(id='case', domain='indoor'), 'score')
    assert json.loads((dest / 'score.json').read_text())['status'] == 'failed'


def test_score_verification_checks_bound_artifacts(tmp_path):
    m = runner()
    aggregate = tmp_path / 'aggregate.json'; aggregate.write_text('{}')
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(status='complete', aggregate=m.record(aggregate))))
    m.verified_score(tmp_path)
    aggregate.write_text('{"mutated": true}')
    with pytest.raises(ValueError, match='changed artifact'):
        m.verified_score(tmp_path)


def test_strict_report_does_not_drop_missing_seed_or_absent_gt():
    path = Path(__file__).resolve().parents[1] / 'scripts/report-converged-full-evaluation.py'
    spec = importlib.util.spec_from_file_location('converged_full_report', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rows = [dict(scene=s, seed=seed, metrics=dict(semantic_miou=.5, ap50=None if s=='no_gt' else .7))
            for s in ('has_gt', 'no_gt') for seed in (0, 1, 2)]
    result = m.strict_summary(rows, ['has_gt', 'no_gt'])
    assert result['semantic_miou']['full_cohort']['mean'] == .5
    assert result['ap50']['full_cohort'] is None
    assert len(result['ap50']['missing']) == 3
    assert m.strict_summary(rows[:-1], ['has_gt', 'no_gt'])['semantic_miou']['full_cohort'] is None
    with pytest.raises(ValueError, match='duplicate'):
        m.strict_summary(rows + rows[:1], ['has_gt', 'no_gt'])


def test_legacy_index_enum_adapter_preserves_all_evidence_and_original(tmp_path):
    m = runner(); source = tmp_path / 'old'; source.mkdir()
    state = dict(config=dict(support_engine='native_incremental',support_sigma=3), graph={'1':[4,5]},
                 ledger={'e':7,'config':{'support_engine':'native_incremental'}})
    path = source / 'field_resume.json'; path.write_text(json.dumps(state))
    geometry = source / 'field_geometry.npz'; geometry.write_bytes(b'opaque geometry')
    original = path.read_bytes()
    dest, receipt = m.adapt_field_checkpoint(source, tmp_path/'adapted')
    converted = json.loads((dest/'field_resume.json').read_text())
    converted['config']['support_engine'] = 'native_incremental'
    converted['ledger']['config']['support_engine'] = 'native_incremental'
    assert converted == state
    assert path.read_bytes() == original
    assert (dest/'field_geometry.npz').resolve() == geometry
    assert receipt['converted'] is True
    m.adapt_field_checkpoint(source, tmp_path/'adapted')


def test_cc26_reuse_ignores_only_native_id_changes():
    m=runner()
    values=dict(xyz=np.zeros((3,3)),labels=np.arange(3),confidence=np.ones(3),
                cc26_ids=np.arange(3),instance_ids=np.arange(3))
    assert m.same_cc26_surface(values,dict(values,instance_ids=np.arange(3)+10))
    for key in ('xyz','labels','confidence','cc26_ids'):
        changed={k:v.copy() for k,v in values.items()}; changed[key].flat[0]+=1
        assert not m.same_cc26_surface(values,changed)


def test_reviewed_scoring_revision_rejects_unknown_hash():
    m=runner()
    signature=dict(scorer=dict(sha256='c47342ec048d3baf1f9a685d1f722ebbeddcb1235175986038502bdbdd7a084e'),
                   extension=dict(sha256='67ccad68b328f58dffa8d21e6b9bbed897c48063d3b8a44a18251469bf5208be'))
    proof=m.scoring_compatibility(signature)
    assert proof['scorer']['numerical_functions_unchanged']==['export_surface','add_ap','summarize']
    signature['scorer']['sha256']='unknown'
    with pytest.raises(ValueError,match='unreviewed scorer'):
        m.scoring_compatibility(signature)
