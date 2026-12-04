import importlib.util
import json
from pathlib import Path

import pytest

from gmmapro.outdoor.field_replay import atomic_json, digest


SCRIPT = Path(__file__).parents[1]/'scripts/run-outdoor-provisional-control.py'
spec = importlib.util.spec_from_file_location('provisional_controller', SCRIPT)
controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)


def test_plan_is_create_once_and_mismatch_is_not_rewritten(tmp_path):
    path = tmp_path/'plan.json'; expected = dict(condition='x', scenes=['a'])
    controller.ensure_plan(path, expected); original = path.read_bytes()
    controller.ensure_plan(path, expected)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='plan differs'):
        controller.ensure_plan(path, dict(condition='y'))
    assert path.read_bytes() == original


def publication(tmp_path, condition=controller.CONDITION):
    root = tmp_path/'publication'; (root/'raw_predictions').mkdir(parents=True)
    prediction = root/'raw_predictions/gmmap.npz'; prediction.write_bytes(b'prediction')
    source = tmp_path/'source'; source.write_bytes(b'frozen')
    atomic_json(root/'resolved_config.json', dict(condition=condition))
    atomic_json(root/'manifest.json', dict(status='complete', same_surface_and_R_identity=True,
        prediction_sha256=digest(prediction), sources={str(source):digest(source)}))
    return root, source


def test_publication_requires_prediction_config_and_source_hashes(tmp_path):
    root, source = publication(tmp_path)
    assert controller.validate_publication(root)['status'] == 'complete'
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed publication source'):
        controller.validate_publication(root)
    assert controller.validate_publication(tmp_path/'missing') is False


def test_complete_score_requires_exact_source_signature_and_outputs(tmp_path):
    root, _ = publication(tmp_path); job = root/'job.json'; atomic_json(job, dict(method='x'))
    evaluation = root/'evaluation'; evaluation.mkdir()
    records = {}
    for key in ('aggregate', 'ap', 'surface', 'ap_availability'):
        path = evaluation/(key+'.data'); path.write_bytes(key.encode())
        records[key] = dict(path=str(path), sha256=digest(path))
    prediction = root/'raw_predictions/gmmap.npz'; publication_manifest = controller.validate_publication(root)
    source_record = dict(path=str(prediction), sha256=digest(prediction))
    atomic_json(evaluation/'manifest.json', dict(status='complete',
        signature=dict(job_sha256=digest(job), source=source_record, native_instances=True), **records))
    assert controller.validate_score(root, publication_manifest, job)
    records['aggregate']['path'] = str(evaluation/'wrong')
    atomic_json(evaluation/'manifest.json', dict(status='complete',
        signature=dict(job_sha256=digest(job), source=source_record, native_instances=True), **records))
    with pytest.raises(ValueError, match='scoring artifact'):
        controller.validate_score(root, publication_manifest, job)


def test_incomplete_score_may_resume_only_with_unchanged_signature(tmp_path):
    root, _ = publication(tmp_path); job = root/'job.json'; atomic_json(job, dict(method='x'))
    prediction = root/'raw_predictions/gmmap.npz'; publication_manifest = controller.validate_publication(root)
    evaluation = root/'evaluation'; evaluation.mkdir()
    signature = dict(job_sha256=digest(job),
        source=dict(path=str(prediction), sha256=digest(prediction)), native_instances=True)
    atomic_json(evaluation/'manifest.json', dict(status='running', signature=signature))
    assert controller.validate_score(root, publication_manifest, job) is False
    signature['source']['sha256'] = '0'*64
    atomic_json(evaluation/'manifest.json', dict(status='running', signature=signature))
    with pytest.raises(ValueError, match='scoring signature'):
        controller.validate_score(root, publication_manifest, job)


def test_worker_environment_forbids_gpu_and_caps_cpu_threads():
    env = controller.worker_environment()
    assert env['CUDA_VISIBLE_DEVICES'] == ''
    assert {env[k] for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
                             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')} == {'1'}


def test_dependency_readiness_records_missing_and_failed(tmp_path):
    source = tmp_path/'source'; tasks = source/'tasks'; tasks.mkdir(parents=True)
    names = ['capture-scene', 'replay-O-scene']
    atomic_json(source/'plan.json', dict(tasks=names))
    for name in names:
        atomic_json(tasks/(name+'.json'), dict(status='pending', output=''))
    waiting = controller.dependency_state(source, tmp_path/'parents', 'scene')
    assert waiting['ready'] is False
    assert set(waiting['missing']) == {*names, 'parent publication scene'}
    atomic_json(tasks/'capture-scene.json', dict(status='failed', output=''))
    failed = controller.dependency_state(source, tmp_path/'parents', 'scene')
    assert failed['failed'] == ['capture-scene']
