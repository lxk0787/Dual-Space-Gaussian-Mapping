import importlib.util
from pathlib import Path

import pytest

from gmmapro.outdoor.field_replay import atomic_json, digest


SCRIPT=Path(__file__).parents[1]/'scripts/run-outdoor-object-posterior-control.py'
spec=importlib.util.spec_from_file_location('posterior_controller',SCRIPT)
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)


def publication(root,condition,frames=2):
    (root/'raw_predictions').mkdir(parents=True);raw=root/'raw_predictions/gmmap.npz';raw.write_bytes(b'raw')
    source=root.parent/(root.name+'-source');source.write_bytes(b'source')
    atomic_json(root/'resolved_config.json',dict(condition=condition))
    atomic_json(root/'manifest.json',dict(status='complete',frames=frames,same_surface_and_R_identity=True,
        prediction_sha256=digest(raw),sources={str(source):digest(source)}))
    return root


def test_bound_publication_requires_exact_provisional_inputs(tmp_path):
    provisional=publication(tmp_path/'provisional','provisional_language_parent_prior_readout_v1')
    posterior=publication(tmp_path/'posterior',controller.CONDITION)
    manifest=controller.read(posterior/'manifest.json')
    for name in ('manifest.json','resolved_config.json','raw_predictions/gmmap.npz'):
        path=provisional/name;manifest['sources'][str(path)]=digest(path)
    atomic_json(posterior/'manifest.json',manifest)
    assert controller.validate_bound_publication(posterior,provisional)['frames']==2
    (provisional/'resolved_config.json').write_text('{}')
    with pytest.raises(ValueError,match='changed publication source'):
        controller.validate_bound_publication(posterior,provisional)


def test_dependency_needs_publication_not_provisional_score(tmp_path):
    source=tmp_path/'source';(source/'tasks').mkdir(parents=True)
    names=['capture-scene','replay-O-scene'];atomic_json(source/'plan.json',dict(tasks=names))
    capture=tmp_path/'capture';(capture/'replay').mkdir(parents=True)
    for name in ('manifest.json','query_features.npz'):(capture/'replay'/name).write_bytes(b'x')
    field=tmp_path/'field';(field/'field_map').mkdir(parents=True);(field/'raw_predictions').mkdir()
    for path in (field/'manifest.json',field/'field_map/field_query.npz',
                 field/'field_map/field_language_bank.npz',field/'raw_predictions/gmmap.npz'):path.write_bytes(b'x')
    atomic_json(source/'tasks/capture-scene.json',dict(status='complete',output=str(capture)))
    atomic_json(source/'tasks/replay-O-scene.json',dict(status='complete',output=str(field)))
    provisional=tmp_path/'provisionals';publication(provisional/'scene','provisional_language_parent_prior_readout_v1')
    result=controller.dependency_state(source,provisional,'scene')
    assert result['ready'] and not (provisional/'scene/evaluation').exists()


def test_expected_job_method_and_frame_guard():
    for scene in controller.DEV:
        job=controller.expected_job(scene)
        assert job['method']=='Field-object-posterior' and job['seed']==0
        assert len(job['query_frames'])>0


def test_controller_reuses_frozen_helper_without_changing_its_globals(tmp_path):
    before=controller.helper.CONDITION
    source=tmp_path/'source';source.mkdir();(source/'source_lock.json').write_bytes(b'lock')
    frozen=controller.source_hashes(source)
    assert str(controller.HELPER_PATH) in frozen
    assert str(controller.ROOT/'scripts/export-outdoor-object-posterior.py') in frozen
    assert controller.helper.CONDITION==before=='provisional_language_parent_prior_readout_v1'
    env=controller.helper.worker_environment()
    assert env['CUDA_VISIBLE_DEVICES']=='' and env['OMP_THREAD_LIMIT']=='1'
