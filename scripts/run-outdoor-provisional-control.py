#!/usr/bin/env python3
"""Durable sequential two-scene provisional-language control and v4 scoring.

This development-only controller never schedules mapping, uses no GPU, runs at
most one CPU subprocess, and never transfers a selected configuration.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.evaluation.field_suite import BASE, DEV, ROOT, check_sources, read, states
from gmmapro.outdoor.field_replay import atomic_json, digest


CONDITION = 'provisional_language_parent_prior_readout_v1'


def worker_environment():
    return dict(os.environ, PYTHONPATH=str(ROOT/'src'), CUDA_VISIBLE_DEVICES='',
                OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1',
                MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')


def frozen_sources(source_root):
    paths = [Path(__file__).resolve(),
        ROOT/'scripts/export-outdoor-provisional-language-semantics.py',
        ROOT/'src/gmmapro/outdoor/provisional_language_readout.py',
        ROOT/'src/gmmapro/outdoor/coverage_field_readout.py',
        ROOT/'scripts/evaluate-outdoor-candidate-full.py',
        ROOT/'src/gmmapro/evaluation/outdoor_candidate.py',
        Path(source_root)/'source_lock.json']
    return {str(path): digest(path) for path in paths}


def ensure_plan(path, expected):
    """Create once; a prior plan is immutable even when it disagrees."""
    path = Path(path)
    if path.exists():
        if read(path) != expected:
            raise ValueError('existing provisional-control plan differs; use a new output root')
        return
    atomic_json(path, expected)


def validate_publication(directory, *, condition=CONDITION):
    directory = Path(directory); manifest_path = directory/'manifest.json'
    config_path = directory/'resolved_config.json'; prediction = directory/'raw_predictions/gmmap.npz'
    if not manifest_path.exists():
        return False
    manifest = read(manifest_path)
    if (manifest.get('status') != 'complete' or not manifest.get('same_surface_and_R_identity')
            or not config_path.exists() or read(config_path).get('condition') != condition
            or not prediction.exists() or digest(prediction) != manifest.get('prediction_sha256')
            or not manifest.get('sources')):
        raise ValueError('invalid completed publication: ' + str(directory))
    for path, sha in manifest.get('sources', {}).items():
        if not Path(path).is_file() or digest(path) != sha:
            raise ValueError('changed publication source: ' + path)
    return manifest


def validate_parent(directory):
    manifest = validate_publication(directory, condition='parent_prior_semantic_readout_v1')
    if not manifest:
        return False
    return manifest


def validate_score(directory, publication, job_path):
    """Return complete only after validating signature and every final output."""
    directory = Path(directory); path = directory/'evaluation/manifest.json'
    if not path.exists():
        return False
    manifest = read(path); signature = manifest.get('signature', {})
    source = signature.get('source', {})
    prediction = directory/'raw_predictions/gmmap.npz'
    if (signature.get('job_sha256') != digest(job_path)
            or signature.get('native_instances') is not True
            or Path(source.get('path', '')).resolve() != prediction.resolve()
            or source.get('sha256') != publication['prediction_sha256']
            or digest(prediction) != source.get('sha256')):
        raise ValueError('changed or incompatible scoring signature')
    for record in signature.values():
        if isinstance(record, dict) and 'path' in record and 'sha256' in record:
            if not Path(record['path']).is_file() or digest(record['path']) != record['sha256']:
                raise ValueError('changed scoring input: ' + record['path'])
    if manifest.get('status') != 'complete':
        return False
    for key in ('aggregate', 'ap', 'surface', 'ap_availability'):
        record = manifest.get(key, {})
        if not Path(record.get('path', '')).is_file() or digest(record['path']) != record.get('sha256'):
            raise ValueError('changed completed scoring artifact: ' + key)
    return True


def dependency_state(source_root, parent_root, scene):
    """Classify readiness without treating the parent's scorer as a dependency."""
    missing, failed = [], []
    try:
        current = states(source_root)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        return dict(ready=False, missing=['source task state'], failed=[], detail=repr(error))
    required = ['capture-'+scene, 'replay-O-'+scene]
    for name in required:
        task = current.get(name)
        if task is None:
            missing.append(name)
        elif task.get('status') in ('failed', 'blocked'):
            failed.append(name)
        elif task.get('status') != 'complete' or not task.get('output'):
            missing.append(name)
        else:
            output = Path(task['output'])
            needed = ([output/'replay/manifest.json', output/'replay/query_features.npz']
                      if name.startswith('capture-') else
                      [output/'manifest.json', output/'field_map/field_query.npz',
                       output/'field_map/field_language_bank.npz', output/'raw_predictions/gmmap.npz'])
            missing.extend(str(path) for path in needed if not path.is_file())
    parent = Path(parent_root)/scene
    if not (parent/'manifest.json').exists():
        missing.append('parent publication '+scene)
        status = Path(parent_root)/'status.json'
        if status.exists() and read(status).get('status') in ('failed', 'blocked'):
            failed.append('parent controller '+scene)
    ready = not missing and not failed
    return dict(ready=ready, missing=missing, failed=failed,
                source=current if ready else None, parent=parent)


def expected_job(scene):
    job = read(BASE/'jobs'/(scene+'-OVI-s0.json'))
    job.update(method='Field-provisional-prior', seed=0)
    return job


def same_or_create(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError('existing immutable JSON differs: ' + str(path))
    else:
        atomic_json(path, value)


def record_attempt(output, scene, phase, command):
    path = Path(output)/(scene+'.state.json')
    state = read(path) if path.exists() else dict(scene=scene, attempts=[])
    attempts = state.setdefault('attempts', [])
    retries = sum(row.get('phase') == phase for row in attempts)
    attempts.append(dict(number=len(attempts)+1, phase=phase, retry=retries,
                         started=time.time(), command=list(map(str, command))))
    state.update(status='running', phase=phase, retries=retries)
    atomic_json(path, state)
    return path, state


def recorded_retries(output, scene):
    path = Path(output)/(scene+'.state.json')
    return int(read(path).get('retries', 0)) if path.exists() else 0


def exact_process(receipt):
    try:
        command = Path('/proc')/str(int(receipt['pid']))/'cmdline'
        return command.read_bytes().rstrip(b'\0').split(b'\0') == [str(v).encode() for v in receipt['command']]
    except (FileNotFoundError, KeyError, ValueError, ProcessLookupError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--parent-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    args.source_root = args.source_root.resolve(); args.parent_root = args.parent_root.resolve()
    args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        command = [sys.executable, str(Path(__file__).resolve()), '--source-root', str(args.source_root),
                   '--parent-root', str(args.parent_root), '--output', str(args.output)]
        with (args.output/'controller.launch.lock').open('a') as launch:
            fcntl.flock(launch, fcntl.LOCK_EX|fcntl.LOCK_NB)
            receipt = args.output/'controller.json'
            if receipt.exists():
                old = read(receipt)
                raise RuntimeError('controller receipt already exists (' +
                    ('exact process active' if exact_process(old) else 'stale; explicit recovery required') + ')')
            with (args.output/'controller.log').open('ab') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=worker_environment(),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            atomic_json(receipt, dict(pid=process.pid, command=command, started=time.time()))
        print(process.pid); return 0
    with (args.output/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen = frozen_sources(args.source_root)
        plan = dict(condition=CONDITION, scenes=list(DEV), seeds=[0], source_root=str(args.source_root),
            parent_root=str(args.parent_root), source_hashes=frozen, maximum_own_cpu_jobs=1,
            maximum_gpus=0, automatic_transfer=False, scoring='frozen full v4; native IDs; shared neighbors',
            limitation='two-scene development readout control; negative results retained; no accuracy or transfer claim')
        ensure_plan(args.output/'plan.json', plan)
        for scene in DEV:
            publication = validate_publication(args.output/scene)
            job_path = args.output/scene/'job.json'
            if job_path.exists() and read(job_path) != expected_job(scene):
                raise ValueError('existing scoring job differs from this scene/protocol/method')
            if publication and job_path.exists() and validate_score(args.output/scene, publication, job_path):
                continue
            while True:
                dependency = dependency_state(args.source_root, args.parent_root, scene)
                retries = recorded_retries(args.output, scene)
                if dependency['failed']:
                    atomic_json(args.output/'status.json', dict(status='blocked', pid=os.getpid(), scene=scene,
                        failed_dependencies=dependency['failed'], missing=dependency['missing'], retries=retries))
                    return 2
                if not dependency['ready']:
                    atomic_json(args.output/'status.json', dict(status='waiting', pid=os.getpid(), scene=scene,
                        missing=dependency['missing'], failed_dependencies=[], retries=retries))
                    time.sleep(30); continue
                check_sources(args.source_root)
                if any(digest(path) != sha for path, sha in frozen.items()):
                    raise ValueError('provisional-control frozen source changed')
                try:
                    parent = validate_parent(dependency['parent'])
                except Exception as error:
                    atomic_json(args.output/'status.json', dict(status='blocked', pid=os.getpid(), scene=scene,
                        failed_dependencies=['parent publication '+scene], missing=[], retries=retries,
                        error=repr(error)))
                    return 2
                if not parent:
                    time.sleep(30); continue
                source = dependency['source']; field = Path(source['replay-O-'+scene]['output'])
                cache = Path(source['capture-'+scene]['output'])/'replay'
                destination = args.output/scene
                if not publication:
                    if destination.exists() and any(destination.iterdir()):
                        config = destination/'resolved_config.json'
                        if config.exists() and read(config).get('condition') != CONDITION:
                            raise ValueError('mismatching partial provisional configuration')
                        atomic_json(args.output/'status.json', dict(status='waiting_partial', pid=os.getpid(),
                            scene=scene, missing=[str(destination/'manifest.json')], retries=retries))
                        time.sleep(30); publication = validate_publication(destination); continue
                    command = [sys.executable, ROOT/'scripts/export-outdoor-provisional-language-semantics.py',
                        '--parent-prior', dependency['parent'], '--field-run', field,
                        '--cache', cache, '--output', destination]
                    phase = 'export'
                else:
                    job = expected_job(scene); destination.mkdir(parents=True, exist_ok=True)
                    same_or_create(job_path, job)
                    evaluation = destination/'evaluation'
                    if (evaluation/'manifest.json').exists():
                        validate_score(destination, publication, job_path)
                    command = [sys.executable, ROOT/'scripts/evaluate-outdoor-candidate-full.py',
                        '--job', job_path, '--queries', BASE/'queries'/scene,
                        '--surface', destination/'raw_predictions/gmmap.npz', '--output', evaluation,
                        '--native-instances', '--neighbor-cache', args.source_root/'shared-neighbors']
                    phase = 'score'
                state_path, state = record_attempt(args.output, scene, phase, command)
                atomic_json(args.output/'status.json', dict(status='running', pid=os.getpid(), scene=scene,
                    phase=phase, retries=state['retries'], missing=[], failed_dependencies=[]))
                try:
                    with (args.output/(scene+'.log')).open('a') as log:
                        log.write(json.dumps(list(map(str, command)))+'\n'); log.flush()
                        subprocess.run(list(map(str, command)), cwd=ROOT, env=worker_environment(),
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
                except Exception as error:
                    state.update(status='failed', finished=time.time(), error=repr(error)); atomic_json(state_path, state)
                    atomic_json(args.output/'status.json', dict(status='failed', pid=os.getpid(), scene=scene,
                        phase=phase, retries=state['retries'], error=repr(error), automatic_restart=False))
                    return 1
                state.update(status='complete', finished=time.time()); atomic_json(state_path, state)
                publication = validate_publication(destination)
                if phase == 'score':
                    if not validate_score(destination, publication, job_path):
                        raise ValueError('scorer exited without validated completion')
                    break
        atomic_json(args.output/'status.json', dict(status='complete', pid=os.getpid(), scenes=list(DEV),
            maximum_own_cpu_jobs=1, gpus=0, automatic_transfer=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
