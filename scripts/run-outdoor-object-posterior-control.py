#!/usr/bin/env python3
"""Sequential two-scene object-posterior export and frozen-v4 scoring control."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.evaluation.field_suite import BASE, DEV, ROOT, check_sources, read, states
from gmmapro.outdoor.field_replay import atomic_json, digest


CONDITION = 'object_posterior_mixture_readout_v1'
HELPER_PATH = ROOT/'scripts/run-outdoor-provisional-control.py'
_spec = importlib.util.spec_from_file_location('frozen_provisional_controller', HELPER_PATH)
helper = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(helper)


def source_hashes(source_root):
    paths = [Path(__file__).resolve(), ROOT/'scripts/export-outdoor-object-posterior.py',
        ROOT/'src/gmmapro/outdoor/object_posterior_readout.py', HELPER_PATH,
        ROOT/'src/gmmapro/outdoor/provisional_language_readout.py',
        ROOT/'src/gmmapro/outdoor/coverage_field_readout.py',
        ROOT/'scripts/evaluate-outdoor-candidate-full.py',
        ROOT/'src/gmmapro/evaluation/outdoor_candidate.py', Path(source_root)/'source_lock.json']
    return {str(path):digest(path) for path in paths}


def expected_job(scene):
    job = read(BASE/'jobs'/(scene+'-OVI-s0.json'))
    job.update(method='Field-object-posterior', seed=0)
    return job


def validate_job(path, scene, publication):
    expected = expected_job(scene)
    if read(path) != expected or publication.get('frames') != len(expected['query_frames']):
        raise ValueError('existing job, scene frames, or method differs from frozen protocol')
    return expected


def validate_bound_publication(directory, provisional):
    publication = helper.validate_publication(directory, condition=CONDITION)
    if not publication:
        return False
    required = [Path(provisional)/name for name in
                ('manifest.json', 'resolved_config.json', 'raw_predictions/gmmap.npz')]
    for path in required:
        if publication['sources'].get(str(path)) != digest(path):
            raise ValueError('posterior publication is not bound to provisional source: '+str(path))
    return publication


def dependency_state(source_root, provisional_root, scene):
    missing, failed = [], []
    try:
        current = states(source_root)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        return dict(ready=False, missing=['source task plan'], failed=[], detail=repr(error))
    for name in ('capture-'+scene, 'replay-O-'+scene):
        task = current.get(name)
        if task is None or task.get('status') not in ('complete', 'failed', 'blocked'):
            missing.append(name)
        elif task['status'] in ('failed', 'blocked'):
            failed.append(name)
        else:
            output = Path(task.get('output', ''))
            files = ([output/'replay/manifest.json', output/'replay/query_features.npz']
                     if name.startswith('capture-') else
                     [output/'manifest.json', output/'field_map/field_query.npz',
                      output/'field_map/field_language_bank.npz', output/'raw_predictions/gmmap.npz'])
            missing.extend(str(path) for path in files if not path.is_file())
    provisional = Path(provisional_root)/scene
    if not (provisional/'manifest.json').is_file():
        missing.append('provisional publication '+scene)
        status = Path(provisional_root)/'status.json'
        if status.is_file() and read(status).get('status') in ('failed', 'blocked'):
            failed.append('provisional controller '+scene)
    return dict(ready=not missing and not failed, missing=missing, failed=failed,
                source=current if not missing and not failed else None, provisional=provisional)


def attempt(output, scene, phase, command):
    path = Path(output)/(scene+'.state.json')
    state = read(path) if path.exists() else dict(scene=scene, attempts=[])
    retries = sum(row['phase'] == phase for row in state['attempts'])
    state['attempts'].append(dict(phase=phase, retry=retries, started=time.time(),
                                  command=list(map(str, command))))
    state.update(status='running', phase=phase, retries=retries); atomic_json(path, state)
    return path, state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--provisional-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--detach', action='store_true')
    a = p.parse_args(); a.source_root=a.source_root.resolve(); a.provisional_root=a.provisional_root.resolve()
    a.output=a.output.resolve(); a.output.mkdir(parents=True, exist_ok=True)
    if a.detach:
        command=[sys.executable,str(Path(__file__).resolve()),'--source-root',str(a.source_root),
                 '--provisional-root',str(a.provisional_root),'--output',str(a.output)]
        with (a.output/'controller.launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); receipt=a.output/'controller.json'
            if receipt.exists():
                old=read(receipt); detail='active' if helper.exact_process(old) else 'stale; explicit recovery required'
                raise RuntimeError('controller receipt already exists: '+detail)
            with (a.output/'controller.log').open('ab') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=helper.worker_environment(),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(receipt,dict(pid=process.pid,command=command,started=time.time()))
        print(process.pid); return 0
    with (a.output/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); frozen=source_hashes(a.source_root)
        plan=dict(condition=CONDITION,scenes=list(DEV),seeds=[0],source_root=str(a.source_root),
            provisional_root=str(a.provisional_root),source_hashes=frozen,maximum_own_cpu_jobs=1,maximum_gpus=0,
            automatic_transfer=False,scoring='frozen full v4; native IDs; shared neighbors',
            limitation='semantic aggregation development control; no accuracy or transfer claim')
        helper.ensure_plan(a.output/'plan.json',plan)
        for scene in DEV:
            destination=a.output/scene; provisional=a.provisional_root/scene
            publication=validate_bound_publication(destination,provisional)
            job_path=destination/'job.json'
            if job_path.exists(): validate_job(job_path,scene,publication or {'frames':-1})
            if publication and job_path.exists() and helper.validate_score(destination,publication,job_path):
                continue
            while True:
                dependency=dependency_state(a.source_root,a.provisional_root,scene)
                if dependency['failed']:
                    atomic_json(a.output/'status.json',dict(status='blocked',scene=scene,
                        failed_dependencies=dependency['failed'],missing=dependency['missing']));return 2
                if not dependency['ready']:
                    atomic_json(a.output/'status.json',dict(status='waiting',scene=scene,
                        failed_dependencies=[],missing=dependency['missing']));time.sleep(30);continue
                check_sources(a.source_root)
                if any(digest(path)!=sha for path,sha in frozen.items()):raise ValueError('frozen source changed')
                provisional_manifest=helper.validate_publication(dependency['provisional'],
                    condition='provisional_language_parent_prior_readout_v1')
                if not provisional_manifest:time.sleep(30);continue
                source=dependency['source'];field=Path(source['replay-O-'+scene]['output'])
                cache=Path(source['capture-'+scene]['output'])/'replay'
                if not publication:
                    if destination.exists() and any(destination.iterdir()):
                        config=destination/'resolved_config.json'
                        if config.exists() and read(config).get('condition')!=CONDITION:
                            raise ValueError('mismatching partial posterior configuration')
                        atomic_json(a.output/'status.json',dict(status='waiting_partial',scene=scene,
                            missing=[str(destination/'manifest.json')]));time.sleep(30)
                        publication=validate_bound_publication(destination,provisional);continue
                    command=[sys.executable,ROOT/'scripts/export-outdoor-object-posterior.py',
                        '--provisional',provisional,'--field-run',field,'--cache',cache,'--output',destination]
                    phase='export'
                else:
                    destination.mkdir(parents=True,exist_ok=True);job=expected_job(scene)
                    if publication['frames']!=len(job['query_frames']):raise ValueError('publication/job frame mismatch')
                    if job_path.exists():validate_job(job_path,scene,publication)
                    else:atomic_json(job_path,job)
                    evaluation=destination/'evaluation'
                    if (evaluation/'manifest.json').exists():helper.validate_score(destination,publication,job_path)
                    command=[sys.executable,ROOT/'scripts/evaluate-outdoor-candidate-full.py','--job',job_path,
                        '--queries',BASE/'queries'/scene,'--surface',destination/'raw_predictions/gmmap.npz',
                        '--output',evaluation,'--native-instances','--neighbor-cache',a.source_root/'shared-neighbors']
                    phase='score'
                state_path,state=attempt(a.output,scene,phase,command)
                atomic_json(a.output/'status.json',dict(status='running',scene=scene,phase=phase,retries=state['retries']))
                try:
                    with (a.output/(scene+'.log')).open('a') as log:
                        log.write(json.dumps(list(map(str,command)))+'\n');log.flush()
                        subprocess.run(list(map(str,command)),cwd=ROOT,env=helper.worker_environment(),
                                       stdout=log,stderr=subprocess.STDOUT,check=True)
                except Exception as error:
                    state.update(status='failed',finished=time.time(),error=repr(error));atomic_json(state_path,state)
                    atomic_json(a.output/'status.json',dict(status='failed',scene=scene,phase=phase,
                        retries=state['retries'],automatic_restart=False,error=repr(error)));return 1
                state.update(status='complete',finished=time.time());atomic_json(state_path,state)
                publication=validate_bound_publication(destination,provisional)
                if phase=='score':
                    validate_job(job_path,scene,publication)
                    if not helper.validate_score(destination,publication,job_path):
                        raise ValueError('scorer exited without validated completion')
                    break
        atomic_json(a.output/'status.json',dict(status='complete',scenes=list(DEV),maximum_own_cpu_jobs=1,
            gpus=0,automatic_transfer=False))
    return 0


if __name__=='__main__':sys.exit(main())
