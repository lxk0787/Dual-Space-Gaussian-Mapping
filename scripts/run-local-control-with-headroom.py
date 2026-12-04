#!/usr/bin/env python3
"""Run the frozen local-only control when bounded CPU/memory headroom exists."""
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


OLD_CONTROLLER = ROOT/'scripts/run-outdoor-local-control-evaluation.py'
_spec=importlib.util.spec_from_file_location('frozen_local_controller',OLD_CONTROLLER)
old=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(old)
MINIMUM_MEMORY_KIB=48*1024*1024
MAXIMUM_LOAD_PERCENT=75.


def headroom(memory_available_kib, load_one, cpu_count):
    if memory_available_kib<0 or load_one<0 or cpu_count<1:raise ValueError('invalid resource reading')
    load_percent=100.*load_one/cpu_count
    return dict(ready=memory_available_kib>=MINIMUM_MEMORY_KIB and load_percent<MAXIMUM_LOAD_PERCENT,
        memory_available_kib=int(memory_available_kib),minimum_memory_kib=MINIMUM_MEMORY_KIB,
        load_one=float(load_one),cpu_count=int(cpu_count),load_percent=load_percent,
        maximum_load_percent=MAXIMUM_LOAD_PERCENT)


def resource_snapshot(meminfo=Path('/proc/meminfo'),loadavg=Path('/proc/loadavg'),cpu_count=None):
    memory={row.split(':',1)[0]:row.split(':',1)[1].strip().split()[0]
            for row in Path(meminfo).read_text().splitlines() if ':' in row}
    return headroom(int(memory['MemAvailable']),float(Path(loadavg).read_text().split()[0]),cpu_count or os.cpu_count())


def environment():
    return dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')


def exact_process(receipt):
    try:
        command=(Path('/proc')/str(int(receipt['pid']))/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        return command==[str(value).encode() for value in receipt['command']]
    except (FileNotFoundError,KeyError,ValueError,ProcessLookupError):return False


def superseded_receipt(path,new_output):
    path=Path(path).resolve()
    if path==Path(new_output).resolve():raise ValueError('superseded and new output roots must differ')
    required=[path/'controller.json',path/'plan.json',path/'status.json']
    if any(not item.is_file() for item in required):raise ValueError('incomplete superseded controller receipt')
    controller,plan,status=map(read,required)
    if (plan.get('condition')!='local_only_publication_v1' or plan.get('scenes')!=list(DEV)
            or plan.get('seeds')!=[0] or status.get('status')!='waiting'
            or status.get('full_replays_ready') is not True):
        raise ValueError('superseded root is not the waiting local-only control')
    return dict(root=str(path),pid=int(controller['pid']),plan_sha256=digest(required[1]),
        controller_receipt_sha256=digest(required[0]),status_at_supersession='waiting',
        full_replays_ready=True,pending=list(status.get('pending',[])),
        scope='scheduling-only supersession; no algorithm, source, or result reuse')


def frozen_sources(source_root):
    paths=[Path(__file__).resolve(),OLD_CONTROLLER,ROOT/'scripts/export-outdoor-local-refinement.py',
        ROOT/'src/gmmapro/outdoor/local_core_refinement.py',
        ROOT/'configs/benchmark/outdoor_field_local_publication_v1.json',
        ROOT/'scripts/evaluate-outdoor-candidate-full.py',ROOT/'src/gmmapro/evaluation/outdoor_candidate.py',
        Path(source_root)/'source_lock.json']
    paths += [BASE/'jobs'/(scene+'-OVI-s0.json') for scene in DEV]
    paths += [BASE/'queries'/scene/'manifest.json' for scene in DEV]
    return {str(path):digest(path) for path in paths}


def expected_job(scene):
    job=read(BASE/'jobs'/(scene+'-OVI-s0.json'));job.update(method='Field-local-F',seed=0);return job


def validate_publication(directory,scene,sources):
    directory=Path(directory);manifest_path=directory/'manifest.json'
    if not manifest_path.is_file():return False
    manifest=read(manifest_path);raw=directory/'raw_predictions/gmmap.npz'
    if (manifest.get('status')!='complete' or manifest.get('condition')!='local_only_publication_v1'
            or not manifest.get('paired_R_control_bitwise_equal') or manifest.get('frames')!=len(expected_job(scene)['query_frames'])
            or not raw.is_file() or digest(raw)!=manifest.get('prediction_sha256')
            or not (directory/'resolved_config.json').is_file()):
        raise ValueError('invalid local-only publication')
    for path,sha in manifest.get('source_hashes',{}).items():
        if not Path(path).is_file() or digest(path)!=sha:raise ValueError('changed publication source: '+path)
    expected=[sources['F']/'manifest.json',sources['F']/'field_map/field_query.npz',
              sources['R']/'manifest.json',sources['R']/'raw_predictions/gmmap.npz',
              sources['reference']/'startup_resolved_config.json',sources['reference']/'replay/manifest.json']
    for path in expected:
        if manifest.get('source_hashes',{}).get(str(path))!=digest(path):
            raise ValueError('publication not bound to expected F/R/reference source: '+str(path))
    return manifest


def validate_job(path,scene,publication):
    if not Path(path).is_file() or read(path)!=expected_job(scene):raise ValueError('changed exact scoring job')
    if publication['frames']!=len(read(path)['query_frames']):raise ValueError('publication/job frame mismatch')


def validate_score(directory,scene,publication):
    directory=Path(directory);job=directory/'job.json';validate_job(job,scene,publication)
    if not old.completed_score(directory):return False
    manifest=read(directory/'evaluation/manifest.json');signature=manifest['signature'];source=signature.get('source',{})
    raw=directory/'raw_predictions/gmmap.npz'
    if (signature.get('native_instances') is not True or Path(source.get('path','')).resolve()!=raw.resolve()
            or source.get('sha256')!=publication['prediction_sha256'] or manifest.get('evaluated_frames')!=publication['frames']):
        raise ValueError('completed score is not bound to exact local publication')
    return True


def dependency_state(source_root):
    current=states(Path(source_root));required=['capture-'+scene for scene in DEV]
    required += [f'replay-{variant}-{scene}' for scene in DEV for variant in ('F','R')]
    failed=[name for name in required if current.get(name,{}).get('status') in ('failed','blocked')]
    missing=[name for name in required if current.get(name,{}).get('status')!='complete']
    return current,required,failed,missing


def ensure_plan(path,value):
    if Path(path).exists():
        if read(path)!=value:raise ValueError('existing headroom plan differs; use a new output root')
    else:atomic_json(path,value)


def record_attempt(root,scene,phase,command):
    path=Path(root)/(scene+'.state.json');state=read(path) if path.exists() else dict(scene=scene,attempts=[])
    state['attempts'].append(dict(phase=phase,started=time.time(),command=list(map(str,command))))
    state.update(status='running',phase=phase);atomic_json(path,state);return path,state


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--supersedes',type=Path,required=True)
    p.add_argument('--detach',action='store_true');a=p.parse_args()
    a.source_root=a.source_root.resolve();a.output=a.output.resolve();a.supersedes=a.supersedes.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.detach:
        command=[sys.executable,str(Path(__file__).resolve()),'--source-root',str(a.source_root),
                 '--output',str(a.output),'--supersedes',str(a.supersedes)]
        with (a.output/'controller.launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);receipt=a.output/'controller.json'
            if receipt.exists():
                detail='active' if exact_process(read(receipt)) else 'stale; explicit recovery required'
                raise RuntimeError('controller receipt already exists: '+detail)
            with (a.output/'controller.log').open('ab') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(receipt,dict(pid=process.pid,command=command,started=time.time()))
        print(process.pid);return 0
    with (a.output/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);frozen=frozen_sources(a.source_root)
        superseded=superseded_receipt(a.supersedes,a.output)
        plan=dict(condition='local_only_publication_v1',parent='F',scenes=list(DEV),seeds=[0],
            scheduling=dict(minimum_mem_available_gib=48,maximum_load_percent_exclusive=75,maximum_own_cpu_jobs=1),
            source_hashes=frozen,supersedes=superseded,automatic_transfer=False,added_thresholds={},
            limitation='scheduling-only replacement; same frozen local-only export/scorer, two exposed dev scenes')
        ensure_plan(a.output/'plan.json',plan);pending=[]
        for scene in DEV:
            destination=a.output/scene
            if (destination/'manifest.json').is_file():
                current=states(a.source_root);source={v:Path(current[f'replay-{v}-{scene}']['output']) for v in ('F','R')}
                source['reference']=Path(current['capture-'+scene]['output'])
                publication=validate_publication(destination,scene,source)
                if (destination/'job.json').is_file() and validate_score(destination,scene,publication):continue
            pending.append(scene)
        while pending:
            current,required,failed,missing=dependency_state(a.source_root)
            if failed:
                atomic_json(a.output/'status.json',dict(status='blocked',failed_dependencies=failed,pending=pending));return 2
            if missing:
                atomic_json(a.output/'status.json',dict(status='waiting_dependencies',missing=missing,pending=pending));time.sleep(30);continue
            check_sources(a.source_root)
            if any(digest(path)!=sha for path,sha in frozen.items()):raise ValueError('frozen local-control source changed')
            scene=pending[0];destination=a.output/scene
            source={v:Path(current[f'replay-{v}-{scene}']['output']) for v in ('F','R')}
            source['reference']=Path(current['capture-'+scene]['output'])
            publication=validate_publication(destination,scene,source)
            if not publication:
                if destination.exists() and any(destination.iterdir()):
                    atomic_json(a.output/'status.json',dict(status='failed_partial',scene=scene,pending=pending,
                        error='partial export requires explicit recovery',automatic_restart=False));return 3
                command=[sys.executable,ROOT/'scripts/export-outdoor-local-refinement.py','--field-run',source['F'],
                    '--reference',source['reference'],'--hard-control',source['R'],'--output',destination];phase='export'
            else:
                job=expected_job(scene);job_path=destination/'job.json'
                if job_path.exists():validate_job(job_path,scene,publication)
                else:atomic_json(job_path,job)
                evaluation=destination/'evaluation'
                if (evaluation/'manifest.json').is_file() and validate_score(destination,scene,publication):
                    pending.pop(0);continue
                command=[sys.executable,ROOT/'scripts/evaluate-outdoor-candidate-full.py','--job',job_path,
                    '--queries',BASE/'queries'/scene,'--surface',destination/'raw_predictions/gmmap.npz',
                    '--output',evaluation,'--native-instances','--neighbor-cache',a.source_root/'shared-neighbors'];phase='score'
            resources=resource_snapshot()
            if not resources['ready']:
                atomic_json(a.output/'status.json',dict(status='waiting_headroom',scene=scene,pending=pending,
                    resources=resources,active_source_cpu_tasks=[name for name,t in current.items()
                        if t.get('status')=='running' and t.get('resource')=='cpu']))
                time.sleep(30);continue
            state_path,state=record_attempt(a.output,scene,phase,command)
            atomic_json(a.output/'status.json',dict(status='running',scene=scene,phase=phase,pending=pending,resources=resources))
            try:
                with (a.output/(scene+'.log')).open('a') as log:
                    log.write(json.dumps(list(map(str,command)))+'\n');log.flush()
                    subprocess.run(list(map(str,command)),cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
            except Exception as error:
                state.update(status='failed',finished=time.time(),error=repr(error));atomic_json(state_path,state)
                atomic_json(a.output/'status.json',dict(status='failed',scene=scene,phase=phase,error=repr(error),
                    pending=pending,automatic_restart=False));return 1
            state.update(status='complete',finished=time.time());atomic_json(state_path,state)
            publication=validate_publication(destination,scene,source)
            if phase=='score':
                if not validate_score(destination,scene,publication):raise ValueError('scorer exited without completion')
                pending.pop(0)
        atomic_json(a.output/'status.json',dict(status='complete',scenes=list(DEV),automatic_transfer=False,
            supersedes=superseded,maximum_own_cpu_jobs=1,gpus=0))
    return 0


if __name__=='__main__':raise SystemExit(main())
