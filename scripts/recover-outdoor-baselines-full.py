#!/usr/bin/env python3
"""Audited v4 recovery: undefined AP stays null, completed metrics stay intact.

Never overwrite the original source lock or re-run completed map inference.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from gmmapro.evaluation.outdoor_full import ROOT,digest,write_json

SPEC=importlib.util.spec_from_file_location('suite',ROOT/'scripts/run-outdoor-baselines-full.py')
suite=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(suite)
ALLOWED=['src/gmmapro/evaluation/outdoor_full.py','scripts/evaluate-outdoor-full-baseline.py',
         'scripts/report-outdoor-baselines-full.py','scripts/run-outdoor-rayfronts-static-baseline.py']

def verify(root,plan=None):
    original=suite.read(root/'source_lock.json')
    for p,sha in original['files'].items():
        if str(Path(p).relative_to(ROOT)) not in ALLOWED and digest(p)!=sha:raise ValueError('unexpected frozen code change: '+p)
    for repo,state in original['upstream'].items():
        if suite.git(repo,'rev-parse','HEAD')!=state['commit']:raise ValueError('changed upstream commit')
        import hashlib
        if hashlib.sha256(suite.git(repo,'diff','HEAD','--').encode()).hexdigest()!=state['diff_sha256']:raise ValueError('changed upstream patch')
    current={str(ROOT/p):digest(ROOT/p) for p in ALLOWED+[str(Path(__file__).resolve().relative_to(ROOT))]}
    if plan and plan['recovery_code']!=current:raise ValueError('recovery implementation changed after freeze')
    return current

def prepare(root):
    directory=root/'recovery_20260927';directory.mkdir(exist_ok=True)
    if (directory/'plan.json').exists():verify(root,suite.read(directory/'plan.json'));return
    code=verify(root);tasks=[suite.read(p) for p in (root/'tasks').glob('*.json')]
    if any(t['status']=='running' for t in tasks):raise ValueError('original workers must be finished')
    selected=[t for t in tasks if t['status'] in ['failed','blocked']]
    for t in selected:
        write_json(directory/'prior_tasks'/f"{t['id']}.json",t)
        old=root/'evaluation'/t['id'][5:]/'manifest.json'
        if t['kind']=='evaluation' and old.exists():write_json(directory/'prior_manifests'/f"{t['id']}.json",suite.read(old))
    plan=dict(original_lock_sha256=digest(root/'source_lock.json'),recovery_code=code,tasks=[t['id'] for t in selected],
        change='finite AP path unchanged; nonfinite component ranking explicitly unavailable, never zero-filled; preserve labels. Retry one saved-map query OOM on a freer GPU.',
        created=time.time(),prior_completed_evaluations=sum(t['kind']=='evaluation' and t['status']=='complete' for t in tasks))
    write_json(directory/'plan.json',plan)

def execute(root,name,gpu):
    plan=suite.read(root/'recovery_20260927/plan.json');verify(root,plan)
    path=root/'tasks'/f'{name}.json';task=suite.read(path)
    if task['status']=='complete':return
    task.update(status='running',pid=os.getpid(),started=time.time(),attempts=task['attempts']+1,recovery_plan_sha256=digest(root/'recovery_20260927/plan.json'))
    write_json(path,task);log=root/'logs'/f"{name}-recovery-{task['attempts']}.log"
    try:
        if task['kind']=='mapping':
            if name!='kitti360-0002-RayFronts-s1':raise ValueError('unreviewed mapping failure')
            prior=root/'mapping'/name/'attempt-1/native';output=root/'mapping'/name/f"attempt-{task['attempts']}"/'native'
            while not suite.gpu_ready(gpu,40000):time.sleep(30)
            suite.run([sys.executable,ROOT/'scripts/run-outdoor-rayfronts-static-baseline.py','--dataset','kitti360','--encoder','rayfronts','--gpu',gpu,
                '--output',output,'--full-job',task['job'],'--reuse-map',prior/'map.pt','--reuse-manifest',prior/'manifest.json','--recover-query-oom'],log,gpu)
            if suite.read(output/'manifest.json')['status']!='complete':raise ValueError('query recovery incomplete')
            task['result']=dict(surface=str(output/'surface.npz'),manifest=str(output/'manifest.json'),source_runtime=str(output))
        elif task['kind']=='evaluation':
            parent_path=root/'tasks'/f"{task['depends']}.json"
            while suite.read(parent_path)['status'] in ['running','pending']:time.sleep(10)
            parent=suite.read(parent_path)
            if parent['status']!='complete':raise ValueError('mapping prerequisite incomplete')
            output=root/'evaluation'/task['depends']
            suite.run([sys.executable,ROOT/'scripts/evaluate-outdoor-full-baseline.py','--job',task['job'],'--queries',root/'queries'/task['scene'],
                '--surface',parent['result']['surface'],'--output',output],log,None)
            if suite.read(output/'manifest.json')['status']!='complete':raise ValueError('evaluation incomplete')
            task['result']=dict(output=str(output),manifest=str(output/'manifest.json'))
        else:raise ValueError('unexpected recovery stage')
        task['status']='complete';task.pop('error',None);task.pop('traceback',None)
    except Exception as e:task.update(status='failed',error=repr(e),traceback=traceback.format_exc())
    finally:task['finished']=time.time();write_json(path,task)

def run(root,gpu,workers):
    directory=root/'recovery_20260927'
    with suite.lock(directory/'worker.lock',False):
        prepare(root);plan=suite.read(directory/'plan.json');verify(root,plan)
        selected=[suite.read(root/'tasks'/f'{n}.json') for n in plan['tasks']]
        for t in selected:
            if t['status']=='complete':continue
            if t['status']=='running' and suite.alive(t['pid']):raise ValueError('live recovery already owns task')
            t['status']='pending';write_json(root/'tasks'/f"{t['id']}.json",t)
        with ThreadPoolExecutor(max_workers=1) as gp,ThreadPoolExecutor(max_workers=workers) as cp:
            futures=[gp.submit(execute,root,t['id'],gpu) for t in selected if t['kind']=='mapping' and t['status']!='complete']
            futures += [cp.submit(execute,root,t['id'],None) for t in selected if t['kind']=='evaluation' and t['status']!='complete']
            while any(not f.done() for f in futures):
                write_json(root/'status.json',dict(suite.status(root),heartbeat=time.time(),pid=os.getpid(),recovery=True))
                try:suite.run([sys.executable,ROOT/'scripts/report-outdoor-baselines-full.py','--root',root],directory/'report.log')
                except subprocess.CalledProcessError:pass
                time.sleep(45)
            for f in futures:f.result()
        suite.run([sys.executable,ROOT/'scripts/report-outdoor-baselines-full.py','--root',root],directory/'report.log')
        write_json(root/'status.json',dict(suite.status(root),finished=time.time(),recovery=True))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/outdoor-baselines-full-v4-20260922'));p.add_argument('--gpu',type=int,default=6)
    p.add_argument('--cpu-workers',type=int,default=6);p.add_argument('--detach',action='store_true');a=p.parse_args()
    if not 1<=a.cpu_workers<=8:raise ValueError('one to eight CPU workers')
    if a.detach:
        prepare(a.root)
        with (a.root/'recovery_20260927/worker.log').open('a') as log:
            child=subprocess.Popen([sys.executable,__file__,'--root',str(a.root),'--gpu',str(a.gpu),'--cpu-workers',str(a.cpu_workers)],cwd=ROOT,env=suite.environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(child.pid)
    else:run(a.root,a.gpu,a.cpu_workers)

if __name__=='__main__':main()
