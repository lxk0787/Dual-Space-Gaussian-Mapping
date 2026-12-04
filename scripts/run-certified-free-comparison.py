#!/usr/bin/env python3
"""Immutable worker and resumable driver for same-GMMap planner comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np
from gmmapro.navigation.ompl_common import AXES,MeshValidator,save,sha

ROOT=Path(__file__).resolve().parents[1]
INPUT=Path('/runs/navigation-paper-dense-v3/scenes')
PYTHON='/data/external/navigation_benchmarks/splatplan-env/bin/python'
RRT_PYTHON='/data/external/navigation_benchmarks/rrt-env/bin/python'
METHODS=['splat','sfc1','sfc2','sfc3','sfc4','rrtstar','nerfnav_gmm','native_free_seed','native_free_constraints']


def hashes():
    paths=[Path(__file__).resolve(),ROOT/'src/gmmapro/navigation/splatnav_comparison.py',
        ROOT/'src/gmmapro/navigation/certified_free.py',ROOT/'src/gmmapro/navigation/paper_task_contract.py',
        ROOT/'src/gmmapro/navigation/native_free_seed.py',ROOT/'src/gmmapro/navigation/ompl_common.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def worker(a):
    from gmmapro.navigation.splatnav_comparison import make_planner,UPSTREAM
    import torch
    np.random.seed(a.seed);torch.manual_seed(a.seed)
    scene=a.input_root/a.scene;out=a.root/a.scene/a.method/('seed-'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
    task=json.loads((scene/'tasks.json').read_text());lo=np.array(task['bounds']['lo']);hi=np.array(task['bounds']['hi'])
    inputs={x:sha(scene/x) for x in ['tasks.json','map.gmmap','occupied_geometry.npz','free_geometry.npz','mesh.npz']}
    contract=dict(code=hashes(),input_hashes=inputs,seed=a.seed,method=a.method,limit=a.limit)
    if (out/'results.json').exists():
        old=json.loads((out/'results.json').read_text())
        if old['contract']!=contract:raise ValueError('cannot mix existing result with changed source/input/config')
        return
    os.chdir(out)
    occ=np.load(scene/'occupied_geometry.npz');free=np.load(scene/'free_geometry.npz')
    log=dict(scene=a.scene,seed=a.seed,method=a.method,source=str(scene.resolve()),
        upstream_commit=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip(),
        integration_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        python=sys.version,torch_version=torch.__version__,numpy_version=np.__version__,
        robot_axes=AXES.tolist(),goal_tolerance=.1,outer_timeout_s=30,
        units='normalized source coordinates NOT meters',cpu_threads=2,gpu='none',
        unknown_policy='optimistic finite-workspace, common; no physical safety claim',
        protocol='same_native_gmmap_occupied_2sigma_fixed_yaw_v2')
    if a.method=='rrtstar':
        from ompl import util as ou
        ou.RNG.setSeed(a.seed+1)
    build=time.perf_counter();error=None;query=None
    try:query=make_planner(a.method,occ['means'],4*occ['covariances'],
        (free['means'],free['covariances'],free['component_ids']),lo,hi,log)
    except Exception as e:error=repr(e)
    log['build_s']=time.perf_counter()-build;log['initialization_error']=error
    validator=MeshValidator(np.load(scene/'mesh.npz')['triangles'],lo,hi)
    def alarm(*_):raise TimeoutError('common 30s query budget')
    signal.signal(signal.SIGALRM,alarm);rows=[]
    for entry in task['seeds'][str(a.seed)][:a.limit]:
        start,goal=np.array(entry['start']),np.array(entry['goal']);path=None
        row=dict(task=entry['id'],seed=a.seed,kind=entry['kind']);tick=time.perf_counter()
        try:
            if error:raise RuntimeError(error)
            signal.alarm(30);path,meta=query(start,goal);row.update(meta)
        except Exception as e:row.update(solver_success=False,error=repr(e))
        finally:signal.alarm(0)
        row['query_s']=time.perf_counter()-tick;tick=time.perf_counter()
        row['validation']=validator.validate(path,start,goal);row['validation_s']=time.perf_counter()-tick
        row['success']=bool(row.get('solver_success') and row['validation']['valid'])
        # Nonfinite trajectories are failed outputs, not JSON NaN literals.
        row['samples']=np.asarray(path).tolist() if path is not None and np.isfinite(path).all() else None
        rows.append(row);save(out/'progress.json',dict(contract=contract,manifest=log,rows=rows,complete=False))
        print(a.scene,a.method,a.seed,entry['id'],row['success'],row.get('error',row['validation']['reason']),flush=True)
    save(out/'results.json',dict(contract=contract,manifest=log,rows=rows,complete=True,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--input-root',type=Path,default=INPUT);p.add_argument('--worker',action='store_true')
    p.add_argument('--scene');p.add_argument('--method',choices=METHODS);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--scenes',default='');p.add_argument('--methods',default=','.join(METHODS))
    p.add_argument('--seeds',default='0,1,2');p.add_argument('--limit',type=int,default=20)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    a.root=a.root.resolve();a.input_root=a.input_root.resolve()
    if a.worker:return worker(a)
    a.root.mkdir(parents=True,exist_ok=True)
    scenes=a.scenes.split(',') if a.scenes else sorted(x.name for x in a.input_root.iterdir() if (x/'tasks.json').exists())
    methods=a.methods.split(',');seeds=[int(s) for s in a.seeds.split(',')]
    cfg=dict(scenes=scenes,methods=methods,seeds=seeds,limit=a.limit,workers=a.workers,
        input_root=str(a.input_root),code=hashes(),development_scenes=['Apartment','Easy'])
    cfgpath=a.root/'config.resolved.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=cfg:raise ValueError('immutable batch config mismatch')
    save(cfgpath,cfg)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
    jobs=[(s,m,seed) for seed in seeds for s in scenes for m in methods[seed%len(methods):]+methods[:seed%len(methods)]]
    def run(job):
        s,m,seed=job;out=a.root/s/m/('seed-'+str(seed));out.mkdir(parents=True,exist_ok=True)
        cmd=[RRT_PYTHON if m=='rrtstar' else PYTHON,str(Path(__file__).resolve()),'--worker','--root',str(a.root),
            '--input-root',str(a.input_root),'--scene',s,'--method',m,'--seed',str(seed),'--limit',str(a.limit)]
        with (out/'worker.log').open('a') as log:
            try:r=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=90+35*a.limit);code=r.returncode
            except subprocess.TimeoutExpired:code=124
        row=dict(scene=s,method=m,seed=seed,returncode=code,complete=(out/'results.json').exists(),command=cmd)
        save(out/'job_status.json',row);return row
    status=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(run,j) for j in jobs]):
            status.append(f.result());save(a.root/'status.json',status)
            print(len(status),'/',len(jobs),status[-1]['scene'],status[-1]['method'],status[-1]['returncode'],flush=True)
    if any(x['returncode'] or not x['complete'] for x in status):raise SystemExit('batch contains incomplete workers; see status.json')


if __name__=='__main__':main()
