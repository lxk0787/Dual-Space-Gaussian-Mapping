#!/usr/bin/env python3
"""Frozen, resumable GPU queue for FOCI common-task and native-free ablations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np
from gmmapro.navigation.ompl_common import AXES, MeshValidator, save, sha

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/data/external/navigation_benchmarks/foci-env/bin/python'
METHODS=['foci_common','foci_free_seed','foci_free_field']


def hashes():
    files=['scripts/run-foci-gmmap-benchmark.py','src/gmmapro/navigation/foci_gmmap.py',
           'src/gmmapro/navigation/certified_free.py','src/gmmapro/navigation/paper_task_contract.py',
           'src/gmmapro/navigation/native_free_seed.py','src/gmmapro/navigation/ompl_common.py',
           'src/gmmapro/navigation/splatnav_comparison.py']
    return {p:sha(ROOT/p) for p in files}


def worker(a):
    from gmmapro.navigation.foci_gmmap import FociGmmapPlanner, UPSTREAM
    import torch
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    scene=a.input_root/a.scene; out=a.root/a.scene/a.method/('seed-'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
    contract=dict(code=hashes(),input_hashes={p:sha(scene/p) for p in
        ['tasks.json','map.gmmap','mesh.npz','occupied_geometry.npz','free_geometry.npz']},
        method=a.method,seed=a.seed,limit=a.limit)
    if (out/'results.json').exists():
        old=json.loads((out/'results.json').read_text());assert old['contract']==contract and old['complete'];return
    packet=json.loads((scene/'tasks.json').read_text());lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    occ=np.load(scene/'occupied_geometry.npz');free=np.load(scene/'free_geometry.npz')
    snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    log=dict(scene=a.scene,seed=a.seed,method=a.method,source=str(scene.resolve()),
        upstream_commit=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip(),
        integration_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        upstream_python_hashes={str(p.relative_to(UPSTREAM)):sha(p) for p in UPSTREAM.rglob('*.py')},
        python=sys.version,environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_snapshot=snapshot,cpu_threads=2,
        robot_axes=AXES.tolist(),goal_tolerance=.1,outer_timeout_s=30,
        protocol='same_native_gmmap_occupied_2sigma_fixed_yaw_v2',units='normalized NOT meters')
    os.chdir(out);tick=time.perf_counter();error=None;planner=None
    try:planner=FociGmmapPlanner(a.method,occ['means'],4*occ['covariances'],
        (free['means'],free['covariances'],free['component_ids']),lo,hi,log)
    except Exception as exc:error=repr(exc)
    log['build_s']=time.perf_counter()-tick;log['initialization_error']=error
    validator=MeshValidator(np.load(scene/'mesh.npz')['triangles'],lo,hi)
    def timeout(*_):raise TimeoutError('common 30s query budget')
    signal.signal(signal.SIGALRM,timeout);rows=[]
    for entry in packet['seeds'][str(a.seed)][:a.limit]:
        start,goal=np.array(entry['start']),np.array(entry['goal']);path=None;tick=time.perf_counter()
        row=dict(task=entry['id'],seed=a.seed,kind=entry['kind'])
        try:
            if error:raise RuntimeError(error)
            signal.alarm(30);path,meta=planner.query(start,goal);row.update(meta)
        except Exception as exc:row.update(solver_success=False,error=repr(exc))
        finally:signal.alarm(0)
        row['query_s']=time.perf_counter()-tick;tick=time.perf_counter()
        row['validation']=validator.validate(path,start,goal);row['validation_s']=time.perf_counter()-tick
        row['success']=bool(row.get('solver_success') and row['validation']['valid'])
        row['samples']=np.asarray(path).tolist() if path is not None and np.isfinite(path).all() else None
        rows.append(row);save(out/'progress.json',dict(contract=contract,manifest=log,rows=rows,complete=False))
        print(a.scene,a.method,a.seed,entry['id'],row['success'],row.get('error',row['validation']['reason']),flush=True)
    save(out/'results.json',dict(contract=contract,manifest=log,rows=rows,complete=True,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        peak_torch_vram_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
        vram_note='Torch allocator only; Warp allocation not included. Do not call this total peak VRAM.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--input-root',type=Path,default=Path('/runs/foci-gmmap-inputs-v1/scenes'))
    p.add_argument('--worker',action='store_true');p.add_argument('--scene');p.add_argument('--method',choices=METHODS)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--scenes',default='');p.add_argument('--methods',default=','.join(METHODS))
    p.add_argument('--seeds',default='0,1,2');p.add_argument('--limit',type=int,default=20);p.add_argument('--gpus',default='3,0')
    a=p.parse_args();a.root=a.root.resolve();a.input_root=a.input_root.resolve()
    if a.worker:return worker(a)
    a.root.mkdir(parents=True,exist_ok=True)
    scenes=a.scenes.split(',') if a.scenes else sorted(p.name for p in a.input_root.iterdir() if (p/'manifest.json').exists())
    methods=a.methods.split(',');seeds=[int(s) for s in a.seeds.split(',')];gpus=a.gpus.split(',')
    assert len(gpus)<=2
    cfg=dict(scenes=scenes,methods=methods,seeds=seeds,limit=a.limit,gpus=gpus,code=hashes(),
        input_root=str(a.input_root),development_scenes=['Apartment','Easy'],frozen_free_weight=1.)
    if (a.root/'config.resolved.json').exists():assert json.loads((a.root/'config.resolved.json').read_text())==cfg
    save(a.root/'config.resolved.json',cfg)
    jobs=[(s,m,seed) for seed in seeds for s in scenes for m in methods]
    def lane(gpu,jobs):
        results=[]
        for s,m,seed in jobs:
            snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True)
            fields=next(line.split(',') for line in snapshot.splitlines() if line.split(',')[0].strip()==gpu)
            # Fail closed instead of competing with another high-load job.
            while int(fields[-1].strip().split()[0])>50:
                print('Waiting for lower GPU load:',gpu,flush=True);time.sleep(15)
                snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True)
                fields=next(line.split(',') for line in snapshot.splitlines() if line.split(',')[0].strip()==gpu)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=fields[1].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
            out=a.root/s/m/('seed-'+str(seed));out.mkdir(parents=True,exist_ok=True)
            cmd=[PYTHON,str(Path(__file__).resolve()),'--worker','--root',str(a.root),'--input-root',str(a.input_root),
                 '--scene',s,'--method',m,'--seed',str(seed),'--limit',str(a.limit)]
            with (out/'worker.log').open('a') as log:
                try:r=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=180+40*a.limit);code=r.returncode
                except subprocess.TimeoutExpired:code=124
            row=dict(scene=s,method=m,seed=seed,gpu=gpu,returncode=code,complete=(out/'results.json').exists(),command=cmd)
            save(out/'job_status.json',row);results.append(row);print(row,flush=True)
        return results
    status=[]
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for f in as_completed([pool.submit(lane,gpu,jobs[i::len(gpus)]) for i,gpu in enumerate(gpus)]):
            status.extend(f.result());save(a.root/'status.json',status)
    if any(r['returncode'] or not r['complete'] for r in status):raise SystemExit('incomplete workers; retained all failures')


if __name__=='__main__':main()
