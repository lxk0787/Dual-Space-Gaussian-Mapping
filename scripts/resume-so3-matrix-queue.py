#!/usr/bin/env python3
"""CPU-dominant bounded queue for an already frozen SO(3) matrix.

Does not alter config, contract, tasks, time budgets, solver or input hashes.
Each worker has a file lease; completed workers are checked and reused.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gmmapro.navigation.ompl_common import save,sha

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu',default='0');parser.add_argument('--foci-workers',type=int,default=4)
    parser.add_argument('--cpu-workers',type=int,default=6);parser.add_argument('--wait-pids',type=int,nargs='*',default=[])
    parser.add_argument('--only-scenes',help='stage a subset without changing the frozen experiment config')
    args=parser.parse_args();root=args.root.resolve();cfg=read(root/'config.json');frozen=read(root/'resolved.json')
    spec=importlib.util.spec_from_file_location('worker',ROOT/'scripts/run-official-so3-navigation.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.CONFIG=root/'config.json'
    assert mod.contract()==frozen['contract'],'cannot run with changed planner code'
    # Only wait for explicitly supplied earlier worker PIDs; never kill others.
    pending=list(args.wait_pids)
    while pending:
        active=[]
        for pid in pending:
            try:
                os.kill(pid,0)
                # Container PID 1 may not reap orphaned completed workers.
                if Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z':active.append(pid)
            except (ProcessLookupError,FileNotFoundError):pass
        pending=active
        if pending:print('waiting_for_prior_workers',pending,flush=True);time.sleep(15)
    snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    entry=next(line.split(', ') for line in snapshot.splitlines() if line.split(',')[0].strip()==args.gpu)
    uuid=entry[1].strip()
    record=dict(script_sha256=sha(Path(__file__)),gpu_uuid=uuid,gpu_snapshot=snapshot,
        foci_workers=args.foci_workers,cpu_workers=args.cpu_workers,prior_worker_pids=args.wait_pids,
        job_order='method / seed / scene; diversify independent initializers before replay',
        note='CPU-dominant CasADi + sparse Warp kernels; all workers on one explicitly selected GPU; same frozen experiment')
    if (root/'queue_scheduler.json').exists():
        old=read(root/'queue_scheduler.json');save(root/'scheduler_history'/(old['script_sha256']+'.json'),old)
    save(root/'queue_scheduler.json',record)
    jobs=[(s,m,k) for m in cfg['methods'] for k in cfg['seeds'] for s in cfg['scenes']]
    if args.only_scenes:
        chosen=set(args.only_scenes.split(','));assert chosen<=set(cfg['scenes'])
        jobs=[j for j in jobs if j[0] in chosen]
    def execute(job):
        scene,method,seed=job;folder=root/scene/method/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.lease').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if (folder/'results.json').exists():
                data=read(folder/'results.json');assert data['complete'] and data['manifest']['contract']==frozen['contract'] and data['manifest']['config']==cfg
                return dict(scene=scene,method=method,seed=seed,returncode=0,reused=True)
            gpu=method.startswith('foci')
            if gpu:
                while True:
                    snap=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                    current=next(line.split(', ') for line in snap.splitlines() if line.split(',')[0].strip()==uuid)
                    if int(current[3])<40 and int(current[2])-int(current[1])>6000:break
                    time.sleep(30)
            else:snap=None
            python='/data/external/navigation_benchmarks/'+('foci-env' if gpu else 'splatplan-env')+'/bin/python'
            command=[python,str(ROOT/'scripts/run-official-so3-navigation.py'),'--config',str(root/'config.json'),'--root',str(root),
                     '--scene',scene,'--method',method,'--seed',str(seed),'--limit','20','--device','cuda:0' if gpu else 'cpu']
            save(folder/'launch.json',dict(command=command,gpu_uuid=uuid if gpu else '',gpu_snapshot=snap,scheduler_sha256=sha(Path(__file__))))
            env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                     CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid if gpu else '')
            with (folder/'worker.log').open('a') as log:r=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            status=dict(scene=scene,method=method,seed=seed,returncode=r.returncode);save(folder/'exit.json',status);return status
    statuses=[]
    with ThreadPoolExecutor(max_workers=args.foci_workers) as gp,ThreadPoolExecutor(max_workers=args.cpu_workers) as cp:
        fs=[(gp if j[1].startswith('foci') else cp).submit(execute,j) for j in jobs]
        for future in as_completed(fs):
            status=future.result();statuses.append(status);save(root/('partial_batch_status.json' if args.only_scenes else 'batch_status.json'),statuses)
            print(len(statuses),'/',len(jobs),status,flush=True)
    complete=dict(expected_workers=len(jobs),completed_workers=len(statuses),failed_workers=[x for x in statuses if x['returncode']])
    complete['scope']='staged_subset' if args.only_scenes else 'full_frozen_matrix'
    save(root/('partial_complete.json' if args.only_scenes else 'complete.json'),complete);assert not complete['failed_workers'];print('COMPLETE',flush=True)


if __name__=='__main__':main()
