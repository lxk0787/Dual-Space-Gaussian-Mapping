#!/usr/bin/env python3
"""One-shot cheap resumable queue: 3 CPU workers and ONE explicitly idle GPU.

Never hides worker failures. Frozen tasks, source hashes and config per batch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/ground-semantic-final-20261026'))
    p.add_argument('--gpu',default='7');a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/navigation/ground_semantic_v1.json').read_text())
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONUNBUFFERED='1')
    script=ROOT/'scripts/run-ground-semantic-navigation.py'
    from gmmapro.navigation.ompl_common import save,sha
    import importlib.util
    spec=importlib.util.spec_from_file_location('ground_runner',script);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    frozen=dict(config=cfg,config_sha256=sha(ROOT/'configs/navigation/ground_semantic_v1.json'),code=mod.code_hashes())
    if (a.root/'config.resolved.json').exists():assert json.loads((a.root/'config.resolved.json').read_text())==frozen
    else:save(a.root/'config.resolved.json',frozen)
    for scene in cfg['scenes']:
        subprocess.run([sys.executable,str(script),'--root',str(a.root),'--prepare','--scene',scene],cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=''),check=True)
    jobs=[(s,m,seed) for seed in cfg['seeds'] for s in cfg['scenes'] for m in cfg['methods']]
    status=[]
    def execute(job,gpu=False):
        s,m,seed=job;out=a.root/s/m/('seed-'+str(seed));out.mkdir(parents=True,exist_ok=True)
        visible='';snapshot=None
        if gpu:
            for attempt in range(20):
                snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                entry=next(x.split(', ') for x in snapshot.splitlines() if x.split(',')[0].strip()==a.gpu)
                if float(entry[4])<35 and float(entry[3])-float(entry[2])>6000:
                    visible=entry[1].strip();break
                time.sleep(30)
            if not visible:return dict(scene=s,method=m,seed=seed,returncode=None,error='selected GPU not idle; job not run')
        python='/data/external/navigation_benchmarks/'+('foci-env' if gpu else 'splatplan-env')+'/bin/python'
        save(out/'launch.json',dict(gpu_uuid=visible,gpu_snapshot=snapshot,command=[python,str(script)],batch_code=frozen['code']))
        with (out/'worker.log').open('a') as log:
            proc=subprocess.run([python,str(script),'--root',str(a.root),'--scene',s,'--method',m,'--seed',str(seed)],cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=visible),stdout=log,stderr=subprocess.STDOUT)
        row=dict(scene=s,method=m,seed=seed,returncode=proc.returncode)
        print(row,flush=True);return row
    def gpu_lane():return [execute(j,True) for j in jobs if j[1].startswith('foci')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(gpu_lane)]+[pool.submit(execute,j) for j in jobs if not j[1].startswith('foci')]
        for f in as_completed(futures):
            item=f.result();status.extend(item if isinstance(item,list) else [item]);save(a.root/'batch_status.json',status)
    assert len(status)==len(jobs) and all(x['returncode']==0 for x in status), 'Missing/failed jobs retained in batch_status.json'
    print('COMPLETE',len(status),'workers',flush=True)


if __name__=='__main__':main()
