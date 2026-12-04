#!/usr/bin/env python3
"""Frozen U1 jobs with 30-second GPU checks, no per-frame LLM monitoring."""
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-unified-20260915')
PROPOSALS={
    'kitti360':RUNS/'proposals-kitti360-r2',
    'tartanground':RUNS/'proposals-tartanground',
    'semantickitti':Path('/runs/deadline-20260912-outdoor-dev/fastsam-s-full/seq08'),
}


def smoke_contracts():
    contracts=[]
    for dataset in PROPOSALS:
        m=json.loads((RUNS/f'smoke-{dataset}'/'unified_status.json').read_text())
        if m['status']!='smoke_complete' or m['failures']:
            raise ValueError('all three engineering checks required before full runs')
        contracts.append(m['contract'])
    for key in ('candidate','base_resolved_sha','policy_sha'):
        if len({c[key] for c in contracts})!=1:raise ValueError(f'mixed candidates: {key}')
    return contracts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lane',choices=('kitti','other'),required=True)
    p.add_argument('--gpu',type=int,required=True)
    a=p.parse_args()
    path=RUNS/f'unified-lane-{a.lane}.json'
    if path.exists():raise FileExistsError(path)
    contracts=smoke_contracts()
    sources=[record(ROOT/f) for f in (
        'scripts/run-outdoor-unified-candidate.py','scripts/run-semantickitti-outdoor-benchmark.py',
        'src/gmmapro/outdoor/unified_candidate.py','configs/benchmark/outdoor_unified_u1_v1.json')]
    m=dict(status='running',gpu=a.gpu,candidate='U1',contracts=contracts,
        sources=sources,stages=[],failures=[],started_utc=datetime.now(timezone.utc).isoformat())
    def save():path.write_text(json.dumps(m,indent=2)+'\n')
    save()
    env=os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    try:
        for dataset in (['kitti360'] if a.lane=='kitti' else ['tartanground','semantickitti']):
            if any(record(r['path'])['sha256']!=r['sha256'] for r in sources):
                raise RuntimeError('frozen source changed between scenes')
            stage=dict(dataset=dataset,status='waiting_gpu',wait_started=time.time())
            m['stages'].append(stage);save()
            deadline=time.monotonic()+3600
            while True:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                row=next(r for r in csv.reader(raw.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
                if int(row[4])<=25 and int(row[3])-int(row[2])>=10000:break
                if time.monotonic()>deadline:raise RuntimeError('selected GPU remained busy; no job preempted')
                time.sleep(30)
            command=[sys.executable,str(ROOT/'scripts/run-outdoor-unified-candidate.py'),
                '--dataset',dataset,'--gpu',str(a.gpu),'--proposals',str(PROPOSALS[dataset]),
                '--output',str(RUNS/f'full-{dataset}')]
            log=RUNS/f'full-{dataset}.log'
            stage.update(status='running',command=command,gpu_state=raw);save()
            start=time.monotonic()
            with log.open('x') as stream:
                done=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            stage.update(status='complete' if done.returncode==0 else 'failed',returncode=done.returncode,
                         wall_s=time.monotonic()-start,log=record(log))
            if done.returncode:m['failures'].append(dict(dataset=dataset,returncode=done.returncode,log=str(log)))
            save()
        m['status']='failed' if m['failures'] else 'complete'
    except BaseException as e:
        m['status']='failed';m['failures'].append(dict(type=type(e).__name__,message=str(e)));raise
    finally:save()
    if m['failures']:raise SystemExit(1)


if __name__=='__main__':main()
