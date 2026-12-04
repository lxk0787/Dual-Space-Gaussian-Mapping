#!/usr/bin/env python3
"""Low-intervention single-GPU paper experiment queue; persists every exit."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/runs/stonehenge-official-20261013/full');OUT.mkdir(parents=True,exist_ok=True)
PYTHON='/data/external/navigation_benchmarks/splatplan-env/bin/python'
checkpoint='/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt'
records=[]
for seed in (0,1,2):
    for method,free in [('splatplan',False),('sfc-1',False),('sfc-2',False),('splatplan',True)]:
        label=method+('-free-seed' if free else '')
        directory=OUT/('%s-s%d'%(label,seed));directory.mkdir(exist_ok=True)
        result=directory/'results.json'
        if result.exists() and json.loads(result.read_text()).get('full_official_task_count') and json.loads(result.read_text()).get('complete'):
            records.append(dict(method=label,seed=seed,status='reused_complete',result=str(result)));continue
        command=[PYTHON,str(ROOT/'scripts/run-official-stonehenge-planners.py'),'--checkpoint',checkpoint,
            '--out',str(directory),'--seed',str(seed),'--method',method]
        if free:command+=['--free-seed']
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='3',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        info=next(x for x in gpu.splitlines() if x.split(',')[0].strip()=='3');v=[int(s.strip()) for s in info.split(',')]
        # Do not compete with a newly busy external job; retain queue state.
        while v[3]>40 or v[2]-v[1]<12000:
            (OUT/'waiting.json').write_text(json.dumps(dict(gpu=info,next=label,seed=seed)))
            time.sleep(30)
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            info=next(x for x in gpu.splitlines() if x.split(',')[0].strip()=='3');v=[int(s.strip()) for s in info.split(',')]
        tick=time.perf_counter()
        with (directory/'run.log').open('w') as log:
            try:code=subprocess.run(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
            except subprocess.TimeoutExpired:code='timeout_900s'
        records.append(dict(method=label,seed=seed,exit=code,elapsed_s=time.perf_counter()-tick,command=command,gpu_before=gpu,result=str(result)))
        (OUT/'queue.json').write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(records[-1]),flush=True)
(OUT/'queue_complete.json').write_text(json.dumps(records,indent=2)+'\n')
