#!/usr/bin/env python3
"""Six serial CPU runs: official 100 tasks, three repeats, matched native-free arm."""
import json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path('/runs/stonehenge-native-free-20261015/full')
ROOT.mkdir(parents=True,exist_ok=True)
python='/data/external/navigation_benchmarks/splatplan-env/bin/python'
env=dict(os.environ,PYTHONPATH='/root/gmmappro/src',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
rows=[]
for seed in (0,1,2):
    for native in ((False,True) if seed%2==0 else (True,False)):
        name=('native' if native else 'baseline')+'-seed'+str(seed);out=ROOT/name
        cmd=[python,'scripts/run-official-stonehenge-planners.py','--device','cpu','--method','splatplan',
             '--seed',str(seed),'--checkpoint','/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt',
             '--out',str(out)]
        if native:cmd+=['--native-free','/runs/stonehenge-native-free-20261015/geometry/free_geometry.npz']
        if out.exists():raise ValueError('refuse to overwrite existing run '+str(out))
        tick=time.perf_counter()
        with (ROOT/(name+'.log')).open('w') as log:
            run=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        result=out/'results.json'
        complete=result.exists() and json.loads(result.read_text()).get('complete',False)
        rows.append(dict(name=name,command=cmd,returncode=run.returncode,complete=complete,wall_s=time.perf_counter()-tick))
        (ROOT/'batch.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(name,run.returncode,complete,flush=True)
if all(r['complete'] and r['returncode']==0 for r in rows):
    subprocess.run([python,'scripts/audit-stonehenge-paper-clearance.py','--root',str(ROOT),'--device','cpu'],env=env,check=True)
else:sys.exit(1)
