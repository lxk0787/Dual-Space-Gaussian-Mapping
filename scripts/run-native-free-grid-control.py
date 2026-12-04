#!/usr/bin/env python3
"""Wait for matched primary runs, then add common-grid-free control serially."""
import json,os,subprocess,time
from pathlib import Path

root=Path('/runs/stonehenge-native-free-20261015/full')
python='/data/external/navigation_benchmarks/splatplan-env/bin/python'
env=dict(os.environ,PYTHONPATH='/root/gmmappro/src',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
deadline=time.monotonic()+3600
while not (root/'clearance_complete.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('primary batch did not finish')
    time.sleep(15)
for seed in (0,1,2):
    out=root/('grid-seed'+str(seed))
    if out.exists():raise ValueError('refuse overwrite '+str(out))
    cmd=[python,'scripts/run-official-stonehenge-planners.py','--device','cpu','--method','splatplan','--seed',str(seed),
         '--checkpoint','/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt','--free-seed','--out',str(out)]
    with (root/('grid-seed'+str(seed)+'.log')).open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert json.loads((out/'results.json').read_text())['complete']
    print('grid seed',seed,'complete',flush=True)
subprocess.run([python,'scripts/audit-stonehenge-paper-clearance.py','--root',str(root),'--device','cpu'],env=env,check=True)
subprocess.run([python,'scripts/report-native-free-paper.py'],env=env,check=True)
