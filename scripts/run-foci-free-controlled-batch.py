#!/usr/bin/env python3
"""Serial resumable paired runs, explicit GPU selection, immutable raw outputs."""
import os,json,subprocess,time
from pathlib import Path

ROOT=Path('/runs/foci-free-controlled-20261016')
PY='/data/external/navigation_benchmarks/foci-env/bin/python'
ENV=dict(os.environ,PYTHONPATH='src',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')


def main():
    global ROOT
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT)
    args=p.parse_args();ROOT=args.root
    ROOT.mkdir(parents=True,exist_ok=True)
    for seed in range(3):
        for method in ('baseline','native'):
            out=ROOT/method/f'seed-{seed}'
            if (out/'complete.json').exists():continue
            if out.exists():raise RuntimeError(f'incomplete run must be audited, not overwritten: {out}')
            deadline=time.monotonic()+1800
            while True:
                snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                available=[list(map(int,line.split(','))) for line in snapshot.splitlines()]
                available=[x for x in available if x[1]>6000 and x[2]<30]
                if available:gpu=str(sorted(available,key=lambda x:(x[2],-x[1]))[0][0]);break
                if time.monotonic()>deadline:raise RuntimeError('no low-load GPU within 30 minutes')
                time.sleep(30)
            cmd=[PY,'scripts/run-foci-mumps-adapted.py','--gpu',gpu,'--runs-root',str(out),'--seed',str(seed)]
            if method=='native':cmd+=['--native-free','/runs/foci-free-controlled-20261016/geometry/free_geometry.npz']
            log=ROOT/f'{method}-{seed}.log'
            with log.open('x') as f:
                result=subprocess.run(cmd,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
            (ROOT/f'{method}-{seed}-process.json').write_text(json.dumps(dict(command=cmd,returncode=result.returncode,gpu_snapshot=snapshot),indent=2))
            if result.returncode:raise RuntimeError(f'run failed; retained {log}')
    for method in ('baseline','native'):
        out=ROOT/method
        if (out/'clearance.json').exists():continue
        with (ROOT/f'{method}-clearance.log').open('x') as f:
            subprocess.run([PY,'scripts/audit-foci-adapted-clearance.py','--gpu','cpu','--runs-root',str(out)],env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=1800,check=True)


if __name__=='__main__':main()
