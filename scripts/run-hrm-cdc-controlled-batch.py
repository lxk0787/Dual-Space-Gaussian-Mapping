#!/usr/bin/env python3
"""Run bounded CPU tasks serially; preserve every failure, resume completed tasks."""
import os,subprocess,json
from pathlib import Path
ROOT=Path('/runs/hrm-cdc-free-controlled-20261016')
PY='/data/external/navigation_benchmarks/foci-env/bin/python'


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--methods',default='hrm,cdc');p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--repair-hrm-refinement',action='store_true');args=p.parse_args()
    env=dict(os.environ,PYTHONPATH='src',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg')
    for seed in range(3):
        for task in range(6):
            for method in args.methods.split(','):
                for free in (False,True):
                    out=args.root/(method+('-free' if free else '-base'))/f'seed-{seed}'/f'task-{task}'
                    if (out/'result.json').exists():continue
                    out.mkdir(parents=True,exist_ok=True)
                    cmd=[PY,'scripts/run-hrm-cdc-controlled.py','--method',method,'--seed',str(seed),'--task',str(task)]+(['--free'] if free else [])
                    cmd+=['--root',str(args.root)]
                    if args.repair_hrm_refinement:cmd+=['--repair-hrm-refinement']
                    with (out/'process.log').open('w') as f:
                        try:
                            r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=300)
                            failure=f'process exit {r.returncode}'
                        except subprocess.TimeoutExpired:failure='process timeout 300s'
                    if not (out/'result.json').exists():(out/'result.json').write_text(json.dumps(dict(solver_success=False,goal_success=False,error=failure)))
                    print(method,free,seed,task,'complete',flush=True)


if __name__=='__main__':main()
