#!/usr/bin/env python3
"""Low-polling completion gate: validate every job, report, test, then stop.

Never commits automatically or calls incomplete outputs a finished experiment.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gmmapro.navigation.ompl_common import save

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--baseline-rerun',type=Path);a=p.parse_args()
    roots=[a.root]+([a.baseline_rerun] if a.baseline_rerun else [])
    totals=[]
    for root in roots:
        cfg=json.loads((root/'config.resolved.json').read_text())
        totals.append(len(cfg['scenes'])*len(cfg['methods'])*len(cfg['seeds']))
    while True:
        groups=[]
        for root in roots:
            status_path=root/'status.json'
            groups.append(json.loads(status_path.read_text()) if status_path.exists() else [])
        if all(len(s)==n for s,n in zip(groups,totals)):break
        print('Waiting for batches:',[(len(s),n) for s,n in zip(groups,totals)],flush=True);time.sleep(60)
    status=[s for group in groups for s in group];total=sum(totals)
    suffix='-audited' if a.baseline_rerun else ''
    final=a.root/('finalization'+suffix+'.json')
    bad=[s for s in status if s['returncode'] or not s['complete']]
    if bad:
        save(final,dict(complete=False,failed_workers=bad));raise SystemExit('Incomplete workers: '+str(len(bad)))
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    report=a.root/('report'+suffix)
    command=[sys.executable,str(ROOT/'scripts/report-certified-free-comparison.py'),'--root',str(a.root),'--out',str(report)]
    if a.baseline_rerun:command+=['--baseline-rerun',str(a.baseline_rerun)]
    with (a.root/('report'+suffix+'.log')).open('w') as f:
        subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    results={}
    for name,cmd in [('pytest',[sys.executable,'-m','pytest','-q']),('ctest',['ctest','--test-dir','third_party/GMMap/build-cpu','--output-on-failure'])]:
        with (a.root/(name+'-final'+suffix+'.log')).open('w') as f:
            results[name]=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    save(final,dict(complete=not any(results.values()),workers=total,tests=results,report=str(report)))
    if any(results.values()):raise SystemExit('Tests failed')
    print('COMPLETE: validated report and tests',flush=True)


if __name__=='__main__':main()
