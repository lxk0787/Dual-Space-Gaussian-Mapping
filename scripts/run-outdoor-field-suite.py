#!/usr/bin/env python3
"""prepare / launch / status / resume: no per-frame model monitoring required."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gmmapro.evaluation.field_suite import prepare,run_queue,worker,retry_failed,states,environment,ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','launch','status','resume','worker'))
    p.add_argument('--root',type=Path,default=Path('/runs/outdoor-field-v1-full-20260929'))
    p.add_argument('--engineering',type=Path)
    p.add_argument('--gpus',default='');p.add_argument('--detach',action='store_true');p.add_argument('--task')
    a=p.parse_args()
    if a.action=='prepare':
        if not a.engineering:p.error('--engineering required')
        prepare(a.root,a.engineering)
    elif a.action=='status':
        from collections import Counter
        s=states(a.root)
        print(json.dumps(dict(counts=dict(Counter(t['status'] for t in s.values())),
            active=[k for k,t in s.items() if t['status']=='running'],
            failures={k:t.get('error') for k,t in s.items() if t['status']=='failed'}),indent=2))
    elif a.action=='worker':worker(a.root,a.task)
    else:
        if a.action=='resume':retry_failed(a.root)
        if a.detach:
            log=a.root/'orchestrator.log'
            with log.open('a') as f:
                proc=subprocess.Popen([sys.executable,__file__,'launch','--root',str(a.root),'--gpus',a.gpus],
                    cwd=ROOT,env=environment(),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            print(json.dumps(dict(pid=proc.pid,log=str(log))))
        else:run_queue(a.root,[int(x) for x in a.gpus.split(',') if x])


if __name__=='__main__':main()
