#!/usr/bin/env python3
"""Low-polling CPU queue with durable status for every registered scene."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--lane',required=True)
    a=p.parse_args();a.output_root.mkdir(parents=True,exist_ok=True)
    path=a.output_root/('lane-'+a.lane+'.json')
    if path.exists():raise FileExistsError(path)
    state=dict(status='running',jobs=[],failures=[],gpu_used=False)
    def publish():path.write_text(json.dumps(state,indent=2)+'\n')
    publish()
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    for candidate in ('U11','U12'):
        for scene in a.scenes.split(','):
            output=a.output_root/(candidate+'-'+scene)
            command=[sys.executable,str(Path(__file__).with_name('run-outdoor-identity-partition-replay.py')),
                '--candidate',candidate,'--scene',scene,'--output',str(output)]
            job=dict(candidate=candidate,scene=scene,status='running',command=command,output=str(output))
            state['jobs'].append(job);publish();start=time.monotonic()
            with (a.output_root/(candidate+'-'+scene+'.log')).open('w') as log:
                completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            job.update(status='complete' if completed.returncode==0 else 'failed',returncode=completed.returncode,wall_s=time.monotonic()-start)
            if completed.returncode:state['failures'].append(dict(candidate=candidate,scene=scene,returncode=completed.returncode))
            publish()
    state['status']='complete' if not state['failures'] else 'completed_with_failures';publish()


if __name__=='__main__':main()
