#!/usr/bin/env python3
"""Cheap finite completion watcher; validate reports, never launch GPU jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-unified-20260915')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--timeout-hours',type=float,default=4)
    p.add_argument('--common-environments',action='store_true',help='Watch the registered U3/common-scene completion instead of historical U1 lanes')
    p.add_argument('--u7-transfer',action='store_true')
    a=p.parse_args()
    if not 0<a.timeout_hours<=12:raise ValueError('finite timeout required')
    if a.common_environments and a.u7_transfer:raise ValueError('select one watcher scope')
    runs=Path('/runs/outdoor-common-environments-v1') if a.common_environments or a.u7_transfer else RUNS
    path=runs/('completion-u7-report-watcher.json' if a.u7_transfer else 'completion-report-watcher.json')
    if path.exists():raise FileExistsError(path)
    info=dict(status='waiting',started_unix=time.time(),poll_seconds=60,stages=[],failures=[])
    def save():path.write_text(json.dumps(info,indent=2)+'\n')
    save();deadline=time.monotonic()+a.timeout_hours*3600
    try:
        while True:
            paths=([runs/'full-U3-semantickitti/unified_status.json',runs/'ovi-lane-r2.json'] if a.common_environments
                   else [RUNS/'unified-lane-other.json',RUNS/'tartan-extra-lane-r3.json',RUNS/'findanything-small-lane-r2.json'])
            if a.u7_transfer:
                paths=[max(runs.glob(f'U7-{key}-controller*.json'),key=lambda p:p.stat().st_mtime)
                       for key in ('kitti360','semantickitti','Gascola','SeasonalForestAutumn')]
            states=[json.loads(x.read_text())['status'] for x in paths]
            info['lane_states']=dict(zip([x.name for x in paths],states));save()
            if all(s in ('complete','failed') for s in states):break
            if time.monotonic()>deadline:
                info['status']='timeout_no_jobs_cancelled';return
            time.sleep(60)
        env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
        scripts=(('audit-u1-u3-cityscapes-equivalence.py','audit-common-outdoor-development.py','report-common-outdoor-results.py') if a.common_environments
                 else ('report-outdoor-unified-candidate.py','report-unified-tartan-three.py','report-unified-outdoor-overview.py'))
        if a.u7_transfer:scripts=('report-u7-full-transfer.py','report-common-outdoor-results.py')
        for script in scripts:
            log=runs/(script+('.u7-completion.log' if a.u7_transfer else '.completion.log'))
            with log.open('x') as stream:
                done=subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            info['stages'].append(dict(script=script,returncode=done.returncode,log=str(log)));save()
            if done.returncode:raise RuntimeError('report validation failed: '+script)
        info['status']='reports_refreshed'
    except Exception as e:
        info.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e))]);raise
    finally:save()


if __name__=='__main__':main()
