#!/usr/bin/env python3
"""Low-overhead completion watcher: never publish a partial full matrix."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/runs/foci-gmmap-full-v1/report')
QUEUES=[(Path('/runs/foci-gmmap-full-v1'),270),(Path('/runs/foci-new-baselines-v1'),162),(Path('/runs/foci-new-gridfix-v1'),81)]


def main():
    while True:
        counts=[len(list(root.glob('*/*/seed-*/results.json'))) for root,_ in QUEUES]
        failed=[]
        for root,_ in QUEUES:
            for path in root.glob('*/*/seed-*/job_status.json'):
                row=json.loads(path.read_text())
                if row['returncode'] or not row['complete']:failed.append(str(path))
        print(time.strftime('%Y-%m-%d %H:%M:%S'),counts,'expected',[n for _,n in QUEUES],'worker failures',failed,flush=True)
        if failed:raise RuntimeError('Incomplete workers; inspect '+repr(failed))
        if counts==[n for _,n in QUEUES]:break
        time.sleep(60)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    subprocess.run([sys.executable,str(ROOT/'scripts/report-foci-navigation-full.py'),'--out',str(OUT)],cwd=ROOT,env=env,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/render-certified-navigation-gallery.py'),
                    '--report',str(OUT),'--out',str(OUT/'visual_gallery')],cwd=ROOT,env=env,check=True)
    print('COMPLETE: validated report and all-scene visual gallery',OUT,flush=True)


if __name__=='__main__':main()
