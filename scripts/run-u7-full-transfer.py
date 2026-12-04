#!/usr/bin/env python3
"""Finite low-cost controller for the frozen U7 full KITTI identity checks."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-common-environments-v1')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('kitti360','semantickitti','tartanground'),required=True)
    p.add_argument('--scene',choices=('Gascola','SeasonalForestAutumn'))
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--wait-for',type=Path)
    p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args();suffix='' if a.attempt==1 else f'-r{a.attempt}'
    if a.attempt<1:raise ValueError('attempt must be positive')
    if (a.dataset=='tartanground') != bool(a.scene):raise ValueError('only TartanGround requires scene')
    key=a.scene or a.dataset
    path=RUNS/f'U7-{key}-controller{suffix}.json'
    if path.exists():raise FileExistsError(path)
    baseline=(RUNS/f'full-U3-{a.scene}/unified_status.json' if a.scene else Path('/runs/outdoor-unified-20260915')/f'full-{a.dataset}/unified_status.json')
    source=json.loads(baseline.read_text())
    if source['status']!='complete':raise ValueError('historical complete proposal provenance required')
    proposals=str(Path(source['proposal_manifest']['path']).parent)
    command=[sys.executable,str(ROOT/'scripts/run-outdoor-unified-candidate.py'),
        '--dataset',a.dataset,'--candidate','U7','--gpu',str(a.gpu),'--proposals',proposals,
        '--output',str(RUNS/f'full-U7-{a.dataset}')]
    if a.scene:
        command=[sys.executable,str(ROOT/'scripts/run-tartanground-unified-extra.py'),
            '--suite',str(ROOT/'configs/benchmark/outdoor_common_environments_v1.json'),
            '--scene',a.scene,'--candidate','U7','--gpu',str(a.gpu),'--proposals',proposals,
            '--output',str(RUNS/f'full-U7-{a.scene}')]
    if not (Path(proposals)/'manifest.json').exists():raise FileNotFoundError(proposals)
    m=dict(status='waiting',command=command,gpu=a.gpu,started_unix=time.time(),
        wait_for=str(a.wait_for) if a.wait_for else None,failures=[],
        acceptance='Identical semantic scores/surface, KITTI AP50/AP25 no decrease vs U3-equivalent U1, SK matched instance mIoU/F1@25/F1@50 no decrease vs U3. No promotion on Downtown alone; no per-scene threshold changes.',
        proposal_provenance=record(baseline),attempt=a.attempt,
        candidate=record(ROOT/'configs/benchmark/outdoor_unified_u7_geometry_identity_v1.json'))
    def save():path.write_text(json.dumps(m,indent=2)+'\n')
    save();deadline=time.monotonic()+4*3600
    try:
        while a.wait_for:
            state=json.loads(a.wait_for.read_text())['status'] if a.wait_for.exists() else 'missing'
            if state=='complete':break
            if state=='failed':raise RuntimeError('required baseline failed; refusing dependent launch')
            if time.monotonic()>deadline:raise TimeoutError('baseline did not finish')
            time.sleep(30)
        while True:
            snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            row=next(r for r in csv.reader(snapshot.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
            if int(row[1])>=12000 and int(row[2])<=40:break
            if time.monotonic()>deadline:raise TimeoutError('selected GPU remained busy')
            time.sleep(30)
        env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
        m.update(status='running',gpu_snapshot=snapshot,started_mapping_unix=time.time());save()
        log=RUNS/f'U7-{key}{suffix}.log'
        with log.open('x') as stream:
            done=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=4*3600)
        m.update(returncode=done.returncode,log=record(log),wall_s=time.time()-m['started_mapping_unix'])
        if done.returncode:raise RuntimeError('full transfer failed; see preserved log')
        m['status']='complete'
    except BaseException as exc:
        m.update(status='failed');m['failures'].append(dict(type=type(exc).__name__,message=str(exc)));raise
    finally:save()


if __name__=='__main__':main()
