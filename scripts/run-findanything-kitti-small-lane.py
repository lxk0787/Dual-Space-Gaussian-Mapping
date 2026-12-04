#!/usr/bin/env python3
"""Approved existing FoundationStereo-Small; wait behind U1, never replace it."""
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-unified-20260915')
NORMAL='/opt/conda/envs/gmmappro/bin/python'
STEREO='/opt/conda/envs/ovo/bin/python'


def plan(gpu,attempt=1):
    def cmd(python,script,*args):return [python,str(ROOT/'scripts'/script),*map(str,args)]
    common=['--dataset','kitti360','--dataset-root','/data/datasets/kitti360',
        '--checkpoint','/checkpoints/FoundationStereo/11-33-40','--gpu',gpu,'--max-depth-m',80]
    smoke=RUNS/('findanything-small-stereo-smoke'+('' if attempt==1 else f'-r{attempt}'))
    return [
        ('stereo_smoke',cmd(STEREO,'build-foundation-stereo-smoke-cache.py',*common,
            '--kitti360-frame-count',2,'--output',smoke)),
        ('stereo_full',cmd(STEREO,'build-foundation-stereo-smoke-cache.py',*common,
            '--kitti360-frame-count',955,'--allow-full-sequence','--manifest-interval',20,
            '--reuse-cache',smoke,'--output',RUNS/'findanything-small-stereo-full')),
        ('input',cmd(NORMAL,'export-findanything-kitti360-input.py','--depth-cache',RUNS/'findanything-small-stereo-full',
            '--output',RUNS/'findanything-small-input')),
        ('native',cmd(NORMAL,'run-findanything-gt-smoke.py','--input',RUNS/'findanything-small-input',
            '--output',RUNS/'findanything-small-runtime','--gpu',gpu,'--threads',4,'--expected-frames',955,
            '--allow-full-sequence','--registered-scene','kitti360_0000','--network-input','canonical-640x480','--stage-timeout-s',14400)),
        ('export',cmd(NORMAL,'export-findanything-outdoor-surface.py','--source-run',RUNS/'findanything-small-runtime',
            '--output',RUNS/'findanything-small-surface','--scene','kitti360_0000',
            '--text-queries','/runs/outdoor-fullscene-baselines-20260914/findanything-text/kitti360.npz')),
        ('evaluate',cmd(NORMAL,'evaluate-kitti360-fullscene-surface.py','--surface',RUNS/'findanything-small-surface/surface.npz',
            '--source-manifest',RUNS/'findanything-small-surface/manifest.json','--output',RUNS/'findanything-small-evaluation')),
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--attempt',type=int,choices=(1,2),default=1);a=p.parse_args()
    suffix='' if a.attempt==1 else f'-r{a.attempt}'
    path=RUNS/f'findanything-small-lane{suffix}.json'
    if path.exists():raise FileExistsError(path)
    m=dict(status='waiting_prerequisites',gpu=a.gpu,stages=[],failures=[],
        model=record('/checkpoints/FoundationStereo/11-33-40/model_best_bp2.pth'),
        started_utc=datetime.now(timezone.utc).isoformat(),
        qualification='User-approved Small preprocessing plus official eSAM/CLIP/native object mapping with GT poses; not default UniMatch stereo-SLAM or confirmed paper checkpoint')
    def save():path.write_text(json.dumps(m,indent=2)+'\n')
    save();deadline=time.monotonic()+12*3600
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    try:
        while True:
            download=json.loads((RUNS/'right-download.json').read_text())
            lane=json.loads((RUNS/'unified-lane-kitti.json').read_text())
            if download['status']=='failed':raise RuntimeError('right camera download failed')
            if download['status']=='complete' and lane['status'] in ('complete','failed'):break
            if time.monotonic()>deadline:raise RuntimeError('prerequisite wait timeout, nothing cancelled')
            time.sleep(30)
        m['status']='running';save()
        for name,command in plan(a.gpu,a.attempt):
            stage=dict(name=name,status='waiting_gpu',command=command);m['stages'].append(stage);save()
            if name in ('stereo_smoke','stereo_full','native'):
                while True:
                    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                    row=next(r for r in csv.reader(raw.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
                    if int(row[3])<=25 and int(row[2])-int(row[1])>=10000:break
                    if time.monotonic()>deadline:raise RuntimeError('selected GPU remained busy')
                    time.sleep(30)
                stage['gpu_state']=raw
            stage_env=env.copy()
            if command[0]==STEREO:
                stage_env['PYTHONPATH']=f'{ROOT}/src:/data/python-deps/foundation-stereo'
            stage['environment_pythonpath']=stage_env['PYTHONPATH']
            stage['status']='running';save();start=time.monotonic();log=RUNS/f'findanything-small-{name}{suffix}.log'
            with log.open('x') as stream:
                done=subprocess.run(command,cwd=ROOT,env=stage_env,stdout=stream,stderr=subprocess.STDOUT)
            stage.update(returncode=done.returncode,wall_s=time.monotonic()-start,log=record(log),
                status='complete' if done.returncode==0 else 'failed');save()
            if done.returncode:raise RuntimeError(f'{name} failed; dependent stages not launched')
        m['status']='complete'
    except BaseException as e:
        m.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e))]);raise
    finally:save()


if __name__=='__main__':main()
