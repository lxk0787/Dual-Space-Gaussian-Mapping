#!/usr/bin/env python3
"""New same-step11 FindAnything references; queue behind U1 on one GPU."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-unified-20260915')
PY='/opt/conda/envs/gmmappro/bin/python'


def plan(scene,count,classes,gpu):
    def cmd(script,*args):return [PY,str(ROOT/'scripts'/script),*map(str,args)]
    stem=RUNS/f'findanything-{scene}'
    return [
        ('input',cmd('export-findanything-tartanground-input.py','--scene',scene,'--output',str(stem)+'-input')),
        ('text',cmd('export-findanything-text-queries.py','--taxonomy','tartanground_'+scene,'--output',str(stem)+'-text.npz')),
        ('native',cmd('run-findanything-gt-smoke.py','--input',str(stem)+'-input','--output',str(stem)+'-runtime',
            '--gpu',gpu,'--threads',4,'--expected-frames',count,'--network-input','canonical-640x480','--stage-timeout-s',7200)),
        ('export',cmd('export-findanything-outdoor-surface.py','--source-run',str(stem)+'-runtime',
            '--output',str(stem)+'-surface','--text-queries',str(stem)+'-text.npz','--scene',f'tartanground_{scene}_P0000')),
        ('evaluate',['/opt/conda/envs/ovo/bin/python',str(ROOT/'scripts/evaluate-rayfronts-surface.py'),
            '--ground-truth',str(RUNS/f'rayfronts-{scene}'/'TartanAirDataset'/scene/'semseg_gt.pt'),
            '--prediction',str(stem)+'-surface/surface.npz','--xyz-key','xyz','--label-key','labels',
            '--class-count',str(classes),'--voxel-m','1','--knn-k','5','--output',str(stem)+'-evaluation']),
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
    path=RUNS/'findanything-tartan-extra-lane.json'
    if path.exists():raise FileExistsError(path)
    m=dict(status='waiting_u1',gpu=a.gpu,stages=[],failures=[],
        condition='Official native eSAM/CLIP object mapping; provided full RGB-D + GT pose adaptation; no stereo preprocessing needed')
    def save():path.write_text(json.dumps(m,indent=2)+'\n')
    save();deadline=time.monotonic()+12*3600
    try:
        while read_status(RUNS/'tartan-extra-lane-r2.json') not in ('complete','failed'):
            if time.monotonic()>deadline:raise RuntimeError('U1 prerequisite wait timeout')
            time.sleep(30)
        m['status']='running';save()
        for scene,count,classes in [('ConstructionSite',57,43),('AbandonedCable',145,39)]:
            for name,command in plan(scene,count,classes,a.gpu):
                stage=dict(scene=scene,name=name,status='waiting_gpu',command=command,source=record(command[1]))
                m['stages'].append(stage);save()
                if name in ('native','evaluate'):
                    while True:
                        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                        row=next(r for r in csv.reader(raw.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
                        if int(row[3])<=40 and int(row[2])-int(row[1])>=12000:break
                        if time.monotonic()>deadline:raise RuntimeError('selected GPU busy; no preemption')
                        time.sleep(30)
                    stage['gpu_state']=raw
                env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    CUDA_VISIBLE_DEVICES=str(a.gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                if name=='evaluate':env['PYTHONPATH']='/data/external/RayFronts:/data/external/RayFronts/scripts'
                stage.update(status='running',environment_pythonpath=env['PYTHONPATH']);save()
                log=RUNS/f'findanything-{scene}-{name}.log';start=time.monotonic()
                with log.open('x') as stream:done=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                stage.update(status='complete' if done.returncode==0 else 'failed',returncode=done.returncode,wall_s=time.monotonic()-start,log=record(log));save()
                if done.returncode:
                    m['failures'].append(dict(scene=scene,stage=name,returncode=done.returncode,log=str(log)));break
        m['status']='failed' if m['failures'] else 'complete'
    except BaseException as e:
        m['status']='failed';m['failures'].append(dict(type=type(e).__name__,message=str(e)));raise
    finally:save()
    if m['failures']:raise SystemExit(1)


def read_status(path):return json.loads(path.read_text())['status']


if __name__=='__main__':main()
