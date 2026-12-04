#!/usr/bin/env python3
"""Extra TartanGround scenes, one low-load GPU queue, no threshold search."""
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
RUNS=Path('/runs/outdoor-unified-20260915')
PY='/opt/conda/envs/gmmappro/bin/python'
OVO='/opt/conda/envs/ovo/bin/python'


def scene_plan(scene,end,gpu,attempt=1):
    def cmd(python,script,*args):return [python,str(ROOT/'scripts'/script),*map(str,args)]
    proposals=RUNS/(f'proposals-{scene}'+('-r3' if attempt==3 else ''))
    common=['--scene',scene,'--gpu',gpu,'--proposals',proposals]
    return [
        ('rayfronts',cmd(OVO,'run-rayfronts-official-semseg.py',
            '--config-dir','/data/external/RayFronts/experiments/semseg_configs',
            '--config-name','tartanair_naradio','~vis',
            '--prediction-output',RUNS/f'rayfronts-{scene}'/'raw_prediction.pt',
            'dataset.path=/data/datasets/tartanground',f'dataset.scene_name={scene}',
            'dataset.data_partition=Data_omni','dataset.sequence=P0000','dataset.frame_skip=10',
            'dataset.depth_cutoff=100',f'eval_out={RUNS}/rayfronts-{scene}','seed=17')),
        ('proposals',cmd(PY,'generate-outdoor-fastsam-proposals.py','--dataset','tartanground',
            '--scene',scene,'--start',0,'--end',end,'--step',11,'--gpu',gpu,'--output',proposals,
            *(['--reuse-cache',RUNS/f'proposals-{scene}'] if attempt==3 else []))),
        ('smoke',cmd(PY,'run-tartanground-unified-extra.py',*common,'--output',RUNS/f'smoke-{scene}','--smoke-frames',2)),
        ('u1_full',cmd(PY,'run-tartanground-unified-extra.py',*common,'--output',RUNS/f'full-{scene}')),
    ]


def stage_environment(name,gpu):
    env=os.environ.copy()
    paths=[str(ROOT/'src')]
    if name=='rayfronts':
        paths+=['/data/external/RayFronts','/data/external/RayFronts/scripts','/runs/rayfronts-py311-deps']
    elif name=='proposals':
        paths+=['/data/python-deps/fastsam']
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=':'.join(paths),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TORCH_HOME='/checkpoints/torch-hub',HF_HOME='/checkpoints/huggingface',
        TORCHINDUCTOR_CACHE_DIR=str(RUNS/'inductor'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    return env


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--attempt',type=int,choices=(1,2,3),default=1)
    p.add_argument('--wait-lane',type=Path);a=p.parse_args()
    suffix='' if a.attempt==1 else f'-r{a.attempt}'
    path=RUNS/f'tartan-extra-lane{suffix}.json'
    if path.exists():raise FileExistsError(path)
    previous=None
    previous_path=RUNS/('tartan-extra-lane.json' if a.attempt==2 else 'tartan-extra-lane-r2.json')
    if a.attempt>1:
        previous=json.loads(previous_path.read_text())
        if previous['status'] not in ('complete','failed'):raise RuntimeError('previous lane still active')
    cfgpath=ROOT/'configs/benchmark/tartanground_unified_u1_three_v1.json';cfg=json.loads(cfgpath.read_text())
    m=dict(status='running',gpu=a.gpu,candidate='U1',suite=record(cfgpath),stages=[],failures=[],
        shared_gpu_policy='Use selected GPU only when utilization <=40% and at least 12GiB free; do not preempt others',
        rayfronts_commit=subprocess.check_output(['git','-C','/data/external/RayFronts','rev-parse','HEAD'],text=True).strip())
    def save():path.write_text(json.dumps(m,indent=2)+'\n')
    if previous:m['previous_attempt']=record(previous_path)
    save()
    try:
        if a.wait_lane:
            deadline=time.monotonic()+12*3600
            while json.loads(a.wait_lane.read_text())['status'] not in ('complete','failed'):
                if time.monotonic()>deadline:raise RuntimeError('previous GPU lane wait timeout')
                time.sleep(30)
        for scene in (('AbandonedCable',) if a.attempt==3 else ('ConstructionSite','AbandonedCable')):
            for name,command in scene_plan(scene,cfg['scenes'][scene]['end'],a.gpu,a.attempt):
                completed=next((s for s in (previous or {}).get('stages',[]) if
                    s['scene']==scene and s['name']==name and s['status']=='complete'),None)
                if completed:
                    if completed['command']!=command or completed['source']!=record(command[1]):
                        raise ValueError('cannot reuse changed completed stage')
                    m['stages'].append(dict(completed,reused_from=str(previous_path)));save();continue
                env=stage_environment(name,a.gpu)
                stage=dict(scene=scene,name=name,status='waiting_gpu',command=command,source=record(command[1]))
                stage['environment_pythonpath']=env['PYTHONPATH']
                m['stages'].append(stage);save();deadline=time.monotonic()+12*3600
                while True:
                    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                    row=next(r for r in csv.reader(raw.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
                    if int(row[3])<=40 and int(row[2])-int(row[1])>=12000:break
                    if time.monotonic()>deadline:raise RuntimeError('selected GPU remains busy; no preemption')
                    time.sleep(30)
                stage.update(status='running',gpu_state=raw);save();start=time.monotonic();log=RUNS/f'extra-{scene}-{name}{suffix}.log'
                with log.open('x') as stream:
                    done=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                stage.update(status='complete' if done.returncode==0 else 'failed',returncode=done.returncode,
                    wall_s=time.monotonic()-start,log=record(log));save()
                if done.returncode:
                    m['failures'].append(dict(scene=scene,stage=name,returncode=done.returncode,log=str(log)))
                    break
        m['status']='failed' if m['failures'] else 'complete'
    except BaseException as e:
        m.update(status='failed');m['failures'].append(dict(type=type(e).__name__,message=str(e)));raise
    finally:save()
    if m['failures']:raise SystemExit(1)


if __name__=='__main__':main()
