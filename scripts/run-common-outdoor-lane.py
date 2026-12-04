#!/usr/bin/env python3
"""Finite shared-protocol lane. Cheap local polling, explicit GPU, no tuning."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
PY='/opt/conda/envs/gmmappro/bin/python'
OVO='/opt/conda/envs/ovo/bin/python'


def scene_plan(cfg,suite,scene,gpu):
    run=Path(cfg['runs_root']);data=cfg['prepared_root'];e=cfg['scenes'][scene]
    def cmd(python,script,*args):return [python,str(ROOT/'scripts'/script),*map(str,args)]
    stem=run/f'findanything-{scene}'
    proposals=run/f'proposals-{scene}'
    gt=run/f'rayfronts-{scene}'/'TartanAirDataset'/scene/'semseg_gt.pt'
    return [
        ('rayfronts',cmd(OVO,'run-rayfronts-official-semseg.py',
            '--config-dir','/data/external/RayFronts/experiments/semseg_configs',
            '--config-name','tartanair_naradio','~vis',
            '--prediction-output',run/f'rayfronts-{scene}'/'raw_prediction.pt',
            f'dataset.path={data}',f'dataset.scene_name={scene}',
            'dataset.data_partition=Data_omni','dataset.sequence=P0000',
            f'dataset.frame_skip={cfg["step"]-1}',f'dataset.depth_cutoff={cfg["max_depth_m"]}',
            f'eval_out={run}/rayfronts-{scene}','seed=17')),
        ('proposals',cmd(PY,'generate-outdoor-fastsam-proposals.py','--dataset','tartanground',
            '--dataset-root',data,'--scene',scene,'--start',0,'--end',e['end'],'--step',cfg['step'],
            '--gpu',gpu,'--output',proposals)),
        ('u3',cmd(PY,'run-tartanground-unified-extra.py','--suite',suite,'--scene',scene,
            '--candidate',cfg['candidate'],'--output',run/f'full-U3-{scene}',
            '--gpu',gpu,'--proposals',proposals)),
        ('find_input',cmd(PY,'export-findanything-tartanground-input.py','--scene',scene,
            '--dataset-root',data,'--end',e['end'],'--output',str(stem)+'-input')),
        ('find_text',cmd(PY,'export-findanything-text-queries.py','--taxonomy','tartanground',
            '--scene',scene,'--dataset-root',data,'--output',str(stem)+'-text.npz')),
        ('find_native',cmd(PY,'run-findanything-gt-smoke.py','--input',str(stem)+'-input',
            '--output',str(stem)+'-runtime','--gpu',gpu,'--threads',4,'--expected-frames',e['expected_frames'],
            '--network-input','canonical-640x480','--stage-timeout-s',7200)),
        ('find_export',cmd(PY,'export-findanything-outdoor-surface.py','--source-run',str(stem)+'-runtime',
            '--output',str(stem)+'-surface','--text-queries',str(stem)+'-text.npz',
            '--scene',f'tartanground_{scene}_P0000')),
        ('find_evaluate',cmd(OVO,'evaluate-rayfronts-surface.py','--ground-truth',gt,
            '--prediction',str(stem)+'-surface/surface.npz','--xyz-key','xyz','--label-key','labels',
            '--class-count',e['expected_classes']+1,'--voxel-m',1,'--knn-k',5,'--output',str(stem)+'-evaluation')),
    ]


def environment(name,gpu,run):
    env=os.environ.copy();paths=[str(ROOT/'src')]
    if name in ('rayfronts','find_evaluate'):
        paths+=['/data/external/RayFronts','/data/external/RayFronts/scripts','/runs/rayfronts-py311-deps']
    elif name=='proposals':paths+=['/data/python-deps/fastsam']
    env.update(PYTHONPATH=':'.join(paths),CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME='/checkpoints/huggingface',
        TORCH_HOME='/checkpoints/torch-hub',TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    return env


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,default=ROOT/'configs/benchmark/outdoor_common_environments_v1.json')
    p.add_argument('--scene',required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--resume',action='store_true',help='Reuse only completed stages with matching source and command')
    a=p.parse_args();cfg=json.loads(a.suite.read_text());run=Path(cfg['runs_root']);run.mkdir(parents=True,exist_ok=True)
    path=run/f'lane-{a.scene}.json'
    old=json.loads(path.read_text()) if a.resume and path.exists() else None
    if path.exists() and not old:raise FileExistsError(path)
    if old and old['status'] not in ('failed','complete'):raise ValueError('cannot resume an active lane')
    if old and old['suite']!=record(a.suite):raise ValueError('frozen suite changed')
    attempt=1 if old is None else old['attempt']+1
    m=dict(status='running',attempt=attempt,scene=a.scene,gpu=a.gpu,suite=record(a.suite),
        metadata=record(Path(cfg['prepared_root'])/'manifest.json'),
        integration_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        rayfronts_head=subprocess.check_output(['git','-C','/data/external/RayFronts','rev-parse','HEAD'],text=True).strip(),
        stages=[],failures=[],previous_failures=(old or {}).get('failures',[]),
        scope='Full previously registered held-out trajectory; unchanged U3; not parameter selection',
        pending=['OVI adapter not yet run on new nature scenes'],
        poll_seconds=30,shared_gpu_policy='utilization <=40%, >=12GiB free at launch; no preemption')
    def save():
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(m,indent=2)+'\n');temp.replace(path)
    if old:(run/f'lane-{a.scene}-attempt{old["attempt"]}.json').write_text(json.dumps(old,indent=2)+'\n')
    save();failed=set()
    dependencies={'u3':{'rayfronts','proposals'},'find_native':{'find_input'},
                  'find_export':{'find_native','find_text'},'find_evaluate':{'rayfronts','find_export'}}
    try:
        for name,command in scene_plan(cfg,a.suite,a.scene,a.gpu):
            stage=dict(name=name,command=command,source=record(command[1]),status='waiting_gpu')
            previous=next((s for s in (old or {}).get('stages',[]) if s['name']==name and s['status']=='complete'),None)
            if previous:
                if any(stage[k]!=previous[k] for k in ('command','source')):
                    raise ValueError('completed stage changed: '+name)
                m['stages'].append(dict(previous,reused=True));save();continue
            m['stages'].append(stage)
            if dependencies.get(name,set()) & failed:
                stage.update(status='blocked',reason='failed prerequisite');failed.add(name)
                m['failures'].append(dict(stage=name,type='blocked'));save();continue
            env=environment(name,a.gpu,run);stage['pythonpath']=env['PYTHONPATH'];save()
            deadline=time.monotonic()+12*3600
            while True:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                row=next(r for r in csv.reader(raw.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
                if int(row[3])<=40 and int(row[2])-int(row[1])>=12000:break
                if time.monotonic()>deadline:raise RuntimeError('selected GPU busy; no preemption')
                time.sleep(30)
            log=run/f'{a.scene}-{name}-attempt{attempt}.log';start=time.monotonic()
            stage.update(status='running',gpu_state=raw,log_path=str(log));save()
            with log.open('x') as stream:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                stage['pid']=process.pid;save()
                try:code=process.wait(timeout=12*3600)
                except subprocess.TimeoutExpired:
                    # Terminate only the direct child we launched, not other jobs.
                    process.terminate();code=process.wait();stage['timeout']=True
            stage.update(status='complete' if code==0 else 'failed',returncode=code,
                wall_s=time.monotonic()-start,log=record(log));save()
            if code:
                failed.add(name);m['failures'].append(dict(stage=name,returncode=code,log=str(log)))
        m['status']='failed' if m['failures'] else 'complete'
    except BaseException as exc:
        m['status']='failed';m['failures'].append(dict(type=type(exc).__name__,message=str(exc)));raise
    finally:save()
    if m['failures']:raise SystemExit(1)


if __name__=='__main__':main()
