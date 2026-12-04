#!/usr/bin/env python3
"""Run the existing RGB-D OVI adaptation on the common outdoor scenes."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
OVI=ROOT/'third_party/OVI-MAP'
PY='/opt/conda/envs/gmmappro/bin/python'


def plan(cfg,scene,attempt=1):
    run=Path(cfg['runs_root']);data=Path(cfg['prepared_root']);entry=cfg['scenes'][scene]
    suffix='' if attempt==1 else f'-r{attempt}'
    cache=run/'ovi-cache';masks=run/f'ovi-cropformer-{scene}';out=run/f'ovi-runtime-{scene}{suffix}'
    def cmd(script,*args):return [PY,str(ROOT/'scripts'/script),*map(str,args)]
    clean=data/scene/'seg_label_clean.json'
    return [
        ('input',cmd('prepare-tartanground-ovi-cache.py','--dataset-root',data,'--clean-labels',clean,
            '--output',cache,'--scene',scene,'--end',entry['end'],'--step',11,'--max-depth-m',100)),
        ('cropformer',cmd('generate-cropformer-masks.py','--input',cache/scene/'color/*.jpg',
            '--output',masks,'--start',0,'--end',entry['end'],'--step',11)),
        ('mapping',[PY,str(OVI/'scripts/panoptic_mapping_.py'),
            '--dataset','scannet_nyu','--task','Nyu40','--scene_num',scene,
            '--data_folder',str(cache),'--result_folder',str(out),
            '--start','0','--end',str(entry['end']),'--step','11',
            '--data_association','2','--inst_association','4','--seg_graph_confidence','3',
            '--use_temp_panoptics','--temp_panoptics_folder',str(masks),'--num_threads','10',
            '--save_temp_geometrics','--temp_geometrics_folder',str(run/f'ovi-geometry-{scene}{suffix}'),
            '--map_backend','ovi_tsdf','--entity_geometry_source','ovi_depth',
            '--depth_scale','100','--raycast_max_depth_m','100','--tsdf_max_ray_length_m','100',
            '--tsdf_voxel_size_m','0.2','--visible_area_threshold_pixels','256','--view_bbox_voxel_m','0.2',
            '--vlm_name','siglip-l-16-384','--seed','0','--deterministic']),
        ('export',cmd('export-ovi-tartanground-semantic-surface.py','--run',out,'--dataset-root',data,
            '--clean-labels',clean,'--output',run/f'ovi-surface-{scene}','--scene',scene)),
        ('evaluate',['/opt/conda/envs/ovo/bin/python',str(ROOT/'scripts/evaluate-rayfronts-surface.py'),
            '--ground-truth',str(run/f'rayfronts-{scene}'/'TartanAirDataset'/scene/'semseg_gt.pt'),
            '--prediction',str(run/f'ovi-surface-{scene}'/'ovi_adapted_semantic_surface.npz'),
            '--class-count',str(entry['expected_classes']+1),'--voxel-m','1','--knn-k','5',
            '--output',str(run/f'ovi-evaluation-{scene}')]),
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,default=ROOT/'configs/benchmark/outdoor_common_environments_v1.json')
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args();cfg=json.loads(a.suite.read_text())
    if a.attempt<1:raise ValueError('attempt must be positive')
    run=Path(cfg['runs_root']);suffix='' if a.attempt==1 else f'-r{a.attempt}'
    path=run/f'ovi-lane{suffix}.json'
    if path.exists():raise FileExistsError(path)
    m=dict(status='running',suite=record(a.suite),gpu=a.gpu,stages=[],failures=[],
        ovi_commit=subprocess.check_output(['git','-C',str(OVI),'rev-parse','HEAD'],text=True).strip(),
        integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        model_files=[record('/checkpoints/CropFormer/CropFormer_hornet_3x_03823a.pth')],
        qualification='RGB-D plus GT pose outdoor input adapter; official online instance/depth/view/SigLIP flow. JPEG95/cm depth input encoding disclosed, not paper outdoor reproduction.')
    previous=json.loads((run/'ovi-lane.json').read_text()) if a.attempt>1 else None
    if previous:m['previous_attempt']=record(run/'ovi-lane.json')
    def save():path.write_text(json.dumps(m,indent=2)+'\n')
    save()
    try:
        for scene in cfg['scenes']:
            for name,command in plan(cfg,scene,a.attempt):
                reused=next((s for s in (previous or {}).get('stages',[]) if
                    s['scene']==scene and s['name']==name and s['status']=='complete'),None)
                if name in ('input','cropformer') and reused:
                    if reused['command']!=command or reused['source']!=record(command[1]):
                        raise ValueError('refusing stale sensor/mask cache reuse')
                    stage=dict(reused,reused_from=str(run/'ovi-lane.json'))
                    m['stages'].append(stage);save();continue
                stage=dict(scene=scene,name=name,status='waiting_gpu',command=command,source=record(command[1]))
                m['stages'].append(stage);save();deadline=time.monotonic()+12*3600
                while True:
                    snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                    row=next(r for r in csv.reader(snapshot.splitlines(),skipinitialspace=True) if int(r[0])==a.gpu)
                    if int(row[3])<=40 and int(row[2])-int(row[1])>=12000:break
                    if time.monotonic()>deadline:raise RuntimeError('selected GPU remains busy')
                    time.sleep(30)
                env=os.environ.copy();paths=[str(ROOT/'src'),str(OVI),str(OVI/'scripts'),str(OVI/'mapping_ros_ws/devel/lib')]
                if name=='evaluate':paths=[str(ROOT/'src'),'/data/external/RayFronts','/data/external/RayFronts/scripts','/runs/rayfronts-py311-deps']
                env.update(PYTHONPATH=':'.join(paths),CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(a.gpu),
                    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='10')
                start=time.monotonic();log=run/f'ovi-{scene}-{name}{suffix}.log'
                stage.update(status='running',gpu_state=snapshot,pythonpath=env['PYTHONPATH']);save()
                with log.open('x') as stream:done=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=12*3600)
                stage.update(returncode=done.returncode,status='complete' if not done.returncode else 'failed',
                    wall_s=time.monotonic()-start,log=record(log));save()
                if done.returncode:
                    m['failures'].append(dict(scene=scene,stage=name,log=str(log),returncode=done.returncode));break
                if name=='mapping':
                    perf=run/f'ovi-runtime-{scene}{suffix}'/'performance.json'
                    performance=json.loads(perf.read_text())
                    if performance['attempted_frames']!=cfg['scenes'][scene]['expected_frames']:
                        raise ValueError('OVI selected frame count mismatch')
                    # Native OVI may skip frames with no entities: retain and report,
                    # never silently delete them from the evaluation trajectory.
                    stage['skipped_frames']=performance['attempted_frames']-performance['completed_frames']
                    stage['performance']=record(perf);save()
        m['status']='failed' if m['failures'] else 'complete'
    except BaseException as exc:
        m['status']='failed';m['failures'].append(dict(type=type(exc).__name__,message=str(exc)));raise
    finally:save()


if __name__=='__main__':main()
