#!/usr/bin/env python3
"""Restore the full validated 33-scene inventory plus 3 ground regressions.

Frozen old 20 tasks/seed are lifted to freely rotating single-body problems.
Normalized workspace and metric ground tasks remain separate cohorts.
This is NOT the original OMPL robot/task benchmark or fixed-yaw historical run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gmmapro.navigation.ompl_common import save,sha

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def freeze(path,value):
    if path.exists():assert read(path)==value,('frozen artifact changed',str(path))
    else:save(path,value)


def prepare(root,selection=None):
    catalog=read(ROOT/'reports/latest/navigation_complete_20261023/scene_catalog.json')
    sources=read(ROOT/'reports/latest/navigation_complete_20261023/source_configs.json')
    cfg=read(ROOT/'configs/navigation/official_so3_v1.json')
    cfg.update(schema='upstream_so3_all_scene_directional_free_v5',paired_seed_cache=True,
        tasks_source=str(root/'tasks'),scenes=[],
        scope='33 historical normalized workspace configurations + 3 metric ground semantic regressions; separate cohorts',
        free_certificate='Bezier rotating-support convex majorant; stable maximum slack; occupied-only common A*',
        free_overlap='all spans certified: hard free problem without redundant soft overlap; partial coverage: unchanged official objective and feasible set',
        common_speedups='original SO(3) lattice topology retained; vectorized identical nominal-ground support sampling; convex workspace fast path',
        initializer_accounting='paired replay includes original initializer compute time, failures shared; actual wall time also saved')
    inventory=[]
    for entry in catalog:
        scene=entry['scene'];source=Path(sources[scene]['input_root'])/scene
        old=read(source/'tasks.json')
        hashes={f:sha(source/f) for f in ['manifest.json','occupied_geometry.npz','free_geometry.npz','observed_points.npz','mesh.npz','map.gmmap','tasks.json']}
        tasks={seed:[dict(task=t['id'],start=t['start'][:3],goal=t['goal'][:3],query=t['kind'],object_id=None,
            setup_failure=None,original_task=t) for t in values] for seed,values in old['seeds'].items()}
        packet=dict(source=str(source),bounds=old['bounds'],coordinate_mode='normalized',motion_domain='workspace',
            cohort=entry['cohort'],units='normalized coordinates (longest scene extent 10), NOT meters',
            tasks_by_seed=tasks,contract=dict(source=hashes,original_tasks_sha256=sha(source/'tasks.json')))
        freeze(root/'tasks'/scene/'tasks.json',packet)
        inventory.append(dict(scene=scene,source=str(source),cohort=packet['cohort'],units=packet['units'],
            task_counts={s:len(v) for s,v in tasks.items()},source_asset_sha256=entry['native_manifest'].get('source_sha256')))
        cfg['scenes'].append(scene)
    for scene in ['Replica_office0','Replica_room0','constructed_courtyard']:
        name='ground__'+scene;path=Path('/runs/ground-semantic-final-20261026')/scene/'tasks.json'
        packet=read(path);packet.update(coordinate_mode='world',motion_domain='ground',cohort='ground_semantic_regression',units='meters')
        freeze(root/'tasks'/name/'tasks.json',packet);cfg['scenes'].append(name)
        inventory.append(dict(scene=name,source=packet['source'],cohort=packet['cohort'],units=packet['units'],
            task_counts={str(s):len(packet['tasks']) for s in cfg['seeds']},original_packet_sha256=sha(path)))
    if selection:
        requested=selection.split(',');assert set(requested)<=set(cfg['scenes'])
        cfg['scenes']=requested
    path=root/'config.json'
    if path.exists():assert read(path)==cfg,'cannot overwrite frozen run config'
    else:save(path,cfg)
    freeze(root/'inventory.json',inventory)
    return cfg,path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gpus',default='0,3');p.add_argument('--scenes');p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--cpu-workers',type=int,default=2);args=p.parse_args();args.root=args.root.resolve()
    cfg,path=prepare(args.root,args.scenes)
    spec=importlib.util.spec_from_file_location('worker',ROOT/'scripts/run-official-so3-navigation.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.CONFIG=path;frozen=dict(config=cfg,contract=mod.contract(),driver_sha256=sha(Path(__file__)))
    if (args.root/'resolved.json').exists():assert read(args.root/'resolved.json')==frozen,'code/config changed during a frozen batch'
    else:save(args.root/'resolved.json',frozen)
    if args.prepare_only:return
    jobs=[(s,m,k) for s in cfg['scenes'] for k in cfg['seeds'] for m in cfg['methods']]
    devices=args.gpus.split(',');assert 1<=len(devices)<=2
    def execute(job,gpu=None):
        scene,method,seed=job;folder=args.root/scene/method/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'results.json').exists():
            data=read(folder/'results.json')
            assert data['complete'] and data['manifest']['contract']==frozen['contract'] and data['manifest']['config']==cfg
            return dict(scene=scene,method=method,seed=seed,returncode=0,reused_completed_worker=True)
        uuid='';snapshot=None
        if gpu is not None:
            while True:
                snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                entry=next(x.split(', ') for x in snapshot.splitlines() if x.split(',')[0].strip()==gpu)
                if int(entry[4])<40 and int(entry[3])-int(entry[2])>6000:uuid=entry[1].strip();break
                print('waiting_for_idle_GPU',gpu,flush=True);time.sleep(30)
        python='/data/external/navigation_benchmarks/'+('foci-env' if gpu is not None else 'splatplan-env')+'/bin/python'
        command=[python,str(ROOT/'scripts/run-official-so3-navigation.py'),'--config',str(path),'--root',str(args.root),
                 '--scene',scene,'--method',method,'--seed',str(seed),'--limit','20','--device','cuda:0' if gpu is not None else 'cpu']
        save(folder/'launch.json',dict(command=command,gpu_uuid=uuid,gpu_snapshot=snapshot))
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                 MKL_NUM_THREADS='2',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid)
        with (folder/'worker.log').open('a') as log:
            process=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        status=dict(scene=scene,method=method,seed=seed,returncode=process.returncode)
        save(folder/'exit.json',status);print(status,flush=True);return status
    gpu_jobs=[j for j in jobs if j[1].startswith('foci')]
    def gpu_lane(index):return [execute(j,devices[index]) for j in gpu_jobs[index::len(devices)]]
    statuses=[]
    with ThreadPoolExecutor(max_workers=args.cpu_workers+len(devices)) as pool:
        futures=[pool.submit(gpu_lane,i) for i in range(len(devices))]
        futures += [pool.submit(execute,j) for j in jobs if not j[1].startswith('foci')]
        for future in as_completed(futures):
            value=future.result();statuses.extend(value if isinstance(value,list) else [value]);save(args.root/'batch_status.json',statuses)
    save(args.root/'complete.json',dict(expected_workers=len(jobs),completed_workers=len(statuses),failed_workers=[x for x in statuses if x['returncode']]))
    assert len(statuses)==len(jobs) and not any(x['returncode'] for x in statuses)


if __name__=='__main__':main()
