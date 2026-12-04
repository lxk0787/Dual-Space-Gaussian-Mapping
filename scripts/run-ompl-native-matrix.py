#!/usr/bin/env python3
"""Resumable, bounded CPU-only matrix. Reuse only complete hashed products."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SPLAT=Path('/data/external/navigation_benchmarks/splatplan-env/bin/python')
FOCI=Path('/data/external/navigation_benchmarks/foci-env/bin/python')
METHODS=['voxel_astar','splat','splat_free','foci','foci_free']


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--stages',default='prepare,evaluate')
    p.add_argument('--dense-task-contract',action='store_true');a=p.parse_args();a.root=a.root.resolve();a.root.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT/'src'))
    from gmmapro.navigation.ompl_common import save,sha
    cat=json.loads((ROOT/'reports/latest/navigation_technical_20261020/ompl_scene_catalog.json').read_text())
    scenes=[x['scene_id'] for x in cat['scenes']]
    methods=METHODS[1:] if a.dense_task_contract else METHODS
    exporter=a.root/'tools/assimp_mesh';exporter.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['g++','-O2',str(ROOT/'scripts/navigation_assimp_mesh.cpp'),'-lassimp','-o',str(exporter)],check=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTHONPATH=str(ROOT/'src'))
    status=[]
    def execute(stage,scene,method=None):
        out=a.root/('scenes' if stage=='prepare' else 'methods')/scene
        if method:out=out/method
        out.mkdir(parents=True,exist_ok=True)
        product=out/('manifest.json' if stage=='prepare' else 'results.json')
        script=ROOT/'scripts'/('prepare-ompl-native-benchmark.py' if stage=='prepare' else 'run-ompl-native-method.py')
        if product.exists():
            old=json.loads(product.read_text());manifest=old if stage=='prepare' else old['manifest']
            if manifest.get('script_sha256')!=sha(script):raise ValueError('refusing mismatched reuse: '+str(product))
            if stage=='prepare' and a.dense_task_contract:
                assert manifest['views']==192 and manifest['native_config']['width']==160
            if stage=='evaluate':assert manifest.get('task_contract',False)==a.dense_task_contract
            return dict(stage=stage,scene=scene,method=method,status='reused',source=str(product))
        if stage=='prepare':cmd=[str(SPLAT),str(script),'--root',str(a.root/'scenes'),'--scene',scene,'--exporter',str(exporter)]
        else:
            cmd=[str(FOCI if method.startswith('foci') else SPLAT),str(script),'--scene',str(a.root/'scenes'/scene),'--out',str(out),'--method',method]
        if a.dense_task_contract:
            cmd += ['--views','192','--width','160','--height','120'] if stage=='prepare' else ['--task-contract']
        start=time.time();row=dict(stage=stage,scene=scene,method=method,command=cmd)
        with (out/'worker.log').open('a') as log:
            proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:row['returncode']=proc.wait(timeout=2400 if stage=='evaluate' else 300)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                row['returncode']=124
        row.update(wall_s=time.time()-start,status='complete' if row['returncode']==0 and product.exists() else 'failed',source=str(product))
        save(out/'job_status.json',row)
        return row
    config=dict(scenes=scenes,methods=methods,episodes=20,seeds=[0,1,2],workers=a.workers,gpu='none',protocol='ompl_derived_fixed_yaw_ellipsoid_v1',dense_task_contract=a.dense_task_contract,script_sha256=sha(__file__))
    if (a.root/'matrix_config.json').exists():
        if json.loads((a.root/'matrix_config.json').read_text())!=config:raise ValueError('matrix config changed')
    else:save(a.root/'matrix_config.json',config)
    for stage in a.stages.split(','):
        jobs=[(stage,s,None) for s in scenes] if stage=='prepare' else [(stage,s,m) for s in scenes for m in methods]
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending=[pool.submit(execute,*job) for job in jobs]
            for f in as_completed(pending):
                try:row=f.result()
                except Exception as e:row=dict(stage=stage,status='driver_failure',error=repr(e))
                status.append(row);save(a.root/'matrix_status.json',status)
                print(json.dumps(row),flush=True)
    print('MATRIX_FINISHED',len(status),flush=True)


if __name__=='__main__':main()
