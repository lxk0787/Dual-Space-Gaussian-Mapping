#!/usr/bin/env python3
"""Official FOCI demo geometry/tasks with ONE explicit MA27->MUMPS adaptation.

Original source files remain untouched. This is NOT official MA27 timing.
Original soft goal/start tolerance and ubg[-1] assignment remain unchanged.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--native-free',type=Path);args=p.parse_args()
    status=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    line=next(x for x in status.splitlines() if x.split(',')[0].strip()==args.gpu)
    if int(line.split(',')[-1].strip().split()[0])>40:raise RuntimeError('selected GPU busy; no job launched')
    uuid=line.split(',')[1].strip()
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    root=Path('/data/external/navigation_references/foci');sys.path.insert(0,str(root))
    from gmmapro.navigation.foci_solver_adapter import load_mumps_modules
    adapted_modules=load_mumps_modules(root)
    from foci.utils.ply import extract_splat_data
    from foci.planners.planner import Planner
    from foci.splines.bsplines import spline_eval
    np.random.seed(args.seed);args.runs_root.mkdir(parents=True,exist_ok=True)
    ply=Path('/data/external/navigation_benchmarks/stonehenge/foci_official.ply')
    files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob('*.py')}
    manifest=dict(upstream_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        files=files,solver_adaptation='MA27 -> MUMPS in BOTH initializer and trajectory NLP; initialization failure raises',adapted_modules=adapted_modules,
        ply_sha256=hashlib.sha256(ply.read_bytes()).hexdigest(),gpu=args.gpu,gpu_uuid=uuid,gpu_snapshot=status,seed=args.seed,
        source_scaled_units='official FOCI PLY means x20, covariance x400; not Splat-Nav normalized protocol',
        robot=dict(offsets=[[-.2,0,0],[0,0,0],[.2,0,0]],covariance=(np.eye(3)*.01).tolist()),
        environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),
        native_free=str(args.native_free) if args.native_free else None,
        native_free_sha256=hashlib.sha256(args.native_free.read_bytes()).hexdigest() if args.native_free else None,
        physical_safety_validated=False)
    (args.runs_root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    means,covs,_,_=extract_splat_data(str(ply));means=20*means;covs=400*covs
    radius=float(np.linalg.norm(means,axis=1).max()*1.02)
    points=np.array([[radius*np.cos(i*2*np.pi/12),radius*np.sin(i*2*np.pi/12),.5,np.pi/2] for i in range(12)])
    tick=time.perf_counter();planner=Planner(means,covs,np.eye(3)*.01,10,40);build_s=time.perf_counter()-tick
    state=None
    if args.native_free:
        from gmmapro.navigation.free_support_bias import FreeSupportBias,install_foci_free_initialization
        free=np.load(args.native_free)
        t=time.perf_counter();support=FreeSupportBias(free['means'],free['covariances'])
        state=install_foci_free_initialization(planner,support);build_s+=time.perf_counter()-t
    rows=[]
    for i in range(6):
        path=args.runs_root/('task-%d.json'%i)
        if path.exists():raise ValueError('run directory has existing task: refuse overwrite')
        tick=time.perf_counter()
        try:
            curve,initial=planner.plan(points[i],points[i+6]);elapsed=time.perf_counter()-tick
            dense=np.asarray(spline_eval(planner.control_points_opt,1001),float)
            solver=planner.solver.stats()
            row=dict(task=i,solver_success=bool(solver.get('success',False)),status=solver.get('return_status'),
                elapsed_s=elapsed,iterations=int(solver.get('iter_count',-1)),
                start_position_error=float(np.linalg.norm(dense[0,:3]-points[i,:3])),
                goal_position_error=float(np.linalg.norm(dense[-1,:3]-points[i+6,:3])),
                goal_yaw_error=float(abs(dense[-1,3]-points[i+6,3])),
                path_length_sampled=float(np.linalg.norm(np.diff(dense[:,:3],axis=0),axis=1).sum()),
                finite=bool(np.isfinite(dense).all()),collision_validated=False,
                nlp_upper_bounds=np.asarray(planner.ubg).tolist(),free_initialization=dict(state) if state else None,
                controls=planner.control_points_opt.tolist(),samples=dense.tolist(),initial=np.asarray(initial).tolist())
            if state:row['free_initialization'].pop('initial',None)
        except Exception as exc:row=dict(task=i,solver_success=False,error=repr(exc),elapsed_s=time.perf_counter()-tick)
        row.update(start=points[i].tolist(),goal=points[i+6].tolist())
        path.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n');rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k not in ('controls','samples','initial')}),flush=True)
    (args.runs_root/'complete.json').write_text(json.dumps(dict(manifest=manifest,build_s=build_s,rows=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
