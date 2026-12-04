#!/usr/bin/env python3
"""Frozen CPU-only pose benchmark; reuse native maps, tasks, retrieval, RGB.

One subprocess per scene/method/seed; three CPU workers, no GPU allocation.
All failures retained. Never rewrites frozen fixed-yaw results.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
from gmmapro.navigation.ompl_common import sha,save
from gmmapro.navigation.ground_domain import GroundSupport
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,angular_distance
from gmmapro.navigation.se3_planner import GroundPoseDomain,SE3MeshValidator,plan_se3
from gmmapro.navigation.certified_free import CertifiedFreeAtlas

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/navigation/ground_se3_v1.json'
FILES=['scripts/run-ground-se3-navigation.py','src/gmmapro/navigation/se3_body.py',
       'src/gmmapro/navigation/se3_planner.py','src/gmmapro/navigation/ground_domain.py',
       'src/gmmapro/navigation/certified_free.py','src/gmmapro/navigation/ellipsoid_constraints.py',
       'src/gmmapro/navigation/ellipsoid_planner.py']


def read(p):return json.loads(Path(p).read_text())


def worker(args,cfg):
    folder=args.root/args.scene/args.method/('seed-'+str(args.seed));folder.mkdir(parents=True,exist_ok=True)
    task_file=Path(cfg['tasks_source'])/args.scene/'tasks.json';packet=read(task_file)
    source=Path(packet['source']);meta=read(source/'manifest.json');s=meta['scale'];origin=np.array(meta['offset'])
    manifest=dict(config_sha256=sha(CONFIG),tasks_sha256=sha(task_file),source=packet['contract']['source'],
        code={p:sha(ROOT/p) for p in FILES},python=sys.version,seed=args.seed,method=args.method,scene=args.scene,
        parent_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        config=cfg,environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
    if (folder/'results.json').exists():
        old=read(folder/'results.json');assert old['complete'] and old['manifest']==manifest;return
    tick=time.perf_counter()
    observed=np.load(source/'observed_points.npz')['points'][::8]/s+origin
    support=GroundSupport(observed,height=cfg['body_height_m'],support_radius=cfg['support_radius_m'])
    body=EllipsoidBody(cfg['body_axes_m']);occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    means=occ['means']/s+origin;Q=occ['covariances']/s**2*cfg['occupied_sigma']**2
    lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    domain=GroundPoseDomain(support,body,lo,hi,cfg['max_tilt_degrees'])
    atlas=None
    if args.method=='rotating_body_free':
        atlas=CertifiedFreeAtlas(means,Q,free['means']/s+origin,free['covariances']/s**2,lo,hi,radius=0,
            component_ids=free['component_ids'],max_cells=cfg['free_atlas_max_cells'],proposal_sigma=cfg['free_proposal_sigma'])
    collision=SE3Collision(body,means,Q,atlas=atlas)
    build_s=time.perf_counter()-tick
    # Reference triangles never participate in planning, only in post-validation.
    mesh=np.load(source/'mesh.npz')['triangles']/s+origin
    validator=SE3MeshValidator(mesh,body,lo,hi)
    rows=[]
    for task in packet['tasks']:
        start=np.r_[task['start'],[0,0,0,1]];goal=np.r_[task['goal'],[0,0,0,1]]
        row=dict(task=task['task'],query=task['query'],object_id=task['object_id'])
        path=None;tick=time.perf_counter();calls,hits=collision.calls,collision.free_hits
        try:
            if task['setup_failure']:raise ValueError(task['setup_failure'])
            path,details=plan_se3(start,goal,collision,domain,seed=args.seed*1000+task['task'],
                timeout=cfg['query_timeout_s'],rotate=args.method!='fixed_shape_control',
                translation_step=cfg['translation_step_m'],rotation_step=cfg['rotation_step_rad'])
            row.update(details,solver_success=True)
        except Exception as e:row.update(error=repr(e),solver_success=False)
        row['query_s']=time.perf_counter()-tick
        row.update(collision_calls=collision.calls-calls,free_certificate_hits=collision.free_hits-hits)
        tick=time.perf_counter();validation=validator.validate(path,start,goal)
        # Mandatory independent occupied verification without the free accelerator.
        verify=SE3Collision(body,means,Q)
        native_ok=path is not None and all(verify(a,b) for a,b in zip(path[:-1],path[1:]))
        ground_ok=path is not None and all(domain.segment(a,b) for a,b in zip(path[:-1],path[1:]))
        row.update(validation=validation,validation_s=time.perf_counter()-tick,
            native_model_clear=bool(native_ok),ground_supported=bool(ground_ok),
            success=bool(row['solver_success'] and validation['valid'] and native_ok and ground_ok),
            poses=path.tolist() if path is not None else None,
            max_orientation_change_rad=max((angular_distance(path[0],p) for p in path),default=0.) if path is not None else None)
        rows.append(row)
        save(folder/'progress.json',dict(complete=False,manifest=manifest,rows=rows,build_s=build_s))
        print(args.scene,args.method,args.seed,task['task'],row['success'],row.get('error',validation['reason']),flush=True)
    save(folder/'results.json',dict(complete=True,manifest=manifest,rows=rows,build_s=build_s,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,atlas=atlas.statistics() if atlas else None))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/ground-se3-20261026'))
    p.add_argument('--scene');p.add_argument('--method');p.add_argument('--seed',type=int,default=0);p.add_argument('--batch',action='store_true')
    args=p.parse_args();args.root=args.root.resolve();cfg=read(CONFIG)
    if not args.batch:return worker(args,cfg)
    args.root.mkdir(parents=True,exist_ok=True);save(args.root/'config.resolved.json',cfg)
    jobs=[(s,m,k) for s in cfg['scenes'] for m in cfg['methods'] for k in cfg['seeds']]
    def launch(job):
        s,m,k=job;log=args.root/(s+'-'+m+'-'+str(k)+'.log')
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=str(ROOT/'src'))
        with log.open('w') as f:
            run=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--root',str(args.root),'--scene',s,'--method',m,'--seed',str(k)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        return dict(scene=s,method=m,seed=k,returncode=run.returncode,log=str(log))
    status=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(launch,jobs):
            status.append(row);save(args.root/'batch_status.json',status);print(row,flush=True)
    if any(x['returncode'] for x in status):raise RuntimeError('worker failures retained in batch_status')
    print('COMPLETE',len(status),'workers',flush=True)


if __name__=='__main__':main()
