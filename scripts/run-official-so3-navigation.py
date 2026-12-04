#!/usr/bin/env python3
"""Frozen upstream SO(3) four-way comparison; no geometry/VLM re-run.

One GPU lane (FOCI), two CPU workers (Splat). Every worker records source hashes,
all outcomes and full spline controls. Preparation is shared and immutable.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.ground_domain import GroundSupport
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,angular_distance
from gmmapro.navigation.se3_planner import GroundPoseDomain,SE3MeshValidator
from gmmapro.navigation.pose_spline_contract import certify_spans,WorkspacePoseDomain,pose7
from gmmapro.navigation.certified_free import CertifiedFreeAtlas
from gmmapro.navigation.pose_seed_cache import PairedPoseSeedCache

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'configs/navigation/official_so3_v1.json'
UPSTREAM=Path('/data/external/navigation_references')
FILES=['src/gmmapro/navigation/pose_spline_contract.py','src/gmmapro/navigation/se3_body.py',
 'src/gmmapro/navigation/se3_planner.py','src/gmmapro/navigation/se3_refinement.py',
 'src/gmmapro/navigation/certified_free.py','src/gmmapro/navigation/ground_domain.py',
 'src/gmmapro/navigation/free_pose_support.py','src/gmmapro/navigation/pose_seed_cache.py',
 'scripts/run-official-so3-navigation.py']
UPFILES={'foci':['foci/optim/solvers.py','foci/optim/solvers_so3.py','foci/splines/bsplines.py',
 'foci/planners/planner_so3.py','foci/convolution/gaussian_body_so3.py'],
 'splatnav':['splatplan/splatplan.py','splatplan/spline_utils.py','splatplan/splatplan_so3.py','splatplan/spline_so3.py',
 'polytopes/collision_set.py','ellipsoids/intersection_utils.py','polytopes/decomposition.py']}


def read(p):return json.loads(Path(p).read_text())


def contract():
    return dict(integration_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        config_sha256=sha(CONFIG),code={p:sha(ROOT/p) for p in FILES},
        upstream={name:dict(commit=subprocess.check_output(['git','-C',str(UPSTREAM/name),'rev-parse','HEAD'],text=True).strip(),
        files={p:sha(UPSTREAM/name/p) for p in files}) for name,files in UPFILES.items()})


def worker(args,cfg):
    out=args.root/args.scene/args.method/('seed-'+str(args.seed));out.mkdir(parents=True,exist_ok=True)
    task_file=Path(cfg['tasks_source'])/args.scene/'tasks.json';packet=read(task_file)
    manifest=dict(contract=contract(),scene=args.scene,method=args.method,seed=args.seed,limit=args.limit,
        task_file=str(task_file),tasks_sha256=sha(task_file),source=packet['contract']['source'],
        config=cfg,python=sys.version,gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),
        motion_domain=packet.get('motion_domain',args.motion_domain),coordinate_mode=packet.get('coordinate_mode','world'),
        start_rotvec=args.start_rotvec,goal_rotvec=args.goal_rotvec,
        packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
    if (out/'results.json').exists():
        old=read(out/'results.json')
        stable={k:v for k,v in old['manifest'].items() if k not in ('initialization_error','build_s')}
        assert old['complete'] and stable==manifest;return
    source=Path(packet['source']);meta=read(source/'manifest.json');s=meta['scale'];origin=np.array(meta['offset'])
    assert {f:sha(source/f) for f in packet['contract']['source']}==packet['contract']['source'],'frozen source changed'
    if packet.get('coordinate_mode')=='normalized':s=1.;origin=np.zeros(3)
    start_build=time.perf_counter()
    domain_kind=packet.get('motion_domain',args.motion_domain)
    body=EllipsoidBody(cfg['body_axes_m']);occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    means=occ['means']/s+origin;Q=occ['covariances']/s**2*cfg['occupied_sigma']**2
    lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    if domain_kind=='workspace':domain=WorkspacePoseDomain(body,lo,hi)
    else:
        obs=np.load(source/'observed_points.npz')['points'][::8]/s+origin
        support=GroundSupport(obs,height=cfg['body_height_m'],support_radius=cfg['ground_support_radius_m'])
        domain=GroundPoseDomain(support,body,lo,hi,cfg['max_tilt_degrees'])
    atlas=None
    if args.method.endswith('_free'):
        atlas=CertifiedFreeAtlas(means,Q,free['means']/s+origin,free['covariances']/s**2,lo,hi,radius=0,
            component_ids=free['component_ids'],max_cells=cfg['free_atlas_max_cells'],proposal_sigma=cfg['free_proposal_sigma'])
    collision=SE3Collision(body,means,Q,atlas=atlas);verify=SE3Collision(body,means,Q)
    planner=None;error=None
    try:
        if args.method.startswith('foci'):
            sys.path.insert(0,str(UPSTREAM/'foci'));from foci.planners.planner_so3 import PlannerSO3
            planner=PlannerSO3(collision,domain,device=args.device,num_control_points=cfg['foci_num_controls'],
                num_samples=cfg['foci_samples'],solver_seconds=cfg['foci_solver_seconds'],seed_seconds=cfg['astar_seconds'])
        else:
            sys.path.insert(0,str(UPSTREAM/'splatnav'));from splatplan.splatplan_so3 import SplatPlanSO3
            from gmmapro.navigation.splatnav_comparison import gsplat
            import torch
            torch.set_num_threads(2);torch.manual_seed(args.seed)
            planner=SplatPlanSO3(gsplat(means,Q),collision,domain,seed_seconds=cfg['astar_seconds'])
        if cfg.get('paired_seed_cache'):
            key=dict(source=packet['contract']['source'],bounds=packet['bounds'],coordinate_mode=packet.get('coordinate_mode'),
                motion_domain=domain_kind,body_axes=body.axes.tolist(),body_height=cfg['body_height_m'],
                support_radius=cfg['ground_support_radius_m'],tilt=cfg['max_tilt_degrees'],astar_seconds=cfg['astar_seconds'],
                occupied_sigma=cfg['occupied_sigma'],code=contract()['code'])
            planner.initializer=PairedPoseSeedCache(planner.initializer,args.root/'initializer_cache',key)
    except Exception as e:error=repr(e)
    manifest['initialization_error']=error;manifest['build_s']=time.perf_counter()-start_build
    # Reference mesh enters only the final validator, never the optimizer.
    validator=SE3MeshValidator(np.load(source/'mesh.npz')['triangles']/s+origin,body,lo,hi)
    rows=[]
    def timeout(*_):raise TimeoutError('official_SO3_query_wall_budget')
    signal.signal(signal.SIGALRM,timeout)
    tasks=packet.get('tasks_by_seed',{}).get(str(args.seed),packet.get('tasks',[]))
    for task in tasks[:args.limit]:
        if planner is not None and isinstance(planner.initializer,PairedPoseSeedCache):planner.initializer.accounting={}
        a=pose7(np.r_[task['start'],args.start_rotvec]);b=pose7(np.r_[task['goal'],args.goal_rotvec])
        row=dict(task=task['task'],query=task['query'],object_id=task['object_id']);tick=time.perf_counter();path=None;spans=None
        try:
            if task['setup_failure']:raise ValueError(task['setup_failure'])
            if error:raise RuntimeError(error)
            np.random.seed(args.seed)
            signal.alarm(cfg['query_timeout_s'])
            path,details=planner.plan(a,b) if args.method.startswith('foci') else planner.generate_path(a,b)
            row.update(details);spans=np.array(details['spans'])
        except Exception as e:row.update(error=repr(e),solver_success=False)
        finally:signal.alarm(0)
        row['query_s']=time.perf_counter()-tick;tick=time.perf_counter()
        if planner is not None and isinstance(planner.initializer,PairedPoseSeedCache):
            account=planner.initializer.accounting
            if account:
                row['initializer_replay']=dict(account)
                row['actual_query_s']=row['query_s']
                row['query_s']+=account['charged_compute_s']-account['actual_call_s']
                if row.get('times_astar') is not None:
                    row['times_astar']+=account['charged_compute_s']-account['actual_call_s']
        if spans is not None:
            native=certify_spans(spans,verify,domain)
            reference=certify_spans(spans,verify,domain,mesh=validator)
            start_error=float(np.linalg.norm(path[0,:3]-a[:3]));goal_error=float(np.linalg.norm(path[-1,:3]-b[:3]))
            rotation_error=max(angular_distance(path[0],a),angular_distance(path[-1],b))
        else:
            native=reference=dict(valid=False,reason='no_optimized_spline');start_error=goal_error=rotation_error=None
        row.update(native_validation=native,reference_validation=reference,start_error=start_error,goal_error=goal_error,
            endpoint_rotation_error_rad=rotation_error,validation_s=time.perf_counter()-tick,
            poses=path.tolist() if path is not None else None,
            path_length_m=float(np.linalg.norm(np.diff(path[:,:3],axis=0),axis=1).sum()) if path is not None else None,
            angular_length_rad=sum(angular_distance(x,y) for x,y in zip(path[:-1],path[1:])) if path is not None else None)
        row['success']=bool(row.get('solver_success') and native['valid'] and reference['valid'] and
            start_error<1e-4 and goal_error<1e-4 and rotation_error<1e-4 and row.get('constraint_violation',0)<1e-5)
        rows.append(row);save(out/'progress.json',dict(complete=False,manifest=manifest,rows=rows))
        print(args.scene,args.method,args.seed,task['task'],row['success'],row.get('error',row.get('solver_status')),native['reason'],reference['reason'],flush=True)
    save(out/'results.json',dict(complete=True,manifest=manifest,rows=rows,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        atlas=atlas.statistics() if atlas is not None else None))


def main():
    global CONFIG
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/official-so3-full-v1'))
    p.add_argument('--batch',action='store_true');p.add_argument('--scene');p.add_argument('--method');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--limit',type=int,default=8);p.add_argument('--device',default='cpu');p.add_argument('--gpu',default='0')
    p.add_argument('--motion-domain',choices=['ground','workspace'],default='ground')
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--start-rotvec',type=float,nargs=3,default=[0.,0.,0.]);p.add_argument('--goal-rotvec',type=float,nargs=3,default=[0.,0.,0.])
    args=p.parse_args();args.root=args.root.resolve()
    CONFIG=args.config.resolve();cfg=read(CONFIG)
    if not args.batch:return worker(args,cfg)
    args.root.mkdir(parents=True,exist_ok=True);frozen=dict(config=cfg,contract=contract(),motion_domain=args.motion_domain,start_rotvec=args.start_rotvec,goal_rotvec=args.goal_rotvec)
    if (args.root/'resolved.json').exists():assert read(args.root/'resolved.json')==frozen
    else:save(args.root/'resolved.json',frozen)
    jobs=[(s,m,k) for s in cfg['scenes'] for k in cfg['seeds'] for m in cfg['methods']]
    def execute(job):
        scene,method,seed=job;gpu=method.startswith('foci');uuid='';snapshot=None
        if gpu:
            while True:
                snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                entry=next(line.split(', ') for line in snapshot.splitlines() if line.split(',')[0].strip()==args.gpu)
                if float(entry[4])<35 and float(entry[3])-float(entry[2])>6000:uuid=entry[1].strip();break
                time.sleep(30)
        folder=args.root/scene/method/('seed-'+str(seed));folder.mkdir(parents=True,exist_ok=True)
        python='/data/external/navigation_benchmarks/'+('foci-env' if gpu else 'splatplan-env')+'/bin/python'
        command=[python,str(Path(__file__).resolve()),'--root',str(args.root),'--scene',scene,'--method',method,'--seed',str(seed),'--limit',str(args.limit),'--device','cuda:0' if gpu else 'cpu']
        command+=['--motion-domain',args.motion_domain,'--start-rotvec',*map(str,args.start_rotvec),'--goal-rotvec',*map(str,args.goal_rotvec)]
        command+=['--config',str(CONFIG)]
        save(folder/'launch.json',dict(command=command,gpu_snapshot=snapshot,gpu_uuid=uuid))
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
            PYTHONDONTWRITEBYTECODE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid)
        with (folder/'worker.log').open('a') as log:result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        row=dict(scene=scene,method=method,seed=seed,returncode=result.returncode);print(row,flush=True);return row
    def gpu_lane():return [execute(j) for j in jobs if j[1].startswith('foci')]
    status=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(gpu_lane)]+[pool.submit(execute,j) for j in jobs if not j[1].startswith('foci')]
        for f in as_completed(futures):
            values=f.result();status.extend(values if isinstance(values,list) else [values]);save(args.root/'batch_status.json',status)
    assert len(status)==len(jobs) and all(x['returncode']==0 for x in status)
    print('COMPLETE',len(status),'workers',flush=True)


if __name__=='__main__':main()
