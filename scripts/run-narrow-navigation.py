#!/usr/bin/env python3
"""Frozen non-pipe pose benchmark, resumable CPU-only workers, no GT planning."""
import argparse,json,os,sys,time,signal,resource,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,angular_distance
from gmmapro.navigation.se3_planner import SE3MeshValidator,plan_se3
from gmmapro.navigation.pose_spline_contract import WorkspacePoseDomain,certify_spans,evaluate_spans
from gmmapro.navigation.certified_free import CertifiedFreeAtlas
from gmmapro.navigation.slice_roadmap import SliceRoadmap,FreeBridgeCollision,WitnessRRTInitializer

ROOT=Path(__file__).resolve().parents[1];UP=Path('/data/external/navigation_references/splatnav')
METHODS=['rrt_connect','splat_so3','slice_rrt','free_slice_rrt','free_witness_splat']

class SampleDomain(WorkspacePoseDomain):
    def sample(self,rng,rotate=True):
        from scipy.spatial.transform import Rotation
        return np.r_[rng.uniform(self.lo,self.hi),Rotation.random(random_state=rng).as_quat() if rotate else [0,0,0,1]]

def read(p):return json.loads(Path(p).read_text())

def occupied_shapes(covariances,sigma=2.):
    """Explicit common support contour, not a change to native covariances."""
    if not np.isfinite(sigma) or sigma<=0:raise ValueError('occupied sigma must be finite and positive')
    return np.asarray(covariances)*float(sigma)**2

def contract():
    files=list((ROOT/'src/gmmapro/navigation').glob('*.py'))+[Path(__file__).resolve(),ROOT/'scripts/prepare-narrow-navigation.py']
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files},upstream={str(p.relative_to(UP)):sha(p) for p in [UP/'splatplan/splatplan_so3.py',UP/'splatplan/spline_so3.py']},
                integration=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),splat=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip())

def worker(args,cfg):
    source=Path(cfg['input_root'])/args.scene;out=args.root/args.scene/args.method/f'seed-{args.seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():
        d=read(out/'results.json');assert d['manifest']['contract']==contract() and d['manifest']['config']==cfg;return
    packet=read(source/'tasks.json');assert len(packet['tasks'])==packet['expected'],'missing benchmark tasks'
    body=EllipsoidBody(packet.get('body_axes',cfg['axes']));lo=packet['bounds']['lo'];hi=packet['bounds']['hi'];domain=SampleDomain(body,lo,hi)
    if packet.get('support_regions') is not None:
        from gmmapro.navigation.stair_domain import StairSupportDomain
        domain=StairSupportDomain(body,lo,hi,packet['support_regions'])
    occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz');means=occ['means'];Q=occupied_shapes(occ['covariances'],cfg.get('occupied_sigma',2.))
    tick=time.perf_counter();atlas=None
    if args.method.startswith('free_') and cfg.get('native_free_enabled',True):atlas=CertifiedFreeAtlas(means,Q,free['means'],free['covariances'],lo,hi,radius=0,proposal_sigma=3,max_cells=512,component_ids=free['component_ids'])
    collision=SE3Collision(body,means,Q,atlas=atlas);verify=SE3Collision(body,means,Q)
    validator=SE3MeshValidator(np.load(source/'mesh.npz')['triangles'],body,lo,hi);planner=None
    initializer_collision=FreeBridgeCollision(body,means,Q,atlas) if atlas is not None else verify
    witness=WitnessRRTInitializer(initializer_collision,domain,atlas=atlas,seed=args.seed,timeout=cfg['seed_seconds'])
    if args.method in ['splat_so3','free_witness_splat']:
        sys.path.insert(0,str(UP));from splatplan.splatplan_so3 import SplatPlanSO3
        from gmmapro.navigation.splatnav_comparison import gsplat
        import torch
        torch.set_num_threads(1);torch.manual_seed(args.seed)
        planner=SplatPlanSO3(gsplat(means,Q),collision,domain,seed_seconds=cfg['seed_seconds'])
        if args.method=='free_witness_splat':planner.initializer=witness
    build_s=time.perf_counter()-tick
    manifest=dict(contract=contract(),config=cfg,scene=args.scene,method=args.method,seed=args.seed,python=sys.version,
        input_hashes={f:sha(source/f) for f in ['tasks.json','manifest.json','map.gmmap','mesh.npz','occupied_geometry.npz','free_geometry.npz']},build_s=build_s,
        source_kind=read(source/'manifest.json').get('source_kind','retained legacy native scene'),body_axes=body.axes.tolist(),
        cohort=packet.get('cohort','new_narrow'),backend='CPU',GPU_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        note='RRT-Connect independent implementation; other methods use upstream Splat SO3 core; slice roadmap is HRM-inspired NOT official HRM')
    rows=[]
    def timeout(*_):raise TimeoutError('query_wall_budget')
    signal.signal(signal.SIGALRM,timeout)
    for task in packet['tasks']:
        a=np.array(task['start']);b=np.array(task['goal']);row=dict(task=task['task'],start=a.tolist(),goal=b.tolist(),reference_straight=task['reference_straight'])
        path=None;spans=None;tick=time.perf_counter();collision.calls=collision.free_hits=0;verify.calls=0
        try:
            signal.alarm(cfg['wall_seconds'])
            if args.method=='rrt_connect':path,info=plan_se3(a,b,verify,domain,seed=args.seed,timeout=cfg['seed_seconds']);row.update(info,solver_success=True)
            elif args.method in ['slice_rrt','free_slice_rrt']:
                path=witness.create_path(a,b);row.update(witness.stats,solver_success=True,initializer_stats=witness.stats)
            else:
                path,info=planner.generate_path(a,b);row.update(info);spans=np.asarray(info['spans']);row['initializer_stats']=getattr(planner.initializer,'stats',{})
        except Exception as e:row.update(error=repr(e),solver_success=False)
        finally:signal.alarm(0)
        row['query_s']=time.perf_counter()-tick;tick=time.perf_counter()
        if path is not None:
            if spans is not None:
                native=certify_spans(spans,verify,domain);reference=certify_spans(spans,verify,domain,mesh=validator)
                curve=evaluate_spans(spans,41)
            else:
                native=dict(valid=all(domain.segment(x,y) and verify(x,y) for x,y in zip(path[:-1],path[1:])))
                reference=validator.validate(path,a,b);curve=path
            goal_error=float(np.linalg.norm(curve[-1,:3]-b[:3]));start_error=float(np.linalg.norm(curve[0,:3]-a[:3]));angle_error=max(angular_distance(curve[-1],b),angular_distance(curve[0],a))
            length=float(np.linalg.norm(np.diff(curve[:,:3],axis=0),axis=1).sum())
            row.update(length=length,detour=length/np.linalg.norm(b[:3]-a[:3]),rotation_rad=sum(angular_distance(x,y) for x,y in zip(curve[:-1],curve[1:])),goal_error=goal_error,start_error=start_error,angle_error=angle_error)
            row['success']=bool(row['solver_success'] and native['valid'] and reference['valid'] and max(goal_error,start_error,angle_error)<1e-4 and row.get('constraint_violation',0)<1e-5)
            row['poses']=curve.tolist()
        else:native=reference=dict(valid=False,reason='no_path');row['success']=False
        counters={id(c):c for c in [collision,verify,initializer_collision]}
        row.update(native_validation=native,reference_validation=reference,validation_s=time.perf_counter()-tick,collision_calls=sum(c.calls for c in counters.values()),
                   free_hits=collision.free_hits+initializer_collision.free_hits)
        rows.append(row);save(out/'progress.json',dict(manifest=manifest,rows=rows));print(args.scene,args.method,args.seed,task['task'],row['success'],row.get('error',row.get('solver_status')),flush=True)
    save(out/'results.json',dict(complete=True,manifest=manifest,rows=rows,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,atlas=atlas.statistics() if atlas else None))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-narrow-v1/inputs'));p.add_argument('--scene');p.add_argument('--scenes');p.add_argument('--method',choices=METHODS);p.add_argument('--methods');p.add_argument('--disable-native-free',action='store_true');p.add_argument('--seed',type=int,default=0);p.add_argument('--workers',type=int,default=6);p.add_argument('--dev',action='store_true');p.add_argument('--occupied-sigma',type=float,default=2.);a=p.parse_args()
    occupied_shapes(np.eye(3),a.occupied_sigma)
    cfg=dict(input_root=str(a.inputs),occupied_sigma=a.occupied_sigma,axes=[.28,.12,.10],seed_seconds=15,wall_seconds=60,sweep_spacing=.75,max_per_slice=80,
             methods=a.methods.split(',') if a.methods else METHODS,native_free_enabled=not a.disable_native_free,seeds=[0] if a.dev else [0,1,2],scenes=a.scenes.split(',') if a.scenes else sorted(x.name for x in a.inputs.iterdir() if (x/'manifest.json').exists()),
             evaluation=f'same occupied {a.occupied_sigma:g} sigma / rotating body / original mesh continuous validation; all failures')
    a.root.mkdir(parents=True,exist_ok=True)
    if a.method:
        cfg=read(a.root/'config.json');worker(a,cfg);return
    resolved=dict(config=cfg,contract=contract())
    if (a.root/'resolved.json').exists():assert read(a.root/'resolved.json')==resolved
    else:save(a.root/'resolved.json',resolved);save(a.root/'config.json',cfg)
    assert cfg['methods'] and set(cfg['methods'])<=set(METHODS)
    jobs=[(s,m,k) for m in cfg['methods'] for s in cfg['scenes'] for k in cfg['seeds']]
    def run(job):
        s,m,k=job;folder=a.root/s/m/f'seed-{k}';folder.mkdir(parents=True,exist_ok=True)
        # Do not reuse the historical 90 s / two-thread solver outputs.
        # Only exact-contract results from this root can resume in worker().
        command=[sys.executable,str(Path(__file__).resolve()),'--root',str(a.root),'--scene',s,'--method',m,'--seed',str(k)]
        with (folder/'worker.log').open('a') as log:r=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        return dict(scene=s,method=m,seed=k,returncode=r.returncode)
    def safe_run(job):
        try:return run(job)
        except Exception as e:
            return dict(scene=job[0],method=job[1],seed=job[2],returncode=1,error=repr(e))
    statuses=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(safe_run,j) for j in jobs]):
            statuses.append(f.result());save(a.root/'status.json',statuses);print(len(statuses),len(jobs),statuses[-1],flush=True)
    save(a.root/'complete.json',dict(workers=len(jobs),failed=[x for x in statuses if x['returncode']]))

if __name__=='__main__':main()
