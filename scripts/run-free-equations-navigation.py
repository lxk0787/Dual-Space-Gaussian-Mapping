#!/usr/bin/env python3
"""Fixed-map official Splat free-metric QP / exact free-domain SOCP ablations."""
import argparse,fcntl,importlib.util,json,os,pickle,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from queue import Queue
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.ground_splat_free import install_ground_adapter,UPSTREAM
from gmmapro.navigation.free_conic_splat import ConicFreeAtlas,FreeSplineEquations
from gmmapro.navigation.pose_spline_contract import evaluate_spans

REPO=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('ground_splat_reference',REPO/'scripts/run-ground-splat.py')
reference=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reference;spec.loader.exec_module(reference)
VARIANTS=dict(splat_free_metric=(False,False,True),splat_free_corridor_metric=(True,False,True),
              splat_free_conic=(True,True,False),splat_free_conic_metric=(True,True,True))


def load_atlas(args,inp,occ,free,domain,conic):
    if not conic:
        folder=Path('/runs/navigation-ground-full-v1/atlas')/args.scene
        meta=json.loads((folder/'manifest.json').read_text());assert sha(inp/'occupied_geometry.npz')==meta['contract']['occupied_sha']
        assert sha(inp/'free_geometry.npz')==meta['contract']['free_sha'] and sha(folder/'atlas.pkl')==meta['pickle_sha']
        with (folder/'atlas.pkl').open('rb') as f:atlas=pickle.load(f)
        return atlas,dict(reused=True,build=meta,source=str(folder))
    folder=Path('/runs/navigation-free-equations-atlas-v1')/sha(REPO/'src/gmmapro/navigation/free_conic_splat.py')[:12]/args.scene;folder.mkdir(parents=True,exist_ok=True)
    contract=dict(occupied_sha=sha(inp/'occupied_geometry.npz'),free_sha=sha(inp/'free_geometry.npz'),tasks_sha=sha(inp/'tasks.json'),
                  implementation_sha=sha(REPO/'src/gmmapro/navigation/free_conic_splat.py'),occupied_sigma=2.,free_sigma=3.,radius=.23,max_cells=1024)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);path=folder/'atlas.pkl';manifest=folder/'manifest.json'
        if manifest.exists():
            meta=json.loads(manifest.read_text());assert meta['contract']==contract and meta['pickle_sha']==sha(path)
            with path.open('rb') as f:return pickle.load(f),meta
        tick=time.perf_counter();atlas=ConicFreeAtlas(occ['means'],occ['covariances']*4,free['means'],free['covariances'],free['component_ids'],
            domain.lo,domain.hi,height=getattr(domain,'height',None))
        with path.open('wb') as f:pickle.dump(atlas,f,protocol=4)
        meta=dict(contract=contract,build_s=time.perf_counter()-tick,pickle_sha=sha(path),pickle_bytes=path.stat().st_size,statistics=atlas.statistics())
        save(manifest,meta);return atlas,meta


def make_planner(args,occ,domain,unused):
    import torch
    sys.path.insert(0,str(UPSTREAM));from splatplan.splatplan import SplatPlan
    from splatplan.spline_utils import SplinePlanner
    from gmmapro.navigation.splatnav_comparison import gsplat
    reuse,conic,metric=VARIANTS[args.method];inp=args.inputs/args.scene;free=np.load(inp/'free_geometry.npz')
    atlas,meta=load_atlas(args,inp,occ,free,domain,conic)
    device=torch.device('cuda:0');t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    gs=gsplat(occ['means'],occ['covariances']*4)
    for key,value in vars(gs).items():setattr(gs,key,value.to(device))
    config=dict(lower_bound=t(domain.lo),upper_bound=t(domain.hi),resolution=torch.tensor(np.rint((domain.hi-domain.lo)/.1),dtype=torch.int64,device=device))
    spline=SplinePlanner(spline_deg=6,device=device);planner=SplatPlan(gs,dict(radius=.23,vmax=1.,amax=1.),config,spline,device)
    state=install_ground_adapter(planner,domain,atlas,clear_grid=False,shortcut_seed=False,reuse_corridors=reuse)
    equations=FreeSplineEquations(planner,atlas,state,free,domain,metric_weight=args.metric_weight if metric else 0.,conic=conic)
    state.update(atlas_bytes=meta.get('pickle_bytes',meta.get('build',{}).get('pickle_bytes',0)),atlas_build_s=meta.get('build_s',0.))
    def query(a,b):
        attempts=[];started=time.perf_counter()
        for enabled in [True,False]:
            state['enabled']=enabled;tick=time.perf_counter()
            try:
                with equations.routing_context():result=planner.generate_path(t(a[:3]),t(b[:3]))
                cp=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
                attempts.append(dict(free_enabled=enabled,solver_success=True,seconds=time.perf_counter()-tick,equations=equations.last.copy()))
                return evaluate_spans(spans,81),spans,dict(official=result,attempts=attempts,total_s=time.perf_counter()-started,
                    equations=equations.last.copy(),atlas=atlas.statistics(),atlas_manifest=meta)
            except TimeoutError:raise
            except Exception as exc:
                attempts.append(dict(free_enabled=enabled,solver_success=False,seconds=time.perf_counter()-tick,
                    error=type(exc).__name__+': '+str(exc),equations=equations.last.copy()))
                if not enabled:exc.planner_attempts=attempts;raise
        raise RuntimeError('no query result')
    return query,state


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-ground-field-v1/inputs'))
    p.add_argument('--scenes',default='all');p.add_argument('--methods',default=','.join(VARIANTS));p.add_argument('--seeds',default='0,1,2');p.add_argument('--tasks',type=int,default=10)
    p.add_argument('--metric-weight',type=float,default=.01);p.add_argument('--gpus',required=True);p.add_argument('--scene');p.add_argument('--method');a=p.parse_args()
    a.root=a.root.resolve();a.inputs=a.inputs.resolve()
    if a.scene:reference.make_planner=make_planner;reference.worker(a);return
    a.root.mkdir(parents=True,exist_ok=True);scenes=sorted(d.name for d in a.inputs.iterdir() if (d/'manifest.json').exists()) if a.scenes=='all' else a.scenes.split(',')
    sources=reference.helpers['source_manifest']();sources['sources']['scripts/run-ground-splat.py']=sha(REPO/'scripts/run-ground-splat.py');sources['sources']['scripts/run-free-equations-navigation.py']=sha(__file__)
    sources['sources']['configs/navigation/free_equations_v1.json']=sha(REPO/'configs/navigation/free_equations_v1.json')
    contract=dict(source=sources,scenes=scenes,methods=a.methods.split(','),seeds=[int(x) for x in a.seeds.split(',')],tasks=a.tasks,
        metric_weight=a.metric_weight,variants={m:VARIANTS[m] for m in a.methods.split(',')},radius_m=.23,occupied_sigma=2.,free_sigma=3.,grid_m=.1,
        query_budget_s=60,grid_clear=False,seed_shortcut=False,inputs={s:{n:sha(a.inputs/s/n) for n in ['manifest.json','tasks.json','mesh.npz','occupied_geometry.npz','free_geometry.npz','field.json']} for s in scenes})
    contract=json.loads(json.dumps(contract));manifest=a.root/'manifest.json'
    if manifest.exists():
        prior=json.loads(manifest.read_text());contract['source']['integration']=prior['source']['integration'];assert prior==contract,'source/input/config changed'
    else:save(manifest,contract)
    devices=a.gpus.split(',');assert 1<=len(devices)<=2;q=Queue()
    for device in devices:q.put(device)
    def run(job):
        scene,method=job;folder=a.root/'workers'/scene/method;folder.mkdir(parents=True,exist_ok=True);gpu=q.get()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=str(REPO/'src'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,__file__,'--root',str(a.root),'--inputs',str(a.inputs),'--scene',scene,'--method',method,'--seeds',a.seeds,'--tasks',str(a.tasks),
            '--metric-weight',str(a.metric_weight),'--gpus',a.gpus]
        try:
            with (folder/'run.log').open('a') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        finally:q.put(gpu)
        return dict(scene=scene,method=method,returncode=r.returncode,gpu=gpu)
    status=[]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(run,(s,m)) for s in scenes for m in contract['methods']]
        for f in as_completed(futures):status.append(f.result());save(a.root/'status.json',status);print(status[-1],flush=True)
    save(a.root/'complete.json',dict(expected_workers=len(futures),finished_workers=len(status),failed_workers=[r for r in status if r['returncode']]))


if __name__=='__main__':main()
