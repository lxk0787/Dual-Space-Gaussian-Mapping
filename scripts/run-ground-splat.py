#!/usr/bin/env python3
"""Original Splat-Plan with shared ground constraints and native-free ablations."""
import argparse,contextlib,json,os,resource,signal,subprocess,sys,time,traceback,runpy,pickle,fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from queue import Queue
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.ground_splat_free import GroundFreeAtlas,install_ground_adapter,UPSTREAM
from gmmapro.navigation.certified_free import CertifiedFreeAtlas
from gmmapro.navigation.se3_body import SE3Collision
from gmmapro.navigation.se3_planner import plan_se3,SE3MeshValidator
from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans
from gmmapro.navigation.native_evidence import NativeEvidenceField

REPO=Path(__file__).resolve().parents[1]
METHODS=['splat_ground','splat_ground_free','splat_ground_free_corridor','ground_rrt']
helpers=runpy.run_path(str(REPO/'scripts/run-sphere023-navigation.py'));deadline=helpers['deadline']

def atlas_for(args,inp,occ,free,packet,domain):
    root=args.root/'atlas'/args.scene;root.mkdir(parents=True,exist_ok=True)
    contract=dict(occupied_sha=sha(inp/'occupied_geometry.npz'),free_sha=sha(inp/'free_geometry.npz'),task_sha=sha(inp/'tasks.json'),
        atlas_source_sha=sha(REPO/'src/gmmapro/navigation/ground_splat_free.py'),occupied_sigma=2.,radius=.23,proposal_sigma=3.,max_cells=1024)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);path=root/'atlas.pkl';meta=root/'manifest.json'
        if meta.exists():
            data=json.loads(meta.read_text());assert data['contract']==contract and data['pickle_sha']==sha(path)
            with path.open('rb') as f:atlas=pickle.load(f)
            return atlas,data
        tick=time.perf_counter()
        if packet.get('support_regions'):
            atlas=CertifiedFreeAtlas(occ['means'],occ['covariances']*4,free['means'],free['covariances'],domain.lo,domain.hi,
                radius=.23,component_ids=free['component_ids'],proposal_sigma=3.,max_cells=1024)
        else:atlas=GroundFreeAtlas(occ['means'],occ['covariances']*4,free['means'],free['covariances'],free['component_ids'],domain.lo,domain.hi,height=domain.height)
        with path.open('wb') as f:pickle.dump(atlas,f,protocol=4)
        data=dict(contract=contract,build_s=time.perf_counter()-tick,statistics=atlas.statistics(),pickle_sha=sha(path),pickle_bytes=path.stat().st_size)
        save(meta,data);return atlas,data

def make_planner(args,occ,domain,atlas):
    import torch
    sys.path.insert(0,str(UPSTREAM))
    from splatplan.splatplan import SplatPlan
    from splatplan.spline_utils import SplinePlanner
    from gmmapro.navigation.splatnav_comparison import gsplat
    device=torch.device('cuda:0');assert torch.cuda.is_available()
    t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    gs=gsplat(occ['means'],occ['covariances']*4)
    for key,value in vars(gs).items():setattr(gs,key,value.to(device))
    config=dict(lower_bound=t(domain.lo),upper_bound=t(domain.hi),resolution=torch.tensor(np.rint((domain.hi-domain.lo)/.1),dtype=torch.int64,device=device))
    spline=SplinePlanner(spline_deg=6,device=device)
    planner=SplatPlan(gs,dict(radius=.23,vmax=1.,amax=1.),config,spline,device)
    state=install_ground_adapter(planner,domain,atlas,clear_grid=args.method=='splat_ground_free',
        shortcut_seed=args.method=='splat_ground_free',reuse_corridors=atlas is not None)
    def query(a,b):
        attempts=[];started=time.perf_counter()
        for enabled in ([True,False] if atlas is not None else [False]):
            state['enabled']=enabled;tick=time.perf_counter()
            try:
                result=planner.generate_path(t(a[:3]),t(b[:3]));cp=np.asarray(spline.coeffs).transpose(0,2,1)
                spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
                attempts.append(dict(free_enabled=enabled,solver_success=True,seconds=time.perf_counter()-tick))
                return evaluate_spans(spans,81),spans,dict(official=result,attempts=attempts,total_s=time.perf_counter()-started)
            except TimeoutError:
                raise
            except Exception as exc:
                attempts.append(dict(free_enabled=enabled,solver_success=False,seconds=time.perf_counter()-tick,error=type(exc).__name__+': '+str(exc)))
                if not enabled:
                    exc.planner_attempts=attempts
                    raise
        raise RuntimeError('no planner attempt')
    return query,state

def worker(args):
    import torch
    torch.set_num_threads(1)
    inp=args.inputs/args.scene;out=args.root/'workers'/args.scene/args.method;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    os.chdir(out);packet=json.loads((inp/'tasks.json').read_text());domain=domain_from_packet(packet)
    assert packet['radius_m']==.23
    occ=np.load(inp/'occupied_geometry.npz');free=np.load(inp/'free_geometry.npz')
    body=domain.body;collision=SE3Collision(body,occ['means'],occ['covariances']*4)
    mesh=SE3MeshValidator(np.load(inp/'mesh.npz')['triangles'],body,domain.lo,domain.hi)
    empty=SE3Collision(body,np.empty((0,3)),np.empty((0,3,3)));setup_error=None;atlas=None;state={};build={};query=None
    tick=time.perf_counter()
    try:
        if args.method in ['splat_ground_free','splat_ground_free_corridor']:
            with deadline(240):atlas,build['atlas']=atlas_for(args,inp,occ,free,packet,domain)
        if args.method.startswith('splat'):
            with deadline(240):query,state=make_planner(args,occ,domain,atlas)
        build['setup_s']=time.perf_counter()-tick
    except Exception:setup_error=traceback.format_exc()
    save(out/'setup.json',dict(build=build,error=setup_error,device=os.environ.get('CUDA_VISIBLE_DEVICES'),
        input_hashes={name:sha(inp/name) for name in ['manifest.json','tasks.json','occupied_geometry.npz','free_geometry.npz','mesh.npz','field.json']},
        python=sys.version,torch=torch.__version__,radius=.23,occupied_sigma=2.,ground_task=packet['task_kind'],initial_state=state.copy()))
    field_data=json.loads((inp/'field.json').read_text());field=NativeEvidenceField(field_data['rows'],revision=field_data['revision'])
    records=[];validation_cache={}
    for seed in [int(x) for x in args.seeds.split(',')]:
        torch.manual_seed(seed)
        for task in packet['tasks'][:args.tasks]:
            target=out/f"query-{seed}-{task['task']:02d}.json"
            if target.exists():records.append(json.loads(target.read_text()));continue
            a,b=np.array(task['start']),np.array(task['goal']);path=spans=None;before=state.copy();atlas_before=atlas.statistics() if atlas is not None else {}
            row=dict(scene=args.scene,method=args.method,seed=seed,task=task['task'],success=False,solver_success=False,physical_success=False,
                model_success=False,query_s=0.,validation_s=0.,failure=None,path_length_m=None)
            tick=time.perf_counter()
            try:
                if setup_error:raise RuntimeError(setup_error)
                with deadline(60):
                    if args.method=='ground_rrt':path,details=plan_se3(a,b,collision,domain,seed=seed,timeout=15,rotate=False)
                    else:path,spans,details=query(a,b)
                    row.update(solver_success=True,details=details)
            except Exception as exc:row.update(failure=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),planner_attempts=getattr(exc,'planner_attempts',[]))
            row['query_s']=time.perf_counter()-tick
            row['free_query']={k:int(state[k])-int(before.get(k,0)) for k in ['corridor_hits','collision_set_calls','seed_nodes_before','seed_nodes_after','shortcut_ground_rejections'] if k in state}
            row['free_atlas_delta']={k:atlas.statistics().get(k,0)-atlas_before.get(k,0) for k in ['hits','queries','shortcut_removed'] } if atlas is not None else {}
            if path is not None:
                row['path']=np.asarray(path).tolist();row['spans']=None if spans is None else spans.tolist();row['path_length_m']=float(np.linalg.norm(np.diff(path[:,:3],axis=0),axis=1).sum())
                row['straight_distance_m']=float(np.linalg.norm(b[:3]-a[:3]));row['endpoint_errors_m']=[float(np.linalg.norm(path[0,:3]-a[:3])),float(np.linalg.norm(path[-1,:3]-b[:3]))]
                row['max_height_error_m']=float(np.max(abs(path[:,2]-domain.height))) if hasattr(domain,'height') else None
                cache_key=(np.asarray(path).tobytes(),None if spans is None else np.asarray(spans).tobytes(),a.tobytes(),b.tobytes())
                if cache_key in validation_cache:
                    row.update(validation_cache[cache_key]);row['validation_replay']=True
                    row['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
                    row['peak_vram_bytes']=torch.cuda.max_memory_allocated() if args.method.startswith('splat') else 0
                    save(target,row);records.append(row);continue
                tick=time.perf_counter()
                try:
                    with deadline(45):
                        if spans is None:validation=mesh.validate(path,a,b);validation['valid']=validation['valid'] and all(domain.segment(x,y) for x,y in zip(path[:-1],path[1:]))
                        else:validation=certify_spans(spans,empty,domain,mesh=mesh);validation['valid']=validation['valid'] and max(row['endpoint_errors_m'])<2e-5
                        row.update(physical_validation=validation,physical_success=bool(row['solver_success'] and validation['valid']))
                        row['success']=row['physical_success']
                        if not row['success'] and row['failure'] is None:row['failure']='physical_or_ground_domain_rejected'
                except Exception as exc:row['failure']='physical_validation '+type(exc).__name__+': '+str(exc)
                row['validation_s']=time.perf_counter()-tick
                # Additional common diagnostics do not silently redefine the
                # official paper's physical planning task or choose fallbacks.
                tick=time.perf_counter()
                try:
                    with deadline(8):
                        model=certify_spans(spans,collision,domain) if spans is not None else dict(valid=all(collision(x,y) for x,y in zip(path[:-1],path[1:])))
                        row.update(model_validation=model,model_success=bool(row['success'] and model['valid']))
                except Exception as exc:row['model_validation']=dict(valid=False,reason=str(exc))
                samples=path[np.linspace(0,len(path)-1,min(16,len(path)),dtype=int),:3];values=[field.point(p) for p in samples]
                row['posterior_center_sample_max']=max(v['mean'] if v['valid'] else 1. for v in values)
                row['model_validation_s']=time.perf_counter()-tick
                row['validation_replay']=False
                keys=['success','physical_success','model_success','physical_validation','validation_s','model_validation','model_validation_s','posterior_center_sample_max','failure']
                validation_cache[cache_key]={k:row[k] for k in keys if k in row}
            row['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            row['peak_vram_bytes']=torch.cuda.max_memory_allocated() if args.method.startswith('splat') else 0
            save(target,row);records.append(row);print(args.scene,args.method,seed,task['task'],row['success'],round(row['query_s'],3),row['failure'],flush=True)
    save(out/'complete.json',dict(queries=len(records),success=sum(r['success'] for r in records),model_success=sum(r['model_success'] for r in records)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-ground-field-v1/inputs'));p.add_argument('--root',type=Path,default=Path('/runs/navigation-ground-full-v1'));p.add_argument('--scenes',default='all');p.add_argument('--methods',default=','.join(METHODS));p.add_argument('--seeds',default='0,1,2');p.add_argument('--tasks',type=int,default=10);p.add_argument('--workers',type=int,default=12);p.add_argument('--gpus',required=True);p.add_argument('--scene');p.add_argument('--method');a=p.parse_args()
    a.root=a.root.resolve();a.inputs=a.inputs.resolve()
    if a.scene:worker(a);return
    a.root.mkdir(parents=True,exist_ok=True)
    scenes=sorted(s.name for s in a.inputs.iterdir() if (s/'manifest.json').exists()) if a.scenes=='all' else a.scenes.split(',')
    source=helpers['source_manifest']();source['sources']['scripts/run-ground-splat.py']=sha(__file__)
    contract=dict(source=source,scenes=scenes,methods=a.methods.split(','),seeds=[int(i) for i in a.seeds.split(',')],tasks=a.tasks,radius_m=.23,
        occupied_sigma=2.,proposal_sigma=3.,grid_m=.1,query_budget_s=60,rrt_budget_s=15,success='solver AND exact endpoints AND continuous ground domain AND original physical mesh',
        inputs={s:{n:sha(a.inputs/s/n) for n in ['manifest.json','tasks.json','mesh.npz','occupied_geometry.npz','free_geometry.npz','field.json']} for s in scenes})
    if (a.root/'manifest.json').exists():
        prior=json.loads((a.root/'manifest.json').read_text());contract['source']['integration']=prior['source']['integration'];assert prior==contract,'frozen algorithm/input mismatch'
    else:save(a.root/'manifest.json',contract)
    devices=a.gpus.split(',');assert 1<=len(devices)<=2;queue=Queue()
    for d in devices:queue.put(d)
    def run(job):
        scene,method=job;folder=a.root/'workers'/scene/method;folder.mkdir(parents=True,exist_ok=True)
        gpu=queue.get() if method.startswith('splat') else ''
        env=dict(os.environ,PYTHONPATH=str(REPO/'src'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,__file__,'--inputs',str(a.inputs),'--root',str(a.root),'--scene',scene,'--method',method,'--seeds',a.seeds,'--tasks',str(a.tasks),'--gpus',a.gpus]
        try:
            with (folder/'run.log').open('a') as log:
                try:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=480+a.tasks*len(contract['seeds'])*135);code=r.returncode
                except subprocess.TimeoutExpired:code=124
        finally:
            if gpu:queue.put(gpu)
        return dict(scene=scene,method=method,returncode=code,gpu=gpu)
    statuses=[]
    with ThreadPoolExecutor(max_workers=a.workers) as cpu,ThreadPoolExecutor(max_workers=len(devices)) as gpu:
        futures=[(gpu if m.startswith('splat') else cpu).submit(run,(s,m)) for s in scenes for m in contract['methods']]
        for f in as_completed(futures):statuses.append(f.result());save(a.root/'status.json',statuses);print(statuses[-1],flush=True)
    save(a.root/'complete.json',dict(expected_workers=len(futures),finished_workers=len(statuses),failed_workers=[r for r in statuses if r['returncode']]))

if __name__=='__main__':main()
