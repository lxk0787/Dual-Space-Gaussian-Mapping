#!/usr/bin/env python3
"""Complete official Splat sphere pipeline and native full-field ablations.

No GT mesh/witness is available to planning. Physical mesh, task domain and
native-field validation are independent, shared, continuous postchecks.
"""
import argparse,contextlib,hashlib,json,os,resource,signal,subprocess,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.full_field_sphere import make_domain,FieldSphereCollision,native_cells,field_corridors
from gmmapro.navigation.native_roadmap import VerifiedEllipsoidCells
from gmmapro.navigation.se3_body import SE3Collision
from gmmapro.navigation.se3_planner import plan_se3,SE3MeshValidator
from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans

REPO=Path(__file__).resolve().parents[1]
UPSTREAM=Path('/data/external/navigation_references/splatnav-official-e996e229')
COMMIT='e996e229daca4e25703a13243541371290a6f7f8'
METHODS=['official_splat','occupied_rrt','field_rrt','field_free_rrt','field_spline','field_free_spline']

@contextlib.contextmanager
def deadline(seconds):
    def expired(*_):raise TimeoutError('wall-clock budget exceeded')
    old=signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)

def source_manifest():
    paths=[Path(__file__).resolve()]+sorted((REPO/'src/gmmapro/navigation').glob('*.py'))
    assert subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(UPSTREAM),'diff','HEAD','--'],text=True)
    upstream={str(p.relative_to(UPSTREAM)):sha(p) for p in sorted(UPSTREAM.rglob('*.py')) if '.git' not in p.parts}
    return dict(integration=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        sources={str(p.relative_to(REPO)):sha(p) for p in paths},official_commit=COMMIT,official_sources=upstream)

def official_planner(occupied,packet):
    import torch
    from scipy.spatial.transform import Rotation
    sys.path.insert(0,str(UPSTREAM))
    from splatplan.splatplan import SplatPlan
    from splatplan.spline_utils import SplinePlanner
    device=torch.device('cuda:0');assert torch.cuda.is_available()
    t=lambda x:torch.as_tensor(x,device=device,dtype=torch.float32)
    means=occupied['means'];cov=occupied['covariances']
    w,v=np.linalg.eigh(cov);v[:,:,0]*=np.linalg.det(v)[:,None]
    gs=SimpleNamespace(means=t(means),covs=t(cov),covs_inv=t(np.linalg.inv(cov)),
        scales=t(np.sqrt(w)),rots=t(Rotation.from_matrix(v).as_quat()[:,[3,0,1,2]]),
        colors=t(np.ones_like(means)*.5),opacities=t(np.ones((len(means),1))))
    lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    env=dict(lower_bound=t(lo),upper_bound=t(hi),resolution=torch.tensor(np.rint((hi-lo)/.1),device=device,dtype=torch.int64))
    spline=SplinePlanner(spline_deg=6,device=device)
    planner=SplatPlan(gs,dict(radius=.23,vmax=1.,amax=1.),env,spline,device)
    def query(a,b):
        result=planner.generate_path(t(a[:3]),t(b[:3]))
        cp=np.asarray(spline.coeffs).transpose(0,2,1)
        spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
        return evaluate_spans(spans,101),spans,result
    return query,dict(grid_shape=planner.gsplat_voxel.non_navigable_grid.shape,
                     blocked_grid_fraction=float(planner.gsplat_voxel.non_navigable_grid.float().mean().cpu()),
                     implementation='unmodified official GSplatVoxel / Dijkstra / collision set / polytope / degree6 QP',
                     occupied_sigma=1.,free_field_used_by_official=False)

def load_cells(field,scene_dir,out):
    # Build once per scene; subsequent workers verify the fingerprint and radius.
    import fcntl
    target=out/'atlas'/scene_dir.name;target.mkdir(parents=True,exist_ok=True)
    with (target/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=target/'cells.json'
        if path.exists():
            data=json.loads(path.read_text());assert data['fingerprint']==field.fingerprint and data['radius']==.23
            cells=VerifiedEllipsoidCells(data['means'],data['shapes'],data['ids']);cells.field_fingerprint=field.fingerprint
            return cells,data['stats']
        with deadline(180):cells,stats=native_cells(field,radius=.23,cap=128)
        save(path,dict(fingerprint=field.fingerprint,radius=.23,means=cells.means.tolist(),shapes=cells.shapes.tolist(),ids=cells.component_ids.tolist(),stats=stats))
        return cells,stats

def worker(args):
    inp=args.inputs/args.scene;out=args.root/'workers'/args.scene/args.method/f'seed-{args.seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    os.chdir(out)
    import torch
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    packet=json.loads((inp/'tasks.json').read_text());assert packet['radius_m']==.23
    domain=make_domain(.23,packet);tick=time.perf_counter()
    data=json.loads((inp/'field.json').read_text());field=NativeEvidenceField(data['rows'],revision=data['revision'],tight_bounds=True)
    collision=FieldSphereCollision(field,.23);plain=FieldSphereCollision(field,.23)
    occ=np.load(inp/'occupied_geometry.npz');occupied=SE3Collision(domain.body,occ['means'],occ['covariances'])
    mesh=SE3MeshValidator(np.load(inp/'mesh.npz')['triangles'],domain.body,domain.lo,domain.hi)
    empty=SE3Collision(domain.body,np.empty((0,3)),np.empty((0,3,3)))
    build=dict(field_load_s=time.perf_counter()-tick);setup_error=None;query=None
    try:
        if '_free_' in args.method:
            cells,build['atlas']=load_cells(field,inp,args.root);collision=FieldSphereCollision(field,.23,cells)
        if args.method=='official_splat':
            tick=time.perf_counter()
            with deadline(180):query,build['official']=official_planner(occ,packet)
            build['official_build_s']=time.perf_counter()-tick
        if args.method.endswith('spline'):
            sys.path.insert(0,str(UPSTREAM))
            from splatplan.spline_utils import SplinePlanner
    except Exception:setup_error=traceback.format_exc()
    save(out/'setup.json',dict(build=build,error=setup_error,input_manifest_sha256=sha(inp/'manifest.json'),
        tasks_sha256=sha(inp/'tasks.json'),field_sha256=sha(inp/'field.json'),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        python=sys.version,torch=torch.__version__,numpy=np.__version__,radius=.23))
    records=[]
    for task in packet['tasks'][:args.tasks]:
        dest=out/f"query-{task['task']:02d}.json"
        if dest.exists():records.append(json.loads(dest.read_text()));continue
        row=dict(scene=args.scene,method=args.method,seed=args.seed,task=task['task'],solver_success=False,success=False,physical_success=False,
                 field_success=False,query_s=0.,validation_s=0.,path_length_m=None,failure=None,stage='setup')
        a,b=np.array(task['start']),np.array(task['goal']);path=spans=None;tick=time.perf_counter()
        calls0=collision.field_calls;hits0=collision.cell_hits
        try:
            if setup_error:raise RuntimeError(setup_error)
            row['stage']='planning'
            with deadline(60):
                if args.method=='official_splat':path,spans,details=query(a,b)
                else:
                    check=occupied if args.method=='occupied_rrt' else collision
                    path,details=plan_se3(a,b,check,domain,seed=args.seed,timeout=15,rotate=False)
                    if args.method.endswith('spline'):
                        corridors,cert=field_corridors(path,collision,domain)
                        # Only OUR adapter duplicates the lone corridor to avoid
                        # upstream's one-section unbound n_e bug. Original stays intact.
                        if len(corridors)==1:corridors=corridors*2
                        spline=SplinePlanner(spline_deg=6,device=torch.device('cpu'))
                        polys=[(torch.tensor(A,dtype=torch.float64),torch.tensor(B,dtype=torch.float64)) for A,B in corridors]
                        cp,ok=spline.calculate_b_spline_coeff(polys,torch.tensor(a[:3]),torch.tensor(b[:3]))
                        if not ok:raise ValueError('official QP solver failed on certified field corridors')
                        cp=cp.transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2);path=evaluate_spans(spans,101)
                        details.update(corridor_certificates=cert)
                row.update(solver_success=True,details=details)
        except Exception as exc:row.update(failure=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        row['query_s']=time.perf_counter()-tick;row['field_calls']=collision.field_calls-calls0;row['free_cell_hits']=collision.cell_hits-hits0
        if path is not None:
            row['path']=np.asarray(path).tolist();row['spans']=None if spans is None else spans.tolist()
            row['path_length_m']=float(np.linalg.norm(np.diff(path[:,:3],axis=0),axis=1).sum())
            row['endpoint_errors_m']=[float(np.linalg.norm(path[0,:3]-a[:3])),float(np.linalg.norm(path[-1,:3]-b[:3]))]
            tick=time.perf_counter();row['stage']='validation'
            try:
                with deadline(60):
                    if spans is None:
                        validation=mesh.validate(path,a,b)
                        validation['valid']=validation['valid'] and all(domain.segment(x,y) for x,y in zip(path[:-1],path[1:]))
                    else:
                        validation=certify_spans(spans,empty,domain,mesh=mesh)
                        validation['valid']=validation['valid'] and max(row['endpoint_errors_m'])<1e-5
                    row['physical_validation']=validation
                    row['physical_success']=bool(row['solver_success'] and validation['valid'])
                    fieldok=plain.certify_spans(spans)['valid'] if spans is not None else all(plain(x,y) for x,y in zip(path[:-1],path[1:]))
                    row['field_success']=bool(fieldok)
                    row['success']=bool(row['physical_success'] and fieldok)
                    if not row['success'] and row['failure'] is None:row['failure']='physical_rejected' if not row['physical_success'] else 'field_risk_or_unknown'
            except Exception as exc:row['failure']='validation '+type(exc).__name__+': '+str(exc)
            row['validation_s']=time.perf_counter()-tick
        row['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        row['peak_vram_bytes']=torch.cuda.max_memory_allocated() if args.method=='official_splat' and torch.cuda.is_available() else 0
        save(dest,row);records.append(row);print(args.scene,args.method,args.seed,task['task'],row['success'],round(row['query_s'],3),row['failure'],flush=True)
    save(out/'complete.json',dict(expected=min(args.tasks,len(packet['tasks'])),queries=len(records),success=sum(r['success'] for r in records)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-sphere023-field-v1/inputs'));p.add_argument('--root',type=Path,default=Path('/runs/navigation-sphere023-full-v1'));p.add_argument('--scenes',default='all');p.add_argument('--methods',default=','.join(METHODS));p.add_argument('--seeds',default='0,1,2');p.add_argument('--tasks',type=int,default=10);p.add_argument('--workers',type=int,default=8);p.add_argument('--gpu',required=True);p.add_argument('--scene');p.add_argument('--method');p.add_argument('--seed',type=int);a=p.parse_args()
    a.root=a.root.resolve();a.inputs=a.inputs.resolve()
    if a.scene:worker(a);return
    a.root.mkdir(parents=True,exist_ok=True)
    scenes=sorted(s.name for s in a.inputs.iterdir() if (s/'manifest.json').exists()) if a.scenes=='all' else a.scenes.split(',')
    contract=dict(source=source_manifest(),scenes=scenes,methods=a.methods.split(','),seeds=[int(i) for i in a.seeds.split(',')],tasks=a.tasks,
        radius_m=.23,grid_m=.1,occupied_sigma=1.,native_thresholds=dict(max_occupancy=.2,min_evidence=1.),
        initialization_budget_s=15,query_budget_s=60,validation_budget_s=60,atlas_cap=128,cpu_threads=1,
        inputs={s:{name:sha(a.inputs/s/name) for name in ['manifest.json','tasks.json','field.json','mesh.npz']} for s in scenes},
        note='success = solver AND exact endpoints AND shared domain AND continuous physical mesh AND full native field; physical_success separately')
    if (a.root/'manifest.json').exists():assert json.loads((a.root/'manifest.json').read_text())==contract,'frozen source or inputs changed'
    else:save(a.root/'manifest.json',contract)
    status=[]
    def run(job):
        scene,method,seed=job;folder=a.root/'workers'/scene/method/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,PYTHONPATH=str(REPO/'src'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=a.gpu if method=='official_splat' else '',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,__file__,'--inputs',str(a.inputs),'--root',str(a.root),'--scene',scene,'--method',method,'--seed',str(seed),'--tasks',str(a.tasks),'--gpu',a.gpu]
        with (folder/'run.log').open('a') as log:
            try:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180+a.tasks*125+60);code=r.returncode
            except subprocess.TimeoutExpired:code=124
        return dict(scene=scene,method=method,seed=seed,returncode=code)
    jobs=[(s,m,k) for s in scenes for m in contract['methods'] for k in contract['seeds']]
    # One GPU lane; CPU-only methods have a separate bounded queue.
    with ThreadPoolExecutor(max_workers=a.workers) as cpu,ThreadPoolExecutor(max_workers=1) as gpu:
        futures=[(gpu if j[1]=='official_splat' else cpu).submit(run,j) for j in jobs]
        for f in as_completed(futures):status.append(f.result());save(a.root/'status.json',status);print(status[-1],flush=True)
    save(a.root/'complete.json',dict(expected_workers=len(jobs),finished_workers=len(status),failed_workers=[r for r in status if r['returncode']]))

if __name__=='__main__':main()
