#!/usr/bin/env python3
"""One scene/method worker; full upstream planning cores, explicit adaptations.

Outputs every query, including crashes/timeouts. Mesh is available only to the
post-hoc validator, not Splat-Nav/FOCI or the observation-voxel baseline.
"""
import argparse
import importlib.util
import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gmmapro.navigation.ompl_common import AXES, MeshValidator, astar, save, sha
SCRIPT=Path(__file__).resolve()


def foci_planner(means,covs,lo,hi,free,log,task_contract=False):
    root=Path('/data/external/navigation_references/foci');sys.path.insert(0,str(root))
    import warp as wp
    wp.init();original=wp.set_device
    # Same official Warp kernels on CPU; no hidden GPU allocation.
    wp.set_device=lambda device:original('cpu')
    try:
        from gmmapro.navigation.foci_solver_adapter import load_mumps_modules
        load_mumps_modules(root)
    finally:wp.set_device=original
    from foci.optim import solvers
    path=root/'foci/optim/solvers.py'
    text=path.read_text().replace('"ipopt.linear_solver": "ma27"','"ipopt.linear_solver": "mumps"')
    text=text.replace('"ipopt.print_level": 5','"ipopt.print_level": 0, "ipopt.max_cpu_time": 15.0')
    if task_contract:
        from gmmapro.navigation.paper_task_contract import adapt_foci_solver
        text=adapt_foci_solver(text)
    exec(compile(text,str(path),'exec'),solvers.__dict__)
    path=root/'foci/planners/planner.py';text=path.read_text()
    replacements={
        'cas.horzcat(left, middle, right)':'middle',
        'num_body_parts=3':'num_body_parts=1',
        'z_range=(0,1)':'z_range=BENCH_BOUNDS[2]',
    }
    for old,new in replacements.items():
        if old not in text:raise ValueError('unexpected FOCI upstream: '+old)
        text=text.replace(old,new)
    if task_contract:
        from gmmapro.navigation.paper_task_contract import adapt_foci_planner
        text=adapt_foci_planner(text)
    # Only box/robot adaptation. Keep official weights, spline, initializer,
    # soft endpoints, and the documented last-acceleration-bound behavior.
    name='foci.planners.planner';spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);module.BENCH_BOUNDS=np.c_[lo,hi]
    sys.modules[name]=module;exec(compile(text,str(path),'exec'),module.__dict__)
    planner=module.Planner(means,covs,np.diag(AXES**2),10,40)
    solver=planner.solver
    class FixedYaw:
        def __call__(self,**kwargs):
            kwargs['lbx']=np.r_[np.full(30,-np.inf),np.zeros(10)]
            kwargs['ubx']=np.r_[np.full(30,np.inf),np.zeros(10)]
            return solver(**kwargs)
        def stats(self):return solver.stats()
    planner.solver=FixedYaw()
    state=None
    if free is not None:
        from gmmapro.navigation.free_support_bias import FreeSupportBias,install_foci_free_initialization
        state=install_foci_free_initialization(planner,FreeSupportBias(*free))
    log.update(upstream_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
               adaptations=['MUMPS instead of MA27','Warp CPU exact official kernels','one fixed-yaw body Gaussian for common ellipsoid','workspace z-range instead of demo [0,1]','15s IPOPT CPU limit; 30s outer budget','keep original NLP bounds from base seed when adding free'])
    if task_contract:log['adaptations'] += ['hard start/end translation constraints','MINVO x/y/z workspace bounds','do not overwrite last acceleration bound with seed path length']
    def query(start,goal):
        curve,initial=planner.plan(start,goal)
        from foci.splines.bsplines import spline_eval
        dense=np.asarray(spline_eval(planner.control_points_opt,401),float)
        stats=planner.solver.stats()
        return dense,dict(solver_success=bool(stats.get('success')),solver_status=stats.get('return_status'),
                          iterations=int(stats.get('iter_count',-1)),free_used=state['used'] if state else 0)
    return query


def splat_planner(means,covs,lo,hi,free,log,task_contract=False):
    import torch
    root=Path('/data/external/navigation_references/splatnav');sys.path.insert(0,str(root))
    from splatplan.splatplan import SplatPlan
    from splatplan.spline_utils import SplinePlanner
    torch.set_num_threads(2);torch.cuda.synchronize=lambda *args,**kwargs:None
    w,v=np.linalg.eigh(covs)
    from scipy.spatial.transform import Rotation
    v[:,:,0]*=np.linalg.det(v)[:,None]
    quats=Rotation.from_matrix(v).as_quat()[:,[3,0,1,2]]
    t=lambda x:torch.as_tensor(x,dtype=torch.float32)
    gs=SimpleNamespace(means=t(means),rots=t(quats),scales=t(np.sqrt(w)),covs=t(covs),covs_inv=t(np.linalg.inv(covs)),colors=t(np.full_like(means,.5)),opacities=t(np.ones((len(means),1))))
    device=torch.device('cpu')
    planner=SplatPlan(gs,dict(radius=float(max(AXES)),vmax=1.,amax=1.),dict(lower_bound=t(lo),upper_bound=t(hi),resolution=64),SplinePlanner(spline_deg=6,device=device),device)
    helper=None
    if task_contract:
        from gmmapro.navigation.paper_task_contract import SplatSeedContract,install_splat_workspace
        install_splat_workspace(planner,lo,hi)
        helper=SplatSeedContract(planner.gsplat_voxel,free)
        planner.gsplat_voxel.create_path=helper
    elif free is not None:
        from gmmapro.navigation.native_free_seed import NativeFreeSeed
        helper=NativeFreeSeed(planner.gsplat_voxel,*free,max_edge=max(.15,3*float(planner.gsplat_voxel.cell_sizes.max())))
        planner.gsplat_voxel.create_path=helper
    log.update(upstream_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
               adaptations=['CPU CUDA-timing fences disabled','common occupied 2sigma geometry','circumscribed sphere for common fixed ellipsoid','common workspace/resolution64/vmax1/amax1','native-free only changes initialization; unchanged occupied veto/corridor/QP'])
    if task_contract:log['adaptations'] += ['exact endpoints before corridor/QP; no endpoint relocation','free local shortcuts retain official base route; 128 proposal cap','all optimizer corridors intersected with common workspace']
    def query(start,goal):
        hits=helper.hits if helper else 0
        try:out=planner.generate_path(t(start[:3]),t(goal[:3]))
        except Exception:
            if helper is None or helper.hits==hits:raise
            if task_contract:helper.enabled=False
            else:planner.gsplat_voxel.create_path=helper.original
            try:out=planner.generate_path(t(start[:3]),t(goal[:3]))
            finally:
                planner.gsplat_voxel.create_path=helper
                if task_contract:helper.enabled=True
        xyz=np.asarray(out['traj'])[:,:3]
        meta={k:out[k] for k in ['times_astar','times_collision_set','times_polytope','times_opt','num_polytopes']}
        meta['solver_success']=bool(out['feasible'])
        if helper:
            meta.update(free_hits=helper.hits,free_fallbacks=helper.fallbacks,free_reasons=dict(helper.fallback_reasons))
        return np.c_[xyz,np.zeros(len(xyz))],meta
    return query


def voxel_planner(points,lo,hi,log):
    from scipy.spatial import cKDTree
    res=np.full(3,64);cell=(hi-lo)/res
    ids=np.stack(np.meshgrid(*[np.arange(64)]*3,indexing='ij'),axis=-1).reshape(-1,3)
    centers=lo+(ids+.5)*cell
    tree=cKDTree(points/AXES)
    distances,_=tree.query(centers/AXES)
    # Circumscribed cell padding; same observations as native GMMap. Unknown
    # has a finite-map optimistic policy for all arms; no safety claim.
    blocked=(distances<=1.+.5*np.linalg.norm(cell/AXES)).reshape(tuple(res))
    log.update(grid_bytes=blocked.nbytes,point_array_bytes=points.nbytes,occupied_cells=int(blocked.sum()))
    def query(start,goal):
        xyz=astar(blocked,lo,cell,start[:3],goal[:3])
        return (None if xyz is None else np.c_[xyz,np.zeros(len(xyz))]),dict(solver_success=xyz is not None)
    return query


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--method',choices=['voxel_astar','splat','splat_free','foci','foci_free'],required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--seeds',default='0,1,2');p.add_argument('--task-contract',action='store_true');a=p.parse_args()
    a.scene=a.scene.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'results.json').exists():raise FileExistsError('immutable completed output')
    os.chdir(a.out)
    packet=json.loads((a.scene/'tasks.json').read_text());manifest=json.loads((a.scene/'manifest.json').read_text())
    lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    with np.load(a.scene/'occupied_geometry.npz') as g:means,covs=g['means'],g['covariances']*4.
    with np.load(a.scene/'free_geometry.npz') as g:free=(g['means'],g['covariances'])
    if not a.method.endswith('_free'):free=None
    log=dict(method=a.method,scene=a.scene.name,protocol='ompl_derived_fixed_yaw_ellipsoid_v1',
             task_sha256=sha(a.scene/'tasks.json'),map_sha256=sha(a.scene/'map.gmmap'),
             source_sha256=manifest['source_sha256'],robot_axes=AXES.tolist(),goal_tolerance=.1,
             collision_tolerance=1e-6,validation_whitened_spacing=.08,
             repeated_tasks_not_independent=True,unknown_policy='optimistic_unobserved_common finite workspace',
             script_sha256=sha(SCRIPT),python=sys.version,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
             geometry=manifest,limit=a.limit,seeds=[int(x) for x in a.seeds.split(',')])
    log['task_contract']=a.task_contract
    from gmmapro.navigation import paper_task_contract,free_support_bias,native_free_seed
    log['adapter_hashes']={m.__name__:sha(m.__file__) for m in [paper_task_contract,free_support_bias,native_free_seed]}
    log['input_hashes']={name:sha(a.scene/name) for name in ['map.gmmap','tasks.json','occupied_geometry.npz','free_geometry.npz','mesh.npz']}
    rows=[];t=time.perf_counter();query=None;initialization_error=None
    try:
        if a.method=='voxel_astar':query=voxel_planner(np.load(a.scene/'observed_points.npz')['points'],lo,hi,log)
        elif a.method.startswith('splat'):query=splat_planner(means,covs,lo,hi,free,log,a.task_contract)
        else:query=foci_planner(means,covs,lo,hi,free,log,a.task_contract)
    except Exception as e:initialization_error=repr(e)
    log['build_s']=time.perf_counter()-t;save(a.out/'manifest.json',log)
    validator=MeshValidator(np.load(a.scene/'mesh.npz')['triangles'],lo,hi)
    def alarm(signum,frame):raise TimeoutError('30 second query budget')
    signal.signal(signal.SIGALRM,alarm)
    for seed in log['seeds']:
        np.random.seed(seed)
        for task in packet['seeds'][str(seed)][:a.limit]:
            row=dict(seed=seed,task=task['id'],kind=task['kind']);path=None;tick=time.perf_counter()
            try:
                if initialization_error:raise RuntimeError(initialization_error)
                signal.alarm(30)
                path,meta=query(np.array(task['start']),np.array(task['goal']))
                row.update(meta)
            except Exception as e:row.update(solver_success=False,error=repr(e))
            finally:signal.alarm(0)
            row['query_s']=time.perf_counter()-tick;t=time.perf_counter()
            row['validation']=validator.validate(path,task['start'],task['goal'])
            row['validation_s']=time.perf_counter()-t
            row['success']=bool(row.get('solver_success') and row['validation']['valid'])
            row['samples']=path.tolist() if path is not None else None
            rows.append(row)
            save(a.out/'progress.json',dict(manifest=log,rows=rows,complete=False))
            print(a.scene.name,a.method,seed,task['id'],row['success'],row.get('error',row['validation']['reason']),flush=True)
    save(a.out/'results.json',dict(manifest=log,rows=rows,complete=True,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


if __name__=='__main__':main()
