#!/usr/bin/env python3
"""Official Splat-Plan/SFC on author-published Stonehenge; immutable upstream.

The initial PLY is FOCI's processed Splat-Nav asset, not a claim of byte-identical
Splat-Nav trained checkpoints. Official normalized units are NOT meters.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import resource
from types import SimpleNamespace

import numpy as np
SCRIPT=Path(__file__).resolve()


def save(p,d):
    tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def run(args):
    import torch
    from plyfile import PlyData
    sys.path.insert(0,str(args.upstream))
    from ellipsoids.covariance_utils import compute_cov
    from splatplan.splatplan import SplatPlan
    from splatplan.spline_utils import SplinePlanner
    from SFC.corridor_utils import SafeFlightCorridor
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    else:
        # Official source contains unconditional CUDA timing fences; CPU-only
        # adaptation disables fences, not any geometry/optimizer operation.
        torch.cuda.synchronize=lambda *a,**kw:None
    torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    os.chdir(args.out) # Official failure mesh output must not touch the repository.
    if args.checkpoint:
        state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)['pipeline']
        get=lambda name:state['_model.gauss_params.'+name].detach().to(device)
        means=get('means');quats=get('quats');scales=torch.exp(get('scales'))
        colors=.5+.28209479177387814*get('features_dc');opacities=torch.sigmoid(get('opacities'))
        asset=args.checkpoint
    else:
        vertex=PlyData.read(str(args.ply))['vertex']
        tensor=lambda names:torch.tensor(np.column_stack([vertex[n] for n in names]),dtype=torch.float32,device=device)
        means=tensor(['x','y','z']);quats=tensor(['rot_0','rot_1','rot_2','rot_3'])
        scales=torch.exp(tensor(['scale_0','scale_1','scale_2']))
        colors=.5+.28209479177387814*tensor(['f_dc_0','f_dc_1','f_dc_2']);opacities=torch.sigmoid(tensor(['opacity']));asset=args.ply
    gs=SimpleNamespace(means=means,rots=quats,scales=scales,covs=compute_cov(quats,scales),
        covs_inv=compute_cov(quats,1/scales),colors=colors,opacities=opacities)
    robot=dict(radius=float(args.robot_radius),vmax=.1,amax=.1)
    tasks=None
    if args.task_file:
        tasks=json.loads(args.task_file.read_text())
        lo=np.asarray(tasks['bounds']['lo'],float); hi=np.asarray(tasks['bounds']['hi'],float)
        pad=float(args.bounds_pad)
        lower=lo-pad
        upper=hi+pad
    else:
        lower=np.array([-.5,-.5,0.]); upper=np.array([.5,.5,.3])
    env=dict(lower_bound=torch.tensor(lower,dtype=torch.float32,device=device),upper_bound=torch.tensor(upper,dtype=torch.float32,device=device),resolution=int(args.resolution))
    # Exact formulas/constants in run_splatplan.py: 100 includes both 0 and 2pi.
    t=np.linspace(0,2*np.pi,100);tz=10*np.linspace(0,2*np.pi,100);center=np.array([-.08,-.03,.05])
    if tasks:
        packet=tasks['seeds'][str(args.seed)]
        starts=np.asarray([x['start'][:3] for x in packet],float)
        goals=np.asarray([x['goal'][:3] for x in packet],float)
    else:
        starts=np.stack([.392*np.cos(t),.392*np.sin(t),.01*np.sin(tz)],1)+center
        goals=np.stack([.392*np.cos(t+np.pi),.392*np.sin(t+np.pi),.01*np.sin(tz+np.pi)],1)+center
    config=dict(asset='official Splat-Nav dense trained checkpoint' if args.checkpoint else 'FOCI-author processed Stonehenge from Splat-Nav',asset_path=str(asset),
        asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),units='official normalized scene units, no metric scale assumed',
        geometry_count=len(means),robot=robot,bounds=[env['lower_bound'].tolist(),env['upper_bound'].tolist()],resolution=int(args.resolution),
        starts=starts.tolist(),goals=goals.tolist(),seed=args.seed,method=args.method,device=str(device),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        upstream_commit=subprocess.check_output(['git','-C',str(args.upstream),'rev-parse','HEAD'],text=True).strip(),
        upstream_dirty=subprocess.check_output(['git','-C',str(args.upstream),'status','--porcelain'],text=True),
        free_seed=args.free_seed,free_seed_origin='common official configuration-space grid, not sensor-derived GMMap free evidence' if args.free_seed else None,
        loader_adapter='direct checkpoint/PLY tensor decode equivalent to GSplatLoader: exp(scales), normalized quaternion covariance, sigmoid opacity; no geometry filtering',
        script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest())
    config['environment']=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,threads=4,
        cpu_timing_adapter=device.type=='cpu',integration_commit=subprocess.check_output(['git','-C',str(SCRIPT.parent.parent),'rev-parse','HEAD'],text=True).strip())
    if args.native_free:
        config['native_free']=dict(path=str(args.native_free),sha256=hashlib.sha256(args.native_free.read_bytes()).hexdigest(),
            manifest=json.loads((args.native_free.parent/'manifest.json').read_text()),
            contract='native free proposals; unchanged official grid veto, collision sets, corridor and QP; fallback to official A*',
            max_edge_policy='max(0.15, 3*max(voxel_cell_size))')
    save(args.out/'resolved_config.json',config)
    tick=time.perf_counter();spline=SplinePlanner(spline_deg=6,device=device)
    if args.method=='splatplan':planner=SplatPlan(gs,robot,env,spline,device)
    else:planner=SafeFlightCorridor(gs,robot,env,spline,device,mode=int(args.method.split('-')[1]))
    torch.cuda.synchronize();build_s=time.perf_counter()-tick
    seed_helper=None;free_build_s=0.
    if args.native_free:
        if args.free_seed or args.method!='splatplan':raise ValueError('native-free is a separate Splat-Plan arm')
        from gmmapro.navigation.native_free_seed import NativeFreeSeed
        geometry=np.load(args.native_free);tick=time.perf_counter()
        cell_max=float(planner.gsplat_voxel.cell_sizes.detach().cpu().numpy().max())
        seed_helper=NativeFreeSeed(planner.gsplat_voxel,geometry['means'],geometry['covariances'],
                                   max_edge=max(0.15,3.0*cell_max))
        planner.gsplat_voxel.create_path=seed_helper
        free_build_s=time.perf_counter()-tick
        np.savez_compressed(args.out/'native_free_seed_nodes.npz',centers=seed_helper.centers)
    if args.free_seed:
        if args.method!='splatplan':raise ValueError('free-seed arm uses unchanged Splat-Plan only')
        from gmmapro.navigation.free_grid_seed import FreeGridSeed
        tick=time.perf_counter();seed_helper=FreeGridSeed(planner.gsplat_voxel)
        planner.gsplat_voxel.create_path=seed_helper
        free_build_s=time.perf_counter()-tick
        np.savez_compressed(args.out/'derived_free_spheres.npz',centers=seed_helper.centers,radii=seed_helper.radii)
    rows=[]
    for i,(a,b) in enumerate(zip(starts[:args.limit],goals[:args.limit])):
        torch.cuda.synchronize();tick=time.perf_counter()
        row=dict(trial=i,requested_start=a.tolist(),requested_goal=b.tolist(),feasible=False)
        hits_before=seed_helper.hits if seed_helper else 0
        try:
            result=planner.generate_path(torch.tensor(a,dtype=torch.float32,device=device),torch.tensor(b,dtype=torch.float32,device=device))
            row.update(result)
        except Exception as exc:
            row['failure']=type(exc).__name__+': '+str(exc)
            if args.native_free and seed_helper.hits>hits_before:
                row['free_seed_optimizer_failure']=row.pop('failure')
                planner.gsplat_voxel.create_path=seed_helper.original
                try:
                    row.update(planner.generate_path(torch.tensor(a,dtype=torch.float32,device=device),torch.tensor(b,dtype=torch.float32,device=device)))
                    row['optimizer_fallback']=True
                except Exception as fallback:
                    row['failure']=type(fallback).__name__+': '+str(fallback)
                finally:planner.gsplat_voxel.create_path=seed_helper
        torch.cuda.synchronize();row['wall_s']=time.perf_counter()-tick
        if row['feasible']:
            traj=np.asarray(row['traj']);xyz=traj[:,:3]
            row['path_length_scene_units']=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
            row['start_projection_error_scene_units']=float(np.linalg.norm(xyz[0]-a))
            row['goal_error_scene_units']=float(np.linalg.norm(xyz[-1]-b))
        rows.append(row)
        save(args.out/'results.json',dict(config=config,build_s=build_s,free_graph_build_s=free_build_s,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            free_seed_hits=seed_helper.hits if seed_helper else 0,free_seed_fallbacks=seed_helper.fallbacks if seed_helper else 0,
            free_seed_fallback_reasons=seed_helper.fallback_reasons if seed_helper else {},
            free_seed_candidate_count=seed_helper.candidate_count if seed_helper else 0,
            free_seed_edge_count=seed_helper.edge_count if seed_helper else 0,
            rows=rows,complete=len(rows)==args.limit,
            full_official_task_count=args.limit==100,independent_collision_validation=False))
        print(json.dumps(dict(trial=i,feasible=row['feasible'],seconds=row['wall_s'],failure=row.get('failure'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['splatplan','sfc-1','sfc-2'],default='splatplan')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--limit',type=int,default=100)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--upstream',type=Path,default=Path('/data/external/navigation_references/splatnav'))
    p.add_argument('--ply',type=Path,default=Path('/data/external/navigation_benchmarks/stonehenge/foci_official.ply'))
    p.add_argument('--checkpoint',type=Path);p.add_argument('--free-seed',action='store_true')
    p.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0')
    p.add_argument('--task-file',type=Path)
    p.add_argument('--robot-radius',type=float,default=.01)
    p.add_argument('--bounds-pad',type=float,default=.1)
    p.add_argument('--resolution',type=int,default=150)
    p.add_argument('--native-free',type=Path)
    a=p.parse_args();a.out=a.out.resolve();a.ply=a.ply.resolve();run(a)
