#!/usr/bin/env python3
"""Re-select outdoor endpoints without using a planner to select easy tasks."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.navigation.ellipsoid_planner import DualSpace, Roadmap, DualCertificateGraph
from gmmapro.navigation.task_sampling import distance_stratified_tasks, trajectory_quantile_indices

ROOT=Path(__file__).resolve().parents[1]


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


assets=module('navigation-assets')
visual=module('run-ellipsoid-retrieval')


def save(path, data):
    tmp=Path(str(path)+'.%d.tmp'%os.getpid())
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


class WorkspaceSpace(DualSpace):
    def __init__(self,*args,bounds,**kwargs):
        super().__init__(*args,**kwargs);self.bounds=np.array(bounds,float)

    def inside(self,p):
        return bool(np.all(np.asarray(p)>=self.bounds[0]) and np.all(np.asarray(p)<=self.bounds[1]))

    def edge_valid(self,a,b,require_free=True):
        # Convex box: endpoints inside imply the entire segment stays inside.
        if not self.inside(a) or not self.inside(b):return False
        return super().edge_valid(a,b,require_free)

    def certify_cells(self):
        centers,q,parents=super().certify_cells()
        keep=np.all((centers>=self.bounds[0])&(centers<=self.bounds[1]),axis=1)
        return centers[keep],q[keep],parents[keep]


def prepare(scene, root, config):
    from gmmapro.backends.gmmap_instance import GMMapInstanceBackend,AssociationConfig
    from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
    task,run=assets.source(scene)
    assert task['domain']=='outdoor'
    sensor=Path('/runs/outdoor-field-v1-full-20260929/sensors')/(scene+'-s0.json')
    job=json.loads(sensor.read_text())
    data=FieldDatasetAdapter(job['dataset'],'U18',root,'0',0,sensor_job=job).make_dataset(None)
    frames=job['selected_frames'];poses=np.array([data._world_from_camera[f] for f in frames])
    indices=trajectory_quantile_indices(poses[:,:3,3],config['region_arc_length_quantiles'])
    native=run/'maps/gmmap/map.gmmap'
    backend=GMMapInstanceBackend.from_saved_native_map(str(native),config=AssociationConfig())
    sources=[assets.record(native),assets.record(sensor)]
    vertical=1 if scene.startswith('semantickitti') else 2
    for region,index in enumerate(indices):
        out=root/scene/('region-%d'%region);out.mkdir(parents=True,exist_ok=True)
        if (out/'geometry.npz').exists():
            manifest=json.loads((out/'assets.json').read_text())
            assert manifest['config']==config and manifest['sources']==sources
            continue
        center=poses[index,:3,3]
        half=np.full(3,config['workspace_horizontal_half_extent_m']);half[vertical]=config['workspace_vertical_half_extent_m']
        lo,hi=center-half,center+half;arrays={};rejected=0
        # Include obstacle support beyond workspace by body-radius padding.
        pad=max(config['robot_semiaxes_m'])
        for name,occupied in [('occupied',True),('free',False)]:
            parts=[backend._component_from_native(x) for x in backend._map.query_components((lo-pad).astype(np.float32),(hi+pad).astype(np.float32),occupied)]
            valid=[]
            for p in parts:
                assert p.is_free!=occupied
                if np.isfinite(p.covariance_xyz).all() and np.linalg.eigvalsh(p.covariance_xyz).min()>0:valid.append(p)
                else:rejected+=1
            valid.sort(key=lambda p:p.component_id)
            arrays[name+'_means']=np.array([p.mean_xyz-center for p in valid]).reshape(-1,3)
            arrays[name+'_covariances']=np.array([p.covariance_xyz for p in valid]).reshape(-1,3,3)
            arrays[name+'_ids']=np.array([p.component_id for p in valid],np.uint64)
        arrays.update(origin=center,bounds=np.array([-half,half]))
        np.savez_compressed(out/'geometry.npz',**arrays)
        save(out/'assets.json',dict(scene=scene,region=region,arc_quantile=config['region_arc_length_quantiles'][region],
            frame_id=frames[index],config=config,sources=sources,geometry=assets.record(out/'geometry.npz'),
            rejected_non_spd=rejected,selection='arc-length only; no success-based selection',
            query_padding_m=pad,robot='fixed-world-orientation translating ellipsoid; no dynamics'))
        print(json.dumps(dict(stage='prepared',scene=scene,region=region,occupied=len(arrays['occupied_ids']),free=len(arrays['free_ids']))),flush=True)


def run_region(scene,region,root,config):
    out=root/scene/('region-%d'%region)
    if (out/'complete.json').exists():return
    geo=np.load(out/'geometry.npz');bounds=geo['bounds'];robot=np.diag(np.array(config['robot_semiaxes_m'])**2)
    def factory():
        return WorkspaceSpace(geo['occupied_means'],geo['occupied_covariances']*config['occupied_sigma']**2,
            geo['free_means'],geo['free_covariances']*config['free_sigma']**2,robot,bounds=bounds,
            revision=assets.record(out/'geometry.npz')['sha256'],envelope=config['collision_outer_bound'])
    shared=factory();rng=np.random.RandomState(config['endpoint_pool_seed']+region)
    tick=time.perf_counter();pool=[];attempted=0
    for point in rng.uniform(bounds[0],bounds[1],size=(config['endpoint_max_proposals'],3)):
        attempted+=1
        if shared.edge_valid(point,point):pool.append(point)
        if len(pool)>=config['endpoint_pool_target']:break
    pool=np.asarray(pool).reshape(-1,3)
    save(out/'endpoints.json',dict(points=pool.tolist(),attempted=attempted,accepted=len(pool),seconds=time.perf_counter()-tick,
        checks='common frozen occupied/body/known-free test; no graph connectivity',seed=config['endpoint_pool_seed']+region))
    tasks=[]
    for seed in config['planning_seeds']:
        tasks+=distance_stratified_tasks(pool,seed,config['distance_bins_m'],config['queries_per_distance_bin_seed'])
    save(out/'tasks.json',tasks)
    print(json.dumps(dict(stage='endpoints',scene=scene,region=region,accepted=len(pool),attempted=attempted)),flush=True)
    records=[];builds=[]
    for seed in config['planning_seeds']:
        for method in config['methods']:
            space=factory();tick=time.perf_counter()
            if any(t['status']=='ready' for t in tasks):
                planner=DualCertificateGraph(space,config['roadmap_neighbors'],config['roadmap_nodes']) if method=='dual_certificate_graph' else Roadmap(
                    space,bounds,seed,config['roadmap_nodes'],config['roadmap_neighbors'],method=='free_center_prm')
            else:planner=None
            build_s=time.perf_counter()-tick
            if planner is not None:
                edges=np.array([(i,j,w) for i,adj in enumerate(planner.adj) for j,w in adj]).reshape(-1,3)
                extra={}
                if hasattr(planner,'q'):
                    extra=dict(shapes=planner.q,parents=planner.parents,
                        portal_edges=np.array(list(planner.portals),int).reshape(-1,2),portals=np.array(list(planner.portals.values())).reshape(-1,3))
                np.savez_compressed(out/(method+'-s%d.npz'%seed),centers=planner.centers,edges=edges,**extra)
            builds.append(dict(seed=seed,method=method,seconds=build_s,nodes=len(planner.centers) if planner else 0,
                edge_checks=space.edge_checks,graph_bytes=(out/(method+'-s%d.npz'%seed)).stat().st_size if planner else 0))
            for t in [t for t in tasks if t['seed']==seed]:
                row=dict(t,scene=scene,region=region,method=method,success=False,reason=t['status'],planning_s=0.,path=[],path_length_m=None)
                if t['status']=='ready':
                    result=planner.plan(np.array(t['start']),np.array(t['goal']))
                    valid=result.success and all(space.edge_valid(a,b) for a,b in zip(result.path[:-1],result.path[1:]))
                    row.update(success=bool(valid),reason=result.reason if valid or not result.success else 'validation_failed',
                        planning_s=result.planning_s,edge_checks=result.edge_checks,path=result.path.tolist(),
                        path_length_m=float(np.linalg.norm(np.diff(result.path,axis=0),axis=1).sum()) if valid else None)
                records.append(row)
            save(out/'progress.json',dict(records=records,builds=builds))
            print(json.dumps(dict(stage='planned',scene=scene,region=region,seed=seed,method=method,build_s=build_s,
                successes=sum(r['success'] for r in records if r['method']==method and r['seed']==seed))),flush=True)
    save(out/'complete.json',dict(config=config,records=records,builds=builds,
        limitations=['representation-relative continuous checks only; no independent physical collision GT',
                     'matched tasks, not official Splat-Plan or FOCI baselines','no dynamics; not road-vehicle navigation']))
    plot(out,scene,region,geo,records)


def plot(out,scene,region,geo,records):
    axes=(0,2) if scene.startswith('semantickitti') else (0,1)
    fig,ax=plt.subplots(figsize=(10,8))
    for kind,color in [('free','#5fa6b0'),('occupied','#777777')]:
        m,c=geo[kind+'_means'],geo[kind+'_covariances'];step=max(1,len(m)//600)
        for center,cov in zip(m[::step],c[::step]):visual.ellipse(ax,center,cov,color,axes,alpha=.2)
    # Display first success of each method, not the prettiest or longest path.
    for method,color in [('uniform_prm','#277da8'),('free_center_prm','#f8961e'),('dual_certificate_graph','#d62828')]:
        r=next((r for r in records if r['method']==method and r['success']),None)
        if r:
            p=np.array(r['path']);ax.plot(p[:,axes[0]],p[:,axes[1]],color=color,lw=2,label=method+' seed%d q%d'%(r['seed'],r['query']))
            ax.scatter(p[[0,-1],axes[0]],p[[0,-1],axes[1]],c=color,s=25)
    ax.set_xlim(*geo['bounds'][:,axes[0]]);ax.set_ylim(*geo['bounds'][:,axes[1]])
    if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    ax.set_aspect('equal');ax.set_xlabel('local axis %d [m]'%axes[0]);ax.set_ylabel('local axis %d [m]'%axes[1])
    ax.set_title(scene+' region %d | first successful task per method (different tasks)\noccupied gray, free cyan; failures retained in JSON'%region)
    fig.tight_layout();fig.savefig(out/'paths.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True)
    p.add_argument('--root',type=Path,default=Path('/runs/outdoor-shared-endpoints-20261013'))
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'configs/navigation/outdoor_shared_endpoints_v1.json').read_text())
    save(a.root/'resolved_config.json',config)
    prepare(a.scene,a.root,config)
    for region in range(len(config['region_arc_length_quantiles'])):run_region(a.scene,region,a.root,config)
