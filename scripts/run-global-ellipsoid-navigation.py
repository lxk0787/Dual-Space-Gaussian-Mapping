#!/usr/bin/env python3
"""Complete-map long-range controlled proposal ablation; no window stitching."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from gmmapro.navigation.global_roadmap import IndexedDualSpace,FixedNodeRoadmap
from gmmapro.navigation.task_sampling import distance_stratified_tasks

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('assets',ROOT/'scripts/navigation-assets.py')
assets=importlib.util.module_from_spec(spec);spec.loader.exec_module(assets)


def save(path,d):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def geometry(scene,out):
    if (out/'geometry.npz').exists():return
    from gmmapro.navigation.native_geometry import load_geometry_map,extract_components
    from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
    _,run=assets.source(scene);native=run/'maps/gmmap/map.gmmap'
    sensor=Path('/runs/outdoor-field-v1-full-20260929/sensors')/(scene+'-s0.json');job=json.loads(sensor.read_text())
    data=FieldDatasetAdapter(job['dataset'],'U18',out,'0',0,sensor_job=job).make_dataset(None)
    poses=np.array([data._world_from_camera[f][:3,3] for f in job['selected_frames']]);origin=poses[0].copy()
    native_map=load_geometry_map(native)
    arrays=dict(trajectory=poses-origin,origin=origin);rejected=0
    for name,occupied in [('occupied',True),('free',False)]:
        packet,invalid=extract_components(native_map,occupied,origin);rejected+=invalid
        arrays.update({name+'_'+key:value for key,value in packet.items()})
    np.savez_compressed(out/'geometry.npz',**arrays)
    save(out/'assets.json',dict(scene=scene,sources=[assets.record(native),assets.record(sensor)],
        geometry=assets.record(out/'geometry.npz'),non_spd_rejected=rejected,full_selected_frames=len(poses),
        trajectory_extent_m=np.ptp(poses,axis=0).tolist(),scope='entire saved map, not just trajectory crop'))


def proposals(space,trajectory,scene,config,seed,mode,target):
    rng=np.random.RandomState(seed);tick=time.perf_counter();points=[];tries=0
    half=np.full(3,config['corridor_horizontal_half_extent_m'])
    half[1 if scene.startswith('semantickitti') else 2]=config['corridor_vertical_half_extent_m']
    factors=np.linalg.cholesky(space.fq) if mode=='free_interior_prm' else None
    for _ in range(config['maximum_proposals']):
        tries+=1
        if factors is None:p=trajectory[rng.randint(len(trajectory))]+rng.uniform(-half,half)
        else:
            if not len(space.fc):break
            i=rng.randint(len(space.fc));v=rng.normal(size=3);v/=max(np.linalg.norm(v),1e-30)
            p=space.fc[i]+factors[i]@(v*rng.uniform()**(1/3))
        if space.edge_valid(p,p):points.append(p)
        if len(points)==target:break
    return np.array(points).reshape(-1,3),dict(proposed=tries,accepted=len(points),seconds=time.perf_counter()-tick,seed=seed,mode=mode)


def run(scene,root):
    out=root/scene;out.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'configs/navigation/outdoor_global_v1.json').read_text())
    if (out/'resolved_config.json').exists() and json.loads((out/'resolved_config.json').read_text())!=config:
        raise ValueError('existing run configuration differs; choose a new runs root')
    save(out/'resolved_config.json',config);geometry(scene,out)
    g=np.load(out/'geometry.npz');tick=time.perf_counter()
    space=IndexedDualSpace(g['occupied_means'],g['occupied_covariances']*config['sigma']**2,
        g['free_means'],g['free_covariances']*config['sigma']**2,np.diag(np.array(config['robot_semiaxes_m'])**2))
    setup=time.perf_counter()-tick
    print(json.dumps(dict(stage='loaded',scene=scene,occupied=len(space.oc),free_eroded=len(space.fc),setup_s=setup)),flush=True)
    if (out/'tasks.json').exists():tasks=json.loads((out/'tasks.json').read_text())['tasks']
    else:
        pool,meta=proposals(space,g['trajectory'],scene,config,config['endpoint_seed'],'corridor_uniform_prm',config['endpoint_pool'])
        tasks=[]
        for seed in config['seeds']:tasks+=distance_stratified_tasks(pool,seed,config['distance_bins_m'],config['tasks_per_bin'])
        save(out/'tasks.json',dict(pool=pool.tolist(),generation=meta,tasks=tasks,no_connectivity_filter=True))
    rows=[];builds=[]
    for seed in config['seeds']:
        nodes={};sampling={}
        for method in config['methods']:
            cache=out/('proposals-%s-s%d.npz'%(method,seed))
            if cache.exists():
                with np.load(cache) as z:nodes[method]=z['nodes'];sampling[method]=json.loads(str(z['metadata']))
            else:
                nodes[method],sampling[method]=proposals(space,g['trajectory'],scene,config,seed+100,method,config['nodes'])
                np.savez_compressed(cache,nodes=nodes[method],metadata=np.asarray(json.dumps(sampling[method])))
            print(json.dumps(dict(scene=scene,planning_seed=seed,stage='sampled',**sampling[method])),flush=True)
        count=min(len(p) for p in nodes.values())
        for method in config['methods']:
            tick=time.perf_counter();before=space.edge_checks
            graph=FixedNodeRoadmap(space,nodes[method][:count],config['neighbors'],config['maximum_edge_length_m'])
            edges=np.array([(i,j,w) for i,adj in enumerate(graph.adj) for j,w in adj]).reshape(-1,3)
            path=out/('%s-s%d.npz'%(method,seed));np.savez_compressed(path,nodes=graph.centers,edges=edges)
            builds.append(dict(seed=seed,method=method,nodes=count,build_s=time.perf_counter()-tick,
                graph_bytes=path.stat().st_size,edge_checks=space.edge_checks-before,sampling=sampling[method]))
            for task in [t for t in tasks if t['seed']==seed]:
                r=dict(task,method=method,success=False,path=[],planning_s=0.,reason=task['status'],path_length_m=None)
                if task['status']=='ready':
                    a,b=np.array(task['start']),np.array(task['goal']);result=graph.plan(a,b)
                    valid=result.success and all(space.edge_valid(x,y) for x,y in zip(result.path[:-1],result.path[1:]))
                    r.update(success=bool(valid),path=result.path.tolist(),planning_s=result.planning_s,reason=result.reason,
                        straight_distance_m=float(np.linalg.norm(a-b)),path_length_m=float(np.linalg.norm(np.diff(result.path,axis=0),axis=1).sum()) if valid else None)
                rows.append(r)
            save(out/'progress.json',dict(rows=rows,builds=builds,complete=False))
            print(json.dumps(dict(stage='planned',scene=scene,seed=seed,method=method,successes=sum(r['success'] for r in rows if r['seed']==seed and r['method']==method))),flush=True)
    save(out/'complete.json',dict(config=config,rows=rows,builds=builds,complete=True,setup_s=setup,
        map_components=dict(occupied=len(space.oc),raw_free=len(g['free_means']),body_eroded_free=len(space.fc)),
        independent_physical_collision_validation=False,scope=config['scope']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True)
    p.add_argument('--root',type=Path,default=Path('/runs/global-ellipsoid-navigation-20261013'))
    a=p.parse_args();run(a.scene,a.root)
