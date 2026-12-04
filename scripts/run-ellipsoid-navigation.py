#!/usr/bin/env python3
"""Matched frozen-map development benchmark; never sends commands to a robot."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.navigation.ellipsoid_planner import DualSpace,CertifiedFreeGraph,DualCertificateGraph,Roadmap

ROOT=Path(__file__).resolve().parents[1]
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
assets=module('navigation-assets');visual=module('run-ellipsoid-retrieval')


def sampled_path(path,step):
    if not len(path):return np.empty((0,3))
    return np.concatenate([a+(b-a)*np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/step))+1))[:,None]
                           for a,b in zip(path[:-1],path[1:])])


def benchmark(scene,root,config):
    out=root/scene;out.mkdir(parents=True,exist_ok=True)
    if not (out/'geometry.npz').exists():assets.prepare(scene,root,config)
    geo=np.load(out/'geometry.npz');source=json.loads((out/'assets.json').read_text())
    oq=geo['occupied_covariances']*config['occupied_sigma']**2
    fq=geo['free_covariances']*config['free_sigma']**2
    robot=np.diag(np.array(config['robot_semiaxes_m'])**2)
    factory=lambda:DualSpace(geo['occupied_means'],oq,geo['free_means'],fq,robot,revision=source['geometry']['sha256'],envelope=config['collision_outer_bound'])
    positions=geo['trajectory'][:,:3,3]
    # All planners use exactly the same known-free workspace. The PRM sampling
    # box contains the complete eroded free union, not just camera positions.
    bounds_space=factory();extent=np.sqrt(np.diagonal(bounds_space.fq,axis1=1,axis2=2))
    bounds=np.array([(bounds_space.fc-extent).min(0),(bounds_space.fc+extent).max(0)])
    supported=bounds_space.fc[bounds_space.contains_free(bounds_space.fc)]
    # Planning gets no GT. Evaluator is constructed separately and never changes paths.
    evaluator=None;gt_source=None
    if source['domain']=='indoor':
        from plyfile import PlyData
        path=Path('/data/ovi_cache/gt/replica')/scene/'gt_instance_mesh.ply'
        ply=PlyData.read(path);v=ply['vertex'];gt=np.column_stack([v[k] for k in ('x','y','z')])-geo['origin']
        evaluator=cKDTree(gt/np.array(config['robot_semiaxes_m']));gt_source=assets.record(path)
    records=[];builds=[];plotted=False
    for seed in config['planning_seeds']:
        rng=np.random.RandomState(seed);tasks=[]
        for family in config['query_families']:
            pool=positions if family=='trajectory' else supported;family_tasks=[]
            if len(pool)<2:raise ValueError('insufficient endpoints in '+family)
            for _ in range(10000):
                i,j=rng.choice(len(pool),2,replace=False);a,b=pool[i],pool[j]
                if np.linalg.norm(a-b)<config['minimum_endpoint_distance_m']:continue
                family_tasks.append(dict(start=a.tolist(),goal=b.tolist(),endpoint_pool_indices=[int(i),int(j)],query_family=family))
                if len(family_tasks)==config['queries_per_scene_seed']:break
            if len(family_tasks)!=config['queries_per_scene_seed']:raise ValueError('insufficient preregistered pairs in '+family)
            tasks.extend(family_tasks)
        (out/('tasks_seed'+str(seed)+'.json')).write_text(json.dumps(tasks,indent=2)+'\n')
        for method in ('uniform_prm','free_center_prm','certified_free_graph','dual_certificate_graph'):
            space=factory();tick=time.perf_counter()
            if method=='certified_free_graph':planner=CertifiedFreeGraph(space,config['roadmap_neighbors'],config['roadmap_nodes'])
            elif method=='dual_certificate_graph':planner=DualCertificateGraph(space,config['roadmap_neighbors'],config['roadmap_nodes'])
            else:planner=Roadmap(space,bounds,seed,config['roadmap_nodes'],config['roadmap_neighbors'],method=='free_center_prm')
            build_s=time.perf_counter()-tick
            nodes=len(planner.centers);edges=sum(len(x) for x in planner.adj)//2
            build=dict(scene=scene,method=method,seed=seed,build_s=build_s,nodes=nodes,edges=edges,
                       preprocessing_edge_checks=space.edge_checks,occupied_components=len(space.oc),eroded_free_components=len(space.fc),
                       bridge_edges=getattr(planner,'bridge_edges',0),sampling_bounds=bounds.tolist())
            # Actual deployment arrays: no Python getsizeof estimates.
            endpoints=np.array([(i,j) for i,aa in enumerate(planner.adj) for j,w in aa],np.int32).reshape(-1,2)
            weights=np.array([w for aa in planner.adj for j,w in aa],np.float64)
            extra={}
            if hasattr(planner,'q'):extra.update(shapes=planner.q,parent_ids=planner.parents,
                 portal_edges=np.array(list(planner.portals),np.int32).reshape(-1,2),portals=np.array(list(planner.portals.values())).reshape(-1,3))
            graphfile=out/('{}-seed{}.npz'.format(method,seed))
            np.savez_compressed(graphfile,centers=planner.centers,edges=endpoints,weights=weights,**extra)
            build['graph_serialized_bytes']=graphfile.stat().st_size;builds.append(build)
            for query,task in enumerate(tasks):
                a,b=np.array(task['start']),np.array(task['goal']);result=planner.plan(a,b)
                valid=result.success and all(space.edge_valid(x,y) for x,y in zip(result.path[:-1],result.path[1:]))
                samples=sampled_path(result.path,config['path_audit_step_m']) if valid else np.empty((0,3))
                gtclear=None;gt_success=None
                if evaluator is not None and valid:
                    d,_=evaluator.query(samples/np.array(config['robot_semiaxes_m']))
                    gtclear=float(d.min());gt_success=gtclear>1
                length=float(np.linalg.norm(np.diff(result.path,axis=0),axis=1).sum()) if valid else None
                row=dict(scene=scene,method=method,seed=seed,query=query,success=bool(valid),failure_reason=result.reason,
                         planning_s=result.planning_s,query_edge_checks=result.edge_checks,path_length_m=length,
                         euclidean_start_goal_m=float(np.linalg.norm(a-b)),
                         distance_to_goal_m=float(np.linalg.norm(result.path[-1]-b)) if valid else float(np.linalg.norm(a-b)),
                         path_stretch=length/np.linalg.norm(a-b) if valid else None,
                         gt_vertex_audit_success=gt_success,gt_vertex_min_robot_scaled_distance=gtclear,
                         path=result.path.tolist(),**task)
                records.append(row)
            print(json.dumps(dict(scene=scene,seed=seed,method=method,build_s=build_s,
                                 successes=sum(x['success'] for x in records if x['seed']==seed and x['method']==method))),flush=True)
    payload=dict(schema='navigation_development_v2',scene=scene,config=config,records=records,preprocessing=builds,
                 endpoint_pool_counts=dict(trajectory=len(positions),supported_free_centers=len(supported)),
                 sources=[assets.record(out/'geometry.npz')],independent_geometry_source=gt_source,
                 limitations=['fixed-orientation holonomic robot, no control simulation',
                   'occupied 2-sigma bounded-set certificate is not calibrated occupancy probability',
                   'known-free union coverage is relative to native GMM, not guaranteed physical free space',
                   'indoor independent check uses dense GT vertices sampled along path, not a continuous triangle-mesh guarantee',
                   'outdoor lacks independent geometry collision validation in this first local pilot',
                   'four development maps, outdoor prefix-local crops, not full-sequence navigation benchmarks'])
    (out/'navigation.json').write_text(json.dumps(payload,indent=2)+'\n')
    plot(scene,geo,records,out)
    return payload


def plot(scene,geo,records,out):
    # Show first common valid task when possible; disclose task selection.
    keys=sorted({(r['seed'],r['query']) for r in records if r['success']})
    key=keys[0] if keys else (0,0)
    selected=[r for r in records if (r['seed'],r['query'])==key]
    axes=(0,2) if scene.startswith('semantickitti') else (0,1)
    fig,ax=plt.subplots(2,2,figsize=(14,11));palette=dict(uniform_prm='#277da8',free_center_prm='#f8961e',certified_free_graph='#8d5cb0',dual_certificate_graph='#d62828')
    for kind,col in [('occupied','#606060'),('free','#69a8b2')]:
        m,q=geo[kind+'_means'],geo[kind+'_covariances'];stride=max(1,len(m)//900)
        for c,s in zip(m[::stride],q[::stride]):visual.ellipse(ax[0,0],c,s,col,axes,alpha=.25)
    ax[0,0].autoscale_view()
    for r in selected:
        path=np.array(r['path'])
        if r['success']:ax[0,0].plot(path[:,axes[0]],path[:,axes[1]],color=palette[r['method']],lw=2,label=r['method'])
    for name,marker in [('start','o'),('goal','*')]:
        p=np.array(selected[0][name]);ax[0,0].scatter(p[axes[0]],p[axes[1]],s=90,c='black',marker=marker)
    ax[0,0].legend(fontsize=7);ax[0,0].set_aspect('equal');ax[0,0].set_title('First task with any valid path: seed {}, query {}'.format(*key))
    methods=list(palette)
    for axis,field,title in [(ax[0,1],'success','All-request success rate'),(ax[1,0],'planning_s','Mean query latency [s]'),(ax[1,1],'path_length_m','Success-only path length [m]')]:
        values=[]
        for method in methods:
            vals=[float(r[field]) for r in records if r['method']==method and r[field] is not None]
            values.append(np.mean(vals) if vals else np.nan)
        axis.bar(range(len(methods)),values,color=[palette[m] for m in methods]);axis.set_xticks(range(len(methods)));axis.set_xticklabels(methods,rotation=15,fontsize=8);axis.set_title(title)
    fig.suptitle(scene+' | matched geometry / body / endpoints / continuous collision checks');fig.tight_layout();fig.savefig(out/'navigation.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--root',type=Path,default=Path('/runs/navigation-v3-20261010'))
    a=p.parse_args();config=json.loads((ROOT/'configs/navigation/free_space_v1.json').read_text());benchmark(a.scene,a.root,config)
