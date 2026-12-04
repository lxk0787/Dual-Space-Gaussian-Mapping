#!/usr/bin/env python3
"""Frozen, resumable ground/semantic development; reuse geometry and retrieval.

Preparation never reads reference triangles for planning/goal selection.
Evaluation loads triangles only after fixing tasks and planning inputs.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from gmmapro.navigation.ground_domain import BodyFrame,ContinuousSphereCheck,GroundSupport,GroundRoadmap
from gmmapro.navigation.ompl_common import save,sha,MeshValidator

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/navigation/ground_semantic_v1.json'


def read(p):return json.loads(Path(p).read_text())


def code_hashes():
    files=['scripts/run-ground-semantic-navigation.py','src/gmmapro/navigation/ground_domain.py',
        'src/gmmapro/navigation/ground_splat.py','src/gmmapro/navigation/foci_gmmap.py',
        'src/gmmapro/navigation/certified_free.py','src/gmmapro/navigation/ompl_common.py']
    return {x:sha(ROOT/x) for x in files}


def support_and_graph(source,cfg,sigma=2.):
    meta=read(source/'manifest.json');scale=meta['scale'];origin=np.array(meta['offset'])
    obs=np.load(source/'observed_points.npz')['points'][::8]/scale+origin
    support=GroundSupport(obs,height=cfg['body_height_m'],support_radius=cfg['support_radius_m'])
    body=BodyFrame(cfg['body_axes_m']);g=np.load(source/'occupied_geometry.npz');f=np.load(source/'free_geometry.npz')
    means=g['means']/scale+origin;cov=g['covariances']/scale**2*sigma**2
    free=(body.points(f['means']/scale+origin),body.covariances(f['covariances']/scale**2),f['component_ids'])
    m,q=body.points(means),body.covariances(cov)
    bounds=read(source/'tasks.json')['bounds'];lo=np.array(bounds['lo'])/scale+origin;hi=np.array(bounds['hi'])/scale+origin
    collision=ContinuousSphereCheck(m,q)
    roadmap=GroundRoadmap(support,body,collision,lo,hi,spacing=cfg['ground_spacing_m'])
    return support,body,roadmap,m,q,free,lo,hi


def prepare(a,cfg):
    source=Path('/runs/foci-gmmap-inputs-v1/scenes')/a.scene;out=a.root/a.scene;out.mkdir(parents=True,exist_ok=True)
    contract=dict(config_sha256=sha(CONFIG),code=code_hashes(),source={k:sha(source/k) for k in ['map.gmmap','observed_points.npz','occupied_geometry.npz','free_geometry.npz','manifest.json']})
    if (out/'tasks.json').exists():
        assert read(out/'tasks.json')['contract']==contract;return
    support,body,roadmap,m,q,free,lo,hi=support_and_graph(source,cfg)
    tasks=[];targets={};references={};scene=a.scene
    if scene.startswith('Replica_'):
        short=scene.removeprefix('Replica_') if hasattr(scene,'removeprefix') else scene[len('Replica_'):]
        old=Path('/runs/navigation-v3-20261010')/short
        retrieval=read(old/'retrieval.json');bankpath=Path(retrieval['provenance']['object_table']['path'])
        assert sha(bankpath)==retrieval['provenance']['object_table']['sha256']
        from gmmapro.navigation.retrieval import rank_objects
        from gmmapro.evaluation.gmm_compression import load_model,_covariances_from_records
        modelpath=bankpath.parent/'lineage_instance_gmm.bin';model=load_model(modelpath)
        bank=np.load(bankpath);features=np.load(old/'query_features.npz')['text'];records=model.records
        poses=np.loadtxt('/data/Replica/'+short+'/traj.txt').reshape(-1,4,4)[::10]
        references=dict(retrieval=dict(path=str(old/'retrieval.json'),sha256=sha(old/'retrieval.json')),
            features=dict(path=str(old/'query_features.npz'),sha256=sha(old/'query_features.npz')),
            object_table=dict(path=str(bankpath),sha256=sha(bankpath)),object_gmm=dict(path=str(modelpath),sha256=sha(modelpath)),
            poses=dict(path='/data/Replica/'+short+'/traj.txt',sha256=sha('/data/Replica/'+short+'/traj.txt')))
        queries=[]
        for qi,entry in enumerate(retrieval['queries']):
            rank=rank_objects(bank['instance_ids'],bank['semantic_embeddings'],features[qi],top_k=3,eligible=np.isin(bank['instance_ids'],records['label']))
            assert rank[0]['object_id']==entry['rankings'][0]['object_id']
            oid=rank[0]['object_id'];part=records[records['label']==oid]
            means=part['mean'].astype(float);cov=_covariances_from_records(part)
            # Fixed deterministic surface directions, no GT or re-fitting.
            z=1-2*(np.arange(32)+.5)/32;theta=np.arange(32)*np.pi*(3-np.sqrt(5))
            sphere=np.c_[np.sqrt(1-z*z)*np.cos(theta),np.sqrt(1-z*z)*np.sin(theta),z]
            target=(means[:,None,:]+np.einsum('nij,kj->nki',np.linalg.cholesky(cov)*2,sphere)).reshape(-1,3)
            targets[str(qi)]=dict(means=means.tolist(),covariances=cov.tolist(),points=target.tolist())
            queries.append(dict(query=entry['query'],object_id=oid,ranking=rank,rgb_frame=entry.get('rgb_frame'),target_key=str(qi)))
        start_candidates=[]
        for pose_index in range(len(poses)):
            camera=poses[pose_index,:3,3].copy();camera[2]=support.z
            if len(roadmap.valid_ids):
                dist=np.linalg.norm(roadmap.world[roadmap.valid_ids,:2]-camera[:2],axis=1);i=roadmap.valid_ids[np.argmin(dist)]
                start_candidates.append((roadmap.world[i],float(dist.min()),pose_index*10))
            else:start_candidates.append((camera,None,pose_index*10))
    else:
        valid=roadmap.world[roadmap.valid_ids]
        queries=[dict(query=None,object_id=None,target_key=str(i)) for i in range(4)]
        start_candidates=[(valid[int(f*(len(valid)-1))],0.,None) for f in [.1,.6]] if len(valid) else [(np.r_[lo[:2]+1,support.z],None,None)]*2
        for i,fraction in enumerate([.2,.4,.7,.9]):
            target=valid[int(fraction*(len(valid)-1))] if len(valid) else np.r_[hi[:2]-1,support.z]
            targets[str(i)]=dict(points=[target.tolist()],means=[target.tolist()],covariances=[(np.eye(3)*.01).tolist()])
    for query in queries:
        target=np.array(targets[query['target_key']]['points']);valid=roadmap.world[roadmap.valid_ids]
        if scene.startswith('Replica_'):
            distances=cKDTree(target[:,:2]).query(valid[:,:2])[0] if len(valid) else np.array([])
            ok=(distances>=cfg['goal_standoff_m'][0])&(distances<=cfg['goal_standoff_m'][1])
            candidates=np.flatnonzero(ok)
            if len(candidates):
                chosen=candidates[np.argmin(np.abs(distances[candidates]-cfg['goal_preferred_standoff_m']))]
                goal=valid[chosen];goal_error=None
            else:goal=np.r_[target[:,:2].mean(0),support.z];goal_error='no_supported_object_approach'
        else:goal=target[0];goal_error=None
        eligible=[s for s in start_candidates if s[1] is not None and s[1]<=.75 and np.linalg.norm(s[0]-goal)>=cfg['start_minimum_goal_distance_m']]
        selected=[eligible[0],eligible[len(eligible)//2]] if eligible else [start_candidates[0]]*2
        for start,displacement,frame in selected:
            failure=goal_error
            if displacement is None or displacement>.75:failure=failure or 'no_nearby_interior_ground_start'
            if np.linalg.norm(goal-start)<.5:failure=failure or 'start_already_near_goal'
            tasks.append(dict(task=len(tasks),**query,start=start.tolist(),goal=goal.tolist(),start_camera_frame=frame,
                start_ground_projection_shift_m=displacement,setup_failure=failure,
                goal_selection='fixed top-1 retrieval; nearest preferred standoff on supported free nodes; NO connectivity filtering'))
    save(out/'targets.json',targets)
    save(out/'tasks.json',dict(contract=contract,scene=scene,tasks=tasks,references=references,
        support=dict(floor_z=support.floor,body_z=support.z,points=len(support.points),valid_nodes=int(roadmap.valid.sum()),nodes=len(roadmap.points)),
        bounds=dict(lo=lo.tolist(),hi=hi.tolist()),source=str(source),semantic_correctness_evaluated=False))
    print(scene,'tasks',len(tasks),'valid floor nodes',roadmap.valid.sum(),'setup failures',sum(x['setup_failure'] is not None for x in tasks),flush=True)


def worker(a,cfg):
    folder=a.root/a.scene;packet=read(folder/'tasks.json');source=Path(packet['source'])
    out=folder/a.method/('seed-'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
    contract=dict(code=code_hashes(),tasks_sha256=sha(folder/'tasks.json'),config_sha256=sha(CONFIG),method=a.method,seed=a.seed)
    if (out/'results.json').exists():
        old=read(out/'results.json');assert old['complete'] and old['contract']==contract;return
    tick=time.perf_counter();sigma=1.5 if a.method=='ground_astar_1p5sigma' else 2.
    support,body,roadmap,m,q,free,lo,hi=support_and_graph(source,cfg,sigma)
    log=dict(body_axes=body.axes.tolist(),ground_z=support.z,sigma=sigma,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        python=sys.version,code=contract['code'],source=str(source),method=a.method,seed=a.seed,
        environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines(),
        upstream={name:subprocess.check_output(['git','-C','/data/external/navigation_references/'+name,'rev-parse','HEAD'],text=True).strip() for name in ['splatnav','foci']})
    planner=None;init_error=None
    os.chdir(out)
    try:
        if a.method.startswith('splat'):
            from gmmapro.navigation.ground_splat import GroundSplatPlanner
            planner=GroundSplatPlanner(a.method,roadmap,m,q,free,body.points(lo),body.points(hi))
        elif a.method.startswith('foci'):
            from gmmapro.navigation.foci_gmmap import FociGmmapPlanner
            import torch
            np.random.seed(a.seed);torch.manual_seed(a.seed)
            planner=FociGmmapPlanner('foci_common' if a.method=='foci_ground' else 'foci_free_hull',m,q,free,body.points(lo),body.points(hi),log,
                ground_initializer=roadmap,ground_z=body.points([0,0,support.z])[2])
    except Exception as e:init_error=repr(e)
    log['build_s']=time.perf_counter()-tick;log['initialization_error']=init_error
    meta=read(source/'manifest.json');tri=np.load(source/'mesh.npz')['triangles']/meta['scale']+meta['offset']
    validator=MeshValidator(tri,lo,hi,axes=body.axes)
    def timeout(*_):raise TimeoutError('ground query 40s budget')
    signal.signal(signal.SIGALRM,timeout);rows=[]
    for task in packet['tasks']:
        path=None;row=dict(task=task['task'],seed=a.seed,query=task['query'],object_id=task['object_id']);tick=time.perf_counter()
        roadmap.edge_cache.clear();roadmap.atlas=None
        try:
            if task['setup_failure']:raise ValueError(task['setup_failure'])
            if init_error:raise RuntimeError(init_error)
            start,goal=body.points(task['start']),body.points(task['goal']);signal.alarm(cfg['query_timeout_s'])
            if planner:result,details=planner.query(start,goal)
            else:result,details=roadmap.route(start,goal),dict(solver_success=True)
            path=body.world(result[:,:3]);row.update(details)
        except Exception as e:row.update(solver_success=False,error=repr(e))
        finally:signal.alarm(0)
        row['query_s']=time.perf_counter()-tick;tick=time.perf_counter()
        validation=validator.validate(path,np.array(task['start']),np.array(task['goal']),goal_tolerance=.1)
        ground_ok=path is not None and all(support.segment(x,y) for x,y in zip(path[:-1],path[1:]))
        # Independent native-model check, in addition to reference-surface check.
        model_ok=path is not None and all(roadmap.collision(body.points(x),body.points(y)) for x,y in zip(path[:-1],path[1:]))
        validation.update(ground_supported=bool(ground_ok),native_model_clear=bool(model_ok))
        row.update(validation=validation,validation_s=time.perf_counter()-tick,
            success=bool(row.get('solver_success') and validation['valid'] and ground_ok and model_ok),
            samples=path.tolist() if path is not None and np.isfinite(path).all() else None)
        rows.append(row);save(out/'progress.json',dict(contract=contract,manifest=log,rows=rows,complete=False))
        print(a.scene,a.method,a.seed,task['task'],row['success'],row.get('error',validation['reason']),flush=True)
    save(out/'results.json',dict(contract=contract,manifest=log,rows=rows,complete=True,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/ground-semantic-v2-20261026'))
    p.add_argument('--scene',required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--method');p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();a.root=a.root.resolve();cfg=read(CONFIG)
    if a.prepare:prepare(a,cfg)
    else:worker(a,cfg)


if __name__=='__main__':main()
