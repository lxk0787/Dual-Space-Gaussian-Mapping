#!/usr/bin/env python3
"""Frozen full matrix with one planner and independent representation/free axes."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np
from gmmapro.navigation.ompl_common import MeshValidator,save,sha
from gmmapro.navigation.paired_navigation import (NativeOccupancy,VoxelOccupancy,BodyOracle,
    lattice,local_edges,macro_proposals,accepted_macros,CommonPlanner)

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/data/external/navigation_benchmarks/splatplan-env/bin/python'


def worker(config,scene,out,library):
    source=Path(config['input_root'])/scene;out.mkdir(parents=True,exist_ok=True)
    packet=json.loads((source/'tasks.json').read_text());lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    axes=np.array(config['robot_axes']);nodes,shape,origin,cell=lattice(lo,hi,axes,config['search_resolution'])
    inputs={name:sha(source/name) for name in ['tasks.json','map.gmmap','observations.npz','free_geometry.npz','mesh.npz']}
    code={name:sha(ROOT/name) for name in ['src/gmmapro/navigation/paired_navigation.py','src/gmmapro/navigation/paired_astar.cpp','src/gmmapro/navigation/ompl_common.py','scripts/run-navigation-paired-axes.py']}
    manifest=dict(scene=scene,config=config,inputs=inputs,code=code,nodes_sha256=hashlib.sha256(nodes.tobytes()).hexdigest(),
        native_map_bytes=(source/'map.gmmap').stat().st_size,python=sys.version,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_manifest=json.loads((source/'manifest.json').read_text()))
    product=out/'results.json'
    if product.exists():
        old=json.loads(product.read_text())
        if old['manifest']['inputs']!=inputs or old['manifest']['code']!=code or old['manifest']['config']!=config:raise ValueError('immutable cache mismatch')
        return
    observations=np.load(source/'observations.npz');t=time.perf_counter()
    voxel=VoxelOccupancy.from_depth(observations['depth'],observations['poses'],lo,hi,config['voxel_resolution'],manifest['source_manifest']['native_config'])
    manifest['voxel_build_s']=time.perf_counter()-t
    np.save(out/'voxel_logodds.npy',voxel.logodds);np.savez_compressed(out/'voxel_logodds.npz',logodds=voxel.logodds)
    manifest['voxel_map_bytes']=(out/'voxel_logodds.npy').stat().st_size
    manifest['voxel_compressed_bytes']=(out/'voxel_logodds.npz').stat().st_size
    native=NativeOccupancy(source/'map.gmmap');free=np.load(source/'free_geometry.npz')
    validator=MeshValidator(np.load(source/'mesh.npz')['triangles'],lo,hi,axes)
    planners={};method_meta={};native_mask=None;native_local=None;native_oracle=None;proposals=None;proposal_build_s=0.
    for name in config['methods']:
        tick=time.perf_counter()
        if name in ['voxel_common','gmmap_common']:
            oracle=BodyOracle(voxel if name=='voxel_common' else native,lo,hi,axes,config['segment_sampling_step'])
            clear=oracle.clear(nodes);base=local_edges(shape,clear)
            if name=='gmmap_common':native_mask=clear;native_local=base;native_oracle=oracle
            additional=np.empty((0,2),int);proposed=0
        else:
            oracle=native_oracle;clear=native_mask;base=native_local
            if proposals is None:
                proposal_tick=time.perf_counter()
                proposals=macro_proposals(nodes,shape,origin,cell,clear,free['means'],free['covariances'],config['macro_source_limit'],config['macro_seed'])
                proposal_build_s=time.perf_counter()-proposal_tick
            candidate=proposals[0 if name=='gmmap_free' else 1];proposed=len(candidate)
            additional=accepted_macros(candidate,nodes,clear,oracle)
        planner=CommonPlanner(nodes,np.vstack([base,additional]),clear,oracle,library,cell,config['max_repairs'])
        planners[name]=planner
        mask_hash=hashlib.sha256(clear.tobytes()).hexdigest();local_hash=hashlib.sha256(base.tobytes()).hexdigest()
        elapsed=time.perf_counter()-tick
        total=elapsed if name in ['voxel_common','gmmap_common'] else method_meta['gmmap_common']['preprocess_s']+elapsed+(proposal_build_s if name=='gmmap_shuffled' else 0.)
        method_meta[name]=dict(preprocess_s=total,incremental_preprocess_s=elapsed,proposal_build_s=proposal_build_s if proposed else 0.,clear_nodes=int(clear.sum()),local_edges=len(base),macro_proposals=proposed,accepted_macro_edges=len(additional),
            collision_mask_sha256=mask_hash,local_graph_sha256=local_hash,search_edges=planner.graph.nnz,
            graph_bytes=planner.ptr.nbytes+planner.dst.nbytes+planner.weights.nbytes+nodes.nbytes)
    for name in ['gmmap_free','gmmap_shuffled']:
        if name not in method_meta:continue
        assert method_meta[name]['collision_mask_sha256']==method_meta['gmmap_common']['collision_mask_sha256']
        assert method_meta[name]['local_graph_sha256']==method_meta['gmmap_common']['local_graph_sha256']
        assert planners[name].oracle is planners['gmmap_common'].oracle
    with_macros='gmmap_shuffled' in method_meta
    if with_macros:assert method_meta['gmmap_free']['macro_proposals']==method_meta['gmmap_shuffled']['macro_proposals']
    # Stochastic control must use three actual proposal seeds, not repeat seed 0.
    shuffled={0:planners['gmmap_shuffled']} if with_macros else {}
    shuffled_meta={'0':dict(method_meta['gmmap_shuffled'])} if with_macros else {}
    for seed in (config['seeds'][1:] if with_macros else []):
        tick=time.perf_counter()
        _,candidate=macro_proposals(nodes,shape,origin,cell,native_mask,free['means'],free['covariances'],config['macro_source_limit'],config['macro_seed']+seed)
        generation_s=time.perf_counter()-tick
        additional=accepted_macros(candidate,nodes,native_mask,native_oracle)
        planner=CommonPlanner(nodes,np.vstack([native_local,additional]),native_mask,native_oracle,library,cell,config['max_repairs'])
        elapsed=time.perf_counter()-tick;shuffled[seed]=planner
        meta=dict(shuffled_meta['0']);meta.update(preprocess_s=method_meta['gmmap_common']['preprocess_s']+elapsed,
            incremental_preprocess_s=elapsed,proposal_build_s=generation_s,accepted_macro_edges=len(additional),search_edges=planner.graph.nnz,
            graph_bytes=planner.ptr.nbytes+planner.dst.nbytes+planner.weights.nbytes+nodes.nbytes)
        shuffled_meta[str(seed)]=meta
    if with_macros:
        method_meta['gmmap_shuffled']['per_seed']=shuffled_meta
        for key in ['preprocess_s','incremental_preprocess_s','proposal_build_s','accepted_macro_edges','search_edges','graph_bytes']:
            method_meta['gmmap_shuffled'][key]=float(np.mean([x[key] for x in shuffled_meta.values()]))
    manifest['methods']=method_meta;save(out/'manifest.json',manifest)
    rows=[]
    def alarm(*args):raise TimeoutError('outer query budget')
    signal.signal(signal.SIGALRM,alarm)
    # Rotate execution order, avoiding a systematic method-warmup advantage.
    methods=config['methods']
    for seed in config['seeds']:
        for task in packet['seeds'][str(seed)]:
            offset=(seed+task['id'])%len(methods)
            for name in methods[offset:]+methods[:offset]:
                start=np.array(task['start'][:3]);goal=np.array(task['goal'][:3]);path=None;row=dict(method=name,seed=seed,task=task['id'])
                tick=time.perf_counter()
                try:
                    signal.alarm(config['outer_query_budget_s'])
                    planner=shuffled[seed] if name=='gmmap_shuffled' else planners[name]
                    path,meta=planner.query(start,goal);row.update(meta)
                except Exception as e:row.update(status='exception',error=repr(e))
                finally:signal.alarm(0)
                row['query_s']=time.perf_counter()-tick;tick=time.perf_counter()
                validation=validator.validate(path,start,goal)
                row.update(validation=validation,validation_s=time.perf_counter()-tick,success=bool(path is not None and validation['valid']),samples=path.tolist() if path is not None else None)
                if path is not None:row['stretch']=validation['path_length']/float(np.linalg.norm(goal-start))
                rows.append(row)
            save(out/'progress.json',dict(manifest=manifest,rows=rows,complete=False))
            print(scene,seed,task['id'],[(r['method'],r['success']) for r in rows[-4:]],flush=True)
    save(product,dict(manifest=manifest,rows=rows,complete=True,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path,default=ROOT/'configs/navigation/paired_axes_v1.json');p.add_argument('--scene');p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    config=json.loads(a.config.read_text());root=a.root.resolve();root.mkdir(parents=True,exist_ok=True);library=root/'paired_astar.so'
    if a.scene:worker(config,a.scene,root/a.scene,library);return
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(ROOT/'src/gmmapro/navigation/paired_astar.cpp'),'-o',str(library)],check=True)
    save(root/'config.resolved.json',config)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    def run(scene):
        out=root/scene;out.mkdir(exist_ok=True);began=time.time()
        with (out/'worker.log').open('a') as log:
            cmd=[PYTHON,str(Path(__file__).resolve()),'--root',str(root),'--config',str(a.config.resolve()),'--scene',scene]
            job=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        row=dict(scene=scene,returncode=job.returncode,wall_s=time.time()-began,complete=(out/'results.json').exists())
        save(out/'job_status.json',row);return row
    status=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(run,s) for s in config['scenes']]):
            status.append(future.result());save(root/'matrix_status.json',status);print(status[-1],flush=True)


if __name__=='__main__':main()
