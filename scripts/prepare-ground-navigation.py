#!/usr/bin/env python3
"""Freeze larger ground-only solids and non-straight physical-feasible tasks."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import dijkstra
from gmmapro.navigation.ground_benchmark import catalog,construct,physical_reference_graph,segment_clear,domain_from_packet,RADIUS,HEIGHT
from gmmapro.navigation.se3_planner import SE3MeshValidator
from gmmapro.navigation.ompl_common import save,sha

REPO=Path(__file__).resolve().parents[1]

def snapped(p):return (np.rint(np.asarray(p)/.1-.5)+.5)*.1

def reference_path(points,graph,start,goal,meta):
    src=int(np.argmin(np.linalg.norm(points-start[:2],axis=1)));dst=int(np.argmin(np.linalg.norm(points-goal[:2],axis=1)))
    distances,pre=dijkstra(graph,indices=src,return_predecessors=True)
    if not np.isfinite(distances[dst]):return None
    ids=[dst]
    while ids[-1]!=src:ids.append(int(pre[ids[-1]]))
    xy=points[ids[::-1]];out=[xy[0]];anchor=0
    for i in range(2,len(xy)):
        if not segment_clear(xy[anchor],xy[i],meta):out.append(xy[i-1]);anchor=i-1
    out.append(xy[-1]);out=np.array(out)
    return np.c_[out,np.full(len(out),HEIGHT),np.tile([0,0,0,1],(len(out),1))]

def prepare(root):
    for spec in catalog():
        out=root/'inputs'/spec['scene'];out.mkdir(parents=True,exist_ok=True)
        contract=dict(generator_sha256=sha(__file__),geometry_sha256=sha(REPO/'src/gmmapro/navigation/ground_benchmark.py'),spec=spec)
        tri,lo,hi,meta=construct(spec)
        if (out/'manifest.json').exists():
            previous=json.loads((out/'manifest.json').read_text())
            assert previous['contract']['spec']==spec
            assert np.array_equal(np.load(out/'mesh.npz')['triangles'],tri) and json.loads((out/'geometry.json').read_text())==meta
            assert sha(out/'mesh.npz')==previous['mesh_sha256'] and sha(out/'tasks.json')==previous['tasks_sha256']
            continue # frozen input reuse, retaining its original generator provenance
        tick=time.perf_counter()
        packet=dict(bounds=dict(lo=lo.tolist(),hi=hi.tolist()),body_axes=[RADIUS]*3,radius_m=RADIUS,
            difficulty=spec['difficulty'],family=spec['family'],units='metres',ground_height_m=HEIGHT,
            support_regions=meta.get('support_regions'),grid_m=.1,task_kind='ground_two_storey' if spec.get('stair_kind') else 'flat_ground',
            endpoint_rule='distinct grid-aligned endpoint pairs, independent physical feasibility and direct-path obstruction before mapping')
        domain=domain_from_packet(packet);mesh=SE3MeshValidator(tri,domain.body,lo,hi)
        rng=np.random.default_rng(19370+spec['family_id']);tasks=[];audit=[];keys=set();attempts=0
        if not spec.get('stair_kind'):points,clear,graph,shape=physical_reference_graph(meta)
        while len(tasks)<10 and attempts<200:
            attempts+=1
            if spec.get('stair_kind'):
                witness=np.c_[np.array(meta['route_centers']),np.tile([0,0,0,1],(len(meta['route_centers']),1))]
                a,b=witness[0].copy(),witness[-1].copy();a[:2]=snapped(a[:2]+rng.uniform(-.20,.20,2));b[:2]=snapped(b[:2]+rng.uniform(-.20,.20,2));a[2]=snapped(a[2]);b[2]=snapped(b[2]);witness[0]=a;witness[-1]=b
            else:
                L,W=hi[:2];start=[L*.55,W*.5] if spec['family']=='u_courtyard' else [.85,W*.5]
                goal=[L*.88,W*.5] if spec['family']=='u_courtyard' else [L-.85,W*.5]
                a=np.r_[snapped(np.array(start)+rng.uniform(-.30,.30,2)),HEIGHT,[0,0,0,1]]
                b=np.r_[snapped(np.array(goal)+rng.uniform(-.30,.30,2)),HEIGHT,[0,0,0,1]]
                if not segment_clear(a,a,meta) or not segment_clear(b,b,meta):continue
                if segment_clear(a,b,meta):continue
                witness=reference_path(points,graph,a,b,meta)
                if witness is None:continue
            key=tuple(np.r_[a,b]);length=float(np.linalg.norm(np.diff(witness[:,:3],axis=0),axis=1).sum());straight=float(np.linalg.norm(b[:3]-a[:3]))
            if key in keys or length/straight<1.15:continue
            if not all(domain.segment(x,y) and mesh.segment(x,y) for x,y in zip(witness[:-1],witness[1:])):continue
            if mesh.segment(a,b):continue
            keys.add(key);task=len(tasks)
            tasks.append(dict(task=task,start=a.tolist(),goal=b.tolist(),kind=packet['task_kind'],reference_straight=False))
            audit.append(dict(task=task,reference_witness=witness.tolist(),reference_physical_valid=True,length_m=length,straight_m=straight,detour=length/straight))
        if len(tasks)!=10:raise RuntimeError((spec['scene'],'input geometry not ready',len(tasks),attempts))
        packet.update(tasks=tasks,expected=10)
        np.savez_compressed(out/'mesh.npz',triangles=tri);save(out/'geometry.json',meta);save(out/'tasks.json',packet)
        save(out/'reference_audit.json',dict(rows=audit,planner_access=False,note='physical reference graph and mesh are input-design audit only, never given to planners'))
        save(out/'manifest.json',dict(contract=contract,complete_metric_solids=True,distinct_pairs=len(keys),tasks=10,straight_tasks=0,
            mesh_sha256=sha(out/'mesh.npz'),tasks_sha256=sha(out/'tasks.json'),prepare_s=time.perf_counter()-tick,attempts=attempts,
            reference_detour_min=min(r['detour'] for r in audit)))
        print(spec['scene'],'10 distinct non-straight tasks','min detour',round(min(r['detour'] for r in audit),2),flush=True)
    save(root/'prepare_complete.json',dict(scenes=30,tasks=300,distinct_pairs=300,straight_tasks=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-ground-assets-v3'));prepare(p.parse_args().root)
