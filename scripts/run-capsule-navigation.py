#!/usr/bin/env python3
"""Resumable four-map capsule/lazy-roadmap ablation, fixed historical tasks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.native_roadmap import native_verified_cells
from gmmapro.navigation.capsule_planner import CapsuleChecker,LazyRoadmap,spatial_nodes


def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True)
    p.add_argument('--runs-root',type=Path,required=True);p.add_argument('--limit',type=int)
    p.add_argument('--official-bezier',action='store_true')
    p.add_argument('--historical-root',type=Path,default=Path('/runs/native-field-navigation-20261014-v3'))
    a=p.parse_args();out=a.runs_root/a.scene;out.mkdir(parents=True,exist_ok=True)
    old=a.historical_root/a.scene;previous=json.loads((old/'complete.json').read_text())
    files=[Path(__file__)]+sorted(Path('src/gmmapro/navigation').glob('*.py'))
    manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        historical_tasks_sha256=hashlib.sha256((old/'tasks.json').read_bytes()).hexdigest(),
        body_radius=.1,max_occupancy=.2,min_evidence=1.,max_checks_per_segment=10000,
        region_max_depth=15,chunk_length=1.,spatial_spacing=.15 if '-' not in a.scene else 1.,
        query_region_budget=20000,query_astar_expansion_budget=20000,refinement_region_budget=10000,
        maximum_edge=3. if '-' not in a.scene else 30.,neighbors=16,limit=a.limit,
        contract='native posterior continuous model certificate; not vehicle/physical safety',
        arms='same nodes/tasks/thresholds/unknown policy; optional certified native free cells only',
        official_bezier=a.official_bezier,
        omp_threads=os.environ.get('OMP_NUM_THREADS'))
    marker=out/'manifest.json'
    if marker.exists() and json.loads(marker.read_text())!=manifest:raise ValueError('immutable manifest mismatch')
    save(marker,manifest)
    tasks=json.loads((old/'tasks.json').read_text())['tasks'][:a.limit]
    if all((out/(name+'.json')).exists() and json.loads((out/(name+'.json')).read_text()).get('complete')
           for name in ('base','free_hint')):
        print(a.scene,'complete cache',flush=True);return
    print(a.scene,'loading native field',flush=True);tick=time.perf_counter()
    native=load_geometry_map(previous['assets']['sources'][0]['path'])
    field=NativeEvidenceField.from_native(native,revision=previous['assets']['sources'][0]['sha256'],tight_bounds=True)
    field_s=time.perf_counter()-tick;del native
    refiner=None
    if a.official_bezier:
        from gmmapro.navigation.official_corridor import OfficialBezierRefiner
        refiner=OfficialBezierRefiner(field,upstream='/data/external/navigation_references/splatnav')
    oldnodes=np.load(old/'nodes.npz')['nodes'];endpoint_count=previous['endpoint_count']
    geo=np.load(previous['assets'].get('geometry',{}).get('path',
        str(Path('/runs/navigation-v3-20261010')/a.scene/'geometry.npz')))
    traj=geo['trajectory'];trajectory=(traj[:,:3,3] if traj.ndim==3 else traj)+geo['origin']
    nodes,chain=spatial_nodes(oldnodes,trajectory,spacing=manifest['spatial_spacing'])
    np.savez_compressed(out/'nodes.npz',nodes=nodes,origin=geo['origin'],chain=chain)
    print(a.scene,'field loaded',round(field_s,2),'nodes',len(nodes),flush=True)
    for name in ('base','free_hint'):
        target=out/(name+'.json')
        if target.exists() and json.loads(target.read_text()).get('complete'):continue
        tick=time.perf_counter();cells=None;records=[]
        if name=='free_hint':
            cells,records=native_verified_cells(field,nodes[:endpoint_count],cap=32)
            np.savez_compressed(out/'native_free_cells.npz',means=cells.means,shapes=cells.shapes,ids=cells.component_ids)
        cell_s=time.perf_counter()-tick
        checker=CapsuleChecker(field,cells=cells)
        tick=time.perf_counter();planner=LazyRoadmap(nodes,checker,neighbors=16,max_edge=manifest['maximum_edge'],chain=chain)
        graph_s=time.perf_counter()-tick;rows=[]
        for i,task in enumerate(tasks):
            row=planner.query(task['start'],task['goal'])
            if refiner is not None and row['success']:
                refine_tick=time.perf_counter()
                try:row['refinement']=refiner.refine(row['path'])
                except Exception as exc:row['refinement']=dict(success=False,status='exception',exception_type=type(exc).__name__,error=str(exc),seconds=time.perf_counter()-refine_tick)
            rows.append(dict(**task,**{k:v for k,v in row.items() if k not in task}))
            packet=dict(scene=a.scene,method=name,manifest=manifest,field_build_s=field_s,
                graph_build_s=graph_s,free_cells_build_s=cell_s,free_cells=records,
                checks=checker.checks,hits=checker.hits,rejections=checker.rejections,
                verified_edges=len(planner.verified),blocked_edges=len(planner.blocked),
                native_components=len(field.ids),native_invalid=int((~field.valid).sum()),
                nodes=len(nodes),tasks=rows,complete=len(rows)==len(tasks))
            save(target,packet)
            print(a.scene,name,i+1,'/',len(tasks),row['status'],round(row['query_s'],3),flush=True)
    save(out/'complete.json',dict(manifest=manifest,scene=a.scene))


if __name__=='__main__':main()
