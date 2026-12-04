#!/usr/bin/env python3
"""Frozen four-map CPU batch, shared endpoints and field acceptance in both arms.

Tasks are diagnostic camera-position queries, not ground-vehicle routes. Failed
endpoints stay in denominator. Native posterior threshold is NOT GT calibrated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.spatial import cKDTree
from gmmapro.navigation.native_geometry import load_geometry_map
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.native_roadmap import build_roadmap,query_roadmap


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--scenes',default='office0,room0,kitti360-0000,semantickitti-0008')
    p.add_argument('--tight-bounds',action='store_true')
    args=p.parse_args();args.runs_root.mkdir(parents=True,exist_ok=True)
    files=['scripts/run-native-field-navigation.py']+[str(s) for s in Path('src/gmmapro/navigation').glob('*.py')]
    manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        sources={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in files},
        seeds=[0,1,2],robot='sphere .1m; arbitrary xyz translation, no vehicle dynamics',
        max_occupancy=.2,min_evidence=1.,trajectory_node_cap=512,free_proposal_cap=256,
        tight_quadratic_dual_bounds=args.tight_bounds,
        task_pairs_per_distance_bin_seed=8,neighbors=8,
        contract='continuous native MODEL bound, not physical safety or official benchmark',
        shared_unknown_policy=True,ground_truth_used=False)
    for scene in args.scenes.split(','):
        out=args.runs_root/scene;out.mkdir(exist_ok=True)
        marker=out/'complete.json'
        if marker.exists():
            if json.loads(marker.read_text())['manifest']!=manifest:raise ValueError('immutable source/config mismatch')
            print(scene,'cached',flush=True);continue
        root=Path('/runs/global-ellipsoid-navigation-20261013' if '-' in scene else '/runs/navigation-v3-20261010')/scene
        assets=json.loads((root/'assets.json').read_text());geo=np.load(root/'geometry.npz')
        native=load_geometry_map(assets['sources'][0]['path']);tick=time.perf_counter()
        field=NativeEvidenceField.from_native(native,revision=assets['sources'][0]['sha256'],tight_bounds=args.tight_bounds)
        build_field_s=time.perf_counter()-tick
        traj=geo['trajectory'];positions=(traj[:,:3,3] if traj.ndim==3 else traj)+geo['origin']
        points=positions[np.unique(np.linspace(0,len(positions)-1,min(512,len(positions))).astype(int))]
        endpoint_count=len(points)
        free=field.means[field.free&field.valid]
        _,near=cKDTree(free).query(points)
        proposals=free[np.unique(near)[:256]]
        nodes=np.vstack([points,proposals]);np.savez_compressed(out/'nodes.npz',nodes=nodes,origin=geo['origin'])
        bins=[(30,60),(60,120),(120,250),(250,500)] if '-' in scene else [(1,2),(2,4),(4,8)]
        distances=np.linalg.norm(points[:,None,:]-points[None,:,:],axis=-1)
        tasks=[];missing=[]
        for seed in manifest['seeds']:
            rng=np.random.RandomState(seed)
            for lower,upper in bins:
                pairs=np.argwhere(np.triu((distances>=lower)&(distances<upper),k=1))
                if not len(pairs):missing.append(dict(seed=seed,distance_bin=[lower,upper],reason='no_endpoint_pairs'));continue
                chosen=rng.choice(len(pairs),min(8,len(pairs)),replace=False)
                tasks.extend(dict(seed=seed,start=int(pairs[i,0]),goal=int(pairs[i,1]),distance_bin=[lower,upper]) for i in chosen)
        (out/'tasks.json').write_text(json.dumps(dict(tasks=tasks,missing_bins=missing),indent=2)+'\n')
        arms=[]
        for use_cells in (False,True):
            name='native_field_free_cache' if use_cells else 'native_field_direct'
            graph,stats,cells=build_roadmap(field,nodes,use_cells=use_cells,max_edge=30 if '-' in scene else 2)
            results=[]
            for task in tasks:
                result=query_roadmap(graph,nodes,task['start'],task['goal'])
                # dijkstra returns zero on invalid identical endpoints; tasks
                # are distinct, nevertheless enforce endpoint validity explicitly.
                if not stats['valid_mask'][task['start']] or not stats['valid_mask'][task['goal']]:
                    result.update(success=False,status='uncertified_endpoint',path=[],path_ids=[],path_length=None)
                results.append(dict(**task,**result))
            packet=dict(method=name,stats=stats,tasks=results)
            (out/(name+'.json')).write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
            if cells is not None:np.savez_compressed(out/'cells.npz',means=cells[0],radii=cells[1])
            arms.append(packet)
            print(json.dumps(dict(scene=scene,method=name,success=sum(r['success'] for r in results),tasks=len(results),
                build_s=stats['build_s'],edges=stats['edges'],cell_hits=stats['cell_hits'])),flush=True)
        marker.write_text(json.dumps(dict(manifest=manifest,scene=scene,assets=assets,
            field_build_s=build_field_s,components=len(field.ids),invalid_components=int((~field.valid).sum()),
            endpoint_count=endpoint_count,arms=arms,missing_bins=missing),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
