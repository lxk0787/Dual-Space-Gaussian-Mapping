#!/usr/bin/env python3
"""Diagnostic: add native free means as PRM proposals, not safety assertions.

Same tasks, radius, unknown policy, capsule verifier and official QP. The node
count differs intentionally: this is a roadmap coverage diagnostic, not an
equal-budget superiority claim. Full failures and setup cost are retained.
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
from gmmapro.navigation.capsule_planner import CapsuleChecker,LazyRoadmap,spatial_nodes,certified_trajectory_seed,shortcut_certified_path
from gmmapro.navigation.official_corridor import OfficialBezierRefiner
from gmmapro.navigation.stop_trajectory import parameterize_polyline


def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--native-factor',action='store_true')
    p.add_argument('--prefilter-centers',action='store_true')
    p.add_argument('--trajectory-seed',action='store_true')
    p.add_argument('--heuristic-weight',type=float,default=1.)
    p.add_argument('--limit',type=int);args=p.parse_args();out=args.runs_root/args.scene;out.mkdir(parents=True,exist_ok=True)
    old=Path('/runs/native-field-navigation-20261014-v3')/args.scene;prior=json.loads((old/'complete.json').read_text())
    files=[Path(__file__)]+sorted(Path('src/gmmapro/navigation').glob('*.py'))
    from gmmapro.backends.gmmap_instance import load_native_module
    binding=Path(load_native_module().__file__)
    manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        native_factor=args.native_factor,prefilter_centers=args.prefilter_centers,trajectory_seed=args.trajectory_seed,heuristic_weight=args.heuristic_weight,
        native_binding=str(binding),native_binding_sha256=hashlib.sha256(binding.read_bytes()).hexdigest(),
        sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        source_map=prior['assets']['sources'][0],task_sha256=hashlib.sha256((old/'tasks.json').read_bytes()).hexdigest(),
        proposal_spacing=2.,proposal_distance_to_trajectory=5.,body_radius=.1,limit=args.limit,
        query_region_budget=20000,query_astar_expansion_budget=20000,refinement_region_budget=10000,
        max_occupancy=.2,min_evidence=1.,same_legacy_endpoints=True,
        scope='coverage diagnostic with additional free-mean proposals, not matched node budget')
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=manifest:raise ValueError('immutable mismatch')
    save(out/'manifest.json',manifest)
    if (out/'complete.json').exists():print('complete cache',flush=True);return
    tick=time.perf_counter();native=load_geometry_map(manifest['source_map']['path'])
    field=NativeEvidenceField.from_native(native,revision=manifest['source_map']['sha256'],tight_bounds=True,use_native_factor=args.native_factor);del native
    field_s=time.perf_counter()-tick;tick=time.perf_counter()
    geo=np.load(prior['assets']['geometry']['path']);trajectory=geo['trajectory']+geo['origin']
    nodes,chain=spatial_nodes(np.load(old/'nodes.npz')['nodes'],trajectory,spacing=1.)
    ids=np.flatnonzero(field.free&field.valid);means=field.means[ids]
    distance=cKDTree(trajectory).query(means)[0];keep=distance<=5.;ids=ids[keep];means=means[keep]
    grid=np.floor(means/manifest['proposal_spacing']).astype(np.int64)
    _,selected=np.unique(grid,axis=0,return_index=True);selected=np.sort(selected)
    proposals=means[selected];proposal_ids=field.ids[ids[selected]]
    nodes=np.vstack([nodes,proposals]);proposal_s=time.perf_counter()-tick
    np.savez_compressed(out/'nodes.npz',nodes=nodes,proposal_ids=proposal_ids,origin=geo['origin'])
    print(args.scene,'nodes',len(nodes),'proposals',len(proposals),'setup',field_s,flush=True)
    checker=CapsuleChecker(field);tick=time.perf_counter()
    planner=LazyRoadmap(nodes,checker,max_edge=30.,chain=chain,prefilter_centers=args.prefilter_centers,heuristic_weight=args.heuristic_weight);graph_s=time.perf_counter()-tick
    refiner=OfficialBezierRefiner(field,upstream='/data/external/navigation_references/splatnav')
    tasks=json.loads((old/'tasks.json').read_text())['tasks'][:args.limit];rows=[]
    for i,task in enumerate(tasks):
        seed_result=None;before=checker.checks
        if args.trajectory_seed:
            seed_result=certified_trajectory_seed(checker,trajectory,nodes[task['start']],nodes[task['goal']])
        remaining=max(0,20000-(checker.checks-before))
        if seed_result is not None and seed_result['success']:
            r=seed_result;short=shortcut_certified_path(checker,r['path'],max_checks=remaining)
            r.update(short);r['query_s']+=short['shortcut_s']
        else:
            r=planner.query(task['start'],task['goal'],max_region_checks=remaining)
            if seed_result is not None:r['query_s']+=seed_result['query_s'];r['seed_status']=seed_result['status']
        if r['success']:
            r['stop_trajectory']=parameterize_polyline(r['path'])
            refine_tick=time.perf_counter()
            try:r['refinement']=refiner.refine(r['path'])
            except Exception as e:r['refinement']=dict(success=False,status='exception',exception_type=type(e).__name__,error=str(e),seconds=time.perf_counter()-refine_tick)
        rows.append(dict(**task,**{k:v for k,v in r.items() if k not in task}))
        packet=dict(scene=args.scene,manifest=manifest,field_build_s=field_s,proposal_s=proposal_s,graph_build_s=graph_s,
            nodes=len(nodes),valid_centers=int(planner.center_valid.sum()),proposals=len(proposals),tasks=rows,complete=len(rows)==len(tasks),
            checks=checker.checks,rejections=checker.rejections,verified_edges=len(planner.verified),blocked_edges=len(planner.blocked))
        save(out/'results.json',packet)
        print(args.scene,i+1,len(tasks),r['status'],round(r['query_s'],3),flush=True)
    save(out/'complete.json',packet)


if __name__=='__main__':main()
