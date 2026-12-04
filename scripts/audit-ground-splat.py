#!/usr/bin/env python3
"""Independent collision witnesses and same-device development timing crossover."""
import argparse,json,os,time,runpy,sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.se3_planner import SE3MeshValidator,triangle_distance_to_origin
from gmmapro.navigation.se3_body import SE3Collision
from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans

REPO=Path(__file__).resolve().parents[1];RUN=Path('/runs/navigation-ground-full-v1');INPUTS=Path('/runs/navigation-ground-field-v1/inputs')
OUT=REPO/'reports/latest/navigation_ground_complex_20261028'
DEV=['easy_01_offset_doors','medium_03_pillar_gates','hard_05_warehouse','hard_09_two_storey_switchback']
METHODS=['splat_ground','splat_ground_free','splat_ground_free_corridor']
read=lambda p:json.loads(Path(p).read_text())

def collision_witnesses():
    rows=[];seen=set()
    for entry in read(OUT/'failures.json'):
        key=(entry['scene'],entry['method'])
        if key in seen or entry.get('physical_validation',{}).get('reason')!='reference_surface_intersection':continue
        seen.add(key);p=RUN/'workers'/key[0]/key[1]/f"query-{entry['seed']}-{entry['task']:02d}.json";raw=read(p)
        curve=evaluate_spans(np.array(raw['spans']),257)[:,:3];tri=np.load(INPUTS/key[0]/'mesh.npz')['triangles'];dist=[]
        for i in range(0,len(curve),64):
            batch=curve[i:i+64];dist.extend(triangle_distance_to_origin(tri[None]-batch[:,None,None,:]).reshape(len(batch),len(tri)).min(1))
        j=int(np.argmin(dist));rows.append(dict(scene=key[0],method=key[1],task=entry['task'],seed=entry['seed'],raw_prediction=str(p),prediction_sha256=sha(p),
            sampled_center=curve[j].tolist(),sampled_surface_distance_m=float(dist[j]),sampled_penetration_m=max(0.,.23-float(dist[j])),
            positive_collision_witness=bool(dist[j]<.23),gaussian_model_curve_certified=raw['model_validation']['valid'],
            note='dense samples of actual Bezier curve provide witnesses, not continuous minimum-clearance estimates'))
    save(OUT/'collision_witnesses.json',dict(rows=rows,script_sha256=sha(__file__),planning_used_gt=False))

def timing(gpu):
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==gpu
    torch.set_num_threads(1);code=runpy.run_path(str(REPO/'scripts/run-ground-splat.py'));records=[];warmups=[]
    for scene in DEV:
        inp=INPUTS/scene;packet=read(inp/'tasks.json');domain=domain_from_packet(packet);occ=np.load(inp/'occupied_geometry.npz');free=np.load(inp/'free_geometry.npz')
        args=SimpleNamespace(root=RUN,scene=scene,method='splat_ground_free');atlas,meta=code['atlas_for'](args,inp,occ,free,packet,domain)
        plans={}
        for method in METHODS:
            args.method=method
            import pickle
            local=None if method=='splat_ground' else pickle.loads(pickle.dumps(atlas,protocol=4))
            query,state=code['make_planner'](args,occ,domain,local);plans[method]=(query,state)
            task=packet['tasks'][0];tick=time.perf_counter()
            with code['deadline'](60):query(np.array(task['start']),np.array(task['goal']))
            warmups.append(dict(scene=scene,method=method,seconds=time.perf_counter()-tick))
        mesh=SE3MeshValidator(np.load(inp/'mesh.npz')['triangles'],domain.body,domain.lo,domain.hi)
        empty=SE3Collision(domain.body,np.empty((0,3)),np.empty((0,3,3)))
        for repetition in [0,1,2]:
            order=METHODS[repetition:]+METHODS[:repetition]
            for task in packet['tasks'][:2]:
                for method in order:
                    torch.manual_seed(repetition);query,state=plans[method];tick=time.perf_counter()
                    with code['deadline'](60):path,spans,details=query(np.array(task['start']),np.array(task['goal']))
                    elapsed=time.perf_counter()-tick;valid=certify_spans(spans,empty,domain,mesh=mesh)
                    records.append(dict(scene=scene,task=task['task'],repetition=repetition,method=method,order=order,query_s=elapsed,
                        physical_valid=valid['valid'],phases={k:v for k,v in details['official'].items() if k.startswith('times_')},
                        spans_sha256=__import__('hashlib').sha256(spans.tobytes()).hexdigest()))
        print(scene,'timing crossover complete',flush=True)
        plans.clear();torch.cuda.empty_cache()
    scene_stats=[]
    for s in DEV:
        for m in METHODS:
            r=[x for x in records if x['scene']==s and x['method']==m]
            scene_stats.append(dict(scene=s,method=m,requests=len(r),query_mean_s=float(np.mean([x['query_s'] for x in r])),
                phases={k:float(np.mean([x['phases'][k] for x in r])) for k in ['times_astar','times_collision_set','times_polytope','times_opt']}))
    paired=[]
    for m in METHODS[1:]:
        a={(x['scene'],x['task'],x['repetition']):x for x in records if x['method']==METHODS[0]};b={(x['scene'],x['task'],x['repetition']):x for x in records if x['method']==m}
        paired.append(dict(method=m,paired_queries=len(a),mean_delta_s=float(np.mean([b[k]['query_s']-a[k]['query_s'] for k in a])),
            by_scene={s:float(np.mean([b[k]['query_s']-a[k]['query_s'] for k in a if k[0]==s])) for s in DEV}))
    save(OUT/'timing_crossover.json',dict(gpu=gpu,scenes=DEV,warmups=warmups,requests=len(records),rows=records,scene_wise=scene_stats,paired=paired,
        source_manifest_sha256=sha(RUN/'manifest.json'),script_sha256=sha(__file__),
        rule='one GPU, sequential queries, Latin-cycle method order, equal warmup; fixed predeclared four development scenes; not a replacement for full30'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu');a=p.parse_args();collision_witnesses()
    if a.gpu:timing(a.gpu)

if __name__=='__main__':main()
