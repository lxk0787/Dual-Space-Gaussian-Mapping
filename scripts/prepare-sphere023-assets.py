#!/usr/bin/env python3
"""Freeze complete metric assets and physically feasible 0.23 m sphere tasks.

Only seven originally sub-diameter hard apertures change. No tested planner
or native map is used to select geometry, endpoints or constructive witnesses.
"""
import argparse,json
from pathlib import Path
import numpy as np
from gmmapro.navigation.narrow_benchmark import specs,construct,reference_tasks
from gmmapro.navigation.full_field_sphere import make_domain
from gmmapro.navigation.se3_planner import SE3MeshValidator
from gmmapro.navigation.ompl_common import save,sha

RADIUS=.23
GRID_M=.10

def prepare(root):
    for spec in specs():
        if spec['difficulty']=='hard' and spec['family_id']<7:
            spec.update(width=.62,height=.60)
        tri,lo,hi,meta=construct(spec)
        meta['design_clearance_lateral_m']=(spec['width']-2*RADIUS)/2 if not meta.get('support_regions') else None
        packet=dict(bounds=dict(lo=lo.tolist(),hi=hi.tolist()),body_axes=[RADIUS]*3,
                    radius_m=RADIUS,difficulty=spec['difficulty'],family=spec['family'],units='metres',
                    support_regions=meta.get('support_regions'),grid_m=GRID_M,
                    endpoint_rule='snap once to shared 0.10 m grid BEFORE physical audit; no occupancy projection')
        domain=make_domain(RADIUS,packet);validator=SE3MeshValidator(tri,domain.body,lo,hi)
        tasks=reference_tasks(meta);audit=[]
        for task in tasks:
            witness=np.array(task.pop('reference_witness'));witness[:,3:]=[0,0,0,1]
            for key,index in [('start',0),('goal',-1)]:
                p=np.array(task[key]);p[3:]=[0,0,0,1]
                p[:3]=lo+(np.rint((p[:3]-lo)/GRID_M-.5)+.5)*GRID_M
                task[key]=p.tolist();witness[index]=p
            ok=all(domain.segment(a,b) and validator.segment(a,b) for a,b in zip(witness[:-1],witness[1:]))
            if not ok:raise ValueError((spec['scene'],task['task'],'physical witness invalid'))
            task['reference_straight']=bool(validator.segment(np.array(task['start']),np.array(task['goal'])))
            audit.append(dict(task=task['task'],reference_witness=witness.tolist(),reference_feasible=True))
        packet.update(tasks=tasks,expected=len(tasks),cohort='sphere023_'+spec['difficulty'])
        out=root/'inputs'/spec['scene'];out.mkdir(parents=True,exist_ok=True)
        if (out/'manifest.json').exists():
            assert json.loads((out/'tasks.json').read_text())==packet
            assert np.array_equal(np.load(out/'mesh.npz')['triangles'],tri)
            continue
        np.savez_compressed(out/'mesh.npz',triangles=tri)
        save(out/'geometry.json',meta);save(out/'tasks.json',packet)
        save(out/'reference_audit.json',dict(rows=audit,planner_access=False))
        save(out/'manifest.json',dict(scene=spec['scene'],spec=spec,radius_m=RADIUS,
            asset_type='complete closed triangle solids plus workspace boundary, not ellipsoid proxies',
            generator_sha256=sha(__file__),mesh_sha256=sha(out/'mesh.npz'),tasks_sha256=sha(out/'tasks.json'),
            all_physical_witnesses_valid=True,reference_route_not_given_to_planner=True))
        print(spec['scene'],'10/10 physical witnesses valid',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-sphere023-assets-v1'))
    prepare(p.parse_args().root)
