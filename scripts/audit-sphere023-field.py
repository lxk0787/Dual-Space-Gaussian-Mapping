#!/usr/bin/env python3
"""Post-hoc map/reference diagnosis; NEVER an initializer for planning."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.full_field_sphere import certify_capsule
from gmmapro.navigation.se3_planner import triangle_distance_to_origin

def audit(job):
    name,inputs,assets,root=job;source=inputs/name;out=root/'reference_field_audit'/f'{name}.json';out.parent.mkdir(exist_ok=True)
    contract=dict(field_sha256=sha(source/'field.json'),tasks_sha256=sha(source/'tasks.json'),reference_sha256=sha(assets/name/'reference_audit.json'),script_sha256=sha(__file__))
    if out.exists():
        previous=json.loads(out.read_text());assert previous['contract']==contract;return previous
    data=json.loads((source/'field.json').read_text());field=NativeEvidenceField(data['rows'],revision=data['revision'],tight_bounds=True)
    reference=json.loads((assets/name/'reference_audit.json').read_text())['rows'];cache={};results=[];tick=time.perf_counter()
    def cert(a,b):
        a,b=np.asarray(a)[:3],np.asarray(b)[:3];key=tuple(a.tolist()+b.tolist())
        if key not in cache:
            t=time.perf_counter();cache[key]=dict(**certify_capsule(field,a,b,.23),seconds=time.perf_counter()-t)
        return cache[key]
    worst=None
    for row in reference:
        path=np.array(row['reference_witness']);endpoints=cert(path[0],path[0])['certified'] and cert(path[-1],path[-1])['certified'];first=None
        for i,(a,b) in enumerate(zip(path[:-1],path[1:])):
            r=cert(a,b)
            if not r['certified']:first=dict(segment=i,a=a.tolist(),b=b.tolist(),certificate=r);break
        if worst is None and first is not None:
            # Deterministic samples can prove a field violation, NOT prove safety.
            k=np.arange(96);z=1-2*(k+.5)/96;theta=k*np.pi*(3-np.sqrt(5));u=np.c_[np.sqrt(1-z*z)*np.cos(theta),np.sqrt(1-z*z)*np.sin(theta),z]
            offsets=np.vstack([np.zeros((1,3)),.23*u,.115*u]);a=np.array(first['a'][:3]);b=np.array(first['b'][:3])
            points=np.concatenate([a+(b-a)*t+offsets for t in np.linspace(0,1,33)])
            values=[field.bound_ball(p,0.) for p in points];means=np.array([v.occupancy_upper for v in values]);i=int(np.argmax(means))
            worst=dict(sample_count=len(points),maximum_point_occupancy=float(means[i]),point=points[i].tolist(),
                minimum_point_evidence=float(min(v.evidence_lower for v in values)),
                positive_field_violation=any(not v.accepted for v in values),unsafe_points=sum(not v.accepted for v in values),
                meaning='positive point violation is evidence; zero sampled violations is inconclusive')
        results.append(dict(task=row['task'],reference_physical_valid=row['reference_feasible'],field_endpoints_valid=bool(endpoints),field_witness_valid=first is None,first_rejection=first))
    contact=None
    for query in sorted((root/'workers'/name/'official_splat'/'seed-0').glob('query-*.json')):
        r=json.loads(query.read_text())
        if r.get('physical_validation',{}).get('reason')!='reference_surface_intersection':continue
        positions=np.array(r['path'])[:,:3];tri=np.load(source/'mesh.npz')['triangles'];distances=[]
        for start in range(0,len(positions),64):
            batch=positions[start:start+64]
            distances.extend(triangle_distance_to_origin(tri[None]-batch[:,None,None,:]).reshape(len(batch),len(tri)).min(1))
        distances=np.array(distances);i=int(np.argmin(distances));center=positions[i]
        contact=dict(query_path=str(query),query_sha256=sha(query),task=r['task'],sample_count=len(positions),
            center=center.tolist(),minimum_sampled_surface_distance_m=float(distances[i]),
            positive_sampled_penetration=bool(distances[i]<.23),sampled_penetration_m=max(0.,float(.23-distances[i])),
            center_field=field.point(center),body_field_certificate=certify_capsule(field,center,center,.23),
            note='sampled actual curve positions provide collision witnesses, not continuous minimum-clearance estimates')
        break
    result=dict(scene=name,contract=contract,rows=results,field_endpoints_valid=sum(r['field_endpoints_valid'] for r in results),field_witness_valid=sum(r['field_witness_valid'] for r in results),
        official_first_contact=contact,
        first_reference_sampling=worst,unique_segments=len(cache),audit_s=time.perf_counter()-tick,
        note='GT constructive paths ONLY for post-hoc diagnosis; not supplied to any planner; rejection does not prove no field path')
    save(out,result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-sphere023-full-v1'));p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-sphere023-field-v1/inputs'));p.add_argument('--assets',type=Path,default=Path('/runs/navigation-sphere023-assets-v1/inputs'));p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    assert (a.root/'complete.json').exists(),'post-hoc audit runs only AFTER the frozen matrix terminates'
    manifest=json.loads((a.root/'manifest.json').read_text());rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(audit,(s,a.inputs,a.assets,a.root)) for s in manifest['scenes']]):
            rows.append(f.result());print(rows[-1]['scene'],rows[-1]['field_witness_valid'],'/10 field witness',flush=True)
    save(a.root/'reference_field_audit.json',dict(rows=sorted(rows,key=lambda x:x['scene']),planner_access=False))

if __name__=='__main__':main()
