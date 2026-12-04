#!/usr/bin/env python3
"""Support-level feasibility audit, without running a tested planner."""
import argparse,json
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision

p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-graded-v1/inputs'));p.add_argument('--sigma',type=float,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
assert a.sigma>0
for source in sorted(a.inputs.iterdir()):
    packet=json.loads((source/'tasks.json').read_text());audit=json.loads((source/'reference_audit.json').read_text());data=np.load(source/'occupied_geometry.npz')
    body=EllipsoidBody(packet['body_axes']);check=SE3Collision(body,data['means'],data['covariances']*a.sigma**2);tasks=[]
    for t in audit['rows']:
        path=np.array(t['reference_witness']);tasks.append(dict(task=t['task'],physical_feasible=t['reference_feasible'],
            native_endpoints_valid=bool(check(path[0]) and check(path[-1])),native_witness_valid=bool(all(check(x,y) for x,y in zip(path[:-1],path[1:])))))
    r=dict(scene=source.name,tasks=tasks,native_endpoint_count=sum(t['native_endpoints_valid'] for t in tasks),
           native_witness_count=sum(t['native_witness_valid'] for t in tasks),map_sha256=sha(source/'occupied_geometry.npz'));rows.append(r)
    print(source.name,r['native_endpoint_count'],r['native_witness_count'],flush=True)
save(a.out,dict(occupied_sigma=a.sigma,rows=rows,note='Fixed construction witnesses, not planner-selected routes; reference collision verification remains mandatory'))
