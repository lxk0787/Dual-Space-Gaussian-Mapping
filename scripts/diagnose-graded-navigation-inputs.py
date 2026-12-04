#!/usr/bin/env python3
"""Read-only map-support audit of preconstructed feasible reference paths.

No route is passed to any planner; no scene/task or Gaussian is removed.
Failure of one witness does not prove disconnection of the map.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,interpolate
from gmmapro.navigation.ellipsoid_constraints import optimized_contact


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-graded-v1'));p.add_argument('--sigma',type=float,default=2.);a=p.parse_args();rows=[]
    sigma_audit={}
    if a.sigma!=2.:
        sa=json.loads((a.root/'sigma_feasibility.json').read_text());assert sa['occupied_sigma']==a.sigma
        sigma_audit={r['scene']:r for r in sa['rows']}
    for source in sorted((a.root/'inputs').iterdir()):
        tasks=json.loads((source/'tasks.json').read_text());audit=json.loads((source/'reference_audit.json').read_text());occ=np.load(source/'occupied_geometry.npz');body=EllipsoidBody(tasks['body_axes'])
        check=SE3Collision(body,occ['means'],occ['covariances']*a.sigma**2);details=[]
        # One pre-registered example (task 0), not a failure-selected example.
        witness=np.array(audit['rows'][0]['reference_witness'])
        for i,(x,y) in enumerate(zip(witness[:-1],witness[1:])):
            certificate=check.segment(x,y)
            if certificate.certified:continue
            mid=interpolate(x,y,.5);ids=check.candidates(x,y);overlaps=[]
            for idx in ids:
                value=optimized_contact(mid[:3]-check.means[idx],body.shape(mid),check.shapes[idx])['value']
                if value<=1+1e-8:
                    overlaps.append(dict(component_id=int(occ['component_ids'][idx]),mean=check.means[idx].tolist(),
                        occupied_support_axes_m=np.sqrt(np.linalg.eigvalsh(check.shapes[idx])).tolist(),contact_value=float(value)))
            details.append(dict(segment=i,reason=certificate.reason,midpoint=mid.tolist(),midpoint_actual_overlap=overlaps))
        row_audit=sigma_audit[source.name]['tasks'] if sigma_audit else audit['rows']
        rows.append(dict(scene=source.name,occupied_sigma=a.sigma,difficulty=tasks['difficulty'],physical_feasible_tasks=len(audit['rows']),
            native_valid_endpoints=sum(x['native_endpoints_valid'] for x in row_audit),native_witness_pass=sum(x['native_witness_valid'] for x in row_audit),
            first_task_rejections=details,map_hash=sha(source/'occupied_geometry.npz')))
    save(a.root/'map_support_diagnostics.json',dict(rows=rows,note='one constructive witness is not an exhaustive planner or connectivity oracle; no tuning or filtering'))
    print('Diagnosed',len(rows),'native maps; no experimental inputs changed')


if __name__=='__main__':main()
