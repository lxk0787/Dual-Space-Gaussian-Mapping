#!/usr/bin/env python3
"""Positive collision witnesses, not a sampled collision-free acceptance test."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.navigation.ompl_common import save
from gmmapro.navigation.se3_body import EllipsoidBody,interpolate,angular_distance
from gmmapro.navigation.se3_planner import triangle_distance_to_origin


def read(p):return json.loads(Path(p).read_text())


def main():
    root=Path('/runs/ground-se3-20261026');cfg=read(root/'config.resolved.json');body=EllipsoidBody(cfg['body_axes_m']);out=[]
    for scene in cfg['scenes']:
        packet=read(Path(cfg['tasks_source'])/scene/'tasks.json');source=Path(packet['source']);meta=read(source/'manifest.json')
        tri=np.load(source/'mesh.npz')['triangles']/meta['scale']+meta['offset']
        lower,upper=tri.min(1),tri.max(1);memo={}
        for f in sorted((root/scene).glob('*/seed-*/results.json')):
            for row in read(f)['rows']:
                if row['poses'] is None or row['validation']['valid']:continue
                path=np.array(row['poses']);key=hashlib.sha256(path.tobytes()).hexdigest()
                if key not in memo:
                    result=dict(confirmed_surface_intersection=False,reason='no_sampled_witness; continuous checker may still reject',minimum_sampled_whitened_distance=None)
                    best=float('inf')
                    for seg,(a,b) in enumerate(zip(path[:-1],path[1:])):
                        ids=np.flatnonzero(np.all(upper>=np.minimum(a[:3],b[:3])-body.reach,1)&np.all(lower<=np.maximum(a[:3],b[:3])+body.reach,1))
                        local=tri[ids]
                        n=max(2,int(np.ceil((np.linalg.norm(b[:3]-a[:3])+body.reach*angular_distance(a,b))/.02))+1)
                        for t in np.linspace(0,1,n):
                            p=interpolate(a,b,t);R=Rotation.from_quat(p[3:]).as_matrix()
                            d=triangle_distance_to_origin((local-p[:3])@R/body.axes)
                            if len(d):best=min(best,float(d.min()))
                            if len(d) and d.min()<1-1e-6:
                                result.update(confirmed_surface_intersection=True,reason='reference_triangle_inside_actual_rotated_body',
                                    witness_pose=p.tolist(),segment=seg,t=float(t),triangle_id=int(ids[d.argmin()]))
                                break
                        if result['confirmed_surface_intersection']:break
                    result['minimum_sampled_whitened_distance']=best if np.isfinite(best) else None;memo[key]=result
                out.append(dict(scene=scene,source=str(f),task=row['task'],**memo[key]))
    save('/root/gmmappro/reports/latest/navigation_ground_so3_20261026/reference_rejection_audit.json',out)
    print('Rejected paths',len(out),'confirmed triangle intersections',sum(x['confirmed_surface_intersection'] for x in out),flush=True)


if __name__=='__main__':main()
