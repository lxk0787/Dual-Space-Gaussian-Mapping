#!/usr/bin/env python3
"""Find explicit contact witnesses in already rejected paths, never reclassify.

Sampling here can exhibit a collision, NOT certify the absence of collision.
The main result continues to use the original continuous mesh validator.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,interpolate
from gmmapro.navigation.se3_planner import triangle_distance_to_origin

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-graded-sigma1-v1'));a=p.parse_args();rows=[]
    for source in sorted((a.root/'inputs').iterdir()):
        paths=sorted((a.root/'full'/source.name/'rrt_connect').glob('seed-*/results.json'))
        chosen=None
        for path in paths:
            d=json.loads(path.read_text())
            for r in d['rows']:
                if r['solver_success'] and r['native_validation']['valid'] and not r['reference_validation']['valid']:
                    chosen=(path,d,r);break
            if chosen:break
        if not chosen:continue
        path,d,row=chosen;tri=np.load(source/'mesh.npz')['triangles'];body=EllipsoidBody(d['manifest']['body_axes'])
        occ=np.load(source/'occupied_geometry.npz');sigma=d['manifest']['config'].get('occupied_sigma',2.)
        check=SE3Collision(body,occ['means'],occ['covariances']*sigma**2)
        lower=tri.min(1);upper=tri.max(1);contact=None
        for index,(x,y) in enumerate(zip(row['poses'][:-1],row['poses'][1:])):
            x,y=np.array(x),np.array(y);ids=np.flatnonzero(np.all(upper>=np.minimum(x[:3],y[:3])-body.reach,1)&np.all(lower<=np.maximum(x[:3],y[:3])+body.reach,1))
            if not len(ids):continue
            for t in np.linspace(0,1,65):
                pose=interpolate(x,y,t);rot=Rotation.from_quat(pose[3:]).as_matrix();dist=triangle_distance_to_origin((tri[ids]-pose[:3])@rot/body.axes)
                j=int(np.argmin(dist))
                if dist[j]<1-1e-6:
                    contact=dict(segment=index,t=float(t),pose=pose.tolist(),triangle=tri[ids[j]].tolist(),
                        triangle_index=int(ids[j]),whitened_triangle_distance=float(dist[j]),native_pose_clear=bool(check(pose)));break
            if contact:break
        rows.append(dict(scene=source.name,seed=d['manifest']['seed'],task=row['task'],source=str(path),sha256=sha(path),contact=contact,
            note='First native-accepted/reference-rejected RRT query in seed/task order; a found triangle contact is a witness, no contact found is inconclusive'))
    save(a.root/'reference_contact_witnesses.json',dict(rows=rows,examples=len(rows),explicit_contacts=sum(r['contact'] is not None for r in rows)))
    print('Reference-rejection examples:',len(rows),'explicit triangle contacts:',sum(r['contact'] is not None for r in rows))

if __name__=='__main__':main()
