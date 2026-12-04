#!/usr/bin/env python3
"""Area-weighted source coverage, NOT a navigation or safety certificate."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gmmapro.navigation.ompl_common import save,sha


def source_samples(source,n=20000):
    tri=np.load(source/'mesh.npz')['triangles']
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    rng=np.random.default_rng(20261021)
    selected=tri[rng.choice(len(tri),n,p=area/area.sum())]
    uv=rng.random((n,2));uv[:,0]=np.sqrt(uv[:,0])
    p=(1-uv[:,0,None])*selected[:,0]+(uv[:,0]*(1-uv[:,1]))[:,None]*selected[:,1]+(uv[:,0]*uv[:,1])[:,None]*selected[:,2]
    bounds=json.loads((source/'tasks.json').read_text())['bounds']
    return p[np.all((p>=bounds['lo'])&(p<=bounds['hi']),axis=1)]


def audit(source,points):
    observed=np.load(source/'observed_points.npz')['points']
    dist=cKDTree(observed).query(points)[0]
    tree=cKDTree(points);best=np.full(len(points),np.inf)
    with np.load(source/'occupied_geometry.npz') as data:
        means,covs=data['means'],data['covariances']
    for mu,cov in zip(means,covs):
        ids=tree.query_ball_point(mu,3*np.sqrt(np.linalg.eigvalsh(cov)[-1]))
        if not ids:continue
        delta=points[ids]-mu;q=np.einsum('ni,ij,nj->n',delta,np.linalg.inv(cov),delta)
        best[ids]=np.minimum(best[ids],q)
    m=json.loads((source/'manifest.json').read_text())
    return dict(components=m['components'],map_bytes=m['map_bytes'],views=m['views'],width=m['native_config']['width'],height=m['native_config']['height'],
        observations=len(observed),sample_count=len(points),
        observed_nearest_distance_p50_p95=np.percentile(dist,[50,95]).tolist(),
        observed_coverage={str(r):float(np.mean(dist<=r)) for r in [.025,.05,.1]},
        occupied_support_coverage={str(s):float(np.mean(best<=s*s)) for s in [1,2,3]},
        map_sha256=sha(source/'map.gmmap'),manifest_sha256=sha(source/'manifest.json'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--old',type=Path,default=Path('/runs/ompl-native-comparison-v3/scenes'));a=p.parse_args()
    config=json.loads((a.root/'matrix_config.json').read_text());rows=[]
    for name in config['scenes']:
        source=a.root/'scenes'/name;old=a.old/name
        assert sha(source/'mesh.npz')==sha(old/'mesh.npz')
        # Asset paths differ, but actual task poses must remain identical.
        assert json.loads((source/'tasks.json').read_text())['seeds']==json.loads((old/'tasks.json').read_text())['seeds']
        points=source_samples(source)
        row=dict(scene=name,old=audit(old,points),dense=audit(source,points))
        rows.append(row);save(a.root/'coverage_audit.json',dict(rows=rows,complete=len(rows)==len(config['scenes']),units='normalized; not meters',sample_policy='20000 area-weighted mesh samples then restrict to task workspace; fixed RNG; independent of task paths',warning='Mahalanobis support coverage is not occupancy classification accuracy or a safety certificate'))
        print(name,row['old']['observed_coverage']['0.05'],row['dense']['observed_coverage']['0.05'],flush=True)


if __name__=='__main__':main()
