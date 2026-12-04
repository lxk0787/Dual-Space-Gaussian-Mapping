#!/usr/bin/env python3
"""Reproducible 3-D representation ablation with ellipsoid support.

The old runner marked only Gaussian centres.  This version rasterises full
anisotropic k-sigma support, inflates occupied support by the same robot
ellipsoid, and records the unknown/free policy explicitly.  Free support is a
soft search cost, never a safety certificate.
"""
import argparse, heapq, json, time
from pathlib import Path
import numpy as np
from plyfile import PlyData


def _astar(blocked, soft_cost, start, goal):
    start, goal = tuple(map(int, start)), tuple(map(int, goal))
    if any(x < 0 or x >= blocked.shape[i] for i, x in enumerate(start)) or any(x < 0 or x >= blocked.shape[i] for i, x in enumerate(goal)):
        return None
    if blocked[start] or blocked[goal]: return None
    q = [(0.0, 0.0, start)]; came = {start: None}; score = {start: 0.0}
    while q:
        _, _, u = heapq.heappop(q)
        if u == goal: break
        for axis in range(3):
            for sign in (-1, 1):
                v = list(u); v[axis] += sign; v = tuple(v)
                if min(v) < 0 or any(v[i] >= blocked.shape[i] for i in range(3)) or blocked[v]: continue
                ns = score[u] + 1.0 + float(soft_cost[v])
                if ns >= score.get(v, float('inf')): continue
                score[v] = ns; came[v] = u
                heapq.heappush(q, (ns + float(np.linalg.norm(np.asarray(v)-np.asarray(goal))), ns, v))
    if goal not in came: return None
    out=[]; u=goal
    while u is not None: out.append(u); u=came[u]
    return np.asarray(out[::-1])


def ply_components(path):
    v = PlyData.read(str(path))['vertex']
    means = np.column_stack([v[k] for k in ('x','y','z')]).astype(float)
    scales = np.exp(np.column_stack([v['scale_0'],v['scale_1'],v['scale_2']])).astype(float)
    return means, np.einsum('ni,nj->nij', scales, scales)


def load_components(path, key='occupied'):
    d=np.load(path/f'{key}_geometry.npz')
    return np.asarray(d['means'],float), np.asarray(d['covariances'],float)


def support_grid(means, cov, lo, cell, res, sigma=2.0):
    """Rasterise full covariance ellipsoid support (not just its centre)."""
    out=np.zeros(tuple(res),bool)
    if len(means)==0:return out
    radii=sigma*np.sqrt(np.maximum(np.linalg.eigvalsh(cov),1e-12))[:,-1]
    for m,q,r in zip(means,cov,radii):
        low=np.maximum(0,np.floor((m-r-lo)/cell).astype(int)); high=np.minimum(res-1,np.ceil((m+r-lo)/cell).astype(int))
        if np.any(low>high):continue
        axes=[np.arange(low[i],high[i]+1) for i in range(3)]
        ix=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        xyz=lo+(ix+.5)*cell; d=xyz-m; inside=np.einsum('ni,ij,nj->n',d,np.linalg.inv(q),d)<=sigma*sigma
        ix=ix[inside]; out[tuple(ix.T)]=True
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--ply',type=Path,required=True)
    p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resolution',type=int,default=64);p.add_argument('--support-sigma',type=float,default=2.)
    p.add_argument('--unknown-penalty',type=float,default=.25);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    tasks=json.loads(a.tasks.read_text());lo=np.asarray(tasks['bounds']['lo'],float);hi=np.asarray(tasks['bounds']['hi'],float)
    res=np.full(3,a.resolution,int);cell=(hi-lo)/res;pm,pc=ply_components(a.ply);om,oc=load_components(a.geometry,'occupied');fm,fc=load_components(a.geometry,'free')
    axes=np.asarray(tasks.get('robot',{}).get('semi_axes',[.1,.1,.1]),float);rr=float(np.linalg.norm(axes))
    models={'pointcloud_ellipsoid':(pm,pc,None),'gmmap_occupied':(om,oc,None),'gmmap_occupied_free':(om,oc,(fm,fc))};rows=[]
    for name,(means,cov,free) in models.items():
        # Axis-aligned robot covariance is a conservative common footprint;
        # using ||axes||² here would over-inflate every obstacle by the robot
        # diagonal and incorrectly close ordinary doorways.
        occupied=support_grid(means,cov+np.diag(axes)[None]**2,lo,cell,res,a.support_sigma)
        free_support=support_grid(*free,lo,cell,res,a.support_sigma) if free else np.zeros_like(occupied)
        for seed,seed_tasks in sorted(tasks['seeds'].items(),key=lambda x:int(x[0])):
            for task in seed_tasks:
                s=np.floor((np.asarray(task['start'][:3])-lo)/cell).astype(int);g=np.floor((np.asarray(task['goal'][:3])-lo)/cell).astype(int);tick=time.perf_counter()
                soft=(~free_support).astype(float)*(a.unknown_penalty if free else 0.);path=_astar(occupied,soft,s,g)
                row=dict(method=name,seed=int(seed),task=int(task['id']),success=path is not None,query_s=time.perf_counter()-tick,support_sigma=a.support_sigma,robot_radius=rr,occupied_cells=int(occupied.sum()),free_support_cells=int(free_support.sum()),unknown_policy='soft_penalty_only' if free else 'not_applicable')
                if path is not None:
                    xyz=lo+(path+.5)*cell;mask=free_support[tuple(path.T)]
                    row.update(path_length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),goal_error=float(np.linalg.norm(xyz[-1]-np.asarray(task['goal'][:3]))),free_coverage=float(mask.mean()) if free else None,unknown_step_fraction=float((~mask).mean()) if free else None,samples=np.c_[xyz,np.full(len(xyz),task['start'][3])].tolist())
                rows.append(row)
    out=dict(protocol='ellipsoid_support_voxel_astar_v1',resolution=res.tolist(),cell_size=cell.tolist(),support_sigma=a.support_sigma,robot_semi_axes=axes.tolist(),unknown_penalty=a.unknown_penalty,occupied_components=int(len(om)),free_components=int(len(fm)),rows=rows)
    (a.out/'results.json').write_text(json.dumps(out,indent=2,allow_nan=True)+'\n');(a.out/'README.md').write_text('# Validated representation axis\n\nFull anisotropic k-sigma ellipsoid support is rasterised by Mahalanobis support, not centre points. Occupied support is inflated by the same axis-aligned robot covariance. Free support is a soft unknown-space cost, not a collision certificate.\n')

if __name__=='__main__':main()
