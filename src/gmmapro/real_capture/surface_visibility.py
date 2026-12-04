"""Visibility DIAGNOSTICS for measured tread points, not collision permission."""
import numpy as np

VISIBILITY_NAMES=('outside_fov','unknown_depth','occluded','surface_match','free_contradiction','uncertain')


def classify_surface_points(points,depth,K,world_from_camera):
    points=np.asarray(points,float).reshape(-1,3);depth=np.asarray(depth,float);K=np.asarray(K,float)
    T=np.linalg.inv(np.asarray(world_from_camera,float));pc=points@T[:3,:3].T+T[:3,3]
    h,w=depth.shape;uv=pc@K.T;uv=np.rint(uv[:,:2]/np.maximum(uv[:,2:],1e-12)).astype(int)
    visible=(pc[:,2]>.2)&(pc[:,2]<12)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
    status=np.zeros(len(points),np.int8);ids=np.flatnonzero(visible)
    if not len(ids):return status
    xx,yy=uv[ids].T
    samples=np.array([depth[yy+dy,xx+dx] for dy in [-1,0,1] for dx in [-1,0,1]])
    valid=((samples>.2)&(samples<12)&np.isfinite(samples)).all(0);status[ids]=1
    ids=ids[valid];samples=samples[:,valid]
    if not len(ids):return status
    observed=np.median(samples,axis=0);delta=observed-pc[ids,2];tolerance=.04+.02*pc[ids,2]
    status[ids]=5;status[ids[delta< -tolerance]]=2;status[ids[abs(delta)<=tolerance]]=3
    # The entire tiny pixel patch must have farther measured background; a
    # missing/out-of-view ray is NEVER evidence contradicting occupied space.
    free=samples.min(0)-pc[ids,2]>.135+.02*pc[ids,2]
    status[ids[free]]=4
    return status
