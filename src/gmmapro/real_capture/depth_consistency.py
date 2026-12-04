"""Multi-view observed-free contradictions, not absence/occlusion carving.

Only valid background depth FARTHER than a source surface is negative evidence.
Unknown depth, nearer occluders, and a mixed-depth boundary never count as free.
This is offline estimated-pose preprocessing, not physical safety inference.
"""
import cv2,numpy as np


def conservative_depth(depth):
    depth=np.asarray(depth,np.float32);valid=depth>.2
    minimum=cv2.erode(depth,np.ones((3,3),np.uint8))
    all_valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    return minimum,all_valid


def free_contradictions(points,K,source_pose,views,*,minimum_views=3,tolerance=.135,relative=.02):
    points=np.asarray(points,float).reshape(-1,3);world=points@source_pose[:3,:3].T+source_pose[:3,3]
    counts=np.zeros(len(points),np.uint16);first=np.full(len(points),np.inf);last=np.full(len(points),-np.inf)
    for T,depth,valid,timestamp in views:
        inv=np.linalg.inv(T);p=world@inv[:3,:3].T+inv[:3,3];uv=p@K.T;uv=np.rint(uv[:,:2]/np.maximum(uv[:,2:],1e-10)).astype(np.int64)
        h,w=depth.shape;good=(p[:,2]>.2)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
        ids=np.flatnonzero(good);x,y=uv[ids].T;observed=depth[y,x]
        clear=valid[y,x]&(observed>p[ids,2]+tolerance+relative*p[ids,2]);ids=ids[clear]
        counts[ids]+=1;first[ids]=np.minimum(first[ids],timestamp);last[ids]=np.maximum(last[ids],timestamp)
    return (counts>=minimum_views)&(last-first>=2.),counts
