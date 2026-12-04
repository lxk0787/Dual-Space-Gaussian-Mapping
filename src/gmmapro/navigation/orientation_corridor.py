"""Small orientation-slice initializer with continuous transition validation.

Inspired by the C-slice/bridge principle, NOT an implementation of HRM sweep
intervals or its official benchmark. All nodes and transitions share the final
robot, occupied and free-cell contracts.
"""
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .ellipsoid_constraints import certify_pose_segment


def orientation_corridor_seed(start,goal,corridor,offsets,body_shapes,occupied_means,
                              occupied_shapes,*,yaw_slices=9,max_depth=10):
    tick=time.perf_counter();start=np.asarray(start,float);goal=np.asarray(goal,float)
    if start.shape!=(4,) or goal.shape!=(4,) or not np.isfinite([start,goal]).all():raise ValueError('poses')
    angles=np.unique(np.r_[np.linspace(-np.pi,np.pi,yaw_slices),start[3],goal[3]])
    candidates=[start,goal]+[np.r_[p,yaw] for p in corridor.means for yaw in angles]
    nodes=np.asarray(candidates);valid=[]
    for p in nodes:
        valid.append(all(np.max(corridor.margins(p,o,q))>1e-6 for o,q in zip(offsets,body_shapes)))
    if not valid[0] or not valid[1]:
        return dict(success=False,reason='endpoint_not_contained',elapsed_s=time.perf_counter()-tick)
    pairs=[];weights=[];checks=0
    for i in range(len(nodes)):
        if not valid[i]:continue
        for j in range(i+1,len(nodes)):
            if not valid[j]:continue
            # Keep yaw locally adjacent except exact endpoints; interpolation
            # uses unwrapped yaw and is checked continuously, never modulo jumps.
            if i>1 and abs(nodes[i,3]-nodes[j,3])>2*np.pi/(yaw_slices-1)+1e-8:continue
            cert=certify_pose_segment(nodes[i],nodes[j],offsets,body_shapes,occupied_means,occupied_shapes,
                corridor.means,corridor.shapes,require_free=True,max_depth=max_depth)
            checks+=1
            if cert.certified:
                cost=float(np.linalg.norm(nodes[i,:3]-nodes[j,:3])+.1*abs(nodes[i,3]-nodes[j,3]))+1e-12
                pairs.extend([(i,j),(j,i)]);weights.extend([cost,cost])
    graph=csr_matrix((weights,tuple(np.asarray(pairs,int).T)) if pairs else (len(nodes),len(nodes)),shape=(len(nodes),len(nodes)))
    distance,previous=dijkstra(graph,indices=0,return_predecessors=True)
    if not np.isfinite(distance[1]):return dict(success=False,reason='no_certified_orientation_path',checks=checks,elapsed_s=time.perf_counter()-tick)
    at=1;ids=[at]
    while at!=0:at=int(previous[at]);ids.append(at)
    ids.reverse()
    return dict(success=True,poses=nodes[ids],checks=checks,elapsed_s=time.perf_counter()-tick,
        reason='continuous_transition_certificates',nodes=len(nodes),edges=len(pairs)//2)


def seed_controls(poses,count):
    poses=np.asarray(poses,float)
    length=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)+.3*np.abs(np.diff(poses[:,3]))
    parameter=np.r_[0,np.cumsum(length)]
    if parameter[-1]<=0:return np.repeat(poses[:1],count,axis=0)
    values=np.linspace(0,parameter[-1],count)
    return np.array([np.interp(values,parameter,poses[:,d]) for d in range(4)]).T
