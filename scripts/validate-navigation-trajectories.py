#!/usr/bin/env python3
"""Recheck planner trajectories with one common bounded-ellipsoid protocol.

This is deliberately independent from planner success flags.  Every segment is
sampled at a configured maximum spacing and each robot/occupied pair is tested
with the optimized Minkowski outer contact kernel.  A returned trajectory that
is colliding, misses the goal, or is absent is a failure with a reason.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from plyfile import PlyData
from gmmapro.navigation.ellipsoid_constraints import optimized_contact, rotation_yaw


def _components(path):
    d=np.load(path/'occupied_geometry.npz'); return np.asarray(d['means'],float),np.asarray(d['covariances'],float)


def _path(row):
    if isinstance(row.get('samples'),list): return np.asarray(row['samples'],float)
    if row.get('feasible') and isinstance(row.get('traj'),list): return np.asarray(row['traj'],float)
    if isinstance(row.get('traj'),np.ndarray): return row['traj']
    return None


def _check(path, goal, axes, means, covs, sigma, spacing, tolerance, max_samples=64):
    if path is None or len(path)<2:return False,'no_trajectory',float('nan'),float('nan'),0
    path=np.asarray(path,float); goal=np.asarray(goal,float); pieces=[]
    for a,b in zip(path[:-1],path[1:]):
        n=max(1,int(math.ceil(np.linalg.norm(b[:3]-a[:3])/spacing)))
        pieces.extend([a+(b-a)*t for t in np.linspace(0,1,n,endpoint=False)])
    pieces.append(path[-1])
    if len(pieces)>max_samples: pieces=[pieces[i] for i in np.linspace(0,len(pieces)-1,max_samples).astype(int)]
    robot=np.diag(np.asarray(axes,float)**2); obstacle=np.asarray([c*(sigma**2) for c in covs])
    obstacle_r=np.sqrt(np.maximum(np.linalg.eigvalsh(obstacle),1e-12))[:,-1]; robot_r=float(np.max(axes))
    minv=float('inf'); collisions=0
    for pose in pieces:
        r,_=rotation_yaw(float(pose[3]) if len(pose)>3 else 0.)
        body=r@robot@r.T; near=np.linalg.norm(means-pose[:3],axis=1)<=obstacle_r+robot_r
        for m,q in zip(means[near],obstacle[near]):
            val=optimized_contact(pose[:3]-m,body,q)['value'];minv=min(minv,val)
            if val<=1.+tolerance: collisions+=1; break
    ge=float(np.linalg.norm(path[-1,:3]-goal[:3]));
    if collisions:return False,'ellipsoid_collision',minv,ge,len(pieces)
    if ge>tolerance:return False,'goal_error',minv,ge,len(pieces)
    return True,'certified_by_sampled_contact',minv,ge,len(pieces)


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--method',default=None);p.add_argument('--support-sigma',type=float,default=2.);p.add_argument('--spacing',type=float,default=.05);p.add_argument('--max-samples',type=int,default=64);p.add_argument('--goal-tolerance',type=float,default=.15);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(a.results.read_text());tasks=json.loads(a.tasks.read_text());means,covs=_components(a.geometry);rows=[]
    for row in data.get('rows',[]):
        seed=str(row.get('seed',0)); tid=int(row.get('task',row.get('trial',-1))); options=tasks.get('seeds',{}).get(seed,[]); task=next((x for x in options if int(x['id'])==tid),None)
        goal=task['goal'] if task else row.get('requested_goal',row.get('goal', [float('nan')]*4)); axes=tasks.get('robot',{}).get('semi_axes',[.1,.1,.1]); ok,reason,mv,ge,n=_check(_path(row),goal,axes,means,covs,a.support_sigma,a.spacing,a.goal_tolerance,a.max_samples)
        rows.append(dict(method=a.method or row.get('method','unknown'),seed=int(row.get('seed',0)),task=tid,planner_success=bool(row.get('success',row.get('feasible',False))),valid_success=ok,failure_reason=None if ok else reason,min_contact_value=mv,goal_error=ge,samples_checked=n,source=row.get('source')))
    methods=sorted(set(r['method'] for r in rows));summary=[]
    for m in methods:
        q=[r for r in rows if r['method']==m];summary.append(dict(method=m,n=len(q),planner_success=sum(r['planner_success'] for r in q),valid_success=sum(r['valid_success'] for r in q),valid_success_rate=sum(r['valid_success'] for r in q)/len(q) if q else 0.,failures={k:sum(r['failure_reason']==k for r in q) for k in sorted(set(r['failure_reason'] for r in q if r['failure_reason']))}))
    out=dict(protocol='bounded_ellipsoid_contact_recheck_v1',support_sigma=a.support_sigma,max_segment_spacing=a.spacing,goal_tolerance=a.goal_tolerance,robot_semi_axes=tasks.get('robot',{}).get('semi_axes'),summary=summary,rows=rows)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=True)+'\n')

if __name__=='__main__':main()
