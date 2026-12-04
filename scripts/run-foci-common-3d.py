#!/usr/bin/env python3
"""FOCI on the common 3-D Gaussian asset, with explicit MUMPS adaptation.

The only free extension is an A* initial-seed bias; FOCI collision cost and
constraints remain unchanged. All output is failure-inclusive and immutable.
"""
import argparse,hashlib,json,os,sys,time,subprocess
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--task',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--free',action='store_true');p.add_argument('--geometry',type=Path);a=p.parse_args()
 if a.out.exists():raise RuntimeError('immutable output exists')
 root=Path('/data/external/navigation_references/foci');sys.path.insert(0,str(root));sys.path.insert(0,'src')
 from gmmapro.navigation.foci_solver_adapter import load_mumps_modules
 load_mumps_modules(root)
 from foci.utils.ply import extract_splat_data
 from foci.planners.planner import Planner
 from gmmapro.navigation.free_support_bias import FreeSupportBias,install_foci_free_initialization
 packet=json.loads(a.tasks.read_text());task=packet['seeds'][str(a.seed)][a.task];ply=Path(packet['asset'])
 means,covs,_,_=extract_splat_data(str(ply));robot_cov=np.diag(np.asarray(packet['robot']['semi_axes'],float)**2)
 # FOCI's existing Planner models an orientation-aware three-body robot; its
 # common adapter uses anisotropic body covariance and the same yaw offsets.
 t=time.perf_counter();planner=Planner(means,covs,robot_cov,10,40);build=time.perf_counter()-t;state=None
 if a.free:
  geom=np.load((a.geometry or Path('/runs/navigation-common-3d-v1/geometry'))/'free_geometry.npz');state=install_foci_free_initialization(planner,FreeSupportBias(geom['means'],geom['covariances']))
 start=np.array(task['start']);goal=np.array(task['goal']);tick=time.perf_counter();row=dict(method='foci_ellipsoid_native_free' if a.free else 'foci_ellipsoid',seed=a.seed,task=a.task,start=start.tolist(),goal=goal.tolist(),solver_success=False)
 try:
  curve,initial=planner.plan(start,goal);sol=planner.solver.stats();dense=np.asarray(curve,float);row.update(solver_success=bool(sol.get('success',False)),solver_status=sol.get('return_status'),iterations=int(sol.get('iter_count',-1)),goal_error=float(np.linalg.norm(dense[-1,:3]-goal[:3])),goal_yaw_error=float(abs(np.arctan2(np.sin(dense[-1,3]-goal[3]),np.cos(dense[-1,3]-goal[3])))),start_error=float(np.linalg.norm(dense[0,:3]-start[:3])),path_length=float(np.linalg.norm(np.diff(dense[:,:3],axis=0),axis=1).sum()),samples=dense.tolist(),initial=np.asarray(initial).tolist())
 except Exception as e:row['error']=repr(e)
 if state is not None:
  row['free_state']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in state.items()}
 row.update(wall_s=time.perf_counter()-tick,build_s=build);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
