#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from plyfile import PlyData

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=30);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--ply',type=Path,default=Path('/data/external/navigation_benchmarks/stonehenge/foci_official.ply'));p.add_argument('--robot-semi-axes',type=float,nargs=3,default=[.01,.006,.006]);a=p.parse_args()
 v=PlyData.read(a.ply)['vertex'];means=np.array([v[k] for k in ('x','y','z')],float).T
 lo,hi=means.min(0),means.max(0);center=(lo+hi)/2;radius=.42*min(hi[0]-lo[0],hi[1]-lo[1]);z0=float(np.quantile(means[:,2],.5))
 # FOCI's processed Stonehenge is normalized (~0.6 scene units wide).  Use a
 # metric-calibrated ellipsoid in that same coordinate system; .01 is the
 # published Splat-Nav radius and the other axes preserve anisotropy.
 packet=dict(asset=str(a.ply),asset_sha256=hashlib.sha256(a.ply.read_bytes()).hexdigest(),bounds={'lo':lo.tolist(),'hi':hi.tolist()},center=center.tolist(),radius=radius,z_reference=z0,robot=dict(semi_axes=list(a.robot_semi_axes)),seeds={})
 for seed in a.seeds:
  rng=np.random.default_rng(seed);tasks=[]
  for i in range(a.n):
   phase=2*np.pi*(i+rng.uniform(-.2,.2))/a.n
   z=z0+rng.uniform(-.08,.08);a0=center+np.array([radius*np.cos(phase),radius*np.sin(phase),z-center[2]])
   b0=center+np.array([radius*np.cos(phase+np.pi),radius*np.sin(phase+np.pi),z-center[2]])
   yaw=float(np.arctan2(b0[1]-a0[1],b0[0]-a0[0]));tasks.append(dict(id=i,start=[*a0,yaw],goal=[*b0,yaw]))
  packet['seeds'][str(seed)]=tasks
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(packet,indent=2)+'\n')
if __name__=='__main__':main()
