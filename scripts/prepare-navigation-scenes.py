#!/usr/bin/env python3
"""Create reproducible navigation assets from existing meshes and Stonehenge.

The mesh itself is the scene source.  The exported PLY is only a planner input
adapter (sampled surface points with isotropic initial covariance); GMMap is
then built online from this same scene, so no planner receives privileged GT.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from plyfile import PlyData,PlyElement

def write_gaussian(points,out,scale):
 n=len(points); q=np.zeros((n,4),np.float32);q[:,0]=1.;
 arr=np.empty(n,dtype=[('x','f4'),('y','f4'),('z','f4'),('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4'),('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),('opacity','f4')])
 arr['x']=points[:,0];arr['y']=points[:,1];arr['z']=points[:,2];arr['scale_0']=np.log(scale);arr['scale_1']=np.log(scale);arr['scale_2']=np.log(scale);arr['rot_0']=1.;arr['rot_1']=arr['rot_2']=arr['rot_3']=0.;arr['f_dc_0']=arr['f_dc_1']=arr['f_dc_2']=0.;arr['opacity']=4.
 PlyData([PlyElement.describe(arr,'vertex')],text=False).write(out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--points',type=int,default=18000);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 import open3d as o3d
 scenes={'replica_office0':Path('/data/Replica/office0_mesh.ply'),'replica_office2':Path('/data/Replica/office2_mesh.ply'),'replica_room0':Path('/data/Replica/room0_mesh.ply')}
 for name,src in scenes.items():
  mesh=o3d.io.read_triangle_mesh(str(src));mesh.remove_duplicated_vertices();mesh.remove_degenerate_triangles();
  if len(mesh.vertices): pc=mesh.sample_points_uniformly(number_of_points=a.points);pts=np.asarray(pc.points).astype(np.float32)
  else:
   v=PlyData.read(src)['vertex'];raw=np.array([v[k] for k in ('x','y','z')],float).T; rng=np.random.default_rng(0);idx=rng.choice(len(raw),min(a.points,len(raw)),replace=False);pts=raw[idx].astype(np.float32)
  scale=float(np.clip(np.median(np.linalg.norm(pts[1:]-pts[:-1],axis=1))*1.5,.005,.03));d=a.out/name;d.mkdir(parents=True,exist_ok=True);write_gaussian(pts,d/'scene.ply',scale);manifest=dict(scene=name,source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),points=len(pts),initial_sigma=scale,units='Replica mesh metric units',source_type='mesh sampled to planner adapter; not GT labels');(d/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
