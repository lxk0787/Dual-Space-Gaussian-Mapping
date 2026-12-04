#!/usr/bin/env python3
"""Generate deterministic geometry-only navigation stress-test scenes."""
import argparse,json
from pathlib import Path
import numpy as np
from plyfile import PlyElement,PlyData
def write(points,path,sigma=.025):
 n=len(points);a=np.empty(n,dtype=[('x','f4'),('y','f4'),('z','f4'),('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4'),('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),('opacity','f4')]);a['x'],a['y'],a['z']=points.T;a['scale_0']=a['scale_1']=a['scale_2']=np.log(sigma);a['rot_0']=1.;a['rot_1']=a['rot_2']=a['rot_3']=0.;a['f_dc_0']=a['f_dc_1']=a['f_dc_2']=0.;a['opacity']=4.;PlyData([PlyElement.describe(a,'vertex')]).write(path)
def plane(x_range,y_range,n=1200):
 u=np.linspace(*x_range,int(np.sqrt(n)));v=np.linspace(*y_range,int(np.sqrt(n)));return np.stack(np.meshgrid(u,v),-1).reshape(-1,2)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 xy=plane((-1,1),(0,10),1600);corr=np.vstack([np.c_[xy[:,0],xy[:,1],np.zeros(len(xy))],np.c_[xy[:,0],xy[:,1],np.full(len(xy),2.)],np.c_[np.full(len(xy),-1.),xy[:,1],xy[:,0]+1],np.c_[np.full(len(xy),1.),xy[:,1],xy[:,0]+1]])
 pts=[]
 for x in [-2,-.7,.7,2]:
  for y in [2,4,6,8]:
   t=np.linspace(0,2*np.pi,100,endpoint=False);pts.append(np.c_[x+.22*np.cos(t),y+.22*np.sin(t),np.full(len(t),.8)])
 pillars=np.vstack(pts+[np.c_[np.linspace(-3,3,700),np.zeros(700),np.zeros(700)]])
 wall=plane((-3,3),(0,3),1600);keep=np.abs(wall[:,0])>.65;door=np.vstack([np.c_[wall[keep,0],np.full(keep.sum(),5.),wall[keep,1]],np.c_[np.linspace(-3,3,700),np.zeros(700),np.zeros(700)]])
 for name,pts in {'synthetic_narrow_corridor':corr,'synthetic_pillar_field':pillars,'synthetic_doorway':door}.items():
  d=a.out/name;d.mkdir(parents=True,exist_ok=True);write(pts.astype(np.float32),d/'scene.ply');(d/'manifest.json').write_text(json.dumps({'scene':name,'points':len(pts),'units':'meters','controlled_stress_test':True},indent=2)+'\n')
if __name__=='__main__':main()
