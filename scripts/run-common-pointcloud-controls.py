#!/usr/bin/env python3
"""Point-cloud and voxel controls on the same raw 3-D scene/tasks.

These controls deliberately do not consume Gaussian covariances or GMMap free
components.  They isolate the representation gain from the planner code.
"""
import argparse,json,heapq,math
from pathlib import Path
import numpy as np
from plyfile import PlyData
def astar(block,start,goal):
 sh=block.shape; s=tuple(np.clip(start,0,np.array(sh)-1)); g=tuple(np.clip(goal,0,np.array(sh)-1)); q=[(0,s)]; came={s:None}; cost={s:0.}
 while q:
  _,u=heapq.heappop(q)
  if u==g:break
  for k in range(6):
   d=np.zeros(3,int);d[k//2]=1 if k%2==0 else -1;v=tuple(np.array(u)+d)
   if min(v)<0 or any(v[i]>=sh[i] for i in range(3)) or block[v] or v in came:continue
   cost[v]=cost[u]+1; came[v]=u; h=np.linalg.norm(np.array(v)-g);heapq.heappush(q,(cost[v]+h,v))
 if g not in came:return None
 out=[];u=g
 while u is not None:out.append(u);u=came[u]
 return np.asarray(out[::-1],float)
def main():
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--ply',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resolution',type=int,default=64);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 v=PlyData.read(a.ply)['vertex'];pts=np.array([v[k] for k in ('x','y','z')],float).T;task=json.loads(a.tasks.read_text());lo=np.array(task['bounds']['lo']);hi=np.array(task['bounds']['hi']);res=np.array([a.resolution]*3);cell=(hi-lo)/res;idx=np.floor((pts-lo)/cell).astype(int);idx=np.clip(idx,0,res-1);block=np.zeros(tuple(res),bool);block[tuple(idx.T)]=True
 # conservative one-cell dilation is the voxel baseline's robot inflation.
 for ax in range(3):block|=np.roll(block,1,ax);block|=np.roll(block,-1,ax)
 rows=[]
 for seed in a.seeds:
  for t in task['seeds'][str(seed)]:
   s=np.floor((np.array(t['start'][:3])-lo)/cell).astype(int);g=np.floor((np.array(t['goal'][:3])-lo)/cell).astype(int);path=astar(block,s,g);r=dict(method='voxel_astar',seed=seed,task=t['id'],start=t['start'],goal=t['goal'],success=path is not None)
   if path is not None:
    xyz=lo+(path+.5)*cell;r['samples']=np.c_[xyz,np.full(len(xyz),t['start'][3])].tolist();r['path_length']=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum());r['goal_error']=float(np.linalg.norm(xyz[-1]-np.array(t['goal'][:3])));r['wall_s']=0.
   rows.append(r)
 (a.out/'results.json').write_text(json.dumps(dict(method='voxel_astar',resolution=a.resolution,cell_size=cell.tolist(),rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
