#!/usr/bin/env python3
"""Run the frozen common 3-D navigation protocol without hidden retries."""
import argparse, json, subprocess, sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True);p.add_argument('--n',type=int,default=10);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--foci-python',required=True);p.add_argument('--splat-python',required=True);p.add_argument('--ply',type=Path,required=True);p.add_argument('--splat-methods',nargs='+',default=['splatplan']);a=p.parse_args()
 a.root.mkdir(parents=True,exist_ok=True)
 for method in a.splat_methods:
  for seed in a.seeds:
   out=a.root/'splat'/method/f'seed-{seed}'
   out.mkdir(parents=True,exist_ok=True)
   cmd=[a.splat_python,'scripts/run-official-stonehenge-planners.py','--method',method,'--ply',str(a.ply),'--task-file',str(a.tasks),'--seed',str(seed),'--limit',str(a.n),'--device','cpu','--robot-radius','.01','--resolution','60','--out',str(out)]
   subprocess.run(cmd,check=True)
 for seed in a.seeds:
  out=a.root/'splat'/'splatplan_native_free'/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
  subprocess.run([a.splat_python,'scripts/run-official-stonehenge-planners.py','--method','splatplan','--ply',str(a.ply),'--task-file',str(a.tasks),'--seed',str(seed),'--limit',str(a.n),'--device','cpu','--robot-radius','.01','--resolution','60','--native-free',str(a.root/'geometry'/'free_geometry.npz'),'--out',str(out)],check=True)
 for method,flag in (('foci_ellipsoid',[]),('foci_ellipsoid_native_free',['--free'])):
  for seed in a.seeds:
   for task in range(a.n):
    out=a.root/'foci'/method/f'seed-{seed}'/f'task-{task:03d}.json';out.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([a.foci_python,'scripts/run-foci-common-3d.py','--tasks',str(a.tasks),'--seed',str(seed),'--task',str(task),'--out',str(out),'--geometry',str(a.root/'geometry'),*flag],check=True,stdout=subprocess.DEVNULL)
if __name__=='__main__':main()
