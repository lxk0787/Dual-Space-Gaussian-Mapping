#!/usr/bin/env python3
import argparse,json,glob
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for f in a.root.glob('*/runs/splatplan_*/results.json'):
  d=json.loads(f.read_text());scene=f.parts[-4];method=f.parent.name
  for r in d.get('rows',[]): rows.append(dict(scene=scene,method=method,task=r.get('trial'),success=bool(r.get('feasible',False)),path_length=r.get('path_length_scene_units'),wall_s=r.get('wall_s'),goal_error=r.get('goal_error_scene_units')))
 for f in a.root.glob('*/runs/foci/*/*/*.json'):
  d=json.loads(f.read_text());rows.append(dict(scene=f.parts[-6],method=d.get('method'),task=d.get('task'),success=bool(d.get('solver_success',False) and d.get('goal_error',9)<=.1),path_length=d.get('path_length'),wall_s=d.get('wall_s'),goal_error=d.get('goal_error')))
 summary=[]
 for scene in sorted(set(r['scene'] for r in rows)):
  for method in sorted(set(r['method'] for r in rows if r['scene']==scene)):
   q=[r for r in rows if r['scene']==scene and r['method']==method];ok=[r for r in q if r['success']];summary.append(dict(scene=scene,method=method,n=len(q),success=len(ok),success_rate=len(ok)/len(q),path_length_mean=float(np.mean([r['path_length'] for r in ok])) if ok else None,query_s_mean=float(np.mean([r['wall_s'] for r in q if r['wall_s'] is not None])) if q else None,goal_error_mean=float(np.mean([r['goal_error'] for r in ok])) if ok else None))
 (a.out/'scene_method_metrics.json').write_text(json.dumps(summary,indent=2)+'\n');(a.out/'raw_rows.json').write_text(json.dumps(rows,indent=2)+'\n')
 fig,ax=plt.subplots(figsize=(12,5));labels=[s['scene']+'\n'+s['method'] for s in summary];ax.bar(np.arange(len(summary)),[s['success_rate'] for s in summary]);ax.set_xticks(np.arange(len(summary)),labels,rotation=45,ha='right');ax.set_ylabel('common success rate');ax.set_ylim(0,1.05);fig.tight_layout();fig.savefig(a.out/'multiscene_success.png',dpi=180);plt.close(fig)
 # One 3-D gallery per scene: raw surface points, GMMap free centers, robot
 # endpoints and every available planner trajectory.
 from plyfile import PlyData
 for scene in sorted(set(r['scene'] for r in rows)):
  d=a.root/scene;v=PlyData.read(d/'scene.ply')['vertex'];pts=np.array([v[k] for k in ('x','y','z')],float).T;free=np.load(d/'geometry/free_geometry.npz')
  fig=plt.figure(figsize=(10,8));ax=fig.add_subplot(111,projection='3d');sel=np.linspace(0,len(pts)-1,min(2500,len(pts))).astype(int);ax.scatter(pts[sel,0],pts[sel,1],pts[sel,2],s=2,c='gray',alpha=.25,label='original surface points');ax.scatter(free['means'][:,0],free['means'][:,1],free['means'][:,2],s=10,c='limegreen',alpha=.5,label='GMMap free ellipsoid centers')
  for j,m in enumerate(sorted(set(r['method'] for r in rows if r['scene']==scene))):
   for r in [z for z in rows if z['scene']==scene and z['method']==m]:
    f=d/'runs'/m/'results.json'
    if f.exists():
     dd=json.loads(f.read_text());rr=next((z for z in dd.get('rows',[]) if z.get('trial')==r['task']),None);path=np.asarray(rr.get('traj')) if rr and rr.get('traj') is not None else None
     if path is not None:ax.plot(path[:,0],path[:,1],path[:,2],lw=1.4,label=m if r['task']==0 else None)
  ax.set_title(scene+' | original surface + GMMap free ellipsoids + planner trajectories');ax.set_xlabel('x');ax.set_ylabel('y');ax.set_zlabel('z');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(a.out/(scene+'_3d_gallery.png'),dpi=180);plt.close(fig)
 (a.out/'README.md').write_text('# Multi-scene navigation matrix\n\nScenes are Replica office0, office2, room0 plus the Stonehenge protocol report. The representation axis uses a fixed voxel A* over raw points, GMMap occupied, and GMMap occupied+free. The planner axis uses Splat-Nav and FOCI on the GMMap-converted asset. A result is successful only when the upstream solver succeeds and the common goal error is <=0.1 scene units.\n\nThe room0 Splat-Nav high-resolution run was explicitly terminated after exceeding the development wall-time budget; it is not silently counted as a success or failure.\n')
if __name__=='__main__':main()
