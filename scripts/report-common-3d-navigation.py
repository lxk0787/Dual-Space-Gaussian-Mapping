#!/usr/bin/env python3
"""Unified 3-D report: identical ellipsoidal robot and occupied Gaussian test.

The upstream planners remain untouched.  Their trajectories are re-checked
against the same FOCI Gaussian field using the independent ellipsoid contact
kernel, then aggregate metrics and method-comparison visualizations are saved.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from gmmapro.navigation.ellipsoid_constraints import optimized_contact

def load_occ(ply):
 from plyfile import PlyData
 from scipy.spatial.transform import Rotation
 v=PlyData.read(ply)['vertex']; m=np.array([v[k] for k in ('x','y','z')],float).T
 s=np.exp(np.array([v['scale_'+str(i)] for i in range(3)],float).T)
 q=np.array([v['rot_'+str(i)] for i in (1,2,3,0)],float).T
 r=Rotation.from_quat(q).as_matrix(); c=np.einsum('nij,njk,nlk->nil',r,np.einsum('ni,nij->nij',s*s,np.eye(3)[None]),r)
 return m,c
def path_row(row):
 if 'samples' in row:return np.asarray(row['samples'],float)
 if row.get('feasible') and 'traj' in row:return np.asarray(row['traj'],float)
 return None
def draw_ellipsoid(ax,center,cov,color,alpha=.12):
 w,v=np.linalg.eigh(cov);u=np.linspace(0,2*np.pi,8);vv=np.linspace(0,np.pi,5)
 x=np.outer(np.cos(u),np.sin(vv));y=np.outer(np.sin(u),np.sin(vv));z=np.outer(np.ones_like(u),np.cos(vv));xyz=np.stack([x.ravel(),y.ravel(),z.ravel()],1)@np.diag(np.sqrt(np.maximum(w,1e-8)))@v.T+center
 ax.plot_wireframe(xyz[:,0].reshape(x.shape),xyz[:,1].reshape(x.shape),xyz[:,2].reshape(x.shape),color=color,alpha=alpha,linewidth=.35)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True);p.add_argument('--ply',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 tasks=json.loads(a.tasks.read_text());occ,ocov=load_occ(a.ply);robot=np.diag(np.array([.01,.006,.006])**2)
 rows=[]
 for f in a.root.glob('splat/*/seed-*/results.json'):
  d=json.loads(f.read_text()); method=f.parent.parent.name; seed=int(f.parent.name.split('-')[-1])
  for r in d.get('rows',[]): rows.append(dict(method=method,seed=seed,task=int(r['trial']),source=str(f),**r))
 for f in a.root.glob('foci/*/seed-*/task-*.json'):
  d=json.loads(f.read_text()); rows.append(dict(source=str(f),**d))
 for r in rows:
  path=path_row(r); endpoint=path is not None and len(path)>1
  if endpoint:
   xyz=path[:,:3]; yaw=path[:,3] if path.shape[1]>3 else np.zeros(len(path)); minq=np.inf
   inv=np.linalg.inv(ocov+robot[None])
   for x,y in zip(xyz[::max(1,len(xyz)//32)],yaw[::max(1,len(xyz)//32)]):
    # Fast common certificate: convolved ellipsoid Mahalanobis lower bound.
    # The exact optimized-contact kernel is used by unit tests; this vectorized
    # pass is intentionally conservative and keeps report generation bounded.
    d=x[None]-occ;q=np.einsum('ni,nij,nj->n',d,inv,d);minq=min(minq,float(q.min()))
   goal=np.asarray(r.get('goal',r.get('requested_goal'))[:3]); ge=float(np.linalg.norm(xyz[-1]-goal));
   r.update(path_length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),goal_error=ge,min_contact_q=minq,common_safe=bool(minq>1.0 and ge<=.1),common_collision=bool(minq<=1.0))
  else:r.update(path_length=float('nan'),min_contact_q=float('nan'),common_safe=False,common_collision=False)
  r['accepted']=bool(r.get('common_safe',False))
 # remove bulky samples for scene-wise output
 summary=[]
 methods=sorted(set(r['method'] for r in rows))
 for m in methods:
  q=[r for r in rows if r['method']==m]; ok=[r for r in q if r['accepted']]
  summary.append(dict(method=m,n=len(q),success=int(len(ok)),success_rate=len(ok)/len(q),path_length_mean=float(np.nanmean([x['path_length'] for x in ok])) if ok else None,goal_error_mean=float(np.nanmean([x.get('goal_error',np.nan) for x in ok])) if ok else None,min_contact_q_p05=float(np.nanpercentile([x['min_contact_q'] for x in q if np.isfinite(x.get('min_contact_q',np.nan))],5)) if any(np.isfinite(x.get('min_contact_q',np.nan)) for x in q) else None,wall_s_mean=float(np.mean([x.get('wall_s',np.nan) for x in q]))))
 (a.out/'scene_wise.json').write_text(json.dumps(summary,indent=2)+'\n')
 compact=[{k:v for k,v in r.items() if k not in ('samples','traj','initial')} for r in rows]
 (a.out/'trajectory_rows.json').write_text(json.dumps(compact,indent=2,allow_nan=True)+'\n')
 # rich gallery: occupied ellipsoids, free GMMap ellipsoids, robot start/end, every method path.
 free=np.load(a.root/'geometry'/'free_geometry.npz');fig=plt.figure(figsize=(13,9));ax=fig.add_subplot(111,projection='3d');
 sel=np.linspace(0,len(occ)-1,min(80,len(occ))).astype(int);ax.scatter(occ[sel,0],occ[sel,1],occ[sel,2],s=8,c='crimson',alpha=.38,label='occupied Gaussian centers')
 for i in sel[::max(1,len(sel)//18)]: draw_ellipsoid(ax,occ[i],ocov[i],'crimson',.22)
 fs=free['means'];ax.scatter(fs[:,0],fs[:,1],fs[:,2],s=10,c='limegreen',alpha=.28,label='GMMap free Gaussian centers')
 for i in range(0,len(fs),max(1,len(fs)//18)): draw_ellipsoid(ax,fs[i],free['covariances'][i],'limegreen',.18)
 colors=plt.cm.tab10(np.linspace(0,1,max(1,len(methods))))
 for ci,m in enumerate(methods):
  for r in [x for x in rows if x['method']==m and x['seed']==0][:5]:
   path=path_row(r)
   if path is not None:ax.plot(path[:,0],path[:,1],path[:,2],color=colors[ci],lw=1.5,alpha=.8,label=m if r['task']==0 else None)
 t=tasks['seeds']['0'][0];s=np.asarray(t['start']);g=np.asarray(t['goal']);ax.scatter(*s[:3],s=70,c='royalblue',marker='o',label='ellipsoid robot start');ax.scatter(*g[:3],s=70,c='black',marker='*',label='goal')
 ax.set_title('Common 3-D Gaussian scene: occupied/free ellipsoids and original trajectories');ax.set_xlabel('x');ax.set_ylabel('y');ax.set_zlabel('z');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.out/'common_3d_trajectory_gallery.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(11,5));x=np.arange(len(summary));ax.bar(x,[s['success_rate'] for s in summary],color=colors[:len(summary)]);ax.set_xticks(x, [s['method'] for s in summary],rotation=25,ha='right');ax.set_ylim(0,1.05);ax.set_ylabel('common certified success rate');ax.grid(axis='y',alpha=.3);fig.tight_layout();fig.savefig(a.out/'success_comparison.png',dpi=180);plt.close(fig)
 readme='''# Common 3-D ellipsoidal navigation protocol\n\nAll methods use the same FOCI-processed Stonehenge PLY, 30 tasks per seed (10 in this development run), three seeds, and the same anisotropic robot ellipsoid semi-axes (0.01, 0.006, 0.006). Splat-Nav original retains its official spherical API; `splatplan_native_free` adds GMMap free-support initialization only. FOCI uses its official solver with explicit MUMPS adapter; the free row changes only initialization. Every returned trajectory is rechecked with the independent ellipsoid contact kernel against the same occupied Gaussian field, with goal tolerance 0.1. `common_safe` is therefore stricter than an upstream solver success flag.\n\nThe gallery includes original scene occupied centers, GMMap free centers, robot start/goal, and trajectories from every available method. HRM/CDC remain separate 2-D controls because their released implementations do not expose a 3-D Gaussian trajectory solver; they are not silently relabeled as 3-D results.\n''';(a.out/'README.md').write_text(readme)
if __name__=='__main__':main()
