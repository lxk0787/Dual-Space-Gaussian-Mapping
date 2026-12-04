#!/usr/bin/env python3
"""Rich scene/representation/trajectory figures for navigation reports."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from plyfile import PlyData
def wire(ax,c,cov,color,alpha=.22):
 w,v=np.linalg.eigh(cov);u=np.linspace(0,2*np.pi,10);t=np.linspace(0,np.pi,6);x=np.outer(np.cos(u),np.sin(t));y=np.outer(np.sin(u),np.sin(t));z=np.outer(np.ones_like(u),np.cos(t));q=np.stack([x.ravel(),y.ravel(),z.ravel()],1)@np.diag(np.sqrt(np.maximum(w,1e-7)))@v.T+c;ax.plot_wireframe(q[:,0].reshape(x.shape),q[:,1].reshape(x.shape),q[:,2].reshape(x.shape),color=color,alpha=alpha,linewidth=.35)
def load_paths(d):
 out=[]
 for f in d.glob('runs/splatplan_*/results.json'):
  method=f.parent.name;data=json.loads(f.read_text())
  for r in data.get('rows',[]):
   if r.get('feasible') and r.get('traj') is not None:out.append((method,np.asarray(r['traj'],float),r.get('trial')))
 for f in d.glob('runs/foci/*/*/*.json'):
  r=json.loads(f.read_text())
  if r.get('samples'):out.append((r.get('method','foci'),np.asarray(r['samples'],float),r.get('task')))
 return out
def one(d,out):
 v=PlyData.read(d/'scene.ply')['vertex'];pts=np.array([v[k] for k in ('x','y','z')],float).T;g=np.load(d/'geometry/occupied_geometry.npz');free=np.load(d/'geometry/free_geometry.npz');paths=load_paths(d);fig=plt.figure(figsize=(16,11));ax=fig.add_subplot(221,projection='3d');sel=np.linspace(0,len(pts)-1,min(3500,len(pts))).astype(int);ax.scatter(pts[sel,0],pts[sel,1],pts[sel,2],s=1,c='gray',alpha=.25,label='raw surface points')
 for i in np.linspace(0,len(g['means'])-1,min(24,len(g['means'])),dtype=int):wire(ax,g['means'][i],g['covariances'][i],'crimson',.35)
 for i in np.linspace(0,len(free['means'])-1,min(24,len(free['means'])),dtype=int):wire(ax,free['means'][i],free['covariances'][i],'limegreen',.3)
 colors=plt.cm.tab10(np.linspace(0,1,max(1,len(paths))))
 for i,(m,p,_) in enumerate(paths):ax.plot(p[:,0],p[:,1],p[:,2],color=colors[i],lw=1.5,label=m)
 ax.set_title('3D scene + occupied/free ellipsoids + paths');ax.set_xlabel('x');ax.set_ylabel('y');ax.set_zlabel('z');ax.legend(fontsize=7)
 ax2=fig.add_subplot(222);ax2.scatter(pts[sel,0],pts[sel,1],s=1,c='lightgray',alpha=.25);ax2.scatter(g['means'][:,0],g['means'][:,1],s=8,c='crimson',alpha=.4,label='occupied');ax2.scatter(free['means'][:,0],free['means'][:,1],s=8,c='limegreen',alpha=.35,label='free')
 for i,(m,p,_) in enumerate(paths):ax2.plot(p[:,0],p[:,1],color=colors[i],lw=1.4,label=m)
 ax2.set_title('Top view: representation and trajectories');ax2.set_aspect('equal','box');ax2.legend(fontsize=7)
 ax3=fig.add_subplot(223);vals=np.linalg.eigvalsh(g['covariances']);ax3.hist(np.sqrt(vals).ravel(),bins=30,color='crimson',alpha=.65,label='occupied sigma');ax3.hist(np.sqrt(np.linalg.eigvalsh(free['covariances'])).ravel(),bins=30,color='limegreen',alpha=.55,label='free sigma');ax3.set_title('GMMap anisotropic scale distribution');ax3.set_xlabel('semi-axis scale');ax3.legend(fontsize=8)
 ax4=fig.add_subplot(224);counts={m:sum(1 for z in paths if z[0]==m) for m,_,_ in paths};ax4.bar(list(counts),list(counts.values()),color=colors[:len(counts)]);ax4.set_title('Returned trajectories by planner');ax4.set_ylabel('count');ax4.tick_params(axis='x',rotation=30)
 fig.suptitle(d.name,fontsize=16);fig.tight_layout();fig.savefig(out/(d.name+'_rich_navigation.png'),dpi=180);plt.close(fig)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 for d in sorted(a.root.iterdir()):
  if (d/'scene.ply').exists() and (d/'geometry/occupied_geometry.npz').exists():one(d,a.out)
if __name__=='__main__':main()
