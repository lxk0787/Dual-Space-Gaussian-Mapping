#!/usr/bin/env python3
"""Aggregate validated navigation runs and make compact paper-ready figures."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

def _wire(ax, c, q, color):
    w,v=np.linalg.eigh(q); u=np.linspace(0,2*np.pi,12); z=np.linspace(0,np.pi,6)
    xyz=np.stack([np.outer(np.cos(u),np.sin(z)).ravel(),np.outer(np.sin(u),np.sin(z)).ravel(),np.outer(np.ones_like(u),np.cos(z)).ravel()],1)
    xyz=xyz@np.diag(np.sqrt(np.maximum(w,1e-9)))@v.T+c
    ax.plot_wireframe(xyz[:,0].reshape(12,6),xyz[:,1].reshape(12,6),xyz[:,2].reshape(12,6),color=color,alpha=.18,linewidth=.3)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rep=[]
    for f in sorted((a.root/'representation').glob('*/validated.json')):
        d=json.loads(f.read_text()); scene=f.parent.name
        for s in d['summary']: rep.append(dict(scene=scene,axis=s['method'],**s))
    planners=[]
    for f in sorted((a.root/'planners').glob('*.json')):
        d=json.loads(f.read_text()); stem=f.stem[len('stonehenge_'):] if f.stem.startswith('stonehenge_') else f.stem; method=stem.rsplit('_',1)[0]; item=dict(d['summary'][0]); item['method']=method; item['run']=f.stem; planners.append(item)
    (a.out/'representation_summary.json').write_text(json.dumps(rep,indent=2)+'\n')
    (a.out/'planner_summary.json').write_text(json.dumps(planners,indent=2)+'\n')
    lines=['# Validated navigation report (2026-10-18)','',
           'This report supersedes earlier centre-only navigation headline tables. A trajectory is counted as `valid_success` only after independent bounded-ellipsoid contact recheck with 2σ occupied support, the task robot ellipsoid, 0.05 m maximum segment sampling, and 0.15 m goal tolerance. Planner success is retained separately. The representation axis uses the same 64³ grid, tasks, and robot for pointcloud, occupied GMMap, and occupied+free GMMap; free support is a soft unknown-space cost, not a safety certificate.']
    lines += ['', '## Representation axis', '', '| scene | method | n | planner | independently valid | rate | failure counts |','|---|---|---:|---:|---:|---:|---|']
    for r in rep: lines.append(f"| {r['scene']} | {r['axis']} | {r['n']} | {r['planner_success']} | {r['valid_success']} | {r['valid_success_rate']:.3f} | {r['failures']} |")
    for title, subset in [('Replica Splat-Plan recheck',[r for r in planners if r['run'].startswith('replica_')]),('Stonehenge planner recheck',[r for r in planners if r['run'].startswith('stonehenge_')])]:
        lines += ['', f'## {title}', '', '| run | method | n | planner | independently valid | rate | failures |','|---|---|---:|---:|---:|---:|---|']
        for r in subset: lines.append(f"| {r['run']} | {r['method']} | {r['n']} | {r['planner_success']} | {r['valid_success']} | {r['valid_success_rate']:.3f} | {r['failures']} |")
    (a.out/'README.md').write_text('\n'.join(lines)+'\n')
    if rep:
        scenes=sorted(set(r['scene'] for r in rep));methods=sorted(set(r['axis'] for r in rep));x=np.arange(len(scenes));w=.8/len(methods);fig,ax=plt.subplots(figsize=(12,5))
        for i,m in enumerate(methods): ax.bar(x+(i-(len(methods)-1)/2)*w,[next(r['valid_success_rate'] for r in rep if r['scene']==s and r['axis']==m) for s in scenes],w,label=m)
        ax.set_xticks(x,scenes,rotation=25,ha='right');ax.set_ylim(0,1.05);ax.set_ylabel('independent valid success rate');ax.grid(axis='y',alpha=.3);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.out/'representation_valid_success.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,4));fails=[]
        for r in rep:
            for k,v in r['failures'].items(): fails.append((r['scene'],r['axis'],k,v))
        labels=sorted(set(k for _,_,k,_ in fails));
        for i,k in enumerate(labels): ax.bar(np.arange(len(fails)),[v if kk==k else 0 for _,_,kk,v in fails],label=k)
        ax.set_ylabel('failure count');ax.set_title('Independent validation failure categories');ax.legend();fig.tight_layout();fig.savefig(a.out/'failure_categories.png',dpi=180);plt.close(fig)
        # One figure per scene keeps the original geometry, occupied/free
        # ellipsoid supports, and only independently valid trajectories.
        for scene in scenes:
            base=Path('/runs/navigation-scenes-v2') if scene.startswith('replica_') else Path('/runs/navigation-synthetic-v1')
            taskp=base/scene/'tasks.json'; geomp=base/scene/'geometry'; resultp=a.root/'representation'/scene/'results.json'
            if not taskp.exists(): continue
            td=json.loads(taskp.read_text()); gd=np.load(geomp/'occupied_geometry.npz'); fd=np.load(geomp/'free_geometry.npz');
            fig=plt.figure(figsize=(11,8)); ax=fig.add_subplot(111,projection='3d'); om,oc=gd['means'],gd['covariances']; fm=fd['means']
            ax.scatter(om[:,0],om[:,1],om[:,2],s=8,c='crimson',alpha=.35,label='occupied GMMap')
            for i in np.linspace(0,len(om)-1,min(16,len(om))).astype(int): _wire(ax,om[i],oc[i],'crimson')
            ax.scatter(fm[:,0],fm[:,1],fm[:,2],s=5,c='limegreen',alpha=.18,label='free GMMap')
            dat=json.loads(resultp.read_text()) if resultp.exists() else {'rows':[]}; val=json.loads((a.root/'representation'/scene/'validated.json').read_text())
            vmap={(r['method'],r['seed'],r['task']):r['valid_success'] for r in val['rows']}; cols={'pointcloud_ellipsoid':'tab:blue','gmmap_occupied':'tab:orange','gmmap_occupied_free':'tab:green'}
            for r in dat.get('rows',[]):
                if r.get('seed')!=0 or not r.get('success') or (r['method'],r['seed'],r['task']) not in vmap: continue
                path=np.asarray(r.get('samples')); ok=vmap[(r['method'],r['seed'],r['task'])];
                if ok: ax.plot(path[:,0],path[:,1],path[:,2],color=cols.get(r['method'],'k'),lw=1.8,label=r['method'])
            first=td['seeds']['0'][0]; ax.scatter(*np.asarray(first['start'])[:3],c='royalblue',s=60,label='start'); ax.scatter(*np.asarray(first['goal'])[:3],c='black',s=60,marker='*',label='goal')
            ax.set_title(f'{scene}: occupied/free ellipsoids and independently valid paths');ax.set_xlabel('x');ax.set_ylabel('y');ax.set_zlabel('z');
            h,l=ax.get_legend_handles_labels(); uniq=dict(zip(l,h)); ax.legend(uniq.values(),uniq.keys(),fontsize=7); fig.tight_layout(); fig.savefig(a.out/f'{scene}_validated_3d.png',dpi=170); plt.close(fig)

if __name__=='__main__':main()
