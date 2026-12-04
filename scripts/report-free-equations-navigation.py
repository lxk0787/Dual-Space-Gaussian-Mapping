#!/usr/bin/env python3
"""Scene-wise rich metrics + occlusion-free floor/3D navigation report."""
import argparse,csv,hashlib,inspect,json,runpy,subprocess,sys,time,platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle,Rectangle
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
from gmmapro.navigation.ompl_common import save,sha,ray_scene
from gmmapro.navigation.trajectory_metrics import curve_metrics,clearance_samples

REPO=Path(__file__).resolve().parents[1];INPUTS=Path('/runs/navigation-ground-field-v1/inputs')
OLD=Path('/runs/navigation-ground-full-v1');RRT=Path('/runs/navigation-ground-rrt-native-uncapped-v1')
BASE=['splat_ground','splat_ground_free','splat_ground_free_corridor','ground_rrt_uncapped']
NEW=['splat_free_metric','splat_free_corridor_metric','splat_free_conic','splat_free_conic_metric']
LABELS=['Splat ground','Splat full-free','Splat free-corridor','RRT (uncapped)','Metric QP only','Corridor + metric QP','Ellipsoid SOCP','Ellipsoid SOCP + metric']
COLORS=['#6950a1','#909c33','#dd861a','#3b6fb6','#28a6b0','#c06393','#2f986c','#e34132']
helpers=runpy.run_path(str(REPO/'scripts/report-ground-rrt-uncapped.py'));interval=helpers['interval'];average=helpers['average'];read=lambda p:json.loads(Path(p).read_text())


def enriched(row,scene,mesh,mesh_sha):
    """One immutable prediction; all GT usage is post-hoc evaluation only."""
    import open3d as o3d
    spans=np.array(row['spans']) if row.get('spans') else None;path=np.array(row['path'])
    h=hashlib.sha256((mesh_sha+sha(REPO/'src/gmmapro/navigation/trajectory_metrics.py')+inspect.getsource(enriched)+o3d.__version__).encode())
    h.update((spans if spans is not None else path).tobytes());key=h.hexdigest()
    cache=Path('/runs/navigation-free-equations-metrics-v2')/scene/(key+'.json')
    if cache.exists():return read(cache)
    quality=curve_metrics(spans,path);points,gap=clearance_samples(spans,path)
    dist=mesh.compute_distance(o3d.core.Tensor(np.ascontiguousarray(points,dtype=np.float32)),nthreads=2).numpy().astype(float)-.23
    edge=np.linalg.norm(np.diff(points,axis=0),axis=1);weights=np.r_[edge,0]/2+np.r_[0,edge]/2
    order=np.argsort(dist);cdf=np.cumsum(weights[order])/max(weights.sum(),1e-30)
    quality.update(sampled_surface_clearance_min_m=float(dist.min()),sampled_surface_clearance_p05_m=float(np.percentile(dist,5)),
        sampled_surface_clearance_mean_m=float(dist.mean()),surface_clearance_lipschitz_estimate_m=float(dist.min()-gap),clearance_sample_gap_bound_m=gap,
        clearance_samples=len(points),height_min_m=float(points[:,2].min()),height_max_m=float(points[:,2].max()),
        arcweighted_surface_clearance_p05_m=float(np.interp(.05,cdf,dist[order])),
        arcweighted_surface_clearance_mean_m=float(dist@weights/max(weights.sum(),1e-30)),
        ascent_m=float(np.maximum(np.diff(points[:,2]),0).sum()),descent_m=float(np.maximum(-np.diff(points[:,2]),0).sum()),
        note='Unsigned float32 surface distances and a Lipschitz diagnostic, NOT the primary float64 continuous safety certificate.')
    save(cache,quality);return quality


def stat(rows):
    out=helpers['stats'](rows);good=[r for r in rows if r['success']]
    out['fallback_queries']=sum(len(r.get('details',{}).get('attempts',r.get('planner_attempts',[])))>1 for r in rows)
    for key in ['arc_length_m','normalized_acceleration_energy','normalized_jerk_energy','kinematic_retime_s','sampled_surface_clearance_min_m',
                'sampled_surface_clearance_p05_m','arcweighted_surface_clearance_p05_m','arcweighted_surface_clearance_mean_m','surface_clearance_lipschitz_estimate_m','ascent_m']:
        out[key+'_mean']=average([r.get('quality',{}).get(key) for r in good])
    for key in ['astar','collision_set','polytope','opt']:
        out[key+'_mean_s']=average([r.get('phases',{}).get(key) for r in rows])
    for key in ['metric_segments','conic_segments','soc_constraints','assembly_s','solve_s','solver_iterations','free_cost']:
        out[key+'_mean']=average([r.get('equations',{}).get(key) for r in rows])
    out['cone_residual_max']=max((r.get('equations',{}).get('cone_residual_max') or 0 for r in rows),default=0)
    return out


def floor(ax,geometry,packet,level=None):
    for p in geometry['parts']:
        if level is not None:
            zlo=p['center'][2]-p['size'][2]/2;zhi=p['center'][2]+p['size'][2]/2
            height=.55 if level==0 else packet['tasks'][0]['goal'][2]
            support=p['role'] in ['upper_floor','landing','stair_tread']
            if support:
                if p['role']=='upper_floor' and level==0:continue
            elif not zlo-.23<=height<=zhi+.23:continue
        if p['role'] in ['upper_floor','landing','stair_tread']:alpha=.12
        else:alpha=.55
        x,y=p['center'][:2];sx,sy=p['size'][:2]
        patch=Circle((x,y),p['radius'],fc='#95a7ae',alpha=alpha) if p.get('shape')=='cylinder' else Rectangle((x-sx/2,y-sy/2),sx,sy,fc='#a6adb2',ec='grey',lw=.4,alpha=alpha)
        ax.add_patch(patch)
    lo,hi=packet['bounds']['lo'],packet['bounds']['hi'];ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.set_xlabel('x / m');ax.set_ylabel('y / m');ax.grid(alpha=.15)


def box_faces(p):
    from gmmapro.navigation.narrow_benchmark import box_triangles
    center=np.array(p['center']);size=np.array(p['size']);tri=box_triangles(center,size)
    R=np.array(p.get('rotation',np.eye(3)));return (tri-center)@R.T+center


def asset3d(ax,geometry,packet,cut=True,triangles=None):
    if triangles is not None:
        tri=np.asarray(triangles);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-20)
        shade=.45+.55*np.abs(normal@np.array([.45,-.45,.77]));rgba=np.tile([.56,.67,.73,.25],(len(tri),1));rgba[:,:3]*=shade[:,None]
        rgba[tri[:,:,2].mean(1)>packet['bounds']['hi'][2]-.15,3]=.055
        ax.add_collection3d(Poly3DCollection(tri,facecolors=rgba,edgecolor='#697d89',linewidth=.07))
    for p in ([] if triangles is not None else geometry['parts']):
        if cut and p['role']=='upper_floor':
            x,y,z=p['center'];sx,sy,_=p['size'];v=np.array([[x-sx/2,y-sy/2,z],[x+sx/2,y-sy/2,z],[x+sx/2,y+sy/2,z],[x-sx/2,y+sy/2,z],[x-sx/2,y-sy/2,z]])
            ax.plot(*v.T,c='#b5a48d',lw=.6,alpha=.35);continue
        if p.get('shape')=='cylinder':
            from gmmapro.navigation.ground_benchmark import cylinder_triangles
            tri=cylinder_triangles(p['center'],p['radius'],p['size'][2])
        else:tri=box_faces(p)
        color='#b79974' if p['role'] in ['stair_tread','landing','upper_floor'] else '#9bacb6'
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-20)
        shade=.55+.45*np.abs(normal@np.array([.45,-.45,.77]));rgba=np.tile(to_rgba(color),(len(tri),1));rgba[:,:3]*=shade[:,None];rgba[:,3]=.38 if cut else .55
        ax.add_collection3d(Poly3DCollection(tri,facecolors=rgba,edgecolor='#55616b',linewidth=.12))
    hi=packet['bounds']['hi'];ax.set_xlim(0,hi[0]);ax.set_ylim(0,hi[1]);ax.set_zlim(0,hi[2]);ax.set_box_aspect(hi)
    ax.view_init(28,-62);ax.set_xlabel('x / m');ax.set_ylabel('y / m');ax.set_zlabel('z / m')


def wire(mean,cov,sigma=1.,n=16):
    w,V=np.linalg.eigh(cov);points=[]
    for plane in [(0,1),(0,2),(1,2)]:
        a=np.linspace(0,2*np.pi,n);u=np.zeros((n,3));u[:,plane[0]]=np.cos(a);u[:,plane[1]]=np.sin(a)
        points.extend(np.round(mean+(u*(sigma*np.sqrt(w)))@V.T,6).tolist());points.append([None,None,None])
    return points


def display_path(row):
    p=np.asarray(row['path']);ids=np.linspace(0,len(p)-1,min(len(p),2000),dtype=int)
    return np.round(p[ids],6)


def route_view(ax,chosen,packet):
    paths=[np.array(r['path'])[:,:3] for r in chosen if r.get('path')]
    if not paths:return
    p=np.vstack(paths);lo=np.maximum(np.array(packet['bounds']['lo']),p.min(0)-[1.,1.,.4]);hi=np.minimum(np.array(packet['bounds']['hi']),p.max(0)+[1.,1.,.5])
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect(hi-lo)


def clipped_display_polygon(cell,count=121):
    """Inscribed rendering polygon; no sampled approximation enters planning."""
    t=np.linspace(0,2*np.pi,count,endpoint=False);w,V=np.linalg.eigh(cell.shape)
    polygon=cell.center[:2]+(np.c_[np.cos(t),np.sin(t)]*np.sqrt(w))@V.T
    for normal,offset in zip(cell.A,cell.b):
        if not len(polygon):break
        offset=offset-normal[2]*cell.center[2];normal=normal[:2];next_polygon=[]
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            fa=normal@a-offset;fb=normal@b-offset
            if fa<=0:next_polygon.append(a)
            if (fa<=0)!=(fb<=0):next_polygon.append(a+(b-a)*fa/(fa-fb))
        polygon=np.array(next_polygon).reshape(-1,2)
    if not len(polygon):return np.empty((0,3))
    polygon=np.vstack([polygon,polygon[0]])
    return np.c_[polygon,np.full(len(polygon),cell.center[2])]


def gallery(scene,rows,out,pdf):
    import plotly.graph_objects as go
    packet=read(INPUTS/scene/'tasks.json');geometry=read(INPUTS/scene/'geometry.json');folder=out/'visual_gallery';folder.mkdir(exist_ok=True)
    chosen=[next(r for r in rows if r['method']==m and r['seed']==0 and r['task']==0) for m in BASE+NEW]
    fig=plt.figure(figsize=(19,13))
    ax=fig.add_subplot(2,2,1,projection='3d');asset3d(ax,geometry,packet,False,np.load(INPUTS/scene/'mesh.npz')['triangles']);ax.set_title('Original COMPLETE mesh, transparent surfaces (synthetic, not camera RGB)')
    ax=fig.add_subplot(2,2,2,projection='3d');asset3d(ax,geometry,packet,True)
    for i,r in enumerate(chosen):
        if r.get('path'):p=display_path(r);ax.plot(*p[:,:3].T,c=COLORS[i] if r['success'] else 'crimson',ls='-' if r['success'] else '--',lw=1.6,label=LABELS[i]+('' if r['success'] else ' [REJECTED]'))
        else:ax.plot([],[],[],c='crimson',label=LABELS[i]+' [NO PATH]')
    if chosen[-1].get('path'):
        p=display_path(chosen[-1])
        for k in np.linspace(0,len(p)-1,6,dtype=int):
            pts=wire(p[k,:3],np.eye(3)*.23**2);segment=[]
            for v in pts:
                if v[0] is None:
                    if segment:ax.plot(*np.array(segment).T,c='black',lw=.6);segment=[]
                else:segment.append(v)
    if packet.get('support_regions'):route_view(ax,chosen,packet)
    ax.set_title('Route-focused cutaway: upper deck is wire outline; planning uses complete assets');ax.legend(fontsize=7)
    occ=np.load(INPUTS/scene/'occupied_geometry.npz');free=np.load(INPUTS/scene/'free_geometry.npz')
    for j,data,name,color,sigma in [(3,occ,'Native occupied (2 sigma)','#d35b41',2),(4,free,'Native free proposals (3 sigma)','#309dbd',3)]:
        ax=fig.add_subplot(2,2,j,projection='3d');asset3d(ax,geometry,packet,True);ax.scatter(*data['means'].T,c=color,s=.08,alpha=.15)
        ids=np.linspace(0,len(data['means'])-1,min(128,len(data['means'])),dtype=int)
        for k in ids:
            points=wire(data['means'][k],data['covariances'][k],sigma);seg=[]
            for p in points:
                if p[0] is None:
                    if seg:ax.plot(*np.array(seg).T,c=color,lw=.4,alpha=.45);seg=[]
                else:seg.append(p)
        if chosen[-1].get('path'):p=display_path(chosen[-1]);ax.plot(*p[:,:3].T,c='black' if chosen[-1]['success'] else 'crimson',ls='-' if chosen[-1]['success'] else '--',lw=2)
        ax.set_title(f'{name}: all {len(data["means"]):,} centers + 128 display ellipsoids\nAll components used in computation; no display-based subsampling')
    fig.suptitle(scene,fontsize=16);fig.tight_layout(h_pad=3);fig.savefig(folder/(scene+'-3d.jpg'),dpi=135);pdf.savefig(fig,dpi=100);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(23,12))
    for i,(m,ax) in enumerate(zip(BASE+NEW,axes.ravel())):
        floor(ax,geometry,packet);rr=[r for r in rows if r['method']==m and r['seed']==0]
        for r in rr:
            if r.get('path'):p=display_path(r);ax.plot(*p[:,:2].T,c=COLORS[i] if r['success'] else 'red',ls='-' if r['success'] else '--',lw=1.1)
        ax.set_title(LABELS[i]+f' | seed0: {sum(r["success"] for r in rr)}/10',fontsize=10)
    fig.suptitle(scene+' | all seed0 tasks; red dashed = rejected; upper floors overlap only in this XY overview');fig.tight_layout(rect=[0,0,1,.95],h_pad=3.)
    fig.savefig(folder/(scene+'-paths.jpg'),dpi=130);pdf.savefig(fig,dpi=100);plt.close(fig)
    if packet.get('support_regions'):
        fig,axes=plt.subplots(2,2,figsize=(18,12));threshold=(packet['tasks'][0]['start'][2]+packet['tasks'][0]['goal'][2])/2
        for level in [0,1]:
            ax=axes[0,level];floor(ax,geometry,packet,level)
            for i,r in enumerate(chosen):
                if not r.get('path'):continue
                p=display_path(r);mask=p[:,2]<threshold if level==0 else p[:,2]>=threshold
                q=p[:,:2].copy();q[~mask]=np.nan;ax.plot(*q.T,c=COLORS[i] if r['success'] else 'crimson',ls='-' if r['success'] else '--',lw=1.8,label=LABELS[i])
            ax.set_title('Lower-floor section' if level==0 else 'Upper-floor section (no lower-floor obstruction)');ax.legend(fontsize=7)
        axes[1,0].remove();ax=fig.add_subplot(2,2,3,projection='3d');asset3d(ax,geometry,packet,True)
        for i,r in enumerate(chosen):
            if not r.get('path'):continue
            p=display_path(r);ax.plot(*p[:,:3].T,c=COLORS[i] if r['success'] else 'crimson',ls='-' if r['success'] else '--',lw=2)
            distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1))];axes[1,1].plot(distance,p[:,2],c=COLORS[i],label=LABELS[i])
        route_view(ax,chosen,packet)
        axes[1,1].set_xlabel('Distance along route / m');axes[1,1].set_ylabel('Body-center height / m');axes[1,1].grid(alpha=.2);axes[1,1].legend(fontsize=7)
        fig.suptitle(scene+' | fixed task0: floor sections + cutaway + true height');fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(folder/(scene+'-floors.jpg'),dpi=145);pdf.savefig(fig,dpi=100);plt.close(fig)
    # Interactive defaults are a cutaway, not an opaque upper-floor surface.
    plot=go.Figure();tri=np.load(INPUTS/scene/'mesh.npz')['triangles'];vertices=tri.reshape(-1,3);faces=np.arange(len(vertices)).reshape(-1,3)
    plot.add_trace(go.Mesh3d(x=vertices[:,0],y=vertices[:,1],z=vertices[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],name='Original COMPLETE mesh (toggle)',opacity=.12,color='#a6b2ba',visible='legendonly'))
    for role in sorted({p['role'] for p in geometry['parts']}):
        chunks=[]
        for p in geometry['parts']:
            if p['role']!=role:continue
            if p.get('shape')=='cylinder':
                from gmmapro.navigation.ground_benchmark import cylinder_triangles
                chunks.append(cylinder_triangles(p['center'],p['radius'],p['size'][2]))
            else:chunks.append(box_faces(p))
        v=np.concatenate(chunks).reshape(-1,3);f=np.arange(len(v)).reshape(-1,3)
        plot.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],name='Cutaway / '+role,
            opacity=.045 if role=='upper_floor' else .28,color='#b79c75' if role in ['upper_floor','landing','stair_tread'] else '#8199a6',flatshading=True))
    for data,name,color,sigma in [(occ,'Occupied ellipsoids (display subset)','#c96a4a',2),(free,'Native FREE proposals, not standalone safety certificates','#248eac',3)]:
        pts=[]
        for i in np.linspace(0,len(data['means'])-1,min(128,len(data['means'])),dtype=int):pts.extend(wire(data['means'][i],data['covariances'][i],sigma))
        x,y,z=zip(*pts);plot.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color=color,width=1),opacity=.3,name=name,visible='legendonly'))
    for i,r in enumerate(chosen):
        if not r.get('path'):
            plot.add_trace(go.Scatter3d(x=[None],y=[None],z=[None],mode='lines',name=LABELS[i]+' / NO PATH'));continue
        p=display_path(r);group='method'+str(i);visible=True if i in [0,2,3,7] else 'legendonly'
        plot.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',line=dict(color=COLORS[i] if r['success'] else 'red',width=7,dash='solid' if r['success'] else 'dash'),
            name=LABELS[i]+(' / ACCEPTED' if r['success'] else ' / REJECTED'),legendgroup=group,visible=visible))
        plot.add_trace(go.Scatter3d(x=p[[0,-1],0],y=p[[0,-1],1],z=p[[0,-1],2],mode='markers+text',text=['START','GOAL'],marker=dict(size=5,color=COLORS[i]),legendgroup=group,showlegend=False,visible=visible))
        body=[]
        for k in np.linspace(0,len(p)-1,6,dtype=int):body.extend(wire(p[k,:3],np.eye(3)*.23**2))
        x,y,z=zip(*body);plot.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color=COLORS[i],width=2),legendgroup=group,showlegend=False,visible=visible))
    if chosen[-1].get('path'):
        p=display_path(chosen[-1]);plot.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',name='Primary path / HEIGHT colors',visible='legendonly',
            line=dict(color=p[:,2],colorscale='Viridis',width=9,colorbar=dict(title='z / m'))))
    # Display actual conic/occupied intersections, not just their source Gaussians.
    cache=Path('/runs/navigation-free-equations-atlas-v1')/sha(REPO/'src/gmmapro/navigation/free_conic_splat.py')[:12]/scene
    if (cache/'manifest.json').exists():
        import pickle
        meta=read(cache/'manifest.json');assert sha(cache/'atlas.pkl')==meta['pickle_sha']
        with (cache/'atlas.pkl').open('rb') as f:atlas=pickle.load(f)
        ids=chosen[-1].get('equations',chosen[-1].get('details',{}).get('equations',{})).get('free_component_ids',[])
        wanted=sorted({x for x in ids if x is not None})[:24];points=[]
        for c in atlas.cells:
            if c.component_id not in wanted:continue
            if len(c.shape)==2:
                p=clipped_display_polygon(c);points.extend(np.round(p,6).tolist())
                points.append([None,None,None])
            else:
                pts=wire(c.center,c.shape,n=48)
                for v in pts:points.append(v if v[0] is None or np.all(c.A@np.array(v)<=c.b+1e-10) else [None,None,None])
        if points:
            x,y,z=zip(*points);plot.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='lines',name='Selected occupied-clipped CENTER ellipsoid boundaries (up to 24; support constraints also apply)',visible='legendonly',line=dict(color='#17ac52',width=4)))
    plot.update_layout(title=scene+' | fixed task0/seed0 | r=.23m | cutaway is DISPLAY ONLY; all methods use complete map',
        scene=dict(aspectmode='data',xaxis_title='x / m',yaxis_title='y / m',zaxis_title='z / m',camera=dict(eye=dict(x=1.6,y=-1.8,z=1.2))),
        legend=dict(groupclick='togglegroup'),height=850,margin=dict(l=0,r=0,t=60,b=0))
    plot.write_html(str(folder/(scene+'.html')),include_plotlyjs='directory',full_html=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-free-equations-full-v1'));p.add_argument('--out',type=Path,default=Path('/runs/navigation-free-equations-report-v1'));p.add_argument('--prepare-baselines',action='store_true');a=p.parse_args()
    cfg=read(a.root/'manifest.json') if (a.root/'manifest.json').exists() else read(OLD/'manifest.json');scenes=cfg['scenes']
    if not a.prepare_baselines:
        complete=read(a.root/'complete.json');assert complete['finished_workers']==complete['expected_workers'] and not complete['failed_workers']
        for name,h in cfg['source']['sources'].items():assert sha(REPO/name)==h,name
        oldcfg=read(OLD/'manifest.json');rrtcfg=read(RRT/'manifest.json')['contract']
        for s in scenes:
            for name,h in cfg['inputs'][s].items():assert sha(INPUTS/s/name)==h,(s,name)
            for name in ['tasks.json','mesh.npz','occupied_geometry.npz','free_geometry.npz']:
                assert cfg['inputs'][s][name]==oldcfg['inputs'][s][name]==rrtcfg['inputs'][s][name],(s,name)
    rows=[];sources=[];cache_times={}
    for s in scenes:
        tick=time.perf_counter();mesh_path=INPUTS/s/'mesh.npz';mesh=ray_scene(np.load(mesh_path)['triangles']);mesh_sha=sha(mesh_path)
        methods=BASE if a.prepare_baselines else BASE+NEW
        for m in methods:
            root=RRT if m=='ground_rrt_uncapped' else OLD if m in BASE else a.root
            for seed in [0,1,2]:
                for task in range(10):
                    path=root/'workers'/s/m/f'query-{seed}-{task:02d}.json';r=read(path);sources.append(dict(path=str(path),sha256=sha(path)))
                    if r.get('path'):r['quality']=enriched(r,s,mesh,mesh_sha)
                    official=r.get('details',{}).get('official',{});r['phases']={k:official.get('times_'+k) for k in ['astar','collision_set','polytope','opt']}
                    r['equations']=r.get('details',{}).get('equations',{})
                    r['model_valid']=r.get('model_valid',r.get('model_validation',{}).get('valid',False))
                    if 'straight_distance_m' not in r:
                        packet=read(INPUTS/s/'tasks.json');t=packet['tasks'][task];r['straight_distance_m']=float(np.linalg.norm(np.array(t['goal'])[:3]-np.array(t['start'])[:3]))
                    r.pop('spans',None)
                    if seed!=0:r.pop('path',None)
                    r['details']={k:v for k,v in r.get('details',{}).items() if k in ['first_solution_s','shortcut_s','iterations','nodes','edge_checks','attempts']}
                    rows.append(r)
        cache_times[s]=time.perf_counter()-tick;print('post metrics',s,round(cache_times[s],2),flush=True)
    if a.prepare_baselines:return
    assert len(rows)==7200
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    development_scores=[]
    for weight in ['0.001','0.01','0.1']:
        root=Path('/runs/navigation-free-equations-dev-'+weight);ratios=[];devrows=[]
        for path in root.glob('workers/*/*/query-*.json'):
            if path.parent.name=='splat_free_conic':continue
            r=read(path);base=read(OLD/'workers'/r['scene']/'splat_ground'/f"query-0-{r['task']:02d}.json")
            ratios.append(r['path_length_m']/base['path_length_m']);devrows.append(r)
        assert len(devrows)==24
        development_scores.append(dict(weight=float(weight),requests=len(devrows),physical_successes=sum(r['success'] for r in devrows),
            mean_length_ratio=float(np.mean(ratios)),source_manifest=str(root/'manifest.json'),source_manifest_sha256=sha(root/'manifest.json')))
    selected=min(development_scores,key=lambda r:(-r['physical_successes'],r['mean_length_ratio'],r['weight']))
    assert selected['weight']==cfg['metric_weight']
    save(out/'development_selection.json',dict(scores=development_scores,selected=selected['weight'],main_primary='splat_free_conic_metric',
        rule='Use only four predefined dev scenes, tasks0/1 seed0; prioritize physical success then length, never full aggregate. All 80 dev requests retained under /runs.'))
    scene=[dict(scene=s,method=m,**stat([r for r in rows if r['scene']==s and r['method']==m])) for s in scenes for m in BASE+NEW]
    aggregate=[]
    keys=['success_rate','arc_length_m_mean','query_mean_s','query_p50_s','query_p95_s','sampled_surface_clearance_min_m_mean',
          'arcweighted_surface_clearance_p05_m_mean','normalized_acceleration_energy_mean','normalized_jerk_energy_mean','kinematic_retime_s_mean',
          'collision_set_mean_s','polytope_mean_s','opt_mean_s','assembly_s_mean','solve_s_mean','peak_rss_bytes','peak_vram_bytes']
    development=['easy_01_offset_doors','medium_03_pillar_gates','hard_05_warehouse','hard_09_two_storey_switchback']
    for group in ['all','easy','medium','hard','stairs','heldout26']:
        selected=[s for s in scenes if group=='all' or s.startswith(group+'_') or (group=='stairs' and 'two_storey' in s) or (group=='heldout26' and s not in development)]
        for m in BASE+NEW:
            ss=[r for r in scene if r['scene'] in selected and r['method']==m]
            aggregate.append(dict(group=group,method=m,**stat([r for r in rows if r['scene'] in selected and r['method']==m]),scene_statistics={k:interval([r[k] for r in ss]) for k in keys}))
    paired=[]
    for base in ['splat_ground','splat_ground_free_corridor']:
        b={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==base}
        for candidate in NEW:
            c={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==candidate};joint=[k for k in b if b[k]['success'] and c[k]['success']]
            paired.append(dict(base=base,candidate=candidate,gains=sum(c[k]['success'] and not b[k]['success'] for k in b),losses=sum(b[k]['success'] and not c[k]['success'] for k in b),joint=len(joint),
                joint_arc_length_delta_m=average([c[k]['quality']['arc_length_m']-b[k]['quality']['arc_length_m'] for k in joint]),
                scene_success_delta=interval([average([int(c[k]['success'])-int(b[k]['success']) for k in b if k[0]==s]) for s in scenes]),
                heldout26_scene_success_delta=interval([average([int(c[k]['success'])-int(b[k]['success']) for k in b if k[0]==s]) for s in scenes if s not in development]),
                scene_joint_arc_delta_m=interval([average([c[k]['quality']['arc_length_m']-b[k]['quality']['arc_length_m'] for k in joint if k[0]==s]) for s in scenes]),
                scene_joint_clearance_delta_m=interval([average([c[k]['quality']['sampled_surface_clearance_min_m']-b[k]['quality']['sampled_surface_clearance_min_m'] for k in joint if k[0]==s]) for s in scenes]),
                scene_query_delta_s=interval([average([c[k]['query_s']-b[k]['query_s'] for k in b if k[0]==s]) for s in scenes])))
    for name,data in [('scene_wise',scene),('aggregate',aggregate),('paired',paired),('sources',sources),('resolved',cfg),('failures',[{k:v for k,v in r.items() if k not in ['path','details']} for r in rows if not r['success']])]:save(out/(name+'.json'),data)
    maps=[];builds=[]
    for s in scenes:
        mapping=read(INPUTS/s/'manifest.json');cache=Path('/runs/navigation-free-equations-atlas-v1')/sha(REPO/'src/gmmapro/navigation/free_conic_splat.py')[:12]/s/'manifest.json'
        maps.append(dict(scene=s,native_mapping=mapping,conic_atlas=read(cache) if cache.exists() else None))
        for m in NEW:
            path=a.root/'workers'/s/m/'setup.json'
            if path.exists():builds.append(dict(scene=s,method=m,**read(path)))
    save(out/'maps.json',maps);save(out/'builds.json',builds)
    inventory="import json,sys,importlib.metadata as m; names=['torch','clarabel','numpy','scipy','cvxpy','dijkstra3d','open3d','sympy']; print(json.dumps(dict(python=sys.version,packages={n:m.version(n) for n in names})))"
    solver_inventory=json.loads(subprocess.check_output(['/data/external/navigation_benchmarks/splatplan-env/bin/python','-c',inventory],text=True))
    save(out/'environment.json',dict(solver=solver_inventory,postprocessor_python=sys.version,platform=platform.platform(),
        nvidia=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version','--format=csv'],text=True),
        note='Shared hardware. Workers record selected GPU UUID; no environment credentials exported.'))
    save(out/'quality_undefined_scenes.json',[dict(scene=r['scene'],method=r['method'],reason='No physically accepted path; path quality undefined, NOT zero') for r in scene if r['successes']==0])
    save(out/'seed_wise.json',[dict(seed=seed,method=m,**stat([r for r in rows if r['method']==m and r['seed']==seed])) for m in BASE+NEW for seed in [0,1,2]])
    with (out/'scene_wise.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(scene[0]));writer.writeheader();writer.writerows(scene)
    timing_path=Path('/runs/navigation-free-equations-timing-v1/timing.json')
    if timing_path.exists():
        timing=read(timing_path);save(out/'same_gpu_timing.json',timing)
        timing_summary={m:interval([average([r['query_s'] for r in timing['rows'] if r['method']==m and r['scene']==s]) for s in sorted({r['scene'] for r in timing['rows']})]) for m in sorted({r['method'] for r in timing['rows']})}
        save(out/'same_gpu_summary.json',timing_summary)
    header='|场景/分组|方法|成功/请求|成功率|弧长 m†|query mean/P95 s|采样最小净空均值 m†|归一化jerk能量†|\n|---|---|---:|---:|---:|---|---:|---:|\n'
    def table(rr):
        f=lambda x:'—' if x is None else f'{x:.4g}'
        return header+'\n'.join(f"|{r.get('scene',r.get('group'))}|{r['method']}|{r['successes']}/{r['requests']}|{r['success_rate']:.2%}|{f(r['arc_length_m_mean'])}|{f(r['query_mean_s'])}/{f(r['query_p95_s'])}|{f(r['sampled_surface_clearance_min_m_mean'])}|{f(r['normalized_jerk_energy_mean'])}|" for r in rr)
    (out/'SCENE_METRICS.md').write_text('# 30场景完整指标\n\n'+table(scene))
    text='# 原生free进入官方Splat的QP / SOCP：完整消融\n\n30完整实体场景、300不同任务、seeds0/1/2、8方法，7200条记录；新跑4×900，复用4×900。\n\n'+table([r for r in aggregate if r['group']=='all'])
    text+='\n\n†各自成功集合不同；路径弧长为Bezier64点Gauss-Legendre积分（RRT折线求和）。按场景宏平均/std/95%CI见aggregate.json，配对共同成功长度见paired.json。全失败场景路径质量未定义而非0，单独列于quality_undefined_scenes.json，bootstrap有效场景数n明确记录；失败仍计入成功率分母。\n\n'
    text+='QP代价是固定局部free椭球的精确Mahalanobis积分；SOCP使用完整地面椭圆/三维椭球并重新查询扩大AABB内全部occupied。occupied2σ、球r=.23m、地面/楼梯域及最终连续验收不变；四个新方法与基础Splat/旧走廊共享原种子、不重开网格或缩短种子。历史完整free含重开/缩短、RRT自行采样，属于额外对照而非同初始化的纯公式消融；free不抵消occupied。官方代码文件未改。\n\n'
    text+='新方法在预定4开发场景前2任务选择统一lambda后冻结；不根据30景aggregate改参数。baseline旧GPU与新GPU共享服务器条件不同，绝对时间不是独占同卡因果实验。RRT无截止时间，不称同预算比较。\n\n'
    text+='净空是原完整mesh上unsigned float32表面距离减球半径的采样诊断；Lipschitz估计不是主安全证书。主成功仍由原float64连续实体验收决定。归一化jerk能量以总参数时间1定义，RRT拐角加速度未定义所以不填0。kinematic_retime_s仅是1m/s与1m/s²导数控制凸包上界下的时间伸缩，不是机器狗步态/动力学验证。\n\n'
    text+='[交互3D图集](visual_gallery/index.html) · [技术与完整指标PDF](free_equations.pdf) · [每场景完整表](SCENE_METRICS.md) · [原始预测来源](sources.json)。交互图默认剖切，上层楼板可切换；仅显示路径至多2000点/微米舍入，全部指标仍由完整原始路径和资产计算；不是实拍RGB。\n'
    (out/'README.md').write_text(text)
    with PdfPages(out/'free_equations.pdf') as pdf:
        fig=plt.figure(figsize=(16,11));fig.text(.05,.95,'Native-free ellipsoids in official Splat equations',fontsize=23,va='top')
        technical=[
            'Frozen complete assets -> 360 depth views -> original indoor native GMMap occupied + free.',
            'All methods: same occupied 2-sigma supports, r=.23m sphere, ground/stair support, exact endpoints.',
            'Original official Dijkstra initializer is unchanged. No free grid reopening or seed shortcut in new variants.',
            'Historical full-free reopens/shortcuts its seed; RRT samples independently. These are EXTRA comparisons, not same-seed formula ablations.',
            'Local free Gaussian -> exact ground slice (2D) or full ellipsoid (3D) -> all expanded occupied AABBs.',
            'Occupied support halfspaces include the WHOLE sphere radius. Free never cancels an occupied constraint.',
            'QP: add exact integral of fixed local Mahalanobis free cost to official P and q.',
            'SOCP: every Bezier control point lies in one occupied-clipped ellipsoid; convex hull covers the true curve.',
            'Upstream polytope-reuse checks additionally verify ellipsoid membership, scoped per query and restored.',
            'Unsupported segments / solver retry use official logic, within the same 60s query budget.',
            'Independent float64 continuous original-mesh / support validation remains the primary success test.',
            'One lambda=.001 selected only on four prespecified dev scenes. All 30 AND held-out 26 reported.',
            'No semantics, GT routes or reference graph enter planning; no changes to online GMMap integration.',
            'Robot is a sphere body proxy, NOT a validated articulated quadruped or gait controller.'
        ]
        fig.text(.05,.86,'\n\n'.join(technical),fontsize=12,va='top')
        fig.text(.05,.1,r'$J_f=\lambda\int_0^1(p(t)-c_f)^TQ_f^{-1}(p(t)-c_f)\,dt$',fontsize=22)
        fig.text(.55,.1,r'$\|L_f^{-1}(P_i-c_f)\|_2\leq 1$',fontsize=22);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(18,12));total=[next(r for r in aggregate if r['group']=='all' and r['method']==m) for m in BASE+NEW];x=np.arange(8)
        for ax,key,title in [(axes[0,0],'success_rate','Physical success'),(axes[0,1],'arc_length_m_mean','Arc length on each success subset (m)'),(axes[1,0],'query_mean_s','Query mean seconds (different GPU conditions)'),(axes[1,1],'sampled_surface_clearance_min_m_mean','Sampled minimum surface clearance (m)')]:
            ax.bar(x,[r[key] or 0 for r in total],color=COLORS);ax.set_xticks(x);ax.set_xticklabels(LABELS,rotation=25,ha='right',fontsize=8);ax.set_title(title);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'overview.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(16,14));matrix=np.array([[next(r for r in scene if r['scene']==s and r['method']==m)['success_rate'] for m in BASE+NEW] for s in scenes])
        ax.imshow(matrix,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto');ax.set_xticks(np.arange(8));ax.set_xticklabels(LABELS,rotation=25,ha='right',fontsize=9)
        ax.set_yticks(np.arange(len(scenes)));ax.set_yticklabels(scenes,fontsize=8)
        for i in range(len(scenes)):
            for j in range(8):ax.text(j,i,str(round(matrix[i,j]*30))+'/30',ha='center',va='center',fontsize=7)
        ax.set_title('Every scene / every method: physical success counts, all three seeds\nFixed scene order; no failed scenes removed; color range 0-100%',fontsize=16)
        fig.tight_layout();fig.savefig(out/'scene_success_heatmap.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        fmt=lambda v:'--' if v is None else f'{v:.4g}'
        for group in ['all','heldout26','easy','medium','hard','stairs']:
            rr=[r for r in aggregate if r['group']==group]
            fig,ax=plt.subplots(figsize=(19,10));ax.axis('off');data=[]
            for r in rr:
                ci=r['scene_statistics']['success_rate']['ci95'];data.append([LABELS[(BASE+NEW).index(r['method'])],f"{r['successes']}/{r['requests']}",f"{r['success_rate']:.2%}",f'{ci[0]:.3f} / {ci[1]:.3f}',
                    fmt(r['scene_statistics']['arc_length_m_mean']['mean']),f"{r['query_mean_s']:.3f} / {r['query_p95_s']:.3f}",fmt(r['sampled_surface_clearance_min_m_mean']),fmt(r['normalized_jerk_energy_mean']),fmt(r['kinematic_retime_s_mean'])])
            tab=ax.table(cellText=data,colLabels=['Method','Physical','Success','Scene CI95','Macro arc m','Query mean/P95 s','Sampled clear m','Normalized jerk','Retiming bound s'],loc='center',cellLoc='center')
            tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,2.5)
            ax.set_title('Group: '+group+' | same frozen map; failures retained',fontsize=19,pad=30)
            fig.text(.03,.12,'Quality only on accepted paths; undefined (no accepted paths / RRT corner derivatives) is --, never 0.\nScene CI: 10,000 bootstrap draws. Macro quality excludes undefined scene values with n recorded in JSON.\nNormalized derivative energies / retiming are diagnostics, not gait dynamics. Sampled clearance is not the primary continuous certificate.\nRRT uncapped and old/new shared GPU conditions differ. Use paired single-device development timing for speed attribution.',fontsize=10)
            pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(scenes),5):
            selected=scenes[start:start+5];rr=[r for r in scene if r['scene'] in selected];fig,ax=plt.subplots(figsize=(19,13));ax.axis('off')
            data=[[r['scene'],LABELS[(BASE+NEW).index(r['method'])],f"{r['successes']}/{r['requests']}",fmt(r['arc_length_m_mean']),
                   f"{r['query_mean_s']:.2f} / {r['query_p95_s']:.2f}",fmt(r['sampled_surface_clearance_min_m_mean']),fmt(r['normalized_jerk_energy_mean'])] for r in rr]
            tab=ax.table(cellText=data,colLabels=['Scene','Method','Physical','Arc m','Query mean/P95 s','Sampled clear m','Normalized jerk'],loc='center',cellLoc='center')
            tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.55);ax.set_title('Complete scene-wise results '+str(start+1)+'-'+str(min(start+5,len(scenes))),fontsize=18);pdf.savefig(fig);plt.close(fig)
        if timing_path.exists():
            fig,ax=plt.subplots(figsize=(16,9));names=sorted(timing_summary);ax.bar(np.arange(len(names)),[timing_summary[n]['mean'] for n in names]);ax.set_xticks(np.arange(len(names)));ax.set_xticklabels(names,rotation=20,ha='right',fontsize=9);ax.set_ylabel('Query seconds');ax.set_title('Same explicit GPU / equal warmups / six cyclic positions per dev scene\nFour dev scenes, two tasks, three repeats, six methods; shared server not exclusive');fig.tight_layout();fig.savefig(out/'same_gpu_timing.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        for s in scenes:gallery(s,[r for r in rows if r['scene']==s],out,pdf)
    index=['<!doctype html><meta charset="utf-8"><h1>Complete scenes / ellipsoids / cutaway planning</h1><p>Metric synthetic assets. Floor removal is visualization only; planning/evaluation always use complete scene. Task0/seed0 interactive views are fixed, not best-result selection.</p>']
    for s in scenes:
        index.append(f'<h2>{s}</h2><a href="{s}.html">Rotate / toggle original mesh, cutaway, native ellipsoids and methods</a><br><img loading="lazy" width="1200" src="{s}-3d.jpg"><br><img loading="lazy" width="1200" src="{s}-paths.jpg">')
        if 'two_storey' in s:index.append(f'<br><img loading="lazy" width="1200" src="{s}-floors.jpg">')
    (out/'visual_gallery/index.html').write_text('\n'.join(index))
    save(out/'validation.json',dict(expected=7200,rows=len(rows),scene_methods=len(scene),new_requests=3600,reused_requests=3600,missing=0,postprocess_s_by_scene=cache_times,report_source_sha256=sha(__file__),manifest_sha256=sha(a.root/'manifest.json')))
    print(table([r for r in aggregate if r['group']=='all']))


if __name__=='__main__':main()
