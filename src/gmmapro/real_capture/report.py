"""Private RGB/ellipsoid/retrieval/ground-path gallery, with honest failures."""
import html,json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .io import atomic_json,sha256
from .odometry import camera_extrinsic


def sample(a,maximum):return a[np.linspace(0,len(a)-1,min(maximum,len(a))).astype(int)] if len(a) else a


def sphere_grid():
    u=np.linspace(0,2*np.pi,18);v=np.linspace(0,np.pi,10)
    return np.array([np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v))])


def ellipsoids(ax,means,covs,color,*,sigma=2.,maximum=180,alpha=.15):
    if not len(means):return
    ids=np.linspace(0,len(means)-1,min(maximum,len(means))).astype(int);grid=sphere_grid();unit=grid.reshape(3,-1)
    for i in ids:
        w,v=np.linalg.eigh(covs[i])
        if w.min()<=0 or not np.isfinite(w).all():continue
        p=(v@np.diag(sigma*np.sqrt(w))@unit+means[i,:,None]).reshape(grid.shape)
        ax.plot_wireframe(*p,color=color,alpha=alpha,linewidth=.45,rstride=2,cstride=2)


def image(ax,path,title):
    ax.imshow(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB));ax.set_title(title,fontsize=10);ax.axis('off')


def mapping_metrics(manifest):
    """Read measured resources; do not equate deployment readouts with mapper state."""
    indoor=Path(manifest['indoor']).parent
    outdoor=Path(manifest['outdoor'])
    inside=json.loads((indoor/'performance.json').read_text())
    outside=json.loads((outdoor/'manifest.json').read_text())
    timings=json.loads((outdoor/'frame_timing.json').read_text())
    latency=np.asarray([r['frame_processing_wall_s'] for r in timings],float)
    field_folder=outdoor/'field_map'
    field_bytes=sum(p.stat().st_size for p in field_folder.rglob('*') if p.is_file())
    map_bytes={d:v['all_saved_map_directory_bytes'] for d,v in manifest.get('native',{}).items()}
    return dict(
        indoor=dict(completed_frames=inside['completed_frames'],elapsed_s=inside['elapsed_s'],
            end_to_end_fps=inside['end_to_end_fps'],latency_p50_s=inside['latency_p50_s'],
            latency_p95_s=inside['latency_p95_s'],peak_rss_bytes=inside['peak_rss_bytes'],
            peak_vram_bytes=inside['peak_vram_bytes'],vlm_queries=inside['vlm_queries'],
            runtime_tsdf_identity=True,full_mapper_resumable=False,
            published_map_and_field_bytes=map_bytes.get('indoor'),
            serialization=inside['serialization']),
        outdoor=dict(completed_frames=len(timings),frame_processing_sum_s=float(latency.sum()),
            latency_p50_s=float(np.percentile(latency,50)),latency_p95_s=float(np.percentile(latency,95)),
            peak_rss_bytes=outside['peak_rss_bytes'],peak_vram_bytes=outside['peak_vram_bytes'],
            auxiliary_field_directory_bytes=field_bytes,
            published_map_and_field_bytes=map_bytes['outdoor']+field_bytes if 'outdoor' in map_bytes else None,
            wall_timing=outside['wall_timing']),
        timing_comparison_valid=False,
        peak_rss_scope='resource.getrusage self peak resident set, not virtual address space',
        peak_vram_scope='PyTorch max_memory_allocated only; excludes native non-PyTorch CUDA allocations and other jobs',
        caveat='Concurrent deployment runs, different pipelines and timing scopes; not a controlled speed comparison. '
            'Indoor TSDF remains in runtime RSS but is omitted from readout-only disk publication.')


def project_object(path,means,covs,pose,K,*,target_center=None):
    im=cv2.imread(str(path));inv=np.linalg.inv(np.array(pose));unit=sphere_grid()
    for i in np.linspace(0,len(means)-1,min(100,len(means))).astype(int):
        w,v=np.linalg.eigh(covs[i]);world=(v@np.diag(2*np.sqrt(np.maximum(w,1e-9)))@unit.reshape(3,-1)+means[i,:,None]).T
        camera=world@inv[:3,:3].T+inv[:3,3];uv=camera@K.T;uv=uv[:,:2]/np.maximum(uv[:,2:],1e-6)
        uv=uv.reshape(*unit.shape[1:],2);good=(camera[:,2]>.2).reshape(unit.shape[1:])
        for line,valid in zip(uv[::2],good[::2]):
            if valid.all() and np.max(abs(line))<5000:cv2.polylines(im,[np.rint(line).astype(np.int32)],False,(0,230,255),1,cv2.LINE_AA)
    if target_center is not None:
        p=inv[:3,:3]@np.asarray(target_center)+inv[:3,3];pixel=K@p
        if p[2]>.2:
            u,v=np.rint(pixel[:2]/pixel[2]).astype(int)
            if 0<=u<im.shape[1] and 0<=v<im.shape[0]:cv2.drawMarker(im,(u,v),(255,255,0),cv2.MARKER_CROSS,18,2,cv2.LINE_AA)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)


def interactive(folder,xyz,rgb,native,body,navigation,*,ellipsoid_maximum=160):
    import plotly.graph_objects as go
    # NpzFile indexing decompresses the entire member, not just the requested
    # row. Materialize once rather than thousands of full-map decompressions.
    native={key:np.asarray(native[key]) for key in ['is_free','covariances','means']}
    idx=np.linspace(0,len(xyz)-1,min(len(xyz),35000)).astype(int)
    color=['#%02x%02x%02x'%tuple(c) for c in rgb[idx]]
    fig=go.Figure(go.Scatter3d(x=xyz[idx,0],y=xyz[idx,1],z=xyz[idx,2],mode='markers',
        marker=dict(size=1.5,color=color,opacity=.8),name='observed RGB-D surface'))
    grid=sphere_grid()
    for flag,name,color,sigma in [(False,'native occupied (2 sigma)','#ed674c',2.),(True,'native free (3 sigma)','#3588db',3.)]:
        rows=np.flatnonzero(native['is_free']==flag);rows=sample(rows,ellipsoid_maximum);lines=[]
        for i in rows:
            w,v=np.linalg.eigh(native['covariances'][i])
            if w.min()<=0:continue
            p=(v@np.diag(sigma*np.sqrt(w))@grid.reshape(3,-1)+native['means'][i,:,None]).T.reshape(*grid.shape[1:],3)
            for line in p[::3]:lines.extend(line.tolist()+[[None,None,None]])
        if lines:
            line=np.array(lines,dtype=object);fig.add_trace(go.Scatter3d(x=line[:,0],y=line[:,1],z=line[:,2],mode='lines',line=dict(color=color,width=1),opacity=.4,name=name,visible='legendonly'))
    fig.add_trace(go.Scatter3d(x=body[:,0],y=body[:,1],z=body[:,2],mode='lines',line=dict(color='gray',width=3,dash='dash'),name='estimated observed route (not planned)'))
    for task in navigation['tasks']:
        if 'path' not in task:continue
        p=np.load(task['path'])['xyz'];fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',line=dict(width=6),
            name='plan: '+task['query_id']+' / '+task.get('arrival_policy','object_approach')))
    fig.update_layout(title='Actual RGB-D context / native ellipsoids / offline ground plans (toggle legend)',
        scene=dict(aspectmode='data',xaxis_title='x [m]',yaxis_title='y [m]',zaxis_title='z up [m]'),height=850,margin=dict(l=0,r=0,b=0,t=45))
    fig.write_html(str(folder/'interactive_map.html'),include_plotlyjs=True)


def navigation_detail(folder,query,task,chosen,xyz,rgb,native,body,*,suffix=''):
    """Local framing makes a short real plan legible in a much larger survey."""
    route=np.load(task['path'])['xyz'] if 'path' in task else None
    if route is not None:focus=route
    elif task['attempts']:focus=np.array([task['attempts'][-1]['goal']])
    elif chosen is not None:focus=np.array([chosen['center']])
    else:focus=body[:1]
    lower=focus.min(0)-[2.,2.,1.];upper=focus.max(0)+[2.,2.,1.]
    if chosen is not None:
        lower=np.minimum(lower,np.asarray(chosen['center'])-[1,1,1]);upper=np.maximum(upper,np.asarray(chosen['center'])+[1,1,1])
    sel=np.flatnonzero(np.all((xyz>=lower)&(xyz<=upper),axis=1));sel=sample(sel,60000)
    region=np.all((native['means']>=lower)&(native['means']<=upper),axis=1)
    fig=plt.figure(figsize=(16,8));ax=fig.add_subplot(121,projection='3d')
    ax.scatter(*xyz[sel].T,c=rgb[sel]/255.,s=.4,alpha=.45)
    for flag,color,sigma in [(False,'tomato',2.),(True,'dodgerblue',3.)]:
        keep=region&(native['is_free']==flag)
        ellipsoids(ax,native['means'][keep],native['covariances'][keep],color,sigma=sigma,maximum=110,alpha=.12)
    local_body=body.copy();local_body[~np.all((body>=lower)&(body<=upper),axis=1)]=np.nan
    ax.plot(*local_body.T,c='gray',ls='--',lw=.7,label='estimated observed route, not planned')
    if route is not None:ax.plot(*route.T,c='red',lw=3,label='continuously certified offline plan')
    ax.set_xlim(lower[0],upper[0]);ax.set_ylim(lower[1],upper[1]);ax.set_zlim(lower[2],upper[2])
    ax.set_box_aspect(np.maximum(upper-lower,.1));ax.view_init(elev=48,azim=-60)
    ax.set_xlabel('x [m]');ax.set_ylabel('y [m]');ax.set_zlabel('z up [m]');ax.legend(fontsize=7)
    ax.set_title('Local RGB-D + native occupied/free (drawing subset only)')
    ax=fig.add_subplot(122);ax.scatter(*xyz[sel,:2].T,c=rgb[sel]/255.,s=.4,alpha=.6)
    ax.plot(*local_body[:,:2].T,c='gray',ls='--',lw=.7,label='observed route')
    if route is not None:
        ax.plot(*route[:,:2].T,c='red',lw=3,label='offline plan');ax.scatter(*route[0,:2],c='blue',s=60,label='capture start')
        ax.scatter(*route[-1,:2],c='limegreen',edgecolors='black',s=65,label='approach goal')
    else:
        for a in task['attempts']:ax.scatter(*np.asarray(a['goal'])[:2],marker='x',c='red',s=35)
    if chosen is not None:ax.scatter(*np.asarray(chosen['center'])[:2],marker='*',c='gold',edgecolors='black',s=150,label='queried object center')
    ax.set_xlim(lower[0],upper[0]);ax.set_ylim(lower[1],upper[1]);ax.set_aspect('equal');ax.legend(fontsize=8)
    ax.set_title(task['status']+' | not physical execution')
    fig.suptitle(query['text']+' | '+task.get('arrival_policy','object_approach')+' | local navigation detail');fig.tight_layout()
    name='navigation_detail_'+query['query_id']+suffix+'.png';fig.savefig(folder/name,dpi=180);plt.close(fig);return name


def render(task_map):
    task_map=Path(task_map);manifest=json.loads((task_map/'manifest.json').read_text());profiles=json.loads(Path(manifest['profiles']).read_text())
    folder=task_map/'report';folder.mkdir(exist_ok=True);figures=[]
    frames=sorted([r for p in profiles['profiles'].values() for r in p['frames']],key=lambda r:r['elapsed_s'])
    surface=np.load(task_map/'observed_surface.npz');xyz=surface['xyz'];rgb=surface['rgb'];idx=np.linspace(0,len(xyz)-1,min(len(xyz),90000)).astype(int)
    native=np.load(task_map/'native_geometry.npz');free=native['is_free'];geometry=native['means'];cov=native['covariances']
    traj=np.load(Path(profiles['trajectory'])/'trajectory.npz');poses=traj['world_from_camera'];ext=camera_extrinsic(profiles['source'])
    body=(poses@np.linalg.inv(ext))[:,:3,3];time=traj['timestamps_s'];distance=np.linalg.norm(np.diff(body,axis=0),axis=1);dt=np.diff(time)
    breaks=(dt>1)|(distance/dt>3);path=body.copy();path[1:][breaks]=np.nan
    if 'pose_only_revision' in profiles:
        previous=json.loads(Path(profiles['pose_only_revision']['parent']).read_text());old=np.load(Path(previous['trajectory'])/'trajectory.npz')
        old_body=(old['world_from_camera']@np.linalg.inv(ext))[:,:3,3]
        fig=plt.figure(figsize=(15,7));ax=fig.add_subplot(121,projection='3d')
        ax.plot(*old_body.T,c='gray',lw=.7,label='earlier estimate');ax.plot(*path.T,c='orangered',lw=.8,label='selected revised estimate')
        ax.set_xlabel('x [m]');ax.set_ylabel('y [m]');ax.set_zlabel('z [m]');ax.legend();ax.set_title('Estimated body routes (neither is GT)')
        ax=fig.add_subplot(122);ax.plot(old['timestamps_s'],old_body[:,2],c='gray',label='earlier estimate');ax.plot(time,body[:,2],c='orangered',label='selected revised estimate')
        ax.set_xlabel('elapsed seconds');ax.set_ylabel('body z [m]');ax.legend();ax.grid(alpha=.2);ax.set_title('Structural-up correction; no constant-height constraint')
        fig.tight_layout();fig.savefig(folder/'00_pose_revision.png',dpi=170);plt.close(fig);figures.append('00_pose_revision.png')
    fig,axes=plt.subplots(3,4,figsize=(16,9))
    for ax,r in zip(axes.ravel(),sample(np.array(frames,dtype=object),12)):image(ax,r['rgb'],f"{r['category']} | t={r['elapsed_s']:.1f}s | source {r['source_frame_id']}")
    fig.suptitle('Actual registered RGB observations (no inpainting)');fig.tight_layout();fig.savefig(folder/'01_original_rgb.png',dpi=160);plt.close(fig);figures.append('01_original_rgb.png')
    fig=plt.figure(figsize=(17,11))
    ax=fig.add_subplot(221,projection='3d');ax.scatter(*xyz[idx].T,c=rgb[idx]/255.,s=.25,alpha=.7);ax.plot(*path.T,c='orange',lw=1);ax.set_title('Observed RGB-D surface + estimated body route')
    ax=fig.add_subplot(222);ax.scatter(*xyz[idx,:2].T,c=rgb[idx]/255.,s=.25,alpha=.6);ax.plot(*path[:,:2].T,c='orangered',lw=.8);ax.scatter(*body[0,:2],c='blue',s=55,label='first verified capture pose');ax.set_aspect('equal');ax.legend();ax.set_title('Top-down | gaps never connected')
    ax=fig.add_subplot(223,projection='3d');ax.scatter(*sample(xyz,12000).T,c='gray',s=.15,alpha=.12)
    ellipsoids(ax,geometry[~free],cov[~free],'tomato',maximum=450,alpha=.24);ax.plot(*path.T,c='black',lw=.7);ax.set_title(f"Native occupied 2 sigma: {(~free).sum():,} total (450 drawn)")
    ax=fig.add_subplot(224,projection='3d');ax.scatter(*sample(xyz,12000).T,c='gray',s=.15,alpha=.12)
    ellipsoids(ax,geometry[free],cov[free],'dodgerblue',sigma=3,maximum=450,alpha=.20);ax.plot(*path.T,c='black',lw=.7);ax.set_title(f"Native free 3 sigma: {free.sum():,} total (450 drawn); no labels/features")
    for a in fig.axes:
        a.set_xlabel('world x [m]');a.set_ylabel('world y [m]')
        if hasattr(a,'set_zlabel'):
            a.set_zlabel('world z up [m]');a.view_init(elev=42,azim=-65)
            a.set_box_aspect(np.maximum(np.ptp(xyz,axis=0),.1))
    fig.tight_layout();fig.savefig(folder/'02_native_map.png',dpi=170);plt.close(fig);figures.append('02_native_map.png')
    fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True);axes[0].plot(time,body[:,2],lw=.6);axes[0].set_ylabel('body z [m]')
    axes[1].plot(time[1:],distance/dt,lw=.5);axes[1].axhline(3,c='r',ls='--');axes[1].set_ylabel('estimated speed [m/s]')
    f=np.array([r['elapsed_s'] for r in frames]);excluded=[]
    for r in frames:excluded.append(float((cv2.imread(r['quality_mask'],0)>0).mean()))
    axes[2].plot(f,excluded,lw=.8);axes[2].set_ylabel('excluded pixel fraction');axes[2].set_xlabel('elapsed capture seconds')
    for a in axes:
        for t in time[1:][breaks]:a.axvline(t,c='orange',alpha=.5)
        a.grid(alpha=.2)
    fig.suptitle('Estimated trajectory diagnostics, NOT ground-truth accuracy');fig.tight_layout();fig.savefig(folder/'03_quality_timeline.png',dpi=160);plt.close(fig);figures.append('03_quality_timeline.png')
    picks=[frames[i] for i in np.linspace(0,len(frames)-1,4).astype(int)]
    fig,axes=plt.subplots(4,3,figsize=(13,10))
    for row,r in zip(axes,picks):
        image(row[0],r['rgb'],f"Original t={r['elapsed_s']:.1f}s")
        row[1].imshow(cv2.imread(r['quality_mask'],0),cmap='gray',vmin=0,vmax=255);row[1].set_title('Excluded: stain / detected dynamics');row[1].axis('off')
        row[2].imshow(cv2.imread(r['depth'],-1)*.001,cmap='turbo',vmin=0,vmax=8);row[2].set_title('Mapping depth, excluded rays = 0');row[2].axis('off')
    fig.tight_layout();fig.savefig(folder/'04_exclusions.png',dpi=160);plt.close(fig);figures.append('04_exclusions.png')
    retrieval=json.loads((task_map/'retrieval/results.json').read_text());navigation=json.loads((task_map/'navigation/results.json').read_text())
    alternate=task_map/'navigation_observed_viewpoint/results.json'
    alternate=json.loads(alternate.read_text()) if alternate.exists() else dict(tasks=[])
    interactive(folder,xyz,rgb,native,path,dict(tasks=navigation['tasks']+alternate['tasks']))
    nav={r['query_id']:r for r in navigation['tasks']};context_receipts=[]
    for q in retrieval['queries']:
        fig=plt.figure(figsize=(17,13));K=np.array(profiles['profiles'][q['domain']]['intrinsics']);n=nav[q['query_id']]
        target_id=n.get('object_id',n['attempts'][-1]['object_id'] if n['attempts'] else None)
        chosen=next((r for r in q['candidates'] if r['object_id']==target_id),q['candidates'][0] if q['candidates'] else None)
        for rank in range(3):
            ax=fig.add_subplot(4,3,rank+1)
            if rank>=len(q['candidates']):ax.axis('off');continue
            obj=q['candidates'][rank];views=obj['observations'];g=np.load(obj['geometry'])
            context_only=not bool(views)
            if not views:
                from .tasks import projected_context_views
                views=projected_context_views(obj['center'],profiles['profiles'][q['domain']])
                context_receipts.append(dict(query_id=q['query_id'],object_id=obj['object_id'],rank=rank+1,views=views))
            if views:image(ax,views[0]['rgb'],f"Rank {rank+1}: ID {obj['object_id']} | cosine {obj['cosine']:.3f}"+('\nProjection-only context, NOT verified support' if context_only else ''))
            else:ax.text(.1,.5,'No depth-consistent RGB witness');ax.axis('off')
            ax=fig.add_subplot(4,3,rank+4)
            if views:ax.imshow(project_object(views[0]['rgb'],g['means'],g['covariances'],views[0]['world_from_camera'],K,target_center=obj['center']))
            ax.set_title(('Object GMM' if q['domain']=='indoor' else 'Sparse responsibility support')+' projected, 2 sigma');ax.axis('off')
        ax=fig.add_subplot(4,2,5,projection='3d');ax.scatter(*xyz[idx].T,c=rgb[idx]/255.,s=.2,alpha=.4)
        if chosen is not None:
            g=np.load(chosen['geometry']);ellipsoids(ax,g['means'],g['covariances'],'orange',maximum=150,alpha=.65)
            ax.scatter(*np.array(chosen['center']),marker='*',c='orange',s=95)
        ax.set_title('RGB-D context + '+('planned candidate' if 'path' in n else 'last attempted / top-ranked candidate')+' ellipsoids');ax.view_init(elev=45,azim=-65)
        ax=fig.add_subplot(4,2,6);ax.scatter(*xyz[idx,:2].T,c=rgb[idx]/255.,s=.2,alpha=.6);ax.plot(*path[:,:2].T,c='gray',ls='--',lw=.65,label='observed route, not planned')
        if 'path' in n:
            planned=np.load(n['path'])['xyz'];ax.plot(*planned[:,:2].T,c='red',lw=2.5,label='certified offline plan')
        elif chosen is not None:ax.scatter(*np.array(chosen['center'])[:2],marker='*',c='orange',s=95)
        ax.scatter(*body[0,:2],c='blue',s=60,label='first verified capture pose');ax.set_aspect('equal');ax.legend(fontsize=7);ax.set_title('Ground approach: '+n['status'])
        ax=fig.add_subplot(4,1,4);ax.axis('off');lines=[q['text'],
            'Cosine ranking is not target GT. No physical robot was commanded.',
            'Collision model: occupied 2-sigma support union, NOT the native occupied/free probability field; failure is not physical impossibility.',
            f"Native occupied/free = {(~free).sum():,}/{free.sum():,}; start source frame {n['start_source_frame_id']}; exact frame-zero pose: {n['exact_capture_start_available']}"]
        if n['attempts']:
            a=next((a for a in n['attempts'] if a['status']=='certified_estimated_map'),n['attempts'][-1])
            lines.append(f"Attempts {len(n['attempts'])}; elapsed {sum(a['elapsed_s'] for a in n['attempts']):.2f}s; "+str(a.get('error',a.get('path_length_m',''))))
        else:lines.append(n.get('failure_reason','No eligible approach'))
        ax.text(.02,.9,'\n'.join(lines),va='top',fontsize=10,wrap=True)
        fig.suptitle(q['text']+' | retrieval and offline ground navigation',fontsize=15);fig.tight_layout(rect=[0,0,1,.96])
        filename='query_'+q['query_id']+'.png';fig.savefig(folder/filename,dpi=170);plt.close(fig);figures.append(filename)
        figures.append(navigation_detail(folder,q,n,chosen,xyz,rgb,native,path))
        alt=next((t for t in alternate['tasks'] if t['query_id']==q['query_id']),None)
        if alt is not None:
            candidate_id=alt.get('object_id',alt['attempts'][-1]['object_id'] if alt['attempts'] else None)
            candidate=next((o for o in q['candidates'] if o['object_id']==candidate_id),None)
            figures.append(navigation_detail(folder,q,alt,candidate,xyz,rgb,native,path,suffix='_observed_viewpoint'))
    atomic_json(folder/'unverified_context_views.json',context_receipts)
    summary=dict(schema='go2w_private_report_v1',generator_sha256=sha256(__file__),source=profiles['source'],frames={k:len(p['frames']) for k,p in profiles['profiles'].items()},
        native=manifest['native'],mapping_resources=mapping_metrics(manifest),
        retrieval_queries=len(retrieval['queries']),retrieval_elapsed_s=retrieval['elapsed_s'],navigation_tasks=[dict(query_id=t['query_id'],status=t['status'],
            attempts=len(t['attempts'])) for t in navigation['tasks']],unreliable_observed_links=int(breaks.sum()),
        observed_viewpoint_tasks=[dict(query_id=t['query_id'],status=t['status'],attempts=len(t['attempts'])) for t in alternate['tasks']],
        navigation_collision_model='union of bounded occupied 2-sigma ellipsoids, not native occupied/free probability; certified free cells cannot override occupied support',
        actual_gt_metrics_available=False,physical_robot_control=False,figures=figures)
    atomic_json(folder/'summary.json',summary)
    blocks=''.join('<section><h2>'+html.escape(n)+'</h2><img src="'+n+'"></section>' for n in figures)
    page='<!doctype html><meta charset="utf-8"><title>Go2-W private mapping and navigation</title><style>body{font:16px sans-serif;margin:24px;background:#fafafa}img{width:100%;max-width:1600px}section{break-after:page}pre{white-space:pre-wrap}h1{color:#234}</style><h1>实采 RGB-D：原场景、原生 occupied/free、对象检索与离线规划</h1><p><a href="interactive_map.html">交互三维地图</a> | <a href="go2w_real_capture.pdf">图表PDF</a></p><p>仅估计地图；无真值精度、无实机成功率、未发送运动命令。室内外身份/语言空间不混用。第一次采用多会话辅助定位，断点保留。</p><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'+blocks
    (folder/'index.html').write_text(page)
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(folder/'go2w_real_capture.pdf') as pdf:
        for n in figures:
            im=plt.imread(folder/n);fig,ax=plt.subplots(figsize=(16.5,11.7));ax.imshow(im);ax.axis('off');fig.tight_layout();pdf.savefig(fig,dpi=150);plt.close(fig)
    return summary


def campaign(root):
    """One private entry point/PDF for every session, including failures."""
    root=Path(root);folder=root/'report';folder.mkdir(exist_ok=True)
    summaries=[];metrics=[]
    for c in [1,2,3]:
        base=root/f'capture{c}';report=base/'task-map/report'
        summary=json.loads((report/'summary.json').read_text());coverage=json.loads((base/'coverage_audit.json').read_text())
        tasks=json.loads((base/'task-map/navigation/results.json').read_text())
        alt=base/'task-map/navigation_observed_viewpoint/results.json'
        if alt.exists():tasks['tasks']+=json.loads(alt.read_text())['tasks']
        rows=[]
        for t in tasks['tasks']:
            successful=next((a for a in t['attempts'] if a['status']=='certified_estimated_map'),None)
            row=dict(capture=c,query=t['query_id'],arrival_policy=t.get('arrival_policy','object_approach'),status=t['status'],attempts=len(t['attempts']),
                total_attempt_seconds=sum(a['elapsed_s'] for a in t['attempts']),
                failure_reasons=sorted(set(a['error'] for a in t['attempts'] if 'error' in a)),
                path_length_m=successful.get('path_length_m') if successful else None,
                endpoint_error_m=successful.get('endpoint_error_m') if successful else None,
                object_support_distance_m=successful.get('object_support_distance_m') if successful else None,
                free_corridor_hits=successful.get('free_corridor_hits') if successful else None)
            rows.append(row);metrics.append(row)
        summaries.append(dict(capture=c,coverage=coverage,map=summary,tasks=rows))
    atomic_json(folder/'all_capture_metrics.json',dict(sessions=summaries,task_metrics=metrics,gt_accuracy_available=False))
    links=''.join(f'<li>Capture {c}: <a href="../capture{c}/task-map/report/index.html">完整图册</a> | <a href="../capture{c}/task-map/report/interactive_map.html">交互地图</a></li>' for c in [1,2,3])
    table='<table border="1" cellpadding="8"><tr><th>Capture</th><th>Task</th><th>Arrival condition</th><th>Status</th><th>Path m</th><th>Endpoint error m</th><th>Attempt seconds</th><th>Free corridor hits</th></tr>'
    for r in metrics:table+='<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ['capture','query','arrival_policy','status','path_length_m','endpoint_error_m','total_attempt_seconds','free_corridor_hits'])+'</tr>'
    page='<!doctype html><meta charset="utf-8"><h1>Go2-W 三次实采：完整流程与任务记录</h1><p>这些不是GT精度指标，也不是实机执行成功率。第一次为多会话辅助定位，开头首帧及两个失跟连接仍不可靠。地图与照片不上传GitHub。</p><a href="all_captures.pdf">三次合并图册 PDF</a><ul>'+links+'</ul>'+table+'</table><pre>'+html.escape(json.dumps(summaries,ensure_ascii=False,indent=2))+'</pre>'
    (folder/'index.html').write_text(page)
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(folder/'all_captures.pdf') as pdf:
        for c,s in zip([1,2,3],summaries):
            fig,ax=plt.subplots(figsize=(16.5,11.7));ax.axis('off');d=s['coverage']
            title=f"Capture {c}: real RGB-D mapping / retrieval / offline ground planning"
            lines=[title,f"RGB-D {d['source_rgbd']}; retained {d['retained_before_tail_cut']}; poses {d['localized_rgbd']}",
                f"Pose coverage {d['retained_frame_pose_coverage']:.3%} (NOT accuracy); multi-session assisted: {d['uses_other_capture_for_pose']}",
                f"Start frame {d['start_source_frame_id']}, offset {d['start_offset_s']:.3f}s; unreliable links {len(d['unreliable_links'])}",
                'No GT, no robot commands, no real execution success claims.']
            for domain in ['indoor','outdoor']:
                m=s['map']['native'][domain];r=s['map']['mapping_resources'][domain]
                lines.append(f"{domain}: {r['completed_frames']} selected frames; native occupied/free {m['occupied']:,}/{m['free']:,}; "
                    f"map + field directories {r['published_map_and_field_bytes']/2**20:.1f} MiB; peak RSS {r['peak_rss_bytes']/2**30:.2f} GiB")
            lines.append('Indoor publication omits TSDF shadow on disk, NOT its runtime memory; not a resumable full mapper.')
            lines.append('Planning uses occupied 2-sigma bounded supports, NOT native joint occupancy probability; failures do not prove physical impossibility.')
            for r in s['tasks']:lines.append(f"{r['query']} / {r['arrival_policy']}: {r['status']}; path={r['path_length_m']}; attempts={r['attempts']}")
            ax.text(.02,.95,'\n\n'.join(lines),va='top',fontsize=11);pdf.savefig(fig);plt.close(fig)
            for name in s['map']['figures']:
                im=plt.imread(root/f'capture{c}/task-map/report'/name);fig,ax=plt.subplots(figsize=(16.5,11.7));ax.imshow(im);ax.axis('off');fig.tight_layout();pdf.savefig(fig,dpi=150);plt.close(fig)
    (folder/'README.md').write_text('# 三次真实采集完整交付\n\n入口：[总图册](index.html)，[合并PDF](all_captures.pdf)，[全部任务JSON](all_capture_metrics.json)。\n\n照片、地图只保留服务器；无GT精度、无实机成功率。\n')
    return summaries
