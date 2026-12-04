#!/usr/bin/env python3
"""Validated complete non-pipe matrix, paired metrics, scene-first visual atlas."""
import argparse,csv,html,importlib.util,json,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_body import EllipsoidBody
from gmmapro.navigation.pose_spline_contract import unwrap_poses,pose7

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('drawing',ROOT/'scripts/report-official-so3-navigation.py')
draw=importlib.util.module_from_spec(spec);spec.loader.exec_module(draw)
COLORS=['#2274a5','#9766bb','#d09c20','#159a6b','#df6b36','#587b80']
LABELS=['RRT-Connect','Splat SO(3)','Interval RRT','Free interval RRT','Free seed + Splat','Interval seed + Splat (no free)']
OLD=ROOT/'reports/latest/navigation_so3_complete_20261026'

def read(p):return json.loads(Path(p).read_text())
def mean(x):
    v=[float(t) for t in x if t is not None and np.isfinite(t)]
    return float(np.mean(v)) if v else None
def fmt(x,n=3):return 'NA' if x is None else f'{x:.{n}f}'
def cohort(scene,packet):
    if packet.get('difficulty'):return 'graded_'+packet['difficulty']
    if packet.get('cohort')=='retained_legacy':return 'legacy_replica_auxiliary' if scene.startswith('Replica_') else 'legacy_planning'
    return 'development' if scene=='offset_doors' else 'new_narrow_holdout'
def reason(r):
    if r['success']:return 'accepted'
    if not r.get('poses'):return r.get('error','no_path')
    if not r.get('solver_success'):return 'solver_'+str(r.get('solver_status','failed'))
    if not r.get('native_validation',{}).get('valid'):return 'native_geometry_or_domain'
    if not r.get('reference_validation',{}).get('valid'):return 'reference_surface_or_domain'
    return 'endpoint_or_constraint'
def stats(rows):
    good=[r for r in rows if r['success']];q=[r['query_s'] for r in rows]
    rates=[mean([r['success'] for r in rows if r['seed']==k]) for k in sorted({r['seed'] for r in rows})]
    out=dict(requests=len(rows),successes=len(good),success_rate=len(good)/len(rows),seed_rates=rates,
        seed_std=float(np.std(rates,ddof=1)) if len(rates)>1 else None,
        query_mean_s=mean(q),query_p50_s=float(np.median(q)),query_p95_s=float(np.percentile(q,95)),
        query_validation_mean_s=mean([r['query_s']+r.get('validation_s',0) for r in rows]),
        build_mean_s=mean([r['build_s'] for r in rows]),
        query_with_amortized_build_s=mean([r['query_s']+r['build_s']/r['worker_requests'] for r in rows]),
        rss_max_bytes=max(r['peak_rss_bytes'] for r in rows),atlas_max_bytes=max(r['atlas_bytes'] for r in rows),atlas_cells_max=max(r.get('atlas_cells',0) for r in rows),
        free_hits=sum(r.get('free_hits') or 0 for r in rows),free_hit_queries=sum((r.get('free_hits') or 0)>0 for r in rows),
        free_hit_instrumented_queries=sum(r.get('free_hits') is not None for r in rows),
        native_valid=sum(r['native_validation']['valid'] for r in rows),reference_valid=sum(r['reference_validation']['valid'] for r in rows),
        failures=dict(Counter(reason(r) for r in rows if not r['success'])),reused_queries=sum(r['reused'] for r in rows),
        collision_calls_mean=mean([r.get('collision_calls') for r in rows]),
        clearance=None,clearance_note='binary continuous certificates; no distance lower bound measured')
    for key in ['length','detour','rotation_rad','goal_error','start_error','angle_error']:
        out[key+'_success_mean']=mean([r.get(key) for r in good])
    for key in ['times_astar','times_polytope','times_opt','validation_s']:
        out[key+'_mean_s']=mean([r.get(key) for r in rows])
    if out['free_hit_instrumented_queries']==0:out['free_hits']=None
    return out
def interval(values):
    v=np.asarray([x for x in values if x is not None],float)
    if not len(v):return dict(n=0,mean=None,std=None,scene_bootstrap95=None)
    rng=np.random.default_rng(2701);ci=np.quantile(v[rng.integers(0,len(v),(10000,len(v)))].mean(1),[.025,.975])
    return dict(n=len(v),mean=float(v.mean()),std=float(v.std(ddof=1)) if len(v)>1 else None,scene_bootstrap95=ci.tolist() if len(v)>1 else None)
def markdown(metrics):
    lines=['|场景/组|方法|成功/请求|成功率|query mean/P50/P95 s|成功路径长度|绕行比|旋转 rad|free hits|',
           '|---|---|---:|---:|---|---:|---:|---:|---:|']
    for m in metrics:
        lines.append(f"|{m.get('scene',m.get('cohort'))}|{m['method']}|{m['successes']}/{m['requests']}|{m['success_rate']:.1%}|{m['query_mean_s']:.3f}/{m['query_p50_s']:.3f}/{m['query_p95_s']:.3f}|{fmt(m['length_success_mean'])}|{fmt(m['detour_success_mean'])}|{fmt(m['rotation_rad_success_mean'])}|{m['free_hits'] if m['free_hits'] is not None else 'NA'}|")
    return '\n'.join(lines)

def development_diagnostics(root):
    path=root.parent/'dev3/offset_doors/free_witness_splat/seed-0/results.json'
    if not path.exists():return dict(available=False)
    data=read(path);body=EllipsoidBody([.28,.12,.1]);rows=[]
    for r in data['rows']:
        if not r.get('initial_route'):continue
        route=unwrap_poses(np.asarray(r['initial_route']));violations=[];remainder=[]
        for i,poly in enumerate(r['polytopes']):
            A=np.asarray(poly['A']);b=np.asarray(poly['b']);left,right=route[i:i+2]
            for cp in [left,right]:violations.append(float(np.max((A@cp[:3]+body.support(pose7(cp),A)-b)/np.linalg.norm(A,axis=1))))
            L=body.reach**2/body.axes.min()+body.reach
            remainder.append(float(.5*L*np.linalg.norm((left[3:]-right[3:])/2)**2))
        rows.append(dict(task=r['task'],solver=r['solver_status'],segments=len(r['polytopes']),max_normalized_seed_plane_violation=max(violations),max_taylor_support_remainder=max(remainder)))
    return dict(available=True,source=str(path),source_sha256=sha(path),rows=rows,
        interpretation='Development-only diagnostic, not threshold tuning: a collision-free seed does not imply containment in every eroded corridor or feasibility of a global rotation Taylor majorant. Positive normalized violation means an actual seed endpoint is outside its assigned body-eroded corridor.')

def verify_control_contract(resolved,control):
    assert control['config']['native_free_enabled'] is False and control['config']['methods']==['free_witness_splat']
    for k,v in resolved['config'].items():
        if k not in ['methods','native_free_enabled']:assert control['config'][k]==v,(k,'control protocol mismatch')
    assert control['contract']['upstream']==resolved['contract']['upstream'] and control['contract']['splat']==resolved['contract']['splat']
    for k,v in resolved['contract']['code'].items():
        if k!='scripts/run-narrow-navigation.py':assert control['contract']['code'][k]==v,(k,'shared math/evaluation changed')

def clip_triangles(tri,lo,hi):
    """Display-only triangle/AABB clipping; never applied to collision inputs."""
    result=[];lo=np.asarray(lo);hi=np.asarray(hi)
    for triangle in tri:
        if np.any(triangle.max(0)<lo) or np.any(triangle.min(0)>hi):continue
        polygon=list(triangle)
        for axis in range(3):
            for limit,sign in [(lo[axis],1),(hi[axis],-1)]:
                clipped=[]
                if not polygon:break
                previous=polygon[-1];dp=sign*(previous[axis]-limit)
                for current in polygon:
                    dc=sign*(current[axis]-limit)
                    if (dp>=0)!=(dc>=0):clipped.append(previous+dp/(dp-dc)*(current-previous))
                    if dc>=0:clipped.append(current)
                    previous=current;dp=dc
                polygon=clipped
        for i in range(1,len(polygon)-1):result.append([polygon[0],polygon[i],polygon[i+1]])
    return np.asarray(result).reshape(-1,3,3)

def original(ax,tri,limit=6500,alpha=.32):
    # Render cutaway only; planning always sees the entire original mesh.
    center=tri.mean(1);bounds=np.percentile(center[:,2],[0,100]);keep=center[:,2]<bounds[0]+.92*(bounds[1]-bounds[0])
    t=tri[keep];t=t[::max(1,len(t)//limit)]
    normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.linalg.norm(normal,axis=1)
    vertical=np.abs(normal[:,2])/np.maximum(n,1e-10)<.8
    color=np.tile([.76,.78,.80,1.],(len(t),1));color[vertical]=[.28,.40,.52,1.]
    ax.add_collection3d(Poly3DCollection(t,facecolors=color,edgecolors='#657080',linewidths=.08,alpha=alpha))
    points=tri.reshape(-1,3);lo=points.min(0);hi=points.max(0)
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect(np.maximum(hi-lo,.1));ax.view_init(35,-65)
    ax.tick_params(labelsize=6);return lo,hi

def gallery(scene,packet,rows,methods,source,out,pdf):
    tri=np.load(source/'mesh.npz')['triangles'];occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    if packet.get('difficulty'):
        tri=clip_triangles(tri,packet['bounds']['lo'],packet['bounds']['hi'])
        tri=tri[~np.all(np.isclose(tri[:,:,2],packet['bounds']['hi'][2]),axis=1)]
    om,oq=occ['means'],occ['covariances']*packet.get('occupied_sigma',2.)**2;fm,fq=free['means'],free['covariances']*9
    oi=np.linspace(0,len(om)-1,min(85,len(om)),dtype=int);fi=np.linspace(0,len(fm)-1,min(50,len(fm)),dtype=int)
    body=EllipsoidBody(packet['body_axes']);tasks=packet['tasks'];first=tasks[0]['task']
    width=23 if len(methods)==5 else 27
    fig=plt.figure(figsize=(width,14));grid=fig.add_gridspec(3,len(methods))
    rgb=Path('/data/Replica')/scene.replace('Replica_','')/'results/frame000000.jpg'
    source_render=ROOT/'reports/latest/navigation_complete_20261023/visual_gallery'/scene/'original.png'
    ax=fig.add_subplot(grid[0,0])
    if scene.startswith('Replica_') and rgb.exists():ax.imshow(Image.open(rgb));caption='Original source RGB (context, not goal view)'
    elif source_render.exists():ax.imshow(Image.open(source_render));caption='Original asset rendering (not RGB photo)'
    else:
        fig.delaxes(ax);ax=fig.add_subplot(grid[0,0],projection='3d');original(ax,tri,alpha=.7);caption='Original geometry cutaway (not RGB photo)'
    ax.set_title(caption,fontsize=9)
    if not hasattr(ax,'zaxis'):ax.axis('off')
    ax=fig.add_subplot(grid[0,1],projection='3d');original(ax,tri)
    for t in tasks:ax.scatter(*np.array(t['start'])[:3],c='green',s=9);ax.scatter(*np.array(t['goal'])[:3],c='purple',marker='*',s=15)
    ax.set_title(f'Original surface + all {len(tasks)} task endpoints',fontsize=9)
    ax=fig.add_subplot(grid[0,2],projection='3d');ax.scatter(*om.T,s=.25,c='gray',alpha=.3)
    for i in oi:draw.wire(ax,om[i],oq[i],'tomato',.45)
    ax.set_title(f'Native occupied: {len(om)}\nAll centers + {len(oi)} display ellipsoids',fontsize=9)
    ax=fig.add_subplot(grid[0,3],projection='3d');ax.scatter(*fm.T,s=.1,c='deepskyblue',alpha=.16)
    for i in fi:draw.wire(ax,fm[i],fq[i],'deepskyblue',.35)
    active=max(r.get('atlas_cells',0) for r in rows)
    ax.set_title(f'Native free proposals: {len(fm)} | certified cells {active}\nRaw ellipsoids are NOT safety certificates',fontsize=9)
    ax=fig.add_subplot(grid[0,4]);ss=[stats([r for r in rows if r['method']==m]) for m in methods]
    ax.barh(LABELS[:len(methods)],[s['success_rate'] for s in ss],color=COLORS[:len(methods)]);ax.set_xlim(0,1);ax.set_xlabel('Accepted / all requests, seeds 0/1/2');ax.tick_params(labelsize=8)
    for j,s in enumerate(ss):ax.text(.02,j,f"{s['successes']}/{s['requests']} | mean {s['query_mean_s']:.2f}s",va='center',fontsize=8,color='black')
    if len(methods)>5:
        ax=fig.add_subplot(grid[0,5]);ax.axis('off');ax.text(0,.9,'Causal ablation\n\nInterval seed + Splat (no free)\nvs Free seed + Splat\n\nSame initializer family / optimizer\nOnly native-free use disabled\n\nRRT: piecewise SLERP\nSplat: C3 curves\n\nGreen point: start\nPurple star: goal\nRed path: REJECTED',va='top',fontsize=10)
    for j,m in enumerate(methods):
        group=[r for r in rows if r['method']==m and r['seed']==0]
        ax=fig.add_subplot(grid[1,j],projection='3d');original(ax,tri)
        for r in group:
            a,b=np.array(r['start']),np.array(r['goal']);ax.scatter(*a[:3],c='green',s=7);ax.scatter(*b[:3],c='purple',s=10,marker='*')
            if r.get('poses'):
                p=np.asarray(r['poses']);ax.plot(*p[:,:3].T,c=COLORS[j] if r['success'] else 'red',lw=1.4,alpha=.85)
        ax.set_title(f'{LABELS[j]} | all seed0 tasks\n{sum(r["success"] for r in group)}/{len(group)} accepted',fontsize=10)
        ax=fig.add_subplot(grid[2,j],projection='3d');r=next(r for r in group if r['task']==first)
        path=np.asarray(r['poses']) if r.get('poses') else np.array([r['start'],r['goal']])
        center=tri.mean(1);lo=path[:,:3].min(0)-.6;hi=path[:,:3].max(0)+.6;near=center[np.all((center>=lo)&(center<=hi),1)]
        ax.scatter(*near[::max(1,len(near)//4000)].T,s=.3,c='gray',alpha=.18)
        if r.get('poses'):ax.plot(*path[:,:3].T,c=COLORS[j] if r['success'] else 'red',lw=1.6)
        for p in path[::max(1,len(path)//9)]:draw.wire(ax,p[:3],body.shape(p),'darkorange',.9)
        ax.scatter(*path[0,:3],c='green',s=22);ax.scatter(*path[-1,:3],c='purple',s=30,marker='*')
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect(np.maximum(hi-lo,.2));ax.view_init(35,-65);ax.tick_params(labelsize=6)
        status='accepted' if r['success'] else reason(r)
        ax.set_title(f'Task {first}: actual rotating body\n{status[:62]}',fontsize=8)
    units='All coordinates in metres.' if packet.get('difficulty') else 'Source geometry units, not uniformly metres.'
    if packet.get('difficulty'):
        for ax in fig.axes:
            if hasattr(ax,'zaxis') and ax.get_subplotspec().rowspan.start<2:
                low=np.array(packet['bounds']['lo']);high=np.array(packet['bounds']['hi'])
                ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_zlim(low[2],high[2]);ax.set_box_aspect(high-low)
    fig.suptitle(f'{scene} | {cohort(scene,packet)} | body axes {packet["body_axes"]}\nSame native map, same tasks; red = rejected, not executable. Display ellipsoids subsampled, collision uses ALL. {units}',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.94]);target=out/'visual_gallery'/f'{scene}.jpg';fig.savefig(target,dpi=120);plt.close(fig)
    page=plt.figure(figsize=(width,14));ax=page.add_axes([0,0,1,1]);ax.imshow(Image.open(target));ax.axis('off');pdf.savefig(page,dpi=75 if len(methods)>5 else 85);plt.close(page)
    save(target.with_suffix('.json'),dict(source=str(source),hashes={f:sha(source/f) for f in ['mesh.npz','map.gmmap','tasks.json']},
        rgb=str(rgb) if scene.startswith('Replica_') and rgb.exists() else None,source_render=str(source_render) if source_render.exists() else None,
        display_subsampling=dict(occupied=len(oi),free=len(fi)),representative_task=first,selection='first task, not success-selected'))

def render_gallery_job(job):
    class NoPdf:
        def savefig(self,*args,**kwargs):pass
    gallery(*job,NoPdf())
    return job[0]

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-narrow-v1/full'));p.add_argument('--control-root',type=Path);p.add_argument('--out',type=Path,default=ROOT/'reports/latest/navigation_narrow_complete_20261027');p.add_argument('--metrics-only',action='store_true');p.add_argument('--gallery-workers',type=int,default=4);a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True);(out/'visual_gallery').mkdir(exist_ok=True)
    resolved=read(a.root/'resolved.json');cfg=resolved['config'];methods=list(cfg['methods']);rows=[];scene_stats=[];sources=[];maps=[];packets={};control=None
    if a.control_root:
        control=read(a.control_root/'resolved.json');assert read(a.control_root/'complete.json')['failed']==[]
        verify_control_contract(resolved,control)
        methods.append('witness_splat_no_free')
    assert read(a.root/'complete.json')['failed']==[], 'worker infrastructure failure; do not publish incomplete table'
    refresh_path=a.root/'baseline_refresh_complete.json'
    if refresh_path.exists():baseline_refresh=read(refresh_path)
    else:
        assert cfg.get('native_free_enabled') is True,'historical matrix requires explicit strict baseline refresh'
        baseline_refresh=dict(workers=0,failed=[],reason='fresh current-runner matrix; no historical reuse')
    assert baseline_refresh['failed']==[], 'strict single-thread / 60 s baseline refresh incomplete'
    input_audit=read(Path(cfg['input_root']).parent/'input_audit.json');assert input_audit['all_free_without_instance_evidence'] and input_audit['scenes']==len(cfg['scenes'])
    save(out/'input_audit.json',input_audit)
    save(out/'effective_parameters.json',dict(recorded_runner_config=cfg,
        source_constants_audited_at=resolved['contract']['integration'],
        occupied_sigma=2,free_proposal_sigma=3,atlas_max_cells=512,atlas_body_radius=0,
        interval_uniform_fraction=.3,interval_guidance_fraction=.7,orientation_group='scipy Rotation.create_group I: 60',
        minkowski_beta_trace_multipliers=[.25,1.,4.],interval_margin=1e-6,interval_midpoint_fraction=.5,
        rrt_translation_step=.25,rrt_rotation_step=.35,rrt_goal_bias=.15,free_bridge_tolerance=1e-8,
        endpoint_tolerance=1e-4,constraint_tolerance=1e-5,torch_threads=1,
        spline='degree6 Bezier xyz+rotvec / C3 / SCP iterations5 / Clarabel max_iter200',
        unused_legacy_config_keys=['sweep_spacing','max_per_slice'],
        note='Source-audited constants, not after-the-fact edited runner settings. Eager SliceRoadmap is not used by any main-table method.'))
    for scene in cfg['scenes']:
        source=Path(cfg['input_root'])/scene;packet=read(source/'tasks.json');packets[scene]=packet;meta=read(source/'manifest.json')
        geometry_bytes=sum((source/f).stat().st_size for f in ['occupied_geometry.npz','free_geometry.npz'])
        maps.append(dict(scene=scene,cohort=cohort(scene,packet),map_bytes=(source/'map.gmmap').stat().st_size,planner_geometry_npz_bytes=geometry_bytes,
            map_and_frozen_exports_bytes=(source/'map.gmmap').stat().st_size+geometry_bytes,components=meta['components'],
            body_axes=packet['body_axes'],tasks=len(packet['tasks']),source_kind=meta.get('source_kind',meta.get('source')),task_audit=packet.get('audit'),native_build_s=meta.get('build_s'),native_integration_sum_s=sum(meta.get('integration_s',[])),
            units=meta.get('units'),native_input_hash=sha(source/'map.gmmap')))
        for method in methods:
            group=[]
            for seed in cfg['seeds']:
                is_control=method=='witness_splat_no_free';run_root=a.control_root if is_control else a.root;logical=control if is_control else resolved
                path=run_root/scene/('free_witness_splat' if is_control else method)/f'seed-{seed}'/'results.json';d=read(path);mf=d['manifest']
                assert d['complete'] and mf['contract']==logical['contract'] and mf['config']==logical['config']
                assert not mf.get('reused_from'), '90 s / two-thread reference must not enter strict 60 s matrix'
                assert len(d['rows'])==packet['expected'] and [r['task'] for r in d['rows']]==[t['task'] for t in packet['tasks']]
                if mf.get('input_hashes'):
                    for f,h in mf['input_hashes'].items():assert sha(source/f)==h
                if mf.get('reused_from'):assert sha(mf['reused_from']['path'])==mf['reused_from']['sha256']
                sources.append(dict(path=str(path),sha256=sha(path),reused=bool(mf.get('reused_from'))))
                previous_free=0
                for r,t in zip(d['rows'],packet['tasks']):
                    assert r['start']==t['start'] and r['goal']==t['goal']
                    r.update(scene=scene,method=method,seed=seed,cohort=cohort(scene,packet),build_s=mf['build_s'],worker_requests=len(d['rows']),
                        peak_rss_bytes=d['peak_rss_bytes'],atlas_bytes=(d.get('atlas') or {}).get('bytes',0),atlas_cells=(d.get('atlas') or {}).get('cells',0),reused=bool(mf.get('reused_from')))
                    # Frozen worker's separate free initializer counter is
                    # cumulative. Difference it for pure free-RRT; the hybrid
                    # mixes reset optimizer and cumulative initializer counts,
                    # so do not invent a per-query measurement for that method.
                    if method=='free_slice_rrt':
                        cumulative=r.get('free_hits',0);r['free_hits_raw_cumulative']=cumulative
                        r['free_hits']=cumulative-previous_free;assert r['free_hits']>=0;previous_free=cumulative
                    elif method=='free_witness_splat':
                        r['free_hits_raw_mixed_counter']=r.get('free_hits');r['free_hits']=None
                    if method.startswith('free_'):
                        r['collision_calls_raw_mixed_counter']=r.get('collision_calls');r['collision_calls']=None
                    if r.get('angle_error') is None:r['angle_error']=r.get('endpoint_rotation_error_rad')
                    r['failure_stage']=reason(r);group.append(r)
            scene_stats.append(dict(scene=scene,method=method,cohort=cohort(scene,packet),**stats(group)));rows+=group
    aggregate=[];pairs=[]
    for c in sorted({r['cohort'] for r in rows}):
        for m in methods:
            g=[r for r in rows if r['cohort']==c and r['method']==m];ss=[s for s in scene_stats if s['cohort']==c and s['method']==m]
            aggregate.append(dict(cohort=c,method=m,**stats(g),scene_macro={k:interval([s[k] for s in ss]) for k in ['success_rate','query_mean_s','length_success_mean','detour_success_mean']}))
        comparisons=[('rrt_connect','free_slice_rrt'),('slice_rrt','free_slice_rrt'),('splat_so3','free_witness_splat')]
        if control:comparisons.append(('witness_splat_no_free','free_witness_splat'))
        for base,candidate in comparisons:
            base_rows={(r['scene'],r['seed'],r['task']):r for r in rows if r['cohort']==c and r['method']==base}
            cand={(r['scene'],r['seed'],r['task']):r for r in rows if r['cohort']==c and r['method']==candidate};assert base_rows.keys()==cand.keys()
            paired=[]
            for key,b in base_rows.items():
                q=cand[key];both=b['success'] and q['success']
                paired.append(dict(scene=key[0],seed=key[1],task=key[2],success_delta=int(q['success'])-int(b['success']),both_success=both,
                    query_delta_s=q['query_s']-b['query_s'],length_delta=q['length']-b['length'] if both else None,
                    detour_delta=q['detour']-b['detour'] if both else None))
            summary=dict(cohort=c,baseline=base,candidate=candidate,requests=len(paired),gains=sum(x['success_delta']>0 for x in paired),losses=sum(x['success_delta']<0 for x in paired),
                joint_success=sum(x['both_success'] for x in paired),joint_length_delta=mean([x['length_delta'] for x in paired]),joint_query_delta_s=mean([x['query_delta_s'] for x in paired if x['both_success']]),
                scene_success_delta=interval([mean([x['success_delta'] for x in paired if x['scene']==s]) for s in sorted({x['scene'] for x in paired})]),pairs=paired)
            pairs.append(summary)
    save(out/'scene_wise.json',scene_stats);save(out/'aggregate.json',aggregate);save(out/'paired.json',pairs);save(out/'maps.json',maps)
    save(out/'development_diagnostics.json',development_diagnostics(a.root))
    save(out/'manifest.json',dict(resolved=resolved,control_resolved=control,sources=sources,expected_workers=len(sources),expected_queries=len(rows),baseline_refresh=baseline_refresh,notes='all requests including failures; raw trajectories and solver outputs remain under /runs'))
    small=[{k:v for k,v in r.items() if k not in ['poses','spans','polytopes','initial_route']} for r in rows];save(out/'per_query.json',small)
    save(out/'failures.json',[r for r in small if not r['success']])
    with (out/'scene_wise.csv').open('w') as f:
        fields=[k for k,v in scene_stats[0].items() if not isinstance(v,(dict,list))];w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows({k:s[k] for k in fields} for s in scene_stats)
    with (out/'scene_metrics.md').open('w') as f:f.write('# 所有场景完整指标\n\n'+markdown(scene_stats)+'\n')
    if a.metrics_only:return
    with PdfPages(out/'navigation_full_report.pdf') as pdf:
        fig=plt.figure(figsize=(16,11));ax=fig.add_axes([.05,.06,.9,.88]);ax.axis('off')
        ax.set_title('Native GMMap + free-interval guided SO(3) navigation',fontsize=21,pad=20)
        sections=[
            ('Mapping', 'Original scene geometry -> first-hit depth views -> native GMMap integrate_depth\nOccupied and free ellipsoids remain distinct. No hand-placed free-space Gaussian, no semantic shortcut.'),
            ('Shared planning problem', 'One single rotating ellipsoidal body; same occupied 2-sigma map, endpoints and seeds.\nEvery returned motion passes continuous native AND independent original-mesh validation.'),
            ('HRM-inspired interval guidance', '60 orientation slices; build only the queried scanline, not the whole lattice.\nIntersect analytic Minkowski outer bounds, then take the complement of blocked intervals.\n30% uniform exploration + 70% interval witnesses. Native free cells anchor the guided scanline.'),
            ('Native-free continuous bridge certificate', r'$\max(Ap_0,Ap_1)+h_B(R_{mid},A)+r\theta\|A\|/2 < b$'+'\nOccupied-clipped convex cells; direction-dependent rotating-body support.\nIf the sufficient certificate fails, use the unchanged continuous occupied collision test.'),
            ('Ablations, not renamed official methods', 'RRT-Connect / interval RRT / free interval RRT isolate search guidance and free certificates.\nSplat SO(3) retains official upstream corridor/spline code via our existing migration.\nFree-seed + Splat tests the full smooth pipeline; infeasible optimization remains a failure.'),
            ('Limits', 'RRT paths are piecewise SLERP, not C3 dynamically constrained trajectories.\nFixed scenario bank; development only offset_doors. No claim of universal superiority or real-robot safety.')]
        for i,(title,body) in enumerate(sections):ax.text(0,.96-i*.155,title,fontsize=14,weight='bold',va='top');ax.text(0,.925-i*.155,body,fontsize=11,va='top',linespacing=1.5)
        pdf.savefig(fig);plt.close(fig)
        fig=plt.figure(figsize=(16,11));ax=fig.add_axes([.05,.05,.9,.9]);ax.axis('off');ax.set_title('Frozen evaluation scope and interpretation',fontsize=21)
        text=f'''{len(cfg['scenes'])} scene configurations | {len(sources)} workers | {len(rows)} requests | seeds 0, 1, 2

Retained 30 legacy non-pipe scenes: same map, body axes, endpoints and budgets.
Excluded by requested scene TYPE only: pipedream / pipedream_ring / spirelli.
New: 5 HRM official geometry assets + 8 controlled narrow/complex fixtures.
The HRM assets use adapted single-body tasks, NOT the original paper's exact protocol.

Legacy body axes (0.12, 0.08, 0.08); new body axes (0.28, 0.12, 0.10).
Source/normalized coordinate units are not uniformly metres. Separate cohort tables.
New tasks: valid shared endpoints, blocked reference straight route, no connectivity filtering.
Old invalid/disconnected tasks remain in the denominator; no success-based scene removal.

Seed-search budget 15 s; query wall budget 60 s. CPU-only, no GPU used.
Report cold build, query mean/P50/P95, validation, peak RSS, map/atlas bytes separately.
Legacy Splat 90 workers were rerun: same 60 s budget and one CPU thread.
Success-only path statistics have selection bias; paired common-success comparisons also saved.
Scene bootstrap 95% CI and seed standard deviation accompany scene-wise JSON tables.

Native occupied/free plots show all centers plus a display-only ellipsoid subsample.
All collision tests use the full map. Red paths are rejected, not executable.
Source RGB is shown where available; synthetic/mesh scenes are marked as renderings.
Historical ground retrieval panels are retained and explicitly NOT new interval-planner results.

Raw results: {a.root}
Frozen code: {resolved['contract']['integration']}
Report source hashes and every failure are retained in the accompanying manifest/JSON files.'''
        ax.text(0,.95,text,va='top',fontsize=12,linespacing=1.55);pdf.savefig(fig);plt.close(fig)
        for c in sorted({s['cohort'] for s in scene_stats}):
            subset=[s for s in scene_stats if s['cohort']==c];scenes=sorted({s['scene'] for s in subset});fig,axes=plt.subplots(1,3,figsize=(18,max(4,len(scenes)*.32+2)))
            for j,m in enumerate(methods):
                values=[next(s for s in subset if s['scene']==scene and s['method']==m) for scene in scenes];y=np.arange(len(scenes))+(j-2)*.15
                for ax,key in zip(axes,['success_rate','query_mean_s','length_success_mean']):ax.barh(y,[s[key] or 0 for s in values],height=.14,label=LABELS[j],color=COLORS[j])
            for ax,title in zip(axes,['Success rate (all failures retained)','Query seconds (includes failures)','Success-only length (selection-biased)']):ax.set_yticks(np.arange(len(scenes)));ax.set_yticklabels(scenes,fontsize=8);ax.set_title(title,fontsize=11)
            axes[0].set_xlim(0,1);axes[1].legend(fontsize=7);fig.suptitle(c+' | build/validation separate; same 60 s budget / 1 CPU thread; units not uniformly metres');fig.tight_layout();fig.savefig(out/f'{c}_metrics.png',dpi=130);pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(scene_stats),24):
            part=scene_stats[start:start+24];fig=plt.figure(figsize=(19,11));ax=fig.add_axes([.02,.08,.96,.85]);ax.axis('off')
            cells=[[s['scene'],s['method'],f"{s['successes']}/{s['requests']}",f"{s['query_mean_s']:.2f}/{s['query_p50_s']:.2f}/{s['query_p95_s']:.2f}",fmt(s['length_success_mean']),fmt(s['detour_success_mean']),fmt(s['rotation_rad_success_mean']),fmt(s['build_mean_s']),f"{s['rss_max_bytes']/2**20:.0f}",str(s['free_hits']) if s['free_hits'] is not None else 'NA'] for s in part]
            table=ax.table(cellText=cells,colLabels=['Scene','Method','Success','Query mean/P50/P95 s','Length*','Detour*','Rotation* rad','Build s','RSS MiB','Free hits'],cellLoc='center',loc='center',colWidths=[.15,.20,.07,.15,.07,.065,.08,.07,.065,.07]);table.auto_set_font_size(False);table.set_fontsize(7);table.scale(1,1.75)
            fig.suptitle(f'Complete scene-wise numerical results | rows {start+1}–{start+len(part)} / {len(scene_stats)}',fontsize=16)
            fig.text(.03,.035,'* Successful paths only: selection-biased; see paired comparisons. Length in source/normalized units, NOT uniformly metres. Build and validation excluded from query. NA means not reliably measured.',fontsize=10)
            pdf.savefig(fig);plt.close(fig)
        fig=plt.figure(figsize=(19,11));ax=fig.add_axes([.03,.08,.94,.84]);ax.axis('off')
        cells=[]
        for s in aggregate:
            u=s['scene_macro']['success_rate'];ci=u['scene_bootstrap95']
            cells.append([s['cohort'],s['method'],fmt(u['mean']),fmt(u['std']),str([round(x,4) for x in ci]) if ci else 'NA (1 scene)',str(u['n'])])
        table=ax.table(cellText=cells,colLabels=['Cohort','Method','Macro success','Scene std','Scene bootstrap 95% CI','Scene configs'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.6)
        fig.suptitle('Uncertainty: scene-configuration bootstrap, NOT independent repeated tasks',fontsize=17);pdf.savefig(fig);plt.close(fig)
        jobs=[(scene,packets[scene],[r for r in rows if r['scene']==scene],methods,Path(cfg['input_root'])/scene,out) for scene in cfg['scenes']]
        with ProcessPoolExecutor(max_workers=a.gallery_workers) as pool:
            for f in as_completed([pool.submit(render_gallery_job,job) for job in jobs]):print('rendered',f.result(),flush=True)
        for scene in cfg['scenes']:
            width=23 if len(methods)==5 else 27;fig=plt.figure(figsize=(width,14));ax=fig.add_axes([0,0,1,1]);ax.imshow(Image.open(out/'visual_gallery'/f'{scene}.jpg'));ax.axis('off');pdf.savefig(fig,dpi=75 if len(methods)>5 else 85);plt.close(fig)
        # Preserve ALL three historical qualitative groups, with explicit version.
        ground=[]
        for source in sorted((OLD/'visual_gallery').glob('ground__*.jpg')):
            target=out/'visual_gallery'/('historical_'+source.name);shutil.copyfile(source,target);ground.append(target.name)
            fig=plt.figure(figsize=(19,14));ax=fig.add_axes([0,0,.99,.95]);ax.imshow(Image.open(target));ax.axis('off');fig.suptitle('HISTORICAL qualitative result, previous SO(3) pipeline; NOT new interval planner',fontsize=12);pdf.savefig(fig,dpi=85);plt.close(fig)
    lines=['# 完整导航图集','', f'原始 RGB（有数据时）/原场景渲染、native occupied/free 椭球、{len(methods)} 种方法所有 seed0 轨迹、固定 task0 的旋转本体。红线为拒绝路径，不能执行。','']
    for s in cfg['scenes']:lines.extend([f'## {s}','',f'![{s}]({s}.jpg)',''])
    lines.extend(['## 历史地面语义检索定性（明确非新方法）',''])
    for s in ground:lines.extend([f'![{s}]({s})',''])
    (out/'visual_gallery/README.md').write_text('\n'.join(lines))
    (out/'visual_gallery/index.html').write_text('<!doctype html><meta charset="utf-8"><title>Complete navigation atlas</title><style>body{max-width:1600px;margin:auto;font-family:sans-serif}img{width:100%}section{margin:40px 0}</style><h1>43 scene configurations + historical ground qualitative</h1><p>Red paths are rejected. All methods use the same native GMMap. Click images for full resolution.</p>'+''.join(f'<section><h2>{html.escape(s)}</h2><a href="{s}.jpg"><img loading="lazy" src="{s}.jpg"></a></section>' for s in cfg['scenes'])+'<h1>Historical ground semantic navigation, NOT new interval planner</h1>'+''.join(f'<section><a href="{s}"><img loading="lazy" src="{s}"></a></section>' for s in ground))
    pairtext=['|组|对比（candidate − base）|增/失|共同成功|共同成功长度差|共同成功查询差(s)|','|---|---|---:|---:|---:|---:|']
    for s in pairs:pairtext.append(f"|{s['cohort']}|{s['candidate']} − {s['baseline']}|{s['gains']}/{s['losses']}|{s['joint_success']}|{fmt(s['joint_length_delta'])}|{fmt(s['joint_query_delta_s'])}|")
    text=f'''# 保留原场景 + 复杂窄通道：完整 SO(3) 对比

完成 **{len(cfg['scenes'])} 个 workspace 配置 × {len(methods)} 方法 × 3 seeds = {len(sources)} worker，{len(rows)} 次请求**，失败全部保留。
原 33 个 workspace 配置保留 30 个，仅排除用户指定类型的 `pipedream/pipedream_ring/spirelli`；新增 5 个 HRM 官方几何资产 + 8 个控制场景。
新场景 body `(0.28,0.12,0.10)`，旧场景 body `(0.12,0.08,0.08)`；**不同 cohort 不能混成一个物理米制主表**。
新场景 offset_doors 是开发集，其余 12 个为冻结扩展集；Replica 旧定量结果作为辅助，同时保留三组旧 ground/语义检索图。

## 入口

- [结论与失败原因](CONCLUSIONS.md)、[完整性与测试验收](release_validation.json)
- [完整 PDF](navigation_full_report.pdf)
- [逐场景完整表](scene_metrics.md)、[CSV](scene_wise.csv)、[JSON](scene_wise.json)
- [可视化图集](visual_gallery/README.md)、[浏览器图集](visual_gallery/index.html)
- [逐请求指标](per_query.json)、[全部失败](failures.json)、[配对结果](paired.json)、[地图规模](maps.json)
- [复现清单](manifest.json)：原始轨迹/求解器日志位于 `{a.root}`，冻结 commit `{resolved['contract']['integration']}`。

## 分组结果

{markdown(aggregate)}

成功路径长度只在各自成功集计算，可能有幸存者偏差。下面用相同任务、种子上的共同成功交集比较。

{chr(10).join(pairtext)}

## 解释与边界

`free_slice_rrt` 是 HRM/Prob-HRM 启发的姿态自由区间引导 RRT，不是官方 HRM；自由椭球来自 native 深度积分，提供扫线锚点和经过 occupied 裁剪的连续旋转桥梁证书，证书不适用即回退 occupied 检查。
`slice_rrt → free_slice_rrt` 是本轮隔离自由信息作用的对照。`rrt_connect` 为独立实现，不冒充 OMPL 二进制；`splat_so3` 为官方 Splat 管线的已有 SO(3) 迁移版，不冒充论文未改版本。
`free_witness_splat` 额外检查自由引导能否帮助完整 corridor/C3 管线；其不可行结果不能删除，也不能拿碰撞通过但求解失败的轨迹当成功。
`witness_splat_no_free` 为补充归因消融：同一个区间初始化器和 Splat 优化器，仅设置显式 `--disable-native-free`。与主队列比对地图、任务、全部数学/评测模块及上游 hash；runner 只新增参数开关和移除不兼容历史缓存复用。补充控制组不是重新挑选阈值或更换验证集。

RRT 是折线+SLERP，Splat 是有连续性/导数约束的曲线；共同几何验收一致，但速度差不能直接解释成同等控制质量提升。
旧 Splat 缓存虽然地图/代码匹配，但查询上限为 90s 且使用两线程，不符合本轮 60s/单线程；因此 **90 组全部重跑，不进入主表复用**。原缓存保留在 `/runs/navigation-narrow-v1/legacy90-reference/`，完整补跑状态在 `baseline_refresh_complete.json`。
报告的时间仍受共享服务器并发负载影响，不能冒充独占硬件微基准。free-RRT 的累计桥梁命中计数已逐请求差分；混合 Splat 的计数混合了累计/重置值，无法可靠拆分，标为未测而非伪造每次命中数。
scene-wise 统计包括 seeds 标准差；aggregate 中 scene_macro 提供 scene bootstrap 95% CI。少量开发任务和重复 seeds 不是独立大样本；场景/任务不可达未保证，所有失败保留。
碰撞验收是完整参考三角表面避障，开放网格不提供实心成员证明。新几何不是实拍室外，Replica 图片才是真实数据 RGB；其他只标原几何渲染。
地图字节与 atlas 字节分开，峰值 RSS 含 Python/求解器；本批 CPU-only，未占 GPU。
`maps.json` 同时记录原生二进制、规划用 occupied/free NPZ 及两者合计，不能只报最小导出文件冒充完整存储。43 个 native 地图重载审计见 [input_audit.json](input_audit.json)：所有 free 均不带实例证据；Home/escape 各一个近退化 free 分量在二进制重载后失去 factor-valid 标志，但冻结的原始 factor-derived NPZ 为 SPD。本轮所有方法仍共用未修改 NPZ，未按结果删改组件；这暴露的是需单独处理的序列化数值稳定性问题，不宣称二进制重载几何完全等同。

详见 [技术协议](../../../docs/96_保留旧场景与窄通道姿态区间引导.md)。保留之前 FOCI/Splat 四格完整报告：[上一轮](../navigation_so3_complete_20261026/README.md)，不把其不同配置与本轮混淆。
'''
    (out/'README.md').write_text(text)
    (out/'TECHNICAL_ROUTE.md').write_text((ROOT/'docs/96_保留旧场景与窄通道姿态区间引导.md').read_text())
    conclusions=['# 结果解读：不把负结果写成优势','',
        '## 完成范围','',f'全部 {len(sources)} 组、{len(rows)} 次请求已校验。旧场景保留，窄管道排除规则预先明确；90 组旧 Splat 由于预算/线程不符重新运行。','',
        '## 自由信息是否真的有用','',
        '优先看同算法的 `slice_rrt → free_slice_rrt`，再看与普通 RRT 的差异。不要仅看比 Splat 的成功率高：当前 Splat 是项目 SO(3) 迁移版，其初始化和保守曲线约束不是原论文固定球体实验。','']
    for pair in pairs:
        if pair['candidate']!='free_slice_rrt':continue
        delta=pair['scene_success_delta'];conclusions.append(f"- {pair['cohort']}，相对 {pair['baseline']}：增益 {pair['gains']}、损失 {pair['losses']}；scene macro 成功率差 {fmt(delta['mean'])}，95% CI {delta['scene_bootstrap95']}；共同成功长度差 {fmt(pair['joint_length_delta'])}，查询差 {fmt(pair['joint_query_delta_s'])} s。")
    if control:
        conclusions+=['','## 完整 Splat 管线的自由信息归因消融','',
            '以下两侧使用同一类区间初始化器和同一个 Splat 优化器；只改变是否启用 native-free 锚点、桥梁证书和走廊。没有换回 A* 来夸大自由信息的增益。','']
        for pair in pairs:
            if pair['baseline']!='witness_splat_no_free':continue
            delta=pair['scene_success_delta'];conclusions.append(f"- {pair['cohort']}：增益 {pair['gains']}、损失 {pair['losses']}；成功率差 {fmt(delta['mean'])}，scene bootstrap 95% CI {delta['scene_bootstrap95']}；共同成功长度差 {fmt(pair['joint_length_delta'])}，查询差 {fmt(pair['joint_query_delta_s'])} s。")
    conclusions+=['','CI 跨零或增益伴随损失时，不能宣称普遍提高成功率；低耗时也可能只是更早失败，必须同时看共同成功查询时间和成功率。','',
        '## 为什么有 free 高斯，却不一定带来窄通道加速','',
        '`CertifiedFreeAtlas` 先把每个 free 椭球缩成内接定向盒，再用 occupied 支撑平面裁剪。未裁剪时，这个盒子的体积只有原提案椭球的 `2/(π√3)≈36.8%`；对有体积、可旋转的机器人还要再扣支撑。这是认证层保守性，不是 native GMMap 没生成 free。',
        '候选还按 free 分量体积排序，只取最多 512 个；它偏向开阔区域，不保证保留狭缝内所有小 free 分量。命中失败后仍需走 occupied 检查，多一次 cell 查询可能反而更慢。因此不能把 raw free 分量数量当成有效安全走廊覆盖率。以上是代码结构诊断，本轮没有按测试结果修改 512 上限或验收阈值。','',
        '## 为什么有安全初始路径，平滑优化仍失败','',
        '开发场景 offset_doors 的自由引导初始路径能通过连续几何检查，但混合 Splat 4 个任务均不可行。`development_diagnostics.json` 定位到两个独立问题：',
        '', '- 一条任务的初始端点违反分配给该段的机器人腐蚀走廊约 0.0193 个场景单位：安全路径不保证自动生成的整段走廊覆盖姿态路径。',
        '- 其余任务的全局旋转 Taylor 支撑余项约 0.058–0.303，明显超过部分走廊剩余间隙；优化器的充分约束过保守，并不等同于真实发生碰撞。',
        '', '完整矩阵中混合 Splat 相比原初始化器已有增益，不能仅凭开发 4 次失败否定它；但增益也不能直接归因于自由椭球，必须看相同区间初始化器关闭 free 的补充消融。它仍存在上述曲线可行性问题，也不能据此声称官方 Splat-Nav 论文不成立。','',
        '## 没有混淆的边界','',
        '- RRT 输出折线+SLERP，不等于 C3 控制轨迹；本轮 quantitative 是三维 workspace，不冒充机器狗步态或完整接触动力学。',
        '- 旧 ground/检索可视化完整保留，但明确标历史版本；没有给新方法虚构语义导航执行结果。',
        '- 新增几何是 HRM 官方资产改编与合成控制场景，原始 mesh 渲染不是实景 RGB。',
        '- 每场景完整指标和失败均已发布；未筛掉不连通/超时任务，没有根据全场景 aggregate 改阈值再报最好结果。','']
    (out/'CONCLUSIONS.md').write_text('\n'.join(conclusions))
    save(out/'complete.json',dict(workers=len(sources),queries=len(rows),scenes=len(cfg['scenes']),gallery=len(cfg['scenes']),historical_ground_images=len(ground),pdf_bytes=(out/'navigation_full_report.pdf').stat().st_size,all_failures_retained=True))
    print(out, 'complete',len(rows),'queries',flush=True)

if __name__=='__main__':main()
