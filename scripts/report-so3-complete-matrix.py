#!/usr/bin/env python3
"""Fail-closed all-scene SO(3) report, paired metrics and original-scene gallery."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.pose_spline_contract import evaluate_spans,evaluate_pose_spline
from gmmapro.navigation.se3_body import EllipsoidBody

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('old_report',ROOT/'scripts/report-official-so3-navigation.py')
draw=importlib.util.module_from_spec(spec);spec.loader.exec_module(draw)
METHODS=draw.METHODS
draw.COLORS=['#2878b5','#29905a','#8060b5','#b88b12']


def read(p):return json.loads(Path(p).read_text())
def avg(v):return float(np.mean(v)) if len(v) else None
def fmt(v):return 'NA' if v is None else f'{v:.3f}'


def failure_stage(row):
    """Exclusive, ordered final-acceptance stages, without hiding solver failures."""
    if row['success']:return 'accepted'
    if not row.get('spans'):return 'initialization / no spline'
    if not row.get('solver_success',False) or row.get('constraint_violation',0)>=1e-5:return 'solver status / residual'
    if not row['native_validation']['valid']:return 'native body / domain'
    if not row['reference_validation']['valid']:return 'reference surface / domain'
    return 'endpoint / remaining contract'


def uncertainty(values,rng):
    v=np.asarray([x for x in values if x is not None and np.isfinite(x)],float)
    if not len(v):return dict(n=0,mean=None,std=None,bootstrap95=None)
    ci=np.quantile(v[rng.integers(0,len(v),(10000,len(v)))].mean(1),[.025,.975])
    return dict(n=len(v),mean=float(v.mean()),std=float(v.std(ddof=1)) if len(v)>1 else None,bootstrap95=ci.tolist())


def path_metrics(row,task):
    if not row.get('spans'):return {}
    path=evaluate_spans(row['spans'],61);d=np.diff(path[:,:3],axis=0);length=np.linalg.norm(d,axis=1)
    positive=d[length>1e-8];norm=np.linalg.norm(positive,axis=1)
    direction=positive/norm[:,None] if len(norm) else positive
    turns=np.arccos(np.clip(np.sum(direction[:-1]*direction[1:],axis=1),-1,1))
    chord=np.linalg.norm(np.asarray(task['goal'])-task['start']);arclength=np.r_[0,np.cumsum(length)]
    curvature=None
    if arclength[-1]>1e-8:
        t=np.linspace(0,arclength[-1],256)
        uniform=np.stack([np.interp(t,arclength,path[:,k]) for k in range(3)],1)
        curvature=float(np.mean(np.linalg.norm(np.diff(uniform,n=2,axis=0),axis=1))/(arclength[-1]/255)**2)
    twists=np.array([evaluate_pose_spline(row['spans'],row['duration_s'],t)[1] for t in np.linspace(0,row['duration_s'],101)])
    return dict(length=float(length.sum()),detour_ratio=float(length.sum()/chord) if chord>1e-8 else None,
        total_turn_rad=float(turns.sum()),max_turn_rad=float(turns.max()) if len(turns) else 0.,
        curvature_proxy=curvature,sampled_max_speed=float(np.linalg.norm(twists[:,:3],axis=1).max()),
        sampled_max_angular_speed=float(np.linalg.norm(twists[:,3:],axis=1).max()),
        clearance=None,clearance_note='continuous collision certificate is binary; no distance lower bound recorded')


def statistics(rows,seeds):
    good=[r for r in rows if r['success']];q=[r['query_s'] for r in rows]
    rates=[avg([int(r['success']) for r in rows if r['seed']==s]) for s in seeds]
    out=dict(requests=len(rows),successes=len(good),success_rate=len(good)/len(rows),seed_rates=rates,
        seed_std=float(np.std(rates,ddof=1)),query_mean_s=avg(q),query_p50_s=float(np.median(q)),query_p95_s=float(np.percentile(q,95)),
        success_query_mean_s=avg([r['query_s'] for r in good]),
        query_plus_validation_mean_s=avg([r['query_s']+r['validation_s'] for r in rows]),
        actual_query_mean_s=avg([r.get('actual_query_s',r['query_s']) for r in rows]),
        peak_rss_bytes=max(r['peak_rss_bytes'] for r in rows),peak_vram_bytes=None,first_feasible_solution_s=None,
        failure_counts=dict(Counter(draw.reason(r) for r in rows if not r['success'])),
        free_hulls_or_corridors=sum(r.get('free_hulls',r.get('free_corridors',0)) for r in rows),
        free_fast_problem_queries=sum(bool(r.get('free_fast_problem')) for r in rows),
        proposed_free_hulls=sum(r.get('proposed_free_hulls',0) for r in rows),
        native_valid=sum(r['native_validation']['valid'] for r in rows),reference_valid=sum(r['reference_validation']['valid'] for r in rows),
        atlas_bytes=max(r['atlas_bytes'] for r in rows),build_mean_s=avg([r['build_s'] for r in rows]))
    for key in ['length','detour_ratio','total_turn_rad','max_turn_rad','curvature_proxy','sampled_max_speed','sampled_max_angular_speed']:
        out[key+'_success_mean']=avg([r['path_metrics'][key] for r in good if r['path_metrics'].get(key) is not None])
    for key in ['times_astar','times_polytope','solver_compile_s','times_opt','validation_s','start_error','goal_error','endpoint_rotation_error_rad','angular_length_rad']:
        out[key+'_available_mean']=avg([r[key] for r in rows if r.get(key) is not None])
    return out


def table(metrics):
    result=['|场景|方法|成功/请求|成功率|查询 mean/P50/P95(s)|成功路径长|绕行比|自由约束段|',
            '|---|---|---:|---:|---|---:|---:|---:|']
    for m in metrics:
        result.append(f"|{m['scene']}|{m['method']}|{m['successes']}/{m['requests']}|{m['success_rate']:.1%}|"
            f"{m['query_mean_s']:.3f}/{m['query_p50_s']:.3f}/{m['query_p95_s']:.3f}|{fmt(m['length_success_mean'])}|{fmt(m['detour_ratio_success_mean'])}|{m['free_hulls_or_corridors']}|")
    return '\n'.join(result)


def gallery(scene,packet,rows,out,cfg,pdf,task_id=None):
    source=Path(packet['source']);meta=read(source/'manifest.json')
    scale=1. if packet.get('coordinate_mode')=='normalized' else meta['scale']
    origin=np.zeros(3) if packet.get('coordinate_mode')=='normalized' else np.array(meta['offset'])
    obs=np.load(source/'observed_points.npz')['points'];obs=obs[::max(1,len(obs)//12000)]/scale+origin
    tri=np.load(source/'mesh.npz')['triangles'];tri=tri[::max(1,len(tri)//12000)]/scale+origin
    original=tri.mean(1);occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    om,oq=occ['means']/scale+origin,occ['covariances']/scale**2*cfg['occupied_sigma']**2
    fm,fq=free['means']/scale+origin,free['covariances']/scale**2*cfg['free_proposal_sigma']**2
    oi=np.arange(0,len(om),max(1,len(om)//70));fi=np.arange(0,len(fm),max(1,len(fm)//35))
    tasks=packet.get('tasks_by_seed',{}).get('0',packet.get('tasks',[]));body=EllipsoidBody(cfg['body_axes_m'])
    if task_id is not None:
        tasks=[t for t in tasks if t['task']==task_id];rows=[r for r in rows if r['task']==task_id]
    display_task=tasks[0]
    scene0=scene.replace('ground__','');rgbroot=Path('/data/Replica')/scene0.replace('Replica_','')/'results'
    rgb=rgbroot/f"frame{int(display_task.get('start_camera_frame') or 0):06d}.jpg"
    target_rgb=rgbroot/f"frame{int(display_task.get('rgb_frame') or 0):06d}.jpg"
    source_render=ROOT/'reports/latest/navigation_complete_20261023/visual_gallery'/scene0/'original.png'
    cutaway=source_render.with_name('cutaway.png')
    fig=plt.figure(figsize=(19,14));grid=fig.add_gridspec(4,4)
    ax=fig.add_subplot(grid[0,0])
    if scene0.startswith('Replica_') and rgb.exists():ax.imshow(Image.open(rgb));ax.set_title('Original source RGB: '+rgb.stem)
    elif source_render.exists():ax.imshow(Image.open(source_render));ax.set_title('Original asset rendering (not camera RGB)')
    else:ax.scatter(original[:,0],original[:,1],c=original[:,2],s=.5,cmap='terrain');ax.set_title('Original reference surface (not RGB)')
    ax.axis('off')
    if task_id is not None and scene0.startswith('Replica_') and target_rgb.exists():
        ax=fig.add_subplot(grid[0,1]);ax.imshow(Image.open(target_rgb));ax.axis('off');ax.set_title('Retrieval RGB: '+target_rgb.stem)
    elif source_render.exists():
        ax=fig.add_subplot(grid[0,1]);ax.imshow(Image.open(cutaway if cutaway.exists() else source_render));ax.axis('off');ax.set_title('Original mesh cutaway (rendering)' if cutaway.exists() else 'Original scene mesh rendering')
    else:
        ax=fig.add_subplot(grid[0,1],projection='3d');ax.scatter(original[:,0],original[:,1],original[:,2],s=.3,c=original[:,2],cmap='terrain',alpha=.4);ax.set_title('Original scene geometry')
    ax=fig.add_subplot(grid[0,2],projection='3d');ax.scatter(obs[:,0],obs[:,1],obs[:,2],s=.1,c='gray',alpha=.1)
    for i in oi:draw.wire(ax,om[i],oq[i],'tomato',.35)
    ax.set_title(f'Native occupied: {len(om)} (display subset)')
    ax=fig.add_subplot(grid[0,3],projection='3d')
    for i in fi:draw.wire(ax,fm[i],fq[i],'deepskyblue',.3)
    ax.set_title(f'Native free proposals: {len(fm)} (subset)')
    for j,method in enumerate(METHODS):
        group=[r for r in rows if r['method']==method and r['seed']==0]
        ax=fig.add_subplot(grid[1,j],projection='3d');ax.scatter(original[:,0],original[:,1],original[:,2],c='gray',s=.1,alpha=.1)
        for r in group:
            task=next(t for t in tasks if t['task']==r['task']);a,b=np.array(task['start']),np.array(task['goal'])
            ax.scatter(*a,c='green',s=6);ax.scatter(*b,c='purple',s=7,marker='*')
            if r.get('spans'):
                path=evaluate_spans(r['spans'],21);ax.plot(*path[:,:3].T,c=draw.COLORS[j] if r['success'] else 'red',alpha=.6,lw=.8)
        ax.set_title(f"{method}\nseed0: {sum(r['success'] for r in group)}/{len(group)} valid",fontsize=10)
        ax=fig.add_subplot(grid[2,j]);ax.scatter(obs[:,0],obs[:,1],s=.1,c='gray',alpha=.1)
        for i in oi:draw.ellipse(ax,om[i],oq[i],'tomato',.12)
        for i in fi:draw.ellipse(ax,fm[i],fq[i],'deepskyblue',.07)
        for r in group:
            if r.get('spans'):
                path=evaluate_spans(r['spans'],21);ax.plot(path[:,0],path[:,1],c=draw.COLORS[j] if r['success'] else 'red',lw=.7)
        ax.set_aspect('equal');ax.set_title('All seed0 tasks on occupied/free map',fontsize=9)
        ax=fig.add_subplot(grid[3,j],projection='3d');r=group[0];task=tasks[0]
        if r.get('spans'):
            path=evaluate_spans(r['spans'],41);lo=path[:,:3].min(0)-.3;hi=path[:,:3].max(0)+.3
            local=original[np.all((original>=lo)&(original<=hi),1)]
            ax.scatter(*local.T,s=.5,c='gray',alpha=.2);ax.plot(*path[:,:3].T,c=draw.COLORS[j] if r['success'] else 'red')
            for q in path[::max(1,len(path)//10)]:draw.wire(ax,q[:3],body.shape(q),'darkorange',.9)
            ax.set_box_aspect(np.maximum(hi-lo,.3))
        else:
            endpoints=np.array([task['start'],task['goal']]);lo=endpoints.min(0)-.5;hi=endpoints.max(0)+.5
            local=original[np.all((original>=lo)&(original<=hi),1)]
            ax.scatter(*local.T,s=.5,c='gray',alpha=.2)
            for xyz,color in zip(endpoints,['green','purple']):
                draw.wire(ax,xyz,body.local,color,.9);ax.scatter(*xyz,c=color,s=18)
            ax.set_box_aspect(np.maximum(hi-lo,.3))
            ax.text2D(.03,.02,'No trajectory: '+draw.reason(r)[:65],transform=ax.transAxes,wrap=True,fontsize=8)
        ax.set_title(f'Task {display_task["task"]}: actual SO(3) body, no success selection',fontsize=9)
    caption='' if task_id is None else f' | task {task_id}: {display_task["query"]}'
    fig.suptitle(f'{scene}{caption} | {packet["units"]}\nOriginal scene + native geometry + every method; red paths are rejected, not executable. No generated RGB.',fontsize=13)
    name=scene if task_id is None else f'{scene}_task{task_id:02d}'
    # Keep dense wireframes readable without a >100 MB vector-only Git artifact.
    fig.tight_layout(rect=[0,0,1,.95]);picture=out/'visual_gallery'/f'{name}.jpg'
    fig.savefig(picture,dpi=130);plt.close(fig)
    page=plt.figure(figsize=(19,14));panel=page.add_axes([0,0,1,1]);panel.imshow(Image.open(picture));panel.axis('off')
    # The standalone JPEG remains 130 dpi; the overview PDF uses a compact preview.
    pdf.savefig(page,dpi=90);plt.close(page)
    save(out/'visual_gallery'/f'{name}_sources.json',dict(source_render=dict(path=str(source_render),sha256=sha(source_render)) if source_render.exists() else None,
        cutaway=dict(path=str(cutaway),sha256=sha(cutaway)) if cutaway.exists() else None,
        original_rgb=dict(path=str(rgb),sha256=sha(rgb)) if scene0.startswith('Replica_') and rgb.exists() else None,
        retrieval_rgb=dict(path=str(target_rgb),sha256=sha(target_rgb)) if scene0.startswith('Replica_') and target_rgb.exists() and task_id is not None else None))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--metrics-only',action='store_true',help='validated metrics only, no publication/gallery completion claim')
    args=parser.parse_args();root,out=args.root,args.out;out.mkdir(parents=True,exist_ok=True);(out/'visual_gallery').mkdir(exist_ok=True)
    resolved=read(root/'resolved.json');cfg=resolved['config'];rows=[];metrics=[];sources=[];packets={};map_stats=[]
    for scene in cfg['scenes']:
        packet=read(Path(cfg['tasks_source'])/scene/'tasks.json');packets[scene]=packet;source=Path(packet['source'])
        assert {f:sha(source/f) for f in packet['contract']['source']}==packet['contract']['source']
        meta=read(source/'manifest.json');map_stats.append(dict(scene=scene,units=packet['units'],cohort=packet['cohort'],
            map_bytes=meta['map_bytes'],components=meta['components'],integration_sum_s=sum(meta.get('integration_s',[])),
            build_s=meta.get('build_s'),source_asset_sha256=meta.get('source_sha256')))
        for method in METHODS:
            group=[]
            for seed in cfg['seeds']:
                path=root/scene/method/f'seed-{seed}'/'results.json';data=read(path)
                tasks=packet.get('tasks_by_seed',{}).get(str(seed),packet.get('tasks',[]))
                assert data['complete'] and len(data['rows'])==len(tasks)
                assert data['manifest']['contract']==resolved['contract'] and data['manifest']['config']==cfg
                assert data['manifest']['source']==packet['contract']['source']
                assert data['manifest']['tasks_sha256']==sha(Path(cfg['tasks_source'])/scene/'tasks.json')
                assert [r['task'] for r in data['rows']]==[t['task'] for t in tasks]
                sources.append(dict(path=str(path),sha256=sha(path)))
                for raw,task in zip(data['rows'],tasks):
                    r=dict(raw,scene=scene,method=method,seed=seed,cohort=packet['cohort'],units=packet['units'],
                        peak_rss_bytes=data['peak_rss_bytes'],build_s=data['manifest']['build_s'],atlas_bytes=(data.get('atlas') or {}).get('bytes',0))
                    r['path_metrics']=path_metrics(r,task);group.append(r);rows.append(r)
            metrics.append(dict(scene=scene,method=method,cohort=packet['cohort'],units=packet['units'],**statistics(group,cfg['seeds'])))
    pairs=[]
    for scene in cfg['scenes']:
        for base,ours in [(METHODS[0],METHODS[1]),(METHODS[2],METHODS[3])]:
            a={(r['seed'],r['task']):r for r in rows if r['scene']==scene and r['method']==base}
            b={(r['seed'],r['task']):r for r in rows if r['scene']==scene and r['method']==ours};assert set(a)==set(b)
            for k in a:
                aa,bb=a[k].get('initializer_replay'),b[k].get('initializer_replay')
                if aa and bb:assert aa['cache_key']==bb['cache_key'],'paired initializers differ'
            common=[k for k in a if a[k]['success'] and b[k]['success']]
            pairs.append(dict(scene=scene,cohort=packets[scene]['cohort'],base=base,ours=ours,
                gained=sum(not a[k]['success'] and b[k]['success'] for k in a),lost=sum(a[k]['success'] and not b[k]['success'] for k in a),
                common=len(common),success_delta=avg([int(b[k]['success'])-int(a[k]['success']) for k in a]),
                query_delta_all_s=avg([b[k]['query_s']-a[k]['query_s'] for k in a]),
                length_delta_common=avg([b[k]['path_metrics']['length']-a[k]['path_metrics']['length'] for k in common]),
                query_delta_common_s=avg([b[k]['query_s']-a[k]['query_s'] for k in common])))
    rng=np.random.default_rng(0);aggregates=[]
    for cohort in dict.fromkeys(m['cohort'] for m in metrics):
        for method in METHODS:
            group=[m for m in metrics if m['cohort']==cohort and m['method']==method];v=np.array([m['success_rate'] for m in group])
            ci=np.quantile(v[rng.integers(0,len(v),(10000,len(v)))].mean(1),[.025,.975])
            clusters={}
            for m in group:
                key=next(x['source_asset_sha256'] for x in map_stats if x['scene']==m['scene'])
                clusters.setdefault(key,[]).append(m['success_rate'])
            cv=np.array([np.mean(x) for x in clusters.values()]);cci=np.quantile(cv[rng.integers(0,len(cv),(10000,len(cv)))].mean(1),[.025,.975])
            aggregates.append(dict(cohort=cohort,method=method,requests=sum(m['requests'] for m in group),successes=sum(m['successes'] for m in group),
                macro_success=float(v.mean()),scene_std=float(v.std(ddof=1)) if len(v)>1 else None,scene_bootstrap95=ci.tolist(),source_cluster_bootstrap95=cci.tolist(),
                macro_query_mean_s=avg([m['query_mean_s'] for m in group]),cluster_count=len(cv),
                metrics={key:uncertainty([m[key] for m in group],rng) for key in ['success_rate','query_mean_s','query_p95_s',
                    'length_success_mean','detour_ratio_success_mean','curvature_proxy_success_mean','angular_length_rad_available_mean',
                    'query_plus_validation_mean_s','build_mean_s','peak_rss_bytes','atlas_bytes']}))
    paired_aggregate=[]
    for cohort in dict.fromkeys(p['cohort'] for p in pairs):
        for base in [METHODS[0],METHODS[2]]:
            group=[p for p in pairs if p['cohort']==cohort and p['base']==base]
            paired_aggregate.append(dict(cohort=cohort,base=base,ours=group[0]['ours'],gained=sum(p['gained'] for p in group),lost=sum(p['lost'] for p in group),
                metrics={key:uncertainty([p[key] for p in group],rng) for key in ['success_delta','query_delta_all_s','length_delta_common','query_delta_common_s']}))
    save(out/'scene_wise.json',metrics);save(out/'aggregate.json',aggregates);save(out/'paired.json',pairs);save(out/'paired_aggregate.json',paired_aggregate);save(out/'mapping_statistics.json',map_stats)
    bulky={'spans','poses','controls','polytopes','initial_route'}
    save(out/'all_tasks.json',[{k:v for k,v in r.items() if k not in bulky} for r in rows])
    scheduling=[dict(path=str(p),sha256=sha(p),record=read(p)) for p in sorted(root.glob('scheduler_history/*.json'))]
    if (root/'queue_scheduler.json').exists():
        p=root/'queue_scheduler.json';scheduling.append(dict(path=str(p),sha256=sha(p),record=read(p)))
    save(out/'manifest.json',dict(sources=sources,resolved=resolved,report_sha256=sha(Path(__file__)),scheduling=scheduling))
    save(out/'inventory.json',read(root/'inventory.json'))
    previous_path=ROOT/'reports/latest/navigation_official_so3_20261026/all_tasks.json'
    previous=read(previous_path);ground_comparison=[]
    for scene in cfg['scenes']:
        if not scene.startswith('ground__'):continue
        for method in METHODS:
            old={(r['seed'],r['task']):r for r in previous if r['scene']==scene.replace('ground__','') and r['method']==method}
            new={(r['seed'],r['task']):r for r in rows if r['scene']==scene and r['method']==method}
            assert set(old)==set(new)
            ground_comparison.append(dict(scene=scene,method=method,previous_successes=sum(r['success'] for r in old.values()),
                current_successes=sum(r['success'] for r in new.values()),requests=len(new),
                previous_query_mean_s=avg([r['query_s'] for r in old.values()]),
                current_query_mean_s=avg([r['query_s'] for r in new.values()]),
                gained=[list(k) for k in new if new[k]['success'] and not old[k]['success']],
                lost=[list(k) for k in new if old[k]['success'] and not new[k]['success']],
                previous_source_sha256=sha(previous_path),note='same ground tasks/body; different implementation and initializer version, not a pure free ablation'))
    save(out/'previous_ground_regression.json',ground_comparison)
    development=[]
    for version in ['v2','v3','v4']:
        dev=Path('/runs/official-so3-directional-dev-'+version)
        for method in METHODS:
            records=[];refs=[]
            for path in sorted(dev.glob('ground__Replica_office0/'+method+'/seed-*/results.json')):
                data=read(path);assert data['complete'];records+=data['rows'];refs.append(dict(path=str(path),sha256=sha(path)))
            if records:development.append(dict(version=version,method=method,requests=len(records),successes=sum(r['success'] for r in records),
                query_mean_s=avg([r['query_s'] for r in records]),failures=dict(Counter(draw.reason(r) for r in records if not r['success'])),sources=refs))
    save(out/'development.json',development)
    failure_audit=[]
    for scene in cfg['scenes']:
        for method in METHODS:
            group=[r for r in rows if r['scene']==scene and r['method']==method]
            failure_audit.append(dict(scene=scene,method=method,requests=len(group),
                stages=dict(Counter(failure_stage(r) for r in group)),
                continuous_native_reasons=dict(Counter(r['native_validation']['reason'] for r in group)),
                continuous_reference_reasons=dict(Counter(r['reference_validation']['reason'] for r in group))))
    save(out/'failure_stage_audit.json',failure_audit)
    with (out/'scene_wise.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    if args.metrics_only:
        print('VALIDATED_METRICS_ONLY',len(rows),'requests',out,flush=True);return
    pages=[]
    with PdfPages(out/'complete_SO3_navigation.pdf') as pdf:
        fig=plt.figure(figsize=(15,10));fig.text(.05,.93,'Native GMMap + complete upstream SO(3) planning',fontsize=20,weight='bold')
        lines=[
            'Original scene -> recorded first-hit depths / poses -> native GMMap occupied + free snapshot.',
            'Same occupied 2-sigma support; same rotating ellipsoid body; no reference mesh inside planners.',
            'Common occupied-only pose A* -> exact paired seed replay (original compute time charged).',
            'Splat: official collision set / separating corridors -> Bezier C3 conic SCP -> continuous check.',
            'FOCI: cubic B-spline / MINVO -> rotating Gaussian convolution / IPOPT -> continuous check.',
            'Free extension: native proposals clipped by occupied support -> reusable physical convex cells.',
            'Directional rotating-body support at Bezier vertices + Jensen certifies the whole polynomial.',
            'FOCI full-coverage gate: all spans certified => hard-free problem; otherwise original objective.',
            'Independent original surface validation rejects model misses. No lower sigma / smaller robot.',
            '33 normalized workspace configurations + 3 metric ground regressions, reported separately.',
            'Original 12-method fixed-yaw matrix retained as history, NEVER relabeled as SO(3).',
            'Not a complete articulated quadruped / gait / closed-loop dynamics evaluation.',
            'Unmeasured first-feasible time, VRAM, continuous minimum clearance remain NA.'
        ]
        for i,line in enumerate(lines):fig.text(.05,.85-.052*i,line,fontsize=12)
        fig.text(.05,.10,r'$a^Tp+h_a(\bar w)+\nabla h_a(\bar w)^T(w-\bar w)+\frac{L\|a\|}{2}\|w-\bar w\|^2\leq b-\epsilon$',fontsize=18)
        fig.text(.05,.045,'Free proposals alone are NOT safety certificates; occupied retains veto. Failed trajectories cannot be executed.',fontsize=12)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,14));matrix=np.array([[next(m['success_rate'] for m in metrics if m['scene']==s and m['method']==method) for method in METHODS] for s in cfg['scenes']])
        im=ax.imshow(matrix,vmin=0,vmax=1,aspect='auto',cmap='YlGnBu');ax.set_xticks(range(4),METHODS,rotation=20,ha='right');ax.set_yticks(range(len(cfg['scenes'])),cfg['scenes'],fontsize=8)
        for i in range(len(matrix)):
            for j in range(4):ax.text(j,i,f'{matrix[i,j]:.0%}',ha='center',va='center',fontsize=8)
        ax.set_title(f'All {len(cfg["scenes"])} scene conditions | {len(rows)} requests | seeds 0/1/2\nSO(3) extensions; ground and normalized workspace are separate cohorts')
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'success_heatmap.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        for name,key in [('query_mean_s','query_mean_s'),('free_constraints','free_hulls_or_corridors')]:
            fig,ax=plt.subplots(figsize=(15,9));x=np.arange(len(cfg['scenes']))
            for j,method in enumerate(METHODS):ax.bar(x+(j-1.5)*.2,[next(m[key] for m in metrics if m['scene']==s and m['method']==method) for s in cfg['scenes']],.2,label=method)
            ax.set_xticks(x,cfg['scenes'],rotation=80,ha='right',fontsize=8);ax.set_title(name+' | all attempts, not only successes');ax.legend();fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=130);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(19,8))
        labels=[p['cohort']+' / '+p['ours'] for p in paired_aggregate]
        for ax,key,title in zip(axes,['success_delta','query_delta_all_s','length_delta_common'],
                ['Success-rate delta (higher better)','All-query time delta, s (lower better)',
                 'Common-success length delta (lower better; separate units)']):
            for i,p in enumerate(paired_aggregate):
                d=p['metrics'][key]
                if d['mean'] is None:continue
                lo,hi=d['bootstrap95'];c=draw.COLORS[1] if p['ours'].startswith('splat') else draw.COLORS[3]
                ax.plot([lo,hi],[i,i],color=c,lw=2);ax.scatter(d['mean'],i,color=c,s=22)
            ax.axvline(0,color='gray',ls='--');ax.set_yticks(range(len(labels)),labels if ax is axes[0] else [])
            ax.invert_yaxis();ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.2)
        fig.suptitle('Free vs occupied-only: paired scene means and scene-bootstrap 95% intervals\nNo selection of successful seeds; a single-scene interval is not evidence of generalization.')
        fig.tight_layout();fig.savefig(out/'paired_effects.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        stage_names=['accepted','initialization / no spline','solver status / residual','native body / domain',
                     'reference surface / domain','endpoint / remaining contract']
        fig,axes=plt.subplots(2,3,figsize=(19,10));stage_colors=['#29905a','#777777','#c18a2c','#8060b5','#c64e4e','#333333']
        for ax,cohort in zip(axes.flat,dict.fromkeys(r['cohort'] for r in rows)):
            bottom=np.zeros(4)
            for stage,color in zip(stage_names,stage_colors):
                vals=[]
                for method in METHODS:
                    group=[r for r in rows if r['cohort']==cohort and r['method']==method]
                    vals.append(sum(failure_stage(r)==stage for r in group)/len(group))
                ax.bar(range(4),vals,bottom=bottom,color=color,label=stage);bottom+=vals
            ax.set_title(cohort);ax.set_xticks(range(4),METHODS,rotation=22,ha='right',fontsize=8);ax.set_ylim(0,1)
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3)
        fig.suptitle('Acceptance funnel: every request counted once; detailed native/reference reasons retained',y=.995)
        fig.tight_layout(rect=[0,0,1,.91]);fig.savefig(out/'failure_stages.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(17,6))
        for ax,scene in zip(axes,[s for s in cfg['scenes'] if s.startswith('ground__')]):
            group=[p for p in ground_comparison if p['scene']==scene]
            x=np.arange(len(group));ax.bar(x-.18,[p['previous_successes'] for p in group],.36,label='Previous SO(3) version')
            ax.bar(x+.18,[p['current_successes'] for p in group],.36,label='Current frozen version')
            ax.set_xticks(x,[p['method'] for p in group],rotation=25,ha='right',fontsize=8);ax.set_ylim(0,24)
            ax.set_title(scene.replace('ground__',''));ax.set_ylabel('Accepted / 24')
        axes[0].legend(fontsize=9);fig.suptitle('Same ground tasks: implementation regression audit (not the pure free ablation)')
        fig.tight_layout();fig.savefig(out/'previous_ground_regression.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(metrics),16):
            fig,ax=plt.subplots(figsize=(16,10));ax.axis('off');subset=metrics[start:start+16]
            cells=[[m['scene'],m['method'],f"{m['successes']}/{m['requests']}",fmt(m['query_mean_s']),fmt(m['query_p95_s']),fmt(m['length_success_mean']),fmt(m['detour_ratio_success_mean'])] for m in subset]
            t=ax.table(cellText=cells,colLabels=['Scene','Method','Valid / N','Mean s','P95 s','Length*','Detour*'],loc='center',colWidths=[.25,.17,.10,.1,.1,.1,.1]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.8)
            ax.set_title('Complete scene metrics | *successful subset; paired differences are reported separately\nGround lengths in meters; workspace lengths in normalized coordinates. Do not mix units.');pdf.savefig(fig);plt.close(fig)
        for scene in cfg['scenes']:gallery(scene,packets[scene],[r for r in rows if r['scene']==scene],out,cfg,pdf)
        for scene in cfg['scenes']:
            if packets[scene]['motion_domain']=='ground':
                for task in packets[scene]['tasks']:
                    gallery(scene,packets[scene],[r for r in rows if r['scene']==scene],out,cfg,pdf,task_id=task['task'])
        old=ROOT/'reports/latest/navigation_complete_20261023'
        for file in ['success_heatmap.png','cohort_success.png']:
            fig,ax=plt.subplots(figsize=(14,18));ax.imshow(Image.open(old/file));ax.axis('off');ax.set_title('HISTORICAL fixed-yaw protocol: not comparable to SO(3) success / timing');pdf.savefig(fig);plt.close(fig)
        for historical in read(old/'scene_metrics.json'):
            fig,ax=plt.subplots(figsize=(17,10));ax.axis('off');cells=[]
            for method,m in historical['methods'].items():
                quality=m['quality_valid_only'];q=m['query_s']
                cells.append([method,f"{m['valid']}/{m['requests']}",fmt(q['mean']),fmt(q['p95']),
                    fmt(quality['path_length']['mean']),fmt(quality['detour_ratio']['mean']),
                    fmt(quality['total_turn_rad']['mean']),fmt(quality['bending_proxy']['mean']),
                    fmt(m['clearance_whitened_lower_bound_valid']['mean'])])
            t=ax.table(cellText=cells,colLabels=['Historical method','Valid / N','Mean s','P95 s','Length*','Detour*','Turn rad*','Bending*','Whitened LB*'],
                loc='center',colWidths=[.24,.09,.085,.085,.085,.085,.085,.085,.1]);t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,2.)
            ax.set_title('HISTORICAL FIXED YAW - NOT THE SO(3) PROTOCOL\n'+historical['scene']+' | all 12 comparators retained',fontsize=17,color='darkred')
            fig.text(.05,.12,'* Valid-only quality. Length in normalized coordinates, not meters. Reused unchanged from navigation_complete_20261023.',fontsize=11)
            fig.text(.05,.07,'Additional stage, memory and failure fields: historical_fixed_yaw/scene_metrics.json. Never compare these timings directly with the new SO(3) table.',fontsize=10)
            pdf.savefig(fig);plt.close(fig)
    # Preserve every historical comparator and metric in its own labeled panel.
    history=out/'historical_fixed_yaw';history.mkdir(exist_ok=True)
    for file in ['ALL_METRICS.md','aggregate.json','scene_metrics.json','scene_method_metrics.csv','paired_scene_metrics.json','mapping_statistics.json']:
        shutil.copyfile(ROOT/'reports/latest/navigation_complete_20261023'/file,history/file)
    (history/'README.md').write_text('# 历史固定朝向：33 配置、12 方法\n\n原始结果原样保留，未重命名为 SO(3)，不得与新表直接比较。\n\n[完整指标](ALL_METRICS.md) · [历史所有场景与所有方法图集](../../navigation_complete_20261023/visual_gallery/README.md)\n')
    (out/'ALL_METRICS.md').write_text('# 当前完整 SO(3) 逐场景指标\n\n'+table(metrics)+'\n')
    summary=['# 全场景 SO(3) 与方向支撑自由证书','',f'已核验 {len(sources)} 个 worker / {len(rows)} 次请求；未删除失败。',
        '', '[完整 PDF](complete_SO3_navigation.pdf) · [全部逐场景指标](ALL_METRICS.md) · [图集](visual_gallery/README.md) · [配对差值](paired.json)',
        '', '[与上一版三个地面场景的逐任务回归核对](previous_ground_regression.json) 单列，不能把同版本自由消融等同于相对旧版全面提升。',
        '', '## 本次修复', '',
        '1. occupied-only 共同姿态 A*；自由查询不再额外消耗初始化预算。相同输入初始化仅计算一次，所有方法计入原计算时间；另列实际回放墙钟时间。失败也共享，不能从缓存挑最好路线。',
        '2. 自由域采用 Bezier 控制点上的旋转支撑凸上界与 Jensen 连续证书，避免平移半径大球包络错误地排除长窄自由走廊；候选按归一化最小余量确定排序。',
        '3. 便宜 occupied 分离平面已能认证的边，不再查询自由索引；IPOPT acceptable 约束残差与验收保持一致，未放松验收。',
        '4. FOCI 仅在全部样条段都有硬证书时去掉冗余软卷积；部分覆盖完整保留原目标与可行集。部分删除软场的开发版本在 office0 失败，已弃用而非藏起。',
        '', '## 场景与协议', '',
        '恢复原 33 配置：OMPL.app 18、Replica 8、EGO 3、自建 3、Stonehenge 代理 1；另保留 3 个米制地面语义任务组。任务、地图与起终点不按成绩筛选。',
        '三维工作空间沿用原最长边10归一化及20任务/seed；不是机器狗步态实验。地面组保留8任务/seed、固定高度与15度倾斜约束。二者不能混合长度和成功率。',
        '四方法都是官方核心的 SO(3) 扩展，不是原论文未经修改的性能。原始场景参考表面独立验收；Stonehenge仅有代理几何，不构成真实环境安全证明。',
        '', '## 完整历史对照', '',
        '[历史固定朝向 12 方法完整指标](historical_fixed_yaw/ALL_METRICS.md) 原样单列；不能将未迁移的 RRT*/SFC/NeRF-Nav 历史指标当作同协议 SO(3) 基线。',
        '', '## 边界', '',
        '成功路径长度/平滑性采用成功子集；比较增益用 paired.json 的共同成功任务。首次可行解时间、VRAM 和连续距离下界未采集则 NA，不填0。三维姿态碰撞连续认证不等于全关节机器狗控制。',
        '自由证书不能补回地图漏掉的表面；额外硬走廊可能限制可行集，仍必须报告失败。FOCI 未覆盖段仍为软碰撞目标，未通过连续验收不能执行。',
        '', '## 分组汇总','', '|组|方法|成功/请求|macro|scene std|95% CI|', '|---|---|---:|---:|---:|---|']
    for a in aggregates:summary.append(f"|{a['cohort']}|{a['method']}|{a['successes']}/{a['requests']}|{a['macro_success']:.3f}|{fmt(a['scene_std'])}|{a['scene_bootstrap95']}|")
    summary+=['','## 同一地面任务与上一版比较','',
        '下表包含共同实现修复，不是自由信息的纯消融；纯消融请比较本次相同基础版本的 paired.json。所有新增和丢失任务 ID 均在 previous_ground_regression.json 中。',
        '', '|场景|方法|旧→新 成功/24|新增/丢失|旧→新 查询均值(s)|','|---|---|---|---:|---|']
    for g in ground_comparison:
        summary.append(f"|{g['scene']}|{g['method']}|{g['previous_successes']}→{g['current_successes']}|{len(g['gained'])}/{len(g['lost'])}|{g['previous_query_mean_s']:.3f}→{g['current_query_mean_s']:.3f}|")
    summary+=['','## 复现','',
        '先检出 manifest 中冻结的 integration/upstream 提交，选择空闲设备；禁止直接混用后续源码生成的结果。GPU 调度记录见 manifest.scheduling；GPU 0 出现外部高负载后，后续作业切换至 GPU 1，已完成结果保留。每个原始 worker 的 manifest/launch 记录实际设备。',
        f'```bash\nPYTHONPATH=src python scripts/run-so3-complete-matrix.py --root {root} --prepare-only\nPYTHONPATH=src python scripts/resume-so3-matrix-queue.py --root {root} --gpu 1 --foci-workers 4 --cpu-workers 8\nPYTHONPATH=src python scripts/report-so3-complete-matrix.py --root {root} --out {out}\n```']
    (out/'README.md').write_text('\n'.join(summary)+'\n')
    conclusions=['# 配对结论与剩余失败', '', '每项增益均按相同 scene / task / seed 配对。不同成功子集的路径长度不可直接排名。', '',
        '|组|自由扩展|新增/丢失成功|成功率差 mean [95% CI]|查询差 mean s|共同成功路径差|',
        '|---|---|---:|---|---:|---:|']
    for p in paired_aggregate:
        v=p['metrics'];conclusions.append(f"|{p['cohort']}|{p['ours']}|{p['gained']}/{p['lost']}|{v['success_delta']['mean']:.4f} {v['success_delta']['bootstrap95']}|{fmt(v['query_delta_all_s']['mean'])}|{fmt(v['length_delta_common']['mean'])}|")
    conclusions+=['','## 必须区分的失败', '',
        '- `pose_Astar_*`：共同初始化阶段的端点、连通性、预算问题；不能归因于后续优化器，也不能隐去失败任务。',
        '- `solver:*`：优化状态不通过；硬自由约束并不保证局部求解器一定收敛。',
        '- `reference_surface_intersection`：原表面与 native 椭球支撑/候选曲线存在差异。free 相对 occupied 的证明不能自动补回地图漏表面。',
        '- `domain_midpoint_invalid`：域/地面支撑/倾斜等不通过；单椭球安全并不意味着 nominal feet 有观测支撑。',
        '- `native_midpoint_overlap_or_unresolved`：原生地图连续碰撞检查拒绝。不能仅凭优化器报告成功来执行。',
        '- FOCI 的官方软高斯卷积在 2σ 有界障碍之外仍非零，且沿用 jerk/overlap/goal 权重，不是最短路目标。因此即使直线已可行，也可能绕行；完整自由证书门控可消除这部分冗余排斥，但只适用于被完整认证的曲线。',
        '', '## 逐场景失败计数','']
    for m in metrics:
        if m['failure_counts']:conclusions.append(f"- {m['scene']} / {m['method']}: `{json.dumps(m['failure_counts'],ensure_ascii=False)}`")
    conclusions+=['', '## 解释范围', '',
        '图集显示抽样椭球，规划仍用全部组件。地图来自冻结的有限首交深度观测，不是完整真实世界安全证明。',
        '规划器允许全三轴旋转，不表示每条冻结任务都需要大姿态变化。地面组限制倾角，三维工作空间组不限倾角；机器人半轴仍是共同的小单椭球。',
        '完整场景矩阵是验证，不依据它继续调参。任何负增益都原样报告。并发负载与缓存时间还原使其适合开发对比，不能当隔离硬件上的实时性认证。',
        '开发阶段失败的部分软场切换版本见 development.json；主线采用完整证书门控。']
    (out/'CONCLUSIONS.md').write_text('\n'.join(conclusions)+'\n')
    images=[f'{s}.jpg' for s in cfg['scenes']]
    images += [f'{s}_task{t["task"]:02d}.jpg' for s in cfg['scenes'] if packets[s]['motion_domain']=='ground' for t in packets[s]['tasks']]
    (out/'visual_gallery/README.md').write_text('# 完整原场景、表征、所有方案路径与旋转本体\n\n每个场景展示 seed0 全部任务（含失败）；地面组另逐任务展示起点 RGB、检索视角和四种实际姿态轨迹，不删失败。有真实 RGB 的 Replica 显示真实图；其他为原几何而非伪造 RGB。\n\n'+'\n'.join(f'![{s}]({s})\n' for s in images))
    print(table(metrics));print('COMPLETE',len(rows),'requests',out,flush=True)


if __name__=='__main__':main()
