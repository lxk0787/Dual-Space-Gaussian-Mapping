"""Measured-ramp outdoor demo: verified metrics, actual RGB, rich 3D context.

All numerical clearance/slope plots are diagnostics, NOT additional continuous
certificates or semantic/physical ground truth. No scene is AI generated.
"""
import csv,json,html,shutil,textwrap
import sys,subprocess,os,importlib.metadata as metadata
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .io import atomic_json,sha256
from .odometry import camera_extrinsic
from .navigation import planning_geometry
from .refined_navigation import sphere_body
from .ground_surface import IndexedCollision,SphereIndexedCollision
from .measured_stairs import transition_roi
from .measured_ramps import MeasuredRampDomain,doorway_ramp_roi
from .refined_report import PublicRGB,wire,axes3,projection
from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans

OLD=Path('/runs/go2w_refined_20261107/capture3')
REVIEWS={
    'blue_door':'Frozen indoor control; no new semantic GT.',
    'courtyard_bench':'Bench visible in context; local GMM evidence covers only part of it.',
    'parked_car':'White parked car qualitatively visible; not annotated ground truth.',
    'parked_bicycles':'Yellow parked bicycles visible; distant sparse support.',
    'tree_trunk':'Tree fragment visible; not a complete trunk reconstruction.',
    'flower_planter':'Planter edge visible; a single support component, incomplete shape.',
    'pavilion_column':'Pavilion context matches, but GMM evidence is mainly roof; COLUMN localization uncertain.',
    'building_entrance':'Entrance visible, support is near the threshold, not a complete door mask.',
    'laundry':'UNCONFIRMED: covers/person/bikes in context; no verified clothes-hanging identity.'}


def sampled_clearance(collision,xyz,cap=.5):
    """Sampled sphere-to-occupied support distance, clipped at cap (meters)."""
    answer=[]
    for point in xyz:
        ids=collision.candidates(point-cap,point+cap)
        if not len(ids):answer.append(cap);continue
        q,V=collision.eigenvalues[ids],collision.eigenvectors[ids]
        delta=point-collision.means[ids];x=np.einsum('nji,nj->ni',V,delta)
        if np.any(np.sum(x*x/q,axis=1)<=1):answer.append(-collision.body.reach);continue
        lo=np.zeros(len(ids));hi=np.sqrt(np.sum(q*x*x,axis=1))
        for _ in range(48):
            mid=(lo+hi)/2;outside=np.sum(q*x*x/(q+mid[:,None])**2,axis=1)>1
            lo=np.where(outside,mid,lo);hi=np.where(outside,hi,mid)
        closest=q*x/(q+hi[:,None]);distance=np.linalg.norm(x-closest,axis=1)-collision.body.reach
        answer.append(min(cap,float(distance.min())))
    return np.asarray(answer)


def metric_geometry(xyz):
    delta=np.diff(xyz,axis=0);length=np.linalg.norm(delta,axis=1);horizontal=np.linalg.norm(delta[:,:2],axis=1)
    slope=np.degrees(np.arctan2(abs(delta[:,2]),np.maximum(horizontal,1e-12)))
    return dict(path_length_m=float(length.sum()),horizontal_length_m=float(horizontal.sum()),
        ascent_m=float(np.maximum(delta[:,2],0).sum()),descent_m=float(np.maximum(-delta[:,2],0).sum()),
        straight_distance_m=float(np.linalg.norm(xyz[-1]-xyz[0])),
        path_to_straight_ratio=float(length.sum()/max(np.linalg.norm(xyz[-1]-xyz[0]),1e-12)),
        sampled_slope_p95_deg=float(np.percentile(slope,95)),sampled_slope_max_deg=float(slope.max()))


def checked(path,record,collision,domain,validated=None):
    digest=sha256(path);z=np.load(path)
    cert=(validated or {}).get(digest)
    if cert is None:cert=certify_spans(z['bezier_spans'],collision,domain=domain,max_depth=14)
    if not cert['valid']:raise ValueError('Saved trajectory failed independent verification: '+str(path))
    xyz=evaluate_spans(z['bezier_spans'],81)[:,:3]
    np.testing.assert_allclose(xyz,z['xyz'],atol=1e-7,rtol=0)
    if max(np.linalg.norm(xyz[0]-record['start']),np.linalg.norm(xyz[-1]-record['goal']))>1e-4:raise ValueError('Changed saved endpoint')
    return xyz,dict(path_sha256=digest,certificate=cert,reused_identical_curve_certificate=digest in (validated or {}))


def validation_cache(path,cfg,navs):
    if path is None:return {},None
    old=json.loads(Path(path).read_text())
    if old['config']!=cfg:raise ValueError('Cached validation uses different configuration or input hashes')
    for nav in navs:
        for source,digest in nav['source_hashes_at_start'].items():
            if sha256(source)!=digest:raise ValueError('Verifier/planning source changed; do not reuse certificate cache')
    records=old['independent_curve_acceptance']
    if not all(r['certificate']['valid'] for r in records):raise ValueError('Cache contains rejected curves')
    return {r['path_sha256']:r['certificate'] for r in records},dict(path=str(path),sha256=sha256(path),original_validation_generator_sha256=old['source_sha256'])


def checked_profile(path,cfg):
    path=Path(path)
    if sha256(path)!=cfg['profile_sha256']:raise ValueError('Profile/pose/camera metadata changed since frozen evaluation')
    profile=json.loads(path.read_text());trajectory=Path(profile['trajectory'])/'trajectory.npz'
    if sha256(trajectory)!=cfg['trajectory_sha256']:raise ValueError('Trajectory bytes changed since frozen evaluation')
    return profile


def render(root,publish,reuse_validation=None):
    root,publish=Path(root),Path(publish);source=sha256(__file__)
    if publish.exists():raise FileExistsError('Preserve previous published result; select another publish path')
    if not (root/'suite.complete.json').exists():raise ValueError('Full goal shards / replay evaluation not complete')
    out=root/'report';out.mkdir(exist_ok=True)
    cfg=json.loads((root/'config.resolved.json').read_text());retrieval=json.loads((root/'task-map/retrieval/results.json').read_text());queries={q['query_id']:q for q in retrieval['queries']}
    profile=checked_profile(OLD/'profiles-final/profiles.json',cfg);support=OLD/'ground-support-complete/ground_support.npz';s=np.load(support)
    assert sha256(support)==cfg['support_sha256'] and sha256(cfg['geometry'])==cfg['geometry_sha256']
    with np.load(cfg['geometry']) as z:occ,free,adapter=planning_geometry(z)
    points=s['centers'];body=sphere_body(.13);lo=np.minimum(points.min(0),occ['means'].min(0))-2;hi=np.maximum(points.max(0),occ['means'].max(0))+2
    domain=MeasuredRampDomain(body,lo,hi,points,float(s['spacing']),view_counts=s['view_counts'],roi=transition_roi(profile),ramp_roi=doorway_ramp_roi(profile))
    collision=IndexedCollision(body,occ['means'],occ['covariances']*4);near=SphereIndexedCollision(body,occ['means'],occ['covariances']*4)
    navs=[json.loads((root/('navigation-shard-'+str(i))/'results.json').read_text()) for i in range(2)];tasks={};rows=[];curves={};audits=[]
    validated,validation_receipt=validation_cache(reuse_validation,cfg,navs)
    for nav in navs:
        assert nav['map_sha256']==cfg['geometry_sha256'] and nav['support_sha256']==cfg['support_sha256'] and nav['seed']==0
        assert nav['radius_m']==.13 and nav['ground_mode']=='measured_ramps'
        for task in nav['tasks']:
            key=(task['query_id'],task['arrival_policy'])
            if key in tasks:raise ValueError('Duplicate task across shards')
            tasks[key]=task
    expected={(q,policy) for q in cfg['query_ids'] for policy in ['observed_viewpoint','object_approach']}
    if set(tasks)!=expected:raise ValueError('Missing or extra evaluated task; do not silently drop')
    for key in [(q,p) for q in cfg['query_ids'] for p in ['observed_viewpoint','object_approach']]:
        task=tasks[key];good=next((a for a in task['attempts'] if a['status']=='certified_estimated_map'),{})
        row=dict(query_id=key[0],arrival_policy=key[1],domain=queries[key[0]]['domain'],status=task['status'],seed=0,
            text=queries[key[0]]['text'],object_id=task.get('object_id'),rank=good.get('rank'),
            attempts=len(task['attempts']),all_attempts_s=sum(a['elapsed_s'] for a in task['attempts']),
            successful_attempt_s=good.get('elapsed_s'),endpoint_error_m=good.get('endpoint_error_m'),
            object_center_distance_m=good.get('final_object_center_distance_m'),target_support_distance_m=good.get('target_support_distance_m'),
            semantic_review=REVIEWS[key[0]],semantic_ground_truth=False,
            failures=[a.get('error') for a in task['attempts'] if a['status']!='certified_estimated_map'])
        row.update({k:good.get('official_times',{}).get(k) for k in ['times_astar','times_collision_set','times_polytope','times_opt']})
        row.update(solver_s=good.get('equations',{}).get('solve_s'),soc_constraints=good.get('equations',{}).get('soc_constraints'),
            native_free_corridor_hits=good.get('free_corridor_hits'))
        if task['status']=='certified_estimated_map':
            xyz,receipt=checked(task['path'],task,collision,domain,validated);curves[key]=xyz;audits.append(dict(query_id=key[0],policy=key[1],seed=0,**receipt));row.update(metric_geometry(xyz))
            subset=xyz[np.unique(np.linspace(0,len(xyz)-1,min(241,len(xyz))).astype(int))]
            gap=sampled_clearance(near,subset);row.update(sampled_clearance_min_m=float(gap.min()),sampled_clearance_p05_m=float(np.percentile(gap,5)),clearance_samples=len(subset))
        rows.append(row)
    replay_rows=[]
    for seed in [1,2]:
        result=json.loads((root/('replay-seed-'+str(seed))/'results.json').read_text())
        assert result['geometry_sha256']==cfg['geometry_sha256']
        if {(r['query_id'],r['arrival_policy']) for r in result['tasks']}!=expected:raise ValueError('Incomplete replay tasks')
        for r in result['tasks']:
            rr={k:v for k,v in r.items() if k not in ['equations','certificate']};replay_rows.append(rr)
            if r['status']=='certified_estimated_map':
                _,receipt=checked(r['path'],r,collision,domain,validated);audits.append(dict(query_id=r['query_id'],policy=r['arrival_policy'],seed=seed,**receipt))
    seed_stats=[]
    for row in rows:
        rr=[r for r in replay_rows if r['query_id']==row['query_id'] and r['arrival_policy']==row['arrival_policy']]
        values=([row['path_length_m']] if row['status']=='certified_estimated_map' else [])+[r['path_length_m'] for r in rr if r['status']=='certified_estimated_map']
        seed_stats.append(dict(query_id=row['query_id'],arrival_policy=row['arrival_policy'],valid_seeds=len(values),
            path_length_mean_m=float(np.mean(values)) if values else None,path_length_std_m=float(np.std(values,ddof=1)) if len(values)>1 else None))
    gates={}
    for name in ['fixed-gate','fixed-gate-original-geometry']:
        g=json.loads((root/name/'results.json').read_text());gates[name]=g
        if g['status']=='certified_estimated_map':
            if name=='fixed-gate':xyz,receipt=checked(root/name/'path.npz',g,collision,domain,validated)
            else:
                with np.load(g['geometry_file']) as z:oo,_,_=planning_geometry(z)
                cc=IndexedCollision(body,oo['means'],oo['covariances']*4);xyz,receipt=checked(root/name/'path.npz',g,cc,domain)
            audits.append(dict(gate=name,seed=0,**receipt))
    visibility=json.loads((root/'visibility/results.json').read_text());v=np.load(root/'visibility/visibility.npz')
    outdoor=[r for r in rows if r['domain']=='outdoor'];good=[r for r in outdoor if r['status']=='certified_estimated_map']
    totals=dict(all_tasks=len(rows),all_geometric_success=sum(r['status']=='certified_estimated_map' for r in rows),
        outdoor_tasks=len(outdoor),outdoor_geometric_success=len(good),outdoor_queries=len({r['query_id'] for r in outdoor}),
        outdoor_rank1_geometric_success=sum(r['rank']==1 for r in good),outdoor_fallback_arrivals=sum(r['rank']!=1 for r in good),
        outdoor_distinct_arrived_object_ids=len({r['object_id'] for r in good}),
        outdoor_path_length_mean_m=float(np.mean([r['path_length_m'] for r in good])) if good else None,
        outdoor_path_length_min_m=min((r['path_length_m'] for r in good),default=None),outdoor_path_length_max_m=max((r['path_length_m'] for r in good),default=None),
        outdoor_task_latency_mean_s=float(np.mean([r['all_attempts_s'] for r in outdoor])),
        outdoor_task_latency_p50_s=float(np.percentile([r['all_attempts_s'] for r in outdoor],50)),
        outdoor_task_latency_p95_s=float(np.percentile([r['all_attempts_s'] for r in outdoor],95)),
        shard_setup_s=[n['setup_s'] for n in navs],peak_worker_rss_bytes=max(n['peak_rss_bytes'] for n in navs),
        peak_worker_torch_allocated_bytes=max(n['peak_torch_allocated_bytes'] for n in navs),
        occupied=len(occ['means']),free=len(free['means']),ramp_patches=len(domain.ramp_models),
        original_native_geometry_serialized_bytes=json.loads((OLD/'task-map/manifest.json').read_text())['planning_geometry']['native_bytes'],
        derived_collision_npz_bytes=Path(cfg['geometry']).stat().st_size,ramp_definition_json_bytes=(root/'ramps.json').stat().st_size,
        scene_bootstrap_ci=None,scope='One capture geometric development demo, no semantic/pose GT or physical robot execution. Task latencies include all failures/cold search; not isolated real-time benchmarks.')
    metrics=dict(schema='real_capture_layered_ramp_outdoor_report_v1',totals=totals,seed0_tasks=rows,replay_tasks=replay_rows,
        seed_summary=seed_stats,gates=gates,visibility={k:x for k,x in visibility.items() if k not in ['blind_limit','witnesses']},
        ramp_fit=domain.ramp_fit,independent_curve_acceptance=audits,config=cfg,source_sha256=source,validation_cache=validation_receipt,
        note='Clearance/slope samples are diagnostics, not proofs. Overlay unchanged from previous validated condition. Native source geometry is not flattened.')
    atomic_json(out/'metrics.json',metrics);atomic_json(out/'raw_tasks.json',dict(tasks=list(tasks.values())))
    for src,name in [(root/'config.resolved.json','config.resolved.json'),(root/'ramps.json','ramp_definitions.json'),
        (root/'task-map/retrieval/outdoor_text_encoder.json','outdoor_text_encoder.json'),
        (Path(cfg['geometry']).parent/'manifest.json','collision_overlay_manifest.json')]:shutil.copy2(src,out/name)
    versions={}
    for package in ['numpy','torch','scipy','matplotlib','plotly','pytest','open3d']:
        try:versions[package]=metadata.version(package)
        except metadata.PackageNotFoundError:versions[package]=None
    planning_code="import sys,json,importlib.metadata as m;print(json.dumps(dict(python=sys.version,packages={p:m.version(p) for p in ['numpy','torch','scipy','clarabel','cvxpy','open3d']})))"
    planning=json.loads(subprocess.check_output(['/data/external/navigation_benchmarks/splatplan-env/bin/python','-c',planning_code],text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='')))
    atomic_json(out/'software_environment.json',dict(main=dict(python=sys.version,packages=versions),planning=planning,
        upstreams=dict(GMMap='55bd212',OVI_MAP='12aa03c',Splat='e996e229'),integration_source_commit=cfg['integration_commit']))
    columns=sorted(set(k for r in rows for k in r))
    with (out/'task_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    surface=np.load(OLD/'task-map/observed_surface.npz');take=np.unique(np.linspace(0,len(surface['xyz'])-1,110000).astype(int));cloud=surface['xyz'][take];color=surface['rgb'][take]/255.
    frames=sorted([r for p in profile['profiles'].values() for r in p['frames']],key=lambda r:r['source_frame_id']);E=camera_extrinsic(profile['source'])
    bodypos=np.array([(np.asarray(r['world_from_camera'])@np.linalg.inv(E))[:3,3] for r in frames]);photo_tree=cKDTree(bodypos);public=PublicRGB();pages=[];images=[]
    pdf=PdfPages(out/'outdoor_navigation.pdf')
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=165,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig);images.append(name+'.png')
    fig=plt.figure(figsize=(12,8));fig.text(.05,.93,'Layered ramp support and full outdoor goal navigation',fontsize=20,weight='bold')
    lines=[f"Outdoor geometric arrivals: {len(good)}/{len(outdoor)} across {totals['outdoor_queries']} text queries; distinct arrived IDs: {totals['outdoor_distinct_arrived_object_ids']}",
        f"All tasks: {totals['all_geometric_success']}/{len(rows)}; outdoor rank-1 arrivals {totals['outdoor_rank1_geometric_success']}/{len(outdoor)}, {totals['outdoor_fallback_arrivals']} ranked-candidate fallbacks. Sphere r=.13m; occupied 2 sigma.",
        f"{len(domain.ramp_models)} ramp envelopes, existing step support retained, no native surface flattened. Same historical 382-component reversible collision overlay.",
        f"High-camera diagnostics: {visibility['return_only_without_outgoing_free_contradiction']} return-only cells, {visibility['return_surface_with_outgoing_point_depth_conflict']} return-visible/outgoing-conflict cells.",
        f"Nominal flat-ground near-field blind limit median: {visibility['median_ideal_flat_ground_blind_limit_m']:.2f}m. Visibility and pose/depth conflict can coexist.",
        'Frozen object features; only new text encoded. No new image network, geometry remapping, or tracking. All tasks start at original frame 0.',
        'Seed 0 includes full search. Seeds 1/2 repeat stochastic corridor/optimization on saved seeds; replay timings EXCLUDE search.',
        'NO semantic GT / pose GT / physical robot execution. Pavilion column localization and laundry identity are unconfirmed; geometric arrival is NOT semantic success.',
        'The sphere is not a validated full-dog envelope. Ramps are nominal body support, not contact/gait or flattening the real stairs.',
        'First global search remains minutes, not real-time control. Worker RSS is not a simultaneous whole-system peak. Every failure is retained.']
    fig.text(.05,.19,'\n\n'.join(textwrap.fill(x,115) for x in lines),fontsize=10);save(fig,'00_summary')
    fig,axes=plt.subplots(1,3,figsize=(15,5));names=visibility['names'];counts=v['counts']
    for phase,label in enumerate(['Outgoing','Return']):axes[0].bar(np.arange(6)+phase*.36,counts[:,phase,:].sum(0),width=.36,label=label)
    axes[0].set_xticks(np.arange(6)+.18);axes[0].set_xticklabels(names,rotation=35,ha='right',fontsize=8);axes[0].legend();axes[0].set_title('Visibility states, not free/occupied authorization')
    pp=v['nominal_floor_points'];axes[1].scatter(pp[:,1],pp[:,2],s=3,c='#b8b8b8',alpha=.4)
    axes[1].scatter(pp[v['return_only'],1],pp[v['return_only'],2],s=5,c='#307cc2',label='Return-only / no outgoing conflict');axes[1].scatter(pp[v['return_surface_outgoing_conflict'],1],pp[v['return_surface_outgoing_conflict'],2],s=4,c='#bc3b43',label='Return surface / outgoing conflict')
    axes[1].set(xlabel='world y [m]',ylabel='nominal floor z [m]',title='Do not average separated height layers');axes[1].legend(fontsize=7)
    blind=[r for r in visibility['blind_limit'] if r['ideal_flat_ground_near_limit_m'] is not None];axes[2].plot([r['elapsed_s'] for r in blind],[r['ideal_flat_ground_near_limit_m'] for r in blind],'.',ms=3)
    axes[2].set(xlabel='capture time [s]',ylabel='ideal flat-ground near limit [m]',title='Camera/ground/FOV model, not GT');save(fig,'01_visibility_and_blind_area')
    fig,axes=plt.subplots(2,3,figsize=(15,7))
    for ax,t in zip(axes.ravel(),[173,178,180,782,785,789]):
        r=min(frames,key=lambda r:abs(r['elapsed_s']-t));ax.imshow(public(r['rgb']));ax.set_title(f"Actual RGB {r['elapsed_s']:.1f}s / f{r['source_frame_id']}",fontsize=10);ax.axis('off')
    fig.suptitle('Outgoing vs return stair observations: real RGB, automatically redacted');save(fig,'02_stair_rgb_directions')
    fig=plt.figure(figsize=(14,7));ax=fig.add_subplot(121,projection='3d');ay=fig.add_subplot(122)
    roi=np.asarray(cfg['ramp_roi']);ci=np.all(cloud>=roi[0]-[0,0,.5],axis=1)&np.all(cloud<=roi[1]+[0,0,1.],axis=1)
    ax.scatter(*cloud[ci].T,c=color[ci],s=.7,alpha=.2,rasterized=True);polys=[]
    for model in domain.ramp_models:
        x0,y0=model['xy_lower'];x1,y1=model['xy_upper'];a,b,c=model['plane'];polys.append([[x,y,a*x+b*y+c-float(s['body_floor_height_m'])] for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]])
    if polys:ax.add_collection3d(Poly3DCollection(polys,facecolors='#39aa79',edgecolors='#247350',alpha=.35,lw=.25))
    axes3(ax,roi[0]-[0,0,.5],roi[1]+[0,0,1.],elev=32,azim=-38);ax.set_title('Measured context + fitted ramp reference (not new solids)')
    ay.scatter([m['slope_deg'] for m in domain.ramp_models],[m['heldout_residual_max_m'] for m in domain.ramp_models],s=10,c='#287c66')
    ay.axhline(.06,c='red',ls='--');ay.set(xlabel='fitted plane slope [deg]',ylabel='held-out cell max residual [m]',title='Complete observed footprints, height modes separate');ay.grid(alpha=.2);save(fig,'03_fitted_ramp_layers')
    fig,axes=plt.subplots(1,2,figsize=(15,9))
    low=cloud[:,2]<1.8
    for ax in axes:ax.scatter(cloud[low,0],cloud[low,1],c=color[low],s=.45,alpha=.35,rasterized=True)
    palette=plt.get_cmap('tab10');query_color={q:palette(i%10) for i,q in enumerate(cfg['query_ids'])}
    for (qid,arrival),xyz in curves.items():
        for ax in axes:ax.plot(xyz[:,0],xyz[:,1],c=query_color[qid],lw=1.,ls='-' if arrival=='object_approach' else '--',label=qid if arrival=='object_approach' else None)
    axes[0].set(title='Complete routes from original capture start',xlabel='world x [m]',ylabel='world y [m]');axes[0].axis('equal')
    outdoor_ids={r['source_frame_id'] for r in profile['profiles']['outdoor']['frames']}
    outdoor_body=bodypos[[i for i,r in enumerate(frames) if r['source_frame_id'] in outdoor_ids],:2]
    crop_lo=outdoor_body.min(0)-4;crop_hi=outdoor_body.max(0)+4
    axes[1].set(xlim=(crop_lo[0],crop_hi[0]),ylim=(crop_lo[1],crop_hi[1]),title='Observed outdoor area; display cutaway z<1.8m',xlabel='world x [m]',ylabel='world y [m]');axes[1].set_aspect('equal');axes[1].legend(fontsize=8,loc='best')
    for ax in axes:ax.grid(alpha=.15)
    save(fig,'04_all_routes_full_scene_and_outdoor')
    for qid in cfg['query_ids']:
        query=queries[qid];qq=[r for r in rows if r['query_id']==qid];fig=plt.figure(figsize=(16,10));grid=fig.add_gridspec(2,3)
        ax=fig.add_subplot(grid[:,0]);ax.scatter(cloud[low,0],cloud[low,1],c=color[low],s=.6,alpha=.35,rasterized=True)
        az=fig.add_subplot(grid[0,1],projection='3d');im=fig.add_subplot(grid[0,2]);im.axis('off');height=fig.add_subplot(grid[1,1]);clear=fig.add_subplot(grid[1,2])
        selected=next((tasks[(qid,p)] for p in ['object_approach','observed_viewpoint'] if (qid,p) in curves),None)
        target=next((r for r in query['candidates'] if selected is not None and r['object_id']==selected['object_id']),query['candidates'][0])
        center=np.asarray(selected['goal']) if selected is not None else np.asarray(target['center']);lower=center-[4,4,1.];upper=center+[4,4,2.8]
        cc=np.all(cloud>=lower,axis=1)&np.all(cloud<=upper,axis=1);az.scatter(*cloud[cc].T,c=color[cc],s=1.1,alpha=.3,rasterized=True)
        oo=np.all(occ['means']>=lower,axis=1)&np.all(occ['means']<=upper,axis=1);ff=np.all(free['means']>=lower,axis=1)&np.all(free['means']<=upper,axis=1)
        wire(az,occ['means'][oo],occ['covariances'][oo],color='#a46a2c',sigma=2,maximum=350,alpha=.17)
        wire(az,free['means'][ff],free['covariances'][ff],color='#1f83bd',sigma=3,maximum=100,alpha=.08)
        with np.load(target['geometry']) as z:wire(az,z['means'],z['covariances'],color='#b52e4b',sigma=2,maximum=80,alpha=.7)
        if target['observations']:im.imshow(public(target['observations'][0]['rgb']));im.set_title(f"Actual target context, rank {target['rank']} / ID {target['object_id']}",fontsize=10)
        for arrival,col in [('observed_viewpoint','#386abb'),('object_approach','#c3285b')]:
            xyz=curves.get((qid,arrival));row=next(r for r in qq if r['arrival_policy']==arrival)
            if xyz is None:continue
            label=arrival+f" ({row['path_length_m']:.1f}m)";ax.plot(xyz[:,0],xyz[:,1],c=col,lw=1.5,label=label);ax.scatter(*xyz[0,:2],c='black',s=15);ax.scatter(*xyz[-1,:2],c=col,s=20)
            clip=np.all(xyz>=lower,axis=1)&np.all(xyz<=upper,axis=1);display=xyz.copy();display[~clip]=np.nan;az.plot(*display.T,c=col,lw=2)
            # True metric sphere, not a pixel-sized marker posing as a body.
            u=np.linspace(0,2*np.pi,19);v0=np.linspace(0,np.pi,10);xx=.13*np.outer(np.cos(u),np.sin(v0));yy=.13*np.outer(np.sin(u),np.sin(v0));zz=.13*np.outer(np.ones_like(u),np.cos(v0))
            az.plot_wireframe(xx+xyz[-1,0],yy+xyz[-1,1],zz+xyz[-1,2],color=col,lw=.5)
            arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))];ii=np.unique(np.linspace(0,len(xyz)-1,min(241,len(xyz))).astype(int));gap=sampled_clearance(near,xyz[ii])
            height.plot(arc,xyz[:,2],c=col,label=arrival);clear.plot(arc[ii],gap,c=col,label=arrival)
        ax.axis('equal');ax.set(xlabel='world x [m]',ylabel='world y [m]',title='Full route, never outdoor-only restart');ax.legend(fontsize=8);ax.grid(alpha=.2)
        axes3(az,lower,upper,elev=36,azim=-58);az.set_title('Goal zoom: raw surface, occupied/free, target support',fontsize=10)
        height.set(xlabel='path arc length [m]',ylabel='body center z [m]',title='Optimized 3D height, not gait verification');height.legend(fontsize=7);height.grid(alpha=.2)
        clear.axhline(0,c='black',lw=.6);clear.set(xlabel='path arc length [m]',ylabel='sampled model gap [m]',title='Sampled clearance (clipped .5m), not certificate');clear.grid(alpha=.2)
        fig.suptitle(qid+' — '+query['text']+'\n'+REVIEWS[qid],fontsize=12);save(fig,'goal_'+qid+'_route')
        fig,axes=plt.subplots(2,3,figsize=(15,7));xy=curves.get((qid,'object_approach'),curves.get((qid,'observed_viewpoint')))
        if xy is None:
            for ax in axes.ravel():ax.axis('off')
            axes[0,0].text(.02,.9,'NO ACCEPTED ROUTE\nAll failure attempts retained.',va='top')
        else:
            for ax,fraction in zip(axes.ravel(),np.linspace(0,1,6)):
                index=int(fraction*(len(xy)-1));point=xy[index];distance,ids=photo_tree.query(point,k=min(30,len(bodypos)));tangent=xy[min(index+10,len(xy)-1)]-xy[max(0,index-10)];tangent/=max(np.linalg.norm(tangent),1e-12)
                cost=[]
                for dd,i in zip(np.atleast_1d(distance),np.atleast_1d(ids)):
                    forward=np.asarray(frames[int(i)]['world_from_camera'])[:3,2];cost.append(dd+.5*(1-float(forward@tangent)))
                j=int(np.atleast_1d(ids)[np.argmin(cost)]);r=frames[j];ax.imshow(public(r['rgb']));ax.set_title(f"{fraction*100:.0f}% route | RGB f{r['source_frame_id']} | offset {np.linalg.norm(bodypos[j]-point):.2f}m",fontsize=9);ax.axis('off')
        fig.suptitle(qid+': recorded nearby RGB context — NOT simulated or actual robot execution',fontsize=12);save(fig,'goal_'+qid+'_recorded_context')
    fig,axes=plt.subplots(3,1,figsize=(14,11));names=[r['query_id']+' / '+('view' if r['arrival_policy']=='observed_viewpoint' else 'approach') for r in rows]
    for ax,key,title in zip(axes,['path_length_m','all_attempts_s','sampled_clearance_min_m'],['Accepted path length [m]; failed=N/A','All attempts runtime [s], including timeout / rejection','Sampled minimum model clearance [m]; not physical safety']):
        vals=[r.get(key,np.nan) if r['status']=='certified_estimated_map' or key=='all_attempts_s' else np.nan for r in rows];ax.bar(np.arange(len(rows)),vals,color=[query_color[r['query_id']] for r in rows]);ax.set_title(title);ax.set_xticks(np.arange(len(rows)));ax.set_xticklabels(names,rotation=55,ha='right',fontsize=7);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();save(fig,'05_metrics_all_tasks')
    # Include already privacy-redacted RGB/GMM retrieval sheets, including all
    # ambiguous cases, rather than curate only the successful-looking objects.
    preview=json.loads((root/'retrieval_preview/manifest.json').read_text())
    for panel in preview['panels']:
        src=root/'retrieval_preview'/panel['image'];name='retrieval_'+panel['query_id']+'.png';shutil.copy2(src,out/name);images.append(name)
        fig=plt.figure(figsize=(15,7));ax=fig.add_subplot(111);ax.imshow(plt.imread(src));ax.axis('off');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    pdf.close()
    interactive_scene(out,cloud,color,occ,free,curves,rows,domain,float(s['body_floor_height_m']))
    atomic_json(out/'publication_manifest.json',dict(source_sha256=source,images=images,rgb_redaction=public.receipts,
        preview_source_sha256=preview['source_sha256'],raw_root=str(root),verified_curves=len(audits),physical_robot_control=False,
        visualization='Actual RGB, observed sensor surface, native Gaussian wireframes and accepted computed curves. No AI-generated scenes; displayed Gaussian subset != planning map density.'))
    lines=['# 分层坡面与室外多目标完整导航','', '[PDF](outdoor_navigation.pdf) · [交互式3D](interactive_scene.html) · [图库](index.html) · [完整指标](metrics.json) · [逐任务CSV](task_metrics.csv)','',
        f"门口可见性审计：{visibility['return_only_without_outgoing_free_contradiction']}格只在返程匹配表面且去程没有自由深度矛盾；另{visibility['return_surface_with_outgoing_point_depth_conflict']}格存在去程点深度冲突。名义平地近场盲区中位数{visibility['median_ideal_flat_ground_blind_limit_m']:.2f}m。不能把约40cm的所有分层都断言为重影，也不能把未看见当作free。",'',
        f"新增{len(domain.ramp_models)}个实测分层坡面通行包络，保留台阶实际occupied/free几何、旧支撑和原382组件可撤回overlay，不增加因不可见而删的Gaussian。坡面是本体支持近似，不是把真实楼梯改成平面。",'',
        f"室外{len(good)}/{len(outdoor)}模型内几何通过；其中rank1到达{totals['outdoor_rank1_geometric_success']}/{len(outdoor)}，{totals['outdoor_fallback_arrivals']}项回退到后续候选。{totals['outdoor_queries']}个文本查询，到达{totals['outdoor_distinct_arrived_object_ids']}个不同object ID（不等于物理实例真值数，两个到达策略可能选到不同ID）。含室内控制共{totals['all_geometric_success']}/{len(rows)}。所有任务从原始采集frame0开始。",'',
        '| 目标 | 到达策略 | 几何状态 | rank/ID | 路长m | 全尝试s | 站位误差m |','|---|---|---|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['query_id']} | {r['arrival_policy']} | {r['status']} | {r['rank']}/{r['object_id']} | {r.get('path_length_m',float('nan')):.2f} | {r['all_attempts_s']:.2f} | {r.get('endpoint_error_m') if r.get('endpoint_error_m') is not None else 'N/A'} |")
    lines+=['','## 限制与阅读方式','',
        '- 0.13m球体不是实测整狗包络；无实机控制、语义GT或位姿GT，几何通过不等于语义任务成功。亭柱证据主要在亭顶、晾晒衣物身份未核实，均在图表明确保留。',
        '- 固定gate端点不变；语义任务采用相同站位提案规则，最终站位可能不同，不宣称严格同端点路长优势。相机RGB是沿轨迹附近的实录上下文，不是执行录像。',
        '- 轨迹的高差/净空/坡度是模型诊断；完整碰撞和支撑通过独立连续Bezier验收。没有足端接触、腿长或动力学可行性证书。',
        '- seed0为完整搜索/规划；seed1/2只重放随机官方走廊/优化阶段，所有失败保留，不用重放时延替代全流程。单次采集不提供虚假的scene bootstrap CI。',
        '- 首次全局搜索仍是分钟级；峰值RSS/VRAM是各worker，不是同步全系统峰值。静态图中的z截面和Gaussian抽样只为展示，规划仍用完整occupied/free地图。',
        '- 交互图可旋转/缩放，图例可切换原始表面、occupied/free椭球和坡面；下拉框选择具体查询。','',
        '参考：[Splat-Nav官方](https://chengine.github.io/splatnav/)、[ArtPlanner官方](https://github.com/leggedrobotics/art_planner)、[elevation_mapping_cupy](https://leggedrobotics.github.io/elevation_mapping_cupy/python/elevation_mapping.html)。仅借鉴地形/本体碰撞分离及场景—表征—轨迹展示，不冒充复现其全机器人系统或对比实验。','',
        '原始数据与失败记录：`'+str(root)+'`。公开报告不包含数据集、权重或完整/runs。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    (out/'index.html').write_text('<meta charset="utf-8"><title>Outdoor navigation atlas</title><style>body{max-width:1600px;margin:auto;font-family:sans-serif}img{max-width:100%}</style><h1>Layered ramps and outdoor navigation</h1><p><a href="interactive_scene.html">Interactive 3D map</a> | <a href="outdoor_navigation.pdf">PDF</a> | <a href="metrics.json">All metrics</a></p>'+''.join('<h2>'+html.escape(n)+'</h2><img loading="lazy" src="'+n+'">' for n in images))
    if sha256(__file__)!=source:raise RuntimeError('Report source changed during validation; preserve draft, do not publish')
    shutil.copytree(out,publish);print(json.dumps(totals,indent=2),flush=True)


def interactive_scene(output,cloud,color,occ,free,curves,rows,domain,height):
    import plotly.graph_objects as go
    fig=go.Figure();cut=cloud[:,2]<1.8;take=np.flatnonzero(cut)[::2]
    rgb=['rgb('+','.join(map(str,(c*255).astype(int)))+')' for c in color[take]]
    fig.add_trace(go.Scatter3d(x=cloud[take,0],y=cloud[take,1],z=cloud[take,2],mode='markers',marker=dict(size=1.2,color=rgb,opacity=.45),name='RGB-D surface cutaway z<1.8m',hoverinfo='skip'))
    take=np.arange(0,len(cloud),3);rgb=['rgb('+','.join(map(str,(c*255).astype(int)))+')' for c in color[take]]
    fig.add_trace(go.Scatter3d(x=cloud[take,0],y=cloud[take,1],z=cloud[take,2],mode='markers',marker=dict(size=1,color=rgb,opacity=.35),name='Full original sensor surface',visible='legendonly',hoverinfo='skip'))
    for name,data,sigma,cap,col in [('Occupied 2sigma',occ,2,1700,'#ae713b'),('Free 3sigma',free,3,450,'#2382b8')]:
        ids=np.unique(np.linspace(0,len(data['means'])-1,min(cap,len(data['means']))).astype(int));xyz=[];angle=np.linspace(0,2*np.pi,25)
        for i in ids:
            val,V=np.linalg.eigh(data['covariances'][i]);axes=V@np.diag(sigma*np.sqrt(val))
            for a,b in [(0,1),(0,2),(1,2)]:
                unit=np.zeros((3,len(angle)));unit[a]=np.cos(angle);unit[b]=np.sin(angle);line=(axes@unit).T+data['means'][i]
                xyz.extend(line.tolist());xyz.append([None,None,None])
        fig.add_trace(go.Scatter3d(x=[x[0] for x in xyz],y=[x[1] for x in xyz],z=[x[2] for x in xyz],mode='lines',line=dict(color=col,width=1),opacity=.2,
            name=name+f' (display {len(ids)}/{len(data["means"])})',visible=True if name.startswith('Occupied') else 'legendonly',hoverinfo='skip'))
    vertices=[];ii=[];jj=[];kk=[]
    for model in domain.ramp_models:
        x0,y0=model['xy_lower'];x1,y1=model['xy_upper'];a,b,c=model['plane'];n=len(vertices)
        vertices.extend([[x,y,a*x+b*y+c-height] for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]]);ii.extend([n,n]);jj.extend([n+1,n+2]);kk.extend([n+2,n+3])
    if vertices:
        v=np.asarray(vertices);fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=ii,j=jj,k=kk,color='#2ba66b',opacity=.35,name='Fitted ramp reference, NOT physical solids',hoverinfo='skip'))
    base=len(fig.data);trace_queries=[];palette=plt.get_cmap('tab10');unique=list(dict.fromkeys(r['query_id'] for r in rows));colors={q:matplotlib.colors.to_hex(palette(i%10)) for i,q in enumerate(unique)}
    for (qid,arrival),xyz in curves.items():
        take=np.unique(np.linspace(0,len(xyz)-1,min(1800,len(xyz))).astype(int));p=xyz[take]
        fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',line=dict(color=colors[qid],width=5,dash='solid' if arrival=='object_approach' else 'dash'),name=qid+' / '+arrival));trace_queries.append(qid)
        fig.add_trace(go.Scatter3d(x=[p[0,0],p[-1,0]],y=[p[0,1],p[-1,1]],z=[p[0,2],p[-1,2]],mode='markers',marker=dict(size=5,color=['#141414',colors[qid]]),name=qid+' start/goal markers (not scaled body)',showlegend=False));trace_queries.append(qid)
    buttons=[dict(label='All complete routes',method='update',args=[{'visible':[True,'legendonly',True,'legendonly']+([True] if vertices else [])+[True]*len(trace_queries)}])]
    for qid in unique:buttons.append(dict(label=qid,method='update',args=[{'visible':[True,'legendonly',True,'legendonly']+([True] if vertices else [])+[q==qid for q in trace_queries]}]))
    fig.update_layout(title='Actual RGB-D context + native occupied/free GMMap + accepted full trajectories (sphere r=.13m)',height=950,
        scene=dict(aspectmode='data',xaxis_title='world x [m]',yaxis_title='world y [m]',zaxis_title='world z up [m]',camera=dict(up=dict(x=0,y=0,z=1),eye=dict(x=1.3,y=-1.5,z=.85))),
        updatemenus=[dict(buttons=buttons,x=0,y=1.08)],legend=dict(itemsizing='constant'),margin=dict(l=0,r=0,b=0,t=100))
    fig.write_html(str(output/'interactive_scene.html'),include_plotlyjs=True,full_html=True)
