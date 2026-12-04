"""Full best sparse free-ellipsoid SOCP, on globally observed ground support.

The historical robot radius is .19m; explicit body-size ablations are recorded.
Native free contributes its complete conic
domain, exact anisotropic integral and clearance shaping. All original hard
occupied/endpoint/ground constraints remain; no free component erases obstacles.
"""
import json,sys,time,traceback,resource,subprocess
from pathlib import Path
import numpy as np
from .io import atomic_json,sha256
from .odometry import camera_extrinsic
from .navigation import planning_geometry
from .ground_surface import IndexedCollision,SphereIndexedCollision,SurfaceDomain,SurfaceRoadmap
from gmmapro.navigation.se3_body import EllipsoidBody


def make_planner(occupied,free,domain,roadmap,device,*,use_free=True):
    import torch
    from gmmapro.navigation.ground_splat_free import UPSTREAM,support_constraints
    from gmmapro.navigation.splatnav_comparison import gsplat
    from gmmapro.navigation.free_conic_splat import ConicFreeAtlas
    from gmmapro.navigation.sparse_free_spline import SparseFreeSplineEquations
    sys.path.insert(0,str(UPSTREAM));import splatplan.splatplan as upstream
    if Path(upstream.__file__).resolve().parents[1]!=UPSTREAM.resolve():raise ValueError('A different cached Splat-Plan upstream was imported')
    from splatplan.spline_utils import SplinePlanner
    # Fine stair overlap planes at world y~-70m must not be rounded to
    # disjoint float32 halfspaces. Keep the complete official corridor/spline
    # interface in double precision for this explicit support condition.
    dtype=torch.float64 if hasattr(domain,'step_pairs') else torch.float32
    radius=domain.body.reach;t=lambda v:torch.as_tensor(v,dtype=dtype,device=device)
    atlas=ConicFreeAtlas(occupied['means'],occupied['covariances']*4,free['means'],free['covariances'],
        free['component_ids'],domain.lo,domain.hi,radius=radius,max_cells=2048 if use_free else 0)
    if use_free:roadmap.bind_free_atlas(atlas,free)
    class Initializer:
        def __init__(self,*a,**kw):pass
        def create_path(self,a,b):
            roadmap.last_seed=roadmap.route(a.detach().cpu().numpy(),b.detach().cpu().numpy())
            return roadmap.last_seed.astype(np.float64 if dtype==torch.float64 else np.float32)
    gs=gsplat(occupied['means'],occupied['covariances']*4)
    for k,v in vars(gs).items():setattr(gs,k,v.to(device=device,dtype=dtype))
    previous=upstream.GSplatVoxel
    try:
        upstream.GSplatVoxel=Initializer;spline=SplinePlanner(spline_deg=6,device=torch.device(device))
        planner=upstream.SplatPlan(gs,dict(radius=radius,vmax=1.,amax=1.),
            dict(lower_bound=t(domain.lo),upper_bound=t(domain.hi),resolution=64),spline,torch.device(device))
    finally:upstream.GSplatVoxel=previous
    planner.coordinate_dtype=dtype
    original_set=planner.collision_set.compute_set_one_step;original_poly=planner.get_polytope_from_outputs
    state=dict(enabled=use_free,corridor_hits=0,collision_set_calls=0)
    def collision(segment):
        if state['enabled']:
            cell=atlas.containing_segment(*segment.detach().cpu().numpy())
            if cell is not None:state['corridor_hits']+=1;return dict(native_free_cell=cell,path=segment)
        state['collision_set_calls']+=1;return original_set(segment)
    def poly(data):
        if 'native_free_cell' in data:cell=data['native_free_cell'];A,b=t(cell.A),t(cell.b)
        else:A,b=original_poly(data)
        Ag,bg=support_constraints(domain,*data['path'].detach().cpu().numpy())
        if hasattr(domain,'step_pairs') and dtype==torch.float32:
            from .measured_stairs import inward_float32_planes
            Ag,bg=inward_float32_planes(Ag,bg,domain.lo,domain.hi)
        return torch.cat([A,t(Ag),t(np.vstack([np.eye(3),-np.eye(3)]))]),torch.cat([b,t(bg),t(np.r_[domain.hi-radius,-domain.lo-radius])])
    planner.collision_set.compute_set_one_step=collision;planner.get_polytope_from_outputs=poly
    # Same single-corridor compatibility adapter as the frozen best pipeline.
    original_optimize=spline.optimize_b_spline
    spline.optimize_b_spline=lambda polys,a,b:original_optimize(polys*2 if len(polys)==1 else polys,a,b)
    equations=SparseFreeSplineEquations(planner,atlas,state,free,domain,metric_weight=.001,
        conic=True,clearance_margin=.1*radius,clearance_weight=100.)
    return planner,equations,state,spline,atlas


def sphere_body(radius_m):
    radius_m=float(radius_m)
    if not np.isfinite(radius_m) or radius_m<=0:raise ValueError('Finite positive robot radius required')
    return EllipsoidBody([radius_m]*3)


def run(task_map,support,*,device='cuda:0',use_free=True,output=None,geometry_path=None,initializer='coarse',goal_policy='nearest',radius_m=.19,ground_mode='observed_cells',seed=0,query_ids=None):
    import torch
    torch.manual_seed(seed);np.random.seed(seed)
    from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans
    if device.startswith('cuda'):
        # Peak counters require an initialized CUDA context, unlike device parsing.
        torch.cuda.set_device(torch.device(device))
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    if initializer not in ['coarse','adaptive']:raise ValueError('Unknown global-ground initializer')
    if ground_mode not in ['observed_cells','measured_steps','measured_ramps']:raise ValueError('Unknown ground support mode')
    if ground_mode in ['measured_steps','measured_ramps'] and initializer!='coarse':raise ValueError('Measured terrain roadmap is an explicit initializer; do not mix adaptive search')
    if goal_policy not in ['nearest','view_standoff','support_standoff']:raise ValueError('Unknown approach policy')
    task_map,support=Path(task_map),Path(support)
    body=sphere_body(radius_m);radius_m=float(radius_m)
    tag='r019' if radius_m==.19 else ('r'+format(radius_m,'.6g').replace('.','p'))
    folder=Path(output) if output is not None else task_map/(('navigation_full_socp_' if use_free else 'navigation_splat_')+tag)
    folder.mkdir(parents=True,exist_ok=False)
    package=Path(__file__).resolve().parents[1]
    tracked=[package/'real_capture'/name for name in ['refined_navigation.py','ground_surface.py','navigation.py','odometry.py']]
    if initializer=='adaptive':tracked.append(package/'real_capture/adaptive_ground.py')
    if ground_mode in ['measured_steps','measured_ramps']:tracked.append(package/'real_capture/measured_stairs.py')
    if ground_mode=='measured_ramps':tracked.append(package/'real_capture/measured_ramps.py')
    if goal_policy in ['view_standoff','support_standoff']:tracked.append(package/'real_capture/navigation_goals.py')
    tracked +=[package/'navigation'/name for name in ['free_conic_splat.py','sparse_free_spline.py','free_metric_qp.py','se3_body.py',
        'pose_spline_contract.py','stair_domain.py','ground_splat_free.py','certified_free.py','ellipsoid_constraints.py','ellipsoid_planner.py']]
    source_hashes={str(p):sha256(p) for p in tracked}
    revision=subprocess.check_output(['git','-C',str(package.parents[1]),'rev-parse','HEAD'],text=True).strip()
    manifest=json.loads((task_map/'manifest.json').read_text());profile=json.loads(Path(manifest['profiles']).read_text())
    z=np.load(Path(profile['trajectory'])/'trajectory.npz');E=camera_extrinsic(profile['source']);start=(z['world_from_camera'][0]@np.linalg.inv(E))[:3,3]
    geometry_file=Path(geometry_path) if geometry_path is not None else task_map/'native_geometry.npz'
    with np.load(geometry_file) as native:occupied,free,adapter=planning_geometry(native)
    s=np.load(support/'ground_support.npz')
    lo=np.minimum(s['centers'].min(0),occupied['means'].min(0))-2;hi=np.maximum(s['centers'].max(0),occupied['means'].max(0))+2
    if ground_mode=='measured_ramps':
        from .measured_stairs import transition_roi
        from .measured_ramps import MeasuredRampDomain,MeasuredRampRoadmap,doorway_ramp_roi
        domain=MeasuredRampDomain(body,lo,hi,s['centers'],float(s['spacing']),view_counts=s['view_counts'],roi=transition_roi(profile),ramp_roi=doorway_ramp_roi(profile))
    elif ground_mode=='measured_steps':
        from .measured_stairs import MeasuredStepDomain,MeasuredStepRoadmap,transition_roi
        domain=MeasuredStepDomain(body,lo,hi,s['centers'],float(s['spacing']),view_counts=s['view_counts'],roi=transition_roi(profile))
    else:domain=SurfaceDomain(body,lo,hi,s['centers'],float(s['spacing']))
    collision=IndexedCollision(body,occupied['means'],occupied['covariances']*4)
    search_collision=SphereIndexedCollision(body,occupied['means'],occupied['covariances']*4)
    if ground_mode=='measured_ramps':roadmap=MeasuredRampRoadmap(domain,search_collision)
    elif ground_mode=='measured_steps':roadmap=MeasuredStepRoadmap(domain,search_collision)
    elif initializer=='adaptive':
        from .adaptive_ground import AdaptiveSurfaceRoadmap
        roadmap=AdaptiveSurfaceRoadmap(domain,search_collision,sample_support_height=True,free_means=free['means'])
    else:roadmap=SurfaceRoadmap(domain,search_collision,sample_support_height=True)
    tick=time.perf_counter()
    planner,equations,state,spline,atlas=make_planner(occupied,free,domain,roadmap,device,use_free=use_free)
    planner.save_polytope=lambda *args,**kwargs:None  # No upstream debug file in the repository root.
    setup=time.perf_counter()-tick;results=[];queries=json.loads((task_map/'retrieval/results.json').read_text())['queries']
    if query_ids is not None:
        query_ids=list(query_ids)
        if len(set(query_ids))!=len(query_ids) or set(query_ids)-{q['query_id'] for q in queries}:raise ValueError('Unknown or duplicate navigation query ID')
        queries=[q for q in queries if q['query_id'] in query_ids]
    for query in queries:
        for arrival in ['observed_viewpoint','object_approach']:
            result=dict(query_id=query['query_id'],arrival_policy=arrival,status='failed',start=start.tolist(),attempts=[])
            for target in query['candidates']:
                center=np.asarray(target['center']);goals=[];goal_support_distance={}
                if arrival=='observed_viewpoint':
                    fid={int(f):i for i,f in enumerate(z['frame_ids'])}
                    for view in target['observations']:
                        if view['source_frame_id'] in fid:
                            pose=z['world_from_camera'][fid[view['source_frame_id']]]@np.linalg.inv(E);goals.append(pose[:3,3])
                else:
                    if goal_policy in ['view_standoff','support_standoff']:
                        from .navigation_goals import approach_goals,support_approach_goals
                        lookup={int(f):i for i,f in enumerate(z['frame_ids'])}
                        observers=[(z['world_from_camera'][lookup[v['source_frame_id']]]@np.linalg.inv(E))[:3,3]
                            for v in target['observations'] if v['source_frame_id'] in lookup]
                        if goal_policy=='support_standoff':
                            with np.load(target['geometry']) as shape:
                                goals,goal_record=support_approach_goals(roadmap,center,observers,shape['means'],shape['covariances'])
                            goal_support_distance={tuple(g):float(d) for g,d in zip(goals,goal_record['selected_support_distance_m'])}
                            goal_record.update(target_shape_sha256=sha256(target['geometry']))
                        else:goals,goal_record=approach_goals(roadmap,center,observers)
                        result.setdefault('goal_search',[]).append(dict(goal_record,object_id=target['object_id']))
                    else:
                        distance=np.linalg.norm(roadmap.points-center,axis=1);ids=np.flatnonzero((distance>=.5)&(distance<=2.5))
                        ids=ids[np.argsort(distance[ids],kind='stable')];rejected=0
                        for i in ids:
                            p=roadmap.points[i]
                            if not roadmap.state(p):rejected+=1;continue
                            if all(np.linalg.norm(p-g)>=.5 for g in goals):goals.append(p)
                            if len(goals)>=4:break
                        result.setdefault('goal_search',[]).append(dict(object_id=target['object_id'],candidate_cells=len(ids),blocked_states_rejected=rejected))
                for goal in goals:
                    t=time.perf_counter();attempt=dict(object_id=target['object_id'],rank=target['rank'],goal=np.asarray(goal).tolist(),
                        center_distance_m=float(np.linalg.norm(goal-center)),status='failed')
                    if tuple(goal) in goal_support_distance:attempt['target_support_distance_m']=goal_support_distance[tuple(goal)]
                    try:
                        before=dict(state)
                        with equations.routing_context():output=planner.generate_path(torch.as_tensor(start,dtype=planner.coordinate_dtype,device=device),torch.as_tensor(goal,dtype=planner.coordinate_dtype,device=device))
                        controls=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([controls,np.zeros_like(controls)],axis=2)
                        certificate=certify_spans(spans,collision,domain=domain,max_depth=14)
                        attempt.update(certificate=certificate,equations=equations.last,search=dict(roadmap.last),polytopes=output['num_polytopes'],
                            free_corridor_hits=state['corridor_hits']-before['corridor_hits'],collision_set_calls=state['collision_set_calls']-before['collision_set_calls'],
                            official_times={k:float(v) for k,v in output.items() if k.startswith('times_')})
                        if not certificate['valid']:raise ValueError('Saved actual curve failed continuous occupied/ground certificate')
                        path=evaluate_spans(spans,81)[:,:3];name=query['query_id']+'-'+arrival
                        np.savez_compressed(folder/(name+'.npz'),xyz=path,bezier_spans=spans)
                        if ground_mode=='measured_ramps':
                            seed_file=folder/(name+'-initializer.npz');np.savez_compressed(seed_file,xyz=roadmap.last_seed)
                            attempt.update(initializer_seed=str(seed_file),initializer_seed_sha256=sha256(seed_file))
                        attempt.update(status='certified_estimated_map',path_length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
                            endpoint_error_m=float(np.linalg.norm(path[-1]-goal)),
                            final_object_center_distance_m=float(np.linalg.norm(path[-1]-center)))
                        result.update(status='certified_estimated_map',object_id=target['object_id'],goal=goal.tolist(),path=str(folder/(name+'.npz')))
                    except (ValueError,TimeoutError,RuntimeError) as exc:
                        if 'CUDA' in str(exc):raise
                        attempt.update(error=type(exc).__name__+': '+str(exc),search=dict(roadmap.last),equations=dict(equations.last))
                    except Exception:
                        (folder/'software_failure.txt').write_text(traceback.format_exc());raise
                    attempt['elapsed_s']=time.perf_counter()-t;result['attempts'].append(attempt)
                    atomic_json(folder/'progress.json',dict(completed=results,current=result))
                    if result['status']!='failed':break
                if result['status']!='failed':break
            if not result['attempts']:result['failure_reason']='No eligible observed-viewpoint/ground-support goal'
            results.append(result);atomic_json(folder/'progress.json',dict(completed=results))
    output=dict(schema='go2w_refined_global_so_cp_navigation_v1',radius_m=radius_m,occupied_sigma=2.,free_proposal_sigma=3.,
        robot_model='sphere approximation; lateral half-width alone does not validate full-body containment',
        clearance_target_m=.1*radius_m,body_model_ablation=radius_m!=.19,
        optimizer='SparseFreeSplineEquations with complete ConicFreeAtlas SOC domains, exact native metric and clearance hinge' if use_free else 'official Splat corridor + sparse equivalent QP',
        geometric_initializer='global measured multi-view multi-level floor cells, not recorded-route edges',
        setup_s=setup,atlas=atlas.statistics(),numerical_geometry_adapter=adapter,tasks=results,
        peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        peak_torch_allocated_bytes=int(torch.cuda.max_memory_allocated(torch.device(device))) if device.startswith('cuda') else 0,
        geometry_components=dict(occupied=len(occupied['means']),free=len(free['means'])),
        support_cells=len(domain.centers),convex_support_certificates=domain.merged_regions,
        ground_search_nodes=len(roadmap.points),ground_height_offsets_m=roadmap.height_offsets.tolist(),
        stance_model_note='Samples inside the ORIGINAL measured support volume; no support enlargement. Nominal body-height band, not verified quadruped leg/contact dynamics.',
        support_path=str(support),support_manifest_sha256=sha256(support/'manifest.json'),
        map_sha256=sha256(geometry_file),geometry_file=str(geometry_file),support_sha256=sha256(support/'ground_support.npz'),
        initializer=initializer,goal_policy=goal_policy,adaptation=getattr(roadmap,'adaptation',[]),
        ground_mode=ground_mode,step_support=getattr(domain,'manifest',None),seed=int(seed),coordinate_dtype=str(planner.coordinate_dtype),selected_query_ids=[q['query_id'] for q in queries],
        integration_revision=revision,source_hashes_at_start=source_hashes,
        physical_robot_control=False,ground_truth_available=False)
    if ground_mode in ['measured_steps','measured_ramps']:output['stance_model_note']=domain.manifest['scope']
    if any(sha256(path)!=value for path,value in source_hashes.items()):raise RuntimeError('Planning source changed during the frozen mission suite; preserve partial output, do not mix versions')
    atomic_json(folder/'results.json',output);return output
