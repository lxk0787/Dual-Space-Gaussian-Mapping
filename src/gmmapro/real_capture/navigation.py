"""Offline ground planning in the actual native occupied/free capture maps.

Observed body poses initialize a ground route, not a GT map or collision
oracle. Official Splat collision/corridor machinery and the frozen native-free
QP equations then operate on the complete estimated Gaussian map. Continuous
acceptance uses the actual Bezier control hull, never sample-only validation.
"""
import heapq,json,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .io import atomic_json,sha256
from .odometry import camera_extrinsic
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision


def planning_geometry(native):
    """Adapt float32 PSD roundoff without deleting occupied obstacles.

    Raw native maps remain untouched. A tiny isotropic occupied inflation is
    Loewner-monotone, so it cannot clear an obstacle. Degenerate free proposals
    are omitted rather than enlarged. Material indefiniteness is an error.
    """
    free_mask=np.asarray(native['is_free'],bool);cov=np.asarray(native['covariances'],float)
    if not np.isfinite(cov).all() or not np.allclose(cov,cov.swapaxes(1,2),atol=1e-12,rtol=0):
        raise ValueError('Native covariance must be finite and symmetric')
    eig=np.linalg.eigvalsh(cov);scale=np.maximum(abs(eig).max(1),1e-12)
    if np.any(eig[:,0]<-4*np.finfo(np.float32).eps*scale):
        raise ValueError('Materially indefinite native covariance, not float32 PSD roundoff')
    occ=np.flatnonzero(~free_mask);keep_free=np.flatnonzero(free_mask&(eig[:,0]>0))
    occupied={k:np.asarray(native[k])[occ].copy() for k in ['means','covariances','component_ids']}
    free={k:np.asarray(native[k])[keep_free].copy() for k in ['means','covariances','component_ids']}
    bad=np.flatnonzero(eig[occ,0]<=0);jitter=1e-12-eig[occ[bad],0]
    occupied['covariances'][bad]+=jitter[:,None,None]*np.eye(3)
    receipt=dict(raw_map_modified=False,occupied_obstacles_deleted=0,
        occupied_psd_roundoff_inflations=[dict(component_id=int(native['component_ids'][occ[i]]),
            original_min_eigenvalue_m2=float(eig[occ[i],0]),isotropic_added_m2=float(j)) for i,j in zip(bad,jitter)],
        omitted_degenerate_free_component_ids=[int(i) for i in native['component_ids'][free_mask&(eig[:,0]<=0)]],
        policy='Conservative numerical interface only; occupied 2 sigma and robot radius unchanged')
    return occupied,free,receipt


def observed_viewpoint_indices(target,source_frame_ids):
    """Only saved object observations, never unverified contextual photos."""
    index={int(fid):i for i,fid in enumerate(source_frame_ids)};goals=[]
    for observation in target['observations']:
        fid=int(observation['source_frame_id'])
        if fid in index and index[fid] not in goals:goals.append(index[fid])
    return goals


class ObservedRoute:
    def __init__(self,points,times,collision,*,maximum_speed=3.):
        self.points=np.asarray(points,float);self.times=np.asarray(times,float);self.collision=collision
        if self.points.shape!=(len(self.times),3) or not np.isfinite(self.points).all():raise ValueError('finite observed body positions')
        self.tree=cKDTree(self.points);self.adjacency=[{} for _ in points];self.cache={};self.rejected_edges=[]
        for i in range(len(points)-1):
            dt=self.times[i+1]-self.times[i];d=np.linalg.norm(self.points[i+1]-self.points[i])
            if 0<dt<=1. and d<=maximum_speed*dt:self.add(i,i+1)
            else:self.rejected_edges.append(dict(a=i,b=i+1,time_gap_s=float(dt),distance_m=float(d),reason='tracking gap or physically implausible jump'))
        for i,j in sorted(self.tree.query_pairs(.35)):
            if abs(self.points[i,2]-self.points[j,2])<=.10:self.add(i,j)
        self.state_checks={}

    def add(self,i,j):
        w=float(np.linalg.norm(self.points[j]-self.points[i]));self.adjacency[i][j]=w;self.adjacency[j][i]=w

    def state(self,i):
        if i not in self.state_checks:self.state_checks[i]=bool(self.collision(np.r_[self.points[i],[0,0,0,1]]))
        return self.state_checks[i]

    def segment(self,a,b):return bool(self.collision(np.r_[a,[0,0,0,1]],np.r_[b,[0,0,0,1]]))

    def route(self,goal_index):
        # Exact capture-origin node; never project a blocked start elsewhere.
        if not self.state(0):raise ValueError('Capture-start body intersects estimated occupied support or cannot be certified')
        if not self.state(goal_index):raise ValueError('Observed approach pose is occupied/uncertified')
        costs={0:0.};parents={};queue=[(float(np.linalg.norm(self.points[0]-self.points[goal_index])),0.,0)]
        while queue:
            _,cost,i=heapq.heappop(queue)
            if cost>costs[i]+1e-10:continue
            if i==goal_index:
                ids=[i]
                while ids[-1]!=0:ids.append(parents[ids[-1]])
                return self.points[ids[::-1]].copy()
            for j,w in sorted(self.adjacency[i].items()):
                candidate=cost+w
                if candidate>=costs.get(j,float('inf')):continue
                key=tuple(sorted([i,j]))
                if key not in self.cache:self.cache[key]=self.segment(self.points[i],self.points[j])
                if not self.cache[key]:continue
                costs[j]=candidate;parents[j]=i
                heapq.heappush(queue,(candidate+float(np.linalg.norm(self.points[j]-self.points[goal_index])),candidate,j))
        raise ValueError('No collision-certified observed ground route from the capture start')


def make_planner(route,occupied,free,domain,atlas,device):
    import torch
    from gmmapro.navigation.ground_splat_free import UPSTREAM,support_constraints
    from gmmapro.navigation.splatnav_comparison import gsplat
    from gmmapro.navigation.sparse_free_spline import SparseFreeSplineEquations
    sys.path.insert(0,str(UPSTREAM));import splatplan.splatplan as upstream
    from splatplan.spline_utils import SplinePlanner
    t=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    class Initializer:
        def __init__(self,*a,**kw):pass
        def create_path(self,a,b):return route.astype(np.float32)
    gs=gsplat(occupied['means'],occupied['covariances']*4)
    for k,v in vars(gs).items():setattr(gs,k,v.to(device))
    old=upstream.GSplatVoxel
    try:
        upstream.GSplatVoxel=Initializer
        spline=SplinePlanner(spline_deg=6,device=torch.device(device))
        planner=upstream.SplatPlan(gs,dict(radius=.23,vmax=1.,amax=1.),dict(lower_bound=t(domain.lo),upper_bound=t(domain.hi),resolution=64),spline,torch.device(device))
    finally:upstream.GSplatVoxel=old
    native_set=planner.collision_set.compute_set_one_step;native_poly=planner.get_polytope_from_outputs
    state=dict(enabled=True,corridor_hits=0,collision_set_calls=0)
    def collision(segment):
        if state['enabled']:
            cell=atlas.containing_segment(*segment.detach().cpu().numpy())
            if cell is not None:state['corridor_hits']+=1;return dict(native_free_cell=cell,path=segment)
        state['collision_set_calls']+=1;return native_set(segment)
    def poly(data):
        if 'native_free_cell' in data:c=data['native_free_cell'];A,b=t(c.A),t(c.b)
        else:A,b=native_poly(data)
        Ag,bg=support_constraints(domain,*data['path'].detach().cpu().numpy())
        return torch.cat([A,t(Ag),t(np.vstack([np.eye(3),-np.eye(3)]))]),torch.cat([b,t(bg),t(np.r_[domain.hi-.23,-domain.lo-.23])])
    planner.collision_set.compute_set_one_step=collision;planner.get_polytope_from_outputs=poly
    config=json.loads((Path(__file__).resolve().parents[3]/'configs/navigation/free_clearance_v2.json').read_text())
    equations=SparseFreeSplineEquations(planner,atlas,state,free,domain,metric_weight=config['metric_weight'],
        conic=False,clearance_margin=config['clearance_target_m'],clearance_weight=config['clearance_weight'])
    return planner,equations,state,spline


def plan(task_map,*,device='cuda:0',arrival_policy='object_approach'):
    import torch
    from gmmapro.navigation.certified_free import CertifiedFreeAtlas
    from gmmapro.navigation.stair_domain import StairSupportDomain
    from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans
    if arrival_policy not in ['object_approach','observed_viewpoint']:raise ValueError('Unknown real-task arrival policy')
    task_map=Path(task_map);folder=task_map/('navigation' if arrival_policy=='object_approach' else 'navigation_observed_viewpoint');folder.mkdir(exist_ok=False)
    manifest=json.loads((task_map/'manifest.json').read_text());profile=json.loads(Path(manifest['profiles']).read_text())
    retrieval=json.loads((task_map/'retrieval/results.json').read_text())
    trajectory=np.load(Path(profile['trajectory'])/'trajectory.npz');ext=camera_extrinsic(profile['source'])
    # Coarsen route observations deterministically to .2s, not geometry.
    take=[0]
    for i,t in enumerate(trajectory['timestamps_s'][1:],1):
        if t-trajectory['timestamps_s'][take[-1]]>=.2:take.append(i)
    if arrival_policy=='observed_viewpoint':
        observed={int(o['source_frame_id']) for q in retrieval['queries'] for target in q['candidates'] for o in target['observations']}
        take=sorted(set(take)|set(np.flatnonzero(np.isin(trajectory['frame_ids'],sorted(observed))).tolist()))
    body_poses=trajectory['world_from_camera'][take]@np.linalg.inv(ext);points=body_poses[:,:3,3];times=trajectory['timestamps_s'][take]
    np.savez_compressed(folder/'observed_body_route.npz',xyz=points,timestamps_s=times)
    native=np.load(task_map/'native_geometry.npz');occupied,free,adapter=planning_geometry(native)
    atomic_json(folder/'geometry_adapter.json',adapter)
    body=EllipsoidBody((.23,.23,.23));collision=SE3Collision(body,occupied['means'],occupied['covariances']*4,max_depth=12)
    roadmap=ObservedRoute(points,times,collision)
    lo=np.minimum(points.min(0),occupied['means'].min(0))-2.;hi=np.maximum(points.max(0),occupied['means'].max(0))+2.
    # Observed route is a nominal support tube, not a measured traversability
    # surface or a guarantee of foot contact/gait feasibility.
    regions=[dict(lower=p- [.7,.7,.12],upper=p+[.7,.7,.12]) for p in points[::2]]
    domain=StairSupportDomain(body,lo,hi,regions)
    outcomes=[];atlas=None;build_started=time.perf_counter()
    for query in retrieval['queries']:
        record=dict(query_id=query['query_id'],text=query['text'],offline_only=True,ground_truth=False,
            exact_capture_start_available=int(trajectory['frame_ids'][0])==0,start_source_frame_id=int(trajectory['frame_ids'][0]),
            start_observation_offset_s=float(times[0]),arrival_policy=arrival_policy,status='failed',attempts=[])
        for target in query['candidates']:
            geometry=np.load(target['geometry']);m=geometry['means']
            # An ambiguous Gaussian may support several objects; its center
            # is NOT an object goal. Use the frozen object's measured spatial
            # centroid even if its sparse native support has become incomplete.
            center=np.asarray(target['center'],float);distance=np.linalg.norm(points-center,axis=1)
            support_distance=cKDTree(m).query(points)[0] if len(m) else np.full(len(points),np.nan)
            # Stop near (not inside) object support. No invented endpoint in
            # unobserved courtyard or center of a door/bench obstacle.
            candidate=np.flatnonzero((distance>=.5)&(distance<=2.5))
            candidate=candidate[np.argsort(distance[candidate],kind='stable')]
            # Spread alternatives along the observed route, no cherry-picked
            # start displacement. All failed attempts remain in results.
            selected=[]
            for i in candidate:
                if all(np.linalg.norm(points[i]-points[j])>=.5 for j in selected):selected.append(int(i))
                if len(selected)>=4:break
            if arrival_policy=='observed_viewpoint':selected=observed_viewpoint_indices(target,trajectory['frame_ids'][take])
            for goal in selected:
                tick=time.perf_counter();attempt=dict(object_id=target['object_id'],rank=target['rank'],approach_index=goal,goal=points[goal].tolist(),
                    object_center_distance_m=float(distance[goal]),
                    object_support_distance_m=float(support_distance[goal]) if np.isfinite(support_distance[goal]) else None,status='failed')
                try:
                    seed=roadmap.route(goal)
                    if len(seed)==1:
                        attempt.update(status='already_at_observed_viewpoint',path_length_m=0.,endpoint_error_m=0.,
                            explanation='Capture start already equals a saved candidate observation; no nontrivial path was optimized')
                        record.update(status='already_at_observed_viewpoint',object_id=target['object_id'],goal=points[goal].tolist())
                        attempt['elapsed_s']=time.perf_counter()-tick;record['attempts'].append(attempt);break
                    # Collision-certified greedy reduction with a 1m cap to
                    # keep every segment inside observed ground support.
                    reduced=[seed[0]];i=0
                    while i<len(seed)-1:
                        j=i+1
                        while j+1<len(seed) and np.linalg.norm(seed[j+1]-seed[i])<1. and roadmap.segment(seed[i],seed[j+1]):j+=1
                        reduced.append(seed[j]);i=j
                    seed=np.array(reduced);poses=np.c_[seed,np.tile([0,0,0,1],(len(seed),1))]
                    poses,_=domain.split_support_route(poses);seed=poses[:,:3]
                    if atlas is None:atlas=CertifiedFreeAtlas(occupied['means'],occupied['covariances']*4,free['means'],free['covariances'],lo,hi,
                        component_ids=free['component_ids'],radius=.23,max_cells=2048,proposal_sigma=3.)
                    planner,equations,state,spline=make_planner(seed,occupied,free,domain,atlas,device)
                    successes=False
                    for enabled in [True,False]:
                        state['enabled']=enabled
                        try:
                            with equations.routing_context():official=planner.generate_path(torch.as_tensor(seed[0],dtype=torch.float32,device=device),torch.as_tensor(seed[-1],dtype=torch.float32,device=device))
                            cp=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2)
                            certificate=certify_spans(spans,collision,domain=domain,max_depth=12)
                            attempt.setdefault('solver_attempts',[]).append(dict(free_enabled=enabled,certificate=certificate,equations=equations.last))
                            if not certificate['valid']:continue
                            path=evaluate_spans(spans,41)[:,:3]
                            np.savez_compressed(folder/(query['query_id']+'-path.npz'),xyz=path,bezier_spans=spans,seed=seed)
                            attempt.update(status='certified_estimated_map',free_enabled=enabled,path_length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
                                endpoint_error_m=float(np.linalg.norm(path[-1]-points[goal])),
                                polytopes=official['num_polytopes'],official_times={k:float(v) for k,v in official.items() if k.startswith('times_')},
                                native_free_cells=atlas.statistics(),free_corridor_hits=state['corridor_hits'],
                                collision_set_calls=state['collision_set_calls']);successes=True;break
                        except Exception as exc:attempt.setdefault('solver_attempts',[]).append(dict(free_enabled=enabled,error=type(exc).__name__+': '+str(exc)))
                    if not successes:raise ValueError('No continuously certified official/free-QP trajectory')
                    record.update(status='certified_estimated_map',object_id=target['object_id'],goal=points[goal].tolist(),path=str(folder/(query['query_id']+'-path.npz')))
                except Exception as exc:attempt['error']=type(exc).__name__+': '+str(exc)
                attempt['elapsed_s']=time.perf_counter()-tick;record['attempts'].append(attempt)
                if record['status']!='failed':break
            if record['status']!='failed':break
        if not record['attempts']:record['failure_reason']=('No candidate has an observed approach pose 0.5--2.5m from its center' if arrival_policy=='object_approach'
            else 'No saved object observation has a retained source pose; projection-only context is not a navigation goal')
        outcomes.append(record);atomic_json(folder/'progress.json',dict(tasks=outcomes))
    result=dict(schema='go2w_offline_ground_navigation_v1',arrival_policy=arrival_policy,tasks=outcomes,elapsed_s=time.perf_counter()-build_started,
        rejected_observation_edges=roadmap.rejected_edges,occupied_gaussians=len(occupied['means']),free_gaussians=len(free['means']),
        robot_radius_m=.23,occupied_sigma=2.,free_proposal_sigma=3.,raw_map_sha256=sha256(task_map/'native_geometry.npz'),
        initializer='estimated observed body-trajectory graph; complete official collision/corridor + frozen free clearance QP core',
        ground_domain='nominal observed support tube +/-0.12m vertically; not foot-contact dynamics',
        physical_collision_safety_proven=False,robot_control_executed=False,gt_success_rate_available=False)
    atomic_json(folder/'results.json',result);return result
