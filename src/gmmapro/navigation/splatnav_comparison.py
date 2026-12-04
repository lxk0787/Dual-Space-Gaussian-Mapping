"""Pinned Splat-Nav planning baselines on one GMMap obstacle snapshot.

SFC and NeRF-Nav execute upstream classes. NeRF-Nav's density input is
explicitly replaced by the shared GMM support field, not claimed as NeRF.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import numpy as np
from .ompl_common import AXES
from .paper_task_contract import SplatSeedContract
from .certified_free import CertifiedFreeAtlas, install_free_constraints

UPSTREAM=Path('/data/external/navigation_references/splatnav')


def adapt_sfc_polyhedron(text):
    old='mask = torch.sqrt(torch.sum(scaled_points * p_star, dim=-1)) < min_val'
    if old not in text:raise ValueError('unexpected upstream SFC halfspace predicate')
    return text.replace(old,'mask = torch.sum(scaled_points * p_star, dim=-1) < min_val**2\n        mask[where_min] = False')


def gsplat(means,covs):
    import torch
    from scipy.spatial.transform import Rotation
    w,v=np.linalg.eigh(covs);v[:,:,0]*=np.linalg.det(v)[:,None]
    q=Rotation.from_matrix(v).as_quat()[:,[3,0,1,2]]
    t=lambda x:torch.as_tensor(x,dtype=torch.float32)
    return SimpleNamespace(means=t(means),rots=t(q),scales=t(np.sqrt(w)),covs=t(covs),
        covs_inv=t(np.linalg.inv(covs)),colors=t(np.full_like(means,.5)),opacities=t(np.ones((len(means),1))))


def common_spline(lo,hi):
    """Same workspace and single-corridor bug fix for ALL QP methods."""
    import torch
    from splatplan.spline_utils import SplinePlanner
    p=SplinePlanner(spline_deg=6,device=torch.device('cpu'))
    original=p.calculate_b_spline_coeff
    p.max_violation=None
    def calculate(polys,x0,xf):
        eye=torch.eye(3)
        bounded=[(torch.cat([a,eye,-eye]),torch.cat([b,torch.tensor(np.r_[hi,-lo],dtype=b.dtype)])) for a,b in polys]
        if len(bounded)==1:bounded=bounded*2
        coeff,ok=original(bounded,x0,xf)
        if ok:
            violation=max(float((a.numpy()@c-b.numpy()[:,None]).max()) for c,(a,b) in zip(coeff,bounded))
            p.max_violation=violation
            ok=bool(np.isfinite(coeff).all() and violation<1e-5)
        return coeff,ok
    p.calculate_b_spline_coeff=calculate
    return p


def make_planner(method,means,covs,free,lo,hi,log):
    import torch
    sys.path.insert(0,str(UPSTREAM))
    torch.set_num_threads(2);torch.cuda.synchronize=lambda *args,**kwargs:None
    torch.manual_seed(log.get('seed',0))
    gs=gsplat(means,covs);t=lambda x:torch.as_tensor(x,dtype=torch.float32)
    device=torch.device('cpu');radius=float(max(AXES))
    env=dict(lower_bound=t(lo),upper_bound=t(hi),resolution=64)
    robot=dict(radius=radius,vmax=1.,amax=1.)
    log['adaptations']=['same native occupied 2sigma bounded geometry',
        'CPU 2 threads; common circumscribed sphere .12',
        'exact endpoints; common workspace; 64^3 initial grid',
        'common single-corridor duplication fix and QP control-hull residual validation']
    if method=='nerfnav_gmm':return make_nerfnav(gs,lo,hi,log)
    if method=='rrtstar':return make_rrtstar(gs,lo,hi,log)
    spline=common_spline(lo,hi);atlas=None
    if method.startswith('sfc'):
        # Upstream can retain its selected pivot forever due to roundoff.
        # sqrt(dot) also drops negative-dot points (NaN), although those
        # points are inside the kept halfspace. Preserve the intended test.
        import inspect,textwrap
        from SFC import helper_utils,corridor_utils
        text=textwrap.dedent(inspect.getsource(helper_utils.find_polyhedron))
        text=adapt_sfc_polyhedron(text)
        scope=dict(helper_utils.__dict__);exec(compile(text,str(UPSTREAM/'SFC/helper_utils.py'),'exec'),scope)
        corridor_utils.find_polyhedron=scope['find_polyhedron']
        from SFC.corridor_utils import SafeFlightCorridor
        planner=SafeFlightCorridor(gs,robot,env,spline,device,int(method[-1]))
        voxel=planner.voxel_grid
        voxel.create_path=SplatSeedContract(voxel)
        log['baseline']='official Splat-Nav SafeFlightCorridor class mode '+method[-1]
        log['adaptations']+=['SFC halfspace predicate uses dot < squared distance; selected pivot explicitly removed (upstream nontermination/negative-sqrt bug)']
    else:
        from splatplan.splatplan import SplatPlan
        planner=SplatPlan(gs,robot,env,spline,device)
        if method=='splat':
            planner.gsplat_voxel.create_path=SplatSeedContract(planner.gsplat_voxel)
        else:
            begin=time.perf_counter()
            atlas=CertifiedFreeAtlas(means,covs,free[0],free[1],lo,hi,radius=radius,component_ids=free[2],proposal_sigma=3.)
            install_free_constraints(planner,atlas,reuse_corridors=method=='native_free_constraints')
            log['free_preprocessing_s']=time.perf_counter()-begin
            log['free_atlas']=atlas.statistics()
            log['free_config']=dict(proposal_sigma=3.,max_cells=2048,padding=2e-5,shortcut='batched deterministic convex-cell path membership')
            log['adaptations']+=['native-free oriented boxes clipped by all candidate occupied support planes',
                'only whole certified voxels reopened; same occupied obstacles and robot',
                'QP cached certificate corridors' if method=='native_free_constraints' else 'ablation: official corridor reconstruction, no certificate reuse']
    def query(start,goal):
        before=atlas.statistics() if atlas else None
        out=planner.generate_path(t(start[:3]),t(goal[:3]))
        xyz=np.asarray(out['traj'])[:,:3]
        meta={k:v for k,v in out.items() if k.startswith('times_') or k=='num_polytopes'}
        meta.update(solver_success=bool(out['feasible']),max_control_constraint_violation=spline.max_violation)
        if atlas:
            meta['free_atlas']=atlas.statistics()
            meta['free_query_hits']=atlas.hits-before['hits']
        return np.c_[xyz,np.zeros(len(xyz))],meta
    return query


def make_rrtstar(gs,lo,hi,log):
    """OMPL RRT* with the paper's official continuous ellipsoid kernel.

    Unlike the demo's start-only radius query, a segment AABB must include
    every potentially intersecting obstacle. No arbitrary [0,1] fallback.
    """
    import torch
    from ompl import base as ob, geometric as og
    from ellipsoids.intersection_utils import compute_intersection_linear_motion,gs_sphere_intersection_test
    from ellipsoids.covariance_utils import quaternion_to_rotation_matrix
    radius=float(max(AXES));rot=quaternion_to_rotation_matrix(gs.rots)
    extent=np.sqrt(np.diagonal(gs.covs.numpy(),axis1=1,axis2=2))+radius
    lower,upper=gs.means.numpy()-extent,gs.means.numpy()+extent
    checks={'state':0,'motion':0}
    def valid(a,b=None):
        point=b is None;b=a if point else b
        ids=np.flatnonzero(np.all(upper>=np.minimum(a,b),axis=1)&np.all(lower<=np.maximum(a,b),axis=1))
        if len(ids)==0:return True
        t=lambda x:torch.as_tensor(x,dtype=torch.float32)
        # Upstream squeeze() path assumes at least two obstacles.
        if len(ids)==1:ids=np.repeat(ids,2)
        if point or np.linalg.norm(b-a)<1e-10:
            ss=torch.linspace(0,1,100)[1:-1].reshape(1,-1,1)
            result,_=gs_sphere_intersection_test(rot[ids],gs.scales[ids],radius,gs.means[ids],t(a),ss)
        else:
            result=compute_intersection_linear_motion(t(a),t(b-a),rot[ids],gs.scales[ids],gs.means[ids],S_B=radius,collision_type='sphere',mode='bisection',N=10)['is_not_intersect']
        return bool(torch.all(result))
    class Motion(ob.MotionValidator):
        def __init__(self,si):super().__init__(si)
        def checkMotion(self,a,b):
            checks['motion']+=1
            return valid(np.array([a[i] for i in range(3)]),np.array([b[i] for i in range(3)]))
    log['adaptations']+=['official OMPL RRTstar; 5 s solve budget (paper short-budget arm)',
        'official ellipsoid intersection kernel; complete segment AABB candidate filter',
        'return exact solution only; approximate solutions retained as failures']
    def query(start,goal):
        space=ob.RealVectorStateSpace(3);bounds=ob.RealVectorBounds(3)
        for i in range(3):bounds.setLow(i,float(lo[i]));bounds.setHigh(i,float(hi[i]))
        space.setBounds(bounds);ss=og.SimpleSetup(space);si=ss.getSpaceInformation()
        def state(s):
            checks['state']+=1
            return valid(np.array([s[i] for i in range(3)]))
        ss.setStateValidityChecker(state);motion=Motion(si);si.setMotionValidator(motion)
        a,b=space.allocState(),space.allocState()
        for i in range(3):a[i]=float(start[i]);b[i]=float(goal[i])
        ss.setStartAndGoalStates(a,b);ss.setPlanner(og.RRTstar(si));ss.setup()
        status=ss.solve(5.)
        exact=bool(ss.haveExactSolutionPath())
        path=None
        if status:
            states=ss.getSolutionPath().getStates()
            path=np.array([[s[i] for i in range(3)]+[0.] for s in states])
        return path,dict(solver_success=exact,solver_status=str(status),checks=dict(checks))
    return query


def make_nerfnav(gs,lo,hi,log):
    """Explicit NeRF-Nav-on-GMM adaptation: union density .3 at q=1.

    Same Adam/dynamics/100 epochs as the paper repository; no trained NeRF.
    Geometry-only field query is exact over all occupied components.
    """
    import torch,types
    from nerfnav.nav.planner import NerfNav
    from nerfnav.nav.math_utils import sample_sphere
    from initialization.grid_utils import PointCloudVoxel
    t=lambda x:torch.as_tensor(x,dtype=torch.float32)
    means,covs=gs.means.numpy(),gs.covs.numpy();inv=torch.linalg.inv(gs.covs.double())
    means64=gs.means.double();linear=torch.einsum('nij,nj->ni',inv,means64)
    constant=torch.sum(means64*linear,dim=1)
    def density(points):
        shape=points.shape[:-1];flat=points.reshape(-1,3);out=[]
        for block in flat.split(256):
            x=block.double()
            # Algebraically identical all-component quadratic, no top-K or
            # spatial truncation. Avoid materializing P x N x 3 backward graph.
            features=(x[:,:,None]*x[:,None,:]).reshape(-1,9)
            q=features@inv.reshape(-1,9).T-2*x@linear.T+constant
            out.append(torch.exp(np.log(.3)*q.min(dim=1).values.clamp_min(0)).to(points.dtype))
        return torch.cat(out).reshape(*shape,1)
    cell=(hi-lo)/64;mask=np.zeros((64,64,64),bool)
    for m,q,qi in zip(means,covs,inv.numpy()):
        extent=np.sqrt(np.diag(q));low=np.maximum(np.ceil((m-extent-lo)/cell-.5).astype(int),0)
        high=np.minimum(np.floor((m+extent-lo)/cell-.5).astype(int),63)
        if np.any(low>high):continue
        idx=np.stack(np.meshgrid(*[np.arange(x,y+1) for x,y in zip(low,high)],indexing='ij'),-1).reshape(-1,3)
        d=lo+(idx+.5)*cell-m
        yes=np.einsum('ni,ij,nj->n',d,qi,d)<1
        mask[tuple(idx[yes].T)]=True
    idx=np.argwhere(mask);pcd=t(lo+(idx+.5)*cell)
    voxel=PointCloudVoxel(pcd,t(lo),t(hi),64,float(max(AXES)),torch.device('cpu'))
    route=SplatSeedContract(voxel)
    radius=float(max(AXES));mass=.28*(radius/.25)**3
    cfg=dict(lr=1e-4,epochs_init=100,epochs_update=250,fade_out_epoch=0,fade_out_sharpness=10,
        penalty=100,T_final=10.,steps=100,mass=mass,I=torch.eye(3)*(2/5*mass*radius**2),
        radius=radius,g=1e-6,resolution=64,lower_bound=t(lo),upper_bound=t(hi),cutoff=.3,
        robot_pcd=sample_sphere(radius,10),exp_name='gmmap_common')
    log['adaptations']+=['NeRF-Nav core with analytical GMM union density, NOT trained NeRF baseline',
        'density=.3 at same 2sigma obstacle boundary; exact threshold raster cached once',
        'CPU Adam capturable=False; 100 original optimization epochs; unchanged soft collision objective']
    def query(start,goal):
        full=lambda p:torch.cat([t(p[:3]),torch.zeros(3),torch.eye(3).reshape(-1),torch.zeros(3)])
        planner=NerfNav(full(start),full(goal),cfg,density,torch.device('cpu'))
        path=t(route(t(start[:3]),t(goal[:3])))
        states=torch.cat([path,torch.zeros((len(path),1))],-1)
        prev=torch.cat([states[:1],states[:-1]]);nxt=torch.cat([states[1:],states[-1:]])
        planner.states=((prev+states+nxt)/3).detach().requires_grad_(True)
        # Same upstream loop, CPU flag only. Local function compilation avoids
        # monkeypatching torch's global optimizer while other methods run.
        import inspect,textwrap
        source=textwrap.dedent(inspect.getsource(NerfNav.learn_init)).replace('capturable=True','capturable=False')
        scope={'torch':torch};exec(compile(source,str(UPSTREAM/'nerfnav/nav/planner.py'),'exec'),scope)
        out=scope['learn_init'](planner);xyz=np.asarray(out['traj'])[:,:3]
        return np.c_[xyz,np.zeros(len(xyz))],dict(solver_success=bool(np.isfinite(xyz).all()),epochs=100)
    return query
