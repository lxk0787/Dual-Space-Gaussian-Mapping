"""Pinned Splat corridor/QP core with ground-domain initialization.

New adaptations are explicit: affine body coordinates, fixed ground height,
continuous collision checked seed, optional native-free hard corridors and
PSD anisotropic tangent metric. Not a reproduction of original UAV tasks.
"""
import sys
import types
from pathlib import Path
import numpy as np
from .ground_domain import tangent_metric,metric_control_hessian
from .certified_free import CertifiedFreeAtlas
from .splatnav_comparison import gsplat,UPSTREAM


class GroundSplatPlanner:
    def __init__(self,method,roadmap,means,covs,free,lo,hi):
        import torch
        sys.path.insert(0,str(UPSTREAM))
        import splatplan.splatplan as upstream
        from splatplan.spline_utils import SplinePlanner
        torch.set_num_threads(2)
        self.method,self.roadmap=method,roadmap
        self.atlas=None;self.metrics=[];self.reused=0;self.metric_corridors=0
        t=lambda x:torch.as_tensor(x,dtype=torch.float32)
        if method!='splat_ground':
            self.atlas=CertifiedFreeAtlas(means,covs,free[0],free[1],lo,hi,
                radius=.12,component_ids=free[2],proposal_sigma=3.)
        self.free_cov={int(i):q*9 for i,q in zip(free[2],free[1])}
        ground_lo,ground_hi=np.array(lo,copy=True),np.array(hi,copy=True)
        ground_lo[2]=ground_hi[2]=roadmap.body.points([0,0,roadmap.support.z])[2]
        spline=SplinePlanner(spline_deg=6,device=torch.device('cpu'))
        original=spline.calculate_b_spline_coeff
        scope=dict(original.__func__.__globals__);original_matrices=scope['get_qp_matrices']
        def matrices(*args,**kwargs):
            A,b,C,d,Q=original_matrices(*args,**kwargs)
            if method=='splat_free_metric':
                metrics=self.metrics
                n=Q.shape[0]//21
                if len(metrics)==1 and n==2:metrics=metrics*2
                if len(metrics)!=n:raise ValueError('metric/corridor mismatch')
                Q=Q+t(.3*metric_control_hessian(metrics))
            return A,b,C,d,Q
        scope['get_qp_matrices']=matrices
        adapted=types.MethodType(types.FunctionType(original.__func__.__code__,scope),spline)
        self.constraint_violation=None
        def calculate(polys,x0,xf):
            eye=torch.eye(3);bounded=[(torch.cat([a,eye,-eye]),torch.cat([b,t(np.r_[ground_hi,-ground_lo])])) for a,b in polys]
            if len(bounded)==1:bounded*=2
            coeff,ok=adapted(bounded,x0,xf)
            if ok:
                self.constraint_violation=max(float((a.numpy()@c-b.numpy()[:,None]).max()) for c,(a,b) in zip(coeff,bounded))
                ok=np.isfinite(coeff).all() and self.constraint_violation<1e-5
            return coeff,bool(ok)
        spline.calculate_b_spline_coeff=calculate
        class GroundInitializer:
            def __init__(self,*args,**kwargs):pass
            def create_path(_,a,b):return roadmap.route(a.numpy(),b.numpy()).astype(np.float32)
        old_grid,old_sync=upstream.GSplatVoxel,torch.cuda.synchronize
        try:
            upstream.GSplatVoxel=GroundInitializer;torch.cuda.synchronize=lambda *a,**k:None
            self.planner=upstream.SplatPlan(gsplat(means,covs),dict(radius=.12,vmax=1.,amax=1.),
                dict(lower_bound=t(lo),upper_bound=t(hi),resolution=64),spline,torch.device('cpu'))
        finally:upstream.GSplatVoxel=old_grid;torch.cuda.synchronize=old_sync
        original_set=self.planner.collision_set.compute_set_one_step
        original_poly=self.planner.get_polytope_from_outputs
        def collision(segment):
            cell=self.atlas.containing_segment(*segment.numpy()) if self.atlas else None
            if cell is not None:return {'certified_ground_cell':cell}
            return original_set(segment)
        def poly(data):
            if 'certified_ground_cell' in data:
                cell=data['certified_ground_cell'];self.reused+=1
                metric=tangent_metric(self.free_cov[cell.component_id]);self.metric_corridors+=1
                a,b=t(cell.A),t(cell.b)
            else:
                a,b=original_poly(data);metric=np.zeros((3,3))
            self.metrics.append(metric)
            return a,b
        self.planner.collision_set.compute_set_one_step=collision
        self.planner.get_polytope_from_outputs=poly

    def query(self,start,goal):
        import torch
        self.metrics=[];before=self.reused
        self.roadmap.atlas=self.atlas
        sync=torch.cuda.synchronize
        try:
            torch.cuda.synchronize=lambda *a,**k:None
            out=self.planner.generate_path(torch.tensor(start,dtype=torch.float32),torch.tensor(goal,dtype=torch.float32))
        finally:torch.cuda.synchronize=sync;self.roadmap.atlas=None
        return np.asarray(out['traj'])[:,:3],dict(solver_success=out['feasible'],
            **{k:v for k,v in out.items() if k.startswith('times_')},
            free_corridors=int(self.reused-before),free_metric_corridors=int(sum(np.trace(x)>0 for x in self.metrics)),
            num_polytopes=out['num_polytopes'],constraint_violation=self.constraint_violation,
            atlas=self.atlas.statistics() if self.atlas else None)
