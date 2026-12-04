"""Unmodified Splat-Nav Bezier QP on native-field-certified corridors.

This reuses the actual upstream optimizer, NOT its Gaussian-solid collision-set
front end. The latter is incompatible with a native occupied/free posterior.
Both comparison arms use the same corridors/optimizer/terminal constraints.
"""
import importlib.util
import time
from pathlib import Path
import numpy as np
from .capsule_planner import CapsuleChecker,segment_frame


class OfficialBezierRefiner:
    def __init__(self,field,*,upstream,body_radius=.1,width=.03,adaptive_widths=()):
        import torch
        torch.set_num_threads(1)
        source=Path(upstream)/'splatplan/spline_utils.py'
        spec=importlib.util.spec_from_file_location('gmmap_official_spline',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.solver=module.SplinePlanner(spline_deg=6,device='cpu')
        self.width=width;self.radius=body_radius
        self.widths=tuple(dict.fromkeys((width,)+tuple(adaptive_widths)))
        if any(w<=0 or w>width for w in self.widths):raise ValueError('positive non-expanding corridor widths')
        self.checkers={w:CapsuleChecker(field,radius=body_radius+np.sqrt(3)*w,max_checks=10000) for w in self.widths}
        self.checker=self.checkers[width]

    def refine(self,path):
        import torch
        tick=time.perf_counter();points=np.asarray(path,float)
        initial_checks=sum(c.checks for c in self.checkers.values())
        if len(points)>41:
            return dict(success=False,status='corridor_count_budget',seconds=time.perf_counter()-tick)
        polytopes=[];records=[]
        for a,b in zip(points[:-1],points[1:]):
            if np.linalg.norm(b-a)<1e-8:continue
            chosen=None
            for width in self.widths:
                checker=self.checkers[width]
                remaining=10000-(sum(c.checks for c in self.checkers.values())-initial_checks)
                checker.work_limit=checker.checks+max(0,remaining)
                if checker(a,b):chosen=width;break
            if chosen is None:
                return dict(success=False,status='corridor_not_certified',seconds=time.perf_counter()-tick,
                            fallback='retain certified polyline')
            axes,length=segment_frame(a,b);center=(a+b)/2
            # Reserve 10% width for float32/QP feasibility tolerances. Every
            # center point in the outer box is within sqrt(3)*width of segment.
            half=np.array([length/2,0,0])+chosen
            A=np.vstack([axes.T,-axes.T]);bound=A@center+np.tile(half,2)
            inner=bound-.1*chosen
            polytopes.append((torch.tensor(A,dtype=torch.float32),torch.tensor(inner,dtype=torch.float32)))
            records.append(dict(A=A.tolist(),b=bound.tolist(),width=chosen))
        if not polytopes:return dict(success=False,status='empty_path',seconds=time.perf_counter()-tick)
        # Upstream get_qp_matrices defines n_e only inside the inter-section
        # loop. Duplicate a single corridor (same feasible set, two pieces)
        # rather than modifying its source/constraints or hiding its exception.
        duplicated=len(polytopes)==1
        if duplicated:polytopes=polytopes*2;records=records*2
        trajectory,feasible=self.solver.optimize_b_spline(polytopes,
            torch.tensor(points[0],dtype=torch.float32),torch.tensor(points[-1],dtype=torch.float32))
        if not feasible:return dict(success=False,status='solver_failed',seconds=time.perf_counter()-tick)
        coefficients=np.asarray(self.solver.coeffs) # sections x xyz x 7
        residual=max(float((np.asarray(r['A'])@cp-np.asarray(r['b'])[:,None]).max())
                     for r,cp in zip(records,coefficients))
        endpoint=max(float(np.linalg.norm(coefficients[0,:,0]-points[0])),
                     float(np.linalg.norm(coefficients[-1,:,-1]-points[-1])))
        ok=residual<=0 and endpoint<1e-3 and np.isfinite(coefficients).all()
        # Convex hull property: EVERY point on EVERY Bezier piece remains in
        # the verified corridor. Not merely a sampled trajectory check.
        vmax=max(float(np.linalg.norm(6*np.diff(cp,axis=1),axis=0).max()) for cp in coefficients)
        amax=max(float(np.linalg.norm(30*np.diff(cp,n=2,axis=1),axis=0).max()) for cp in coefficients)
        scale=max(1.,vmax,np.sqrt(amax)) # 1m/s, 1m/s^2; spherical translation only
        xyz=np.asarray(trajectory)[:,:3]
        return dict(success=bool(ok),status='official_bezier_native_corridor' if ok else 'control_hull_or_endpoint_failed',
            seconds=time.perf_counter()-tick,coefficients=coefficients.tolist(),corridors=records,
            path=xyz.tolist(),sampled_length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
            endpoint_error=endpoint,control_hull_residual=residual,continuous_model_checked=True,
            duplicated_single_corridor=duplicated,
            segment_time_s=scale,total_time_s=scale*len(coefficients),
            speed_bound=vmax/scale,acceleration_bound=amax/scale**2,
            contract='published Splat-Nav QP, adapted native-field corridor; no vehicle dynamics')
