"""Offline motion/stop diagnostics. Never called by a planner or its fallback."""
import numpy as np
from .pose_spline_contract import certify_spans,split_controls,pose7
from .stop_trajectory import parameterize_polyline
from .trajectory_metrics import curve_metrics


def motion_diagnostic(spans,path):
    quality=curve_metrics(spans,path)
    if spans is None:
        timed=parameterize_polyline(np.asarray(path)[:,:3]);T=np.array(timed['segment_time_s'])
        lengths=np.linalg.norm(np.diff(np.asarray(path)[:,:3],axis=0),axis=1)
        # Exact integral of squared third derivative of quintic smoothstep.
        return dict(motion_time_s=timed['total_time_s'],retimed_jerk_energy=float(np.sum(720*lengths**2/T**5)),
            timing_contract='C2 quintic stop at every original polyline corner, vmax=amax=1; no path change',
            internal_stops=timed['stops_at_internal_vertices'])
    T=quality['kinematic_retime_s']
    return dict(motion_time_s=T,retimed_jerk_energy=quality['normalized_jerk_energy']/T**5 if T>0 else 0.,
        timing_contract='original Bezier, uniform span durations, derivative-hull retiming vmax=amax=1',internal_stops=0)


def safe_prefix(spans,path,goal,empty,domain,mesh,tolerance=.001,max_depth=20):
    """Last conservatively certified prefix, NOT an executed robot position.

    Left-to-right subdivision stops at the first unresolved/colliding 1mm
    extent leaf. GT mesh is evaluation-only. No suffix skipping or replanning.
    """
    end=np.asarray(path)[0,:3].copy();accepted=[];reason='all_certified'
    if spans is not None:
        for cp in np.asarray(spans):
            stack=[(cp,0)]
            while stack:
                controls,depth=stack.pop();val=certify_spans(np.array([controls]),empty,domain,mesh=mesh)
                if val['valid']:
                    accepted.append(controls);end=controls[-1,:3].copy();continue
                if depth>=max_depth or np.linalg.norm(np.ptp(controls[:,:3],axis=0))<=tolerance:
                    reason=val['reason'];stack=None;break
                left,right=split_controls(controls);stack.extend([(right,depth+1),(left,depth+1)])
            if stack is None:break
        length=curve_metrics(np.array(accepted),None)['arc_length_m'] if accepted else 0.
    else:
        length=0.
        for a,b in zip(path[:-1],path[1:]):
            stack=[(a,b,0)];failed=False
            while stack:
                x,y,depth=stack.pop()
                if domain.segment(x,y) and mesh.segment(x,y):length+=float(np.linalg.norm(y[:3]-x[:3]));end=y[:3].copy();continue
                if depth>=max_depth or np.linalg.norm(y[:3]-x[:3])<=tolerance:
                    reason='surface_or_domain_unresolved';failed=True;break
                from .se3_body import interpolate
                mid=interpolate(x,y,.5);stack.extend([(mid,y,depth+1),(x,mid,depth+1)])
            if failed:break
    return dict(safe_prefix_goal_distance_m=float(np.linalg.norm(end-np.asarray(goal)[:3])),
        safe_prefix_length_m=length,safe_prefix_endpoint=end.tolist(),safe_prefix_reason=reason,
        prefix_spatial_tolerance_m=tolerance,prefix_note='offline conservative GT-based stopping diagnostic, not closed-loop execution')
