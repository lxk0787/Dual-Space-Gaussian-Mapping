"""Local native-free certificates for polynomial SO(3) trajectories.

Do not surround a long thin swept body by a translation-radius ball. A convex
rotating-support majorant at every Bezier vertex certifies the entire curve by
Jensen. These are certificates relative to the occupied snapshot, not GT.
"""
import numpy as np
from .pose_spline_contract import pose7
from .se3_refinement import left_jacobian
from .se3_body import SE3Collision


def occupied_initializer_collision(collision):
    """Identical initializer for the controlled base/free ablation.

    Extra certificate lookup must not consume a different A* wall budget.
    Free cells remain available to the optimizer and continuous verifier.
    """
    return SE3Collision(collision.body, collision.means, collision.shapes,
                        max_depth=collision.max_depth, margin=collision.margin)


def support_majorant(controls, body, A, b, anchor=None):
    controls=np.asarray(controls,float)
    anchor=controls[:,3:].mean(0) if anchor is None else np.asarray(anchor)
    g,J=body.plane_constraints(pose7(np.r_[np.zeros(3),anchor]),A,b)
    G=J[:,3:]@left_jacobian(anchor)
    dw=controls[:,3:]-anchor
    L=body.reach**2/body.axes.min()+body.reach
    return (controls[:,:3]@A.T+g+dw@G.T+
            .5*L*np.sum(dw*dw,axis=1)[:,None]*np.linalg.norm(A,axis=1)),anchor


def select_free_hull(controls, collision, margin=1e-6):
    """Stable highest-slack certificate, with complete AABB candidate filtering.

    No arbitrary k-nearest cap: all cells potentially containing the hull are
    considered. No result caching across native map revisions.
    """
    atlas=collision.atlas
    if atlas is None or not atlas.cells:return None
    cp=np.asarray(controls,float);center=cp[:,:3].mean(0)
    ids=np.asarray(sorted(atlas.tree.query_ball_point(center,atlas.max_radius)),int)
    atlas.queries+=1
    if not len(ids):return None
    lo,hi=cp[:,:3].min(0),cp[:,:3].max(0)
    ids=ids[np.all(atlas.lower[ids]<=lo,1)&np.all(atlas.upper[ids]>=hi,1)]
    best=None;score=-np.inf
    for j in ids:
        cell=atlas.cells[j]
        values,anchor=support_majorant(cp,collision.body,cell.A,cell.b)
        slack=float(np.min(-values/np.linalg.norm(cell.A,axis=1)))
        if slack>margin and (slack>score+1e-12 or
                (abs(slack-score)<=1e-12 and cell.component_id<best[0].component_id)):
            best=(cell,anchor);score=slack
    if best is not None:atlas.hits+=1
    return best
