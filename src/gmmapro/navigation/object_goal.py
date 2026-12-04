"""Convert retrieved object support to a collision-checked approach goal."""
import time
import numpy as np
from scipy.spatial import cKDTree


def approach_object(planner,start,object_points,standoff=(.25,1.),max_candidates=16):
    """Never plan to the occupied object centroid or relabel free Gaussians.

    Standoff is measured to the supplied predicted support, not ground truth.
    This ranks only existing graph centers and does not prove global optimality,
    line of sight, or visibility from the final robot pose.
    """
    tick=time.perf_counter();points=np.asarray(object_points,float)
    if not len(points):return dict(success=False,reason='no_predicted_object_support',planning_s=time.perf_counter()-tick)
    dist,_=cKDTree(points).query(planner.centers)
    ids=np.flatnonzero((dist>=standoff[0])&(dist<=standoff[1]))
    ids=sorted(ids,key=lambda i:(float(np.linalg.norm(planner.centers[i]-start)),int(i)))[:max_candidates]
    best=None
    for i in ids:
        result=planner.plan(start,planner.centers[i])
        if not result.success:continue
        length=float(np.linalg.norm(np.diff(result.path,axis=0),axis=1).sum())
        if best is None or length<best['path_length_m']:
            best=dict(success=True,path=result.path.tolist(),goal=result.path[-1].tolist(),
                      path_length_m=length,distance_to_predicted_support_m=float(dist[i]))
    if best is None:best=dict(success=False,reason='no_reachable_standoff_candidate')
    best.update(planning_s=time.perf_counter()-tick,candidates_tested=len(ids),standoff_m=list(standoff))
    return best
