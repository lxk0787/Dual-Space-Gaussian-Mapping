"""C2 stop-at-waypoint timing; no collision checker and no new safety claim.

Each piece has Bezier controls [a,a,a,b,b,b], so its image is exactly
the original segment, with zero velocity and acceleration at both ends.
Collision certification can only be inherited from that same frozen path/map
and robot body. This is NOT Splat-Nav optimization or car-like dynamics.
"""
import numpy as np


def parameterize_polyline(points, *, max_speed=1., max_acceleration=1.):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('finite Nx3 path with at least two points required')
    if not all(np.isfinite(x) and x>0 for x in (max_speed,max_acceleration)):
        raise ValueError('positive finite speed and acceleration limits required')
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    # q(u)=10u^3-15u^4+6u^5. max q'=15/8, max |q''|=10/sqrt(3).
    duration=np.maximum((15/8)*lengths/max_speed,
                        np.sqrt((10/np.sqrt(3))*lengths/max_acceleration))
    duration=np.maximum(duration,1e-6)*(1+1e-12)
    coeff=np.array([np.stack([a,a,a,b,b,b],axis=1) for a,b in zip(points[:-1],points[1:])])
    return dict(status='c2_stop_at_waypoints',coefficients=coeff.tolist(),segment_time_s=duration.tolist(),
                total_time_s=float(duration.sum()),path_length=float(lengths.sum()),
                speed_bound=float(np.max((15/8)*lengths/duration)),
                acceleration_bound=float(np.max((10/np.sqrt(3))*lengths/duration**2)),
                endpoint_error=0.,stops_at_internal_vertices=max(0,len(points)-2),
                requires_certified_input=True,official_optimizer=False,
                contract='same polyline image; C2 translation with zero speed/acceleration at every vertex; not vehicle dynamics')
