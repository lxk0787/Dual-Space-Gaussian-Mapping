import importlib.util
from pathlib import Path
import numpy as np
from gmmapro.navigation.diagnostic_motion import motion_diagnostic,safe_prefix
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.se3_body import SE3Collision
from gmmapro.navigation.se3_planner import SE3MeshValidator


def setup():
    domain=domain_from_packet(dict(bounds=dict(lo=[0,0,0],hi=[5,5,3]),ground_height_m=.55))
    empty=SE3Collision(domain.body,np.empty((0,3)),np.empty((0,3,3)))
    mesh=SE3MeshValidator(np.empty((0,3,3)),domain.body,domain.lo,domain.hi)
    a=np.array([1,1,.55,0,0,0,1.]);b=np.array([4,1,.55,0,0,0,1.]);return domain,empty,mesh,a,b


def test_polyline_motion_is_finite_and_path_not_changed():
    domain,empty,mesh,a,b=setup();path=np.array([a,b]);copy=path.copy()
    m=motion_diagnostic(None,path)
    assert m['retimed_jerk_energy']>0 and m['motion_time_s']>0
    np.testing.assert_array_equal(path,copy)
    prefix=safe_prefix(None,path,b,empty,domain,mesh)
    assert prefix['safe_prefix_goal_distance_m']==0 and prefix['safe_prefix_length_m']==3.


def test_bezier_prefix_uses_curve_not_endpoint_only():
    domain,empty,mesh,a,b=setup()
    controls=np.zeros((1,7,6));controls[0,:,:3]=np.linspace(a[:3],b[:3],7)
    prefix=safe_prefix(controls,np.array([a,b]),b,empty,domain,mesh)
    assert prefix['safe_prefix_goal_distance_m']<1e-12
    assert abs(prefix['safe_prefix_length_m']-3)<1e-12


def test_rejected_path_stops_before_surface_not_at_requested_goal():
    domain,empty,_,a,b=setup()
    triangles=np.array([[[2.5,0,0],[2.5,5,0],[2.5,5,3]],
                        [[2.5,0,0],[2.5,5,3],[2.5,0,3]]])
    mesh=SE3MeshValidator(triangles,domain.body,domain.lo,domain.hi)
    prefix=safe_prefix(None,np.array([a,b]),b,empty,domain,mesh)
    assert abs(prefix['safe_prefix_endpoint'][0]-(2.5-.23))<.0011
    assert prefix['safe_prefix_goal_distance_m']>1.72


def test_resource_sampler_records_own_process():
    from gmmapro.navigation.matched_resources import ResourceSampler
    import time
    s=ResourceSampler(period=.005,full_period=.01).start();time.sleep(.03);r=s.finish()
    assert r['rss_samples']>=1 and r['observed_peak_rss_bytes']>0
    assert r['observed_peak_uss_bytes']>0 and r['observed_peak_pss_bytes']>0
