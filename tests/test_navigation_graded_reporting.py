import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('graded_report',Path(__file__).parents[1]/'scripts/report-graded-navigation.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def row(method,task,success,time,length=None):
    return dict(method=method,scene='hard_01_fixture',seed=0,task=task,success=success,query_s=time,length=length,validation_s=0,
                build_s=1,worker_requests=2,peak_rss_bytes=100,atlas_bytes=0,native_validation={'valid':success},
                reference_validation={'valid':success},reused=False,poses=[[0]*7] if success else [],solver_success=success,error='timeout')


def test_speed_curve_retains_failed_queries_and_absent_lengths():
    a=row('a',0,True,.4,3.);b=row('a',1,False,15.)
    r=report.metrics([a,b]);assert r['success_rate']==.5 and r['query_mean_s']==7.7
    assert r['query_success_mean_s']==.4 and r['length_success_mean']==3.
    assert r['success_within_s']['0.1']==0 and r['success_within_s']['0.5']==.5 and r['success_within_s']['60']==.5
    assert report.metrics([b])['length_success_mean'] is None


def test_pairing_uses_joint_success_not_different_success_sets():
    rows=[row('a',0,True,1,4),row('a',1,False,15),row('b',0,True,2,3),row('b',1,True,.1,1)]
    r=report.paired(rows,'a','b');assert r['gains']==1 and r['joint_success']==1
    assert r['joint_length_delta_m']==-1 and r['joint_time_delta_s']==1
    with pytest.raises(AssertionError):report.paired(rows[:-1],'a','b')


def test_occupied_sigma_is_explicit_positive_and_scales_shape_not_map():
    import importlib.util
    import numpy as np
    spec=importlib.util.spec_from_file_location('narrowrunner',Path(__file__).resolve().parents[1]/'scripts/run-narrow-navigation.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    covariance=np.array([np.diag([.09,.04,.01])]);original=covariance.copy()
    np.testing.assert_array_equal(runner.occupied_shapes(covariance,1),original)
    np.testing.assert_array_equal(runner.occupied_shapes(covariance),4*original)
    np.testing.assert_array_equal(covariance,original)
    for bad in [0,-1,float('nan'),float('inf')]:
        with pytest.raises(ValueError):runner.occupied_shapes(covariance,bad)


def test_sigma_comparison_pairs_fixed_endpoints_and_keeps_losses():
    spec=importlib.util.spec_from_file_location('sigma_compare',Path(__file__).parents[1]/'scripts/compare-graded-sigma.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def fixture(task,success,time):
        r=row('rrt_connect',task,success,time,2. if success else None)
        r.update(start=[0,0,0,0,0,0,1],goal=[1,0,0,0,0,0,1])
        return r
    two=[fixture(0,True,1),fixture(1,False,15)]
    one=[fixture(0,False,15),fixture(1,True,2)]
    values=module.compare(two,one)
    assert values and all(r['gains']==r['losses']==1 for r in values)
    assert all(r['joint_success']==0 and r['joint_length_delta'] is None for r in values)
    one[0]['goal']=[2,0,0,0,0,0,1]
    with pytest.raises(AssertionError):module.compare(two,one)


def test_display_clipping_keeps_geometry_inside_view_without_modifying_source():
    import numpy as np
    triangle=np.array([[[-2.,0.,0.],[2.,0.,0.],[0.,2.,0.]]]);original=triangle.copy()
    cropped=report.report.clip_triangles(triangle,[-1,-1,-1],[1,1,1])
    assert len(cropped)>0 and (cropped>=-1).all() and (cropped<=1).all()
    np.testing.assert_array_equal(triangle,original)
