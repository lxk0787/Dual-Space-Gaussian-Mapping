import importlib.util
from pathlib import Path
import numpy as np


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/report-so3-complete-matrix.py'
    spec=importlib.util.spec_from_file_location('so3_report_test',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_missing_statistics_remain_missing_not_zero():
    mod=module();rng=np.random.default_rng(0)
    assert mod.uncertainty([None,float('nan')],rng)==dict(n=0,mean=None,std=None,bootstrap95=None)
    value=mod.uncertainty([1.,1.],rng)
    assert value==dict(n=2,mean=1.,std=0.,bootstrap95=[1.,1.])
    assert mod.uncertainty([2.],rng)['std'] is None


def test_actual_spline_path_metrics_and_empty_failure():
    mod=module();cp=np.linspace([0,0,0,0,0,0],[1,0,0,0,0,0],7)
    row=dict(spans=[cp],duration_s=4.)
    task=dict(start=[0,0,0],goal=[1,0,0])
    result=mod.path_metrics(row,task)
    assert np.isclose(result['length'],1.) and np.isclose(result['detour_ratio'],1.)
    assert result['curvature_proxy']<1e-8 and np.isclose(result['sampled_max_speed'],.25)
    assert result['clearance'] is None
    assert mod.path_metrics({},task)=={}


def test_failure_funnel_retains_solver_and_reference_rejection():
    mod=module()
    assert mod.failure_stage(dict(success=True))=='accepted'
    assert mod.failure_stage(dict(success=False))=='initialization / no spline'
    row=dict(success=False,spans=[1],solver_success=True,constraint_violation=2e-5,
             native_validation=dict(valid=True),reference_validation=dict(valid=False))
    assert mod.failure_stage(row)=='solver status / residual'
    row['constraint_violation']=0.
    assert mod.failure_stage(row)=='reference surface / domain'
    row['native_validation']['valid']=False
    assert mod.failure_stage(row)=='native body / domain'
