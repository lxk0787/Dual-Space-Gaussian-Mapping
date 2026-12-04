import importlib.util
from pathlib import Path
import numpy as np
import pytest
from copy import deepcopy

spec=importlib.util.spec_from_file_location('narrow_report',Path(__file__).parents[1]/'scripts/report-narrow-navigation.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def test_cohorts_do_not_mix_development_legacy_or_replica():
    assert report.cohort('offset_doors',{})=='development'
    assert report.cohort('HRM_home',{})=='new_narrow_holdout'
    assert report.cohort('Replica_room0',{'cohort':'retained_legacy'})=='legacy_replica_auxiliary'
    assert report.cohort('Home',{'cohort':'retained_legacy'})=='legacy_planning'


def test_fail_closed_solver_and_reference_stages():
    base=dict(success=False,poses=[[0]*7],solver_success=False,solver_status='infeasible',native_validation={'valid':True},reference_validation={'valid':True})
    assert report.reason(base)=='solver_infeasible'
    assert report.reason(dict(base,solver_success=True,reference_validation={'valid':False}))=='reference_surface_or_domain'
    assert report.reason(dict(base,poses=[],error='timeout'))=='timeout'


def test_scene_bootstrap_is_deterministic_and_single_scene_has_no_ci():
    assert report.interval([.2,.8,.5])==report.interval([.2,.8,.5])
    assert report.interval([.5])['scene_bootstrap95'] is None
    assert np.isclose(report.interval([.2,.8])['mean'],.5)


def test_no_free_control_cannot_change_math_budget_or_task_protocol():
    base=dict(config=dict(methods=['splat_so3','free_witness_splat'],wall_seconds=60,seeds=[0,1,2],scenes=['fixture']),
        contract=dict(upstream={'solver':'abc'},splat='commit',code={'math.py':'math','scripts/run-narrow-navigation.py':'old'}))
    control=deepcopy(base);control['config'].update(methods=['free_witness_splat'],native_free_enabled=False)
    control['contract']['code']['scripts/run-narrow-navigation.py']='switch-only-change'
    report.verify_control_contract(base,control)
    for scope,key,value in [('config','wall_seconds',90),('config','seeds',[0]),('config','native_free_enabled',True)]:
        bad=deepcopy(control);bad[scope][key]=value
        with pytest.raises(AssertionError):report.verify_control_contract(base,bad)
    bad=deepcopy(control);bad['contract']['code']['math.py']='different evaluator'
    with pytest.raises(AssertionError):report.verify_control_contract(base,bad)
