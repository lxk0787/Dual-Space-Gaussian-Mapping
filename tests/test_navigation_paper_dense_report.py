import importlib.util
from pathlib import Path
import numpy as np
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/report-navigation-paper-dense.py'
    spec=importlib.util.spec_from_file_location('dense_report',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_solver_failure_is_not_reported_as_successful_geometry():
    m=module()
    row=dict(seed=0,task=0,success=False,solver_success=False,solver_status='Maximum_Iterations_Exceeded',samples=[[0,0,0],[1,0,0]],
        query_s=.2,validation_s=.01,validation=dict(reason='ok',path_length=1.,goal_error=0.,start_error=0.,minimum_clearance_lower_bound=.2))
    s=m.summary([row]);assert s['successes']==0
    assert s['failures']=={'Maximum_Iterations_Exceeded':1}


def test_pooled_repeats_do_not_divide_by_one_scene_task_count():
    m=module()
    row=dict(seed=0,task=0,success=True,samples=[[0,0,0],[1,0,0]],query_s=.2,validation_s=.01,
        validation=dict(reason='ok',path_length=1.,goal_error=0.,start_error=0.,minimum_clearance_lower_bound=.2))
    assert m.summary([row]*40)['seed_success']['0']==1.


def test_component_plot_retains_every_id():
    m=module()
    class Ax:
        def add_collection3d(self,c):self.collection=c
    ax=Ax();m.ellipsoids(ax,np.zeros((113,3)),np.repeat(np.eye(3)[None],113,axis=0),'red')
    assert len(ax.collection._segments3d)==113*3


def test_representation_repair_failures_are_not_hidden_as_generic_no_path():
    m=module();row=dict(seed=0,task=0,success=False,samples=None,status='repair_budget',query_s=.1,validation_s=.01,
        validation=dict(reason='no_path'))
    assert m.summary([row])['failures']=={'repair_budget':1}


def test_endpoint_diagnostic_does_not_certify_overlapping_spheres():
    path=Path(__file__).resolve().parents[1]/'scripts/diagnose-navigation-map-contract.py'
    spec=importlib.util.spec_from_file_location('contract_diagnostic',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    means=np.zeros((1,3));covs=np.eye(3)[None];axes=np.full(3,.12)
    assert m.separated_from_supports(np.array([1.13,0.,0.]),means,covs,axes)
    assert not m.separated_from_supports(np.array([1.11,0.,0.]),means,covs,axes)
