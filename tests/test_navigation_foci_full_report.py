import importlib.util
from pathlib import Path
import numpy as np
import pytest


def reporter():
    path=Path(__file__).resolve().parents[1]/'scripts/report-foci-navigation-full.py'
    spec=importlib.util.spec_from_file_location('foci_report',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_geometric_metrics_independent_of_path_sampling_density():
    m=reporter();start=np.array([0.,0,0,0]);end=np.array([2.,0,0,0])
    a=m.path_metrics([[0,0,0],[2,0,0]],start,end)
    b=m.path_metrics([[0,0,0],[.1,0,0],[1.8,0,0],[2,0,0]],start,end)
    assert a==b and a['path_length']==2 and a['detour_ratio']==1 and a['bending_proxy']==0


def test_proxy_cohort_explicit_and_no_false_zero_for_missing_metric():
    m=reporter();assert m.cohort('FOCI_Stonehenge_proxy')=='FOCI_GSplat_proxy_diagnostic'
    assert m.cohort('Replica_room0')=='Replica_official_mesh'
    assert m.stats([None,float('nan')])['mean'] is None
    assert m.path_metrics(None,np.zeros(4),np.ones(4))=={}


def test_bootstrap_deterministic_and_bending_nonzero():
    m=reporter();assert m.ci([0,.5,1])==m.ci([0,.5,1])
    row=m.path_metrics([[0,0,0],[1,1,0],[2,0,0]],np.array([0,0,0]),np.array([2,0,0]))
    assert row['detour_ratio']>1 and row['bending_proxy']>0


def test_navigation_selection_excludes_non_planning_cohorts_without_dropping_failures():
    m=reporter();names=sorted(m.OMPL_SCENES)+['Replica_office0','FOCI_Stonehenge_proxy','constructed_warehouse']
    assert set(m.select_scenes(names,'ompl'))==m.OMPL_SCENES
    assert m.select_scenes(names,'all')==names
    with pytest.raises(ValueError):m.select_scenes(names[1:],'ompl')
    with pytest.raises(ValueError):m.cohort('unknown_not_official')


def test_ego_official_generator_cohort_is_explicit_and_complete():
    m=reporter()
    assert m.select_scenes(sorted(m.EGO_SCENES),'ego')==sorted(m.EGO_SCENES)
    assert m.cohort('EGO_forest_seed1')=='EGO_official_generator_surface_adapter'
    with pytest.raises(ValueError):m.select_scenes(['EGO_forest_seed1'],'ego')
