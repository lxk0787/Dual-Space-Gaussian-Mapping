import importlib.util
from pathlib import Path
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/summarize-go2w-native-seeds.py'
    spec=importlib.util.spec_from_file_location('native_seed_summary',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def rows():
    return [dict(query_id='a',arrival_policy='approach',domain='outdoor',seed=i,status='certified_estimated_map',elapsed_s=float(i+1),path_length_m=10.) for i in range(3)]


def test_seed_summary_retains_failures_and_does_not_invent_scene_ci():
    r=rows();r[-1].update(status='failed',elapsed_s=180.,path_length_m=None)
    x=module().summarize(r)
    assert x['per_task'][0]['successes']==2
    assert x['per_task'][0]['latency_mean_s']==61.
    assert x['scene_bootstrap_ci'] is None


def test_seed_summary_rejects_incomplete_or_duplicate_repeats():
    with pytest.raises(ValueError):module().summarize(rows()[:2])
    r=rows();r[2]['seed']=1
    with pytest.raises(ValueError):module().summarize(r)
