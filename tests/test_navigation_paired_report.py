import importlib.util
from pathlib import Path


def reporter():
    p=Path(__file__).resolve().parents[1]/'scripts/report-navigation-paired-axes.py'
    spec=importlib.util.spec_from_file_location('paired_report',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_failure_inclusive_summary_and_seed_denominator():
    rows=[dict(success=False,samples=None,seed=s,status='repair_budget',query_s=.1,validation_s=0.,validation={'reason':'no_path'}) for s in [0,1,2] for _ in range(4)]
    value=reporter().summary(rows)
    assert value['requests']==12 and value['success_rate']==0
    assert value['failures']=={'repair_budget':12}
    assert value['per_seed']=={'0':0.,'1':0.,'2':0.}


def test_paired_zero_effect_bootstrap():
    value=reporter().bootstrap([0.]*18)
    assert value['mean']==0 and value['ci95']==[0.,0.]
