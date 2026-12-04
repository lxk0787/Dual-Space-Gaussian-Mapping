"""Report every failed query; distinguish endpoint and contact failures."""
import importlib.util
from pathlib import Path


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/report-ompl-native-matrix.py'
    spec=importlib.util.spec_from_file_location('ompl_report',path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_failures_overlap_without_becoming_successes():
    rows=[dict(seed=s,task=0,success=False,solver_success=True,samples=[[0,0,0],[1,0,0]],
               validation=dict(reason='start_error',start_error=.224,goal_error=.8,
                               minimum_clearance_lower_bound=-.1),query_s=.2,validation_s=.01)
          for s in range(3)]
    result=module().summarize({'rows':rows},[(s,0) for s in range(3)])
    assert result['success']==0 and result['solver_success']==3
    assert result['overlapping_failures']==dict(start_error=3,goal_error=3,surface_margin=3,workspace=0)
    assert result['missing']==0


def test_missing_queries_are_not_dropped():
    result=module().summarize({},[(s,0) for s in range(3)])
    assert result['expected']==3 and result['missing']==3
    assert result['success_rate']==0 and result['failures']=={'missing_result':3}


def test_null_clearance_is_not_counted_as_clear():
    rows=[dict(seed=s,task=0,success=False,samples=[[float('nan'),0,0]],
               validation=dict(reason='nonfinite_path',minimum_clearance_lower_bound=None),
               query_s=.1,validation_s=.01) for s in range(3)]
    result=module().summarize({'rows':rows},[(s,0) for s in range(3)])
    assert result['surface_clearance_pass']==0
