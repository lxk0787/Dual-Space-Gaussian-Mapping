import importlib.util
from pathlib import Path


def load_report():
    path=Path('scripts/report-foci-hrm-cdc-controlled.py')
    spec=importlib.util.spec_from_file_location('controlled_report',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_paired_clusters_and_missing_metrics():
    module=load_report()
    a={(s,t):{'time':t+s} for s in range(3) for t in range(6)}
    b={(s,t):{'time':t+s+2} for s in range(3) for t in range(6)}
    result=module.paired(a,b,'time')
    assert result['mean_delta']==2 and result['paired_tasks']==6
    assert result['task_bootstrap95']==[2,2]
    assert module.paired(a,b,'absent') is None
    assert module.stats([]) is None
