import importlib.util
from pathlib import Path
import pytest

p=Path(__file__).resolve().parents[1]/'scripts/audit-field-resource-concurrency.py'
s=importlib.util.spec_from_file_location('resource_audit',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def test_tick_bounds_and_no_exclusive_claim():
    policy=dict(gpus=[3,6],maximum_gpu_processes_per_device=3,maximum_cpu_workers=6)
    tick=dict(active_map_set=[dict(name='a',physical_gpu=3),dict(name='b',physical_gpu=3)],active_cpu_tasks=['c'])
    result=m.audit_ticks([tick],policy)
    assert result['tasks_observed_with_shared_gpu']==['a','b']
    assert result['maximum_active_per_gpu']=={3:2,6:0}
    for bad in (dict(tick,active_cpu_tasks=['a']),dict(tick,active_cpu_tasks=list('cdefghi')),
                dict(tick,active_map_set=[dict(name=str(i),physical_gpu=3) for i in range(4)]),
                dict(tick,active_map_set=[dict(name='a',physical_gpu=7)])):
        with pytest.raises(ValueError):m.audit_ticks([bad],policy)
