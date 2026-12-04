import json
import pytest
from gmmapro.real_capture.fixed_tasks import load_fixed_tasks


def test_fixed_task_endpoints_and_member_ids_are_not_replaced(tmp_path):
    row=dict(query_id='bench_01',arrival_policy='observed_viewpoint',start=[0,0,0],goal=[1.,2.,3.],member_object_ids=[7,8])
    p=tmp_path/'tasks.json';p.write_text(json.dumps(dict(tasks=[row])))
    assert load_fixed_tasks(p)==[row]


@pytest.mark.parametrize('mutator',[lambda r:r.update(query_id='../bad'),lambda r:r.update(goal=[1,2]),
    lambda r:r.update(start=[float('nan'),0,0]),lambda r:r.update(arrival_policy='fake')])
def test_unsafe_or_changed_task_schema_rejected(tmp_path,mutator):
    r=dict(query_id='bench',arrival_policy='observed_viewpoint',start=[0,0,0],goal=[1,2,3]);mutator(r)
    p=tmp_path/'tasks.json';p.write_text(json.dumps([r]))
    with pytest.raises(ValueError):load_fixed_tasks(p)


def test_duplicate_tasks_cannot_overwrite_saved_paths(tmp_path):
    r=dict(query_id='bench',arrival_policy='observed_viewpoint',start=[0,0,0],goal=[1,2,3])
    p=tmp_path/'tasks.json';p.write_text(json.dumps([r,r]))
    with pytest.raises(ValueError):load_fixed_tasks(p)
