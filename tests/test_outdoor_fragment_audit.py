"""Guard interpretation of the read-only, class-agnostic GT diagnostic."""
import importlib.util
from pathlib import Path

import numpy as np

SPEC=importlib.util.spec_from_file_location('fragment_audit',Path(__file__).parents[1]/'scripts/audit-outdoor-instance-fragments.py')
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


def test_perfect_split_merge_and_unlabeled_definitions():
    cls=np.ones(200,np.uint8);gt=np.repeat([1,2],100);perfect=gt.copy()
    out=MODULE.count_errors(cls,gt,cls,perfect)
    assert out['fragmented_gt']==out['merged_pred']==out['unlabeled_thing_points']==0
    out=MODULE.count_errors(cls,gt,cls,np.ones(200,np.int64))
    assert out['merged_pred']==1 and out['merge_fraction']==1
    out=MODULE.count_errors(cls,np.ones(200,np.int64),cls,gt)
    assert out['fragmented_gt']==1 and out['fragment_fraction']==1
    out=MODULE.count_errors(cls,gt,np.zeros(200,np.uint8),perfect)
    assert out['unlabeled_thing_points']==200 and out['predicted_instances']==0


def test_numeric_label_renaming_does_not_count_as_error():
    cls=np.ones(200,np.uint8);gt=np.repeat([1,2],100)
    a=MODULE.count_errors(cls,gt,cls,gt)
    b=MODULE.count_errors(cls,gt,cls,gt+500)
    assert a==b


def audit():
    path = Path(__file__).resolve().parents[1] / 'scripts/audit-outdoor-instance-fragments.py'
    spec = importlib.util.spec_from_file_location('fragment_audit_test', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.count_errors


def test_split_and_merge_are_distinct():
    count = audit()
    cls = np.ones(200, dtype=np.int64)
    one = np.ones(200, dtype=np.int64)
    two = np.repeat([1, 2], 100)
    split = count(cls, one, cls, two)
    assert split['fragment_fraction'] == 1
    assert split['merge_fraction'] == 0
    merged = count(cls, two, cls, one)
    assert merged['fragment_fraction'] == 0
    assert merged['merge_fraction'] == 1


def test_missing_or_stuff_predictions_not_counted_as_good_objects():
    count = audit()
    cls = np.ones(200, dtype=np.int64)
    ids = np.ones(200, dtype=np.int64)
    for predicted_class in (np.zeros(200, dtype=np.int64), np.full(200, 9)):
        result = count(cls, ids, predicted_class, ids)
        assert result['predicted_instances'] == 0
        assert result['unlabeled_thing_points'] == 200
        assert result['fragment_fraction'] == result['merge_fraction'] == 0


def test_ignore_gt_invalid_and_disambiguate_gt_class_ids():
    count = audit()
    cls = np.repeat([0, 1, 2], 100)
    ids = np.ones(300, dtype=np.int64)
    result = count(cls, ids, np.ones(300, dtype=np.int64), ids)
    assert result['gt_instances'] == 2
    assert result['gt_thing_points'] == 200
    assert result['merge_fraction'] == 1
