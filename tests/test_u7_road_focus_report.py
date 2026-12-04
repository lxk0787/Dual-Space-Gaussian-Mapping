import copy
import importlib.util
from pathlib import Path

import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/report-outdoor-u7-road-focus.py'
    spec=importlib.util.spec_from_file_location('road_report',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def test_pair_rejects_unregistered_threshold_change():
    h=module()
    a={'segmentation':{'lightweight':{'maximum_regions':48}},'gmmap':{'support_sigma':3}}
    b=copy.deepcopy(a);b['segmentation']['lightweight']['region_pooling_policy']='exclusive_support'
    h.paired_config(a,b)
    assert b['segmentation']['lightweight']['region_pooling_policy']=='exclusive_support'
    b['gmmap']['support_sigma']=2
    with pytest.raises(ValueError,match='only'):h.paired_config(a,b)


def test_no_samples_are_missing_not_fake_zero():
    h=module()
    assert h.summary([]) is None
    assert h.summary([1.,3.])['mean']==2.


def test_u18_pair_forbids_combining_pooling_and_odds():
    h=module()
    a={'segmentation':{'lightweight':{}},'gmmap':{'support_sigma':3}}
    b=copy.deepcopy(a);b['segmentation']['lightweight']['region_override_policy']='within_clip_odds'
    h.paired_config(a,b,'U18')
    b['segmentation']['lightweight']['region_pooling_policy']='exclusive_support'
    with pytest.raises(ValueError,match='only'):h.paired_config(a,b,'U18')
