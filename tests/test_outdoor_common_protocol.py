from dataclasses import replace
import numpy as np
import pytest

from gmmapro.evaluation.outdoor_common import (OutdoorCommonProtocol, evaluate_query_packet,
    assert_comparable, COMMON_RAW_IDS, common_semantic_ids)
from gmmapro.evaluation.outdoor_common import evaluate_surface_packet
from gmmapro.evaluation.outdoor_common import CommonSurfaceEvaluator


def packet(dataset="kitti360"):
    return dict(query_xyz=np.array([[0,0,1],[0,0,10],[0,0,20],[0,0,40],[0,0,80]],float),
                ranges_m=np.array([1,10,20,40,80.]), gt_semantic=np.array([1,1,2,2,2]),
                gt_instance=np.array([1,1,2,2,2]), observed_mask=np.ones(5,bool), static_mask=np.ones(5,bool),
                prediction_semantic=np.array([1,0,2,2,2]),prediction_instance=np.array([7,7,8,8,8]),
                taxonomy={1:"one",2:"two"},thing_ids=(1,2),dataset=dataset,sequence="dev",frame_id=5,
                snapshot_last_frame=5,protocol=OutdoorCommonProtocol(minimum_instance_points=1))


def test_same_metric_kernel_for_both_dataset_adapters_and_range_boundaries():
    a=evaluate_query_packet(**packet());b=evaluate_query_packet(**packet("semantickitti"))
    assert a["scopes"] == b["scopes"]
    assert [a["scopes"][name]["evaluated_points"] for name in ("0-10m","10-20m","20-40m","40-80m")] == [1,1,1,2]
    assert a["scopes"]["all"]["semantic"]["miou_fixed_taxonomy"] == .75
    assert a["scopes"]["all"]["semantic"]["unknown_prediction_fraction"] == .2
    assert a["scopes"]["all"]["instance"]["matched_instance_miou"] == 1.
    with pytest.raises(ValueError,match="dataset"):
        assert_comparable(a,b)


def test_causal_future_snapshot_rejected_and_retrospective_explicit():
    p=packet();p["snapshot_last_frame"]=100
    with pytest.raises(ValueError,match="future"):
        evaluate_query_packet(**p)
    p["protocol"]=replace(p["protocol"],temporal_mode="retrospective")
    assert evaluate_query_packet(**p)["protocol"]["temporal_mode"] == "retrospective"


def test_prediction_independent_support_and_ignored_gt():
    p=packet();a=evaluate_query_packet(**p)
    p["prediction_semantic"]=np.zeros(5,int);b=evaluate_query_packet(**p)
    assert_comparable(a,b)
    assert b["scopes"]["all"]["semantic"]["miou_fixed_taxonomy"] == 0.
    p["observed_mask"][0]=False;c=evaluate_query_packet(**p)
    with pytest.raises(ValueError,match="query_packet"):
        assert_comparable(b,c)
    p["observed_mask"][:]=False
    assert evaluate_query_packet(**p)["scopes"]["all"]["semantic"] is None


def test_static_subset_and_label_validation():
    p=packet();p["static_mask"][1]=False
    assert evaluate_query_packet(**p)["scopes"]["all"]["semantic"]["miou_fixed_taxonomy"] == 1.
    p["prediction_semantic"]=np.array([1.,1.,2.,2.,2.])
    with pytest.raises(ValueError,match="labels"):
        evaluate_query_packet(**p)


def test_protocol_rejects_nan_and_degenerate_settings():
    for kwargs in (dict(max_projection_distance_m=float("nan")),dict(range_edges_m=(0,20,10)),dict(minimum_instance_points=0)):
        with pytest.raises(ValueError):
            OutdoorCommonProtocol(**kwargs)


def test_common_taxonomy_is_identical_but_does_not_turn_riders_into_vehicles():
    for dataset, raw in COMMON_RAW_IDS.items():
        np.testing.assert_array_equal(common_semantic_ids(np.array(raw),dataset),np.arange(1,14))
    np.testing.assert_array_equal(common_semantic_ids(np.array([31,32,44,71,252]),"semantickitti"),[0,0,0,0,9])
    np.testing.assert_array_equal(common_semantic_ids(np.array([25,19,0]),"kitti360"),[0,0,0])


def test_common_surface_projection_enforces_radius_not_successful_prediction_mask():
    p=packet();p.pop("prediction_semantic");p.pop("prediction_instance")
    a=evaluate_surface_packet(surface_xyz=np.array([[0,0,1],[0,0,10.51]]),
        surface_semantic=np.array([1,1]),surface_instance=np.array([8,9]),**p)
    assert a["projection"]["queries_within_radius"] == 1
    assert a["scopes"]["all"]["evaluated_points"] == 5
    assert a["scopes"]["all"]["semantic"]["unknown_prediction_fraction"] == .8
    p["dataset"]="semantickitti"
    b=evaluate_surface_packet(surface_xyz=np.array([[0,0,1],[0,0,10.51]]),
        surface_semantic=np.array([1,1]),surface_instance=np.array([8,9]),**p)
    assert a["scopes"] == b["scopes"]


def test_index_reuse_matches_rebuild_and_owns_snapshot():
    p=packet();p.pop("prediction_semantic");p.pop("prediction_instance")
    xyz=np.array([[0.,0,1],[0,0,10]])
    sem=np.array([1,2]);inst=np.array([7,8])
    cached=CommonSurfaceEvaluator(xyz,sem,inst)
    expected=evaluate_surface_packet(surface_xyz=xyz,surface_semantic=sem,surface_instance=inst,**p)
    assert cached.evaluate(**p)==expected
    xyz[:]=100;sem[:]=9;inst[:]=99
    assert cached.evaluate(**p)==expected


def test_query_content_cache_reuses_ontology_radius_and_invalidates_mutation():
    p=packet();p.pop("prediction_semantic");p.pop("prediction_instance")
    xyz=np.array([[0.,0,1],[0,0,10.4]])
    cached=CommonSurfaceEvaluator(xyz,np.array([1,2]),np.array([7,8]))
    original=cached.projector.project
    calls=[]
    def count(*args,**kwargs):
        calls.append(1);return original(*args,**kwargs)
    cached.projector.project=count
    for radius in (.25,.5,1.):
        p["protocol"]=replace(p["protocol"],max_projection_distance_m=radius)
        actual=cached.evaluate(**p,semantic_mapping=lambda labels:labels)
        expected=evaluate_surface_packet(surface_xyz=xyz,surface_semantic=np.array([1,2]),surface_instance=np.array([7,8]),**p)
        assert actual==expected
    assert len(calls)==1
    p["query_xyz"][0,0]=100
    cached.evaluate(**p)
    assert len(calls)==2


def test_cached_distance_does_not_round_outside_point_onto_radius_boundary():
    p=packet();p.pop("prediction_semantic");p.pop("prediction_instance")
    p["query_xyz"]=np.array([[.3,.4,0]]*5)
    cached=CommonSurfaceEvaluator(np.zeros((1,3)),np.array([1]),np.array([7]))
    result=cached.evaluate(**p)
    # float32 input XYZ have norm > .5 in float64; that distance rounds to
    # exactly .5 in float32. The original projector rejects them at radius .5.
    assert result["scopes"]["all"]["semantic"]["unknown_prediction_fraction"]==1.
