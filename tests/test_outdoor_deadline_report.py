import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "deadline_report", Path(__file__).parents[1]/"scripts/report-outdoor-deadline.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


def test_gate_does_not_hide_instance_regression_behind_semantics():
    reference=dict(semantic_miou=.2,semantic_fmiou=.5,instance_ap25=.4,instance_ap50=.2,instance_ap75=.01)
    candidate=dict(reference,semantic_miou=.3,instance_ap50=.199)
    gate=REPORT.gate_delta(candidate,reference,"kitti360")
    assert not gate["passed"] and not gate["instance_gate"]
    assert gate["delta"]["instance_ap50"]==pytest.approx(-.001)


def test_gate_sk_is_f1_not_ap_and_tartan_instance_is_unavailable():
    reference=dict(semantic_miou=.2,semantic_fmiou=.5,instance={
        "matched_instance_miou":.4,"one_to_one_f1_25":.5,"one_to_one_f1_50":.4})
    gate=REPORT.gate_delta(reference,reference,"semantickitti")
    assert gate["passed"] and "instance_ap50" not in gate["delta"]
    gate=REPORT.gate_delta(reference,reference,"tartanground")
    assert gate["passed"] and gate["instance_gate"] is None
    assert not REPORT.gate_delta(dict(reference,semantic_fmiou=.489),reference,"tartanground")["passed"]
    assert not REPORT.gate_delta(dict(reference,semantic_miou=.19999),reference,"tartanground")["passed"]


def test_validate_rejects_incomplete_or_mismatched_frames_before_reading_predictions(tmp_path):
    import json
    run=tmp_path/"new";base=tmp_path/"base";run.mkdir();base.mkdir()
    original=dict(selected_frames=[0,11],failures=[])
    (base/"manifest.json").write_text(json.dumps(original))
    for manifest in (dict(original,selected_frames=[0]),dict(original,failures=["failed"]),dict(original,selected_frames=[0,12])):
        (run/"manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError,match="frames"):
            REPORT.validate_pair(run,base,"U8",2)


def test_semantickitti_class_order_uses_names_not_rayfronts_order():
    row=dict(scene="semantickitti_08",metrics=dict(per_class_iou=list(range(19))))
    assert REPORT.class_values(row,["traffic-sign","car","other-ground"])==[18,0,11]
