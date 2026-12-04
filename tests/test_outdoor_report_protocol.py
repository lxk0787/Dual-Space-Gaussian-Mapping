"""Reporting must not turn F1 or conditional accuracy into AP or mAcc."""
import importlib.util
from pathlib import Path

import numpy as np


def report_module():
    path = Path(__file__).parents[1] / "scripts/generate-semantickitti-public-report.py"
    spec = importlib.util.spec_from_file_location("outdoor_public_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_official_fixed_class_mean_and_three_accuracy_definitions():
    extract = report_module().extract_metrics
    payload = {
        "semantic_official": {
            "miou": 0.4, "class_iou": [0.4] * 10 + [0.0] * 9,
            "mean_accuracy": 0.5, "accuracy": 0.3,
        },
        "official_api": {"scores": {"semantic": {
            "iou_mean": 4.0 / 19, "accuracy_mean": 0.8,
        }}},
        "instance_official_scan_macro": {"one_to_one_f1_50": 0.25},
    }
    metrics = extract(payload)
    assert metrics["official_semantic_macc"] == 0.5
    assert metrics["official_semantic_accuracy"] == 0.3
    assert metrics["official_api_conditional_accuracy"] == 0.8
    assert metrics["official_semantic_miou"] == 4.0 / 19
    assert metrics["semantic_present_class_miou_diagnostic"] == 0.4
    assert metrics["official_instance_f1_50"] == 0.25
    assert not any("ap50" in key for key in metrics)
    del payload["official_api"]
    assert np.isclose(extract(payload)["official_semantic_miou"], 4.0 / 19)


def test_missing_fixed19_data_is_not_silently_present_class_headline():
    metrics = report_module().extract_metrics({"semantic_official": {"miou": 0.8}})
    assert "official_semantic_miou" not in metrics
    assert metrics["semantic_present_class_miou_diagnostic"] == 0.8


def test_paired_gaps_reject_short_dev_against_full_sequence():
    rows = [
        {"method": "gmmap", "sequence": "08", "metrics": {"iou": 0.5},
         "evaluation_frames": {"count": 100, "frame_ids_sha256": "short"}},
        {"method": "rayfronts", "sequence": "08", "metrics": {"iou": 0.3},
         "evaluation_frames": {"count": 4071, "frame_ids_sha256": "full"}},
    ]
    result = report_module().paired_gaps(rows)["gmmap"]
    assert result["paired_sequences"] == []
    assert result["excluded_frame_mismatch_or_missing"] == ["08"]
    assert result["metrics"] == {}
