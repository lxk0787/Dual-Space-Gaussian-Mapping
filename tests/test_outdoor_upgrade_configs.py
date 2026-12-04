from pathlib import Path

import pytest

from gmmapro.outdoor.config import load_extended_benchmark_json


ROOT = Path(__file__).resolve().parents[1] / "configs/benchmark"


@pytest.mark.parametrize("base,candidate", [
    ("semantickitti_outdoor_v30_compact_organized_dev.json", "semantickitti_outdoor_v33_range_evidence_dev.json"),
    ("semantickitti_outdoor_v30_lightweight_compact_dev.json", "semantickitti_outdoor_v33_lightweight_range_evidence_dev.json"),
])
def test_range_ablation_changes_only_camera_lift_limit_not_evaluation(base, candidate):
    original = load_extended_benchmark_json(ROOT / base)
    upgraded = load_extended_benchmark_json(ROOT / candidate)
    assert original["dataset"]["max_depth_m"] == 10.0
    assert upgraded["dataset"]["max_depth_m"] == 80.0
    assert upgraded["dataset"]["depth_source"] == "lidar"
    assert upgraded["gmmap"] == original["gmmap"]
    assert upgraded.get("evaluation") == original.get("evaluation")
    for payload in (original, upgraded):
        payload.pop("condition", None)
        payload.pop("protocol", None)
        payload.pop("extends", None)
    upgraded["dataset"]["max_depth_m"] = original["dataset"]["max_depth_m"]
    assert upgraded == original
