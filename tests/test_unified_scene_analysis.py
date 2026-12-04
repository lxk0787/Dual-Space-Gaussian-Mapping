import importlib.util
from pathlib import Path

import numpy as np

from gmmapro.evaluation.gmm_compression import fragmentation_merge_diagnostics


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate-unified-scene-analysis.py"
SPEC = importlib.util.spec_from_file_location("unified_scene_analysis", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_scene_average_ignores_failed_cells_and_missing_metrics():
    cells = [
        {"method": "m", "scene": "s", "status": "success", "metrics": {"a": 0.2, "b": None}},
        {"method": "m", "scene": "s", "status": "success", "metrics": {"a": 0.4, "b": 0.7}},
        {"method": "m", "scene": "s", "status": "failed", "metrics": {"a": 1.0, "b": 1.0}},
    ]
    result = MODULE.scene_average(cells)[("m", "s")]
    assert np.isclose(result["a"], 0.3)
    assert np.isclose(result["b"], 0.7)


def test_metric_delta_flips_error_direction():
    assert np.isclose(MODULE.metric_delta({"instance_ap50": 0.6}, {"instance_ap50": 0.5}, "instance_ap50"), 0.1)
    assert np.isclose(MODULE.metric_delta({"merge_error": 0.1}, {"merge_error": 0.3}, "merge_error"), 0.2)


def test_fast_diagnostics_matches_expected_contingency():
    gt = np.asarray([1, 1, 1, 1, 2, 2, 2, 0], dtype=np.uint32)
    pred = np.asarray([3, 3, 4, 0, 4, 4, 4, 9], dtype=np.uint32)
    result = MODULE._fast_fragmentation_merge(gt, pred)
    assert np.isclose(result["foreground_unlabeled_fraction"], 1 / 7)
    assert np.isclose(result["fragmentation_error"], 1 - 5 / 6)
    assert np.isclose(result["merge_error"], 1 - 5 / 6)


def test_fast_diagnostics_matches_official_implementation():
    generator = np.random.default_rng(7)
    gt = generator.integers(0, 12, size=5000, dtype=np.uint32)
    pred = generator.integers(0, 15, size=5000, dtype=np.uint32)
    fast = MODULE._fast_fragmentation_merge(gt, pred)
    reference = fragmentation_merge_diagnostics(gt, pred)
    for key in (
        "foreground_unlabeled_fraction",
        "fragmentation_error",
        "merge_error",
        "fragment_excess_parts",
        "merge_excess_targets",
        "fragmented_gt_instances",
        "merged_pred_instances",
    ):
        assert np.isclose(fast[key], reference[key])
