import numpy as np

from gmmapro.evaluation import aggregate_scene_metrics, paired_scene_comparison


def test_scene_macro_aggregation_retains_failures_and_missing_cells():
    records = [
        {"scene": "a", "seed": 0, "status": "success", "metrics": {"ap50": 0.2}},
        {"scene": "a", "seed": 1, "status": "success", "metrics": {"ap50": 0.4}},
        {"scene": "a", "seed": 2, "status": "failed", "failure": {"stage": "map"}},
        {"scene": "b", "seed": 0, "status": "success", "metrics": {"ap50": 0.8}},
        {"scene": "b", "seed": 1, "status": "success", "metrics": {"ap50": 1.0}},
    ]
    result = aggregate_scene_metrics(records, ["a", "b"], [0, 1, 2])
    assert not result["complete"]
    assert result["successful_cells"] == 4
    assert len(result["failures"]) == 2
    np.testing.assert_allclose(result["per_scene"]["a"]["metrics"]["ap50"]["mean"], 0.3)
    np.testing.assert_allclose(result["aggregate"]["ap50"]["macro_mean"], 0.6)
    assert result["aggregate"]["ap50"]["num_scenes"] == 2


def test_paired_comparison_uses_scene_means():
    baseline = aggregate_scene_metrics(
        [
            {"scene": scene, "seed": seed, "metrics": {"ap50": value}}
            for scene, value in (("a", 0.2), ("b", 0.5))
            for seed in (0, 1, 2)
        ],
        ["a", "b"],
    )
    candidate = aggregate_scene_metrics(
        [
            {"scene": scene, "seed": seed, "metrics": {"ap50": value}}
            for scene, value in (("a", 0.4), ("b", 0.6))
            for seed in (0, 1, 2)
        ],
        ["a", "b"],
    )
    comparison = paired_scene_comparison(candidate, baseline, "ap50")
    np.testing.assert_allclose(
        comparison["candidate_minus_baseline"]["mean"], 0.15
    )
    assert comparison["num_paired_scenes"] == 2
