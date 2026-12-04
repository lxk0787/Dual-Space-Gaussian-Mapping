"""Publication transforms must not make incomplete comparisons look complete."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def report():
    path = Path(__file__).resolve().parents[1] / "scripts/build-paper-experiments.py"
    spec = importlib.util.spec_from_file_location("paper_experiments", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_undefined_full_cohort_never_falls_back(report):
    value = {"full_cohort": None, "available_case": {"mean": .99}}
    assert report.stats(value)["mean"] is None


def test_preserve_current_scene_standard_deviation(report):
    result = report.stats({"full_cohort": {"mean": .4, "scene_std": .12, "ci95": [.3, .5]}})
    assert result == {"mean": .4, "std": .12, "ci95": [.3, .5], "reason": ""}


def test_missing_required_cells_not_zero_or_available_mean(report):
    assert report.stats({"macro_mean": .9, "missing_cells": ["room0"]})["mean"] is None
    assert report.strict_mean([.1, None, .3]) is None
    assert report.strict_mean([]) is None
    assert report.strict_mean([.1, .3]) == pytest.approx(.2)
    assert report.finite(False) is False
    assert report.finite(float("nan")) is False


def test_protocol_dimensions_and_cohort_cannot_be_mixed(report):
    a = dict(dataset="kitti360", vocabulary="native", radius_m=.5, range="all")
    assert report.protocol(a) != report.protocol(dict(a, radius_m=2.))
    assert report.protocol(a) != report.protocol(dict(a, vocabulary="common13"))
    assert report.protocol(a) != report.protocol(dict(a, cohort="GT-positive10"))
    with pytest.raises(ValueError, match="mixed comparison protocols"):
        report.scalar_groups(None, [a, dict(a, radius_m=2.)], "invalid")


def test_metric_chunks_include_every_metric_once(report):
    keys = [k for group in report.METRIC_GROUPS for k in group] + ["extra_metric"]
    flat = [k for chunk in report.metric_chunks(keys) for k in chunk]
    assert sorted(flat) == sorted(keys)
    assert all(len(chunk) <= 7 for chunk in report.metric_chunks(keys))


def test_main_tables_exclude_duplicate_versions_and_oracles(report):
    base = dict(dataset="replica", identity="native", range="all", radius_m=.05, vocabulary="Replica51")
    assert report.primary_system(dict(base, method="converged"))
    for method in ["indoor_online_v25", "indoor_online_v7", "ovi_label_gmm_oracle", "old_causal_gmmap"]:
        assert not report.primary_system(dict(base, method=method))


def test_outdoor_identity_adapter_not_counted_twice(report):
    base = dict(dataset="kitti360", vocabulary="native", radius_m=.5, range="all")
    assert report.primary_system(dict(base, method="converged", identity="native"))
    assert not report.primary_system(dict(base, method="converged", identity="cc26"))
    assert report.primary_system(dict(base, method="RayFronts", identity="cc26"))


def test_tiny_nonzero_error_is_not_formatted_as_zero(report):
    assert report.fmt(6.325e-7) == "6.325e-07"
    assert report.fmt(10049340) == "10049340"
    assert report.fmt(None) == "N/A"


def test_navigation_scene_macro_not_success_query_weighted(report):
    row = {"arc_length_m_mean": 30., "query_p95_s": 3.,
           "scene_statistics": {"arc_length_m_mean": {"mean": 36.},
                                "query_p95_s": {"mean": 2.}}}
    assert report.nav_value(row, "arc_length_m_mean") == 36.
    assert report.nav_value(row, "query_p95_s") == 3.
    assert report.nav_value({}, "arc_length_m_mean") is None
