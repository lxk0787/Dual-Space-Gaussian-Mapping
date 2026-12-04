"""CPU-only invariants for the combined evidence report; no PDF deps needed."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("results_pdf", ROOT / "scripts/build-indoor-outdoor-results-pdf.py")
pdf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pdf)


def test_missing_full_cohort_cannot_fall_back_to_available_case():
    assert pdf.stat_mean({"full_cohort": None, "available_case": {"mean": .9}}) is None
    assert pdf.normalized_stats({"full_cohort": None, "available_case": {"mean": .9}}) == (None, None, None)


def test_missing_seed_cannot_be_silently_dropped():
    assert pdf.strict_average([.4, None, .8]) is None
    assert pdf.strict_average([]) is None
    assert pdf.strict_average([.4, .5, .6]) == .5


def test_ap_and_frequency_weighted_metrics_are_not_renamed_as_same_task():
    assert pdf.LABELS["instance_ap50"] == "mP50*"
    assert pdf.LABELS["ap50"] == "AP50"
    assert pdf.LABELS["semantic_fmiou"] == "S-fIoU"
    assert pdf.fmt(None) == "N/A"
    assert pdf.fmt(0) == "0.0000"


def test_indoor_full_scene_sets_and_ovo_supplement():
    _, groups = pdf.agg_indoor(pdf.Evidence())
    assert len(groups[0][1]["indoor_online_v25"]["per_scene"]) == 8
    assert len(groups[1][1]["indoor_online_v25"]["per_scene"]) == 18
    assert groups[1][1]["ovo_adapted"]["successful_cells"] == 18
    assert abs(pdf.stat_mean(groups[0][1]["indoor_online_v25"]["aggregate"]["semantic_miou"]) - .2995) < .0001


def test_outdoor_full_scope_retains_undefined_instance_ap():
    data = pdf.Evidence().read(pdf.OUTDOOR + "/aggregate_primary.json")
    assert len(data) == 80
    selected = next(x for x in data if x["dataset"] == "semantickitti" and x["method"] == "selected" and x["identity"] == "native" and x["range"] == "all")
    assert pdf.outdoor_scalar(selected)["ap50"] is None
    assert abs(pdf.outdoor_scalar(selected)["semantic_miou"] - .266599) < 1e-6
    supplement = pdf.Evidence().read(pdf.OUTDOOR + "/gt_positive_instance_supplement.json")
    selected = next(x for x in supplement if x["dataset"] == "semantickitti" and x["method"] == "selected" and x["identity"] == "native")
    assert abs(pdf.outdoor_scalar(selected)["ap50"] - .550826) < 1e-6


def test_pdf_declared_scope_excludes_missing_findanything_full_cohort():
    data = pdf.Evidence().read(pdf.OUTDOOR + "/aggregate_primary.json")
    assert "FindAnything" not in {r["method"] for r in data}
    scenes = pdf.Evidence().read(pdf.OUTDOOR + "/scene_wise_primary.json")
    assert len({r["scene"] for r in scenes}) == 20
    assert {r["seed"] for r in scenes} == {0, 1, 2}
