from pathlib import Path
import importlib.util
import json
import pytest


def _module():
    script = Path(__file__).parents[1] / "scripts/generate-kitti360-public9-report.py"
    spec = importlib.util.spec_from_file_location("kitti360_public9_report", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_extract_row_reads_official_static_results(tmp_path):
    module = _module()
    run = tmp_path / "seq0000" / "seed-0"
    semantic = run / "semantic.json"; instance = run / "instance.json"
    run.mkdir(parents=True)
    semantic.write_text(json.dumps({
        "averageScoreClasses": 0.3, "averageScoreCategories": 0.4,
        "averageScoreInstClasses": 0.2, "classScores": {"road": 0.7},
    }), encoding="utf-8")
    instance.write_text(json.dumps({"averages": {"allAp": 0.1, "allAp25%": 0.5, "allAp50%": 0.25}}), encoding="utf-8")
    (run / "scene_metrics.json").write_text(json.dumps({"gmmap": {
        "official_eval_by_kind": {"static": {
            "semantic_eval": {"result": str(semantic)},
            "instance_eval": {"result": str(instance)},
        }}, "timing_s": {"mean": 0.2, "p95": 0.4},
    }}), encoding="utf-8")
    (run / "summary.json").write_text(
        json.dumps({"peak_rss_kib": 1024}), encoding="utf-8"
    )

    row = module.extract_row(run, 0, "gmmap", "static")

    assert row["metrics"]["semantic_miou"] == 0.3
    assert row["metrics"]["instance_ap50"] == 0.25
    assert row["class_iou"] == {"road": 0.7}
    assert row["metrics"]["peak_rss_bytes"] == 1024 * 1024


def test_aggregate_keeps_static_and_dynamic_separate():
    module = _module()
    rows = [
        {"method": "gmmap", "kind": "static", "sequence": "0000", "metrics": {"semantic_miou": 0.4}},
        {"method": "gmmap", "kind": "dynamic", "sequence": "0000", "metrics": {"semantic_miou": 0.1}},
    ]

    result = module.aggregate(rows)["gmmap"]

    assert result["static"]["metrics"]["semantic_miou"]["macro_mean"] == 0.4
    assert result["dynamic"]["metrics"]["semantic_miou"]["macro_mean"] == 0.1


def test_paired_gaps_are_drive_paired_and_keep_kinds_separate():
    module = _module()
    rows = []
    for kind, gmmap, voxel in (("static", (0.4, 0.5), (0.3, 0.4)),
                               ("dynamic", (0.2, 0.1), (0.1, 0.3))):
        for sequence, candidate, reference in zip(("0000", "0002"), gmmap, voxel):
            rows += [
                {"method": "gmmap", "kind": kind, "sequence": sequence,
                 "metrics": {"semantic_miou": candidate},
                 "class_iou": {"road": candidate}},
                {"method": "semantic_voxel", "kind": kind, "sequence": sequence,
                 "metrics": {"semantic_miou": reference},
                 "class_iou": {"road": reference}},
            ]

    gaps = module.paired_gaps(rows)["by_kind"]

    assert gaps["static"]["metrics"]["semantic_miou"]["macro_mean_delta"] == 0.1
    assert gaps["dynamic"]["metrics"]["semantic_miou"]["macro_mean_delta"] == pytest.approx(-0.05)
    assert gaps["static"]["class_iou"]["road"]["scene_wise_delta"] == {
        "0000": pytest.approx(0.1), "0002": pytest.approx(0.1),
    }
