from pathlib import Path
import importlib.util
import json


def _report_module():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/generate-semantickitti-public-report.py"
    )
    spec = importlib.util.spec_from_file_location("semkitti_report", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_separate_voxel_recovery_root_does_not_duplicate_gmmap(tmp_path):
    module = _report_module()
    run = tmp_path / "seq08" / "seed-0"
    run.mkdir(parents=True)
    (run / "scene_metrics.json").write_text(
        json.dumps({
            "semantic_voxel": {"semantic_official": {"miou": 0.2, "class_iou": [0.2] * 19}},
            "gmmap": {"semantic_official": {"miou": 0.3, "class_iou": [0.3] * 19}},
        }),
        encoding="utf-8",
    )
    (run / "manifest.json").write_text(
        json.dumps({"selected_frames": [0], "failures": []}), encoding="utf-8"
    )
    (run / "resolved_config.json").write_text("{}", encoding="utf-8")
    prediction = run / "official_predictions/semantic_voxel/sequences/08/predictions"
    prediction.mkdir(parents=True)
    (prediction / "000000.label").write_bytes(b"prediction")

    rows, failures = module.collect_gmmap(
        tmp_path, tmp_path, "gmmap_v22",
        include_gmmap=False, include_voxel=True,
    )

    assert [(row["method"], row["sequence"]) for row in rows] == [
        ("semantic_voxel", "08")
    ]
    assert abs(rows[0]["metrics"]["official_semantic_miou"] - 0.2) < 1e-12
    assert all(item["sequence"] != "08" for item in failures)


def test_class_iou_accepts_shared_mapper_official_semantic_key():
    module = _report_module()
    scores = {f"iou_{name}": index / 20 for index, name in enumerate(module.CLASS_NAMES)}
    payload = {"official_api": {"scores": {"semantic": scores}}}

    assert module.class_iou(payload) == [
        index / 20 for index in range(len(module.CLASS_NAMES))
    ]


def test_paired_gaps_only_use_common_sequences():
    module = _report_module()
    rows = [
        {"method": "gmmap_v22", "sequence": "00", "metrics": {"m": 0.4}, "class_iou": [0.4] * 19},
        {"method": "gmmap_v22", "sequence": "01", "metrics": {"m": 0.9}, "class_iou": [0.9] * 19},
        {"method": "rayfronts", "sequence": "00", "metrics": {"m": 0.3}, "class_iou": [0.2] * 19},
    ]
    for row in rows:
        row["evaluation_frames"] = {"count": 1, "frame_ids_sha256": "same-frame-set"}

    gap = module.paired_gaps(rows)["gmmap_v22"]

    assert gap["paired_sequences"] == ["00"]
    assert abs(gap["metrics"]["m"]["macro_mean_delta"] - 0.1) < 1e-12
    assert all(abs(value - 0.2) < 1e-12 for value in gap["class_iou"]["macro_mean_delta"])


def test_dev_only_collection_does_not_report_unrun_heldout_as_failure(tmp_path):
    module = _report_module()
    run = tmp_path / "seq08" / "seed-0"
    run.mkdir(parents=True)
    (run / "scene_metrics.json").write_text(
        json.dumps({"gmmap": {"semantic_official": {"miou": 0.3}}}),
        encoding="utf-8",
    )

    rows, failures = module.collect_gmmap(
        tmp_path, tmp_path, "gmmap_v25", include_voxel=False,
        sequences=("08",),
    )

    assert [(row["method"], row["sequence"]) for row in rows] == [("gmmap_v25", "08")]
    assert [failure["reason"] for failure in failures] == ["missing manifest.json"]


def test_mapper_audit_requires_exact_official_prediction_count(tmp_path):
    module = _report_module()
    run = tmp_path / "seq08" / "seed-0"
    predictions = run / "official_predictions/gmmap/sequences/08/predictions"
    predictions.mkdir(parents=True)
    (run / "resolved_config.json").write_text("{}", encoding="utf-8")
    (run / "manifest.json").write_text(
        json.dumps({"selected_frames": [0, 1], "failures": []}), encoding="utf-8"
    )
    (run / "scene_metrics.json").write_text(
        json.dumps({"gmmap": {"official_api": {"commands": [{"returncode": 0}]}}}),
        encoding="utf-8",
    )
    (predictions / "000000.label").write_bytes(b"prediction")

    failures = module.audit_mapper_run(run, "08", "gmmap")

    assert failures == [{
        "reason": "official prediction count mismatch", "run": str(run),
        "method": "gmmap", "selected_frames": 2, "official_predictions": 1,
    }]


def test_nonzero_returncodes_are_found_recursively():
    module = _report_module()

    failures = module.nonzero_returncodes({"semantic": [{"returncode": 0}, {"returncode": 3}]})

    assert failures == [{"path": "root.semantic[1]", "returncode": 3}]
