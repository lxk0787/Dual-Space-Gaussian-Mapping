import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/evaluate-outdoor-residual-surface-dev.py"
)


def _module():
    spec = importlib.util.spec_from_file_location("residual_surface_evaluator", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(tmp_path):
    source = tmp_path / "source"
    source.mkdir(parents=True)
    (source / "raw_predictions").mkdir()
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "sequence": 8,
                "seed": 0,
                "selected_frames": list(range(100)),
                "failures": [],
            }
        )
    )
    (source / "resolved_config.json").write_text(
        json.dumps(
            {
                "condition": "v34 synthetic protocol fixture",
                "dataset": {"max_depth_m": 80.0},
                "evaluation": {
                    "official_max_distance_m": 0.5,
                    "findanything_max_depth_m": 10.0,
                },
                "gmmap": {
                    "surface_sample_spacing_m": 0.5,
                    "surface_extent_sigma": 2.0,
                    "surface_dominant_support": "native_parent",
                },
            }
        )
    )
    np.savez(
        source / "raw_predictions/gmmap.npz",
        xyz=np.empty((0, 3), np.float32),
        labels=np.empty(0, np.uint16),
        confidence=np.empty(0, np.float32),
        instance_ids=np.empty(0, np.uint32),
    )
    np.savez(
        source / "raw_predictions/gmmap_ellipsoids.npz",
        component_ids=np.empty(0, np.uint64),
        means=np.empty((0, 3), np.float32),
        covariances=np.empty((0, 3, 3), np.float32),
        is_free=np.empty(0, bool),
        semantic_labels=np.empty(0, np.uint16),
    )
    (source / "scene_metrics.json").write_text("{}")
    return source


def test_validate_source_accepts_only_locked_v34_dev_protocol(tmp_path):
    module = _module()
    source = _source(tmp_path)
    manifest, resolved = module.validate_source(source)
    assert manifest["selected_frames"] == list(range(100))
    assert resolved["dataset"]["max_depth_m"] == 80.0

    manifest["selected_frames"][-1] = 100
    (source / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exactly frames 0:100:1"):
        module.validate_source(source)

    source = _source(tmp_path / "failed")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["failures"] = [{"error": "preserved upstream failure"}]
    (source / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="non-empty failures"):
        module.validate_source(source)


def test_validate_source_rejects_distance_or_spacing_change(tmp_path):
    module = _module()
    source = _source(tmp_path)
    resolved = json.loads((source / "resolved_config.json").read_text())
    resolved["evaluation"]["official_max_distance_m"] = 0.51
    (source / "resolved_config.json").write_text(json.dumps(resolved))
    with pytest.raises(ValueError, match="locked v37 input"):
        module.validate_source(source)

    source = _source(tmp_path / "second")
    resolved = json.loads((source / "resolved_config.json").read_text())
    resolved["gmmap"]["surface_sample_spacing_m"] = 0.49
    (source / "resolved_config.json").write_text(json.dumps(resolved))
    with pytest.raises(ValueError, match="locked v37 input"):
        module.validate_source(source)


def test_cli_exposes_no_protocol_tuning_flags():
    module = _module()
    args = module.parse_args([])
    assert args.source_run == module.DEFAULT_SOURCE
    assert args.output_root == module.DEFAULT_OUTPUT_ROOT
    with pytest.raises(SystemExit):
        module.parse_args(["--max-distance-m", "0.6"])


def test_completed_output_and_overlapping_source_are_rejected(tmp_path):
    module = _module()
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (output / "manifest.json").write_text(json.dumps({"status": "complete"}))
    with pytest.raises(FileExistsError, match="completed run"):
        module.validate_output_destination(source, output)
    with pytest.raises(ValueError, match="must not overlap"):
        module.validate_output_destination(source, source / "nested")


def test_aggregate_protocol_sums_confusion_before_metrics(monkeypatch):
    module = _module()
    calls = []

    def fake_metrics(confusion, *, class_count):
        calls.append((confusion.copy(), class_count))
        return {"sum": int(confusion.sum())}

    import gmmapro.evaluation.semantic_kitti as evaluator

    monkeypatch.setattr(evaluator, "semantic_metrics_from_confusion", fake_metrics)
    first = np.zeros((3, 3), np.int64)
    second = np.zeros((3, 3), np.int64)
    first[0, 0] = 2
    second[2, 1] = 3
    result = module.aggregate_protocol(
        [{"confusion": first}, {"confusion": second}], class_count=2
    )
    assert result == {"sum": 5}
    assert calls[0][1] == 2
    assert np.array_equal(calls[0][0], first + second)


def test_fixed_class_metric_is_not_mislabeled_gt_present_mean():
    module = _module()
    summary = {
        "miou": 0.5,
        "mean_accuracy": 0.75,
        "class_iou": [0.5, 0.0, 0.25],
        "class_recall": [1.0, 0.0, 0.5],
    }
    result = module.add_fixed_class_metrics(summary, 3)
    assert result["gt_present_miou"] == 0.5
    assert result["fixed_class_miou"] == pytest.approx(0.25)
    assert result["fixed_class_mean_accuracy"] == pytest.approx(0.5)


def test_main_preserves_failure_record(tmp_path):
    module = _module()
    output = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        module.main(
            [
                "--source-run",
                str(tmp_path / "missing"),
                "--output-root",
                str(output),
            ]
        )
    failures = list((output / "seq08/seed-0/failures").glob("attempt-*.json"))
    assert len(failures) == 1
    record = json.loads(failures[0].read_text())
    assert record["status"] == "failed"
    assert record["error_type"] == "FileNotFoundError"
