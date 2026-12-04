import hashlib
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def test_preserve_execution_audits_copies_and_hashes_attempts(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "generate-scannet-dual-protocol-report.py")
    )
    source = tmp_path / "attempt.json"
    source.write_text(json.dumps({"failures": [{"stage": "preflight"}]}))
    output = tmp_path / "report"

    records = module["preserve_execution_audits"]([source], output)

    assert records == [{
        "source": str(source.resolve()),
        "preserved_as": "execution_audits/00_attempt.json",
        "status": "preserved",
        "bytes": len(source.read_bytes()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }]
    assert (output / records[0]["preserved_as"]).read_bytes() == source.read_bytes()
    assert json.loads((output / "execution_audits.json").read_text())["records"] == records


def test_preserve_execution_audits_records_missing_source(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "generate-scannet-dual-protocol-report.py")
    )
    missing = tmp_path / "missing.json"

    records = module["preserve_execution_audits"]([missing], tmp_path / "report")

    assert records[0]["status"] == "missing"
    assert records[0]["source"] == str(missing.resolve())


def test_collect_ovi_can_isolate_method_specific_roots(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "generate-scannet-dual-protocol-report.py")
    )
    for method in ("ovi_tsdf", "gmmap_ovi_instance_gmm"):
        run = tmp_path / method / "scene0011_00" / "seed-0"
        run.mkdir(parents=True)
        (run / "scene_metrics.json").write_text(json.dumps({
            "status": "success", "metrics": {"instance_miou": 0.5}
        }))

    baseline = module["collect_ovi"]([tmp_path], methods=("ovi_tsdf",))
    gmmap = module["collect_ovi"](
        [tmp_path], methods=("gmmap_ovi_instance_gmm",)
    )

    assert set(baseline) == {("ovi_tsdf", "scene0011_00", 0)}
    assert set(gmmap) == {("gmmap_ovi_instance_gmm", "scene0011_00", 0)}


def test_artifact_integrity_requires_raw_predictions_and_manifests(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "generate-scannet-dual-protocol-report.py")
    )
    run = tmp_path / "run"
    run.mkdir()
    audit = module["audit_ovi_run_artifacts"](run, "ovi_tsdf")
    assert audit["status"] == "incomplete"
    assert "predictions/*.npy" in audit["missing"]
    assert "serialized_map/map.ovi_tsdf" in audit["missing"]

    required = module["OVI_REQUIRED_ARTIFACTS"]
    for name in required + (
        "serialized_map/map.ovi_tsdf",
        "serialized_map/object_table.npz",
        "predictions/000000.npy",
    ):
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = b"head=deadbeef\n" if name.startswith("manifest/git-") else b"x"
        path.write_bytes(payload)
    audit = module["audit_ovi_run_artifacts"](run, "ovi_tsdf")
    assert audit["status"] == "complete"
    assert audit["prediction_files"] == 1
    assert audit["source_commits"] == {
        "OVI-MAP": "deadbeef", "GMMap": "deadbeef"
    }


def test_semantic_class_summary_uses_only_matched_cells():
    module = runpy.run_path(
        str(ROOT / "scripts" / "generate-scannet-dual-protocol-report.py")
    )
    records = {
        ("ovi_tsdf", "scene0011_00", 0): {
            "status": "success", "semantic_per_class": {"chair": {"iou": .4}}
        },
        ("gmmap_ovi_instance_gmm", "scene0011_00", 0): {
            "status": "success", "semantic_per_class": {"chair": {"iou": .5}}
        },
        ("ovi_tsdf", "scene0011_00", 1): {
            "status": "success", "semantic_per_class": {"chair": {"iou": .9}}
        },
    }
    row = module["semantic_class_summary"](records)["classes"]["chair"]
    assert row == {
        "paired_cells": 1,
        "ovi_mean": .4,
        "gmmap_mean": .5,
        "gmmap_minus_ovi": .1 - 2.7755575615628914e-17,
    }


def test_timing_means_reads_selected_frame_breakdown(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "generate-scannet-dual-protocol-report.py")
    )
    (tmp_path / "timing_per_frame.csv").write_text(
        "frame_id,latency_s,integration_s,raycast_s,vlm_s\n"
        "0,2,0.2,1.0,0.5\n10,4,0.4,2.0,0.7\n"
    )
    assert module["timing_means"](tmp_path) == {
        "latency_mean_s": 3.0,
        "integration_mean_s": .30000000000000004,
        "raycast_mean_s": 1.5,
        "vlm_mean_s": .6,
    }


def test_ellipsoid_renderer_is_process_isolated(tmp_path, monkeypatch):
    module = runpy.run_path(
        str(Path(__file__).parents[1]
            / "scripts/generate-scannet-dual-protocol-report.py"),
        run_name="report_module",
    )
    calls = []

    def fake_run(command, check):
        calls.append((command, check))
        result = Path(command[command.index("--result") + 1])
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text('{"status": "success", "occupied": 3}\n')

        class Completed:
            returncode = 0

        return Completed()

    monkeypatch.setattr(module["subprocess"], "run", fake_run)
    result = module["render_ellipsoid_isolated"](
        "scene0000_00", tmp_path / "run", tmp_path / "report"
    )
    assert result == {"status": "success", "occupied": 3}
    assert calls[0][1] is False
    assert "--scene" in calls[0][0]


def test_ellipsoid_renderer_reports_worker_failure(tmp_path, monkeypatch):
    module = runpy.run_path(
        str(Path(__file__).parents[1]
            / "scripts/generate-scannet-dual-protocol-report.py"),
        run_name="report_module",
    )

    class Completed:
        returncode = 9

    monkeypatch.setattr(
        module["subprocess"], "run", lambda command, check: Completed()
    )
    result = module["render_ellipsoid_isolated"](
        "scene0000_00", tmp_path / "run", tmp_path / "report"
    )
    assert result["status"] == "failed"
    assert "returned 9" in result["reason"]
