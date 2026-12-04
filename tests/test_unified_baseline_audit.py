import importlib.util
import json
from pathlib import Path
from typing import Optional


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit-unified-baseline-matrix.py"
SPEC = importlib.util.spec_from_file_location("unified_baseline_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write_metrics(
    path: Path, *, predicted: int, source_predicted: Optional[int] = None
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "success",
        "metrics": {"num_pred_instances": predicted},
    }
    if source_predicted is not None:
        payload["source_metrics"] = {"num_pred_instances": source_predicted}
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_ovi_baseline_validator_rejects_mixed_commit_and_empty_output(tmp_path: Path):
    metrics = tmp_path / "scene_metrics.json"
    manifest = tmp_path / "manifest" / "git-OVI-MAP.txt"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(f"head={MODULE.OVI_BASELINE_COMMIT}\n", encoding="utf-8")
    _write_metrics(metrics, predicted=4)
    assert MODULE.validate_ovi_baseline_artifact(metrics) is None

    manifest.write_text("head=wrong\n", encoding="utf-8")
    assert "identity mismatch" in MODULE.validate_ovi_baseline_artifact(metrics)
    manifest.write_text(f"head={MODULE.OVI_BASELINE_COMMIT}\n", encoding="utf-8")
    _write_metrics(metrics, predicted=0)
    assert "no predicted foreground" in MODULE.validate_ovi_baseline_artifact(metrics)


def test_oracle_validator_rejects_degenerate_source_or_decode(tmp_path: Path):
    metrics = tmp_path / "metrics.json"
    _write_metrics(metrics, predicted=4, source_predicted=5)
    assert MODULE.validate_ovi_label_oracle_artifact(metrics) is None

    _write_metrics(metrics, predicted=4, source_predicted=0)
    assert "frozen OVI source" in MODULE.validate_ovi_label_oracle_artifact(metrics)
    _write_metrics(metrics, predicted=0, source_predicted=5)
    assert "oracle decode" in MODULE.validate_ovi_label_oracle_artifact(metrics)


def test_old_causal_candidates_include_shared_gpu_recovery_root():
    candidates = MODULE.replica_candidates("old_causal_gmmap", "office4", 1)
    assert any("recovered-gpu1" in str(path) for path in candidates)


def test_old_causal_candidates_include_parallel_gpu0_slots():
    candidates = MODULE.replica_candidates("old_causal_gmmap", "room2", 2)
    rendered = [str(path) for path in candidates]
    assert any("recovered-gpu0-slot2" in path for path in rendered)
    assert any("recovered-gpu0-slot3" in path for path in rendered)


def test_corrected_ovi_and_oracle_artifacts_precede_invalid_historical_leaf():
    ovi = MODULE.replica_candidates("ovi_tsdf", "office3", 2)
    assert "replica-ovi-c40-recovery" in str(ovi[0])
    oracle = MODULE.replica_oracle_candidates("office3", 2)
    assert "gmm-c40-recovery" in str(oracle[0])
