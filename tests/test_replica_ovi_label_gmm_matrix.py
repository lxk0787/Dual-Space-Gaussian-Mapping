import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run-replica-ovi-label-gmm-matrix.py"
SPEC = importlib.util.spec_from_file_location("replica_ovi_label_gmm_matrix", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_ovi_leaf_accepts_both_frozen_layouts(tmp_path):
    nested = tmp_path / "office0/ovi_tsdf/office0/seed-0"
    nested.mkdir(parents=True)
    (nested / "scene_metrics.json").write_text("{}")
    assert MODULE.ovi_leaf(tmp_path, "office0", 0) == nested

    flat = tmp_path / "ovi_tsdf/room0/seed-2"
    flat.mkdir(parents=True)
    (flat / "scene_metrics.json").write_text("{}")
    assert MODULE.ovi_leaf(tmp_path, "room0", 2) == flat


def test_oracle_command_freezes_representation_protocol(tmp_path):
    command = MODULE.oracle_command(
        scene="office3",
        seed=2,
        source=tmp_path / "source.ply",
        leaf=tmp_path / "leaf",
        output=tmp_path / "output",
    )
    joined = " ".join(command)
    assert "--budgets 2048" in joined
    assert "--score-mode mahalanobis_support" in joined
    assert "--support-sigma 3.0" in joined
    assert "--device cuda:0" in joined
    assert "--allow-source-subset" in command


def test_oracle_environment_sets_deterministic_cublas_workspace(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    environment = MODULE.oracle_environment(3)
    assert environment["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert environment["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert environment["PYTHONPATH"].endswith("/src")


def test_invocation_summaries_are_gpu_and_pid_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE.time, "strftime", lambda *_args: "20260815T102100Z")
    first = MODULE.invocation_summary_path(tmp_path, 0, pid=123)
    second = MODULE.invocation_summary_path(tmp_path, 3, pid=456)
    assert first != second
    assert first.name == "20260815T102100Z-gpu-0-pid-123.json"
    assert second.name == "20260815T102100Z-gpu-3-pid-456.json"
    assert first.parent == tmp_path / "job_summaries"
