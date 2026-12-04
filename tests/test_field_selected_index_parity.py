import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run-field-selected-index-parity.py"
SPEC = importlib.util.spec_from_file_location("field_selected_index_parity", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def field(engine="native", stage="R"):
    return dict(stage=stage, device="cpu", support_engine=engine,
                diffusion_lambda=0.1, support_threads=4)


def test_selection_is_strictly_accepted_r():
    runner.validate_selection(dict(status="frozen", accepted=True, variant="R",
                                   stage="R", diffusion_lambda=0.1))
    for change in (dict(variant="F"), dict(stage="F"), dict(accepted=False),
                   dict(status="running"), dict(diffusion_lambda=0.3)):
        value = dict(status="frozen", accepted=True, variant="R", stage="R",
                     diffusion_lambda=0.1)
        value.update(change)
        with pytest.raises(ValueError):
            runner.validate_selection(value)


def test_only_support_engine_may_change():
    runner.only_engine_difference(field(), field("native_incremental"))
    changed = field("native_incremental")
    changed["support_threads"] = 2
    with pytest.raises(ValueError, match="non-performance"):
        runner.only_engine_difference(field(), changed)
    with pytest.raises(ValueError, match="native_incremental"):
        runner.only_engine_difference(field(), field("native"))


def test_replay_command_is_r_only_and_never_scores_or_transfers(tmp_path):
    context = dict(runner="/work/scripts/run-outdoor-field-candidate.py",
                   config="/work/config.json", scenes={
                       "kitti360-0000": dict(dataset="kitti360", capture="/capture",
                                             cache="/capture/replay",
                                             reference="/reference/replay-R")})
    command = runner.replay_command(context, "kitti360-0000", tmp_path / "candidate")
    assert command[command.index("--stage") + 1] == "R"
    assert command[command.index("--mode") + 1] == "replay"
    assert command[command.index("--reference") + 1] == "/capture"
    assert context["scenes"]["kitti360-0000"]["reference"].endswith("replay-R")
    assert not {"F", "score", "transfer", "online", "capture"}.intersection(command)


def test_exact_proof_requires_frame_and_all_surface_arrays(tmp_path):
    proof = tmp_path / "proof.json"
    runner.atomic_json(proof, dict(status="passed", every_frame_labels_exact=True,
        surface_exact={key: True for key in ("xyz", "labels", "confidence", "instance_ids")}))
    runner.validate_proof(proof)
    value = runner.read(proof)
    value["surface_exact"]["instance_ids"] = False
    runner.atomic_json(proof, value)
    with pytest.raises(RuntimeError, match="not exact"):
        runner.validate_proof(proof)


def test_pid_birth_tick_and_command_prevent_reuse():
    receipt = runner.process_receipt(os.getpid())
    assert runner.same_process(receipt)
    assert runner.same_process(dict(receipt, schema="metadata-does-not-change-identity"))
    assert not runner.same_process(dict(receipt, birth_tick=receipt["birth_tick"] + 1))
    assert not runner.same_process(dict(receipt, command=receipt["command"] + ["duplicate"]))


def test_dead_process_has_no_receipt():
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    assert runner.process_receipt(process.pid) is None


def test_controller_claim_rejects_same_live_pid_command_and_birth_tick(tmp_path):
    first = runner.claim_controller(tmp_path)
    receipt = runner.read(tmp_path / "controller.json")
    assert receipt["pid"] == os.getpid()
    assert runner.same_process(receipt)
    first.close()
    with pytest.raises(RuntimeError, match="still running"):
        runner.claim_controller(tmp_path)


def test_cpu_only_environment_has_worktree_pythonpath(tmp_path):
    env = runner.controller_environment(tmp_path)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert {env[key] for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")} == {"1"}


def test_detached_command_preserves_explicit_roots_and_drops_detach(tmp_path):
    class Args:
        source_root = tmp_path / "source"
        worktree = tmp_path / "worktree"
        output = tmp_path / "new-output"
    command = runner.detached_command(Args, SCRIPT)
    assert "--_detached-child" in command
    assert "--detach" not in command
    assert command[command.index("--source-root") + 1] == str(Args.source_root.resolve())
    assert command[command.index("--worktree") + 1] == str(Args.worktree.resolve())
    assert command[command.index("--output") + 1] == str(Args.output.resolve())
