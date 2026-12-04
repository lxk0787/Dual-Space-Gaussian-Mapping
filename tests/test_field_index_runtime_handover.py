import importlib.util
import os
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import field_index_runtime_handover_lib as lib

SPEC = importlib.util.spec_from_file_location(
    "field_index_runtime_handover", SCRIPTS / "run-field-index-runtime-handover.py")
scheduler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scheduler)
WORKER_SPEC = importlib.util.spec_from_file_location(
    "field_index_v2_transfer_worker", SCRIPTS / "run-field-index-v2-transfer-worker.py")
worker = importlib.util.module_from_spec(WORKER_SPEC)
WORKER_SPEC.loader.exec_module(worker)


def transfer(name="map-kitti360-0002-s0", scene="kitti360-0002", seed=0):
    return dict(id=name, operation="transfer", scene=scene, needs=["parity"],
                resource="gpu", params={"seed": seed}, status="pending", attempts=[])


def gate_for(*tasks):
    return dict(worktree="/runs/gmmappro-field-index-v2",
                eligible_pending_transfers={task["id"]: lib.task_contract(task) for task in tasks},
                original_source_lock_sha256="v1", runtime_implementation_sha256="v2")


def test_dual_stage_gate_rejects_f_only_and_r_scope_or_runtime_mismatch():
    records = {key: dict(frames=10, source_replay_sha256="cache") for _, key in lib.SCENES}
    runtime = {"commit": lib.EXPECTED_COMMIT}
    lib.validate_dual_stage_parity({"F": records, "R": records},
                                   {"F": runtime, "R": runtime})
    with pytest.raises(ValueError, match="requires complete F"):
        lib.validate_dual_stage_parity({"F": records}, {"F": runtime})
    changed = {key: dict(value) for key, value in records.items()}
    changed["semantickitti-0008"]["frames"] = 9
    with pytest.raises(ValueError, match="scope mismatch"):
        lib.validate_dual_stage_parity({"F": records, "R": changed},
                                       {"F": runtime, "R": runtime})
    with pytest.raises(ValueError, match="different runtime"):
        lib.validate_dual_stage_parity({"F": records, "R": records},
            {"F": runtime, "R": {"commit": "other"}})


def test_proof_and_config_require_bit_exact_and_engine_only():
    manifest = dict(frames=10)
    proof = dict(status="passed", frames=10, every_frame_labels_exact=True,
                 surface_exact={key: True for key in lib.SURFACE_KEYS})
    lib.validate_proof(proof, manifest, manifest)
    proof["surface_exact"]["confidence"] = False
    with pytest.raises(ValueError, match="bit-exact"):
        lib.validate_proof(proof, manifest, manifest)
    reference = dict(stage="R", support_engine="native", support_threads=4)
    candidate = dict(stage="R", support_engine="native_incremental", support_threads=4)
    lib.only_engine_difference(reference, candidate)
    candidate["support_threads"] = 2
    with pytest.raises(ValueError, match="non-engine"):
        lib.only_engine_difference(reference, candidate)


def test_routing_switches_only_whitelisted_transfer_and_keeps_dev_seed0_v1():
    mapped = transfer()
    dev = transfer("map-kitti360-0000-s0", "kitti360-0000", 0)
    gate = gate_for(mapped, dev)
    assert lib.route_task(mapped, gate) == "v2_native_incremental"
    assert lib.route_task(dev, gate) == "v1_native_reused_online"
    score = dict(id="score-map", operation="score", scene="kitti360-0002",
                 needs=[], resource="cpu", params={})
    assert lib.route_task(score, gate) == "v1_frozen_nontransfer"
    with pytest.raises(RuntimeError, match="outside"):
        lib.route_task(transfer("map-kitti360-0003-s0", "kitti360-0003"), gate)


def test_v2_command_uses_worktree_config_r_and_preserves_no_capture_flags(tmp_path):
    root = tmp_path / "suite"
    (root / "sensors").mkdir(parents=True)
    (root / "tasks").mkdir()
    task = transfer()
    task.update(output=str(root / "attempts/map/a1"), gpu=3)
    lib.atomic_json(root / "sensors/kitti360-0002-s0.json",
                    dict(dataset="kitti360", sequence="2", seed=0))
    lib.atomic_json(root / "tasks/proposal-kitti360-0002.json",
                    dict(id="proposal-kitti360-0002", status="complete",
                         output=str(root / "proposals")))
    command = lib.build_v2_candidate_command(task, root, gate_for(task))
    assert command[1] == "/runs/gmmappro-field-index-v2/scripts/run-outdoor-field-candidate.py"
    assert command[command.index("--mode") + 1] == "online"
    assert command[command.index("--stage") + 1] == "R"
    assert command[command.index("--config") + 1].endswith("outdoor_field_index_v2.json")
    assert "--replay" not in command
    assert "--capture-regions" not in command


def test_v2_output_rejects_capture_policy_drift(tmp_path):
    root = tmp_path / "suite"
    output = root / "attempt"
    reference = root / "reference"
    (output / "raw_predictions").mkdir(parents=True)
    reference.mkdir(parents=True)
    (root / "sensors").mkdir()
    task = transfer()
    task["output"] = str(output)
    reference_field = dict(stage="R", device="cpu", support_engine="native",
                           support_threads=4)
    candidate_field = dict(reference_field, support_engine="native_incremental")
    lib.atomic_json(reference / "manifest.json", dict(resolved_field=reference_field))
    lib.atomic_json(output / "runtime_implementation.json", {"runtime": "v2"})
    lib.atomic_json(output / "field_resolved_config.json",
                    dict(capture_only=False, capture_regions=False, settings=candidate_field))
    lib.atomic_json(output / "manifest.json", dict(failures=[], selected_frames=[1]))
    lib.atomic_json(root / "sensors/kitti360-0002-s0.json", dict(selected_frames=[1]))
    (output / "raw_predictions/gmmap.npz").write_bytes(b"prediction")
    gate = dict(runtime_implementation={"runtime": "v2"},
                selected_reference_field=reference_field)
    files = worker.verify_output(task, root, gate)
    assert str((output / "runtime_implementation.json").resolve()) in files
    receipt = lib.read(output / "field_resolved_config.json")
    receipt["capture_regions"] = True
    lib.atomic_json(output / "field_resolved_config.json", receipt)
    with pytest.raises(RuntimeError, match="no-capture"):
        worker.verify_output(task, root, gate)


def test_original_worker_adoption_is_exact_and_stays_v1(tmp_path):
    root = tmp_path.resolve()
    name = "online-kitti360-0000"
    command = lib.original_worker_command(root, name)
    receipt = dict(pid=123, birth_tick=456, command=command)
    family, adopted = scheduler.worker_identity(root, name, tmp_path / "gate.json",
                                                 "sha", receipt)
    assert family == "v1_native_adopted"
    assert adopted == command
    wrong = dict(receipt, command=lib.original_worker_command(root, "another-task"))
    with pytest.raises(RuntimeError, match="cannot safely adopt"):
        scheduler.worker_identity(root, name, tmp_path / "gate.json", "sha", wrong)


def test_adopted_and_failed_attempt_sidecars_are_explicit_and_durable(tmp_path):
    root = tmp_path.resolve()
    (root / "runtime_attempts").mkdir()
    lib.atomic_json(root / "source_lock.json", {"files": {}})
    task = transfer()
    task.update(status="running", attempts=[{"number": 1}], started=12.0)
    command = lib.original_worker_command(root, task["id"])
    receipt = dict(pid=123, birth_tick=456, command=command)
    gate = gate_for(task)
    adopted = scheduler.write_adopted_sidecar(
        root, task, "v1_native_adopted", receipt, gate, "gate-sha")
    value = lib.read(adopted)
    assert value["runtime_family"] == "v1_native_adopted"
    assert value["runtime_family_sha256"] == "v1"
    assert value["worker_command"] == command
    assert value["worker_process"] == receipt

    failed_task = transfer("map-kitti360-0003-s0", "kitti360-0003")
    failed_task.update(status="running", attempts=[{"number": 1}], started=13.0)
    failed = scheduler.fail_attempt_sidecar(
        root, failed_task, RuntimeError("no live PID"), "adopt_missing")
    failure_value = lib.read(failed)
    assert failure_value["status"] == "failed"
    assert failure_value["runtime_family"] == "unverified_existing_attempt"
    assert failure_value["failure"]["phase"] == "adopt_missing"


def test_controller_command_and_resource_bounds_are_exact(tmp_path):
    command = [sys.executable, str(scheduler.OLD_SCHEDULER), "--root", str(tmp_path),
               "--gpus", "3,6", "--cpu-workers", "6", "--handover-pid", "1"]
    parsed = scheduler.parse_old_controller(dict(command=command), tmp_path.resolve())
    assert parsed["gpus"] == [3, 6]
    assert parsed["cpu_workers"] == 6
    command[command.index("--cpu-workers") + 1] = "7"
    with pytest.raises(ValueError, match="exceeds"):
        scheduler.parse_old_controller(dict(command=command), tmp_path.resolve())


def test_scheduler_writes_compatible_and_detailed_status(tmp_path):
    root = tmp_path / "suite"
    (root / "tasks").mkdir(parents=True)
    lib.atomic_json(root / "plan.json", dict(tasks=["a", "b"]))
    lib.atomic_json(root / "tasks/a.json", dict(id="a", status="running"))
    lib.atomic_json(root / "tasks/b.json", dict(id="b", status="pending"))
    active = {"a": dict(pid=1, birth_tick=2, command=["worker"])}
    scheduler.scheduler_status(root, active, "gate", 6, 2)
    compatibility = lib.read(root / "status.json")
    detailed = lib.read(root / scheduler.STATUS_FILE)
    assert compatibility["counts"] == {"pending": 1, "running": 1}
    assert compatibility["active"] == ["a"]
    assert compatibility["resource_override"] == scheduler.HANDOVER_RECORD
    assert detailed["active"] == active
    assert detailed["maximum_cpu_workers"] == 6
    assert detailed["maximum_gpus"] == 2


def test_pid_command_birth_tick_and_cpu_cap():
    receipt = lib.process_receipt(os.getpid())
    assert lib.same_process(receipt)
    assert lib.receipt_matches_started(receipt, lib.process_start_epoch(receipt))
    assert not lib.receipt_matches_started(receipt, lib.process_start_epoch(receipt) + 10)
    assert not lib.same_process(dict(receipt, birth_tick=receipt["birth_tick"] + 1))
    assert scheduler.cpu_admissible(5, 6, 64 * (1 << 30), 0)
    assert not scheduler.cpu_admissible(6, 6, 64 * (1 << 30), 0)
    assert not scheduler.cpu_admissible(0, 7, 64 * (1 << 30), 0)
