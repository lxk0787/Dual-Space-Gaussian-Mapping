import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import field_index_runtime_handover_lib as lib

SPEC = importlib.util.spec_from_file_location(
    "field_shared_gpu_scheduler", SCRIPTS / "run-field-shared-gpu-scheduler.py")
scheduler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scheduler)


def sample(free=30000, utilization=0, count=3):
    rows = [dict(index=3, name="NVIDIA GeForce RTX 4090", uuid="gpu",
                 free_mib=free, utilization_percent=utilization, raw="raw")
            for _ in range(count)]
    return dict(rows[-1], samples=rows)


def test_first_and_second_slot_admission_is_bounded_and_transfer_only():
    host = 128 * (1 << 30)
    one = sample(count=1)
    assert scheduler.gpu_slot_admissible(0, "proposal", one, host, 100, 128)
    assert not scheduler.gpu_slot_admissible(
        0, "proposal", sample(free=11999, count=1), host, 0, 128)
    assert scheduler.gpu_slot_admissible(1, "transfer", sample(), host, 10, 128)
    assert not scheduler.gpu_slot_admissible(1, "proposal", sample(), host, 10, 128)
    assert not scheduler.gpu_slot_admissible(
        1, "transfer", sample(count=1), host, 10, 128)
    transient = sample()
    transient["samples"][1]["utilization_percent"] = 21
    assert not scheduler.gpu_slot_admissible(
        1, "transfer", transient, host, 10, 128)
    assert not scheduler.gpu_slot_admissible(
        1, "transfer", sample(free=20479), host, 10, 128)
    assert not scheduler.gpu_slot_admissible(
        1, "transfer", sample(), 95 * (1 << 30), 10, 128)
    assert not scheduler.gpu_slot_admissible(
        1, "transfer", sample(), host, 0.65 * 128, 128)
    assert not scheduler.gpu_slot_admissible(2, "transfer", sample(), host, 0, 128)


def test_optional_third_slot_has_stricter_independent_guards():
    host = 192 * (1 << 30)
    assert scheduler.gpu_slot_admissible(
        2, "transfer", sample(free=25000, utilization=10), host, 10, 128, 3)
    assert not scheduler.gpu_slot_admissible(
        2, "transfer", sample(free=24575, utilization=10), host, 10, 128, 3)
    assert not scheduler.gpu_slot_admissible(
        2, "transfer", sample(free=25000, utilization=11), host, 10, 128, 3)
    assert not scheduler.gpu_slot_admissible(
        2, "transfer", sample(free=25000), 159 * (1 << 30), 10, 128, 3)
    assert not scheduler.gpu_slot_admissible(
        2, "transfer", sample(free=25000), host, 64, 128, 3)
    assert not scheduler.gpu_slot_admissible(
        2, "proposal", sample(free=25000), host, 10, 128, 3)


def test_three_sample_aggregate_is_conservative_and_spaced():
    calls = {3: 0, 6: 0}
    values = {3: [(30000, 0), (25000, 8), (28000, 2)],
              6: [(31000, 1)]}
    sleeps = []

    def get(index):
        offset = calls[index]
        calls[index] += 1
        free, util = values[index][offset]
        return dict(index=index, name="RTX 4090", uuid=str(index), free_mib=free,
                    utilization_percent=util, raw="raw")

    result = scheduler.conservative_gpu_samples(
        [3, 6], {3: 1, 6: 0}, sample_fn=get, sleep_fn=sleeps.append)
    assert calls == {3: 3, 6: 1}
    assert sleeps == [1.0, 1.0]
    assert result[3]["free_mib"] == 25000
    assert result[3]["utilization_percent"] == 8
    assert len(result[3]["samples"]) == 3
    assert len(result[6]["samples"]) == 1


def test_gpu_choice_fills_empty_device_before_shared_and_obeys_total_limit():
    task = {"operation": "transfer"}
    samples = {3: sample(), 6: sample(count=1)}
    assert scheduler.choose_gpu(task, [3, 6], {3: 1, 6: 0}, samples,
                                200 * (1 << 30), 0, 128) == 6
    assert scheduler.choose_gpu(task, [3, 6], {3: 2, 6: 2}, samples,
                                200 * (1 << 30), 0, 128) is None
    assert scheduler.choose_gpu(task, [3, 6], {3: 3, 6: 3}, samples,
        200 * (1 << 30), 0, 128, slots_per_gpu=3) is None
    assert scheduler.choose_gpu(task, [3, 6], {3: 1, 6: 1},
        {3: sample(), 6: sample()}, 200 * (1 << 30), 0, 128,
        slots_per_gpu=3, excluded={3, 6}) is None
    assert scheduler.choose_gpu(task, [3], {3: 1}, {3: sample()},
        200 * (1 << 30), 0, 128, nontransfer_gpus={3}) is None


def reviewed_receipt(root, gate, pid=976360, birth=186133211):
    command = [sys.executable, str(SCRIPTS / "run-field-index-runtime-handover.py"),
        "launch", "--root", str(root), "--gate", str(gate), "--gpus", "3,6",
        "--cpu-workers", "6", "--handover-pid", "910536"]
    return dict(pid=pid, birth_tick=birth, command=command)


def test_exact_controller_pid_birth_command_and_lineage(tmp_path):
    root = tmp_path.resolve()
    gate = (tmp_path / "gate.json").resolve()
    receipt = reviewed_receipt(root, gate)
    scheduler.validate_reviewed_controller_receipt(
        receipt, root, gate, 976360, 186133211, [3, 6], 6)
    with pytest.raises(ValueError, match="birth tick"):
        scheduler.validate_reviewed_controller_receipt(
            receipt, root, gate, 976360, 1, [3, 6], 6)
    changed = dict(receipt, command=list(receipt["command"]))
    changed["command"][changed["command"].index("--handover-pid") + 1] = "1"
    with pytest.raises(ValueError, match="lineage"):
        scheduler.validate_reviewed_controller_receipt(
            changed, root, gate, 976360, 186133211, [3, 6], 6)


def test_expected_worker_commands_are_the_reviewed_helpers(tmp_path):
    root = tmp_path.resolve()
    gate = (tmp_path / "gate.json").resolve()
    name = "map-kitti360-0002-s0"
    assert scheduler.expected_worker_command(
        root, name, "v1_frozen_nontransfer", gate, "sha") == (
            lib.original_worker_command(root, name))
    assert scheduler.expected_worker_command(
        root, name, "v2_native_incremental", gate, "sha") == (
            lib.v2_worker_command(root, name, gate, "sha"))


def test_partial_running_task_is_rejected_before_process_inspection(monkeypatch, tmp_path):
    partial = dict(id="map-a", status="running", attempts=[dict(
        number=1, output=str(tmp_path / "a1"))], output=str(tmp_path / "a1"),
        pid=None)
    monkeypatch.setattr(scheduler, "states", lambda root: {"map-a": partial})
    with pytest.raises(RuntimeError, match="partially launched"):
        scheduler.inspect_running_tasks(tmp_path, tmp_path / "gate", "sha", {})


def test_resource_receipt_keeps_adopted_timing_and_peer_provenance(tmp_path):
    root = tmp_path.resolve()
    task = dict(id="map-a", attempts=[{"number": 1}], gpu=3, resource="gpu")
    peer = dict(id="map-b", attempts=[{"number": 1}], gpu=3, resource="gpu")
    current = {"map-a": task, "map-b": peer}
    active = {"map-a": {"pid": 1}, "map-b": {"pid": 2}}
    path = scheduler.write_resource_receipt(root, task, "v2_native_incremental",
        "policy", active, current, adopted=True, worker_command=["worker"],
        slots_per_gpu=2)
    value = lib.read(path)
    assert value["adopted"] is True
    assert value["timing_scope"] == scheduler.ADOPTED_TIMING_SCOPE
    assert value["active_gpu_peers_at_launch"] == [
        {"name": "map-b", "physical_gpu": 3}]
    assert value["shared_device"] is True
    assert value["maximum_gpu_processes_per_device"] == 2
    assert value["maximum_gpu_devices"] == 2
    assert value["runtime_family"] == "v2_native_incremental"
    with pytest.raises(FileExistsError, match="preserve"):
        scheduler.write_resource_receipt(root, task, "v2_native_incremental",
            "policy", active, current, adopted=True, worker_command=["worker"])


@pytest.mark.parametrize('status', ['candidate_running', 'complete', 'failed'])
def test_adopts_v2_candidate_and_terminal_sidecar_before_worker_exit(monkeypatch,tmp_path,status):
    task=dict(id='map-a',status='running',attempts=[dict(number=1,output=str(tmp_path/'a1'))],
        output=str(tmp_path/'a1'),pid=123,started=1)
    receipt=dict(pid=123,birth_tick=10,command=['worker'])
    sidecar=lib.attempt_sidecar(tmp_path,task)
    task['runtime_attempt_receipt']=str(sidecar)
    lib.atomic_json(sidecar,dict(task='map-a',attempt=1,worker_process=receipt,
        worker_command=['worker'],status=status,runtime_family='v2_native_incremental'))
    monkeypatch.setattr(scheduler,'states',lambda root:{'map-a':task})
    monkeypatch.setattr(lib,'process_receipt',lambda pid:receipt)
    monkeypatch.setattr(lib,'receipt_matches_started',lambda *args:True)
    monkeypatch.setattr(scheduler.handover,'worker_identity',lambda *args:('v2_native_incremental',['worker']))
    monkeypatch.setattr(lib,'route_task',lambda *args:'v2_native_incremental')
    assert scheduler.inspect_running_tasks(tmp_path,tmp_path/'gate','sha',{})['map-a']['process']==receipt


def test_worker_finished_between_snapshot_and_process_read_is_not_restarted(monkeypatch,tmp_path):
    task=dict(id='map-a',status='running',attempts=[dict(number=1,output=str(tmp_path/'a1'))],
        output=str(tmp_path/'a1'),pid=123,started=1)
    lib.atomic_json(tmp_path/'tasks/map-a.json',dict(task,status='complete'))
    monkeypatch.setattr(scheduler,'states',lambda root:{'map-a':task})
    monkeypatch.setattr(lib,'process_receipt',lambda pid:None)
    assert scheduler.inspect_running_tasks(tmp_path,tmp_path/'gate','sha',{})=={}


def test_gpu_sample_rejects_reordered_physical_devices(monkeypatch):
    monkeypatch.setattr(scheduler.subprocess,'check_output',lambda *a,**k:'NVIDIA GeForce RTX 4090, wrong-uuid, 30000, 0')
    with pytest.raises(RuntimeError,match='identity'):
        scheduler.gpu_sample(3)
