#!/usr/bin/env python3
"""Execute one receipt-whitelisted transfer with the selected-R v2 runtime."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from field_index_runtime_handover_lib import (
    atomic_json, attempt_sidecar, build_v2_candidate_command, digest,
    only_engine_difference, process_receipt, read, route_task,
    validate_gate_receipt,
)


def finish_sidecar(path, value, status, error=None):
    value.update(status=status, finished=time.time())
    if error is not None:
        value.update(error=repr(error), traceback=traceback.format_exc())
    atomic_json(path, value)


def worker_failure_receipt(root, name, error, task_owned, sidecar_owned):
    receipt = process_receipt(os.getpid())
    path = root / "runtime_worker_failures" / (name + "-pid" + str(os.getpid())
        + "-birth" + str(receipt["birth_tick"] if receipt else "unknown") + ".json")
    atomic_json(path, dict(schema="field_v2_worker_failure_v1", status="failed",
        task=name, pid=os.getpid(), process=receipt,
        task_owned=task_owned, sidecar_owned=sidecar_owned,
        error=repr(error), traceback=traceback.format_exc(), time=time.time()), fresh=True)
    return path


def verify_output(task, root, gate):
    output = Path(task["output"])
    runtime_path = output / "runtime_implementation.json"
    runtime = read(runtime_path)
    if runtime != gate["runtime_implementation"]:
        raise RuntimeError("transfer used a runtime other than the gated v2 implementation")
    field_receipt = read(output / "field_resolved_config.json")
    resolved = field_receipt["settings"]
    only_engine_difference(gate["selected_reference_field"], resolved)
    if resolved.get("stage") != "R" or resolved.get("device") != "cpu":
        raise RuntimeError("transfer did not use selected-R CPU support")
    if field_receipt.get("capture_only") is not False or field_receipt.get(
            "capture_regions") is not False:
        raise RuntimeError("v2 transfer changed the original no-capture transfer policy")
    manifest = read(output / "manifest.json")
    sensor = read(root / "sensors" / (task["scene"] + "-s" + str(
        task["params"]["seed"]) + ".json"))
    if manifest.get("failures") or manifest.get("selected_frames") != sensor.get(
            "selected_frames") or not (output / "raw_predictions/gmmap.npz").is_file():
        raise RuntimeError("online transfer output is incomplete or changed frame selection")
    files = {}
    for name in ("runtime_implementation.json", "field_resolved_config.json",
                 "frame_timing.json", "online_instance_timing.json", "execution.json",
                 "manifest.json"):
        path = output / name
        if path.is_file():
            files[str(path.resolve())] = digest(path)
    return files


def run(root, name, gate_path, gate_sha256):
    # The scheduler publishes PID/attempt state immediately after spawning us.
    time.sleep(0.3)
    task_path = root / "tasks" / (name + ".json")
    receipt = process_receipt(os.getpid())
    task = sidecar = sidecar_path = None
    task_owned = sidecar_owned = False
    try:
        task = read(task_path)
        if (task.get("id") != name or task.get("status") != "running"
                or task.get("operation") != "transfer" or task.get("pid") != os.getpid()):
            raise RuntimeError("worker does not own the declared running transfer task")
        task_owned = True
        sidecar_path = attempt_sidecar(root, task)
        sidecar = read(sidecar_path)
        if sidecar.get("worker_process") != receipt:
            raise RuntimeError("worker PID/command/birth tick does not match sidecar")
        sidecar_owned = True
        gate = validate_gate_receipt(gate_path, gate_sha256)
        if Path(gate["source_root"]).resolve() != root:
            raise ValueError("gate/source root mismatch")
        if route_task(task, gate) != "v2_native_incremental":
            raise RuntimeError("v2 worker received a non-v2 route")
        command = build_v2_candidate_command(task, root, gate)
        if sidecar.get("candidate_command") != command:
            raise RuntimeError("candidate command differs from scheduler receipt")
        worktree = Path(gate["worktree"])
        env = os.environ.copy()
        env.update(PYTHONPATH=str(worktree / "src"), CUDA_VISIBLE_DEVICES=str(task["gpu"]),
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
        sidecar.update(status="candidate_running", candidate_started=time.time())
        atomic_json(sidecar_path, sidecar)
        subprocess.run(command, cwd=str(worktree), env=env, check=True)
        validate_gate_receipt(gate_path, gate_sha256)
        files = verify_output(task, root, gate)
        sidecar.update(output_files=files,
                       timing_family="v2_native_incremental",
                       timing_scope="actual online transfer; never pool with v1 timing")
        finish_sidecar(sidecar_path, sidecar, "complete", None)
        current = read(task_path)
        if (current.get("pid") != os.getpid() or current.get("status") != "running"
                or current.get("id") != name):
            raise RuntimeError("task ownership changed before completion publication")
        task = current
        atomic_json(sidecar_path, sidecar)
        task.update(status="complete", finished=time.time(),
                    runtime_attempt_receipt=str(sidecar_path))
    except BaseException as error:
        failure_path = worker_failure_receipt(
            root, name, error, task_owned=task_owned, sidecar_owned=sidecar_owned)
        if sidecar_owned:
            finish_sidecar(sidecar_path, sidecar, "failed", error)
        current = read(task_path) if task_path.is_file() else None
        if (task_owned and sidecar_owned and current is not None
                and current.get("pid") == os.getpid()
                and current.get("status") == "running" and current.get("id") == name):
            current.update(status="failed", finished=time.time(), error=repr(error),
                           traceback=traceback.format_exc(),
                           runtime_attempt_receipt=str(sidecar_path),
                           worker_failure_receipt=str(failure_path))
            atomic_json(task_path, current)
        raise
    atomic_json(task_path, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--gate-sha256", required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.task, args.gate.resolve(), args.gate_sha256)


if __name__ == "__main__":
    main()
