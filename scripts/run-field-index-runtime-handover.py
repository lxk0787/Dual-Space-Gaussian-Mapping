#!/usr/bin/env python3
"""Prepare or execute the explicit selected-R v2 runtime handover.

Preparation is a pure gate/receipt step.  Launch is the only action that may
signal the exact old controller; it never signals adopted workers.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from field_index_runtime_handover_lib import (
    atomic_json, attempt_sidecar, build_v2_candidate_command,
    create_gate_receipt, digest, is_worker, original_worker_command,
    process_receipt, read, route_task, same_process, task_contract,
    receipt_matches_started, validate_gate_receipt, v2_worker_command,
    wait_process_receipt,
)
from gmmapro.evaluation.field_suite import (
    check_sources, environment, gpu_ready, lock, states,
)


ROOT = Path(__file__).resolve().parents[1]
OLD_SCHEDULER = (ROOT / "scripts/resume-field-resource-scheduler.py").resolve()
OLD_WORKER = (ROOT / "scripts/run-outdoor-field-suite.py").resolve()
HANDOVER_RECORD = "runtime_index_handover.json"
STATUS_FILE = "runtime_index_handover_status.json"


def failure(error, phase):
    return dict(phase=phase, type=type(error).__name__, message=str(error),
                traceback=traceback.format_exc(), time=time.time())


def parse_old_controller(receipt, root):
    command = receipt.get("command", []) if receipt else []
    if len(command) < 4 or Path(command[1]).resolve() != OLD_SCHEDULER:
        raise ValueError("handover PID is not the frozen resource scheduler")
    allowed = {"--root", "--gpus", "--cpu-workers", "--handover-pid"}
    values = {}
    index = 2
    while index < len(command):
        flag = command[index]
        if flag not in allowed or flag in values or index + 1 >= len(command):
            raise ValueError("unexpected old scheduler command line")
        values[flag] = command[index + 1]
        index += 2
    if Path(values.get("--root", "")).resolve() != root:
        raise ValueError("old scheduler controls a different root")
    gpus = [int(value) for value in values.get("--gpus", "").split(",") if value]
    cpu = int(values.get("--cpu-workers", "0"))
    if not gpus or len(gpus) > 2 or len(set(gpus)) != len(gpus) or not 1 <= cpu <= 6:
        raise ValueError("old scheduler resource command exceeds handover bounds")
    return dict(gpus=gpus, cpu_workers=cpu, parsed=values)


def verify_old_controller(root, pid):
    receipt = process_receipt(pid)
    if receipt is None or receipt["pid"] != pid:
        raise ValueError("exact handover controller PID is not alive")
    resources = parse_old_controller(receipt, root)
    override = read(root / "execution_resource_override.json")
    status = read(root / "status.json")
    if override.get("pid") != pid or status.get("pid") != pid:
        raise ValueError("run receipts do not identify the requested old controller")
    if not receipt_matches_started(receipt, override.get("started")):
        raise ValueError("old scheduler birth tick does not match its start receipt")
    if override.get("maximum_gpus", 0) > 2 or override.get("maximum_cpu_workers", 0) > 6:
        raise ValueError("recorded old scheduler resources exceed bounds")
    return receipt, resources


def stop_old_controller(root, pid, gate_path, gate_sha256):
    validate_gate_receipt(gate_path, gate_sha256)
    check_sources(root)
    receipt, resources = verify_old_controller(root, pid)
    record_path = root / HANDOVER_RECORD
    record = dict(schema="field_index_runtime_handover_v1", status="stop_requested",
                  created=time.time(), gate=str(gate_path), gate_sha256=gate_sha256,
                  previous_controller=receipt, resources=resources,
                  original_plan_sha256=digest(root / "plan.json"),
                  original_source_lock_sha256=digest(root / "source_lock.json"),
                  workers_signalled=False, attempts_preserved=True)
    atomic_json(record_path, record, fresh=True)
    if not same_process(receipt):
        raise RuntimeError("old controller changed between validation and signal")
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not same_process(receipt):
            record.update(status="controller_stopped", stopped=time.time())
            atomic_json(record_path, record)
            return record
        time.sleep(0.1)
    record.update(status="failed", failures=[dict(
        phase="stop_controller", message="controller did not exit", time=time.time())])
    atomic_json(record_path, record)
    raise RuntimeError("old controller did not exit; no new scheduler was started")


def validate_resume_record(root, gate_path, gate_sha256):
    record = read(root / HANDOVER_RECORD)
    if (record.get("schema") != "field_index_runtime_handover_v1"
            or record.get("gate") != str(gate_path)
            or record.get("gate_sha256") != gate_sha256
            or record.get("status") not in ("controller_stopped", "scheduler_running",
                                             "scheduler_failed")):
        raise ValueError("no resumable exact-controller handover receipt")
    if same_process(record.get("previous_controller")):
        raise RuntimeError("old controller is still alive")
    if digest(root / "plan.json") != record["original_plan_sha256"] or digest(
            root / "source_lock.json") != record["original_source_lock_sha256"]:
        raise RuntimeError("original plan/source lock changed after controller stop")
    return record


def available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("cannot establish memory headroom")


def cpu_admissible(active, cap, memory_bytes, load):
    return (active < cap and cap <= 6 and memory_bytes >= 48 * (1 << 30)
            and load < max(2, (os.cpu_count() or 2) * 0.75))


def worker_identity(root, name, gate_path, gate_sha256, receipt):
    old = original_worker_command(root, name)
    if is_worker(receipt, old):
        return "v1_native_adopted", old
    new = v2_worker_command(root, name, gate_path, gate_sha256)
    if is_worker(receipt, new):
        return "v2_native_incremental", new
    raise RuntimeError("cannot safely adopt running task: " + name)


def write_adopted_sidecar(root, task, family, receipt, gate, gate_sha256):
    path = attempt_sidecar(root, task)
    if path.exists():
        value = read(path)
        if value.get("worker_process") != receipt:
            raise RuntimeError("existing attempt sidecar has another worker identity")
        return path
    family_hash = (gate["runtime_implementation_sha256"]
                   if family == "v2_native_incremental"
                   else gate["original_source_lock_sha256"])
    atomic_json(path, dict(schema="field_runtime_attempt_v1", task=task["id"],
        attempt=len(task["attempts"]), status="adopted_running", runtime_family=family,
        runtime_family_sha256=family_hash, worker_command=receipt["command"],
        worker_process=receipt, original_source_lock_sha256=digest(root / "source_lock.json"),
        gate_sha256=gate_sha256, adopted=True, started=task.get("started"),
        timing_scope=("original v1 attempt; never relabel or pool as v2")), fresh=True)
    return path


def fail_attempt_sidecar(root, task, error, phase):
    """Durably close a scheduler-owned attempt even if no worker was adopted."""
    path = attempt_sidecar(root, task)
    value = read(path) if path.is_file() else dict(
        schema="field_runtime_attempt_v1", task=task["id"],
        attempt=len(task.get("attempts", [])), status="starting",
        runtime_family="unverified_existing_attempt", adopted=False,
        started=task.get("started"))
    value.update(status="failed", finished=time.time(),
                 failure=failure(error, phase))
    atomic_json(path, value)
    return path


def update_finished_sidecar(root, task, fallback_path=None):
    path = fallback_path or attempt_sidecar(root, task)
    if not Path(path).is_file():
        return
    value = read(path)
    value.update(status=task.get("status"), task_finished=task.get("finished"),
                 final_output=task.get("output"), updated=time.time())
    output = Path(task.get("output", ""))
    field_receipt = output / "field_resolved_config.json"
    if field_receipt.is_file():
        resolved = read(field_receipt)
        value["execution_flags"] = dict(
            capture_only=resolved.get("capture_only"),
            capture_regions=resolved.get("capture_regions"),
            replay_capture=(output / "replay/manifest.json").is_file())
    timing = {}
    for name in ("frame_timing.json", "online_instance_timing.json", "execution.json"):
        candidate = output / name
        if candidate.is_file():
            timing[str(candidate.resolve())] = digest(candidate)
    if timing:
        value["timing_files"] = timing
    atomic_json(path, value)


def launch_worker(root, task, route, gate, gate_path, gate_sha256, gpu):
    if route == "v2_native_incremental":
        command = v2_worker_command(root, task["id"], gate_path, gate_sha256)
        candidate = build_v2_candidate_command(task, root, gate)
        family_hash = gate["runtime_implementation_sha256"]
        timing = "v2_native_incremental online timing; never pool with v1"
        execution_flags = dict(replay_capture=False, capture_regions=False,
                               auxiliary_region_capture=False)
    else:
        command = original_worker_command(root, task["id"])
        candidate = None
        family_hash = gate["original_source_lock_sha256"]
        timing = "frozen v1 timing; never rename or pool as v2"
        execution_flags = dict(policy="preserve original v1 command/output receipt")
    sidecar = attempt_sidecar(root, task)
    atomic_json(sidecar, dict(schema="field_runtime_attempt_v1", task=task["id"],
        attempt=len(task["attempts"]), status="starting", runtime_family=route,
        runtime_family_sha256=family_hash, worker_command=command,
        candidate_command=candidate, gate=str(gate_path), gate_sha256=gate_sha256,
        task_contract=task_contract(task), started=task["started"], adopted=False,
        timing_scope=timing, execution_flags=execution_flags), fresh=True)
    log_path = root / "logs" / (task["id"] + "-a" + str(len(task["attempts"])) + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        process = subprocess.Popen(command, cwd=str(ROOT), env=environment(gpu),
                                   stdout=log, stderr=subprocess.STDOUT)
    try:
        receipt = wait_process_receipt(process.pid, command)
    except BaseException:
        process.terminate()
        process.wait()
        raise
    value = read(sidecar)
    value.update(status="running", worker_process=receipt)
    atomic_json(sidecar, value)
    return process, receipt, sidecar


def scheduler_status(root, active, gate_sha256, cpu_workers, gpu_count, failures=None):
    current = states(root)
    counts = dict(Counter(task["status"] for task in current.values()))
    updated = time.time()
    atomic_json(root / STATUS_FILE, dict(schema="field_index_runtime_scheduler_v1",
        status="running" if active or any(t["status"] == "pending" for t in current.values())
        else "complete" if all(t["status"] == "complete" for t in current.values()) else "failed",
        counts=counts,
        active={name: receipt for name, receipt in active.items()}, pid=os.getpid(),
        gate_sha256=gate_sha256, maximum_gpus=gpu_count,
        maximum_cpu_workers=cpu_workers,
        timing_policy="v1 and v2 attempt timing are separate families and must not be pooled",
        failures=failures or [], updated=updated))
    # Preserve the status schema consumed by the existing monitors while the
    # immutable plan/source lock and detailed runtime receipt remain separate.
    atomic_json(root / "status.json", dict(counts=counts, active=sorted(active),
        updated=updated, pid=os.getpid(), resource_override=HANDOVER_RECORD,
        runtime_status=STATUS_FILE))


def run_scheduler(root, gate_path, gpus, cpu_workers, record):
    gate_sha256 = digest(gate_path)
    gate = validate_gate_receipt(gate_path, gate_sha256)
    if Path(gate["source_root"]).resolve() != root:
        raise ValueError("gate/source root mismatch")
    if len(gpus) > 2 or len(set(gpus)) != len(gpus) or cpu_workers > 6:
        raise ValueError("handover resource limit exceeded")
    failures = []
    with lock(root / "orchestrator.lock", False):
        check_sources(root)
        active = {}
        spawned = {}
        sidecars = {}
        for name, task in states(root).items():
            if task["status"] != "running":
                continue
            receipt = process_receipt(task.get("pid")) if task.get("pid") else None
            if receipt is None:
                error = RuntimeError("running task has no live PID to adopt: " + name)
                failed_sidecar = fail_attempt_sidecar(root, task, error, "adopt_" + name)
                task.update(status="failed", finished=time.time(),
                            error=str(error), runtime_attempt_receipt=str(failed_sidecar))
                atomic_json(root / "tasks" / (name + ".json"), task)
                failures.append(dict(phase="adopt_" + name, type="RuntimeError",
                    message=str(error),
                    time=time.time()))
                continue
            if not receipt_matches_started(receipt, task.get("started")):
                raise RuntimeError("running task PID birth tick does not match task start: " + name)
            family, _ = worker_identity(root, name, gate_path, gate_sha256, receipt)
            if family == "v2_native_incremental" and route_task(task, gate) != family:
                raise RuntimeError("running v2 worker is outside its exact gate route: " + name)
            sidecars[name] = write_adopted_sidecar(
                root, task, family, receipt, gate, gate_sha256)
            active[name] = receipt
        record.update(status="scheduler_running", scheduler=process_receipt(os.getpid()),
                      adopted=active, scheduler_started=time.time())
        record["new_resources"] = dict(gpus=gpus, maximum_gpus=len(gpus),
                                       maximum_cpu_workers=cpu_workers)
        atomic_json(root / HANDOVER_RECORD, record)
        while True:
            for name, receipt in list(active.items()):
                process = spawned.get(name)
                if process is not None:
                    process.poll()
                if same_process(receipt):
                    continue
                task = read(root / "tasks" / (name + ".json"))
                if task["status"] == "running":
                    task.update(status="failed", finished=time.time(),
                                error="worker exited without durable completion receipt")
                    atomic_json(root / "tasks" / (name + ".json"), task)
                update_finished_sidecar(root, task, sidecars.get(name))
                active.pop(name)
                spawned.pop(name, None)
                sidecars.pop(name, None)
            current = states(root)
            for name, task in current.items():
                if task["status"] == "pending" and any(
                        current[dependency]["status"] in ("failed", "blocked")
                        for dependency in task["needs"]):
                    task.update(status="blocked", reason="dependency failed")
                    atomic_json(root / "tasks" / (name + ".json"), task)
            current = states(root)
            ready = [task for task in current.values() if task["status"] == "pending"
                     and all(current[dependency]["status"] == "complete"
                             for dependency in task["needs"])]
            used_gpus = {current[name].get("gpu") for name in active
                         if current[name]["resource"] == "gpu"}
            cpu_active = sum(current[name]["resource"] == "cpu" for name in active)
            for task in ready:
                gpu = description = None
                if task["resource"] == "cpu":
                    if not cpu_admissible(cpu_active, cpu_workers, available_bytes(),
                                          os.getloadavg()[0]):
                        continue
                else:
                    for candidate_gpu in gpus:
                        if candidate_gpu in used_gpus:
                            continue
                        ready_gpu, value = gpu_ready(candidate_gpu)
                        if ready_gpu:
                            gpu, description = candidate_gpu, value
                            break
                    if gpu is None:
                        continue
                validate_gate_receipt(gate_path, gate_sha256)
                check_sources(root)
                route = route_task(task, gate)
                attempt = len(task["attempts"]) + 1
                if attempt > 2:
                    task.update(status="failed", error="bounded retry budget exhausted")
                    atomic_json(root / "tasks" / (task["id"] + ".json"), task)
                    continue
                task.update(status="running", gpu=gpu, device=description,
                            pid=None, started=time.time(), output=str(
                                root / "attempts" / task["id"] / ("a" + str(attempt))))
                task["attempts"].append(dict(number=attempt, started=task["started"],
                                              output=task["output"], runtime_family=route))
                task_path = root / "tasks" / (task["id"] + ".json")
                atomic_json(task_path, task)
                try:
                    process, receipt, sidecar = launch_worker(
                        root, task, route, gate, gate_path, gate_sha256, gpu)
                    task["pid"] = process.pid
                    task["runtime_attempt_receipt"] = str(sidecar)
                    atomic_json(task_path, task)
                    active[task["id"]] = receipt
                    spawned[task["id"]] = process
                    sidecars[task["id"]] = sidecar
                    if gpu is None:
                        cpu_active += 1
                    else:
                        used_gpus.add(gpu)
                except BaseException as error:
                    failed_sidecar = fail_attempt_sidecar(
                        root, task, error, "launch_" + task["id"])
                    task.update(status="failed", finished=time.time(), error=repr(error),
                                traceback=traceback.format_exc(),
                                runtime_attempt_receipt=str(failed_sidecar))
                    atomic_json(task_path, task)
                    failures.append(failure(error, "launch_" + task["id"]))
            scheduler_status(root, active, gate_sha256, cpu_workers, len(gpus), failures)
            counts = Counter(task["status"] for task in states(root).values())
            if not active and not counts.get("pending"):
                record.update(status="complete" if not counts.get("failed") else "failed",
                              scheduler_finished=time.time(), final_counts=dict(counts),
                              failures=failures)
                atomic_json(root / HANDOVER_RECORD, record)
                break
            time.sleep(30)


def detached_command(args, action):
    command = [sys.executable, str(Path(__file__).resolve()), action,
               "--root", str(args.root.resolve()), "--gate", str(args.gate.resolve()),
               "--gpus", args.gpus, "--cpu-workers", str(args.cpu_workers)]
    if action == "launch":
        command += ["--handover-pid", str(args.handover_pid)]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "launch", "resume", "status"))
    parser.add_argument("--root", type=Path,
                        default=Path("/runs/outdoor-field-v1-full-20260929"))
    parser.add_argument("--worktree", type=Path,
                        default=Path("/runs/gmmappro-field-index-v2"))
    parser.add_argument("--f-proof-root", type=Path)
    parser.add_argument("--r-proof-root", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--cpu-workers", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--handover-pid", type=int)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.action == "prepare":
        if not args.gate or not args.f_proof_root or not args.r_proof_root:
            parser.error("prepare requires --gate, --f-proof-root and --r-proof-root")
        implementations = [Path(__file__).resolve(),
            ROOT / "scripts/field_index_runtime_handover_lib.py",
            ROOT / "scripts/run-field-index-v2-transfer-worker.py"]
        receipt = create_gate_receipt(args.root, args.worktree.resolve(),
            args.f_proof_root.resolve(), args.r_proof_root.resolve(), implementations)
        atomic_json(args.gate.resolve(), receipt, fresh=True)
        print(json.dumps(dict(gate=str(args.gate.resolve()), sha256=digest(args.gate.resolve()),
                              eligible_transfers=len(receipt["eligible_pending_transfers"]))))
        return
    if args.action == "status":
        paths = [args.root / HANDOVER_RECORD, args.root / STATUS_FILE]
        print(json.dumps({path.name: read(path) if path.is_file() else None for path in paths},
                         indent=2))
        return
    if not args.gate:
        parser.error("launch/resume requires --gate")
    gpus = [int(value) for value in args.gpus.split(",") if value]
    if not gpus or len(gpus) > 2 or len(set(gpus)) != len(gpus):
        parser.error("one or two explicit distinct GPUs required")
    if args.action == "launch" and args.handover_pid is None:
        parser.error("launch requires the exact --handover-pid")
    if args.detach:
        command = detached_command(args, args.action)
        log_path = args.root / "runtime_index_handover.log"
        with log_path.open("a") as log:
            process = subprocess.Popen(command, cwd=str(ROOT), env=environment(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(json.dumps(process_receipt(process.pid) or dict(pid=process.pid, command=command)))
        return
    record_path = args.root / HANDOVER_RECORD
    record_existed_before = record_path.exists()
    gate_path = args.gate.resolve()
    gate_sha256 = None
    try:
        gate_sha256 = digest(gate_path)
        validate_gate_receipt(gate_path, gate_sha256)
        if args.action == "launch":
            record = stop_old_controller(args.root, args.handover_pid, gate_path, gate_sha256)
        else:
            record = validate_resume_record(args.root, gate_path, gate_sha256)
        run_scheduler(args.root, gate_path, gpus, args.cpu_workers, record)
    except BaseException as error:
        status = read(record_path) if record_path.is_file() else None
        owns_new_record = (not record_existed_before and status is not None
            and status.get("gate") == str(gate_path)
            and status.get("gate_sha256") == gate_sha256)
        if args.action == "resume" or owns_new_record:
            status = status or {"schema": "field_index_runtime_handover_v1"}
            status.update(status="scheduler_failed", failures=list(status.get("failures", []))
                          + [failure(error, "controller")], updated=time.time())
            atomic_json(record_path, status)
        else:
            atomic_json(args.root / ("runtime_index_handover_rejected_" + str(os.getpid())
                + ".json"), dict(status="rejected", gate_sha256=gate_sha256,
                                 failure=failure(error, "duplicate_or_invalid_launch")), fresh=True)
        raise


if __name__ == "__main__":
    main()
