#!/usr/bin/env python3
"""Resource-only handover to a bounded shared-GPU scheduler.

This controller preserves the frozen task graph, worker commands, gate routes,
outputs, and attempt budget.  Its only scheduling change is permitting bounded
additional *transfer* mapping processes on a physical GPU when the explicit
headroom policy passes.  Launch is the only action which signals the exact
current controller; workers are never signalled.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPTS = REPOSITORY / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

# Import the reviewed controller as a module: worker launching, source/gate
# validation, sidecar closure, and CPU admission remain exactly its code paths.
_SPEC = importlib.util.spec_from_file_location(
    "reviewed_field_index_runtime_handover",
    SCRIPTS / "run-field-index-runtime-handover.py")
handover = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(handover)
import field_index_runtime_handover_lib as lib
from gmmapro.evaluation.field_suite import check_sources, environment, lock, states


HANDOVER_RECORD = "runtime_index_handover.json"
POLICY_FILE = "runtime_shared_gpu_policy.json"
TICK_FILE = "runtime_shared_gpu_ticks.jsonl"
STATUS_FILE = "runtime_shared_gpu_status.json"
FIRST_SLOT_FREE_MIB = 12000
SECOND_SLOT_FREE_MIB = 20 * 1024
SECOND_SLOT_HOST_GIB = 96
SECOND_SLOT_LOAD_FRACTION = 0.65
THIRD_SLOT_FREE_MIB = 24 * 1024
THIRD_SLOT_HOST_GIB = 160
THIRD_SLOT_LOAD_FRACTION = 0.50
MAXIMUM_GPU_DEVICES = 2
GPU_IDENTITIES = {
    3: ('NVIDIA GeForce RTX 4090', 'GPU-f12bf692-0818-5191-8ab3-3bfc9a53c3a5'),
    6: ('NVIDIA GeForce RTX 4090', 'GPU-35d42f8f-79ad-6118-f5df-d3f85899947b'),
}
ADOPTED_TIMING_SCOPE = (
    "may straddle single/shared GPU scheduling; not a clean exclusive benchmark")
SHARED_TIMING_SCOPE = (
    "bounded_shared_policy; actual peers can vary; not an exclusive benchmark")


def failure(error, phase):
    return dict(phase=phase, type=type(error).__name__, message=str(error),
                traceback=traceback.format_exc(), time=time.time())


def parse_flags(command, start):
    values = {}
    index = start
    while index < len(command):
        flag = command[index]
        if not flag.startswith("--") or flag in values or index + 1 >= len(command):
            raise ValueError("unexpected reviewed scheduler command line")
        values[flag] = command[index + 1]
        index += 2
    return values


def validate_reviewed_controller_receipt(receipt, root, gate_path, expected_pid,
                                         expected_birth_tick, gpus, cpu_workers,
                                         previous_controller_pid=910536):
    """Validate the exact reviewed controller receipt without reading /proc."""
    if not receipt or receipt.get("pid") != expected_pid:
        raise ValueError("current scheduler PID does not match the reviewed receipt")
    if receipt.get("birth_tick") != expected_birth_tick:
        raise ValueError("current scheduler birth tick does not match")
    command = receipt.get("command", [])
    reviewed = (SCRIPTS / "run-field-index-runtime-handover.py").resolve()
    if len(command) < 4 or Path(command[1]).resolve() != reviewed or command[2] != "launch":
        raise ValueError("current process is not the reviewed handover scheduler")
    values = parse_flags(command, 3)
    expected_flags = {"--root", "--gate", "--gpus", "--cpu-workers",
                      "--handover-pid"}
    if set(values) != expected_flags:
        raise ValueError("reviewed scheduler arguments changed")
    if Path(values["--root"]).resolve() != root:
        raise ValueError("reviewed scheduler controls another root")
    if Path(values["--gate"]).resolve() != gate_path:
        raise ValueError("reviewed scheduler uses another gate")
    recorded_gpus = [int(item) for item in values["--gpus"].split(",") if item]
    if recorded_gpus != gpus or int(values["--cpu-workers"]) != cpu_workers:
        raise ValueError("reviewed scheduler resource arguments changed")
    if int(values["--handover-pid"]) != previous_controller_pid:
        raise ValueError("original controller lineage changed")
    return values


def validate_handover_record(record, root, gate_path, expected_pid,
                             expected_birth_tick, gpus, cpu_workers):
    gate_sha256 = lib.digest(gate_path)
    if (record.get("schema") != "field_index_runtime_handover_v1"
            or record.get("status") != "scheduler_running"
            or record.get("gate") != str(gate_path)
            or record.get("gate_sha256") != gate_sha256):
        raise ValueError("current handover receipt is not the active reviewed scheduler")
    if record.get("previous_controller", {}).get("pid") != 910536:
        raise ValueError("original controller receipt changed")
    if record.get("workers_signalled") is not False or record.get(
            "attempts_preserved") is not True:
        raise ValueError("handover safety properties changed")
    if lib.digest(root / "plan.json") != record.get("original_plan_sha256"):
        raise RuntimeError("original plan changed")
    if lib.digest(root / "source_lock.json") != record.get(
            "original_source_lock_sha256"):
        raise RuntimeError("original source lock changed")
    validate_reviewed_controller_receipt(
        record.get("scheduler"), root, gate_path, expected_pid,
        expected_birth_tick, gpus, cpu_workers)
    return gate_sha256


def process_state(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def wait_stopped(receipt):
    for _ in range(100):
        if not lib.same_process(receipt):
            raise RuntimeError("reviewed controller exited while being paused")
        if process_state(receipt["pid"]) in ("T", "t"):
            return
        time.sleep(0.01)
    raise RuntimeError("reviewed controller did not enter a stopped state")


def wait_exited(receipt):
    for _ in range(200):
        if not lib.same_process(receipt):
            return
        time.sleep(0.05)
    raise RuntimeError("reviewed controller did not exit after exact SIGTERM")


def expected_worker_command(root, name, family, gate_path, gate_sha256):
    if family == "v2_native_incremental":
        return lib.v2_worker_command(root, name, gate_path, gate_sha256)
    return lib.original_worker_command(root, name)


def inspect_running_tasks(root, gate_path, gate_sha256, gate):
    """Fail closed on any scheduler-to-worker partial launch window."""
    result = {}
    for name, task in states(root).items():
        if task.get("status") != "running":
            continue
        attempts = task.get("attempts", [])
        if not attempts or task.get("pid") is None:
            raise RuntimeError("partially launched running task: " + name)
        if attempts[-1].get("number") != len(attempts) or attempts[-1].get(
                "output") != task.get("output"):
            raise RuntimeError("running task attempt receipt is inconsistent: " + name)
        receipt = lib.process_receipt(task["pid"])
        if receipt is None and lib.read(root / 'tasks' / (name + '.json')).get('status') != 'running':
            # A worker may finish after the initial task snapshot, while only
            # its parent controller is paused. It must not be restarted.
            continue
        if receipt is None or not lib.receipt_matches_started(receipt, task.get("started")):
            raise RuntimeError("running worker identity/start mismatch: " + name)
        identified_family, command = handover.worker_identity(
            root, name, gate_path, gate_sha256, receipt)
        if identified_family == "v2_native_incremental" and lib.route_task(task, gate) != (
                "v2_native_incremental"):
            raise RuntimeError("running v2 worker is outside its gate route: " + name)
        sidecar_path = Path(task.get("runtime_attempt_receipt", ""))
        expected_sidecar = lib.attempt_sidecar(root, task)
        if sidecar_path.resolve() != expected_sidecar.resolve() or not sidecar_path.is_file():
            raise RuntimeError("running task has no exact attempt sidecar: " + name)
        sidecar = lib.read(sidecar_path)
        if (sidecar.get("task") != name or sidecar.get("attempt") != len(attempts)
                or sidecar.get("worker_process") != receipt
                or sidecar.get("worker_command") != command
                or sidecar.get("status") not in ("running", "adopted_running",
                    "candidate_running", "complete", "failed")):
            raise RuntimeError("running task attempt sidecar is incomplete: " + name)
        # Preserve the already published family verbatim; it is more specific
        # than worker_identity's generic label for frozen-v1 workers.
        family = sidecar.get("runtime_family")
        if not isinstance(family, str) or not family:
            raise RuntimeError("running task has no runtime family: " + name)
        result[name] = dict(task=task, process=receipt, sidecar=str(sidecar_path),
            sidecar_sha256=lib.digest(sidecar_path), sidecar_value=sidecar,
            runtime_family=family)
    return result


def json_snapshot(path):
    data = Path(path).read_bytes()
    return dict(path=str(Path(path)), sha256=hashlib.sha256(data).hexdigest(),
                value=json.loads(data))


def archive_transition(root, record, running):
    path = root / "runtime_shared_gpu_archive" / (
        "controller-" + str(record["scheduler"]["pid"]) + "-b"
        + str(record["scheduler"]["birth_tick"]) + ".json")
    plan_snapshot = json_snapshot(root / "plan.json")
    status_paths = [root / "status.json", root / handover.STATUS_FILE]
    value = dict(schema="field_shared_gpu_transition_archive_v1", created=time.time(),
                 root=str(root), handover=json_snapshot(root / HANDOVER_RECORD),
                 plan=plan_snapshot,
                 source_lock_sha256=lib.digest(root / "source_lock.json"),
                 tasks={name: json_snapshot(root / "tasks" / (name + ".json"))
                     for name in plan_snapshot["value"]["tasks"]},
                 scheduler_status={str(path): json_snapshot(path)
                     for path in status_paths if path.is_file()},
                 running_workers=running)
    lib.atomic_json(path, value, fresh=True)
    return path


def create_policy(root, gate_path, old_scheduler, archive_path, gpus, cpu_workers,
                  slots_per_gpu):
    helper_paths = [Path(__file__).resolve(),
                    SCRIPTS / "run-field-index-runtime-handover.py",
                    SCRIPTS / "field_index_runtime_handover_lib.py",
                    REPOSITORY / "src/gmmapro/evaluation/field_suite.py"]
    policy = dict(schema="field_shared_gpu_resource_policy_v1", status="active",
        created=time.time(), root=str(root), gate=str(gate_path),
        gate_sha256=lib.digest(gate_path), previous_scheduler=old_scheduler,
        transition_archive=str(archive_path), gpus=gpus,
        maximum_gpu_devices=MAXIMUM_GPU_DEVICES,
        maximum_gpu_processes_per_device=slots_per_gpu,
        maximum_total_gpu_processes=MAXIMUM_GPU_DEVICES * slots_per_gpu,
        maximum_cpu_workers=cpu_workers,
        first_slot=dict(minimum_free_mib=FIRST_SLOT_FREE_MIB,
                        maximum_utilization_percent=20),
        second_slot=dict(operation="transfer", minimum_free_mib=SECOND_SLOT_FREE_MIB,
            maximum_utilization_percent=20,
            consecutive_samples=3, minimum_sample_interval_seconds=1,
            minimum_host_mem_available_bytes=SECOND_SLOT_HOST_GIB * (1 << 30),
            maximum_load_fraction=SECOND_SLOT_LOAD_FRACTION),
        third_slot=dict(enabled=slots_per_gpu >= 3, operation="transfer",
            minimum_free_mib=THIRD_SLOT_FREE_MIB, maximum_utilization_percent=10,
            consecutive_samples=3, minimum_sample_interval_seconds=1,
            minimum_host_mem_available_bytes=THIRD_SLOT_HOST_GIB * (1 << 30),
            maximum_load_fraction=THIRD_SLOT_LOAD_FRACTION),
        proposal_sharing=False, workers_signalled=False, attempts_preserved=True,
        worker_commands="unchanged reviewed handover helpers",
        timing_policy="resource receipts are provenance, not pooled latency claims",
        helpers={str(path): lib.digest(path) for path in helper_paths})
    path = root / POLICY_FILE
    lib.atomic_json(path, policy, fresh=True)
    return path, lib.digest(path), policy


def gpu_sample(index):
    command = ["nvidia-smi", "--id=" + str(index),
        "--query-gpu=name,uuid,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"]
    raw = subprocess.check_output(command, text=True).strip()
    name, uuid, free_mib, utilization = map(str.strip, raw.split(","))
    if GPU_IDENTITIES.get(index) != (name, uuid):
        raise RuntimeError('Physical GPU identity differs from the reviewed devices')
    return dict(index=index, name=name, uuid=uuid, free_mib=int(free_mib),
                utilization_percent=int(utilization), raw=raw, sampled_at=time.time())


def conservative_gpu_samples(gpus, active_counts, sample_fn=gpu_sample,
                             sleep_fn=time.sleep):
    """Use three >=1 s-spaced samples for every potentially shared device."""
    rows = {gpu: [sample_fn(gpu)] for gpu in gpus}
    shared = [gpu for gpu in gpus if active_counts.get(gpu, 0) >= 1]
    for _ in range(2):
        if not shared:
            break
        sleep_fn(1.0)
        for gpu in shared:
            rows[gpu].append(sample_fn(gpu))
    result = {}
    for gpu, samples in rows.items():
        result[gpu] = dict(samples=samples, index=gpu,
            name=samples[-1]["name"], uuid=samples[-1]["uuid"],
            free_mib=min(row["free_mib"] for row in samples),
            utilization_percent=max(row["utilization_percent"] for row in samples),
            raw=samples[-1]["raw"])
    return result


def gpu_slot_admissible(active_count, operation, sample, host_memory_bytes,
                        load, cpu_count, slots_per_gpu=2):
    if active_count < 0 or active_count >= slots_per_gpu:
        return False
    if "Blackwell" in sample.get("name", ""):
        return False
    if active_count == 0:
        return (sample["free_mib"] >= FIRST_SLOT_FREE_MIB
                and sample["utilization_percent"] <= 20)
    consecutive = sample.get("samples", [])
    if len(consecutive) != 3 or operation != "transfer":
        return False
    if active_count == 1:
        return (all(row["free_mib"] >= SECOND_SLOT_FREE_MIB
                    and row["utilization_percent"] <= 20 for row in consecutive)
                and host_memory_bytes >= SECOND_SLOT_HOST_GIB * (1 << 30)
                and load < SECOND_SLOT_LOAD_FRACTION * cpu_count)
    return (active_count == 2 and slots_per_gpu >= 3
            and all(row["free_mib"] >= THIRD_SLOT_FREE_MIB
                    and row["utilization_percent"] <= 10 for row in consecutive)
            and host_memory_bytes >= THIRD_SLOT_HOST_GIB * (1 << 30)
            and load < THIRD_SLOT_LOAD_FRACTION * cpu_count)


def choose_gpu(task, gpus, active_counts, samples, host_memory_bytes, load,
               cpu_count, slots_per_gpu=2, excluded=(), nontransfer_gpus=()):
    if sum(active_counts.get(gpu, 0) for gpu in gpus) >= (
            MAXIMUM_GPU_DEVICES * slots_per_gpu):
        return None
    # Fill an unused device before admitting a shared slot.
    for gpu in sorted(gpus, key=lambda item: (active_counts.get(item, 0), gpus.index(item))):
        if gpu in excluded:
            continue
        if active_counts.get(gpu, 0) and gpu in nontransfer_gpus:
            continue
        if gpu_slot_admissible(active_counts.get(gpu, 0), task.get("operation"),
                               samples[gpu], host_memory_bytes, load, cpu_count,
                               slots_per_gpu):
            return gpu
    return None


def active_map_rows(active, current, families):
    return [dict(name=name, physical_gpu=current[name].get("gpu"),
                 runtime_family=families.get(name))
            for name in sorted(active)
            if current[name].get("resource") == "gpu"]


def active_peer_rows(active, current, exclude=None):
    return [dict(name=name, physical_gpu=current[name].get("gpu"))
            for name in sorted(active) if name != exclude
            and current[name].get("resource") == "gpu"]


def resource_receipt_path(root, task):
    return root / "runtime_resources" / task["id"] / (
        "a" + str(len(task.get("attempts", []))) + ".json")


def write_resource_receipt(root, task, runtime_family, policy_sha256, active,
                           current, *, adopted, worker_command, slots_per_gpu=2,
                           active_families=None):
    peers = active_peer_rows(active, current, exclude=task["id"] if adopted else None)
    gpu = task.get("gpu")
    value = dict(schema="field_runtime_resource_v1", task=task["id"],
        attempt=len(task.get("attempts", [])), status="adopted_running" if adopted else "starting",
        created=time.time(), adopted=adopted,
        policy_mode="adopted" if adopted else "bounded_shared_policy",
        timing_scope=ADOPTED_TIMING_SCOPE if adopted else SHARED_TIMING_SCOPE,
        scheduling_scope="adopted" if adopted else "bounded_shared_policy",
        runtime_family=runtime_family, worker_command=worker_command,
        physical_gpu=gpu, maximum_gpu_processes_per_device=slots_per_gpu,
        maximum_gpu_devices=2, resource_policy_sha256=policy_sha256,
        active_gpu_peers_at_launch=peers,
        peer_snapshot_scope="adoption" if adopted else "immediately before launch",
        shared_device=(gpu is not None and any(row["physical_gpu"] == gpu for row in peers)),
        active_map_set_at_receipt=active_map_rows(
            active, current, active_families or {}),
        events=[dict(status="adopted_running" if adopted else "starting", time=time.time())])
    path = resource_receipt_path(root, task)
    lib.atomic_json(path, value, fresh=True)
    return path


def update_resource_receipt(path, **updates):
    if path is None or not Path(path).is_file():
        return
    value = lib.read(path)
    event = dict(time=time.time())
    event.update(updates)
    value.setdefault("events", []).append(event)
    value.update(updates, updated=event["time"])
    lib.atomic_json(path, value)


def append_tick(root, sequence, active, current, families, policy_sha256,
                gpu_samples, host_memory_bytes, load, cpu_count):
    row = dict(schema="field_shared_gpu_scheduling_tick_v1", sequence=sequence,
        time=time.time(), resource_policy_sha256=policy_sha256,
        active_map_set=active_map_rows(active, current, families),
        active_cpu_tasks=sorted(name for name in active
                                if current[name].get("resource") == "cpu"),
        gpu_samples={str(key): value for key, value in gpu_samples.items()},
        host=dict(mem_available_bytes=host_memory_bytes, load_1m=load,
                  cpu_count=cpu_count))
    path = root / TICK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(descriptor, (json.dumps(row, sort_keys=True) + "\n").encode())
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def shared_status(root, active, current, families, policy_sha256, failures,
                  slots_per_gpu, cpu_workers):
    counts = dict(Counter(task["status"] for task in current.values()))
    updated = time.time()
    lib.atomic_json(root / STATUS_FILE, dict(schema="field_shared_gpu_scheduler_v1",
        status=('running' if active or counts.get('pending') else
                'complete' if all(task['status']=='complete' for task in current.values()) else 'failed'),
        pid=os.getpid(), counts=counts,
        active={name: active[name] for name in sorted(active)},
        active_map_set=active_map_rows(active, current, families),
        maximum_gpu_devices=2, maximum_gpu_processes_per_device=slots_per_gpu,
        maximum_cpu_workers=cpu_workers, resource_policy_sha256=policy_sha256,
        failures=failures, updated=updated))
    # Preserve the compatibility shape consumed by existing monitors.
    lib.atomic_json(root / "status.json", dict(counts=counts, active=sorted(active),
        updated=updated, pid=os.getpid(), resource_override=HANDOVER_RECORD,
        runtime_status=STATUS_FILE))


def adopt_workers(root, gate_path, gate_sha256, gate, policy_sha256, slots_per_gpu):
    inspected = inspect_running_tasks(root, gate_path, gate_sha256, gate)
    current = states(root)
    active = {name: value["process"] for name, value in inspected.items()}
    families = {name: value["runtime_family"] for name, value in inspected.items()}
    sidecars = {name: Path(value["sidecar"]) for name, value in inspected.items()}
    resources = {}
    for name in sorted(active):
        task = current[name]
        resources[name] = write_resource_receipt(
            root, task, families[name], policy_sha256, active, current, adopted=True,
            worker_command=active[name]["command"], slots_per_gpu=slots_per_gpu,
            active_families=families)
    return active, families, sidecars, resources


def block_failed_dependencies(root, current):
    for name, task in current.items():
        if task["status"] == "pending" and any(
                current[dependency]["status"] in ("failed", "blocked")
                for dependency in task["needs"]):
            task.update(status="blocked", reason="dependency failed")
            lib.atomic_json(root / "tasks" / (name + ".json"), task)


def run_scheduler(root, gate_path, gpus, cpu_workers, slots_per_gpu, record,
                  policy_sha256):
    gate_sha256 = lib.digest(gate_path)
    gate = lib.validate_gate_receipt(gate_path, gate_sha256)
    failures = list(record.get("failures", []))
    with lock(root / "orchestrator.lock", False):
        check_sources(root)
        active, families, sidecars, resources = adopt_workers(
            root, gate_path, gate_sha256, gate, policy_sha256, slots_per_gpu)
        spawned = {}
        record.update(status="scheduler_running", scheduler=lib.process_receipt(os.getpid()),
            scheduler_started=time.time(), adopted=active, workers_signalled=False,
            attempts_preserved=True)
        record["new_resources"] = dict(gpus=gpus, maximum_gpus=len(gpus),
            maximum_gpu_devices=2, maximum_gpu_processes_per_device=slots_per_gpu,
            maximum_total_gpu_processes=2 * slots_per_gpu,
            maximum_cpu_workers=cpu_workers,
            resource_policy_sha256=policy_sha256)
        lib.atomic_json(root / HANDOVER_RECORD, record)
        tick = 0
        while True:
            policy_path = root / POLICY_FILE
            if lib.digest(policy_path) != policy_sha256:
                raise RuntimeError('Shared GPU policy changed during execution')
            for path, expected in lib.read(policy_path)['helpers'].items():
                if lib.digest(path) != expected:
                    raise RuntimeError('Shared GPU resource implementation changed: '+path)
            for name, receipt in list(active.items()):
                process = spawned.get(name)
                if process is not None:
                    process.poll()
                if lib.same_process(receipt):
                    continue
                task = lib.read(root / "tasks" / (name + ".json"))
                if task["status"] == "running":
                    task.update(status="failed", finished=time.time(),
                        error="worker exited without durable completion receipt")
                    lib.atomic_json(root / "tasks" / (name + ".json"), task)
                handover.update_finished_sidecar(root, task, sidecars.get(name))
                update_resource_receipt(resources.get(name), status=task.get("status"),
                    task_finished=task.get("finished"), final_output=task.get("output"))
                active.pop(name); spawned.pop(name, None); sidecars.pop(name, None)
                resources.pop(name, None); families.pop(name, None)

            current = states(root)
            block_failed_dependencies(root, current)
            current = states(root)
            ready = [task for task in current.values() if task["status"] == "pending"
                     and all(current[item]["status"] == "complete" for item in task["needs"])]
            gpu_counts = Counter(current[name].get("gpu") for name in active
                                 if current[name]["resource"] == "gpu")
            nontransfer_gpus = {current[name].get("gpu") for name in active
                if current[name]["resource"] == "gpu"
                and current[name].get("operation") != "transfer"}
            cpu_active = sum(current[name]["resource"] == "cpu" for name in active)
            memory = handover.available_bytes()
            load_value = os.getloadavg()[0]
            cpu_count = os.cpu_count() or 2
            samples = conservative_gpu_samples(gpus, gpu_counts)
            shared_launches = set()

            for task in ready:
                gpu = None
                if task["resource"] == "cpu":
                    if not handover.cpu_admissible(
                            cpu_active, cpu_workers, memory, load_value):
                        continue
                else:
                    gpu = choose_gpu(task, gpus, gpu_counts, samples, memory,
                                     load_value, cpu_count, slots_per_gpu,
                                     shared_launches, nontransfer_gpus)
                    if gpu is None:
                        continue
                lib.validate_gate_receipt(gate_path, gate_sha256)
                check_sources(root)
                route = lib.route_task(task, gate)
                attempt = len(task["attempts"]) + 1
                if attempt > 2:
                    task.update(status="failed", error="bounded retry budget exhausted")
                    lib.atomic_json(root / "tasks" / (task["id"] + ".json"), task)
                    continue
                task.update(status="running", gpu=gpu,
                    device=None if gpu is None else samples[gpu]["raw"], pid=None,
                    started=time.time(), output=str(root / "attempts" / task["id"]
                                                   / ("a" + str(attempt))))
                task["attempts"].append(dict(number=attempt, started=task["started"],
                    output=task["output"], runtime_family=route))
                task_path = root / "tasks" / (task["id"] + ".json")
                lib.atomic_json(task_path, task)
                resource = None
                try:
                    command = expected_worker_command(
                        root, task["id"], route, gate_path, gate_sha256)
                    launch_current = states(root)
                    resource = write_resource_receipt(root, task, route, policy_sha256,
                        active, launch_current, adopted=False, worker_command=command,
                        slots_per_gpu=slots_per_gpu, active_families=families)
                    process, receipt, sidecar = handover.launch_worker(
                        root, task, route, gate, gate_path, gate_sha256, gpu)
                    if receipt["command"] != command:
                        raise RuntimeError("reviewed worker command changed at launch")
                    task["pid"] = process.pid
                    task["runtime_attempt_receipt"] = str(sidecar)
                    lib.atomic_json(task_path, task)
                    update_resource_receipt(resource, status="running",
                                            worker_process=receipt)
                    active[task["id"]] = receipt; spawned[task["id"]] = process
                    sidecars[task["id"]] = sidecar; resources[task["id"]] = resource
                    families[task["id"]] = route
                    if gpu is None:
                        cpu_active += 1
                    else:
                        if gpu_counts[gpu] >= 1:
                            # A later shared slot must observe the effect of
                            # this launch in a new three-sample tick.
                            shared_launches.add(gpu)
                        gpu_counts[gpu] += 1
                        if task.get("operation") != "transfer":
                            nontransfer_gpus.add(gpu)
                except BaseException as error:
                    failed_sidecar = handover.fail_attempt_sidecar(
                        root, task, error, "launch_" + task["id"])
                    task.update(status="failed", finished=time.time(), error=repr(error),
                        traceback=traceback.format_exc(),
                        runtime_attempt_receipt=str(failed_sidecar))
                    lib.atomic_json(task_path, task)
                    update_resource_receipt(resource, status="failed",
                                            failure=failure(error, "launch_" + task["id"]))
                    failures.append(failure(error, "launch_" + task["id"]))

            current = states(root)
            append_tick(root, tick, active, current, families, policy_sha256,
                        samples, memory, load_value, cpu_count)
            tick += 1
            shared_status(root, active, current, families, policy_sha256, failures,
                          slots_per_gpu, cpu_workers)
            counts = Counter(task["status"] for task in current.values())
            if not active and not counts.get("pending"):
                record.update(status="complete" if not counts.get("failed") else "failed",
                    scheduler_finished=time.time(), final_counts=dict(counts), failures=failures)
                lib.atomic_json(root / HANDOVER_RECORD, record)
                break
            time.sleep(30)


def transition(root, gate_path, expected_pid, expected_birth_tick, gpus, cpu_workers,
               slots_per_gpu):
    gate_sha256 = lib.digest(gate_path)
    gate = lib.validate_gate_receipt(gate_path, gate_sha256)
    if Path(gate["source_root"]).resolve() != root:
        raise ValueError("gate/source root mismatch")
    check_sources(root)
    record_path = root / HANDOVER_RECORD
    record = lib.read(record_path)
    validate_handover_record(record, root, gate_path, expected_pid,
                             expected_birth_tick, gpus, cpu_workers)
    old_scheduler = record["scheduler"]
    if not lib.same_process(old_scheduler):
        raise RuntimeError("reviewed controller receipt is not its live exact process")

    paused = False
    pending_written = False
    try:
        os.kill(expected_pid, signal.SIGSTOP)
        paused = True
        wait_stopped(old_scheduler)
        # With the controller paused, its task-launch critical section cannot
        # advance while exact active workers and all task receipts are checked.
        running = inspect_running_tasks(root, gate_path, gate_sha256, gate)
        archive = archive_transition(root, record, running)
        policy_path, policy_sha256, _ = create_policy(
            root, gate_path, old_scheduler, archive, gpus, cpu_workers, slots_per_gpu)
        pending = dict(record)
        pending.update(status="resource_handover_pending", updated=time.time(),
            resource_transition=dict(previous_scheduler=old_scheduler,
                previous_adopted=record.get("adopted"),
                archive=str(archive), resource_policy=str(policy_path),
                resource_policy_sha256=policy_sha256,
                workers_signalled=False, attempts_preserved=True))
        lib.atomic_json(record_path, pending)
        pending_written = True
        if not lib.same_process(old_scheduler):
            raise RuntimeError("reviewed controller changed before exact SIGTERM")
        os.kill(expected_pid, signal.SIGTERM)
        os.kill(expected_pid, signal.SIGCONT)
        paused = False
        wait_exited(old_scheduler)
        run_scheduler(root, gate_path, gpus, cpu_workers, slots_per_gpu, pending,
                      policy_sha256)
    except BaseException:
        # Before termination, return the reviewed controller to its former
        # runnable/compatible state.  After termination, preserve a durable
        # failure rather than starting another controller or touching workers.
        if paused and lib.same_process(old_scheduler):
            if pending_written:
                lib.atomic_json(record_path, record)
            os.kill(expected_pid, signal.SIGCONT)
        elif pending_written:
            failed = lib.read(record_path)
            failed.update(status="scheduler_failed", updated=time.time(),
                failures=list(failed.get("failures", []))
                         + [failure(sys.exc_info()[1], "shared_gpu_controller")])
            lib.atomic_json(record_path, failed)
        raise


def detached_command(args):
    return [sys.executable, str(Path(__file__).resolve()), "launch",
        "--root", str(args.root), "--gate", str(args.gate),
        "--gpus", args.gpus, "--cpu-workers", str(args.cpu_workers),
        "--slots-per-gpu", str(args.slots_per_gpu),
        "--controller-pid", str(args.controller_pid),
        "--controller-birth-tick", str(args.controller_birth_tick)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "status"))
    parser.add_argument("--root", type=Path,
                        default=Path("/runs/outdoor-field-v1-full-20260929"))
    parser.add_argument("--gate", type=Path,
                        default=Path("/runs/outdoor-field-index-v2-handover-gate-driver-20260929.json"))
    parser.add_argument("--gpus", default="3,6")
    parser.add_argument("--cpu-workers", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--slots-per-gpu", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--controller-pid", type=int)
    parser.add_argument("--controller-birth-tick", type=int)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve(); args.gate = args.gate.resolve()
    if args.action == "status":
        names = [HANDOVER_RECORD, POLICY_FILE, STATUS_FILE]
        print(json.dumps({name: lib.read(args.root / name)
                          if (args.root / name).is_file() else None for name in names}, indent=2))
        return
    if args.controller_pid is None or args.controller_birth_tick is None:
        parser.error("launch requires exact --controller-pid and --controller-birth-tick")
    gpus = [int(item) for item in args.gpus.split(",") if item]
    if len(gpus) != 2 or len(set(gpus)) != 2:
        parser.error("exactly two distinct physical GPUs are required")
    if args.detach:
        command = detached_command(args)
        log_path = args.root / "runtime_shared_gpu_scheduler.log"
        with log_path.open("a") as log:
            process = subprocess.Popen(command, cwd=str(REPOSITORY), env=environment(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(json.dumps(lib.wait_process_receipt(process.pid, command)))
        return
    with lock(args.root / 'runtime_shared_gpu_transition.lock', False):
        transition(args.root, args.gate, args.controller_pid,
                   args.controller_birth_tick, gpus, args.cpu_workers,
                   args.slots_per_gpu)


if __name__ == "__main__":
    main()
