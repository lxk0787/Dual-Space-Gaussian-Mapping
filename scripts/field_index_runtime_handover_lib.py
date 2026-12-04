"""Fail-closed receipts and routing for the selected-R field-index handover."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


SCENES = (("kitti360", "kitti360-0000"),
          ("semantickitti", "semantickitti-0008"))
EXPECTED_COMMIT = "6f442bd9cb784392b11f2a52bb7bf6152c34f440"
SURFACE_KEYS = {"xyz", "labels", "confidence", "instance_ids"}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value, *, fresh=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fresh and path.exists():
        raise FileExistsError("preserve existing handover artifact: " + str(path))
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(str(temporary), str(path))


def process_receipt(pid):
    try:
        folder = Path("/proc") / str(pid)
        fields = (folder / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        command = (folder / "cmdline").read_bytes().decode().strip("\0").split("\0")
        return dict(pid=int(pid), birth_tick=int(fields[19]), command=command)
    except (FileNotFoundError, ProcessLookupError):
        return None


def same_process(receipt):
    if not receipt or not all(key in receipt for key in ("pid", "birth_tick", "command")):
        return False
    identity = {key: receipt[key] for key in ("pid", "birth_tick", "command")}
    return process_receipt(receipt["pid"]) == identity


def wait_process_receipt(pid, command):
    for _ in range(100):
        receipt = process_receipt(pid)
        if receipt is not None and receipt["command"] == command:
            return receipt
        time.sleep(0.01)
    raise RuntimeError("spawned process did not expose its exact command")


def process_start_epoch(receipt):
    ticks_per_second = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    boot_epoch = time.time() - uptime
    return boot_epoch + float(receipt["birth_tick"]) / ticks_per_second


def receipt_matches_started(receipt, started, tolerance_seconds=5.0):
    return (receipt is not None and started is not None
            and abs(process_start_epoch(receipt) - float(started)) <= tolerance_seconds)


def add_lock(locked, path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("missing gate artifact: " + str(path))
    locked[str(path)] = digest(path)


def require_task(root, name, status="complete", operation=None):
    path = root / "tasks" / (name + ".json")
    value = read(path)
    if value.get("id") != name or value.get("status") != status:
        raise ValueError("task is not " + status + ": " + name)
    if operation is not None and value.get("operation") != operation:
        raise ValueError("task operation mismatch: " + name)
    return path, value


def task_output(root, name):
    _, value = require_task(root, name)
    output = Path(value.get("output", "")).resolve()
    if not output.is_dir():
        raise ValueError("missing task output: " + name)
    return output


def validate_selected_r(selection):
    if (selection.get("status") != "frozen" or selection.get("accepted") is not True
            or selection.get("variant") != "R" or selection.get("stage") != "R"
            or float(selection.get("diffusion_lambda")) != 0.1):
        raise ValueError("handover requires the frozen accepted R selection")


def only_engine_difference(reference, candidate):
    left, right = dict(reference), dict(candidate)
    engines = (left.pop("support_engine", None), right.pop("support_engine", None))
    if engines != ("native", "native_incremental"):
        raise ValueError("runtime change must be native -> native_incremental")
    if left != right:
        changed = sorted(key for key in set(left) | set(right)
                         if left.get(key) != right.get(key))
        raise ValueError("non-engine field difference: " + ",".join(changed))


def validate_runtime_receipt(receipt):
    if (receipt.get("schema") != "outdoor_field_runtime_receipt_v1"
            or receipt.get("commit") != EXPECTED_COMMIT):
        raise ValueError("unapproved v2 runtime receipt")
    files = receipt.get("files", {})
    if not files:
        raise ValueError("runtime receipt has no implementation files")
    changed = [path for path, sha in files.items()
               if not Path(path).is_file() or digest(path) != sha]
    if changed:
        raise RuntimeError("runtime implementation changed: " + ", ".join(changed))


def validate_proof(proof, candidate_manifest, reference_manifest):
    if (proof.get("status") != "passed"
            or proof.get("every_frame_labels_exact") is not True
            or set(proof.get("surface_exact", {})) != SURFACE_KEYS
            or not all(proof["surface_exact"].values())):
        raise ValueError("replay proof is not bit-exact")
    frames = candidate_manifest.get("frames")
    if not isinstance(frames, int) or frames <= 0:
        raise ValueError("proof has no complete frame count")
    if frames != reference_manifest.get("frames") or frames != proof.get("frames"):
        raise ValueError("proof frame counts differ")


def validate_parity_root(source_root, proof_root, stage, locked):
    status_path = proof_root / "status.json"
    status = read(status_path)
    if status.get("status") != "passed":
        raise ValueError(stage + " parity root is not fully passed")
    add_lock(locked, status_path)
    runtimes = []
    records = {}
    for _, key in SCENES:
        task = status.get("tasks", {}).get(key, {})
        if task.get("status") != "passed":
            raise ValueError(stage + " parity task is not passed: " + key)
        command = task.get("command", [])
        if "--stage" not in command or command[command.index("--stage") + 1] != stage:
            raise ValueError("parity command stage mismatch: " + key)
        candidate = proof_root / key
        candidate_manifest_path = candidate / "manifest.json"
        candidate_manifest = read(candidate_manifest_path)
        reference_task, reference_value = require_task(
            source_root, "replay-" + stage + "-" + key, operation="replay")
        if reference_value.get("params", {}).get("variant") != stage:
            raise ValueError("reference task variant mismatch: " + key)
        reference = Path(reference_value["output"]).resolve()
        reference_manifest_path = reference / "manifest.json"
        reference_manifest = read(reference_manifest_path)
        if (candidate_manifest.get("status") != "complete"
                or candidate_manifest.get("stage") != stage
                or candidate_manifest.get("mode") != "replay"
                or candidate_manifest.get("accuracy_evaluated") is not False
                or reference_manifest.get("status") != "complete"
                or reference_manifest.get("stage") != stage):
            raise ValueError("incomplete replay pair: " + stage + "/" + key)
        if candidate_manifest.get("source_replay_sha256") != reference_manifest.get(
                "source_replay_sha256"):
            raise ValueError("candidate/reference cache hashes differ: " + key)
        only_engine_difference(reference_manifest["resolved_field"],
                               candidate_manifest["resolved_field"])
        proof_path = proof_root / (key + "-parity.json")
        proof = read(proof_path)
        validate_proof(proof, candidate_manifest, reference_manifest)
        expected_manifests = {
            str(reference_manifest_path): digest(reference_manifest_path),
            str(candidate_manifest_path): digest(candidate_manifest_path),
        }
        if proof.get("source_manifests") != expected_manifests:
            raise ValueError("proof manifest hashes do not bind current files: " + key)
        for directory, manifest in ((candidate, candidate_manifest),
                                    (reference, reference_manifest)):
            raw = directory / "raw_predictions/gmmap.npz"
            if manifest.get("surface_sha256") != digest(raw):
                raise ValueError("surface does not match replay manifest: " + str(raw))
            add_lock(locked, raw)
            add_lock(locked, directory / "decoded_label_signatures.json")
        runtime_path = candidate / "runtime_implementation.json"
        runtime = read(runtime_path)
        validate_runtime_receipt(runtime)
        runtimes.append(runtime)
        for path in (reference_task, reference_manifest_path, candidate_manifest_path,
                     proof_path, runtime_path, candidate / "frame_timing.json"):
            add_lock(locked, path)
        records[key] = dict(frames=proof["frames"], proof=str(proof_path.resolve()),
                            candidate=str(candidate.resolve()), reference=str(reference),
                            reference_resolved_field=reference_manifest["resolved_field"],
                            source_replay_sha256=candidate_manifest["source_replay_sha256"])
    if any(runtime != runtimes[0] for runtime in runtimes[1:]):
        raise ValueError(stage + " parity scenes used different runtime implementations")
    return runtimes[0], records


def validate_online_parity(source_root, locked):
    task_path, task = require_task(source_root, "parity", operation="parity")
    output = Path(task.get("output", "")).resolve()
    proof_path = output / "parity.json"
    rows = read(proof_path)
    if not isinstance(rows, list) or {row.get("scene") for row in rows} != {
            key for _, key in SCENES}:
        raise ValueError("online parity does not contain both development scenes")
    required = ("per_frame_identity_equal", "surface_equal", "exported_labels_equal")
    if not all(all(row.get(key) is True for key in required) for row in rows):
        raise ValueError("original full-online parity did not pass")
    add_lock(locked, task_path)
    add_lock(locked, proof_path)
    for _, key in SCENES:
        online_task, online = require_task(source_root, "online-" + key, operation="online")
        online_output = Path(online["output"]).resolve()
        for path in (online_task, online_output / "field_observations.json",
                     online_output / "raw_predictions/gmmap.npz",
                     online_output / "manifest.json"):
            add_lock(locked, path)
    return str(proof_path.resolve())


def validate_dual_stage_parity(parities, runtimes):
    if set(parities) != {"F", "R"} or set(runtimes) != {"F", "R"}:
        raise ValueError("handover requires complete F and selected-R parity")
    if runtimes["F"] != runtimes["R"]:
        raise ValueError("F and selected-R parity used different runtime implementations")
    for _, key in SCENES:
        if key not in parities["F"] or key not in parities["R"]:
            raise ValueError("F/R proof is missing development scene: " + key)
        if (parities["F"][key].get("frames") != parities["R"][key].get("frames")
                or parities["F"][key].get("source_replay_sha256")
                != parities["R"][key].get("source_replay_sha256")):
            raise ValueError("F/R scope mismatch: " + key)


def task_contract(task):
    return {key: task.get(key) for key in ("id", "operation", "scene", "needs",
                                           "resource", "params")}


def pending_transfer_contracts(source_root):
    result = {}
    for path in sorted((source_root / "tasks").glob("*.json")):
        task = read(path)
        if task.get("status") == "pending" and task.get("operation") == "transfer":
            result[task["id"]] = task_contract(task)
    if not result:
        raise ValueError("no pending transfer tasks exist at the handover gate")
    return result


def check_original_sources(source_root):
    from gmmapro.evaluation.field_suite import check_sources
    check_sources(source_root)


def create_gate_receipt(source_root, worktree, f_root, r_root, implementation_paths):
    source_root, worktree = Path(source_root).resolve(), Path(worktree).resolve()
    locked = {}
    check_original_sources(source_root)
    plan = source_root / "plan.json"
    source_lock = source_root / "source_lock.json"
    add_lock(locked, plan)
    add_lock(locked, source_lock)
    select_task, select = require_task(source_root, "select", operation="select")
    selection_path = Path(select["output"]).resolve() / "selection.json"
    selection = read(selection_path)
    validate_selected_r(selection)
    add_lock(locked, select_task)
    add_lock(locked, selection_path)
    online_parity = validate_online_parity(source_root, locked)
    f_runtime, f_records = validate_parity_root(source_root, Path(f_root).resolve(), "F", locked)
    r_runtime, r_records = validate_parity_root(source_root, Path(r_root).resolve(), "R", locked)
    validate_dual_stage_parity({"F": f_records, "R": r_records},
                               {"F": f_runtime, "R": r_runtime})
    selected_fields = [r_records[key]["reference_resolved_field"] for _, key in SCENES]
    if any(field != selected_fields[0] for field in selected_fields[1:]):
        raise ValueError("selected-R reference field differs by development scene")
    config = (worktree / "configs/benchmark/outdoor_field_index_v2.json").resolve()
    if str(config) not in f_runtime["files"]:
        raise ValueError("runtime receipt does not bind the v2 config")
    for path in implementation_paths:
        add_lock(locked, path)
    whitelist = pending_transfer_contracts(source_root)
    return dict(schema="field_index_runtime_handover_gate_v1", status="passed",
                created=time.time(), source_root=str(source_root), worktree=str(worktree),
                selected=dict(variant="R", stage="R", diffusion_lambda=0.1,
                              selection_path=str(selection_path)),
                original_plan_sha256=digest(plan), original_source_lock_sha256=digest(source_lock),
                online_parity=online_parity,
                replay_parity={"F": f_records, "R": r_records},
                selected_reference_field=selected_fields[0],
                runtime_implementation=f_runtime,
                runtime_implementation_sha256=hashlib.sha256(json.dumps(
                    f_runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                eligible_pending_transfers=whitelist, locked_files=locked,
                policy=dict(maximum_gpus=2, maximum_cpu_workers=6,
                            adopted_v1_workers_remain_v1=True,
                            development_seed0_reuses_v1_online=True,
                            scoring_uses_frozen_v1_worker=True,
                            timing_families_must_not_be_pooled=True,
                            no_retune_or_threshold_change=True))


def validate_gate_receipt(path, expected_sha256=None):
    path = Path(path).resolve()
    if expected_sha256 is not None and digest(path) != expected_sha256:
        raise RuntimeError("handover gate receipt hash changed")
    receipt = read(path)
    if receipt.get("schema") != "field_index_runtime_handover_gate_v1" or receipt.get(
            "status") != "passed":
        raise ValueError("invalid handover gate receipt")
    validate_selected_r(dict(status="frozen", accepted=True, **receipt["selected"]))
    source_root = Path(receipt["source_root"])
    if digest(source_root / "plan.json") != receipt["original_plan_sha256"]:
        raise RuntimeError("original plan changed")
    if digest(source_root / "source_lock.json") != receipt["original_source_lock_sha256"]:
        raise RuntimeError("original source lock changed")
    changed = [name for name, sha in receipt.get("locked_files", {}).items()
               if not Path(name).is_file() or digest(name) != sha]
    if changed:
        raise RuntimeError("handover gate artifact changed: " + ", ".join(changed))
    validate_runtime_receipt(receipt["runtime_implementation"])
    worktree = Path(receipt["worktree"])
    current_commit = subprocess.check_output(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    current_dirty = subprocess.check_output(
        ["git", "-C", str(worktree), "status", "--short"], text=True)
    runtime = receipt["runtime_implementation"]
    if current_commit != runtime["commit"] or current_dirty != runtime.get("dirty"):
        raise RuntimeError("v2 worktree commit/dirty state changed after parity")
    check_original_sources(source_root)
    return receipt


def original_worker_command(root, name):
    script = Path(__file__).resolve().parents[1] / "scripts/run-outdoor-field-suite.py"
    return [sys.executable, str(script), "worker", "--root", str(Path(root).resolve()),
            "--task", name]


def v2_worker_command(root, name, gate_path, gate_sha256):
    script = Path(__file__).resolve().parent / "run-field-index-v2-transfer-worker.py"
    return [sys.executable, str(script), "--root", str(Path(root).resolve()),
            "--task", name, "--gate", str(Path(gate_path).resolve()),
            "--gate-sha256", gate_sha256]


def is_worker(receipt, command):
    return bool(receipt and receipt.get("command") == command)


def is_development_seed0_reuse(task):
    return task.get("scene") in {key for _, key in SCENES} and int(
        task.get("params", {}).get("seed", -1)) == 0


def route_task(task, gate):
    if task.get("operation") != "transfer":
        return "v1_frozen_nontransfer"
    expected = gate.get("eligible_pending_transfers", {}).get(task.get("id"))
    if expected is None:
        raise RuntimeError("pending transfer is outside the explicit handover whitelist: "
                           + str(task.get("id")))
    if task_contract(task) != expected:
        raise RuntimeError("whitelisted transfer contract changed: " + task["id"])
    if is_development_seed0_reuse(task):
        return "v1_native_reused_online"
    return "v2_native_incremental"


def build_v2_candidate_command(task, root, gate):
    if route_task(task, gate) != "v2_native_incremental":
        raise ValueError("task is not a v2 transfer mapping attempt")
    from gmmapro.evaluation.field_suite import PROPOSALS, output
    worktree = Path(gate["worktree"])
    sensor_path = Path(root) / "sensors" / (task["scene"] + "-s" + str(
        task["params"]["seed"]) + ".json")
    sensor = read(sensor_path)
    proposal = PROPOSALS.get(task["scene"]) or str(output(root, "proposal-" + task["scene"]))
    return [sys.executable, str(worktree / "scripts/run-outdoor-field-candidate.py"),
            "--mode", "online", "--dataset", sensor["dataset"], "--stage", "R",
            "--diffusion-lambda", "0.1", "--config",
            str(worktree / "configs/benchmark/outdoor_field_index_v2.json"),
            "--output", str(Path(task["output"])), "--gpu", str(task["gpu"]),
            "--proposals", str(proposal), "--sensor-job", str(sensor_path)]


def attempt_sidecar(root, task):
    return Path(root) / "runtime_attempts" / task["id"] / (
        "a" + str(len(task.get("attempts", []))) + ".json")


def status_counts(root):
    return dict(Counter(read(path).get("status") for path in (Path(root) / "tasks").glob("*.json")))
