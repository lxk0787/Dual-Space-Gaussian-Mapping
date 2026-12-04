#!/usr/bin/env python3
"""Replay the frozen selected R field on v2 CPU index and prove bit-exact parity.

This is an isolated correctness gate.  It never scores predictions, starts a
transfer task, edits the frozen suite, or treats an F replay as evidence for R.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


SCENES = (("kitti360", "kitti360-0000"),
          ("semantickitti", "semantickitti-0008"))
EXPECTED_WORKTREE_COMMIT = "6f442bd9cb784392b11f2a52bb7bf6152c34f440"
EXPECTED_WORKTREE_DIRTY = "?? third_party\n"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(str(temporary), str(path))


def failure(error, phase):
    return dict(phase=phase, type=type(error).__name__, message=str(error),
                traceback=traceback.format_exc(), time=time.time())


def process_receipt(pid):
    """Return PID-reuse-safe identity: PID, /proc birth tick and exact argv."""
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
    if receipt is None or not all(key in receipt for key in ("pid", "birth_tick", "command")):
        return False
    identity = {key: receipt[key] for key in ("pid", "birth_tick", "command")}
    return process_receipt(receipt["pid"]) == identity


def wait_process_receipt(pid, command):
    """Wait through fork/exec so the receipt contains the launched argv, not its parent."""
    for _ in range(100):
        receipt = process_receipt(pid)
        if receipt is not None and receipt["command"] == command:
            return receipt
        time.sleep(0.01)
    raise RuntimeError("spawned process did not expose the exact expected command")


def controller_environment(worktree):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(worktree / "src"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONUNBUFFERED="1")
    return env


def claim_controller(output):
    lock_path = output / "controller.lock"
    lock_stream = lock_path.open("a")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_stream.close()
        raise RuntimeError("another controller holds this output directory")
    receipt_path = output / "controller.json"
    if receipt_path.exists():
        previous = read(receipt_path)
        if same_process(previous):
            lock_stream.close()
            raise RuntimeError("the recorded controller is still running")
        lock_stream.close()
        raise RuntimeError("preserve this completed/failed attempt; use a NEW output directory")
    receipt = process_receipt(os.getpid())
    if receipt is None:
        raise RuntimeError("cannot record controller process identity")
    receipt.update(started=time.time(), schema="field_selected_index_controller_v1")
    atomic_json(receipt_path, receipt)
    return lock_stream


def task(root, name):
    path = root / "tasks" / (name + ".json")
    value = read(path)
    return path, value


def require_complete_task(root, name, operation=None):
    path, value = task(root, name)
    if value.get("id") != name or value.get("status") != "complete":
        raise ValueError("required frozen task is not complete: " + name)
    if operation is not None and value.get("operation") != operation:
        raise ValueError("unexpected frozen task operation: " + name)
    output = Path(value.get("output", "")).resolve()
    if not output.is_dir():
        raise ValueError("missing frozen task output: " + name)
    return path, value, output


def validate_selection(selection):
    if (selection.get("status") != "frozen" or selection.get("variant") != "R"
            or selection.get("stage") != "R" or selection.get("accepted") is not True):
        raise ValueError("the frozen development selection must be accepted variant/stage R")
    if float(selection.get("diffusion_lambda")) != 0.1:
        raise ValueError("unexpected selected R diffusion strength")


def only_engine_difference(reference_field, candidate_field):
    left, right = dict(reference_field), dict(candidate_field)
    engines = (left.pop("support_engine", None), right.pop("support_engine", None))
    if engines != ("native", "native_incremental"):
        raise ValueError("expected native -> native_incremental support engine")
    if left != right:
        changed = sorted(set(left) | set(right))
        changed = [key for key in changed if left.get(key) != right.get(key)]
        raise ValueError("non-performance field config difference: " + ",".join(changed))


def check_original_sources(source_root, worktree, env):
    code = ("from pathlib import Path; "
            "from gmmapro.evaluation.field_suite import check_sources; "
            "check_sources(Path(__import__('sys').argv[1]))")
    subprocess.run([sys.executable, "-c", code, str(source_root)], cwd=str(worktree),
                   env=env, check=True, stdout=subprocess.DEVNULL)


def expected_runtime_receipt(config, config_path, worktree):
    files = {str(config_path.resolve()): digest(config_path)}
    for key, module in (("native_build", "gmmap_cpp"),
                        ("support_index_build", "gmmap_support_incremental")):
        if key not in config:
            continue
        binaries = sorted((Path(config[key]) / "python").glob(module + "*.so"))
        if len(binaries) != 1:
            raise ValueError("exactly one compiled native runtime required: " + key)
        binary = binaries[0].resolve()
        sha = digest(binary)
        if config.get(key + "_sha256") not in (None, sha):
            raise ValueError("compiled native binary does not match config: " + key)
        files[str(binary)] = sha
    for path in sorted((worktree / "src/gmmapro/outdoor").glob("*.py")):
        files[str(path.resolve())] = digest(path)
    runner = (worktree / "scripts/run-outdoor-field-candidate.py").resolve()
    files[str(runner)] = digest(runner)
    return dict(schema="outdoor_field_runtime_receipt_v1", files=files,
                commit=subprocess.check_output(
                    ["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip(),
                dirty=subprocess.check_output(
                    ["git", "-C", str(worktree), "status", "--short"], text=True))


def add_file(files, path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("missing frozen input: " + str(path))
    files[str(path)] = digest(path)


def build_context(source_root, worktree, controller):
    config_path = (worktree / "configs/benchmark/outdoor_field_index_v2.json").resolve()
    runner = (worktree / "scripts/run-outdoor-field-candidate.py").resolve()
    validator = (worktree / "scripts/validate-field-index-replay-parity.py").resolve()
    for path in (config_path, runner, validator, controller):
        if not Path(path).is_file():
            raise ValueError("required implementation file is absent: " + str(path))
    config = read(config_path)
    candidate_field = dict(config["field"], stage="R")
    if candidate_field.get("device") != "cpu":
        raise ValueError("selected index parity must be CPU-only")
    runtime = expected_runtime_receipt(config, config_path, worktree)
    if runtime["commit"] != EXPECTED_WORKTREE_COMMIT:
        raise ValueError("unexpected performance worktree commit: " + runtime["commit"])
    if runtime["dirty"] != EXPECTED_WORKTREE_DIRTY:
        raise ValueError("performance worktree has unpinned changes: " + runtime["dirty"])

    select_task_path, _, select_output = require_complete_task(source_root, "select", "select")
    selection_path = select_output / "selection.json"
    selection = read(selection_path)
    validate_selection(selection)

    frozen = {}
    for path in (source_root / "source_lock.json", source_root / "plan.json",
                 select_task_path, selection_path, config_path, runner, validator, controller):
        add_file(frozen, path)
    for path in runtime["files"]:
        add_file(frozen, path)

    scenes = {}
    for dataset, key in SCENES:
        capture_task_path, capture_task, capture = require_complete_task(
            source_root, "capture-" + key, "capture")
        reference_task_path, reference_task, reference = require_complete_task(
            source_root, "replay-R-" + key, "replay")
        if reference_task.get("params", {}).get("variant") != "R":
            raise ValueError("reference task is not the R variant: " + key)
        capture_manifest = capture / "replay/manifest.json"
        reference_manifest = reference / "manifest.json"
        cache = read(capture_manifest)
        manifest = read(reference_manifest)
        if cache.get("status") != "complete" or cache.get("gt_used") is not False:
            raise ValueError("capture cache is incomplete or used GT: " + key)
        if (manifest.get("status") != "complete" or manifest.get("stage") != "R"
                or manifest.get("mode") != "replay"
                or manifest.get("accuracy_evaluated") is not False):
            raise ValueError("frozen replay-R is not a complete no-score replay: " + key)
        if manifest.get("source_replay_sha256") != digest(capture_manifest):
            raise ValueError("replay-R does not bind the selected capture cache: " + key)
        only_engine_difference(manifest["resolved_field"], candidate_field)

        paths = [capture_task_path, reference_task_path, capture_manifest,
                 capture / "replay/query_features.npz", capture / "manifest.json",
                 capture / "startup_resolved_config.json",
                 capture / "raw_predictions/gmmap_instance_decode_inputs.npz",
                 reference_manifest, reference / "resolved_config.json",
                 reference / "decoded_label_signatures.json",
                 reference / "frame_timing.json", reference / "raw_predictions/gmmap.npz"]
        for path in paths:
            add_file(frozen, path)
        scenes[key] = dict(dataset=dataset, capture=str(capture),
                           cache=str((capture / "replay").resolve()),
                           reference=str(reference))
    return dict(config=str(config_path), runner=str(runner), validator=str(validator),
                runtime=runtime, frozen_files=frozen, selection=selection, scenes=scenes)


def assert_frozen(context):
    changed = [path for path, sha in context["frozen_files"].items()
               if not Path(path).is_file() or digest(path) != sha]
    if changed:
        raise RuntimeError("frozen parity input changed: " + ", ".join(changed))


def replay_command(context, key, destination):
    scene = context["scenes"][key]
    command = [sys.executable, context["runner"], "--mode", "replay",
               "--dataset", scene["dataset"], "--stage", "R",
               "--config", context["config"], "--output", str(destination),
               "--reference", scene["capture"], "--replay", scene["cache"]]
    forbidden = {"score", "transfer", "online", "capture", "F"}
    if forbidden.intersection(command):
        raise AssertionError("selected parity command escaped the R replay-only scope")
    return command


def validate_candidate(context, key, destination):
    receipt = read(destination / "runtime_implementation.json")
    if receipt != context["runtime"]:
        raise RuntimeError("runtime implementation does not match the frozen receipt")
    manifest = read(destination / "manifest.json")
    reference = Path(context["scenes"][key]["reference"])
    expected_replay = digest(Path(context["scenes"][key]["cache"]) / "manifest.json")
    if (manifest.get("status") != "complete" or manifest.get("mode") != "replay"
            or manifest.get("stage") != "R" or manifest.get("accuracy_evaluated") is not False
            or manifest.get("source_replay_sha256") != expected_replay):
        raise RuntimeError("candidate is not a complete selected-R CPU replay")
    only_engine_difference(read(reference / "manifest.json")["resolved_field"],
                           manifest["resolved_field"])


def validate_proof(proof):
    value = read(proof)
    expected = {"xyz", "labels", "confidence", "instance_ids"}
    if (value.get("status") != "passed"
            or value.get("every_frame_labels_exact") is not True
            or set(value.get("surface_exact", {})) != expected
            or not all(value["surface_exact"].values())):
        raise RuntimeError("parity proof is not exact for every frame and surface array")


def status_write(output, tasks, status, failures=None):
    atomic_json(output / "status.json", dict(
        schema="field_selected_index_parity_v1", status=status,
        selected_variant="R", selected_stage="R", maximum_cpu_workers=2,
        gpu_used=False, scoring_run=False, transfer_started=False,
        tasks=tasks, failures=failures or [], updated=time.time()))


def run_controller(source_root, worktree, output, controller):
    env = controller_environment(worktree)
    check_original_sources(source_root, worktree, env)
    context = build_context(source_root, worktree, controller)
    assert_frozen(context)
    atomic_json(output / "source_lock.json", dict(
        schema="field_selected_index_parity_lock_v1",
        worktree=str(worktree), source_root=str(source_root),
        selected_variant="R", selected_stage="R",
        runtime_implementation=context["runtime"], files=context["frozen_files"]))

    active = {}
    tasks = {}
    for _, key in SCENES:  # Exactly two CPU replay workers; no GPU process exists.
        destination = output / key
        command = replay_command(context, key, destination)
        record = dict(status="starting", command=command, destination=str(destination),
                      reference=context["scenes"][key]["reference"], failures=[])
        tasks[key] = record
        try:
            log = (output / (key + ".log")).open("xb")
            process = subprocess.Popen(command, cwd=str(worktree), env=env, stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                receipt = wait_process_receipt(process.pid, command)
            except BaseException:
                process.terminate()
                process.wait()
                log.close()
                raise
            record.update(status="running", process=receipt)
            active[key] = (process, log, destination)
        except BaseException as error:
            record.update(status="failed", failures=[failure(error, "spawn")])
        status_write(output, tasks, "running" if active else "failed")

    while active:
        for key, (process, log, destination) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            record = tasks[key]
            record["replay_exit_code"] = code
            try:
                if code != 0:
                    raise subprocess.CalledProcessError(code, record["command"])
                check_original_sources(source_root, worktree, env)
                assert_frozen(context)
                validate_candidate(context, key, destination)
                proof = output / (key + "-parity.json")
                with (output / (key + "-parity.log")).open("xb") as parity_log:
                    checked = subprocess.run(
                        [sys.executable, context["validator"], "--reference",
                         context["scenes"][key]["reference"], "--candidate",
                         str(destination), "--output", str(proof)],
                        cwd=str(worktree), env=env, stdout=parity_log,
                        stderr=subprocess.STDOUT)
                record.update(parity_exit_code=checked.returncode, proof=str(proof))
                if checked.returncode:
                    raise subprocess.CalledProcessError(checked.returncode, context["validator"])
                validate_proof(proof)
                check_original_sources(source_root, worktree, env)
                assert_frozen(context)
                record["status"] = "passed"
            except BaseException as error:
                record["status"] = "failed"
                record["failures"].append(failure(error, "replay_or_validation"))
                manifest = destination / "manifest.json"
                if manifest.is_file():
                    record["candidate_manifest"] = read(manifest)
            del active[key]
        final = not active
        overall = ("passed" if final and all(v["status"] == "passed" for v in tasks.values())
                   else "failed" if final else "running")
        status_write(output, tasks, overall)
        if active:
            time.sleep(15)
    if not all(value["status"] == "passed" for value in tasks.values()):
        raise RuntimeError("selected-R index parity failed; runtime handover remains blocked")


def detached_command(args, script):
    return [sys.executable, str(script), "--source-root", str(args.source_root.resolve()),
            "--worktree", str(args.worktree.resolve()), "--output",
            str(args.output.resolve()), "--_detached-child"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="NEW attempt directory; existing attempts are never reused")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--_detached-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    script = Path(__file__).resolve()
    args.source_root = args.source_root.resolve()
    args.worktree = args.worktree.resolve()
    args.output = args.output.resolve()
    if args.detach:
        args.output.mkdir(parents=True, exist_ok=False)
        command = detached_command(args, script)
        env = controller_environment(args.worktree)
        with (args.output / "controller.log").open("xb") as log:
            process = subprocess.Popen(command, cwd=str(args.worktree), env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        receipt = wait_process_receipt(process.pid, command)
        print(json.dumps(receipt))
        return
    if args._detached_child:
        if not args.output.is_dir():
            raise ValueError("detached parent did not create output directory")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    lock_stream = claim_controller(args.output)
    try:
        run_controller(args.source_root, args.worktree, args.output, script)
    except BaseException as error:
        current = read(args.output / "status.json") if (args.output / "status.json").is_file() else {}
        failures = list(current.get("failures", [])) + [failure(error, "controller")]
        status_write(args.output, current.get("tasks", {}), "failed", failures)
        raise
    finally:
        lock_stream.close()


if __name__ == "__main__":
    main()
