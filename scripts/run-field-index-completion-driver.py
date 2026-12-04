#!/usr/bin/env python3
"""Bounded completion driver for the reviewed field-index runtime handover.

This controller changes no scientific configuration.  It waits for the two
fixed development-scene proofs, invokes the already reviewed handover entry
points, observes the frozen full suite and independent controls, and produces
new audit/report outputs for explicit human review.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import field_index_runtime_handover_lib as handover_lib
from gmmapro.evaluation import field_suite


ROOT = Path(__file__).resolve().parents[1]
HANDOVER = ROOT / "scripts/run-field-index-runtime-handover.py"
HANDOVER_LIB = ROOT / "scripts/field_index_runtime_handover_lib.py"
V2_WORKER = ROOT / "scripts/run-field-index-v2-transfer-worker.py"
AUDIT = ROOT / "scripts/audit-outdoor-field-final-report.py"
DEVELOPMENT_REPORT = ROOT / "scripts/report-field-development-progress.py"
REPORT_OUTDOOR_FIELD = ROOT / "scripts/report-outdoor-field.py"
FIELD_REPORT_AUDIT = ROOT / "src/gmmapro/evaluation/field_report_audit.py"
FIELD_SUITE = ROOT / "src/gmmapro/evaluation/field_suite.py"
SCENES = ("kitti360-0000", "semantickitti-0008")
FAILURE_STATES = {"failed", "blocked", "failed_partial", "scheduler_failed"}
DEFAULT_CONTROLS = (
    ("LocalOnly", "/runs/outdoor-field-local-v1-headroom-dev-20260929"),
    ("ParentPrior", "/runs/outdoor-field-parent-prior-control-20260929"),
    ("Provisional", "/runs/outdoor-field-provisional-control-20260929"),
    ("Posterior", "/runs/outdoor-field-object-posterior-control-20260929"),
)
EXPECTED_GPU_IDENTITIES = {
    3: ("NVIDIA GeForce RTX 4090", "GPU-f12bf692-0818-5191-8ab3-3bfc9a53c3a5"),
    6: ("NVIDIA GeForce RTX 4090", "GPU-35d42f8f-79ad-6118-f5df-d3f85899947b"),
}
FIXED_INPUTS = dict(
    source_root="/runs/outdoor-field-v1-full-20260929",
    worktree="/runs/gmmappro-field-index-v2",
    f_proof_root="/runs/outdoor-field-index-v2-full-parity-20260929",
    r_proof_root="/runs/outdoor-field-index-v2-R-parity-20260929",
    baseline_root="/runs/outdoor-baselines-full-v4-20260922",
)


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
        raise FileExistsError("preserve existing completion artifact: " + str(path))
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def append_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush(); os.fsync(stream.fileno())


def process_receipt(pid):
    try:
        folder = Path("/proc") / str(int(pid))
        fields = (folder / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        command = (folder / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        return dict(pid=int(pid), birth_tick=int(fields[19]), command=command)
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return None


def same_process(receipt):
    return bool(receipt and process_receipt(receipt.get("pid")) == receipt)


def wait_process_receipt(pid, command):
    for _ in range(100):
        receipt = process_receipt(pid)
        if receipt and receipt["command"] == command:
            return receipt
        time.sleep(.01)
    raise RuntimeError("detached completion driver did not expose its exact argv")


@contextmanager
def double_lock(source_root, state_root):
    """Take two nonblocking locks in a fixed order to reject duplicate drivers."""
    paths = sorted((Path(source_root) / "completion_driver.lock",
                    Path(state_root) / "driver.lock"), key=lambda path: str(path.resolve()))
    streams = []
    try:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("a")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                stream.close()
                raise
            streams.append(stream)
        yield
    finally:
        for stream in reversed(streams):
            fcntl.flock(stream, fcntl.LOCK_UN); stream.close()


def implementation_hashes():
    paths = (Path(__file__).resolve(), HANDOVER, HANDOVER_LIB, V2_WORKER,
             AUDIT, FIELD_REPORT_AUDIT, DEVELOPMENT_REPORT, REPORT_OUTDOOR_FIELD,
             FIELD_SUITE)
    return {str(path.resolve()): digest(path) for path in paths}


def validate_hashes(expected):
    changed = [name for name, sha in expected.items()
               if not Path(name).is_file() or digest(name) != sha]
    if changed:
        raise RuntimeError("completion-driver implementation changed: " + ", ".join(changed))


def proof_status(root, stage):
    path = Path(root) / "status.json"
    if not path.is_file():
        return dict(stage=stage, status="missing", path=str(path))
    status = read(path)
    tasks = status.get("tasks", {})
    return dict(stage=stage, status=status.get("status"), path=str(path.resolve()),
                sha256=digest(path), scenes={scene: tasks.get(scene, {}).get("status")
                                             for scene in SCENES})


def original_parity_status(source_root):
    path = Path(source_root) / "tasks/parity.json"
    if not path.is_file():
        return dict(status="missing", path=str(path))
    task = read(path)
    return dict(status=task.get("status"), operation=task.get("operation"),
                path=str(path.resolve()), sha256=digest(path))


def proofs_ready(f_status, r_status, parity):
    for stage, status in (("F", f_status), ("R", r_status)):
        if status.get("stage") != stage or status.get("status") != "passed":
            return False
        if status.get("scenes") != {scene: "passed" for scene in SCENES}:
            return False
    return parity.get("status") == "complete" and parity.get("operation") == "parity"


def prepare_command(args):
    return [sys.executable, str(HANDOVER), "prepare", "--root", str(args.source_root),
            "--worktree", str(args.worktree), "--f-proof-root", str(args.f_proof_root),
            "--r-proof-root", str(args.r_proof_root), "--gate", str(args.gate)]


def launch_command(args):
    return [sys.executable, str(HANDOVER), "launch", "--root", str(args.source_root),
            "--gate", str(args.gate), "--gpus", "3,6", "--cpu-workers", "6",
            "--handover-pid", "910536", "--detach"]


def audit_command(args, report):
    return [sys.executable, str(AUDIT), "--root", str(args.source_root),
            "--report", str(Path(report).resolve()), "--baseline-root", str(args.baseline_root),
            "--output", str(args.audit_output), "--include-runtime"]


def development_command(args, controls):
    command = [sys.executable, str(DEVELOPMENT_REPORT), "--root", str(args.source_root),
               "--output", str(args.development_output)]
    for name, root in controls:
        command += ["--control", name + "=" + str(root)]
    return command


def nvidia_snapshot(output):
    command = ["nvidia-smi", "--id=3,6",
               "--query-gpu=index,name,uuid,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    raw = subprocess.check_output(command, text=True)
    rows = []
    for line in raw.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != 5:
            raise RuntimeError("unexpected nvidia-smi row: " + line)
        index, name, uuid, free, utilization = values
        rows.append(dict(index=int(index), name=name, uuid=uuid,
                         memory_free_mib=int(free), utilization_percent=int(utilization)))
    rows.sort(key=lambda row: row["index"])
    identity_valid = (len(rows) == 2 and all(
        EXPECTED_GPU_IDENTITIES.get(row["index"]) == (row["name"], row["uuid"])
        for row in rows) and {row["index"] for row in rows} == set(EXPECTED_GPU_IDENTITIES))
    scheduler_ready_at_snapshot = (identity_valid and all(
        row["memory_free_mib"] >= 12000 and row["utilization_percent"] <= 20
        for row in rows))
    receipt = dict(command=command, rows=rows, identity_valid=identity_valid,
                   scheduler_ready_at_snapshot=scheduler_ready_at_snapshot,
                   note=("load is observational for controller-only handover; the reviewed "
                         "scheduler retains per-new-task gpu_ready gating"),
                   observed=time.time())
    atomic_json(output, receipt)
    return receipt


def validate_gate(path, source_root, expected_hash=None):
    path = Path(path).resolve()
    sha = digest(path)
    if expected_hash is not None and sha != expected_hash:
        raise RuntimeError("completion driver gate hash changed")
    gate = handover_lib.validate_gate_receipt(path, sha)
    if Path(gate["source_root"]).resolve() != Path(source_root).resolve():
        raise RuntimeError("gate belongs to another source root")
    return gate, sha


def validate_existing_handover(source_root, gate_path, gate_sha, old_pid=910536):
    path = Path(source_root) / "runtime_index_handover.json"
    if not path.is_file():
        return None
    value = read(path)
    if (value.get("schema") != "field_index_runtime_handover_v1"
            or value.get("gate") != str(Path(gate_path).resolve())
            or value.get("gate_sha256") != gate_sha
            or value.get("previous_controller", {}).get("pid") != old_pid
            or value.get("workers_signalled") is not False
            or value.get("attempts_preserved") is not True):
        raise RuntimeError("existing handover does not match this exact reviewed transition")
    if value.get("status") in FAILURE_STATES:
        raise RuntimeError("existing handover failed; explicit review is required")
    scheduler = value.get("scheduler")
    if value.get("status") == "scheduler_running" and scheduler and not same_process(scheduler):
        raise RuntimeError("recorded runtime scheduler is not the exact live process")
    return dict(path=str(path.resolve()), sha256=digest(path), status=value.get("status"),
                previous_controller=value["previous_controller"], scheduler=scheduler)


def ensure_handover(args, gate_sha):
    """Observe an existing exact handover, or launch the reviewed entry point once."""
    existing = validate_existing_handover(
        args.source_root, args.gate, gate_sha, old_pid=910536)
    if existing is not None:
        return existing, None
    gpu = nvidia_snapshot(args.state_root / "nvidia-smi.json")
    if not gpu["identity_valid"]:
        raise RuntimeError("GPU 3/6 identity does not match the reviewed handover scope")
    run_logged(launch_command(args), args.state_root / "handover-launch.log")
    for _ in range(100):
        existing = validate_existing_handover(
            args.source_root, args.gate, gate_sha, old_pid=910536)
        if existing is not None:
            return existing, gpu
        time.sleep(.1)
    raise RuntimeError("handover launch returned without a durable receipt")


def control_snapshot(controls):
    result = {}
    for name, root in controls:
        path = Path(root) / "status.json"
        if not path.is_file():
            result[name] = dict(status="missing", path=str(path))
            continue
        value = read(path)
        result[name] = dict(status=value.get("status"), path=str(path.resolve()),
                            sha256=digest(path), scene=value.get("scene"),
                            pending=value.get("pending"), error=value.get("error"))
    return result


def classify_controls(snapshot):
    failed = [name for name, value in snapshot.items()
              if value.get("status") in FAILURE_STATES or value.get("status") == "missing"]
    complete = bool(snapshot) and all(value.get("status") == "complete"
                                      for value in snapshot.values())
    return dict(complete=complete, failed=failed)


def suite_snapshot(source_root):
    status_path = Path(source_root) / "status.json"
    task_path = Path(source_root) / "tasks/final-report.json"
    status = read(status_path) if status_path.is_file() else {}
    task = read(task_path) if task_path.is_file() else {}
    return dict(status_path=str(status_path.resolve()), status_sha256=(
                    digest(status_path) if status_path.is_file() else None),
                counts=status.get("counts"), active=status.get("active"),
                controller_pid=status.get("pid"), final_report=dict(
                    status=task.get("status", "missing"), output=task.get("output"),
                    task_sha256=digest(task_path) if task_path.is_file() else None))


def run_logged(command, log_path):
    log_path = Path(log_path); log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        log.write(json.dumps(command) + "\n"); log.flush()
        subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def validate_audit(path):
    path = Path(path)
    completeness = path / "completeness.json"
    runtime = path / "runtime.json"
    if (not completeness.is_file() or read(completeness).get("status") != "complete"
            or not runtime.is_file()):
        raise RuntimeError("final full-suite audit is incomplete or lacks runtime accounting")
    return dict(root=str(path.resolve()), completeness_sha256=digest(completeness),
                runtime_sha256=digest(runtime))


def validate_development_report(path, controls):
    path = Path(path); manifest = path / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError("development report did not publish its manifest")
    value = read(manifest)
    expected = [name + "=" + str(root) for name, root in controls]
    if (value.get("status") != "development_partial_not_full_suite"
            or value.get("independent_controls") != expected):
        raise RuntimeError("development report control provenance mismatch")
    names = {name for name, _ in controls}
    if any(row.get("method") in names for row in value.get("pending", [])):
        raise RuntimeError("development report has pending controls")
    sources = value.get("sources", [])
    for name, root in controls:
        for scene in SCENES:
            evaluation = Path(root) / scene / "evaluation"
            rows = [row for row in sources if row.get("method") == name
                    and row.get("scene") == scene]
            manifest_path = evaluation / "manifest.json"
            if (len(rows) != 1 or not manifest_path.is_file()
                    or Path(rows[0].get("path", "")).resolve() != evaluation.resolve()
                    or rows[0].get("manifest_sha256") != digest(manifest_path)
                    or read(manifest_path).get("status") != "complete"):
                raise RuntimeError("development control source incomplete: " + name + "/" + scene)
    return dict(root=str(path.resolve()), manifest_sha256=digest(manifest))


def confirm_standard_selection(source_root, destination):
    """Re-run the unchanged selector in a separate proof, never replace select."""
    source_root, destination = Path(source_root), Path(destination)
    tasks = field_suite.states(source_root)
    inputs = {}
    for scene in SCENES:
        for variant in ("B18", *field_suite.VARIANTS):
            name = "score-" + variant + "-" + scene
            task = tasks[name]
            if task.get("status") != "complete":
                raise RuntimeError("standard selection requires complete score: " + name)
            directory = Path(task["output"]) / "evaluation"
            for path in (source_root / "tasks" / (name + ".json"),
                         directory / "manifest.json", directory / "aggregate.json",
                         directory / "ap_aggregate.json"):
                inputs[str(path.resolve())] = digest(path)
    early_path = Path(tasks["select"]["output"]) / "selection.json"
    inputs[str(early_path.resolve())] = digest(early_path)
    proof_path = destination / "confirmation.json"
    if destination.exists():
        if not proof_path.is_file():
            raise RuntimeError("partial standard selection proof requires review")
        proof = read(proof_path)
        if proof.get("inputs") != inputs or proof.get("status") != "passed":
            raise RuntimeError("standard selection proof source mismatch")
        validate_hashes(proof["outputs"])
    else:
        field_suite.select(source_root, destination)
        early = read(early_path)
        standard = read(destination / "selection.json")
        keys = ("variant", "stage", "diffusion_lambda", "accepted", "configuration_sha256")
        if any(early.get(key) != standard.get(key) for key in keys):
            raise RuntimeError("full standard selector disagrees with early unique selection")
        proof = dict(status="passed", inputs=inputs,
            selection={key: standard[key] for key in keys},
            outputs={str((destination / name).resolve()): digest(destination / name)
                     for name in ("selection.json", "development_gate.json")})
        atomic_json(proof_path, proof, fresh=True)
    return dict(path=str(proof_path.resolve()), sha256=digest(proof_path), selection=proof["selection"])


def ensure_new_outputs(args, state_exists):
    for path in (args.audit_output, args.development_output):
        if path.exists() and not state_exists:
            raise FileExistsError("completion output must be new: " + str(path))


def driver_config(args, controls):
    return dict(source_root=str(args.source_root), worktree=str(args.worktree),
        f_proof_root=str(args.f_proof_root), r_proof_root=str(args.r_proof_root),
        gate=str(args.gate), audit_output=str(args.audit_output),
        development_output=str(args.development_output), baseline_root=str(args.baseline_root),
        old_controller_pid=910536, gpus=[3, 6], cpu_workers=6, poll_seconds=60,
        controls=[[name, str(root)] for name, root in controls])


def validate_fixed_scope(args, controls):
    changed = [name for name, expected in FIXED_INPUTS.items()
               if getattr(args, name) != Path(expected)]
    expected_controls = tuple((name, Path(root)) for name, root in DEFAULT_CONTROLS)
    if tuple(controls) != expected_controls:
        changed.append("controls")
    if changed:
        raise ValueError("completion driver scope is fixed; changed: " + ", ".join(changed))


def run(args):
    controls = tuple((name, Path(root).resolve()) for name, root in args.controls)
    validate_fixed_scope(args, controls)
    args.state_root.mkdir(parents=True, exist_ok=True)
    with double_lock(args.source_root, args.state_root):
        receipt_path = args.state_root / "driver.json"
        state_exists = receipt_path.is_file()
        ensure_new_outputs(args, state_exists)
        config = driver_config(args, controls)
        frozen = implementation_hashes()
        self_receipt = process_receipt(os.getpid())
        if state_exists:
            receipt = read(receipt_path)
            if receipt.get("config") != config or receipt.get("implementation_hashes") != frozen:
                raise RuntimeError("existing completion-driver receipt differs; use a new state root")
            receipt.setdefault("attempts", []).append(dict(process=self_receipt, started=time.time()))
            receipt.update(status="running", process=self_receipt, updated=time.time())
            atomic_json(receipt_path, receipt)
        else:
            receipt = dict(schema="field_index_completion_driver_v1", status="running",
                created=time.time(), process=self_receipt, attempts=[dict(
                    process=self_receipt, started=time.time())], config=config,
                implementation_hashes=frozen,
                original_plan_sha256=digest(args.source_root / "plan.json"),
                original_source_lock_sha256=digest(args.source_root / "source_lock.json"),
                automatic_retune=False, automatic_publish=False)
            atomic_json(receipt_path, receipt, fresh=True)
        gate_sha = receipt.get("gate_sha256")
        gate = None
        audit_receipt = development_receipt = None
        try:
            while True:
                validate_hashes(frozen)
                if digest(args.source_root / "plan.json") != receipt["original_plan_sha256"]:
                    raise RuntimeError("original suite plan changed")
                if digest(args.source_root / "source_lock.json") != receipt[
                        "original_source_lock_sha256"]:
                    raise RuntimeError("original suite source lock changed")
                f_status = proof_status(args.f_proof_root, "F")
                r_status = proof_status(args.r_proof_root, "R")
                parity = original_parity_status(args.source_root)
                controls_now = control_snapshot(controls)
                control_state = classify_controls(controls_now)
                suite = suite_snapshot(args.source_root)
                observation = dict(time=time.time(), proofs={"F": f_status, "R": r_status},
                                   original_parity=parity, suite=suite,
                                   controls=controls_now, handover=None)
                failed_proofs = [stage for stage, status in (("F", f_status), ("R", r_status))
                    if status.get("status") in FAILURE_STATES
                    or any(value in FAILURE_STATES for value in status.get("scenes", {}).values())]
                if failed_proofs or parity.get("status") in FAILURE_STATES:
                    raise RuntimeError("required development proof failed: "
                                       + ", ".join(failed_proofs or ["original parity"]))
                if any(status.get("status") == "missing" for status in (f_status, r_status)):
                    raise RuntimeError("required F/R proof status root is missing")
                if suite["final_report"]["status"] == "missing":
                    raise RuntimeError("frozen suite final-report task receipt is missing")
                if control_state["failed"]:
                    raise RuntimeError("independent control failed or is missing: "
                                       + ", ".join(control_state["failed"]))
                if not args.gate.is_file():
                    if proofs_ready(f_status, r_status, parity):
                        run_logged(prepare_command(args), args.state_root / "prepare.log")
                    else:
                        atomic_json(args.state_root / "status.json", observation)
                        append_json(args.state_root / "observations.jsonl", observation)
                        time.sleep(60); continue
                if gate is None:
                    # This is the expensive proof/runtime/source verification.  It is
                    # intentionally not repeated during the 60-second status polling.
                    gate, current_gate_sha = validate_gate(args.gate, args.source_root, gate_sha)
                    if gate_sha is None:
                        gate_sha = current_gate_sha
                        receipt.update(gate_sha256=gate_sha,
                                       gate_runtime_sha256=gate["runtime_implementation_sha256"])
                        atomic_json(receipt_path, receipt)
                elif digest(args.gate) != gate_sha:
                    raise RuntimeError("completion driver gate hash changed")
                handover, gpu = ensure_handover(args, gate_sha)
                if handover is None:
                    observation["gpu"] = gpu
                    atomic_json(args.state_root / "status.json", observation)
                    append_json(args.state_root / "observations.jsonl", observation)
                    time.sleep(60); continue
                observation["handover"] = handover
                final = suite["final_report"]
                if final["status"] in FAILURE_STATES:
                    raise RuntimeError("full-suite final report is " + final["status"])
                if final["status"] == "complete":
                    report = Path(final.get("output", ""))
                    if not report.is_dir():
                        raise RuntimeError("completed final-report task has no output directory")
                    selection_confirmation = confirm_standard_selection(
                        args.source_root, args.state_root / "standard-selection-confirmation")
                    if args.audit_output.exists():
                        audit_receipt = validate_audit(args.audit_output)
                    else:
                        run_logged(audit_command(args, report), args.state_root / "audit.log")
                        audit_receipt = validate_audit(args.audit_output)
                if control_state["complete"]:
                    if args.development_output.exists():
                        development_receipt = validate_development_report(
                            args.development_output, controls)
                    else:
                        run_logged(development_command(args, controls),
                                   args.state_root / "development-report.log")
                        development_receipt = validate_development_report(
                            args.development_output, controls)
                observation.update(audit=audit_receipt, development_report=development_receipt)
                atomic_json(args.state_root / "status.json", observation)
                append_json(args.state_root / "observations.jsonl", observation)
                if audit_receipt and development_receipt:
                    receipt.update(status="complete_review_required", finished=time.time())
                    atomic_json(receipt_path, receipt)
                    handoff = dict(schema="field_index_completion_handoff_v1",
                        status="review_required", completed=time.time(), config=config,
                        implementation_hashes=frozen, driver_receipt_sha256=digest(receipt_path),
                        gate=dict(path=str(args.gate), sha256=gate_sha,
                                  runtime_sha256=gate["runtime_implementation_sha256"]),
                        handover=handover, suite=suite, controls=controls_now,
                        final_audit=audit_receipt, development_report=development_receipt,
                        standard_selection_confirmation=selection_confirmation,
                        reviewed_commands=dict(prepare=prepare_command(args),
                            launch=launch_command(args),
                            audit=audit_command(args, suite["final_report"]["output"]),
                            development=development_command(args, controls)),
                        automatic_publish=False, latest_untouched=True,
                        review="root must review before any commit, push, or reports/latest copy")
                    atomic_json(args.state_root / "handoff.json", handoff, fresh=True)
                    return
                time.sleep(60)
        except BaseException as error:
            failure = dict(time=time.time(), type=type(error).__name__, message=str(error),
                           traceback=traceback.format_exc(), automatic_retry=False)
            atomic_json(args.state_root / ("failure-" + str(int(time.time())) + ".json"),
                        failure, fresh=True)
            receipt.update(status="failed_review_required", finished=time.time(), failure=failure)
            atomic_json(receipt_path, receipt)
            raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/runs/outdoor-field-v1-full-20260929"))
    parser.add_argument("--worktree", type=Path,
                        default=Path("/runs/gmmappro-field-index-v2"))
    parser.add_argument("--f-proof-root", type=Path,
                        default=Path("/runs/outdoor-field-index-v2-full-parity-20260929"))
    parser.add_argument("--r-proof-root", type=Path,
                        default=Path("/runs/outdoor-field-index-v2-R-parity-20260929"))
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--development-output", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path,
                        default=Path("/runs/outdoor-baselines-full-v4-20260922"))
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args(argv)
    for name in ("source_root", "worktree", "f_proof_root", "r_proof_root", "gate",
                 "state_root", "audit_output", "development_output", "baseline_root"):
        setattr(args, name, getattr(args, name).resolve())
    args.controls = list(DEFAULT_CONTROLS)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.detach:
        args.state_root.mkdir(parents=True, exist_ok=True)
        launch_lock = args.state_root / "driver.launch.lock"
        with launch_lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            receipt_path = args.state_root / "controller.json"
            if receipt_path.exists():
                old = read(receipt_path)
                detail = "active" if same_process(old.get("process")) else "stale"
                raise RuntimeError("completion controller receipt exists (" + detail
                                   + "); explicit review is required")
            command = [sys.executable, str(Path(__file__).resolve())]
            command += [value for value in sys.argv[1:] if value != "--detach"]
            with (args.state_root / "driver.log").open("ab") as log:
                process = subprocess.Popen(command, cwd=ROOT,
                    env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            process_info = wait_process_receipt(process.pid, command)
            atomic_json(receipt_path, dict(schema="field_index_completion_launch_v1",
                process=process_info, command=command, created=time.time()), fresh=True)
        print(json.dumps(process_info)); return
    run(args)


if __name__ == "__main__":
    main()
