import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location(
    "field_index_completion_driver",
    ROOT / "scripts/run-field-index-completion-driver.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def args(tmp_path):
    return SimpleNamespace(
        source_root=(tmp_path / "suite").resolve(),
        worktree=Path("/runs/gmmappro-field-index-v2"),
        f_proof_root=Path("/runs/F"), r_proof_root=Path("/runs/R"),
        gate=(tmp_path / "gate.json").resolve(),
        state_root=(tmp_path / "state").resolve(),
        audit_output=(tmp_path / "audit").resolve(),
        development_output=(tmp_path / "development").resolve(),
        baseline_root=Path("/runs/outdoor-baselines-full-v4-20260922"),
    )


def test_fixed_commands_do_not_change_reviewed_handover_or_audit_scope(tmp_path):
    value = args(tmp_path)
    prepare = driver.prepare_command(value)
    assert prepare[1:3] == [str(driver.HANDOVER), "prepare"]
    assert prepare[prepare.index("--f-proof-root") + 1] == "/runs/F"
    assert prepare[prepare.index("--r-proof-root") + 1] == "/runs/R"
    launch = driver.launch_command(value)
    assert launch[1:3] == [str(driver.HANDOVER), "launch"]
    assert launch[launch.index("--handover-pid") + 1] == "910536"
    assert launch[launch.index("--gpus") + 1] == "3,6"
    assert launch[launch.index("--cpu-workers") + 1] == "6"
    assert launch[-1] == "--detach"
    audit = driver.audit_command(value, tmp_path / "report")
    assert audit[1] == str(driver.AUDIT)
    assert "--include-runtime" in audit
    assert audit[audit.index("--output") + 1] == str(value.audit_output)


def test_development_command_has_only_explicit_independent_controls(tmp_path):
    value = args(tmp_path)
    controls = (("Local", Path("/runs/local")), ("Parent", Path("/runs/parent")))
    command = driver.development_command(value, controls)
    assert command[:2] == [driver.sys.executable, str(driver.DEVELOPMENT_REPORT)]
    assert command.count("--control") == 2
    assert "Local=/runs/local" in command
    assert "Parent=/runs/parent" in command


def test_two_scene_gate_readiness_rejects_f_only_r_failure_and_pending_parity():
    passed = {scene: "passed" for scene in driver.SCENES}
    f_status = dict(stage="F", status="passed", scenes=passed)
    r_status = dict(stage="R", status="passed", scenes=passed)
    parity = dict(status="complete", operation="parity")
    assert driver.proofs_ready(f_status, r_status, parity)
    assert not driver.proofs_ready(f_status, dict(stage="R", status="running",
                                                  scenes=passed), parity)
    changed = dict(passed); changed["semantickitti-0008"] = "failed"
    assert not driver.proofs_ready(f_status, dict(stage="R", status="passed",
                                                  scenes=changed), parity)
    assert not driver.proofs_ready(f_status, r_status,
                                   dict(status="pending", operation="parity"))


def test_existing_exact_handover_is_observed_and_mismatch_rejected(tmp_path, monkeypatch):
    source = tmp_path / "suite"; source.mkdir()
    gate = tmp_path / "gate.json"; gate.write_text("{}")
    receipt = dict(schema="field_index_runtime_handover_v1", status="scheduler_running",
        gate=str(gate.resolve()), gate_sha256="gate-sha",
        previous_controller=dict(pid=910536, birth_tick=1, command=["old"]),
        scheduler=dict(pid=99, birth_tick=2, command=["new"]),
        workers_signalled=False, attempts_preserved=True)
    driver.atomic_json(source / "runtime_index_handover.json", receipt)
    monkeypatch.setattr(driver, "same_process", lambda value: value == receipt["scheduler"])
    observed = driver.validate_existing_handover(source, gate, "gate-sha")
    assert observed["status"] == "scheduler_running"
    assert observed["previous_controller"]["pid"] == 910536
    receipt["previous_controller"]["pid"] = 910537
    driver.atomic_json(source / "runtime_index_handover.json", receipt)
    with pytest.raises(RuntimeError, match="exact reviewed transition"):
        driver.validate_existing_handover(source, gate, "gate-sha")


def test_existing_failed_handover_never_creates_an_automatic_second_attempt(tmp_path):
    source = tmp_path / "suite"; source.mkdir()
    gate = tmp_path / "gate.json"; gate.write_text("{}")
    driver.atomic_json(source / "runtime_index_handover.json", dict(
        schema="field_index_runtime_handover_v1", status="failed",
        gate=str(gate.resolve()), gate_sha256="sha",
        previous_controller=dict(pid=910536), workers_signalled=False,
        attempts_preserved=True))
    with pytest.raises(RuntimeError, match="explicit review"):
        driver.validate_existing_handover(source, gate, "sha")


def test_ensure_handover_never_launches_when_exact_receipt_exists(tmp_path, monkeypatch):
    value = args(tmp_path)
    expected = {"status": "scheduler_running", "sha256": "receipt"}
    monkeypatch.setattr(driver, "validate_existing_handover",
                        lambda *unused, **unused_kw: expected)
    monkeypatch.setattr(driver, "nvidia_snapshot", lambda *unused:
                        pytest.fail("GPU check must not run for an existing handover"))
    monkeypatch.setattr(driver, "run_logged", lambda *unused:
                        pytest.fail("a second handover controller must not launch"))
    observed, gpu = driver.ensure_handover(value, "gate-sha")
    assert observed == expected
    assert gpu is None


def test_nvidia_snapshot_binds_identity_not_current_worker_load(tmp_path, monkeypatch):
    raw = ''.join(f'{index}, {name}, {uuid}, 1000, 99\n'
                  for index, (name, uuid) in driver.EXPECTED_GPU_IDENTITIES.items())
    monkeypatch.setattr(driver.subprocess, "check_output", lambda *a, **k: raw)
    receipt = driver.nvidia_snapshot(tmp_path / "gpu.json")
    assert receipt["identity_valid"] is True
    assert receipt["scheduler_ready_at_snapshot"] is False
    assert [row["index"] for row in receipt["rows"]] == [3, 6]
    monkeypatch.setattr(driver.subprocess, "check_output", lambda *a, **k: raw.replace('GPU-', 'WRONG-'))
    assert driver.nvidia_snapshot(tmp_path / "wrong.json")["identity_valid"] is False


def test_controller_handover_does_not_wait_for_its_own_gpu_workers(tmp_path, monkeypatch):
    value = args(tmp_path)
    checks = iter([None, {'status': 'scheduler_running'}])
    monkeypatch.setattr(driver, 'validate_existing_handover', lambda *a, **kw: next(checks))
    monkeypatch.setattr(driver, 'nvidia_snapshot', lambda *a:
                        dict(identity_valid=True, scheduler_ready_at_snapshot=False))
    launched = []
    monkeypatch.setattr(driver, 'run_logged', lambda command, log: launched.append(command))
    observed, gpu = driver.ensure_handover(value, 'gate-sha')
    assert observed['status'] == 'scheduler_running'
    assert not gpu['scheduler_ready_at_snapshot']
    assert launched == [driver.launch_command(value)]


def test_control_status_keeps_missing_and_failure_instead_of_dropping(tmp_path):
    complete = tmp_path / "complete"; complete.mkdir()
    failed = tmp_path / "failed"; failed.mkdir()
    driver.atomic_json(complete / "status.json", dict(status="complete"))
    driver.atomic_json(failed / "status.json", dict(status="blocked", error="dependency"))
    controls = (("Complete", complete), ("Failed", failed),
                ("Missing", tmp_path / "missing"))
    snapshot = driver.control_snapshot(controls)
    classified = driver.classify_controls(snapshot)
    assert classified["complete"] is False
    assert classified["failed"] == ["Failed", "Missing"]
    assert snapshot["Failed"]["error"] == "dependency"


def test_audit_and_development_outputs_require_runtime_and_exact_controls(tmp_path):
    audit = tmp_path / "audit"; audit.mkdir()
    driver.atomic_json(audit / "completeness.json", dict(status="complete"))
    with pytest.raises(RuntimeError, match="runtime"):
        driver.validate_audit(audit)
    driver.atomic_json(audit / "runtime.json", dict(rows=[]))
    assert driver.validate_audit(audit)["root"] == str(audit.resolve())

    report = tmp_path / "development"; report.mkdir()
    controls = (("Local", tmp_path / 'local'),)
    sources = []
    for scene in driver.SCENES:
        directory = controls[0][1] / scene / 'evaluation'
        driver.atomic_json(directory / 'manifest.json', dict(status='complete'))
        sources.append(dict(method='Local', scene=scene, path=str(directory),
                            manifest_sha256=driver.digest(directory / 'manifest.json')))
    driver.atomic_json(report / "manifest.json", dict(
        status="development_partial_not_full_suite",
        independent_controls=['Local=' + str(controls[0][1])], sources=sources, pending=[]))
    assert driver.validate_development_report(report, controls)["root"] == str(report.resolve())
    value = json.loads((report / "manifest.json").read_text())
    value['sources'] = sources[:-1]
    driver.atomic_json(report / 'manifest.json', value)
    with pytest.raises(RuntimeError, match='source incomplete'):
        driver.validate_development_report(report, controls)
    value['sources'] = sources
    value['pending'] = [dict(method='Local', scene=driver.SCENES[0])]
    driver.atomic_json(report / 'manifest.json', value)
    with pytest.raises(RuntimeError, match='pending controls'):
        driver.validate_development_report(report, controls)
    value['pending'] = []
    value["independent_controls"] = []
    driver.atomic_json(report / "manifest.json", value)
    with pytest.raises(RuntimeError, match="provenance"):
        driver.validate_development_report(report, controls)


def test_double_lock_rejects_duplicate_driver(tmp_path):
    source = tmp_path / "suite"; state = tmp_path / "state"
    with driver.double_lock(source, state):
        with pytest.raises(BlockingIOError):
            with driver.double_lock(source, state):
                pass


def test_driver_rejects_any_input_or_control_scope_drift(tmp_path):
    value = SimpleNamespace(**{name: Path(path) for name, path in driver.FIXED_INPUTS.items()})
    controls = tuple((name, Path(root)) for name, root in driver.DEFAULT_CONTROLS)
    driver.validate_fixed_scope(value, controls)
    value.worktree = tmp_path / "another-worktree"
    with pytest.raises(ValueError, match="worktree"):
        driver.validate_fixed_scope(value, controls)
    value.worktree = Path(driver.FIXED_INPUTS["worktree"])
    with pytest.raises(ValueError, match="controls"):
        driver.validate_fixed_scope(value, controls[:-1])


@pytest.mark.parametrize('agrees', [True, False])
def test_standard_confirmation_never_overwrites_early_selection(tmp_path, monkeypatch, agrees):
    root = tmp_path / 'suite'
    selection = dict(variant='R', stage='R', diffusion_lambda=.1, accepted=True,
                     configuration_sha256='config')
    early = root / 'early/selection.json'
    driver.atomic_json(early, selection)
    original_hash = driver.digest(early)
    tasks = {'select': dict(output=str(early.parent))}
    for scene in driver.SCENES:
        for variant in ('B18', *driver.field_suite.VARIANTS):
            name = 'score-' + variant + '-' + scene
            directory = root / name / 'evaluation'
            tasks[name] = dict(status='complete', output=str(directory.parent))
            driver.atomic_json(root / 'tasks' / (name + '.json'), tasks[name])
            for file in ('manifest.json', 'aggregate.json', 'ap_aggregate.json'):
                driver.atomic_json(directory / file, {})
    monkeypatch.setattr(driver.field_suite, 'states', lambda unused: tasks)
    def select(source, destination):
        driver.atomic_json(destination / 'selection.json', dict(selection, variant='R' if agrees else 'Q'))
        driver.atomic_json(destination / 'development_gate.json', {})
    monkeypatch.setattr(driver.field_suite, 'select', select)
    destination = tmp_path / 'confirmation'
    if agrees:
        proof = driver.confirm_standard_selection(root, destination)
        assert proof['selection']['variant'] == 'R'
        assert driver.confirm_standard_selection(root, destination) == proof
    else:
        with pytest.raises(RuntimeError, match='disagrees'):
            driver.confirm_standard_selection(root, destination)
    assert driver.digest(early) == original_hash
