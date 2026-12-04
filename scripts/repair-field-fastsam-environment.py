#!/usr/bin/env python3
"""One reviewed retry of pre-output FastSAM import failures, preserving receipts."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import signal
import os
import time

from field_index_runtime_handover_lib import atomic_json, digest, process_receipt, read
from gmmapro.evaluation.field_suite import check_sources, states


def retryable(task, log):
    return (task.get('operation') == 'proposal' and task.get('status') == 'failed'
            and len(task.get('attempts', [])) == 1
            and "ModuleNotFoundError: No module named 'ultralytics'" in log
            and not Path(task['output']).exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--scheduler-pid', type=int, required=True)
    parser.add_argument('--birth-tick', type=int, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    expected_script = str(Path(__file__).with_name('run-field-index-runtime-handover.py').resolve())
    controller = process_receipt(args.scheduler_pid)
    assert controller and controller['birth_tick'] == args.birth_tick
    assert controller['command'][1] == expected_script and str(root) in controller['command']
    proc = Path('/proc') / str(args.scheduler_pid)
    assert proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()[0] == 'T'
    check_sources(root)
    tasks = states(root)
    assert not any(task['status'] == 'running' for task in tasks.values())
    assert not args.receipt.exists()
    import ultralytics
    from ultralytics import FastSAM
    assert ultralytics.__version__ == '8.3.40'
    reference_path = Path('/runs/outdoor-unified-20260915/proposals-kitti360-r2/manifest.json')
    reference = read(reference_path)
    implementation = []
    for previous in reference['upstream_files']:
        suffix = previous['path'].split('/ultralytics/', 1)[1]
        installed = Path(ultralytics.__file__).parent / suffix
        assert digest(installed) == previous['sha256']
        implementation.append(dict(path=str(installed), sha256=digest(installed)))
    checkpoint = Path('/checkpoints/FastSAM/FastSAM-s.pt')
    assert digest(checkpoint) == reference['checkpoint']['sha256']
    assert FastSAM(str(checkpoint)).names == {0: 'object'}
    failed = [task for task in tasks.values() if task['status'] == 'failed']
    assert failed
    for task in failed:
        log = root / 'logs' / (task['id'] + '-a1.log')
        assert retryable(task, log.read_text()), task['id']
    closure = {task['id'] for task in failed}
    while True:
        expanded = closure | {name for name, task in tasks.items()
            if task['status'] == 'blocked' and task.get('reason') == 'dependency failed'
            and set(task['needs']) & closure}
        if expanded == closure:
            break
        closure = expanded
    record = dict(schema='field_fastsam_environment_retry_v1', time=time.time(),
        controller=controller, before={name: tasks[name] for name in sorted(closure)},
        implementation=implementation, reference_sha256=digest(reference_path),
        versions={name: importlib.metadata.version(name) for name in
                  ('torch', 'torchvision', 'ultralytics', 'ultralytics-thop')},
        model_unchanged=True, algorithm_unchanged=True, attempts_preserved=True,
        source_lock_sha256=digest(root / 'source_lock.json'),
        plan_sha256=digest(root / 'plan.json'))
    atomic_json(args.receipt, record, fresh=True)
    for name in sorted(closure):
        task = dict(tasks[name], status='pending', reviewed_retry_receipt=str(args.receipt))
        atomic_json(root / 'tasks' / (name + '.json'), task)
    # No workers were signalled. Resume precisely the inspected paused scheduler.
    assert process_receipt(args.scheduler_pid) == controller
    os.kill(args.scheduler_pid, signal.SIGCONT)
    print(json.dumps(dict(resumed=args.scheduler_pid, retried=len(failed), unblocked=len(closure)-len(failed))))


if __name__ == '__main__':
    main()
