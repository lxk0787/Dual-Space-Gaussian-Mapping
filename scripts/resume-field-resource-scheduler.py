#!/usr/bin/env python3
"""Resource-only scheduler handover; frozen workers, task graph and gates unchanged.

Stops only the verified original controller PID, never its worker process group.
Adopts in-flight workers by exact command line and process birth tick. Records an
execution override rather than editing the scientific plan or source lock.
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

from gmmapro.evaluation.field_suite import (ROOT, states, read, lock, check_sources,
                                           environment, gpu_ready)
from gmmapro.outdoor.field_replay import atomic_json, digest


def process_receipt(pid):
    try:
        folder = Path('/proc') / str(pid)
        stat = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return dict(pid=int(pid), birth_tick=int(stat[19]),
                    argv=(folder / 'cmdline').read_bytes().decode().strip('\0').split('\0'))
    except (FileNotFoundError, ProcessLookupError):
        return None


def same_process(receipt):
    return process_receipt(receipt['pid']) == receipt


def is_worker(receipt, root, name):
    if not receipt:
        return False
    argv = receipt['argv']
    return (len(argv) == 7 and Path(argv[1]).name == 'run-outdoor-field-suite.py'
            and argv[2:] == ['worker', '--root', str(root), '--task', name])


def available_bytes():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('cannot establish memory headroom')


def cpu_admissible(active, cap, memory_bytes, load):
    return active < cap and memory_bytes >= 48 * (1 << 30) and load < max(2, (os.cpu_count() or 2) * .75)


def stop_controller(root, pid):
    receipt = process_receipt(pid)
    if not receipt:
        raise ValueError('controller already absent; use explicit recovery without --handover-pid')
    argv = receipt['argv']
    if (len(argv) != 7 or Path(argv[1]).name != 'run-outdoor-field-suite.py'
            or argv[2:5] != ['launch', '--root', str(root)] or argv[5] != '--gpus'):
        raise ValueError('refusing to signal a nonmatching controller')
    check_sources(root)
    atomic_json(root / 'scheduler_handover.json', dict(previous=receipt,
        status='handover_requested', scientific_plan_sha256=digest(root / 'plan.json'),
        original_source_lock_sha256=digest(root / 'source_lock.json'), time=time.time()))
    if not same_process(receipt):
        raise RuntimeError('controller changed during verification')
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not same_process(receipt):
            return receipt
        time.sleep(.1)
    raise RuntimeError('controller did not exit; no duplicate scheduler started')


def run(root, gpus, cap):
    with lock(root / 'orchestrator.lock', False):
        check_sources(root)
        frozen = {str(root / name): digest(root / name) for name in ('plan.json', 'source_lock.json')}
        frozen[str(Path(__file__).resolve())] = digest(Path(__file__).resolve())
        active = {}
        spawned = {}
        for name, task in states(root).items():
            if task['status'] == 'running':
                receipt = process_receipt(task['pid'])
                if not is_worker(receipt, root, name):
                    raise RuntimeError('cannot safely adopt running task: ' + name)
                active[name] = receipt
        atomic_json(root / 'execution_resource_override.json', dict(schema='resource_only_handover_v1',
            maximum_cpu_workers=cap, maximum_gpus=2, gpus=gpus, minimum_available_memory_gib=48,
            pid=os.getpid(), started=time.time(), adopted=active, locked_files=frozen,
            scientific_settings_changed=False, cached_timing_not_end_to_end=True))
        while True:
            for name, receipt in list(active.items()):
                process = spawned.get(name)
                if process is not None:
                    process.poll()  # Reap own workers; adopted workers publish durable receipts.
                if same_process(receipt):
                    continue
                path = root / 'tasks' / (name + '.json')
                task = read(path)
                if task['status'] == 'running':
                    task.update(status='failed', error='worker exited without completion receipt', finished=time.time())
                    atomic_json(path, task)
                active.pop(name)
                spawned.pop(name, None)
            current = states(root)
            for name, task in current.items():
                if task['status'] == 'pending' and any(current[d]['status'] in ('failed', 'blocked') for d in task['needs']):
                    task.update(status='blocked', reason='dependency failed')
                    atomic_json(root / 'tasks' / (name + '.json'), task)
            current = states(root)
            cpu = sum(current[n]['resource'] == 'cpu' for n in active)
            used = {current[n]['gpu'] for n in active if current[n]['resource'] == 'gpu'}
            for name, task in current.items():
                if task['status'] != 'pending' or not all(current[d]['status'] == 'complete' for d in task['needs']):
                    continue
                gpu = description = None
                if task['resource'] == 'cpu':
                    if not cpu_admissible(cpu, cap, available_bytes(), os.getloadavg()[0]):
                        continue
                else:
                    for candidate in gpus:
                        if candidate not in used:
                            ready, value = gpu_ready(candidate)
                            if ready:
                                gpu, description = candidate, value
                                break
                    if gpu is None:
                        continue
                if any(digest(path) != sha for path, sha in frozen.items()):
                    raise RuntimeError('execution plan or scheduler changed; refusing new launches')
                check_sources(root)
                attempt = len(task['attempts']) + 1
                if attempt > 2:
                    task.update(status='failed', error='bounded retry budget exhausted')
                    atomic_json(root / 'tasks' / (name + '.json'), task)
                    continue
                task.update(status='running', gpu=gpu, device=description, started=time.time(),
                            output=str(root / 'attempts' / name / ('a' + str(attempt))))
                task['attempts'].append(dict(number=attempt, started=task['started'], output=task['output']))
                path = root / 'tasks' / (name + '.json')
                atomic_json(path, task)
                with (root / 'logs' / (name + '-a' + str(attempt) + '.log')).open('a') as log:
                    process = subprocess.Popen([sys.executable, str(ROOT / 'scripts/run-outdoor-field-suite.py'),
                        'worker', '--root', str(root), '--task', name], cwd=ROOT, env=environment(gpu),
                        stdout=log, stderr=subprocess.STDOUT)
                task['pid'] = process.pid
                atomic_json(path, task)
                receipt = process_receipt(process.pid)
                if not is_worker(receipt, root, name):
                    raise RuntimeError('new worker identity mismatch: ' + name)
                active[name], spawned[name] = receipt, process
                if gpu is None:
                    cpu += 1
                else:
                    used.add(gpu)
            counts = dict(Counter(t['status'] for t in states(root).values()))
            atomic_json(root / 'status.json', dict(counts=counts, active=list(active), updated=time.time(),
                pid=os.getpid(), resource_override='execution_resource_override.json'))
            if not active and not counts.get('pending'):
                break
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--cpu-workers', type=int, choices=range(2, 9), default=6)
    parser.add_argument('--handover-pid', type=int)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    gpus = [int(x) for x in args.gpus.split(',') if x]
    if not gpus or len(gpus) > 2 or len(set(gpus)) != len(gpus):
        parser.error('one or two explicitly selected distinct GPUs required')
    if args.detach:
        # Handover occurs in the detached controller, not in a short-lived shell.
        command = [sys.executable, str(Path(__file__).resolve()), '--root', str(root),
                   '--gpus', args.gpus, '--cpu-workers', str(args.cpu_workers)]
        if args.handover_pid:
            command += ['--handover-pid', str(args.handover_pid)]
        with (root / 'resource_scheduler.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps(dict(pid=process.pid, log=str(root / 'resource_scheduler.log'))))
        return
    if args.handover_pid:
        stop_controller(root, args.handover_pid)
    run(root, gpus, args.cpu_workers)


if __name__ == '__main__':
    main()
