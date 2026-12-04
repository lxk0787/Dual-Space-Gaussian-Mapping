#!/usr/bin/env python3
"""Wait for frozen full development replays, then score the local-only control.

No new GPU mapping, no parameter search, no automatic transfer. Waits for the
original CPU queue to drain, so it does not add competing evaluation workers.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.evaluation.field_suite import BASE, DEV, ROOT, states, read, check_sources
from gmmapro.outdoor.field_replay import atomic_json, digest


def completed_score(directory):
    path = directory / 'evaluation/manifest.json'
    if not path.exists() or read(path).get('status') != 'complete':
        return False
    manifest = read(path)
    for name in ('aggregate', 'ap', 'surface', 'ap_availability'):
        record = manifest[name]
        if digest(record['path']) != record['sha256']:
            raise ValueError('changed completed scoring artifact: ' + name)
    for record in manifest['signature'].values():
        if isinstance(record, dict) and 'path' in record and 'sha256' in record:
            if digest(record['path']) != record['sha256']:
                raise ValueError('changed completed scoring input: ' + record['path'])
    if digest(directory / 'job.json') != manifest['signature']['job_sha256']:
        raise ValueError('changed completed scoring job')
    return True


def cpu_phase_drained(all_states):
    # Do not slip into the scheduler's short gap between two development jobs.
    gate_resolved = all_states['select']['status'] in ('complete', 'failed', 'blocked')
    busy = [name for name, task in all_states.items()
            if task['status'] == 'running' and task['resource'] == 'cpu']
    return gate_resolved and not busy, busy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--detach', action='store_true', help='launch in an independent process session')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.detach:
        receipt = args.output / 'controller.json'
        if receipt.exists():
            proc = Path('/proc') / str(read(receipt)['pid']) / 'cmdline'
            if proc.exists() and str(Path(__file__).name).encode() in proc.read_bytes():
                raise RuntimeError('local-control controller already running')
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), CUDA_VISIBLE_DEVICES='',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        with (args.output / 'controller.log').open('ab') as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--source-root', str(args.source_root.resolve()), '--output', str(args.output.resolve())],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json(receipt, dict(pid=process.pid, status='launched', started=time.time()))
        print(json.dumps(read(receipt)))
        return 0
    with (args.output / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_paths = [Path(__file__).resolve(),
            ROOT / 'scripts/export-outdoor-local-refinement.py',
            ROOT / 'src/gmmapro/outdoor/local_core_refinement.py',
            ROOT / 'configs/benchmark/outdoor_field_local_publication_v1.json',
            args.source_root / 'source_lock.json']
        frozen = {str(p): digest(p) for p in source_paths}
        plan = args.output / 'plan.json'
        if plan.exists() and read(plan)['source_hashes'] != frozen:
            raise ValueError('changed local-control implementation; use a new output root')
        atomic_json(plan, dict(condition='local_only_publication_v1', parent='F',
            scenes=list(DEV), seeds=[0], source_hashes=frozen,
            automatic_transfer=False, added_thresholds={},
            limitation='two exposed full development sequences; not full transfer or online proof'))
        pending = []
        for scene in DEV:
            if not completed_score(args.output / scene):
                pending.append(scene)
        required = ['capture-' + scene for scene in DEV]
        required += [f'replay-{variant}-{scene}' for scene in DEV for variant in ('F', 'R')]
        while pending:
            all_states = states(args.source_root)
            failed = [name for name in required if all_states[name]['status'] in ('failed', 'blocked')]
            if failed:
                atomic_json(args.output / 'status.json', dict(status='blocked', failed_dependencies=failed))
                return 2
            ready = all(all_states[name]['status'] == 'complete' for name in required)
            drained, cpu_active = cpu_phase_drained(all_states)
            if not ready or not drained:
                atomic_json(args.output / 'status.json', dict(status='waiting', pending=pending,
                    full_replays_ready=ready, active_source_cpu_tasks=cpu_active))
                time.sleep(30)
                continue
            check_sources(args.source_root)
            if any(digest(p) != sha for p, sha in frozen.items()):
                raise ValueError('local-control frozen source changed')
            scene = pending[0]
            destination = args.output / scene
            source = {v: Path(all_states[f'replay-{v}-{scene}']['output']) for v in ('F', 'R')}
            reference = Path(all_states['capture-' + scene]['output'])
            env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), CUDA_VISIBLE_DEVICES='',
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
            atomic_json(args.output / 'status.json', dict(status='running', scene=scene, pending=pending))
            try:
                with (args.output / (scene + '.log')).open('a') as log:
                    def run(command):
                        log.write(json.dumps(list(map(str, command))) + '\n'); log.flush()
                        subprocess.run(list(map(str, command)), cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
                    if not (destination / 'manifest.json').exists():
                        run([sys.executable, ROOT / 'scripts/export-outdoor-local-refinement.py',
                            '--field-run', source['F'], '--reference', reference,
                            '--hard-control', source['R'], '--output', destination])
                    publication = read(destination / 'manifest.json')
                    if (publication.get('status') != 'complete'
                            or digest(destination / 'raw_predictions/gmmap.npz') != publication['prediction_sha256']
                            or not publication.get('paired_R_control_bitwise_equal')):
                        raise ValueError('invalid local publication')
                    job = read(BASE / 'jobs' / (scene + '-OVI-s0.json'))
                    job.update(method='Field-local-F', seed=0)
                    atomic_json(destination / 'job.json', job)
                    run([sys.executable, ROOT / 'scripts/evaluate-outdoor-candidate-full.py',
                        '--job', destination / 'job.json', '--queries', BASE / 'queries' / scene,
                        '--surface', destination / 'raw_predictions/gmmap.npz',
                        '--output', destination / 'evaluation', '--native-instances',
                        '--neighbor-cache', args.source_root / 'shared-neighbors'])
            except Exception as error:
                atomic_json(args.output / 'status.json', dict(status='failed', scene=scene,
                    error=repr(error), pending=pending))
                raise
            pending.pop(0)
        atomic_json(args.output / 'status.json', dict(status='complete', scenes=list(DEV),
            automatic_transfer=False, next_step='compare full development metrics, then verify online before any transfer'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
