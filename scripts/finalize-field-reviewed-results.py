#!/usr/bin/env python3
"""Wait for the fixed completed cohort, then build strict AP and visual supplements.

No scheduler, prediction, score, or scientific configuration is modified.
Outputs stay under /runs pending explicit review; no automatic Git publication.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from field_index_runtime_handover_lib import atomic_json, digest, read

ROOT = Path(__file__).resolve().parents[1]
POST_AUDIT = ROOT / 'scripts/audit-field-semantic-ap-availability.py'
VISUAL = ROOT / 'scripts/report-field-final-visual-summary.py'


def ready(driver, tasks):
    if driver.get('status') == 'failed_review_required':
        raise RuntimeError('Completion driver failed; review its preserved failure receipt')
    return (driver.get('status') == 'complete_review_required' and len(tasks) == 181
            and all(task.get('status') == 'complete' for task in tasks)
            and sum(task.get('operation') == 'transfer' for task in tasks) == 60)


def run_logged(command, path):
    with path.open('a') as stream:
        stream.write(json.dumps(command) + '\n'); stream.flush()
        subprocess.run(command, cwd=str(ROOT), env=dict(os.environ,
            PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
            OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES=''),
            stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = {str(p.resolve()): digest(p) for p in (Path(__file__), POST_AUDIT, VISUAL)}
        receipt = dict(schema='field_reviewed_results_finalizer_v1', status='waiting',
            source_hashes=sources, root=str(args.root), pid=os.getpid(), started=time.time(),
            automatic_publish=False)
        atomic_json(args.output/'status.json', receipt, fresh=True)
        try:
            while True:
                for path, sha in sources.items():
                    if digest(path) != sha:
                        raise RuntimeError('Finalizer implementation changed: '+path)
                driver = read(args.driver/'driver.json')
                tasks = [read(path) for path in (args.root/'tasks').glob('*.json')]
                if ready(driver, tasks):
                    break
                time.sleep(60)
            handoff = read(args.driver/'handoff.json')
            if handoff.get('status') != 'review_required':
                raise ValueError('Missing reviewed completion handoff')
            report = Path(next(task['output'] for task in tasks if task['id']=='final-report'))
            corrected, visual = args.output/'strict_ap', args.output/'visual'
            run_logged([sys.executable, str(POST_AUDIT), '--audit', str(args.audit),
                '--report', str(report), '--root', str(args.root), '--output', str(corrected)],
                args.output/'post_audit.log')
            if read(corrected/'completeness.json').get('status') != 'complete':
                raise ValueError('Post-audit incomplete')
            run_logged([sys.executable, str(VISUAL), '--audit', str(corrected),
                '--report', str(corrected), '--root', str(args.root),
                '--baseline-root', str(args.baseline_root), '--output', str(visual)],
                args.output/'visual.log')
            if read(visual/'manifest.json').get('status') != 'complete':
                raise ValueError('Visual/storage integrity check failed')
            receipt.update(status='complete_review_required', finished=time.time(),
                corrected=str(corrected), visual=str(visual),
                handoff_sha256=digest(args.driver/'handoff.json'),
                completeness_sha256=digest(corrected/'completeness.json'),
                visual_manifest_sha256=digest(visual/'manifest.json'))
        except BaseException as error:
            receipt.update(status='failed_review_required', error=repr(error), finished=time.time())
            atomic_json(args.output/'status.json', receipt)
            raise
        atomic_json(args.output/'status.json', receipt)


if __name__ == '__main__':
    main()
