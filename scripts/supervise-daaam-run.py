#!/usr/bin/env python3
"""Run native DAAAM and record post-save shutdown hangs without hiding failures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def artifacts_saved(output, status):
    return (status.get('status') == 'mapping_complete_needs_evaluation'
            and status.get('frames_processed', 0) > 0
            and status['frames_processed'] == status.get('expected_frames')
            and not status.get('failures')
            and (output / 'final_drained/dsg.json').is_file()
            and (output / 'hydra_output/backend/dsg_with_mesh.json').is_file())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    command = [sys.executable, str(Path(__file__).with_name('run-daaam-rosfree-adapter.py')),
               '--input', str(a.input), '--config', str(a.config), '--output', str(a.output),
               '--gpu', a.gpu, '--max-frames', '0']
    process = subprocess.Popen(command, env=os.environ.copy())
    completed_at = None
    failed_at = None
    result = dict(command=command, pid=process.pid, forced_postsave_cleanup=False)
    while process.poll() is None:
        time.sleep(10)
        path = a.output / 'status.json'
        try:
            s = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        saved = artifacts_saved(a.output, s)
        if saved and completed_at is None:
            completed_at = time.monotonic()
        failed = s.get('status') == 'failed' and bool(s.get('failures'))
        if failed and failed_at is None:
            failed_at = time.monotonic()
        if (saved and time.monotonic() - completed_at > 30) or (failed and time.monotonic() - failed_at > 30):
            # Only our owned child, only after native shutdown/drain/save completed.
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            result.update(forced_postsave_cleanup=bool(saved), forced_failure_cleanup=bool(failed),
                          reason='Native Python exit/queue finalization hung after terminal status; not a clean runtime exit')
    result['returncode'] = process.returncode
    (a.output / 'supervisor.json').write_text(json.dumps(result, indent=2) + '\n')
    if process.returncode and not result['forced_postsave_cleanup']:
        raise SystemExit(process.returncode)


if __name__ == '__main__':
    main()
