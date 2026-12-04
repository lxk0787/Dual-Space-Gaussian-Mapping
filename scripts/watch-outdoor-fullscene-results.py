#!/usr/bin/env python3
"""Low-frequency, finite completion/report watcher for the two frozen lanes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/runs/outdoor-fullscene-baselines-20260914')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--timeout-hours', type=float, default=8.)
    a = p.parse_args()
    if not 0 < a.timeout_hours <= 24:
        raise ValueError('finite watcher timeout required')
    deadline = time.monotonic()+3600*a.timeout_hours
    path = RUNS/'completion_watch.json'
    while time.monotonic() < deadline:
        workers = {}
        for name in ('kitti', 'semantickitti'):
            source = RUNS/f'worker-{name}.json'
            try:
                m = json.loads(source.read_text())
                workers[name] = dict(status=m['status'], stages=[dict(name=s['name'], status=s['status']) for s in m['stages']])
            except (FileNotFoundError, json.JSONDecodeError):
                workers[name] = dict(status='awaiting_manifest')
        info = dict(updated_utc=datetime.now(timezone.utc).isoformat(), status='running', workers=workers)
        for name in ('kitti360', 'semantickitti'):
            csv = RUNS/f'ovi-{name}-runtime/timing_per_frame.csv'
            info['ovi_'+name+'_timing_rows'] = max(0, sum(1 for _ in csv.open())-1) if csv.exists() else 0
        info['findanything_sk_projected_scans'] = len(list((RUNS/'findanything-semantickitti-evaluation-parallel/predictions/sequences/08/predictions').glob('*.label')))
        terminal = all(w['status'] in ('complete','failed') for w in workers.values())
        ready = (RUNS/'findanything-semantickitti-evaluation-parallel/metrics.json').is_file()
        if terminal and ready:
            command = [sys.executable, str(ROOT/'scripts/report-outdoor-three-fullscene.py')]
            with (RUNS/'completion_report.log').open('w') as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            info.update(report_returncode=result.returncode)
            if result.returncode:
                info['status'] = 'report_failed'
            else:
                status = json.loads((ROOT/'reports/latest/outdoor_three_fullscene/execution_status.json').read_text())
                info['status'] = status['status']
            path.write_text(json.dumps(info, indent=2)+'\n')
            print(json.dumps(info),flush=True)
            return
        path.write_text(json.dumps(info, indent=2)+'\n')
        print(json.dumps(info),flush=True)
        time.sleep(60)
    info['status'] = 'watch_timeout_not_experiment_completion'
    path.write_text(json.dumps(info, indent=2)+'\n')
    sys.exit(1)


if __name__ == '__main__':
    main()
