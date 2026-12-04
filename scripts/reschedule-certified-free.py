#!/usr/bin/env python3
"""Drain only explicitly identified project drivers; reuse immutable outputs.

Changing CPU concurrency gets a NEW batch root/config, never edits a frozen
resolved config. Active workers finish before a queue is replaced.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def command(pid):
    try:
        return Path('/proc/%d/cmdline' % pid).read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return ''


def children(pid):
    result = subprocess.run(['ps', '-o', 'pid=', '--ppid', str(pid)], capture_output=True, text=True)
    return [int(x) for x in result.stdout.split()]


def done(pid):
    try:
        return Path('/proc/%d/stat' % pid).read_text().split(')')[1].split()[0] == 'Z'
    except FileNotFoundError:
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', action='append', nargs=4, metavar=('PID', 'OLD_ROOT', 'NEW_ROOT', 'WORKERS'), required=True)
    p.add_argument('--monitor-pid', type=int)
    a = p.parse_args()
    jobs = []
    for pid, old, new, workers in a.job:
        old, new = Path(old).resolve(), Path(new).resolve()
        cfg = json.loads((old / 'config.resolved.json').read_text())
        runner = 'run-certified-free-gridfix.py' if len(cfg['methods']) == 3 else 'run-certified-free-comparison.py'
        cmd = command(int(pid))
        if str(ROOT / 'scripts' / runner) not in cmd and ('scripts/' + runner) not in cmd:
            raise ValueError('Not the explicitly identified project driver: ' + cmd)
        if str(old) not in cmd or '--worker ' in cmd:
            raise ValueError('Driver root/role mismatch')
        if new.exists():
            raise ValueError('Destination must be new: ' + str(new))
        jobs.append(dict(pid=int(pid),old=old,new=new,workers=int(workers),cfg=cfg,runner=runner))
    if a.monitor_pid:
        cmd = command(a.monitor_pid)
        if 'scripts/finalize-certified-free-comparison.py' not in cmd:
            raise ValueError('Not the identified finalizer')
        os.kill(a.monitor_pid, signal.SIGTERM)
    stopped = []
    try:
        for job in jobs:
            os.kill(job['pid'], signal.SIGSTOP)
            stopped.append(job['pid'])
            time.sleep(.1)
            job['children'] = children(job['pid'])
            print('Draining', job['old'], 'active workers', job['children'], flush=True)
        deadline = time.monotonic() + 900
        while any(not done(pid) for j in jobs for pid in j['children']):
            if time.monotonic() > deadline:
                raise TimeoutError('Active workers exceeded drain budget; resume original queues')
            time.sleep(30)
        for job in jobs:
            os.kill(job['pid'], signal.SIGTERM)
            os.kill(job['pid'], signal.SIGCONT)
            stopped.remove(job['pid'])
            job['new'].mkdir(parents=True)
            copied = []
            for result in job['old'].glob('*/*/seed-*/results.json'):
                data = json.loads(result.read_text())
                if not data['complete'] or data['contract']['code'] != job['cfg']['code']:
                    raise ValueError('Unverified source result: ' + str(result))
                dest = job['new'] / result.parent.relative_to(job['old'])
                shutil.copytree(result.parent, dest)
                copied.append(str(result))
            receipt = dict(source_root=str(job['old']),prior_workers=job['cfg']['workers'],
                new_workers=job['workers'],reused_results=copied,
                reason='resume on idle CPU cores; no algorithm/task/budget/seed change')
            (job['new'] / 'execution_recovery.json').write_text(json.dumps(receipt,indent=2)+'\n')
        running = []
        env = dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        for job in jobs:
            cfg=job['cfg']
            cmd=[sys.executable,str(ROOT/'scripts'/job['runner']),'--root',str(job['new']),
                '--input-root',cfg['input_root'],'--scenes',','.join(cfg['scenes']),
                '--methods',','.join(cfg['methods']),'--seeds',','.join(map(str,cfg['seeds'])),
                '--limit',str(cfg['limit']),'--workers',str(job['workers'])]
            output=(job['new']/'driver.log').open('w')
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
            output.close();running.append(proc)
            print('Started',proc.pid,job['new'],'reused',len(json.loads((job['new']/'execution_recovery.json').read_text())['reused_results']),flush=True)
        codes=[proc.wait() for proc in running]
        if any(codes):raise SystemExit('Batch driver failed: '+str(codes))
        main_root=next(j['new'] for j in jobs if len(j['cfg']['methods'])==9)
        fixed_root=next(j['new'] for j in jobs if len(j['cfg']['methods'])==3)
        subprocess.run([sys.executable,str(ROOT/'scripts/finalize-certified-free-comparison.py'),
            '--root',str(main_root),'--baseline-rerun',str(fixed_root)],cwd=ROOT,env=env,check=True)
    finally:
        for pid in stopped:
            if command(pid):os.kill(pid,signal.SIGCONT)


if __name__=='__main__':main()
