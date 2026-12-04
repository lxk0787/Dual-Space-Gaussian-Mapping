#!/usr/bin/env python3
"""Low-polling frozen baseline queue; no threshold search, no swallowed failures."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/runs/outdoor-fullscene-baselines-20260914')


def command(script, *args):
    return [sys.executable, str(ROOT/'scripts'/script), *map(str, args)]


def plan(lane, gpu):
    if lane == 'kitti':
        return [
            ('findanything_native', command('run-findanything-gt-smoke.py', '--input', RUNS/'findanything-kitti360-input', '--output', RUNS/'findanything-kitti360-runtime', '--gpu', gpu, '--threads',4,'--expected-frames',955,'--allow-full-sequence','--registered-scene','kitti360_0000','--network-input','canonical-640x480','--stage-timeout-s',7200)),
            ('findanything_export', command('export-findanything-outdoor-surface.py','--source-run',RUNS/'findanything-kitti360-runtime','--output',RUNS/'findanything-kitti360-surface','--scene','kitti360_0000','--text-queries',RUNS/'findanything-text/kitti360.npz')),
            ('findanything_evaluate', command('evaluate-kitti360-fullscene-surface.py','--surface',RUNS/'findanything-kitti360-surface/surface.npz','--source-manifest',RUNS/'findanything-kitti360-surface/manifest.json','--output',RUNS/'findanything-kitti360-evaluation')),
            ('trident', command('run-kitti360-rayfronts-baseline.py','--encoder','trident_3d','--output',RUNS/'trident-kitti360','--sequence',0,'--start',0,'--end',11468,'--step',11,'--max-depth-m',80,'--voxel-m',1,'--gpu',gpu,'--seed',0,'--skip-instance-diagnostic')),
            ('ovi_native', command('run-ovi-outdoor-fullscene.py','--cache-root',RUNS/'ovi-kitti360-cache','--cropformer-cache',RUNS/'ovi-kitti360-cropformer','--scene','seq0000','--output',RUNS/'ovi-kitti360-runtime','--gpu',gpu)),
            ('ovi_evaluate', command('export-evaluate-ovi-kitti360.py','--run',RUNS/'ovi-kitti360-runtime','--output',RUNS/'ovi-kitti360-evaluation','--source-manifest',RUNS/'ovi-kitti360-cache/seq0000/ovi_adapter_manifest.json','--condition','Full955 OVI native online identity/SigLIP sparse-depth adapted','--device','cpu')),
        ]
    return [
        ('ovi_native', command('run-ovi-outdoor-fullscene.py','--cache-root',RUNS/'ovi-semantickitti-cache','--cropformer-cache',RUNS/'ovi-semantickitti-cropformer','--scene','seq08','--output',RUNS/'ovi-semantickitti-runtime','--gpu',gpu)),
        ('ovi_evaluate', command('export-evaluate-ovi-semantickitti.py','--run',RUNS/'ovi-semantickitti-runtime','--output',RUNS/'ovi-semantickitti-evaluation','--source-manifest',RUNS/'ovi-semantickitti-cache/seq08/ovi_adapter_manifest.json','--end',4071,'--device','cpu')),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lane', choices=('kitti','semantickitti'), required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--wait-cropformer-pid', type=int)
    p.add_argument('--wait-prerequisite-manifest', type=Path)
    a = p.parse_args()
    stages = plan(a.lane, a.gpu)
    path = RUNS/f'worker-{a.lane}.json'
    if path.exists():
        raise FileExistsError(path)
    manifest = dict(status='running', lane=a.lane, gpu=a.gpu, stages=[], failures=[],
        started_utc=datetime.now(timezone.utc).isoformat(), worker=record(__file__),
        commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        suite=record(ROOT/'configs/benchmark/outdoor_three_fullscene_v1.json'))
    def save():
        path.write_text(json.dumps(manifest, indent=2)+'\n')
    save()
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/'src'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    try:
        if a.wait_prerequisite_manifest:
            while True:
                m = json.loads(a.wait_prerequisite_manifest.read_text())
                if m['status'] == 'failed':
                    raise RuntimeError('prerequisite failed')
                if m['status'] == 'complete':
                    break
                time.sleep(30)
        failed_family = set()
        for name, argv in stages:
            family = name.split('_')[0]
            if family in failed_family:
                manifest['stages'].append(dict(name=name, status='blocked_dependency', command=argv))
                save()
                continue
            if name == 'ovi_native':
                scene = 'kitti360' if a.lane == 'kitti' else 'semantickitti'
                cache = RUNS/f'ovi-{scene}-cropformer/cropformer_manifest.json'
                while not cache.is_file():
                    if a.wait_cropformer_pid:
                        os.kill(a.wait_cropformer_pid, 0)
                    time.sleep(30)
            stage = dict(name=name, command=argv, started_utc=datetime.now(timezone.utc).isoformat(), status='running',
                         script=record(argv[1]))
            if name.endswith('native') or name == 'trident':
                stage['gpu_state'] = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu','--format=csv'], text=True)
            manifest['stages'].append(stage)
            save()
            print(f'{a.lane}: {name} started', flush=True)
            start = time.monotonic()
            log = RUNS/f'worker-{a.lane}-{name}.log'
            with log.open('w') as stream:
                result = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            stage.update(returncode=result.returncode, wall_s=time.monotonic()-start, log=record(log),
                         status='complete' if result.returncode == 0 else 'failed')
            if result.returncode:
                failed_family.add(family)
                manifest['failures'].append(dict(stage=name, returncode=result.returncode, log=str(log)))
            save()
            print(f'{a.lane}: {name} {stage["status"]}', flush=True)
        manifest['status'] = 'failed' if manifest['failures'] else 'complete'
    except Exception as exc:
        manifest.update(status='failed')
        manifest['failures'].append(dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
    if manifest['failures']:
        sys.exit(1)


if __name__ == '__main__':
    main()
