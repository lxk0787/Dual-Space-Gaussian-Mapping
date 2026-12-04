#!/usr/bin/env python3
"""Three bounded resume-safe workers for the frozen ConceptFusion supplement."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path('/root/gmmappro')
OLD = Path('/runs/outdoor-baselines-full-v4-20260922')
OUT = Path('/runs/ral-cf-supplement-20261118')
PY = '/opt/conda/envs/gmmappro/bin/python'
env = dict(os.environ, CUDA_VISIBLE_DEVICES='3', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH=str(ROOT/'src'), HF_HUB_OFFLINE='1')
gpu_lock = threading.Lock()
OUT.mkdir(parents=True, exist_ok=True)


def work(seq, seed):
    name = f'semantickitti-{seq:04d}-ConceptFusion-s{seed}'
    short = f'semantickitti-{seq:04d}-s{seed}'
    native = OLD/'mapping'/name/'attempt-1/native'
    old_manifest = json.loads((native/'manifest.json').read_text())
    map_path = Path(old_manifest['reused_map']['path']) if old_manifest.get('mapping_reused') else native/'map.pt'
    requery = OUT/'requery'/short
    evaluate = OUT/'evaluation'/short
    log = OUT/'logs'/f'{short}.log'; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        try:
            with gpu_lock:
                if not (requery/'manifest.json').exists():
                    subprocess.run([PY, str(ROOT/'scripts/requery-cf-supplement.py'), '--map', str(map_path), '--old-surface', str(native/'surface.npz'), '--old-manifest', str(native/'manifest.json'), '--output', str(requery)], env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            result = evaluate/'manifest.json'
            if not result.exists() or json.loads(result.read_text())['status'] != 'complete':
                subprocess.run([PY, str(ROOT/'scripts/evaluate-cf-supplement-primary.py'), '--job', str(OLD/'jobs'/f'{name}.json'), '--queries', str(OLD/'queries'/f'semantickitti-{seq:04d}'), '--surface', str(requery/'surface.npz'), '--output', str(evaluate)], env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            return dict(name=short, status='complete')
        except Exception as error:
            failure = dict(name=short, status='failed', error=repr(error), time=time.time())
            (OUT/'failures').mkdir(exist_ok=True)
            (OUT/'failures'/f'{short}.json').write_text(json.dumps(failure, indent=2)+'\n')
            return failure


if __name__ == '__main__':
    results = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(work, seq, seed) for seq in range(11) for seed in range(3)]
        for future in as_completed(futures):
            result = future.result(); results.append(result)
            print(json.dumps(result), flush=True)
            (OUT/'batch_status.json').write_text(json.dumps(dict(requested=33, completed=len(results), results=results), indent=2)+'\n')
