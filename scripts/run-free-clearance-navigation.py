#!/usr/bin/env python3
"""Frozen sparse-equivalent + occupied-clearance ablation, dev gate then full."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from gmmapro.navigation.ompl_common import save, sha
from gmmapro.navigation.sparse_free_spline import SparseFreeSplineEquations

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO/'configs/navigation/free_clearance_v2.json'
spec = importlib.util.spec_from_file_location('parent_free_equations', REPO/'scripts/run-free-equations-navigation.py')
parent = importlib.util.module_from_spec(spec); spec.loader.exec_module(parent)
METHODS = dict(splat_sparse_corridor=(True, False, True),
               splat_clearance_corridor=(True, False, True),
               splat_clearance_conic=(True, True, True))
parent.VARIANTS.update(METHODS)


def make_planner(args, occ, domain, atlas):
    cfg = json.loads(CONFIG.read_text())
    def equations(*pos, **kw):
        return SparseFreeSplineEquations(*pos, **kw,
            clearance_margin=cfg['clearance_target_m'],
            clearance_weight=0. if args.method == 'splat_sparse_corridor' else cfg['clearance_weight'])
    parent.FreeSplineEquations = equations
    return parent.make_planner(args, occ, domain, atlas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--phase', choices=['dev', 'full'], default='dev')
    p.add_argument('--gate-root', type=Path, default=Path('/runs/navigation-free-clearance-dev-v2'))
    p.add_argument('--inputs', type=Path, default=Path('/runs/navigation-ground-field-v1/inputs'))
    p.add_argument('--gpus', required=True)
    p.add_argument('--scene'); p.add_argument('--method')
    args = p.parse_args(); args.root = args.root.resolve(); cfg = json.loads(CONFIG.read_text())
    args.metric_weight = cfg['metric_weight']
    args.seeds = '0' if args.phase == 'dev' else '0,1,2'
    args.tasks = 2 if args.phase == 'dev' else 10
    if args.scene:
        parent.reference.make_planner = make_planner
        parent.reference.worker(args)
        return
    if args.phase == 'full':
        gate = json.loads((args.gate_root/'gate.json').read_text())
        assert gate['passed'] and gate['config_sha256'] == sha(CONFIG), 'development gate not passed'
    scenes = cfg['development_scenes'] if args.phase == 'dev' else sorted(
        d.name for d in args.inputs.iterdir() if (d/'manifest.json').exists())
    sources = parent.reference.helpers['source_manifest']()
    for name in ['scripts/run-ground-splat.py', 'scripts/run-free-equations-navigation.py',
                 'scripts/run-free-clearance-navigation.py', 'configs/navigation/free_clearance_v2.json']:
        sources['sources'][name] = sha(REPO/name)
    contract = dict(config=cfg, config_sha256=sha(CONFIG), source=sources, phase=args.phase,
        scenes=scenes, methods=list(METHODS), seeds=[int(x) for x in args.seeds.split(',')], tasks=args.tasks,
        inputs={s: {n: sha(args.inputs/s/n) for n in ['manifest.json', 'tasks.json', 'mesh.npz',
            'occupied_geometry.npz', 'free_geometry.npz', 'field.json']} for s in scenes})
    contract = json.loads(json.dumps(contract)); args.root.mkdir(parents=True, exist_ok=True)
    manifest = args.root/'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text()); contract['source']['integration'] = previous['source']['integration']
        assert contract == previous, 'source/input/config changed'
    else:
        save(manifest, contract)
    devices = args.gpus.split(','); assert 1 <= len(devices) <= 2
    queue = Queue()
    for gpu in devices: queue.put(gpu)
    def run(scene, method):
        folder = args.root/'workers'/scene/method; folder.mkdir(parents=True, exist_ok=True)
        gpu = queue.get()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(REPO/'src'),
            PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        cmd = [sys.executable, __file__, '--root', str(args.root), '--inputs', str(args.inputs),
               '--phase', args.phase, '--scene', scene, '--method', method, '--gpus', args.gpus]
        try:
            with (folder/'run.log').open('a') as log:
                result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        finally:
            queue.put(gpu)
        return dict(scene=scene, method=method, returncode=result.returncode, gpu=gpu)
    status = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [pool.submit(run, scene, method) for scene in scenes for method in METHODS]
        for future in as_completed(jobs):
            status.append(future.result()); save(args.root/'status.json', status); print(status[-1], flush=True)
    save(args.root/'complete.json', dict(expected_workers=len(jobs), finished_workers=len(status),
        failed_workers=[r for r in status if r['returncode']]))
    if args.phase == 'dev':
        rows = [json.loads(p.read_text()) for p in (args.root/'workers').glob('*/*/query-*.json')]
        stretches = []
        for row in rows:
            if row['method'] != cfg['primary_candidate']: continue
            base = json.loads((Path('/runs/navigation-free-equations-full-v1/workers')/row['scene']/
                'splat_free_corridor_metric'/f"query-{row['seed']}-{row['task']:02d}.json").read_text())
            if row['success'] and base['success']:
                stretches.append(row['path_length_m']/base['path_length_m'])
        passed = (len(rows) == 24 and all(r['success'] for r in rows) and
            len(stretches) == 8 and sum(stretches)/len(stretches) <= 1.03)
        save(args.root/'gate.json', dict(passed=passed, requests=len(rows), physical_successes=sum(r['success'] for r in rows),
            config_sha256=sha(CONFIG), primary_mean_length_ratio=sum(stretches)/len(stretches) if stretches else None,
            rule='All24 dev requests physically pass; primary mean length ratio <=1.03 against frozen corridor+metric. No parameter search.'))
        if not passed:
            raise SystemExit('Development gate failed; full evaluation forbidden')


if __name__ == '__main__':
    main()
