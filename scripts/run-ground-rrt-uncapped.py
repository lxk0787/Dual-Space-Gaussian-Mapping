#!/usr/bin/env python3
"""Recoverable, CPU-only, no-deadline rerun of the original Python RRT.

Same map/queries/edge checker as ground-full-v1. No meshes enter search.
First feasible paths are persisted before unlimited deterministic shortcutting.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.ompl_common import save, sha
from gmmapro.navigation.se3_body import SE3Collision
from gmmapro.navigation.se3_planner import plan_se3, SE3MeshValidator

REPO = Path(__file__).resolve().parents[1]
SOURCES = ['scripts/run-ground-rrt-uncapped.py', 'src/gmmapro/navigation/se3_planner.py',
           'src/gmmapro/navigation/se3_body.py', 'src/gmmapro/navigation/ellipsoid_constraints.py',
           'src/gmmapro/navigation/ellipsoid_planner.py', 'src/gmmapro/navigation/ground_benchmark.py',
           'src/gmmapro/navigation/stair_domain.py', 'src/gmmapro/navigation/pose_spline_contract.py',
           'src/gmmapro/navigation/ompl_common.py']
INPUTS = ['tasks.json', 'occupied_geometry.npz', 'free_geometry.npz', 'mesh.npz', 'manifest.json']


def worker(job):
    inputs, root, scene, seed, task_id = job
    inp, folder = Path(inputs)/scene, Path(root)/'workers'/scene/'ground_rrt_uncapped'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/f'query-{seed}-{task_id:02d}.json'
    if target.exists():
        return json.loads(target.read_text())
    try:
        os.nice(5)
    except OSError:
        pass
    setup_tick = time.perf_counter()
    packet = json.loads((inp/'tasks.json').read_text())
    task = next(t for t in packet['tasks'] if t['task'] == task_id)
    domain = domain_from_packet(packet)
    with np.load(inp/'occupied_geometry.npz') as data:
        collision = SE3Collision(domain.body, data['means'], data['covariances']*4)
    a, b = np.array(task['start']), np.array(task['goal'])
    row = dict(scene=scene, method='ground_rrt_uncapped', seed=seed, task=task_id,
               success=False, solver_success=False, physical_success=False, model_success=False,
               query_s=0., validation_s=0., failure=None, path_length_m=None,
               setup_s=time.perf_counter()-setup_tick, timeout_s=None, max_iterations=None,
               straight_distance_m=float(np.linalg.norm(b[:3]-a[:3])))
    def first(path, details):
        save(folder/f'first-{seed}-{task_id:02d}.json', dict(scene=scene, seed=seed, task=task_id,
             path=path.tolist(), details=details, map_sha256=sha(inp/'occupied_geometry.npz')))
    path = None
    tick = time.perf_counter()
    try:
        path, details = plan_se3(a, b, collision, domain, seed=seed, timeout=None,
                                max_iterations=None, rotate=False, on_first_solution=first)
        row.update(solver_success=True, details=details)
    except Exception as exc:
        row.update(failure=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc())
    row['query_s'] = time.perf_counter()-tick
    row['collision_calls'] = collision.calls
    row['collision_subdivisions'] = collision.subdivisions
    if path is not None:
        row.update(path=path.tolist(), path_length_m=float(np.linalg.norm(np.diff(path[:,:3], axis=0), axis=1).sum()),
                   max_height_error_m=float(np.max(abs(path[:,2]-domain.height))) if hasattr(domain, 'height') else None)
        tick = time.perf_counter()
        try:
            with np.load(inp/'mesh.npz') as data:
                mesh = SE3MeshValidator(data['triangles'], domain.body, domain.lo, domain.hi)
            val = mesh.validate(path, a, b)
            ground = all(domain.segment(x,y) for x,y in zip(path[:-1], path[1:]))
            row.update(physical_validation=val, ground_valid=ground,
                       physical_success=bool(val['valid'] and ground), success=bool(val['valid'] and ground))
            if not row['success']:
                row['failure'] = 'physical_or_ground_domain_rejected'
        except Exception as exc:
            row.update(failure='validation '+type(exc).__name__+': '+str(exc), traceback=traceback.format_exc())
        row['validation_s'] = time.perf_counter()-tick
        tick = time.perf_counter()
        try:
            row['model_valid'] = all(collision(x,y) for x,y in zip(path[:-1], path[1:]))
            row['model_success'] = bool(row['success'] and row['model_valid'])
        except Exception as exc:
            row['model_validation_error'] = str(exc)
        row['model_validation_s'] = time.perf_counter()-tick
    row['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    row['peak_vram_bytes'] = 0
    save(target, row)
    return {k:v for k,v in row.items() if k not in ['path', 'traceback']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('/runs/navigation-ground-field-v1/inputs'))
    p.add_argument('--root', type=Path, default=Path('/runs/navigation-ground-rrt-uncapped-v1'))
    p.add_argument('--scenes', default='all')
    p.add_argument('--seeds', default='0,1,2')
    p.add_argument('--tasks', type=int, default=10)
    p.add_argument('--workers', type=int, default=24)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    scenes = sorted(d.name for d in a.inputs.iterdir() if (d/'manifest.json').exists()) if a.scenes=='all' else a.scenes.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    contract = dict(scenes=scenes, seeds=seeds, tasks=a.tasks, workers=a.workers,
        timeout_s=None, max_iterations=None, radius_m=.23, occupied_sigma=2., rotate=False,
        translation_step_m=.25, goal_bias=.15, shortcut='original greedy, no deadline',
        sources={n:sha(REPO/n) for n in SOURCES},
        inputs={s:{n:sha(a.inputs/s/n) for n in INPUTS} for s in scenes},
        planner='project Python RRT-Connect, not OMPL',
        success='solver AND exact endpoints AND continuous original physical mesh AND ground support')
    manifest = a.root/'manifest.json'
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        assert prior['contract']==contract, 'Frozen source/input/config mismatch'
    else:
        save(manifest, dict(contract=contract, integration=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip(),
            python=sys.version, platform=platform.platform(), numpy=np.__version__, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            cpu_count=os.cpu_count(), thread_env={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']},
            git_status=subprocess.check_output(['git','status','--short'], cwd=REPO, text=True)))
    jobs = [(str(a.inputs),str(a.root),s,seed,t['task']) for s in scenes for seed in seeds
            for t in json.loads((a.inputs/s/'tasks.json').read_text())['tasks'][:a.tasks]]
    # Interleave scenes: do not put every worker on one scene's identical asset.
    jobs.sort(key=lambda j:(j[3],j[4],j[2]))
    started = time.perf_counter(); done = []; errors = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending = {pool.submit(worker,j):j for j in jobs}
        while pending:
            finished,_ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for f in finished:
                job=pending.pop(f)
                try:
                    row=f.result();done.append(row)
                    print(row['scene'],row['seed'],row['task'],row['success'],round(row['query_s'],3),row.get('failure'),flush=True)
                except Exception:
                    errors.append(dict(job=job,traceback=traceback.format_exc()))
            status=dict(expected=len(jobs),completed=len(done),successes=sum(r['success'] for r in done),
                        pending=len(pending),worker_errors=errors,elapsed_s=time.perf_counter()-started)
            save(a.root/'status.json',status)
    save(a.root/'complete.json',status)


if __name__=='__main__':
    main()
