#!/usr/bin/env python3
"""Sequential, same-device matched query timing; never retunes parameters."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace
import numpy as np
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.ompl_common import save, sha


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


def main():
    p = argparse.ArgumentParser(); p.add_argument('--gpu', required=True); args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu
    import torch
    torch.set_num_threads(1)
    repo = Path(__file__).resolve().parents[1]
    old = module('timing_old_equations', repo/'scripts/run-free-equations-navigation.py')
    new = module('timing_new_clearance', repo/'scripts/run-free-clearance-navigation.py')
    cfg = json.loads(new.CONFIG.read_text()); rows = []; warm = []
    methods = ['splat_ground', 'splat_ground_free_corridor', 'splat_free_corridor_metric']+list(new.METHODS)
    for scene in cfg['development_scenes']:
        inp = Path('/runs/navigation-ground-field-v1/inputs')/scene
        packet = json.loads((inp/'tasks.json').read_text()); domain = domain_from_packet(packet)
        occ = np.load(inp/'occupied_geometry.npz'); plans = {}
        for method in methods:
            arg = SimpleNamespace(scene=scene, method=method, inputs=inp.parent,
                root=Path('/runs/navigation-free-clearance-timing-v2'), metric_weight=.001)
            if method in new.METHODS:
                query, _ = new.make_planner(arg, occ, domain, None)
            elif method in old.VARIANTS:
                query, _ = old.make_planner(arg, occ, domain, None)
            else:
                atlas = None
                if method != 'splat_ground':
                    with (Path('/runs/navigation-ground-full-v1/atlas')/scene/'atlas.pkl').open('rb') as f:
                        atlas = pickle.load(f)
                query, _ = old.reference.make_planner(arg, occ, domain, atlas)
            plans[method] = query; task = packet['tasks'][0]
            tick = time.perf_counter(); query(np.array(task['start']), np.array(task['goal']))
            warm.append(dict(scene=scene, method=method, seconds=time.perf_counter()-tick))
        for repeat in range(3):
            for task in packet['tasks'][:2]:
                offset = (2*repeat+task['task']) % len(methods)
                for position, method in enumerate(methods[offset:]+methods[:offset]):
                    tick = time.perf_counter()
                    path, spans, details = plans[method](np.array(task['start']), np.array(task['goal']))
                    rows.append(dict(scene=scene, task=task['task'], repeat=repeat, method=method,
                        position=position, query_s=time.perf_counter()-tick,
                        phases={k: details['official'].get('times_'+k) for k in ['astar', 'collision_set', 'polytope', 'opt']},
                        equations=details.get('equations'), spans_sha256=__import__('hashlib').sha256(spans.tobytes()).hexdigest()))
        print('matched timing complete', scene, flush=True)
        del plans
        torch.cuda.empty_cache()
    save(Path('/runs/navigation-free-clearance-timing-v2/timing.json'), dict(rows=rows,
        warmups=warm, gpu=args.gpu, source_sha256=sha(__file__), config_sha256=sha(new.CONFIG),
        torch=torch.__version__, note='Four development scenes, six methods, two tasks, three repeats, equal warmups; each method occupies each cyclic position once per scene. Shared server not exclusive. Timing-only, not new physical success evidence.'))


if __name__ == '__main__': main()
