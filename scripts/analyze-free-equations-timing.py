#!/usr/bin/env python3
"""Paired scene-bootstrap timing supplement; never reruns or selects planners."""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.navigation.ompl_common import save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, default=Path(
        '/root/gmmappro/reports/latest/navigation_free_equations_20261105'))
    args = parser.parse_args()
    source = args.report / 'same_gpu_timing.json'
    rows = json.loads(source.read_text())['rows']
    assert len(rows) == 144
    methods = sorted({r['method'] for r in rows})
    scenes = sorted({r['scene'] for r in rows})
    assert len(methods) == 6 and len(scenes) == 4
    means = {}
    for method in methods:
        means[method] = []
        for scene in scenes:
            group = [r for r in rows if r['method'] == method and r['scene'] == scene]
            assert {(r['task'], r['repeat']) for r in group} == {
                (task, repeat) for task in range(2) for repeat in range(3)}
            means[method].append(float(np.mean([r['query_s'] for r in group])))
    pairs = []
    for base in ['splat_ground', 'splat_ground_free_corridor']:
        for candidate in methods:
            if candidate == base:
                continue
            delta = np.array(means[candidate]) - means[base]
            rng = np.random.default_rng(0)
            boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
            pairs.append(dict(base=base, candidate=candidate,
                scene_delta_s=dict(zip(scenes, delta.tolist())),
                n_scenes=len(scenes), mean_delta_s=float(delta.mean()),
                std_delta_s=float(delta.std(ddof=1)),
                ci95_delta_s=np.percentile(boot, [2.5, 97.5]).tolist(),
                macro_mean_relative_change=float(delta.mean() / np.mean(means[base]))))
    save(args.report / 'same_gpu_paired.json', dict(
        timing_sha256=sha(source), source_sha256=sha(__file__), pairs=pairs,
        bootstrap_samples=10000, bootstrap_seed=0,
        note='Four development scenes only, paired scene bootstrap; shared GPU, '
             'not exclusive-server test performance or independent physical validation.'))


if __name__ == '__main__':
    main()
