#!/usr/bin/env python3
"""Paired CPU readout microbenchmark against the accepted aea1d01 path.

Frozen full-map inputs only; no GT, neural inference, threshold search or new
online-accuracy claims. Samples are equally spaced, never selected by scores.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import types

import numpy as np

from gmmapro.outdoor.field_backend import FieldBackend
from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = 'aea1d01'


def reference_module():
    exclusion_name = 'gmmapro.core._frozen_causal_exclusion'
    exclusion = types.ModuleType(exclusion_name)
    exclusion.__package__ = 'gmmapro.core'
    sys.modules[exclusion_name] = exclusion
    source = subprocess.check_output(['git', 'show', REFERENCE + ':src/gmmapro/core/causal_exclusion.py'], cwd=ROOT, text=True)
    exec(compile(source, REFERENCE + ':causal_exclusion.py', 'exec'), exclusion.__dict__)
    name = 'gmmapro.core._frozen_gaussian_query'
    module = types.ModuleType(name)
    module.__package__ = 'gmmapro.core'
    sys.modules[name] = module
    code = subprocess.check_output(['git', 'show', REFERENCE + ':src/gmmapro/core/gaussian_object_query.py'], cwd=ROOT, text=True)
    code = code.replace('from .causal_exclusion import CausalExclusion',
                        'from ._frozen_causal_exclusion import CausalExclusion')
    exec(compile(code, REFERENCE + ':gaussian_object_query.py', 'exec'), module.__dict__)
    return module


def timed(function):
    start = time.perf_counter()
    value = function()
    return value, time.perf_counter() - start


def summary(values):
    return dict(mean_s=float(np.mean(values)), p50_s=float(np.median(values)),
                p95_s=float(np.percentile(values, 95)), samples_s=values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference-root', type=Path, default=Path('/runs/outdoor-field-v1-full-20260929'))
    p.add_argument('--points', type=int, default=300000)
    p.add_argument('--repeats', type=int, default=5)
    args = p.parse_args()
    if args.points < 1 or args.repeats < 1:
        raise ValueError('positive benchmark sizes required')
    args.output.mkdir(parents=True, exist_ok=False)
    import gmmap_cpp
    report = dict(schema='gaussian_query_reuse_benchmark_v1', status='running',
        reference_commit=REFERENCE, device='cpu', threads=4, processor=platform.processor(),
        python=platform.python_version(), native_sha256=digest(Path(gmmap_cpp.__file__)),
        scope='paired warmed frozen-map query only, not full pipeline FPS',
        cases={}, failures=[], sources={str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__).resolve(), ROOT/'src/gmmapro/core/gaussian_object_query.py',
            ROOT/'src/gmmapro/outdoor/field_backend.py', ROOT/'src/gmmapro/outdoor/field_support.py',
            ROOT/'src/gmmapro/core/causal_exclusion.py',
            ROOT/'third_party/GMMap/src/python/ellipsoid_support.h')})
    old = reference_module()
    for scene in ('kitti360-0000', 'semantickitti-0008'):
        try:
            replay = Path(json.loads((args.reference_root/'tasks'/('replay-R-'+scene+'.json')).read_text())['output'])
            capture = Path(json.loads((args.reference_root/'tasks'/('capture-'+scene+'.json')).read_text())['output'])
            backend = FieldBackend.load(replay/'field_map')
            backend.config = replace(backend.config, object_query_policy='unified_causal')
            source = capture/'raw_predictions/gmmap_instance_decode_inputs.npz'
            with np.load(source, allow_pickle=False) as z:
                xyz = z['xyz']
            points = xyz[np.linspace(0, len(xyz)-1, min(args.points,len(xyz)), dtype=int)]
            # Both index construction times are separate from warmed readout.
            reference, old_build = timed(lambda: old.from_occupied_graph(
                backend.snapshot, backend.graph, backend.config, causal_exclusion=True))
            candidate, new_build = timed(backend.object_field_query)

            def baseline():
                # This is the old FieldBackend.decode: redundant full parent
                # query, then chunked object query on a second native index.
                support = backend.index.query(points)
                parents = support.hard(backend.snapshot)[0]
                native = backend.graph.decode(parents)
                labels, confidence, _ = reference.decode(points)
                return labels, confidence, int(np.count_nonzero(labels != native))

            def optimized():
                return backend.decode(points)

            expected = baseline()
            actual = optimized()
            for a, b in zip(expected, actual):
                np.testing.assert_array_equal(a, b)
            durations = [[], []]
            for repeat in range(args.repeats):
                # Alternate ordering to limit drift bias on a shared machine.
                for i in ((0,1) if repeat % 2 == 0 else (1,0)):
                    _, seconds = timed((baseline, optimized)[i])
                    durations[i].append(seconds)
            full = backend.index.query(points)
            values = backend.index.query(points, gradients=False)
            for key in ('indptr', 'columns', 'likelihood'):
                np.testing.assert_array_equal(getattr(full,key),getattr(values,key))
            arrays = ('indptr', 'columns', 'likelihood', 'gradient')
            report['cases'][scene] = dict(points=len(points), components=len(backend.snapshot.ids),
                support_pairs=len(full.columns), exact_labels_confidence_overrides=True,
                old=summary(durations[0]), optimized=summary(durations[1]),
                speedup=float(np.mean(durations[0])/np.mean(durations[1])),
                old_build_s=old_build, shared_build_s=new_build,
                full_support_array_bytes=sum(getattr(full,key).nbytes for key in arrays),
                values_support_array_bytes=sum(getattr(values,key).nbytes for key in arrays),
                index_shared=candidate.operator is backend.index.native,
                input_sha256=digest(source), geometry_sha256=digest(replay/'field_map/field_geometry.npz'))
            print(scene, json.dumps(report['cases'][scene]), flush=True)
        except Exception as error:
            report['failures'].append(dict(scene=scene,error=repr(error)))
        atomic_json(args.output/'benchmark.json', report)
    report['status'] = 'failed' if report['failures'] else 'complete'
    atomic_json(args.output/'benchmark.json', report)
    if report['failures']:
        raise SystemExit(str(report['failures']))


if __name__ == '__main__':
    main()
