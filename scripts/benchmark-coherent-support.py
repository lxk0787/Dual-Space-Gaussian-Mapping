#!/usr/bin/env python3
"""Exact paired native query benchmark; no network, GT or GPU inference."""
import argparse
import json
from pathlib import Path
import time
import ast
import subprocess
from dataclasses import replace
from types import SimpleNamespace, MethodType

import numpy as np

from gmmapro.outdoor.field_backend import FieldBackend
from gmmapro.outdoor.field_replay import atomic_json, digest


def frozen_function(path, name, class_name=None):
    source = subprocess.check_output(['git', 'show', '2b619e6:'+path], text=True)
    tree = ast.parse(source)
    body = tree.body if class_name is None else next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    function = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '2b619e6:'+path, 'exec'), namespace)
    return namespace[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--points', type=int, default=300000)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if min(args.points, args.repeats) < 1:
        raise ValueError('positive budgets required')
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path('/runs/outdoor-field-v1-full-20260929')
    import gmmap_cpp
    result = dict(schema='coherent_support_benchmark_v1', native_sha256=digest(Path(gmmap_cpp.__file__)),
                  block_size=16, candidate_budget=128, threads=4, cases={}, failures=[],
                  scope='frozen final-map native support only; not end-to-end FPS')
    result['readout_reference_commit'] = '2b619e6'
    root_code = Path(__file__).resolve().parents[1]
    result['sources'] = {path: digest(root_code/path) for path in (
        'scripts/benchmark-coherent-support.py', 'src/gmmapro/core/support_algebra.py',
        'src/gmmapro/outdoor/ellipsoid_instances.py',
        'third_party/GMMap/src/python/ellipsoid_support.h')}
    old_hard = frozen_function('src/gmmapro/core/support_algebra.py', 'hard_sparse_support')
    old_decode = frozen_function('src/gmmapro/outdoor/ellipsoid_instances.py', 'decode', 'OnlineEllipsoidInstanceGraph')
    from gmmapro.core import support_algebra, object_responsibility
    from gmmapro.outdoor import field_support
    modules = (support_algebra, object_responsibility, field_support)
    for scene in ('kitti360-0000', 'semantickitti-0008'):
        try:
            replay = Path(json.loads((root/'tasks'/('replay-R-'+scene+'.json')).read_text())['output'])
            capture = Path(json.loads((root/'tasks'/('capture-'+scene+'.json')).read_text())['output'])
            backend = FieldBackend.load(replay/'field_map')
            source = capture/'raw_predictions/gmmap_instance_decode_inputs.npz'
            with np.load(source) as z:
                xyz = z['xyz']
            points = xyz[np.linspace(0, len(xyz)-1, min(args.points, len(xyz)), dtype=int)]
            operator = backend.index.native
            functions = (lambda: operator.query_values_pointwise(points, 4),
                         lambda: operator.query_values_coherent(points, 4))
            a, b = [f() for f in functions]
            for left, right in zip(a, b):
                np.testing.assert_array_equal(left, right)
            timings = [[], []]
            for r in range(args.repeats):
                for k in ((0, 1) if r % 2 == 0 else (1, 0)):
                    start = time.perf_counter(); functions[k](); timings[k].append(time.perf_counter()-start)
            result['cases'][scene] = dict(points=len(points), pairs=len(a[1]), exact=True,
                source_sha256=digest(source), pointwise_s=timings[0], coherent_s=timings[1],
                speedup=float(np.mean(timings[0])/np.mean(timings[1])))
            # Include Python sparse evidence/exclusion/CSR assembly. Native-only
            # throughput is not the performance of the complete readout.
            backend.config = replace(backend.config, object_query_policy='unified_causal')
            backend.object_field_query()
            fallback = SimpleNamespace(query=operator.query, query_values=operator.query_values_pointwise)
            def decode(native):
                backend.index.native = native
                methods = [m.hard_sparse_support for m in modules]
                graph_decode = backend.graph.decode
                if native is fallback:
                    for m in modules: m.hard_sparse_support = old_hard
                    backend.graph.decode = MethodType(old_decode, backend.graph)
                try:
                    return backend.decode(points)
                finally:
                    backend.index.native = operator
                    backend.graph.decode = graph_decode
                    for m, method in zip(modules, methods): m.hard_sparse_support = method
            baseline, candidate = decode(fallback), decode(operator)
            for a, b in zip(baseline, candidate):
                np.testing.assert_array_equal(a, b)
            readout = [[], []]
            for r in range(args.repeats):
                for k in ((0, 1) if r % 2 == 0 else (1, 0)):
                    start = time.perf_counter(); decode((fallback, operator)[k]); readout[k].append(time.perf_counter()-start)
            result['cases'][scene]['readout'] = dict(pointwise_s=readout[0], auto_s=readout[1],
                speedup=float(np.mean(readout[0])/np.mean(readout[1])), exact_labels_confidence_overrides=True)
            print(scene, result['cases'][scene], flush=True)
        except Exception as error:
            result['failures'].append(dict(scene=scene, error=repr(error)))
        atomic_json(args.output/'benchmark.json', result)
    if result['failures']:
        raise SystemExit(str(result['failures']))


if __name__ == '__main__':
    main()
