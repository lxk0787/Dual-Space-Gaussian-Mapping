#!/usr/bin/env python3
"""Isolated old/new full receipt publication and checkpoint validation.

No geometry/frontend rerun. Only exact-equivalent results may reuse scores.
Run each engine in a separate process, with identical thread settings.
"""
import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
import types
import numpy as np
import psutil
from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.core.packed_receipts import ByteKeyPackedReceipts
from gmmapro.core.observed_surface import ObservedSurfaceBank, ObservedSupportConfig

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = '46d71be'
V2 = Path('/runs/hierarchical-observed-support-v2-20261009')
V3 = Path('/runs/hierarchical-observed-support-v3-20261009')


def read(path): return json.loads(Path(path).read_text())


def frozen_module(name, path):
    code = subprocess.check_output(['git', 'show', f'{REFERENCE}:{path}'], text=True)
    module = types.ModuleType(name); sys.modules[name] = module
    exec(compile(code, f'git:{REFERENCE}/{path}', 'exec'), module.__dict__)
    return module


def run(a):
    archive = (V2/'packed-parity/receipts.npz' if a.scene == 'kitti360-0000'
               else V3/'office0-parity/receipts.npz')
    if a.engine == 'reference':
        cls = frozen_module('_receipts_v3', 'src/gmmapro/core/packed_receipts.py').ByteKeyPackedReceipts
        bank_cls = frozen_module('gmmapro.core._observed_v3', 'src/gmmapro/core/observed_surface.py').ObservedSurfaceBank
    else:
        cls, bank_cls = ByteKeyPackedReceipts, ObservedSurfaceBank
    process = psutil.Process(); gc.collect(); baseline_rss = process.memory_info().rss
    tick = time.perf_counter(); store = cls.load(archive); load_s = time.perf_counter()-tick
    gc.collect(); loaded_rss = process.memory_info().rss
    result = dict(scene=a.scene, engine=a.engine, records=len(store), source=str(archive),
                  source_sha256=digest(archive), baseline_rss=baseline_rss, loaded_rss=loaded_rss,
                  peak_rss_through_load=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  load_s=load_s, build_s=None, published_model_exact=None)
    if a.scene == 'kitti360-0000':
        source = V2/'kitti360-both'
        cfg = replace(ObservedSupportConfig(**read(source/'resolved_config.json')['support']), receipt_storage='packed_keys')
        bank = bank_cls(cfg); bank.cells = store; bank.latest = 954
        atomic_json(a.output/'resolved_config.json', dict(support=cfg.__dict__, accuracy_thresholds_changed=False))
        tick = time.perf_counter(); query = bank.query_index(); result['build_s'] = time.perf_counter()-tick
        result['peak_rss_through_build'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        with np.load(source/'finite_support.npz', allow_pickle=False) as z:
            for name in ('entities', 'means', 'covariances', 'views'):
                actual = getattr(query, name)
                np.testing.assert_array_equal(actual, z[name])
                if actual.dtype == z[name].dtype and actual.tobytes() != z[name].tobytes():
                    raise ValueError('bit pattern changed: '+name)
        result.update(published_model_exact=True, published=len(query.entities),
                      frozen_model_sha256=digest(source/'finite_support.npz'))
        if a.decode:
            with np.load(source/'candidate.npz', allow_pickle=False) as z: xyz = z['xyz']
            tick = time.perf_counter(); output = query.decode(xyz); result['decode_s'] = time.perf_counter()-tick
            with np.load(source/'local_readout.npz', allow_pickle=False) as z:
                for name, value in zip(('entity', 'score', 'margin'), output): np.testing.assert_array_equal(value, z[name])
            result.update(decoded_points=len(xyz), full_readout_exact=True,
                          frozen_readout_sha256=digest(source/'local_readout.npz'))
            del xyz, output
        del bank, query
        gc.collect()
    tick = time.perf_counter(); store.save(a.output/'receipts.npz'); result['save_s'] = time.perf_counter()-tick
    result['peak_rss_through_save'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    result['serialized_bytes'] = (a.output/'receipts.npz').stat().st_size
    with np.load(archive, allow_pickle=False) as old, np.load(a.output/'receipts.npz', allow_pickle=False) as new:
        if set(old.files) != set(new.files): raise ValueError('archive schema changed')
        hashes = {}
        for name in old.files:
            x, y = old[name], new[name]
            # Legacy indoor lineage view counters are uint16. Both reference
            # and current receipt writers canonically store signed int64.
            if name in ('keys', 'views'): x = x.astype(np.int64)
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                raise ValueError('non-exact restored/saved array '+name)
            hashes[name] = hashlib.sha256(y.tobytes()).hexdigest()
    result.update(archive_arrays_bitwise_exact=True, canonical_key_and_view_dtype='int64, identical to reference writer', array_sha256=hashes,
                  scope='isolated CPU process; peaks cumulative through named phase, not end-to-end mapper')
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument('--scene', required=True, choices=['office0', 'kitti360-0000'])
    p.add_argument('--engine', required=True, choices=['reference', 'current'])
    p.add_argument('--output', required=True, type=Path); p.add_argument('--decode', action='store_true')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__).resolve(), ROOT/'src/gmmapro/core/packed_receipts.py', ROOT/'src/gmmapro/core/observed_surface.py']
    state = dict(status='running', failures=[], reference_commit=REFERENCE,
                 integration_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                 source_sha256={str(path):digest(path) for path in paths}, device='CPU', seed=0,
                 gt_used_by_method=False, arguments={**vars(a), 'output':str(a.output)})
    atomic_json(a.output/'manifest.json', state)
    try:
        result = run(a); atomic_json(a.output/'result.json', result)
        state.update(status='complete'); print(json.dumps(result), flush=True)
    except BaseException as error:
        state.update(status='failed', failures=[dict(error=str(error), traceback=traceback.format_exc())]); raise
    finally: atomic_json(a.output/'manifest.json', state)


if __name__ == '__main__': main()
