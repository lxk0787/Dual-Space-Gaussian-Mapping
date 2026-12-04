#!/usr/bin/env python3
"""Isolated tuple/byte-key receipt memory measurement, exact state and continuation."""
import argparse
import gc
import hashlib
import importlib.util
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
import types
import numpy as np
import psutil
from gmmapro.core.packed_receipts import ByteKeyPackedReceipts
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]


def worker(a):
    if a.engine=='tuple':
        code=subprocess.check_output(['git','show','868ead7:src/gmmapro/core/packed_receipts.py'],text=True)
        old=types.ModuleType('_old_receipts');exec(compile(code,'git:868ead7/packed_receipts.py','exec'),old.__dict__)
        cls=old.PackedReceipts
    else:cls=ByteKeyPackedReceipts
    process=psutil.Process();gc.collect();start_rss=process.memory_info().rss
    tick=time.perf_counter();store=cls.load(a.input);load_s=time.perf_counter()-tick
    gc.collect();resident=process.memory_info().rss;peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    with np.load(a.input,allow_pickle=False) as z:keys,values,views=z['keys'],z['values'],z['views']
    if sorted(store)!=[tuple(map(int,k)) for k in keys]:raise ValueError('logical keys/order changed')
    for start in range(0,len(keys),8192):
        packets=[store[tuple(map(int,k))] for k in keys[start:start+8192]]
        reconstructed=np.array([np.r_[w,s,q.ravel()] for w,s,q,v in packets])
        np.testing.assert_array_equal(reconstructed,values[start:start+8192])
        np.testing.assert_array_equal([v for w,s,q,v in packets],views[start:start+8192])
    selected=[tuple(map(int,k)) for k in keys[::max(1,len(keys)//100)]]
    for key in selected:
        before=store[key];del store[key]
        if key in store:raise ValueError('stale removed key')
        store[key]=before
        for x,y in zip(store[key],before):np.testing.assert_array_equal(x,y)
        # Exact subsequent addition and restoration; no identity reassignment.
        added=tuple(x+y for x,y in zip(before,before));store[key]=added
        for x,y in zip(store[key],added):np.testing.assert_array_equal(x,y)
        store[key]=before
    # Count distinct Python objects once, not four integers per key if shared.
    seen=set();key_bytes=0
    for key in store.rows:
        if id(key) not in seen:key_bytes+=sys.getsizeof(key);seen.add(id(key))
        if isinstance(key,tuple):
            for part in key:
                if id(part) not in seen:key_bytes+=sys.getsizeof(part);seen.add(id(part))
    del seen
    saved=None
    if a.engine=='bytes':
        archive=a.output/'receipts.npz';store.save(archive)
        with np.load(archive,allow_pickle=False) as z:
            for name,expected in [('keys',keys),('values',values),('views',views)]:np.testing.assert_array_equal(z[name],expected)
        saved=archive.stat().st_size
    return dict(engine=a.engine,records=len(keys),load_s=load_s,logical_state_exact=True,remove_reinsert_update_exact=True,
        archive_arrays_exact=True if saved is not None else None,serialized_bytes=saved,
        key_objects_bytes=key_bytes,dict_container_bytes=sys.getsizeof(store.rows),row_value_bytes=sum(sys.getsizeof(v) for v in store.rows.values()),
        numeric_capacity_bytes=store.numeric_capacity_bytes,steady_rss_after_load=resident,process_baseline_rss=start_rss,
        peak_rss_through_load=peak,source=str(a.input),source_sha256=digest(a.input),
        rss_scope='isolated interpreter after load and GC; includes allocator retention/imports, not full mapper')


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--engine',choices=['tuple','bytes'],required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',failures=[],engine=a.engine,code_sha256=digest(ROOT/'src/gmmapro/core/packed_receipts.py'))
    atomic_json(a.output/'manifest.json',state)
    try:
        result=worker(a);atomic_json(a.output/'result.json',result);state.update(status='complete',result=result);print(result,flush=True)
    except BaseException as e:
        state.update(status='failed',failures=[dict(error=str(e),traceback=traceback.format_exc())]);raise
    finally:atomic_json(a.output/'manifest.json',state)


if __name__=='__main__':main()
