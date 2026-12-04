#!/usr/bin/env python3
"""Complete hashed KITTI replay for lossless receipt storage, not a new metric run."""
import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path
import resource
import sys
import time
import traceback
import numpy as np
from gmmapro.core.observed_surface import ObservedSurfaceBank,ObservedSupportConfig
from gmmapro.core.packed_receipts import PackedReceipts
from gmmapro.outdoor.field_replay import ReplayReader,atomic_json,digest
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.observation_consistency import ObservationConsistency

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy_helper',ROOT/'scripts/run-hierarchical-support-development.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)


def run(a):
    config=h.read(ROOT/'configs/benchmark/hierarchical_observed_support_dev_v1.json')
    cfg=ObservedSupportConfig(**config['outdoor'])
    old=ObservedSurfaceBank(cfg);new=ObservedSurfaceBank(replace(cfg,receipt_storage='packed'))
    replay=ReplayReader(h.source_task('capture-kitti360-0000')/'replay')
    consistency=ObservationConsistency(FieldConfig(**config['consistency']));timing=[]
    for obs,snapshot,lineage in replay:
        weights,_=consistency.observe(obs,snapshot,lineage,obs.native_components,obs.entities)
        weights*=np.where(obs.boundary,.5,1.)
        durations={}
        for name,bank in ([('dictionary',old),('packed',new)] if obs.index%2==0 else [('packed',new),('dictionary',old)]):
            tick=time.perf_counter();bank.update(obs.index,obs.points,obs.entities,weights=weights)
            durations[name]=time.perf_counter()-tick
        if len(old.cells)!=len(new.cells):raise ValueError('receipt membership changed')
        timing.append(dict(frame=obs.frame_id,cells=len(new.cells),**durations))
        if (obs.index+1)%100==0:
            atomic_json(a.output/'progress.json',dict(frames=obs.index+1,total=len(replay.manifest['records']),cells=len(new.cells)))
            print(timing[-1],flush=True)
    # Compare EVERY retained receipt, not only published/multi-view cells.
    keys=sorted(old.cells)
    if keys!=sorted(new.cells):raise ValueError('receipt keys differ')
    for start in range(0,len(keys),8192):
        chunk=keys[start:start+8192]
        before=[old.cells[k] for k in chunk];after=[new.cells[k] for k in chunk]
        for column in range(4):np.testing.assert_array_equal(np.array([p[column] for p in before]),np.array([p[column] for p in after]))
    frozen=Path('/runs/hierarchical-observed-support-dev-20261009/kitti360-0000-a3/finite_support.npz')
    q=new.query_index()
    with np.load(frozen,allow_pickle=False) as z:
        for field in ('entities','means','covariances','views'):np.testing.assert_array_equal(getattr(q,field),z[field])
    new.cells.save(a.output/'receipts.npz')
    # Receipt file alone does not include native geometry, tracker or language.
    atomic_json(a.output/'receipt_state.json',dict(latest=new.latest,config=config['outdoor'],schema='observed_receipts_v1',
        receipt_sha256=digest(a.output/'receipts.npz'),scope='support receipts only; not complete map resume'))
    restored=PackedReceipts.load(a.output/'receipts.npz')
    for start in range(0,len(keys),8192):
        chunk=keys[start:start+8192]
        for column in range(4):np.testing.assert_array_equal(
            np.array([new.cells[k][column] for k in chunk]),np.array([restored[k][column] for k in chunk]))
    # Owned value storage accounting excludes the shared key format/dict; RSS
    # is separately reported for this combined validation process, not savings.
    value_bytes=sum(sys.getsizeof(packet)+sum(sys.getsizeof(x) for x in packet) for packet in old.cells.values())
    packed_bytes=new.cells.numeric_capacity_bytes+sum(sys.getsizeof(x) for x in new.cells.rows.values())
    atomic_json(a.output/'timing.json',timing)
    return dict(frames=len(timing),cells=len(keys),published=len(q.entities),all_receipts_exact=True,
        frozen_published_model_exact=True,restore_exact=True,receipt_serialized_bytes=(a.output/'receipts.npz').stat().st_size,
        dictionary_value_owned_bytes=value_bytes,packed_value_owned_bytes=packed_bytes,
        memory_scope='owned packet values only; both still have same entity-cell key dictionary; not whole-map RSS savings',
        combined_validation_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        timings={name:dict(mean=float(np.mean([t[name] for t in timing])),p50=float(np.median([t[name] for t in timing])),
            p95=float(np.quantile([t[name] for t in timing],.95))) for name in ('dictionary','packed')},
        sources={str(replay.root/'manifest.json'):digest(replay.root/'manifest.json'),str(frozen):digest(frozen)})


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',failures=[],source={str(p):digest(p) for p in [Path(__file__),ROOT/'src/gmmapro/core/packed_receipts.py',ROOT/'src/gmmapro/core/observed_surface.py']})
    atomic_json(a.output/'manifest.json',state)
    try:
        result=run(a);atomic_json(a.output/'result.json',result);state.update(status='complete',result=result);print(result,flush=True)
    except BaseException as e:
        state.update(status='failed',failures=[dict(error=str(e),traceback=traceback.format_exc())]);raise
    finally:atomic_json(a.output/'manifest.json',state)


if __name__=='__main__':main()
