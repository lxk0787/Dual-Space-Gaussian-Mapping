#!/usr/bin/env python3
"""Separate semantic-only readout control; same O evidence/bank and R identities.

This is not a new online mapping run or an automatically selected candidate.
It diagnoses bounded-coreset coverage without re-running any vision model.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.outdoor.field_snapshot import QuerySnapshot
from gmmapro.outdoor.field_readout import query_language
from gmmapro.outdoor.coverage_field_readout import coverage_probabilities


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field-run',type=Path,required=True)
    parser.add_argument('--hard-control',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backoff-active-unknown',action='store_true',
                        help='separate broader ablation, not the conservative default')
    a=parser.parse_args();root=Path(__file__).resolve().parents[1]
    source=json.loads((a.field_run/'manifest.json').read_text())
    control=json.loads((a.hard_control/'manifest.json').read_text())
    cache=json.loads((a.cache/'manifest.json').read_text());sha=digest(a.cache/'manifest.json')
    if (source.get('status')!='complete' or source.get('stage')!='O'
        or control.get('status')!='complete' or control.get('stage')!='R'
        or any(m.get('source_replay_sha256')!=sha for m in (source,control))
        or cache.get('status')!='complete' or cache.get('gt_used') is not False
        or source['frames']!=control['frames'] or source['frames']!=len(cache['records'])):
        raise ValueError('need complete same-stream O/R and GT-free cache')
    features=a.cache/'query_features.npz'
    if digest(features)!=cache['publication_binding']['query_features_sha256']:
        raise ValueError('changed same-encoder query embeddings')
    with np.load(features,allow_pickle=False) as z:text=z['features'];labels=z['label_ids']
    runtime=json.loads((root/'configs/benchmark/outdoor_field_v1.json').read_text())
    sys.path.insert(0,str(Path(runtime['native_build'])/'python'))
    backend=QuerySnapshot.load(a.field_run/'field_map/field_query.npz')
    with np.load(a.field_run/'raw_predictions/gmmap.npz',allow_pickle=False) as z:original_xyz=z['xyz'].copy()
    with np.load(a.hard_control/'raw_predictions/gmmap.npz',allow_pickle=False) as z:
        xyz=z['xyz'].copy();instances=z['instance_ids'].copy()
    if not np.array_equal(xyz,original_xyz):raise ValueError('semantic-only control requires identical surface')
    a.output.mkdir(parents=True,exist_ok=False);raw=a.output/'raw_predictions';raw.mkdir()
    tick=time.perf_counter();semantic=np.zeros(len(xyz),np.uint16);confidence=np.zeros(len(xyz),np.float32)
    counters=dict(surface_points=len(xyz),all_unknown_responsibility=0,missing_stable_prototype=0,known_semantics=0)
    bank_ids={int(r['track_id']) for r in backend.bank.records(stable_only=True)}
    chunk=backend.config.query_chunk_points
    for start in range(0,len(xyz),chunk):
        selected=slice(start,start+chunk)
        ids,prob,_=coverage_probabilities(backend,xyz[selected],backoff_active_unknown=a.backoff_active_unknown)
        available=np.array([int(e) in bank_ids for e in ids],float)
        known_mass=np.asarray(prob[:,1:].sum(1)).ravel()
        language_mass=np.asarray(prob@available).ravel()
        semantic[selected],confidence[selected],_=query_language(prob,ids,backend.bank,text,labels)
        counters['all_unknown_responsibility']+=int(np.count_nonzero(known_mass==0))
        counters['missing_stable_prototype']+=int(np.count_nonzero((known_mass>0)&(language_mass==0)))
        counters['known_semantics']+=int(np.count_nonzero(semantic[selected]))
        atomic_json(a.output/'progress.json',dict(points=min(start+chunk,len(xyz)),total=len(xyz)))
    np.savez_compressed(raw/'gmmap.npz',xyz=xyz,labels=semantic,confidence=confidence,instance_ids=instances)
    with np.load(raw/'gmmap.npz',allow_pickle=False) as z:
        assert np.array_equal(z['xyz'],xyz) and np.array_equal(z['instance_ids'],instances)
    source_files=[a.field_run/'manifest.json',a.field_run/'field_map/field_query.npz',
        a.hard_control/'manifest.json',a.hard_control/'raw_predictions/gmmap.npz',a.cache/'manifest.json',features,
        Path(__file__).resolve(),root/'src/gmmapro/outdoor/coverage_field_readout.py']
    atomic_json(a.output/'resolved_config.json',dict(condition='parent_prior_semantic_readout_v1',
        backoff_active_unknown=a.backoff_active_unknown,field=source['resolved_field'],
        identity='paired R unchanged',visual_encoder='unchanged O object/region bank',
        prior='mass-weighted normalized raw mode rows, including their original pseudocounts'))
    atomic_json(a.output/'manifest.json',dict(status='complete',accuracy_evaluated=False,online_verified=False,
        frames=source['frames'],decode_seconds=time.perf_counter()-tick,statistics=counters,
        same_surface_and_R_identity=True,prediction_sha256=digest(raw/'gmmap.npz'),
        sources={str(p):digest(p) for p in source_files},
        limitation='readout-only development control; occupied-parent prior extrapolates beyond retained local coreset; no automatic transfer'))
    print(json.dumps(counters,indent=2))


if __name__=='__main__':main()
