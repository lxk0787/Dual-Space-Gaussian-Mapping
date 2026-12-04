#!/usr/bin/env python3
"""Exact used-entity pruning parity against frozen d58acba, real full KITTI input."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import time
import types
import numpy as np
from gmmapro.outdoor.view_split_language import consensus_veto
from gmmapro.outdoor.field_replay import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=Path('/runs/hierarchical-observed-support-v3-20261009/kitti360-consensus')
    v2=Path('/runs/hierarchical-observed-support-v2-20261009/kitti360-both')
    with np.load(root/'view_split_query.npz') as z:ids,features=z['entity_ids'],z['features']
    with np.load(v2/'local_readout.npz') as z:local=z['entity']
    with np.load(v2/'candidate.npz') as z:proposed=z['labels']
    with np.load('/runs/unified-u1c-development-20261008/kitti360-0000/candidate.npz') as z:base=z['labels']
    with np.load('/runs/outdoor-field-v1-full-20260929/attempts/capture-kitti360-0000/a1/replay/query_features.npz') as z:text,labels=z['features'],z['label_ids']
    code=subprocess.check_output(['git','show','d58acba:src/gmmapro/outdoor/view_split_language.py'],text=True)
    module=types.ModuleType('gmmapro.outdoor._frozen_views');module.__package__='gmmapro.outdoor';sys.modules[module.__name__]=module
    exec(compile(code,'git:d58acba/view_split_language.py','exec'),module.__dict__)
    functions={'original':module.consensus_veto,'used_entities':consensus_veto};timing={k:[] for k in functions}
    for repeat in range(5):
        outputs={}
        for name in (list(functions) if repeat%2==0 else list(functions)[::-1]):
            tick=time.perf_counter();outputs[name]=functions[name](local,base,proposed,ids,features,text,labels)
            timing[name].append(time.perf_counter()-tick)
        np.testing.assert_array_equal(outputs['original'][0],outputs['used_entities'][0])
        assert outputs['original'][1]==outputs['used_entities'][1]
        with np.load(root/'candidate.npz') as z:np.testing.assert_array_equal(outputs['used_entities'][0],z['labels'])
    atomic_json(a.output,dict(points=len(local),bank_entities=len(ids),queried_entities=int(np.isin(ids,np.unique(local[base!=proposed])).sum()),
        all_labels_and_audit_exact=True,reference_commit='d58acba',reference_source_sha256=hashlib.sha256(code.encode()).hexdigest(),
        current_source_sha256=digest('src/gmmapro/outdoor/view_split_language.py'),
        timings={name:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),samples=v) for name,v in timing.items()},
        scope='cached semantic veto query only; no claim about overall mapper latency'))


if __name__=='__main__':main()
