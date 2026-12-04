#!/usr/bin/env python3
"""Verify actual engineering artifacts before admitting expensive full jobs."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from gmmapro.evaluation.field_suite import implementation_files,git
from gmmapro.outdoor.field_replay import atomic_json,digest,ReplayReader


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kitti-online',required=True);p.add_argument('--kitti-replay',required=True)
    p.add_argument('--sk-online',required=True);p.add_argument('--sk-replay',required=True)
    a=p.parse_args();artifacts={};checks=[]
    for dataset,live,play in [('kitti360',a.kitti_online,a.kitti_replay),('semantickitti',a.sk_online,a.sk_replay)]:
        live=a.root/live;play=a.root/play
        x=json.loads((live/'field_observations.json').read_text());y=json.loads((play/'decoded_label_signatures.json').read_text())
        if len(x)!=2 or len(y)!=2 or not all(t['decoded_label_sha256']==u['labels_sha256'] for t,u in zip(x,y)):
            raise ValueError('two-frame online/replay label mismatch: '+dataset)
        with np.load(live/'raw_predictions/gmmap.npz') as u,np.load(play/'raw_predictions/gmmap.npz') as v:
            for k in ('xyz','labels','confidence','instance_ids'):
                if not np.array_equal(u[k],v[k]):raise ValueError('export mismatch: '+k)
        for directory in (live,play):
            for name in ('raw_predictions/gmmap.npz','manifest.json'):
                artifacts[str(directory/name)]=digest(directory/name)
        checks.append(dict(dataset=dataset,frames=2,export_and_decoded_ids_identical=True))
    pytest=a.root/'pytest-full.log';text=pytest.read_text()
    match=re.search(r'(\d+) passed, 1 skipped',text)
    if not match or int(match.group(1))<1170 or 'FAILED ' in text:raise ValueError('full test suite not passed')
    ctest=a.root/'ctest.log'
    if '100% tests passed, 0 tests failed out of 4' not in ctest.read_text():raise ValueError('CPU ctest not passed')
    bench=a.root/'support-microbenchmark.json';b=json.loads(bench.read_text())
    if b.get('status')!='complete' or b['warmup']<10 or b['iterations']<100 or [r['components'] for r in b['cases']]!=[500,1100,10000]:
        raise ValueError('microbenchmark incomplete')
    for f in (pytest,ctest,bench):artifacts[str(f)]=digest(f)
    atomic_json(a.output,dict(status='passed',online_replay_parity_both_datasets=True,checks=checks,
        artifacts=artifacts,implementation_files={str(p):digest(p) for p in implementation_files()},
        integration_commit=git('rev-parse','HEAD'),native_commit=git('-C','third_party/GMMap','rev-parse','HEAD'),
        tests_passed=int(match.group(1)),microbenchmark=b,
        limitation='engineering readiness only; full field GPU 30ms, end-to-end 10Hz, accuracy gains and storage ratios NOT established',
        full_evaluation_scope='two development trajectories first; gate and online parity then nine KITTI-360 + eleven SemanticKITTI public sequences, seeds 0/1/2'))


if __name__=='__main__':main()
