#!/usr/bin/env python3
"""Paired exact support-validation benchmark, including the cold cache."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from gmmapro.outdoor.mode_validation_cache import ModeSupportValidationCache


def original(components,parents,modes):
    invalid=[]
    for c in sorted(components,key=lambda c:c['component_id']):
        inverse=np.linalg.inv(c['covariance']+np.eye(3)*1e-6)
        for mid in sorted(parents.get(c['component_id'],())):
            delta=modes[mid].center-c['mean']
            if float(delta@inverse@delta)>9.:invalid.append(mid)
    return invalid


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    rng=np.random.RandomState(17);components=[];parents={};modes={}
    for k in range(2500):
        components.append(dict(component_id=k+1,mean=rng.normal(size=3),covariance=np.eye(3)))
        parents[k+1]=set(range(k*20,(k+1)*20))
        for mid in parents[k+1]:modes[mid]=SimpleNamespace(center=components[-1]['mean']+rng.normal(scale=.05,size=3),revision=0)
    cache=ModeSupportValidationCache();rows=[]
    for trial in range(6):
        for mid in range(trial*1000,(trial+1)*1000):modes[mid].revision+=1
        methods=[('original',lambda:original(components,parents,modes)),
                 ('cached',lambda:cache.invalid_modes(components,parents,modes,floor=1e-6,gate=9.))]
        if trial%2:methods.reverse()
        timing={};results={}
        for name,fn in methods:
            start=time.perf_counter();results[name]=fn();timing[name]=time.perf_counter()-start
        assert results['original']==results['cached'];rows.append(timing)
    result=dict(parents=2500,modes=50000,changed_per_repeat=1000,paired_s=rows,identical=True,
                first_call_included=True,logical_cache_bytes=cache.logical_bytes(),tests=cache.tests,hits=cache.hits,
                limitation='Synthetic local validation only; not full mapping FPS; Python overhead additionally contributes to RSS')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
