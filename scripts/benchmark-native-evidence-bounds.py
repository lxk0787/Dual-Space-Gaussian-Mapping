#!/usr/bin/env python3
"""Deterministic staged-bound microbenchmark; not full-scene timing."""
import json
import time
from pathlib import Path
import numpy as np
from gmmapro.navigation.native_evidence import NativeEvidenceField


def main():
    rows=[];rng=np.random.RandomState(32)
    for i in range(200):
        rows.append(dict(component_id=i,is_free=True,mean=rng.normal(0,.5,3),
            covariance=np.diag([4.,2.,1.]),mixture_weight=100.,bounds_min=[-10]*3,bounds_max=[10]*3))
    points=rng.normal(0,.1,(1000,3));results=[]
    for tight in (False,True):
        field=NativeEvidenceField(rows,revision='synthetic-32',tight_bounds=tight)
        tick=time.perf_counter();out=[field.bound_ball(p,.1) for p in points];elapsed=time.perf_counter()-tick
        results.append(dict(tight_bounds=tight,queries=len(points),elapsed_s=elapsed,
            accepted=sum(x.accepted for x in out),mean_query_ms=1000*elapsed/len(points)))
    assert results[0]['accepted']==results[1]['accepted']==len(points)
    packet=dict(scope='synthetic 200-component cheap-accept regression, not full-map performance',seed=32,rows=results)
    Path('/runs/native-evidence-staging-benchmark-20261014.json').write_text(json.dumps(packet,indent=2)+'\n')
    print(json.dumps(packet))


if __name__=='__main__':main()
