#!/usr/bin/env python3
"""Deterministic support/gradient benchmark; all wall time includes Python I/O.

This is not sensor-to-map FPS. Default 10 warmups/100 measured iterations.
Exact exhaustive checks use a bounded point subset, not approximate neighbors.
"""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from gmmapro.outdoor.field_support import GeometrySnapshot,EllipsoidSupportIndex
from gmmapro.outdoor.field_replay import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-build',type=Path,default=Path('third_party/GMMap/build-cpu'))
    p.add_argument('--points',type=int,default=300000)
    p.add_argument('--components',default='500,1100,10000')
    p.add_argument('--warmup',type=int,default=10);p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();sys.path.insert(0,str(a.native_build.resolve()/'python'))
    if a.output.exists():raise FileExistsError(a.output)
    result=dict(scope='CPU exact support + gradient + hard decode only, not total field or frontend',warmup=a.warmup,iterations=a.iterations,seed=0,cases=[],failures=[])
    for n in map(int,a.components.split(',')):
        rng=np.random.RandomState(0);means=rng.uniform([-50,-50,-1],[50,50,1],(n,3))
        axis=rng.uniform(.04,.4,(n,3));axis[:,0]*=5
        cov=np.zeros((n,3,3));cov[:,range(3),range(3)]=axis**2
        snap=GeometrySnapshot(0,np.arange(1,n+1),means,cov)
        points=rng.uniform([-50,-50,-1],[50,50,1],(a.points,3))
        begin=time.perf_counter();index=EllipsoidSupportIndex(snap,engine='native',threads=a.threads)
        build=time.perf_counter()-begin
        sample=points[:100]
        exact=index.query(sample,exhaustive=True);fast=index.query(sample)
        np.testing.assert_array_equal(exact.indptr,fast.indptr);np.testing.assert_array_equal(exact.columns,fast.columns)
        np.testing.assert_allclose(exact.likelihood,fast.likelihood,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(exact.gradient,fast.gradient,atol=1e-10,rtol=1e-10)
        times=[]
        for i in range(a.warmup+a.iterations):
            begin=time.perf_counter();value=index.query(points);value.hard(snap)
            dt=time.perf_counter()-begin
            if i>=a.warmup:times.append(dt)
        row=dict(components=n,points=a.points,build_s=build,mean_s=float(np.mean(times)),p50_s=float(np.median(times)),p95_s=float(np.percentile(times,95)),pairs=len(value.columns),
            csr_bytes=sum(x.nbytes for x in (value.indptr,value.columns,value.likelihood,value.gradient)),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            cpu_target_pass=bool(np.mean(times)<.5),exhaustive_parity=True,times_s=times)
        result['cases'].append(row);atomic_json(a.output,result)
        print(json.dumps({k:v for k,v in row.items() if k!='times_s'}),flush=True)
    # Adversarial coincident support must fail explicitly at a declared budget.
    overlap=GeometrySnapshot(0,np.arange(1,501),np.zeros((500,3)),np.tile(np.eye(3),(500,1,1)))
    try:EllipsoidSupportIndex(overlap,engine='native',maximum_pairs=10000).query(np.zeros((300,3)))
    except RuntimeError as e:result['adversarial_overflow']=dict(status='bounded_explicit_failure',message=str(e))
    else:raise AssertionError('missing adversarial memory guard')
    result['status']='complete';atomic_json(a.output,result)


if __name__=='__main__':main()
