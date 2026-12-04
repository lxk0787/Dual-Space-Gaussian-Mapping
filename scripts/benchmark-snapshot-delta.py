#!/usr/bin/env python3
"""Exact causal-snapshot update microbenchmark on two actual frozen maps."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from gmmapro.outdoor.field_support import GeometrySnapshot
from gmmapro.outdoor.snapshot_delta import apply_snapshot_delta
from gmmapro.outdoor.field_replay import atomic_json,digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();results=[]
    root=Path('/runs/outdoor-field-v1-full-20260929')
    for scene in ('kitti360-0000','semantickitti-0008'):
        source=Path(json.loads((root/'tasks'/f'replay-R-{scene}.json').read_text())['output'])/'field_map/field_geometry.npz'
        with np.load(source,allow_pickle=False) as z:
            snapshot=GeometrySnapshot(0,z['ids'],z['means'],z['covariance'])
        removed=snapshot.ids[::503]
        ids=snapshot.ids[1::397];means=snapshot.means[1::397]+.01;cov=snapshot.covariances[1::397]
        rows={int(i):dict(component_id=int(i),mean=m,covariance=c,is_free=False)
              for i,m,c in zip(snapshot.ids,snapshot.means,snapshot.covariances)}
        for i in removed:rows.pop(int(i),None)
        for i,m,c in zip(ids,means,cov):rows[int(i)]=dict(component_id=int(i),mean=m,covariance=c,is_free=False)
        timings={'dictionary':[],'arrays':[]}
        for repeat in range(6):
            start=time.perf_counter();a=GeometrySnapshot.from_records(rows.values(),1);ta=time.perf_counter()-start
            start=time.perf_counter();b=apply_snapshot_delta(snapshot,1,removed,ids,means,cov);tb=time.perf_counter()-start
            if a.digest()!=b.digest():raise ValueError('nonexact snapshot update')
            if repeat:timings['dictionary'].append(ta);timings['arrays'].append(tb)
        results.append(dict(scene=scene,occupied=len(snapshot.ids),changed=len(ids),removed=len(removed),
            source=str(source),source_sha256=digest(source),exact=True,
            timing={k:dict(mean_s=float(np.mean(v)),p95_s=float(np.quantile(v,.95))) for k,v in timings.items()},
            scope='snapshot materialization only; reference excludes dictionary mutation cost'))
    atomic_json(args.output,dict(rows=results,schema='snapshot_delta_benchmark_v1'))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
