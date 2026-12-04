#!/usr/bin/env python3
"""Paired CPU reduction microbenchmark, not sensor-to-map FPS."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from gmmapro.outdoor.entity_reduction import entity_component_sums


def reference(e, c, w):
    output=[]
    for eid in sorted(np.unique(e)):
        keep=(e==eid)&(c>0)
        if not np.any(keep):continue
        ids,inverse=np.unique(c[keep],return_inverse=True)
        sums=np.zeros(len(ids),np.float64)
        np.add.at(sums,inverse,w[keep]);output.append((int(eid),ids,sums))
    return tuple(output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    rows=[]
    for nentities in (48,100,500):
        rng=np.random.RandomState(42)
        # Region-like raster order plus mixed Gaussian supports.
        entities=np.repeat(np.arange(1,nentities+1),int(np.ceil(300000/nentities)))[:300000]
        components=rng.randint(0,1200,len(entities)).astype(np.uint64)
        weights=rng.uniform(0,1,len(entities))
        expected=reference(entities,components,weights)
        actual=entity_component_sums(entities,components,weights)
        assert len(actual)==len(expected)
        for x,y in zip(actual,expected):
            assert x[0]==y[0]
            for xx,yy in zip(x[1:],y[1:]):np.testing.assert_array_equal(xx,yy)
        timing={'reference':[],'single_sort':[]}
        for trial in range(6):
            methods=[('reference',reference),('single_sort',entity_component_sums)]
            if trial%2:methods.reverse()
            for name,fn in methods:
                start=time.perf_counter();fn(entities,components,weights)
                timing[name].append(time.perf_counter()-start)
        rows.append(dict(points=len(entities),entities=nentities,components=1200,bitwise_equal=True,
            timing_s=timing,median_s={k:float(np.median(v)) for k,v in timing.items()}))
    source=Path(__file__).parents[1]/'src/gmmapro/outdoor/entity_reduction.py'
    result=dict(schema='outdoor_entity_reduction_microbenchmark_v1',rows=rows,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        qualification='CPU likelihood reduction only, excluding assignment/geometry/frontend; not full FPS')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
