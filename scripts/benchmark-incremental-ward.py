#!/usr/bin/env python3
"""Frozen exact Ward ranking speed/equality audit; no dataset metric tuning."""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
from gmmapro.real_capture.io import atomic_json
from gmmapro.representation.incremental_instance_gmm import IncrementalObjectMixture,WeightedSurfaceCell


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[]
    rng=np.random.default_rng(0)
    for n in [256,512,1100]:
        m=IncrementalObjectMixture(minimum_cells=2)
        for i in range(n):
            c=m._new_component();key=(i,);c.add(key,WeightedSurfaceCell(rng.normal(size=3)*20,np.eye(3)*.001,float(rng.uniform(.1,100))))
            m._membership[key]=c.component_id;m._components.append(c)
        tick=time.perf_counter();slow=[]
        for i,left in enumerate(m._components):
            for right in m._components[i+1:]:
                d=float(np.sum((left.mean-right.mean)**2));w=(left.mass*right.mass/max(left.mass+right.mass,1e-12))*d
                slow.append((w,min(left.component_id,right.component_id),max(left.component_id,right.component_id)))
        slow.sort();legacy=time.perf_counter()-tick
        tick=time.perf_counter();fast=m._ordered_ward_pairs();accelerated=time.perf_counter()-tick
        if fast!=slow:raise AssertionError('Ward candidate sequence changed')
        row=dict(components=n,pairs=len(fast),legacy_s=legacy,vectorized_s=accelerated,speedup=legacy/accelerated,all_costs_and_order_identical=True)
        rows.append(row);print(row,flush=True)
    atomic_json(a.output,dict(schema='incremental_ward_exact_performance_v1',python=sys.version,numpy=np.__version__,rows=rows,
        changes='only candidate arithmetic dispatch; exact original moment merge, topology/shape checks and tie ordering',dataset_accuracy_test=False))


if __name__=='__main__':main()
