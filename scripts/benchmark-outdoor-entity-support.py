#!/usr/bin/env python3
"""CPU-only complete-geometry cache benchmark, not end-to-end mapping FPS."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap, SemanticFrame
from gmmapro.outdoor.findanything_gt_input import record


class FrozenGeometry:
    def __init__(self):
        self.components=[dict(component_id=1+i*40+j,mean=np.array([(j-19.5)*.5,(i-14.5)*.5,10.]),
            covariance=np.diag([.5,.5,.1]),is_free=False) for i in range(30) for j in range(40)]
        self.queries=0
    def query_components(self,lower,upper,occupied):
        assert occupied;self.queries+=1;return self.components


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    h,w=500,600;native=FrozenGeometry();mapper=GaussianSemanticMap(native,GaussianSemanticConfig(entity_evidence_cache_policy='complete_geometry'))
    yy,xx=np.indices((h,w));entities=(1+(xx//60)+10*(yy//50)).astype(np.uint16)
    timings=[]
    for index in range(4):
        frame=SemanticFrame(index,np.zeros((h,w,3),np.uint8),np.full((h,w),10.,np.float32),np.eye(4),
            np.array([[300.,0,300.],[0,300.,250.],[0,0,1.]]))
        started=time.perf_counter();weights,occupied=mapper.component_entity_evidence(frame,entities);first=time.perf_counter()-started
        queries=native.queries;started=time.perf_counter();spatial=mapper.component_entity_spatial_evidence(frame,entities);second=time.perf_counter()-started
        assert native.queries==queries and len(weights)==100 and all(c>0 for c in occupied)
        timings.append(dict(first_assignment_and_entity_weights_s=first,cached_spatial_groups_s=second,total_s=first+second,pairs=len(spatial)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(protocol='CPU synthetic 300000 depth-valid pixels, 1200 occupied Gaussians, 100 entities, k8 support; first repeat warmup; no native integration/model/evaluator included',
        frames=timings,steady_mean_s=float(np.mean([t['total_s'] for t in timings[1:]])),
        transient_cache_array_bytes=sum(x.nbytes for x in mapper._entity_geometry_cache[1]),native_queries=native.queries,
        sources=[record(__file__),record(Path(__file__).resolve().parents[1]/'src/gmmapro/outdoor/semantic_map.py')])
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
