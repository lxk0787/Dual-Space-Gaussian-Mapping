#!/usr/bin/env python3
"""Paired cell-first versus legacy gated query; algorithm differences explicit."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
from gmmapro.core.observed_surface import ObservedSupportConfig,FiniteSurfaceQuery
from gmmapro.outdoor.field_replay import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    previous=Path('/runs/hierarchical-observed-support-dev-20261009');scenes={}
    for scene,domain,folder in [('office0','indoor','office0-a1'),('kitti360-0000','outdoor','kitti360-0000-a3')]:
        root=previous/folder;cfg=ObservedSupportConfig(**json.loads((root/'resolved_config.json').read_text())[domain])
        cfg=replace(cfg,cell_m=.04 if domain=='indoor' else .5,require_observed_cell=True)
        with np.load(root/'finite_support.npz') as z:parts={k:z[k] for k in z.files}
        models={name:FiniteSurfaceQuery(parts['entities'],parts['means'],parts['covariances'],replace(cfg,candidate_policy=policy))
            for name,policy in [('legacy','radius_knn'),('cell_first','observed_cell_knn')]}
        if domain=='indoor':
            from plyfile import PlyData
            v=PlyData.read(root/'candidate.ply')['vertex'];xyz=np.column_stack([v[k] for k in ('x','y','z')])
        else:
            with np.load(root/'candidate.npz') as z:xyz=z['xyz']
        xyz=xyz[np.linspace(0,len(xyz)-1,300000,dtype=int)]
        times={name:[] for name in models};outputs={}
        for repeat in range(5):
            for name in (list(models) if repeat%2==0 else list(models)[::-1]):
                tick=time.perf_counter();result=models[name].decode(xyz);times[name].append(time.perf_counter()-tick)
                if name in outputs:
                    for before,after in zip(outputs[name],result):np.testing.assert_array_equal(before,after)
                outputs[name]=result
        scenes[scene]=dict(points=len(xyz),repeats=5,within_method_deterministic=True,
            local_label_differences=int(np.count_nonzero(outputs['legacy'][0]!=outputs['cell_first'][0])),
            timings={name:dict(mean=float(np.mean(t)),p50=float(np.median(t)),p95=float(np.quantile(t,.95)),samples=t) for name,t in times.items()})
    atomic_json(a.output,dict(scenes=scenes,scope='CPU local support query only; policies differ, not lossless kernel equivalence',
        source_sha256=digest('src/gmmapro/core/observed_surface.py')))


if __name__=='__main__':main()
