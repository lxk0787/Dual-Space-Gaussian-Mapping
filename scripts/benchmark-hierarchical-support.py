#!/usr/bin/env python3
"""Paired real 300k-point local query benchmark, not end-to-end mapping FPS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types
import numpy as np
from gmmapro.core.observed_surface import FiniteSurfaceQuery,ObservedSupportConfig
from gmmapro.outdoor.field_replay import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();code=subprocess.check_output(['git','show','91dac65:src/gmmapro/core/observed_surface.py'],text=True)
    old=types.ModuleType('gmmapro.core._frozen_observed');old.__package__='gmmapro.core';sys.modules[old.__name__]=old
    exec(compile(code,'git:91dac65/observed_surface.py','exec'),old.__dict__)
    results={}
    for scene,folder,domain in [('office0','office0-a1','indoor'),('kitti360-0000','kitti360-0000-a3','outdoor')]:
        root=a.runs/folder;cfg=json.loads((root/'resolved_config.json').read_text())[domain]
        with np.load(root/'finite_support.npz',allow_pickle=False) as z:parts={k:z[k] for k in z.files}
        if domain=='indoor':
            from plyfile import PlyData
            v=PlyData.read(root/'candidate.ply')['vertex'];xyz=np.column_stack([v[k] for k in ('x','y','z')])
        else:
            with np.load(root/'candidate.npz',allow_pickle=False) as z:xyz=z['xyz']
        xyz=xyz[np.linspace(0,len(xyz)-1,300000,dtype=int)]
        reference=old.FiniteSurfaceQuery(parts['entities'],parts['means'],parts['covariances'],old.ObservedSupportConfig(**cfg))
        current=FiniteSurfaceQuery(parts['entities'],parts['means'],parts['covariances'],ObservedSupportConfig(**cfg))
        timing={'reference':[],'segmented':[]}
        for i in range(5):
            outputs={}
            for name,query in ([('reference',reference),('segmented',current)] if i%2==0 else [('segmented',current),('reference',reference)]):
                tick=time.perf_counter();outputs[name]=query.decode(xyz);timing[name].append(time.perf_counter()-tick)
            for before,after in zip(outputs['reference'],outputs['segmented']):np.testing.assert_array_equal(before,after)
        results[scene]=dict(points=len(xyz),repeats=5,exact_labels_scores_margins=True,
            timings={k:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),samples=v) for k,v in timing.items()})
    atomic_json(a.output,dict(scope='one CPU worker, real observed local query only; no models, native integration or I/O',
        reference_commit='91dac65',reference_source_sha256=hashlib.sha256(code.encode()).hexdigest(),
        current_source_sha256=digest('src/gmmapro/core/observed_surface.py'),scenes=results))
    print(results,flush=True)


if __name__=='__main__':main()
