#!/usr/bin/env python3
"""Verify unchanged complete indoor readout and prepare exact lineage receipt archive."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from plyfile import PlyData
from gmmapro.core.observed_surface import ObservedSupportConfig,FiniteSurfaceQuery
from gmmapro.outdoor.field_replay import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    old=Path('/runs/hierarchical-observed-support-v2-20261009/office0-both')
    resolved=json.loads((old/'resolved_config.json').read_text());manifest=json.loads((old/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('incomplete indoor source')
    cfg=replace(ObservedSupportConfig(**resolved['support']),receipt_storage='packed_keys')
    with np.load(old/'finite_support.npz') as z:q=FiniteSurfaceQuery(z['entities'],z['means'],z['covariances'],cfg,views=z['views'])
    v=PlyData.read(old/'candidate.ply')['vertex'];xyz=np.column_stack([v[k] for k in ('x','y','z')])
    result=q.decode(xyz)
    with np.load(old/'local_readout.npz') as z:
        for name,actual in zip(('entity','score','margin'),result):np.testing.assert_array_equal(actual,z[name])
    state=Path('/runs/indoor-v25-responsibility-decoder-full200-dev/gmmap_ovi_instance_gmm/office0/seed-0/serialized_map/lineage_gmm_observation_state.npz')
    with np.load(state,allow_pickle=False) as z:
        keys=z['lineage_gmm_model_cell_keys'];weights=z['lineage_gmm_model_cell_counts'].astype(float)
        sums=z['lineage_gmm_model_cell_sums'];outer=z['lineage_gmm_model_cell_outer_sums'];views=z['lineage_gmm_model_cell_view_counts']
    # Exact six-to-nine expansion of the INDOOR source format; no refitting,
    # covariance symmetrization or reinterpretation as equal-frame weights.
    if not np.isfinite(weights).all() or len(np.unique(keys,axis=0))!=len(keys):raise ValueError('invalid lineage archive')
    outer9=outer[:,[0,1,2,1,3,4,2,4,5]]
    order=np.lexsort(tuple(keys[:,i] for i in range(3,-1,-1)))
    np.savez_compressed(a.output/'receipts.npz',schema=np.array(1),keys=keys[order],
        values=np.column_stack((weights,sums,outer9))[order],views=views[order])
    full=json.loads((old/'scene_metrics.json').read_text())
    sources=[old/'candidate.ply',old/'finite_support.npz',old/'local_readout.npz',old/'scene_metrics.json',old/'manifest.json',state]
    atomic_json(a.output/'result.json',dict(scene='office0',status='complete',points=len(xyz),all_local_arrays_exact=True,
        metrics=full['metrics'],score_reused=True,evaluation_source=str(old),receipt_count=len(keys),
        semantic_policy='existing frozen object semantics; no new residual-stream indoor adapter',
        scope='complete frozen 200-frame model readout parity, not a new 200-frame run',
        source_sha256={str(p):digest(p) for p in sources},receipt_source_format='indoor lineage raw multiplicity moments',
        code_sha256=digest('src/gmmapro/core/observed_surface.py')))


if __name__=='__main__':main()
