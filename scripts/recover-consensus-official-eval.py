#!/usr/bin/env python3
"""Evaluate already-frozen complete predictions after diagnostic JSON failure."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/data/external/kitti360Scripts')

def load(name):
    s=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--condition',choices=('control','consensus'),required=True);p.add_argument('--log',type=Path,required=True);a=p.parse_args()
    ref=Path('/runs/kitti360-v22-public9/seq0000/seed-0');base=json.loads((ref/'manifest.json').read_text())
    m=json.loads((a.run/'manifest.json').read_text());n=len(base['selected_frames'])
    if m['selected_frames']!=base['selected_frames']:raise ValueError('selected frame mismatch')
    log=a.log.read_text()
    if log.count('Clusters - Obstacle:')!=n or 'Out of range float values are not JSON compliant' not in log:raise ValueError('unexpected failure or incomplete native integrations')
    if not (a.run/f'sensor_frames/{base["selected_frames"][-1]:06d}.npz').is_file():raise ValueError('missing final sensor snapshot')
    gate=load('run-outdoor-consensus-gate');sources=[]
    for name in ('official_surface.npz',f'{a.condition}.npz',f'{a.condition}_ellipsoids.npz','object_language_bank.npz'):
        path=a.run/name
        with np.load(path) as z:
            for k in z.files:
                arr=z[k]
                if name=='object_language_bank.npz' and k in ('spatial_centroids','spatial_aabb_min','spatial_aabb_max'):
                    present=z['spatial_point_counts']>0
                    if not np.isnan(arr[~present]).all():raise ValueError('invalid absent-spatial sentinel')
                    arr=arr[present]
                if arr.dtype.kind=='f' and not np.isfinite(arr).all():raise ValueError(f'nonfinite saved prediction/state {name}/{k}')
            if name=='object_language_bank.npz':
                if int(z['processed_frames'])!=n or int(z['latest_frame_index'])!=n-1:raise ValueError('incomplete object bank')
            if name.endswith('_ellipsoids.npz'):
                if np.count_nonzero(z['semantic_labels'][z['is_free'].astype(bool)]):raise ValueError('free semantic evidence')
        sources.append(gate.record(path))
    recovery=dict(status='evaluating',original_process_status='failed during final diagnostic JSON export',
        original_manifest=gate.record(a.run/'manifest.json'),failure_log=gate.record(a.log),
        verified_integrated_frames=n,verified_bank_processed_frames=n,final_sensor_frame=base['selected_frames'][-1],
        saved_timing_frames=len(m['frames']),missing_timing_frames=n-len(m['frames']),
        prediction_sources=sources,no_mapping_or_frontend_rerun=True,failures=[])
    out=a.run/'evaluation_recovery.json';gate.write(out,recovery)
    try:
        recovery['official_evaluation']=load('outdoor-consensus-kitti-official').evaluate(a.run,ref)
        recovery['status']='complete'
    except Exception as e:
        recovery.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e))]);raise
    finally:gate.write(out,recovery)

if __name__=='__main__':main()
