#!/usr/bin/env python3
"""Reuse a score only after equality of every exported prediction array."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);a=p.parse_args()
    original=Path('/runs/unified-u1c-development-20261008/kitti360-0000/candidate.npz')
    evaluated=Path('/runs/hierarchical-observed-support-dev-20261009/kitti360-identity-only')
    new=a.runs/'kitti360-both/candidate.npz'
    with np.load(original) as base,np.load(evaluated/'candidate.npz') as old,np.load(new) as current:
        values={k:(current[k] if k=='instance_ids' else base[k]) for k in base.files}
        if set(values)!=set(old.files):raise ValueError('prediction schema changed')
        for name,value in values.items():np.testing.assert_array_equal(value,old[name])
    spec=importlib.util.spec_from_file_location('report_helper',ROOT/'scripts/report-unified-query-development.py')
    report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    import json
    manifest=json.loads((evaluated/'evaluation/manifest.json').read_text())
    reference_manifest=json.loads((a.runs/'kitti360-both/evaluation/manifest.json').read_text())
    if manifest['signature']['queries']!=reference_manifest['signature']['queries']:raise ValueError('query protocol changed')
    for key in ('aggregate','ap','ap_availability'):
        if digest(manifest[key]['path'])!=manifest[key]['sha256']:raise ValueError('changed evaluator artifact')
    metrics,_,_=report.extract(evaluated/'evaluation')
    atomic_json(a.runs/'identity_reuse.json',dict(status='complete',all_prediction_arrays_exact=True,
        new_score_run=False,evaluation_source=str(evaluated/'evaluation'),metrics=metrics,
        source_sha256={str(p):digest(p) for p in (original,evaluated/'candidate.npz',new,evaluated/'evaluation/manifest.json')},
        condition='v2 cell-first instances with frozen semantics; equivalent to previously evaluated identity-only condition'))


if __name__=='__main__':main()
