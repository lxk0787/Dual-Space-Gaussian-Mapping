#!/usr/bin/env python3
"""Separate identity and semantic changes on the same frozen KITTI surface."""
import argparse
import json
from pathlib import Path
import traceback
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json,digest
from gmmapro.evaluation.outdoor_candidate import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--factor',required=True,choices=['identity','semantics'])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    reference=Path('/runs/unified-u1c-development-20261008/kitti360-0000/candidate.npz')
    candidate=a.source/'candidate.npz'
    state=dict(status='running',factor=a.factor,source={str(f):digest(f) for f in (reference,candidate)},failures=[])
    try:
        with np.load(reference,allow_pickle=False) as z:base={k:z[k] for k in z.files}
        with np.load(candidate,allow_pickle=False) as z:new={k:z[k] for k in z.files}
        np.testing.assert_array_equal(new['xyz'],base['xyz'])
        result=dict(base)
        for k in (['instance_ids'] if a.factor=='identity' else ['labels','confidence']):result[k]=new[k]
        np.savez_compressed(a.output/'candidate.npz',**result)
        job=json.loads((a.source/'job.json').read_text());job['method']='hierarchy-cell-'+a.factor+'-only'
        atomic_json(a.output/'job.json',job)
        evaluate(a.output/'job.json','/runs/outdoor-baselines-full-v4-20260922/queries/kitti360-0000',
            a.output/'candidate.npz',a.output/'evaluation',native_instances=True,primary_only=True,
            neighbor_cache='/runs/outdoor-field-v1-full-20260929/shared-neighbors')
        state['status']='complete'
    except BaseException as e:
        state.update(status='failed',failures=[dict(error=str(e),traceback=traceback.format_exc())]);raise
    finally:atomic_json(a.output/'manifest.json',state)


if __name__=='__main__':main()
