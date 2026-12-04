#!/usr/bin/env python3
"""GT diagnostic AFTER frozen export; never imported by the method."""
import argparse
import json
from pathlib import Path
import numpy as np
from gmmapro.evaluation.outdoor_full import taxonomy
from gmmapro.outdoor.field_replay import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    query=Path('/runs/outdoor-baselines-full-v4-20260922/queries/kitti360-0000')
    manifest=json.loads((query/'manifest.json').read_text());tax,_,mapper=taxonomy('kitti360')
    roots=[Path('/runs/unified-u1c-development-20261008/kitti360-0000'),
        Path('/runs/hierarchical-observed-support-v2-20261009/kitti360-both'),
        Path('/runs/hierarchical-observed-support-v3-20261009/kitti360-consensus')]
    names=('valid','v2_help','v2_harm','v3_help','v3_harm','reverted_v2_help','reverted_v2_harm','different_after_knn')
    counts={c:{k:0 for k in names} for c in tax};total={k:0 for k in names}
    for frame,packet in zip(manifest['frames'],manifest['packets']):
        with np.load(packet['path']) as z:
            gt=mapper(z['gt_semantic_raw']);valid=z['static_mask']&z['observed_mask']&(z['ranges_m']<=80)&np.isin(gt,list(tax))
        predictions=[]
        for root in roots:
            with np.load(root/f'evaluation/predictions/native/{frame:06d}-0.5m.npz') as z:predictions.append(z['semantic'])
        base,v2,v3=predictions
        if any(v.shape!=gt.shape for v in predictions):raise ValueError('query point alignment')
        masks=dict(valid=valid,v2_help=valid&(base!=gt)&(v2==gt),v2_harm=valid&(base==gt)&(v2!=gt),
            v3_help=valid&(base!=gt)&(v3==gt),v3_harm=valid&(base==gt)&(v3!=gt),
            reverted_v2_help=valid&(base!=gt)&(v2==gt)&(v3==base),
            reverted_v2_harm=valid&(base==gt)&(v2!=gt)&(v3==base),
            different_after_knn=valid&(v3!=v2)&(v3!=base))
        for name,mask in masks.items():
            total[name]+=int(mask.sum());unique,n=np.unique(gt[mask],return_counts=True)
            for c,count in zip(unique,n):counts[int(c)][name]+=int(count)
    atomic_json(a.output,dict(frames=len(manifest['frames']),counts=total,
        per_class={tax[k]:v for k,v in counts.items()},query_manifest_sha256=digest(query/'manifest.json'),
        scope='valid static observed 0-80m query samples, repeated across frames; diagnostic counts not headline metric',
        gt_used_by_method=False,method_config_changed_after_diagnostic=False))


if __name__=='__main__':main()
