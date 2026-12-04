#!/usr/bin/env python3
"""Read-only full-scan fragmentation audit; no mapping or threshold selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from gmmapro.evaluation.semantic_kitti import remap_official
from gmmapro.outdoor.findanything_gt_input import record


def count_errors(gt_class,gt_id,pred_class,pred_id):
    valid=gt_class>0
    g=np.where(valid&(gt_class<=8)&(gt_id>0),gt_id.astype(np.int64)*32+gt_class,0)
    p=np.where(valid&(pred_class>0)&(pred_class<=8)&(pred_id>0),pred_id,0)
    gv,gc=np.unique(g[g>0],return_counts=True);pv,pc=np.unique(p[p>0],return_counts=True)
    gv=gv[gc>=50];pv=pv[pc>=50]
    gt_fragmented=0;pred_merged=0
    for value in gv:
        mask=g==value;v,c=np.unique(p[mask],return_counts=True)
        gt_fragmented+=int(np.sum((v>0)&(c>=.1*mask.sum()))>=2)
    for value in pv:
        mask=p==value;v,c=np.unique(g[mask],return_counts=True)
        pred_merged+=int(np.sum((v>0)&(c>=.1*mask.sum()))>=2)
    return dict(gt_instances=len(gv),predicted_instances=len(pv),fragmented_gt=gt_fragmented,merged_pred=pred_merged,
                fragment_fraction=gt_fragmented/max(len(gv),1),merge_fraction=pred_merged/max(len(pv),1),
                gt_thing_points=int(np.sum(g>0)),unlabeled_thing_points=int(np.sum((g>0)&(p==0))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',action='append',default=[],help='NAME=completed evaluation directory; repeat to override historical defaults')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sources={
        'U7':Path('/runs/outdoor-common-environments-v1/full-U7-semantickitti/evaluation'),
        'U10':Path('/runs/outdoor-deadline-20260919/full-U10-semantickitti/evaluation'),
        'U11':Path('/runs/outdoor-identity-partition-20260920/U11-semantickitti/evaluation')}
    if a.source:
        sources={}
        for item in a.source:
            name,separator,path=item.partition('=')
            if not separator or not name or not path or name in sources:
                p.error('each --source must have a unique NAME=directory')
            sources[name]=Path(path)
    gtroot=Path('/data/datasets/semantic_kitti/dataset/sequences/08/labels')
    if not gtroot.is_dir():
        gtroot=Path('/data/datasets/semantic_kitti/sequences/08/labels')
    gt=sorted(gtroot.glob('*.label'))
    if len(gt)!=4071:raise ValueError('require full 4071 GT scans')
    for source in sources.values():
        if not (source/'metrics.json').exists():raise ValueError('source evaluation incomplete')
        if len(list((source/'predictions/sequences/08/predictions').glob('*.label')))!=4071:raise ValueError('prediction frames missing')
    rows={k:[] for k in sources}
    for path in gt:
        packed=np.fromfile(path,np.uint32);gc=remap_official(packed&65535);gi=packed>>16
        for name,source in sources.items():
            pred=np.fromfile(source/'predictions/sequences/08/predictions'/path.name,np.uint32)
            if pred.shape!=packed.shape:raise ValueError('GT/prediction shape mismatch')
            rows[name].append(dict(frame_id=int(path.stem),**count_errors(gc,gi,remap_official(pred&65535),pred>>16)))
    aggregate={}
    for name,values in rows.items():
        aggregate[name]={k:float(np.mean([r[k] for r in values])) for k in ('fragment_fraction','merge_fraction','gt_instances','predicted_instances')}
        aggregate[name]['unlabeled_thing_fraction']=sum(r['unlabeled_thing_points'] for r in values)/max(sum(r['gt_thing_points'] for r in values),1)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(aggregate=aggregate,rows=rows,source=[record(p/'metrics.json') for p in sources.values()],
        protocol='Full 4071 official-valid scans, class-agnostic things1..8, region>=50 points. Fragment: GT with >=2 positive IDs each >=10% GT size. Merge: pred with >=2 GT objects each >=10% pred size. Scan macro, not official AP nor historical indoor error definition.',
        gt_used_only_for_audit=True,code=record(Path(__file__))),indent=2)+'\n')
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
