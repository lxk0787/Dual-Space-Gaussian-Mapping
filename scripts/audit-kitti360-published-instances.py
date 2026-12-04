#!/usr/bin/env python3
"""Read-only GT diagnosis of ALL 44 windows; no mask/category modifications."""
import argparse
import json
from pathlib import Path
import numpy as np
from gmmapro.evaluation.kitti360 import discover_windows,read_window_points
from gmmapro.outdoor.findanything_gt_input import record


def overlap_diagnostics(gt_classes,gt_instances,pred_ids,pred_class_table):
    valid=(gt_classes>0)
    # Only the official evaluated building/car GT, but ANY published prediction
    # ID is allowed in the class-agnostic diagnostic, including wrong classes.
    g=np.where(np.isin(gt_classes,[11,26])&(gt_instances>0),
               gt_instances.astype(np.int64)*256+gt_classes,0)[valid]
    p=np.asarray(pred_ids,np.int64)[valid]
    gu,gi,gc=np.unique(g,return_inverse=True,return_counts=True)
    pu,pi,pc=np.unique(p,return_inverse=True,return_counts=True)
    pairs,counts=np.unique(gi.astype(np.int64)*len(pu)+pi,return_counts=True)
    gindex,pindex=pairs//len(pu),pairs%len(pu)
    positive=(gu[gindex]>0)&(pu[pindex]>0)
    ga,pa,intersection=gindex[positive],pindex[positive],counts[positive]
    score=intersection/(gc[ga]+pc[pa]-intersection)
    best=np.zeros(len(gu));np.maximum.at(best,ga,score)
    aware=np.zeros(len(gu))
    correct=gu[ga]%256==pred_class_table[pu[pa]]
    np.maximum.at(aware,ga[correct],score[correct])
    gt_keep=(gu>0)&(gc>=50)
    pred_keep=(pu>0)&(pc>=50)
    splits=np.bincount(ga[intersection>=.1*gc[ga]],minlength=len(gu))
    merges=np.bincount(pa[intersection>=.1*pc[pa]],minlength=len(pu))
    return dict(gt_instances=int(gt_keep.sum()),predicted_instances=int(pred_keep.sum()),
                best_iou_ignoring_category=float(best[gt_keep].mean()) if gt_keep.any() else None,
                best_iou_matching_category=float(aware[gt_keep].mean()) if gt_keep.any() else None,
                gt_fraction_any_mask_iou50=float(np.mean(best[gt_keep]>=.5)) if gt_keep.any() else None,
                fragment_fraction=float(np.mean(splits[gt_keep]>=2)) if gt_keep.any() else None,
                merge_fraction=float(np.mean(merges[pred_keep]>=2)) if pred_keep.any() else None,
                target_points=int(np.count_nonzero(g)),unlabeled_target_points=int(np.count_nonzero((g>0)&(p==0))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',action='append',required=True,help='NAME=evaluation/official_predictions/instance')
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sources={}
    for item in a.source:
        name,_,path=item.partition('=')
        if not name or not path or name in sources:raise ValueError('unique NAME=path required')
        sources[name]=Path(path)
    windows=[w for w in discover_windows(Path('/data/datasets/kitti360')) if w.kind=='static']
    if len(windows)!=44:raise ValueError('all 44 windows required')
    rows={name:[] for name in sources}
    hashes={name:[] for name in sources}
    for w in windows:
        gt=read_window_points(w.path)
        for name,path in sources.items():
            pred=np.load(path/(w.prediction_stem+'.npy'))
            if len(pred)!=len(gt['xyz']):raise ValueError('GT/prediction shape mismatch')
            text=path/(w.prediction_stem+'.txt')
            table=np.loadtxt(text,ndmin=2) if text.stat().st_size else np.empty((0,2))
            labels=np.r_[0,table[:,0].astype(np.int64)]
            if pred.max(initial=0)>=len(labels):raise ValueError('unresolved published mask ID')
            rows[name].append(dict(window=w.prediction_stem,
                **overlap_diagnostics(gt['semantic'],gt['instance'],pred,labels)))
            hashes[name].append(record(text))
    aggregate={}
    for name,values in rows.items():
        aggregate[name]={key:float(np.mean([r[key] for r in values if r[key] is not None]))
                        for key in ('gt_instances','predicted_instances','best_iou_ignoring_category','best_iou_matching_category',
                                    'gt_fraction_any_mask_iou50','fragment_fraction','merge_fraction')}
        aggregate[name]['unlabeled_target_fraction']=sum(r['unlabeled_target_points'] for r in values)/max(sum(r['target_points'] for r in values),1)
    payload=dict(aggregate=aggregate,rows=rows,sources={n:str(p) for n,p in sources.items()},prediction_tables=hashes,
        code=record(__file__),gt_used_only_for_diagnosis=True,predictions_modified=False,
        protocol='44 static windows, valid semantic>0; target GT building/car, instance>0, region>=50 points. Unweighted point IoU; best-any-published-mask is oracle matching diagnostic NOT official AP or achievable accuracy. Fragment >=2 masks each >=10% GT; merge >=2 targets each >=10% pred. Window macro; not scan or indoor error metric.')
    a.output.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
