#!/usr/bin/env python3
"""GT-free fixed-cache diagnostic: does the mask budget omit large proposals?"""
import argparse
import json
from pathlib import Path
import numpy as np
from gmmapro.outdoor.proposals import load_proposal_frame
from gmmapro.outdoor.findanything_gt_input import record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=12)
    p.add_argument('--budget',type=int,default=48)
    p.add_argument('--dataset',choices=('kitti360','semantickitti','tartanground'),help='Use actual projected depth gate, still without GT')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    paths=sorted(a.cache.glob('*.npz'))
    if not paths or a.samples<=0 or a.budget<=0:raise ValueError('positive budgets and nonempty cache required')
    chosen=np.unique(np.linspace(0,len(paths)-1,min(a.samples,len(paths))).astype(int))
    depths={}
    if a.dataset:
        from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter
        adapter=UnifiedCandidateAdapter(a.dataset,'U7',a.output.parent,-1,0)
        data=adapter.make_dataset(None)
        selected=tuple(int(paths[i].stem) for i in chosen)
        # Local read-only audit sampler, never the evaluation adapter/run state.
        data.selected=selected
        if hasattr(data.data,'_selected'):data.data._selected=selected
        for frame in data:
            if frame.ground_truth_labels is not None:raise ValueError('GT opened during proposal audit')
            depths[int(frame.frame_id)]=frame.depth_m
    rows=[]
    for i in chosen:
        depth=depths.get(int(paths[i].stem))
        masks=load_proposal_frame(paths[i],image_shape=None if depth is None else depth.shape).masks
        areas=masks.sum(axis=(1,2))
        order=sorted(range(len(masks)),key=lambda i:(int(areas[i]),i))
        eligible=order if depth is None else [j for j in order if np.count_nonzero(masks[j]&np.isfinite(depth)&(depth>0))>=3]
        kept=masks[eligible[:a.budget]]
        all_covered=masks.any(axis=0)
        selected=kept.any(axis=0)
        rows.append(dict(frame=int(paths[i].stem),proposals=len(masks),budget=a.budget,
            all_union_pixels=int(all_covered.sum()),selected_union_pixels=int(selected.sum()),
            selected_union_recall=float(selected.sum()/max(all_covered.sum(),1)),
            largest_area=int(areas.max()) if len(areas) else 0,
            largest_kept_area=int(areas[eligible[:a.budget]].max()) if len(eligible) else 0,
            source=record(paths[i])))
    result=dict(gt_used=False,depth_used=bool(a.dataset),selection=f'{len(chosen)} evenly spaced cached frames; area-order budget'+(' after actual valid-depth gate' if a.dataset else ' before valid-depth gate'),
                manifest=record(a.cache/'manifest.json'),rows=rows,
                mean_union_recall=float(np.mean([r['selected_union_recall'] for r in rows])),
                frames_over_budget=sum(r['proposals']>a.budget for r in rows),
                caveat='Image support is not GT instance recall; actual valid-depth filtering may change the selected set. Diagnostic only, no tuning.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','manifest')},indent=2))


if __name__=='__main__':main()
