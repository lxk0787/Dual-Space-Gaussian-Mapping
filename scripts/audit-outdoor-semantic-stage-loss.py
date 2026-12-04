#!/usr/bin/env python3
"""Evaluation-only attribution: saved per-frame labels versus final GMM map."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.evaluation.outdoor_common import CommonSurfaceEvaluator
from gmmapro.evaluation.outdoor_queries import _pixels
from gmmapro.evaluation.semantic_kitti import _confusion, remap_official, semantic_metrics_from_confusion, OFFICIAL_CLASS_NAMES
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.outdoor.findanything_gt_input import record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--queries',type=Path,required=True)
    p.add_argument('--reference-common',type=Path,required=True)
    p.add_argument('--reference-key',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    manifest=json.loads((a.run/'manifest.json').read_text())
    assert manifest['selected_frames']==list(range(100))
    data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,end=100,max_depth_m=80.))
    with np.load(a.run/'raw_predictions/gmmap.npz',allow_pickle=False) as surface:
        engine=CommonSurfaceEvaluator(surface['xyz'],surface['labels'],surface['instance_ids'])
    cms={name:np.zeros((20,20),np.int64) for name in ('frontend','final_map')}
    per_class={c:dict(gt_points=0,both_correct=0,frontend_correct_map_wrong=0,
        frontend_wrong_map_correct=0,both_wrong=0,frontend_unknown=0,map_unknown=0) for c in range(1,20)}
    rows=[];sources=[]
    for frame in range(100):
        query_path=a.queries/f'{frame:06d}.npz'
        with np.load(query_path,allow_pickle=False) as q:
            gt=remap_official(q['gt_semantic_raw'])
            valid=q['observed_mask']&q['static_mask']&(q['ranges_m']<=80)&(gt>0)
            prediction,_,_=engine.projector.project(q['query_xyz'],max_distance_m=.5)
        pixels,inside=_pixels(data.scan_camera_points(data.read_scan(frame)),data.intrinsics,data.image_size)
        assert np.all(inside[valid])
        cache=a.run/'frozen_predictions'/f'{frame:06d}.npz'
        with np.load(cache,allow_pickle=False) as pred:
            frontend=remap_official(pred['labels'].reshape(-1)[pixels[valid]])
        gt=gt[valid]; mapped=remap_official(prediction[valid])
        sources.append(dict(query=record(query_path),frontend=record(cache)))
        frame_row=dict(frame_id=frame,points=len(gt))
        for name,labels in [('frontend',frontend),('final_map',mapped)]:
            cm=_confusion(labels,gt,tuple(range(1,20)));cms[name]+=cm
            frame_row[name]=semantic_metrics_from_confusion(cm,class_count=19)
        rows.append(frame_row)
        for c in range(1,20):
            selected=gt==c; f=frontend[selected];m=mapped[selected]
            values=dict(gt_points=selected.sum(),both_correct=((f==c)&(m==c)).sum(),
                frontend_correct_map_wrong=((f==c)&(m!=c)).sum(),
                frontend_wrong_map_correct=((f!=c)&(m==c)).sum(),
                both_wrong=((f!=c)&(m!=c)).sum(),frontend_unknown=(f==0).sum(),map_unknown=(m==0).sum())
            for key,value in values.items():per_class[c][key]+=int(value)
    expected=json.loads(a.reference_common.read_text())[a.reference_key]['all']['semantic']['confusion']
    assert np.array_equal(cms['final_map'],expected), 'stage audit must reproduce frozen map confusion exactly'
    aggregates={}
    for name,cm in cms.items():
        value=semantic_metrics_from_confusion(cm,class_count=19)
        value['miou_fixed_taxonomy']=float(np.mean(value['class_iou']))
        value['miou_gt_present_diagnostic']=value.pop('miou')
        aggregates[name]=value
    output=dict(schema='outdoor-stage-loss-v1',scope='seq08 0..99, frozen native19 visible/static80m; evaluation-only stage attribution, NOT a causal-vs-retrospective method leaderboard',
        aggregate=aggregates,per_class={OFFICIAL_CLASS_NAMES[c]:v for c,v in per_class.items()},scene_wise=rows,
        source_run=record(a.run/'manifest.json'),sources=sources,generator=record(__file__),
        frozen_final_confusion_exact=True,network_or_mapping_rerun=False,gt_used_in_inference=False)
    a.output.mkdir(parents=True)
    (a.output/'stage_loss.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    x=np.arange(19);fig,ax=plt.subplots(figsize=(13,5))
    for i,name in enumerate(('frontend','final_map')):
        ax.bar(x+(i-.5)*.38,aggregates[name]['class_iou'],.38,label=name)
    ax.set_xticks(x,OFFICIAL_CLASS_NAMES[1:],rotation=45,ha='right');ax.set_ylim(0,1)
    ax.set_ylabel('IoU on exactly the same sensor query points');ax.legend();ax.set_title('Per-frame frontend vs final map: diagnostic only')
    fig.tight_layout();fig.savefig(a.output/'semantic_stage_loss.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(aggregate={n:{k:v[k] for k in ('miou_fixed_taxonomy','frequency_weighted_iou','mean_accuracy')} for n,v in aggregates.items()},per_class=output['per_class']),indent=2))


if __name__=='__main__':main()
