#!/usr/bin/env python3
"""Cheap frozen-frame pre-map gate. GT is opened only after all inference."""
import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step',type=int,default=10)
    p.add_argument('--parent-domain',action='store_true')
    p.add_argument('--sliding',action='store_true')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    import torch
    from gmmapro.outdoor.native_local_clip import NativeNACLIPLocalEncoder
    from gmmapro.outdoor.segmentation import HybridLightweightSemanticProvider,LocalClassEvidence
    from gmmapro.outdoor.semantic_map import SemanticPrediction
    from gmmapro.outdoor.proposals import load_proposal_frame
    from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
    from gmmapro.evaluation.outdoor_queries import _pixels
    from gmmapro.evaluation.semantic_kitti import _confusion,remap_official,semantic_metrics_from_confusion
    from gmmapro.outdoor.findanything_gt_input import record
    torch.set_num_threads(4);torch.manual_seed(0)
    names=('car','bicycle','motorcycle','truck','other vehicle','person','bicyclist','motorcyclist','road','parking','sidewalk','other ground','building','fence','vegetation','trunk','terrain','pole','traffic sign')
    ids=np.array((10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81),np.uint16)
    aliases=['tree trunk' if n=='trunk' else n for n in names]
    encoder=NativeNACLIPLocalEncoder(aliases,checkpoint='/checkpoints/CLIP/ViT-B-16.pt')
    encoder.sliding=args.sliding
    structure=SimpleNamespace(reachable_class_names=tuple(n for n in names if n not in ('other vehicle','motorcyclist','parking','other ground','trunk')))
    proposals=SimpleNamespace(target_class_names=names,target_label_ids=ids,minimum_confidence=.1,
        retain_region_class_scores=True,dense_local_completion=True)
    fusion=HybridLightweightSemanticProvider(structure,proposals,proposal_label_ids=(10,11,15,18,20,30,31,32),
        fusion_policy='local_taxonomy_completion_likelihood_ratio',require_complete_taxonomy=True,
        local_support_policy='parent_taxonomy' if args.parent_domain else 'proposal_union',
        local_parent_taxonomy={'trunk':['vegetation'],'parking':['road','sidewalk'],'other ground':['road','sidewalk','terrain']} if args.parent_domain else None)
    dataset=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,end=100,step=args.step,max_depth_m=80.))
    baseline=Path('/runs/postdeadline-20260912-native-fix/v56-fastsam-language/seq08/seed-0/frozen_predictions')
    proposal_root=Path('/runs/deadline-20260912-outdoor-dev/fastsam-s-full/seq08')
    args.output.mkdir(parents=True)
    rows=[]
    for frame in dataset:
        start=time.perf_counter()
        index,confidence,gap=encoder.predict_local_classes(frame.rgb)
        cache=proposal_root/f'{frame.frame_id:06d}.npz'
        masks=load_proposal_frame(cache,image_shape=frame.depth_m.shape)
        areas=masks.masks.reshape(len(masks.masks),-1).sum(1)
        order=sorted(np.flatnonzero(areas>0).tolist(),key=lambda i:(-float(masks.scores[i]),int(areas[i]),i))[:48]
        quality=np.zeros(frame.depth_m.shape,np.float32)
        for i in order:np.maximum(quality,masks.masks[i]*float(masks.scores[i]),out=quality)
        base_file=baseline/f'{frame.frame_id:06d}.npz'
        with np.load(base_file) as b: base=SemanticPrediction(b['labels'],b['confidence'])
        result=fusion._local_completion(base,LocalClassEvidence(index,confidence,gap,quality))
        torch.cuda.synchronize()
        latency=time.perf_counter()-start
        np.savez_compressed(args.output/f'{frame.frame_id:06d}.npz',raw=ids[index],fused=result.labels,base=base.labels,
                            gap=gap,confidence=confidence,quality=quality)
        rows.append(dict(frame_id=frame.frame_id,latency_s=latency,proposal=record(cache),base=record(base_file)))
    # Evaluation starts here, after every RGB prediction has been saved.
    cms={k:np.zeros((20,20),np.int64) for k in ('base','raw','fused')}
    for row in rows:
        f=row['frame_id']; qpath=Path('/runs/outdoor-common-canonical-dev100-r2/queries')/f'{f:06d}.npz'
        with np.load(qpath) as q:
            gt=remap_official(q['gt_semantic_raw']);valid=q['observed_mask']&q['static_mask']&(q['ranges_m']<=80)&(gt>0)
        pixels,inside=_pixels(dataset.scan_camera_points(dataset.read_scan(f)),dataset.intrinsics,dataset.image_size)
        assert np.all(inside[valid])
        row['query']=record(qpath)
        with np.load(args.output/f'{f:06d}.npz') as pred:
            for k in cms:cms[k]+=_confusion(remap_official(pred[k].ravel()[pixels[valid]]),gt[valid],tuple(range(1,20)))
    metrics={}
    for k,cm in cms.items():
        metrics[k]=semantic_metrics_from_confusion(cm,class_count=19)
        metrics[k]['fixed19_miou']=float(np.mean(metrics[k]['class_iou']))
        metrics[k]['target_classes']={names[i]:dict(tp=int(cm[i,i]),fp=int(cm[i].sum()-cm[i,i]),gt=int(cm[:,i].sum())) for i in (9,11,15)}
    output=dict(scope='seq08 fixed dev frames; frontend-only not a map score',gt_used_in_inference=False,
        geometry_rerun=False,frames=rows,encoder=encoder.provenance(),metrics=metrics,routing=fusion.routing_statistics(),
        peak_torch_vram_bytes=torch.cuda.max_memory_allocated(),gpu=args.gpu)
    (args.output/'audit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:dict(fixed19=v['fixed19_miou'],targets=v['target_classes']) for k,v in metrics.items()},indent=2))


if __name__=='__main__': main()
