#!/usr/bin/env python3
"""Post-hoc front/map comparison on IDENTICAL camera-visible LiDAR returns.

Not a replacement for the official full-scan metric. No model or mapper is run.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.outdoor.unified_candidate import SK_NAMES
from gmmapro.evaluation.semantic_kitti import remap_official, _confusion, semantic_metrics_from_confusion


def paired_correctness(front, mapped, gt, class_count=19):
    front,mapped,gt=[np.asarray(v).reshape(-1) for v in (front,mapped,gt)]
    if not (front.shape==mapped.shape==gt.shape):raise ValueError('unaligned queries')
    valid=(gt>0)&(gt<=class_count)
    fc=front==gt;mc=mapped==gt
    return np.stack([np.bincount(gt[valid & a & b].astype(int),minlength=class_count+1)[1:]
                     for a,b in ((fc,mc),(fc,~mc),(~fc,mc),(~fc,~mc))],axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();manifest=json.loads((a.run/'manifest.json').read_text())
    config=json.loads((a.run/'resolved_config.json').read_text())
    frames=manifest['selected_frames']
    if frames!=list(range(4071)) or manifest['failures']:raise ValueError('requires complete registered SK08 run')
    data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,
                             max_depth_m=config['dataset']['max_depth_m'],require_images=False))
    front_cm=np.zeros((20,20),np.int64);map_cm=front_cm.copy();paired=np.zeros((19,4),np.int64)
    per_frame=[]
    for fid in frames:
        scan=data.read_scan(fid);gt=remap_official(data.read_packed_labels(fid)&65535)
        _,source=data.project_scan_depth(scan,return_indices=True)
        valid=source>=0;indices=source[valid]
        with np.load(a.run/'frozen_predictions'/f'{fid:06d}.npz') as z:
            labels=z['labels']
            if labels.shape!=source.shape:raise ValueError('camera resolution changed')
            front=remap_official(labels[valid])
        packed=np.fromfile(a.run/'evaluation/predictions/sequences/08/predictions'/f'{fid:06d}.label',np.uint32)
        if len(packed)!=len(scan) or len(gt)!=len(scan):raise ValueError('scan alignment mismatch')
        mapped=remap_official(packed[indices]&65535);target=gt[indices]
        front_cm+=_confusion(front,target,range(1,20));map_cm+=_confusion(mapped,target,range(1,20))
        counts=paired_correctness(front,mapped,target);paired+=counts
        per_frame.append(dict(frame_id=fid,camera_winners=len(indices),valid_target_points=int(counts.sum())))
    detail=[]
    for name,counts in zip(SK_NAMES,paired):
        mass=int(counts.sum())
        detail.append(dict(name=name,target_points=mass,
                      counts=dict(zip(('both_correct','front_correct_map_wrong','front_wrong_map_correct','both_wrong'),map(int,counts))),
                      fractions=dict(zip(('both_correct','front_correct_map_wrong','front_wrong_map_correct','both_wrong'),
                                         map(float,counts/mass))) if mass else None))
    result=dict(schema='frozen_front_map_same_visible_returns_v1',run=str(a.run),
                sources=[record(a.run/n) for n in ('manifest.json','resolved_config.json','evaluation/metrics.json')],
                frames=len(frames),frontend=semantic_metrics_from_confusion(front_cm,class_count=19),
                final_map=semantic_metrics_from_confusion(map_cm,class_count=19),classes=detail,per_frame=per_frame,
                scope='Same z-buffer-winning camera-visible LiDAR returns, official valid learning classes; not full-scan headline evaluation.',
                interpretation='Final map includes other views, final decoding and postprocessing. Front-correct/map-wrong localizes downstream loss but does not uniquely blame GMM geometry. GT only read after frozen mapping.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(frames=len(frames),frontend_miou=result['frontend']['miou'],final_map_miou=result['final_map']['miou'])))


if __name__=='__main__':main()
