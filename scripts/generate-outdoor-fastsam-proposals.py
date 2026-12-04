#!/usr/bin/env python3
"""Pinned FastSAM-s class-agnostic proposals; sensor-only bounded dev adapter."""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--sequence',type=int,default=8);p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=100);p.add_argument('--step',type=int,default=1)
    p.add_argument('--dataset',choices=('semantickitti','kitti360','tartanground'),default='semantickitti')
    p.add_argument('--scene',default='Downtown')
    p.add_argument('--reuse-cache',type=Path,help='Validate and copy recorded frames from a complete or failed cache into a new output')
    p.add_argument('--dataset-root',type=Path)
    p.add_argument('--checkpoint',type=Path,default=Path('/checkpoints/FastSAM/FastSAM-s.pt'))
    p.add_argument('--image-size',type=int,default=1024);p.add_argument('--confidence',type=float,default=.4)
    p.add_argument('--nms-iou',type=float,default=.9);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_CONFIG_DIR']=str(a.output.parent/'fastsam-settings')
    import torch,ultralytics
    from ultralytics import FastSAM
    from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
    from gmmapro.outdoor.proposals import OutdoorProposalConfig,select_overlapping_proposals,save_proposal_frame
    from gmmapro.outdoor.findanything_gt_input import record
    assert ultralytics.__version__=='8.3.40', 'pin the inspected upstream implementation'
    torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);np.random.seed(a.seed)
    a.output.mkdir(parents=True)
    root=a.dataset_root or Path('/data/datasets')/('semantic_kitti' if a.dataset=='semantickitti' else a.dataset)
    if a.dataset=='semantickitti':
        data=SemanticKittiDataset(SemanticKittiDatasetConfig(root,sequence=a.sequence,start=a.start,end=a.end,step=a.step,max_depth_m=80.,require_velodyne=False))
        image_path=data.image_path;image_size=data.image_size
    elif a.dataset=='kitti360':
        from gmmapro.outdoor.kitti360 import Kitti360Dataset,Kitti360DatasetConfig
        data=Kitti360Dataset(Kitti360DatasetConfig(root,sequence=a.sequence,start=a.start,end=a.end,step=a.step,require_velodyne=False))
        image_path=lambda f:data.image_dir/f'{f:010d}.png'
        image_size=data.image_size
    else:
        from gmmapro.outdoor.tartanground import TartanGroundDataset,TartanGroundDatasetConfig
        data=TartanGroundDataset(TartanGroundDatasetConfig(root,scene=a.scene,start=a.start,end=a.end,step=a.step,max_depth_m=100.))
        image_path=lambda f:data._image_path(f,'image','.png')
        image_size=(480,640)
    manifest=dict(schema='outdoor_fastsam_proposals_v1',status='running',argv=sys.argv,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        checkpoint=record(a.checkpoint),source=record(__file__),ultralytics_version=ultralytics.__version__,
        upstream_files=[record(Path(ultralytics.__file__).parent/x) for x in ['models/fastsam/predict.py','models/yolo/segment/predict.py','engine/predictor.py']],
        selected_frames=list(data.selected_indices()),frames=[],failures=[],
        gt_used=False, semantic_labels_used=False, dataset=a.dataset,scene=a.scene if a.dataset=='tartanground' else a.sequence,
        output_shape=list(image_size),image_size=a.image_size, confidence=a.confidence,
        nms_iou=a.nms_iou,retina_masks=True,gpu=a.gpu,seed=a.seed,device_name=torch.cuda.get_device_name(),
        scope='single-class SA-1B FastSAM-s; no class prompt, no retraining, same sensor RGB; new frontend ablation')
    def publish(): (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    publish()
    try:
        model=FastSAM(str(a.checkpoint));assert model.names=={0:'object'}
        manifest['parameters']=sum(p.numel() for p in model.model.parameters())
        config=OutdoorProposalConfig(minimum_score=a.confidence,minimum_area=32,maximum_area_fraction=.75,duplicate_iou=.9)
        manifest['proposal_selection']=vars(config)
        reused={}
        if a.reuse_cache:
            previous=json.loads((a.reuse_cache/'manifest.json').read_text())
            for key in ('schema','checkpoint','ultralytics_version','upstream_files','selected_frames','gt_used',
                        'semantic_labels_used','dataset','scene','output_shape','image_size','confidence','nms_iou',
                        'retina_masks','seed','proposal_selection'):
                if previous.get(key)!=manifest.get(key):raise ValueError(f'reuse cache contract differs: {key}')
            if previous.get('status') not in ('complete','failed'):raise ValueError('cannot reuse a running cache')
            reused={r['frame_id']:r for r in previous['frames']}
            if len(reused)!=len(previous['frames']):raise ValueError('duplicate reuse frame IDs')
            manifest['reused_manifest']=record(a.reuse_cache/'manifest.json')
        options=dict(device=0,retina_masks=True,imgsz=a.image_size,conf=a.confidence,iou=a.nms_iou,verbose=False,save=False,half=False)
        # Explicit warmup is separate; no model FPS is inferred from cached mapping.
        warm=time.perf_counter()
        model.predict(np.zeros((*image_size,3),np.uint8),**options);torch.cuda.synchronize()
        manifest['warmup_seconds']=time.perf_counter()-warm
        for frame_id in data.selected_indices():
            if frame_id in reused:
                row=reused[frame_id];old=a.reuse_cache/f'{frame_id:06d}.npz'
                if record(old)!=row['output'] or record(image_path(frame_id))!=row['rgb']:
                    raise ValueError(f'reuse frame bytes changed: {frame_id}')
                output=a.output/f'{frame_id:06d}.npz';shutil.copyfile(old,output)
                manifest['frames'].append(dict(row,output=record(output),reused_from=str(old)))
                continue
            import cv2
            image=cv2.imread(str(image_path(frame_id)))
            if image is None:raise FileNotFoundError(image_path(frame_id))
            if image.shape[:2]!=image_size:
                image=cv2.resize(image,(image_size[1],image_size[0]),interpolation=cv2.INTER_LINEAR)
            start=time.perf_counter();result=model.predict(image,**options)[0];torch.cuda.synchronize()
            inference=time.perf_counter()-start
            if result.masks is None:
                masks=np.empty((0,*image_size),bool);boxes=np.empty((0,4),np.float32);scores=np.empty(0,np.float32)
            else:
                masks=result.masks.data.detach().cpu().numpy().astype(bool)
                boxes=result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                scores=result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            assert masks.shape[1:]==image_size, 'retina masks must be in evaluation RGB coordinates'
            selected=select_overlapping_proposals(masks,scores,boxes,None,config,source='FastSAM-s 8.3.40 one-pass class-agnostic SA-1B')
            output=a.output/f'{frame_id:06d}.npz';save_proposal_frame(output,selected)
            manifest['frames'].append(dict(frame_id=int(frame_id),raw_masks=len(masks),cached_masks=len(selected.masks),
                network_s=inference,processing_and_write_s=time.perf_counter()-start,output=record(output),rgb=record(image_path(frame_id))))
            if len(manifest['frames'])%20==0:publish();print('cached',len(manifest['frames']),flush=True)
        assert [r['frame_id'] for r in manifest['frames']]==manifest['selected_frames']
        manifest.update(status='complete',peak_vram_bytes=torch.cuda.max_memory_allocated())
    except BaseException as error:
        manifest.update(status='failed',failures=[dict(type=type(error).__name__,message=str(error))]);raise
    finally:publish()


if __name__=='__main__':main()
