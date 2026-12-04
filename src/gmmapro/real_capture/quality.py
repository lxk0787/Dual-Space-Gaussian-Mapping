"""Explicit sensor-occlusion and dynamic-object masks, never RGB inpainting."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from .io import atomic_json,sha256


def contamination_mask(shape,enabled):
    mask=np.zeros(shape,np.uint8)
    if enabled:
        h,w=shape
        # Fixed-camera translucent blotch independently visible in both source
        # contact sheets and full-size garden images. Conservative ROI; the
        # extent is a documented manual sensor mask, NOT a learned GT mask.
        cv2.ellipse(mask,(round(.38*w),round(.49*h)),(round(.13*w),round(.30*h)),0,0,360,255,-1)
    return mask


def prepare_quality(processed,checkpoint,*,contamination=False,last_time_s=None,limit=None):
    import torch
    from ultralytics import YOLO
    processed=Path(processed);checkpoint=Path(checkpoint)
    if not torch.cuda.is_available():raise RuntimeError('Explicit visible CUDA device required for mask inference')
    manifest=json.loads((processed/'export_manifest.json').read_text())
    frames=[r for r in manifest['frames'] if last_time_s is None or r['elapsed_s']<=last_time_s]
    if limit:frames=frames[:limit]
    directory=processed/'quality_masks';directory.mkdir(exist_ok=True)
    model=YOLO(str(checkpoint));rows=[];start=time.perf_counter()
    for i,r in enumerate(frames):
        output=directory/f"{r['frame_id']:06d}.png"
        rgb=cv2.imread(r['rgb']['path']);mask=contamination_mask(rgb.shape[:2],contamination)
        result=model.predict(rgb,device=0,imgsz=640,conf=.3,verbose=False)[0]
        counts={};dynamic=np.zeros(mask.shape,np.uint8)
        # Human and animal geometry is excluded, rather than every predicted
        # car/bicycle: stationary vehicles remain legitimate map obstacles.
        if result.masks is not None:
            for kind,polygon in zip(result.boxes.cls.cpu().numpy().astype(int),result.masks.xy):
                if (kind==0 or 14<=kind<=23) and len(polygon)>=3:
                    cv2.fillPoly(dynamic,[np.rint(polygon).astype(np.int32)],255)
                    name=result.names[int(kind)];counts[name]=counts.get(name,0)+1
        dynamic=cv2.dilate(dynamic,np.ones((7,7),np.uint8));mask|=dynamic
        if not cv2.imwrite(str(output),mask):raise OSError(output)
        rows.append(dict(frame_id=r['frame_id'],elapsed_s=r['elapsed_s'],excluded_pixels=int((mask>0).sum()),
            person_animal_pixels=int((dynamic>0).sum()),detected=counts,mask_sha256=sha256(output)))
        if (i+1)%200==0:
            atomic_json(processed/'quality_progress.json',dict(frames=i+1,total=len(frames),elapsed_s=time.perf_counter()-start))
            print('quality',processed.name,i+1,'/',len(frames),flush=True)
    result=dict(schema='go2w_quality_v1',frames=rows,checkpoint=dict(path=str(checkpoint),sha256=sha256(checkpoint)),
        contamination_roi_normalized=[.38,.49,.13,.30] if contamination else None,
        contamination_mask_is_manual=True,rgb_inpainted=False,parked_vehicles_removed_by_class=False,
        moving_vehicle_reprojection_pass_required=True,mask_applies_to_geometry_and_features=True,
        elapsed_s=time.perf_counter()-start,last_time_s=last_time_s)
    atomic_json(processed/'quality_manifest.json',result);return result
