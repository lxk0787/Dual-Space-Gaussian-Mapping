"""Ego-motion compensated vehicle audit; parked vehicles are not class-removed."""
import json,time
from pathlib import Path
import cv2
import numpy as np
from .io import atomic_json,sha256
from .odometry import unproject


def match_vehicle(target,masks,kinds,kind):
    """Transfer evidence by measured flow overlap, never class alone."""
    if not len(target) or not masks:return None
    h,w=masks[0].shape
    x=np.clip(np.rint(target[:,0]).astype(int),0,w-1)
    y=np.clip(np.rint(target[:,1]).astype(int),0,h-1)
    scores=[float(np.mean(m[y,x])) if kinds[i]==kind else 0. for i,m in enumerate(masks)]
    i=int(np.argmax(scores))
    return i if scores[i]>.5 else None


def apply_confirmed_masks(profiles,audit_path,output):
    """Create a NEW immutable input revision; never edit running map inputs."""
    import shutil
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    original=Path(profiles);data=json.loads(original.read_text());audit_path=Path(audit_path)
    report=json.loads(audit_path.read_text())
    if report['source_profiles_sha256']!=sha256(original):raise ValueError('Motion audit belongs to another input revision')
    output.mkdir(parents=True)
    changed=[]
    for domain,profile in data['profiles'].items():
        old_root=Path(profile['root']);root=output/domain;shutil.copytree(old_root,root)
        for r in profile['frames']:
            for key in ['rgb','depth','quality_mask']:r[key]=str(root/Path(r[key]).relative_to(old_root))
            mask_path=audit_path.parent/'confirmed_masks'/f"{r['source_frame_id']:06d}.png"
            if not mask_path.exists():continue
            moving=cv2.imread(str(mask_path),0);bad=cv2.imread(r['quality_mask'],0);depth=cv2.imread(r['depth'],-1)
            if moving.shape!=bad.shape:raise ValueError('Motion mask geometry differs')
            bad=np.maximum(bad,moving);depth[moving>0]=0
            cv2.imwrite(r['quality_mask'],bad);cv2.imwrite(r['depth'],depth)
            changed.append(dict(domain=domain,frame_id=r['frame_id'],source_frame_id=r['source_frame_id'],excluded_pixels=int((moving>0).sum())))
        profile['root']=str(root)
    data['motion_revision']=dict(parent=str(original),parent_sha256=sha256(original),audit=str(audit_path),audit_sha256=sha256(audit_path),changes=changed)
    atomic_json(output/'profiles.json',data);return data


def flow_residuals(previous,current,mask,k,old_pose,new_pose,depth):
    corners=cv2.goodFeaturesToTrack(previous,maxCorners=300,qualityLevel=.01,minDistance=5,mask=mask.astype(np.uint8)*255)
    if corners is None:return np.empty(0),np.empty((0,2)),np.empty((0,2))
    flow,ok,_=cv2.calcOpticalFlowPyrLK(previous,current,corners,None,winSize=(25,25),maxLevel=4)
    back,back_ok,_=cv2.calcOpticalFlowPyrLK(current,previous,flow,None,winSize=(25,25),maxLevel=4)
    uv=corners[:,0];target=flow[:,0];xyz=unproject(uv,depth,k)
    rel=np.linalg.inv(new_pose)@old_pose;xyz=xyz@rel[:3,:3].T+rel[:3,3]
    p=xyz@k.T;expected=p[:,:2]/np.maximum(p[:,2:],1e-10)
    h,w=depth.shape
    valid=ok[:,0].astype(bool)&back_ok[:,0].astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<1.5)&(xyz[:,2]>.2)
    valid&=(target[:,0]>=0)&(target[:,0]<w)&(target[:,1]>=0)&(target[:,1]<h)&np.isfinite(xyz).all(1)
    return np.linalg.norm(target[valid]-expected[valid],axis=1),uv[valid],target[valid]


def audit(profiles,output,*,domain='outdoor'):
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(2)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    d=json.loads(Path(profiles).read_text());profile=d['profiles'][domain];k=np.array(profile['intrinsics'])
    checkpoint=Path('/checkpoints/real_capture/yolo11n-seg.pt');model=YOLO(str(checkpoint));rows=[];previous=None;flags=[];start=time.perf_counter()
    for i,record in enumerate(profile['frames']):
        image=cv2.imread(record['rgb']);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        depth=cv2.imread(record['depth'],-1).astype(np.float32)*.001
        result=model.predict(image,device=0,imgsz=640,conf=.35,verbose=False)[0]
        masks=[];kinds=[]
        if result.masks is not None:
            for kind,polygon in zip(result.boxes.cls.cpu().numpy().astype(int),result.masks.xy):
                if kind in (1,2,3,5,7) and len(polygon)>=3:
                    m=np.zeros(gray.shape,np.uint8);cv2.fillPoly(m,[np.rint(polygon).astype(np.int32)],1);masks.append(m>0);kinds.append(int(kind))
        row=dict(frame_id=record['frame_id'],source_frame_id=record['source_frame_id'],elapsed_s=record['elapsed_s'],vehicle_candidates=len(masks),vehicles=[])
        pose=np.array(record['world_from_camera'])
        if previous is not None and 0<record['elapsed_s']-previous['record']['elapsed_s']<=1.:
            bg=(previous['depth']>.2)&(previous['depth']<12.)
            for m in previous['masks']:bg&=~cv2.dilate(m.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
            residual,_,_=flow_residuals(previous['gray'],gray,bg,k,previous['pose'],pose,previous['depth'])
            background=float(np.percentile(residual,90)) if len(residual)>=40 else None
            row['background_p90_residual_px']=background
            current_moving=[False]*len(masks)
            for mi,mask in enumerate(previous['masks']):
                residual,uv,target=flow_residuals(previous['gray'],gray,mask&(previous['depth']>.2),k,previous['pose'],pose,previous['depth'])
                median=float(np.median(residual)) if len(residual) else None
                moving=background is not None and len(residual)>=15 and median>max(4.,background+3.)
                entry=dict(previous_frame=previous['record']['frame_id'],kind=previous['kinds'][mi],tracks=len(residual),median_flow_residual_px=median,
                    above_static_background=moving,confirmed=False)
                matched=match_vehicle(target,masks,kinds,entry['kind'])
                entry['matched_current_index']=matched
                if moving and matched is not None:current_moving[matched]=True
                if moving and previous['moving'][mi] and matched is not None:
                    entry['confirmed']=True
                    out=np.zeros(gray.shape,np.uint8)
                    # Exclude both matched full vehicle masks, not arbitrary
                    # background flow. Current mask selected by observed pixels.
                    out[masks[matched]]=255
                    if out.any():
                        folder=output/'confirmed_masks';folder.mkdir(exist_ok=True)
                        cv2.imwrite(str(folder/f"{record['source_frame_id']:06d}.png"),cv2.dilate(out,np.ones((7,7),np.uint8)))
                        flags.append(dict(source_frame_id=record['source_frame_id'],frame_id=record['frame_id'],kind=entry['kind']))
                row['vehicles'].append(entry)
        else:current_moving=[False]*len(masks)
        previous=dict(record=record,gray=gray,depth=depth,pose=pose,masks=masks,kinds=kinds,moving=current_moving)
        rows.append(row)
        if (i+1)%100==0:print('vehicle motion audit',i+1,'/',len(profile['frames']),flush=True)
    result=dict(schema='go2w_vehicle_motion_audit_v1',source_profiles_sha256=sha256(profiles),frames=rows,confirmed=flags,
        moving_vehicle_frames=len({r['source_frame_id'] for r in flags}),checkpoint_sha256=sha256(checkpoint),
        geometry_or_predictions_modified=False,coverage_limit='texture/depth/optical-flow dependent; not a proof that no other dynamics remain',
        elapsed_s=time.perf_counter()-start)
    atomic_json(output/'audit.json',result);return result
