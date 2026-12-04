"""Declared RGB-to-depth-grid calibration hypothesis, never warp depth by RGB D.

Hardware D2C convention is not independently calibrated here. Both hypotheses
remain preserved and must be compared through geometric consistency audits.
"""
import copy,json
from pathlib import Path
import cv2
import numpy as np
from .io import atomic_json,sha256


def build(source,output):
    source=Path(source);output=Path(output)
    if output.exists():raise FileExistsError(output)
    manifest=json.loads((source/'export_manifest.json').read_text());quality=json.loads((source/'quality_manifest.json').read_text())
    color=manifest['calibration']['camera_info']['/camera/color/camera_info']
    depth=manifest['calibration']['camera_info']['/camera/depth/camera_info']
    k=np.array(color['k']).reshape(3,3);target=np.array(depth['k']).reshape(3,3)
    shape=(int(color['width']),int(color['height']))
    mx,my=cv2.initUndistortRectifyMap(k,np.array(color['d']),np.eye(3),target,shape,cv2.CV_32FC1)
    for folder in ['rgb','depth','quality_masks']:(output/folder).mkdir(parents=True,exist_ok=True)
    frames=[]
    # Preserve frames outside the selected third-run cutoff without manufacturing
    # quality masks for them. The downstream time cutoff still applies.
    for index,row in enumerate(manifest['frames']):
        fid=row['frame_id'];r=copy.deepcopy(row)
        rgb=cv2.imread(row['rgb']['path']);rect=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        rp=output/'rgb'/f'{fid:06d}.png';cv2.imwrite(str(rp),rect)
        r['rgb']=dict(path=str(rp),sha256=sha256(rp),bytes=rp.stat().st_size)
        dp=output/'depth'/f'{fid:06d}.png';dp.symlink_to(Path(row['depth']['path']).resolve())
        r['depth']=dict(row['depth'],path=str(dp));frames.append(r)
        mask=source/'quality_masks'/f'{fid:06d}.png'
        if mask.exists():
            original=cv2.imread(str(mask),0);mapped=cv2.remap(original,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
            cv2.imwrite(str(output/'quality_masks'/mask.name),mapped)
        if (index+1)%1000==0:print('rectified candidate',source.name,index+1,flush=True)
    result=copy.deepcopy(manifest);result['frames']=frames
    result['calibration']['camera_info']['/camera/color/camera_info']['k']=target.ravel().tolist()
    result['calibration']['camera_info']['/camera/color/camera_info']['d']=[0.]*len(color['d'])
    result['calibration_hypothesis']=dict(schema='rgb_rational_to_depth_grid_v1',
        source_export_sha256=sha256(source/'export_manifest.json'),rgb_intrinsics=k.tolist(),rgb_distortion=color['d'],
        output_intrinsics=target.tolist(),depth_resampled=False,depth_units_changed=False,independently_calibrated=False)
    result['lens_policy']='RGB rational rectification onto published zero-D depth grid; explicit hypothesis, not independent calibration'
    atomic_json(output/'export_manifest.json',result)
    for name in ['source_audit.json']:
        atomic_json(output/name,json.loads((source/name).read_text()))
    quality['calibration_hypothesis']=result['calibration_hypothesis'];quality['mask_coordinates']='rectified RGB/depth grid'
    atomic_json(output/'quality_manifest.json',quality)
    return result
