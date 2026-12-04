#!/usr/bin/env python3
"""Sensor-only roundtrip check of OVO precision/filtering on road inputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    sys.path[:0]=[str(ROOT/'src'),'/data/external/OVO']
    import torch
    from ovo.utils import geometry_utils as g
    from ovo.slam.vanilla_mapper import VanillaMapper
    from gmmapro.outdoor import Kitti360Dataset,Kitti360DatasetConfig,SemanticKittiDataset,SemanticKittiDatasetConfig
    import gmmapro.outdoor.kitti360 as module
    spec=importlib.util.spec_from_file_location('adapter',ROOT/'scripts/run-outdoor-ovo-static-baseline.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter);module.read_matrix_file=adapter.numeric_calibration
    out={}
    for name,data in [('kitti360',Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360')))),
                      ('semantickitti',SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),max_depth_m=80)))]:
        f=next(iter(data));depth=np.nan_to_num(f.depth_m,nan=0).astype(np.float32)
        k=torch.as_tensor(data.intrinsics.astype(np.float32),device='cuda');pose=torch.as_tensor(f.world_from_camera.astype(np.float32),device='cuda')
        mapper=VanillaMapper(dict(mapping=dict(k_pooling=3)),k)
        mapper.map([0,f.rgb,depth,pose.cpu().numpy()],pose)
        d=torch.as_tensor(depth,device='cuda');pc=mapper.get_map()[0]
        result=dict(frame=int(f.frame_id),depth_valid=int((d>0).sum()),map_points=len(pc),
                    dense_filter_retained=int((g.depth_filter(d)>0).sum()),
                    three_by_three_valid_mask_retained=int(mapper.pooling(d>0).sum()),world_abs_max=float(pc.abs().max()))
        previous_tf32=torch.backends.cuda.matmul.allow_tf32
        for mode,enabled,tf32 in [('float32',False,False),('bfloat16',True,False),('float32_tf32',False,True)]:
            torch.backends.cuda.matmul.allow_tf32=tf32
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=enabled):
                corners=g.compute_camera_frustum_corners(d,pose,k)
                mask=g.compute_frustum_point_ids(pc,corners,device='cuda')
                ids,_=g.match_3d_points_to_2d_pixels(d,torch.linalg.inv(pose),pc[mask],k,.05)
            result[mode]=dict(frustum_points=len(mask),roundtrip_matches=len(ids))
        torch.backends.cuda.matmul.allow_tf32=previous_tf32
        out[name]=result
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
