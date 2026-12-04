#!/usr/bin/env python3
"""Sensor-only road dataset adapter around the pinned OVO vanilla mapper.

Uses OVO's default mapping/segmentation schedules, masks, learned SigLIP fusion,
and association. It does not synthesize masks or labels from evaluation GT.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import resource
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OVO=Path('/data/external/OVO')


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def numeric_calibration(path):
    """NumPy2 compatibility: skip only the declared nonnumeric timestamp."""
    result={}
    for line in Path(path).read_text().splitlines():
        if not line.strip():continue
        key,value=line.split(':',1) if ':' in line else ('__default__',line)
        if key.strip()=='calib_time':continue
        flat=np.asarray([float(x) for x in value.split()],np.float64)
        if len(flat) in (9,12):
            mat=np.eye(4);mat[:3,:3 if len(flat)==9 else 4]=flat.reshape(3,-1)
        else:mat=flat
        result[key]=mat
    return result


def configure_sparse_input(config, full_adapter=False, filter_only=False):
    """Sensor-format adaptation, not changes to identity/semantic thresholds."""
    if full_adapter or filter_only:
        config['semantic']['depth_filter']=False
    if full_adapter:
        config['mapping']['k_pooling']=1


def install_float32_geometry(torch, geometry, mapper_class=None):
    # OVO surrounds semantics with bfloat16 autocast, including world-coordinate
    # projection. At kilometer coordinates this loses meters, vs 5cm matching.
    # Keep encoder autocast intact; only coordinate transforms stay float32.
    import functools
    def wrap(fn):
        @functools.wraps(fn)
        def forward(*args,**kwargs):
            previous_tf32=torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32=False
            try:
                with torch.autocast(device_type='cuda',enabled=False):
                    return fn(*args,**kwargs)
            finally:
                torch.backends.cuda.matmul.allow_tf32=previous_tf32
        return forward
    for name in ['compute_camera_frustum_corners','compute_frustum_point_ids','match_3d_points_to_2d_pixels']:
        setattr(geometry,name,wrap(getattr(geometry,name)))
    if mapper_class is not None:
        mapper_class.map=wrap(mapper_class.map)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['kitti360','semantickitti'],required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke-frames',type=int,default=0)
    p.add_argument('--full-job',type=Path,help='Registered v4 scene/seed/frame job; no schedule or threshold changes')
    p.add_argument('--reuse-run',type=Path,help='Audited completed sparse-fp32 run; re-query its saved objects, not RGB inference')
    p.add_argument('--sparse-depth-no-filter',action='store_true',
                   help='Disable the official dense-depth blur filter for zero-filled sparse LiDAR; preserve association thresholds.')
    p.add_argument('--sparse-depth-adapter',action='store_true',
                   help='Disable dense-depth blur/erosion; retain float32 geometry inside VLM autocast. Frozen equally for both road datasets.')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    job=json.loads(a.full_job.read_text()) if a.full_job else None
    seed=int(job['seed']) if job else 0
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    sys.path[:0]=[str(ROOT/'src'),str(OVO)]
    from gmmapro.outdoor.findanything_gt_input import record
    cfgpath=ROOT/'configs/benchmark/outdoor_static_matched_export_v3.json'
    m=dict(status='starting',method='OVO-SLAM',dataset=a.dataset,config=record(cfgpath),code=record(__file__),
        condition='official OVO vanilla GT-pose backbone, sparse-LiDAR outdoor adaptation; native default schedules/association thresholds',
        sparse_depth_no_filter=a.sparse_depth_no_filter,
        sparse_depth_adapter=a.sparse_depth_adapter,
        upstream_commit=subprocess.check_output(['git','-C',str(OVO),'rev-parse','HEAD'],text=True).strip(),
        upstream_dirty=subprocess.check_output(['git','-C',str(OVO),'status','--short'],text=True),
        command=sys.argv,seed=seed,gpu=a.gpu,smoke=bool(a.smoke_frames),failures=[])
    write(a.output/'manifest.json',m)
    try:
        import torch
        from ovo.utils import io_utils,gen_utils
        import ovo.entities.ovomapping as runtime
        os.chdir(OVO)
        config=io_utils.load_config('data/working/configs/ovo.yaml')
        io_utils.update_recursive(config,io_utils.load_config('data/working/configs/slam/vanilla/replica.yaml'))
        if a.dataset=='kitti360':
            import gmmapro.outdoor.kitti360 as kitti_module
            kitti_module.read_matrix_file=numeric_calibration
            from gmmapro.outdoor import Kitti360Dataset,Kitti360DatasetConfig
            data=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),end=11468,step=11,max_depth_m=80))
            adapter_path=ROOT/'scripts/run-kitti360-rayfronts-baseline.py'
        else:
            from gmmapro.outdoor import SemanticKittiDataset,SemanticKittiDatasetConfig
            data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),end=4071,max_depth_m=80))
            adapter_path=ROOT/'scripts/run-semantickitti-rayfronts-baseline.py'
        spec=importlib.util.spec_from_file_location('taxonomy',adapter_path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        classes=getattr(mod,'CLASS_NAMES',getattr(mod,'CLASSES',None))
        ids=getattr(mod,'LABEL_IDS',getattr(mod,'RAW_IDS',None))
        selected=list(map(int,data.selected_indices()))
        if job:
            from gmmapro.evaluation.outdoor_full import load_dataset
            if job['dataset']!=a.dataset:raise ValueError('job dataset mismatch')
            data=load_dataset(job);selected=list(map(int,data.selected_indices()))
            expected=job['selected_frames'];m['full_job']=record(a.full_job)
        else:
            expected=json.loads((Path('/runs/outdoor-u18-road-odds-20260922')/('full-'+a.dataset)/'manifest.json').read_text())['selected_frames']
        if selected!=expected:raise ValueError('input sequence differs from frozen reference')
        if a.smoke_frames:selected=selected[:a.smoke_frames]
        height,width=data.image_size;k=data.intrinsics
        config.update(dataset_name='replica',seed=seed,use_wandb=False)
        config['slam']['slam_module']='vanilla'
        config['cam']=dict(H=height,W=width,fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2]),depth_scale=1)
        config['data'].update(input_path=str(data.config.root),scene_name=a.dataset,frame_limit=len(selected))
        # Disable file cache reuse: identical scene aliases in indoor runs must
        # never supply masks to the outdoor adapter.
        config['semantic']['sam'].update(precomputed=False,precompute=False,masks_base_path=str(a.output/'mask_cache'))
        configure_sparse_input(config,a.sparse_depth_adapter,a.sparse_depth_no_filter)
        if a.sparse_depth_no_filter or a.sparse_depth_adapter:
            m['adaptation_reason']='Dense blur/valid-region erosion reject sparse returns; bfloat16 world-coordinate projection fails roundtrip. Sensor-only audit, no GT-driven threshold tuning.'
        if a.sparse_depth_adapter:
            from ovo.utils import geometry_utils
            from ovo.slam.vanilla_mapper import VanillaMapper
            install_float32_geometry(torch,geometry_utils,VanillaMapper)
            m['geometry_precision']='float32_no_tf32_mapping_and_reprojection'
        language=Path('/checkpoints/huggingface/hub/models--timm--ViT-SO400M-14-SigLIP-384/snapshots/ac16108d567c4389e6cd2b11c9b8585f7474435b')
        m['checkpoints']=[record(x) for x in [OVO/'data/input/sam_ckpts/sam2.1_hiera_large.pt',
            OVO/'data/input/weights_predictor/base/model.pt', language/'open_clip_model.safetensors']]
        m['software']=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda)
        gen_utils.setup_seed(seed)
        class SensorDataset:
            def __init__(self,config):
                self.intrinsics=k;self.height=height;self.width=width;self.crop_edge=0
                self.dataset_config=config;self.frames=iter(data);self.last_index=-1;self.last=None
            def __len__(self):return len(selected)
            def __getitem__(self,index):
                if index==self.last_index:return self.last
                if index!=self.last_index+1:raise ValueError('unexpected non-causal input access')
                frame=next(self.frames)
                if int(frame.frame_id)!=selected[index]:raise ValueError('frame order mismatch')
                depth=np.asarray(frame.depth_m,np.float32)
                depth=np.where(np.isfinite(depth)&(depth>0),depth,0).astype(np.float32)
                self.last=(index,frame.rgb,depth,np.asarray(frame.world_from_camera,np.float32))
                self.last_index=index
                if index%50==0:
                    write(a.output/'progress.json',dict(loaded=index+1,total=len(selected)))
                    print(a.dataset,'OVO input',index+1,'/',len(selected),flush=True)
                return self.last
        runtime.get_dataset=lambda name:SensorDataset
        write(a.output/'resolved_config.json',config)
        m.update(selected_frames=selected,class_names=list(classes),label_ids=ids.tolist(),
                 resolved_config=record(a.output/'resolved_config.json'),status='mapping',
                 gpu_state=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv'],text=True))
        write(a.output/'manifest.json',m)
        started=time.perf_counter()
        mapper=runtime.OVOSemMap(config,output_path=a.output/'map')
        if a.reuse_run:
            prior=json.loads((a.reuse_run/'manifest.json').read_text())
            if not (prior['status']=='complete' and prior['dataset']==a.dataset and prior['selected_frames']==selected and prior['seed']==seed and prior.get('sparse_depth_adapter') and prior.get('geometry_precision')=='float32_no_tf32_mapping_and_reprojection' and prior['upstream_commit']==m['upstream_commit']):
                raise ValueError('incompatible OVO reuse manifest')
            ckpt=a.reuse_run/'map/ovo_map.ckpt'
            checkpoint=torch.load(ckpt,map_location='cpu',weights_only=False)
            mapper.ovo.restore_dict(checkpoint['ovo_map_params'],debug_info=config.get('debug',False))
            mapper.slam_backbone.set_map_dict(checkpoint['map_params'])
            m['reused_checkpoint']=record(ckpt);m['reused_manifest']=record(a.reuse_run/'manifest.json')
        save=mapper.save_representation
        def save_and_export():
            if not a.reuse_run:save()
            geometry=mapper.slam_backbone.get_map_dict()
            xyz=geometry['xyz'].numpy();obj=geometry['obj_ids'].numpy().reshape(-1)
            semantic=np.zeros(len(xyz),np.uint16);instance=np.zeros(len(xyz),np.uint32)
            confidence=np.zeros(len(xyz),np.float32)
            native_ids=list(mapper.ovo.objects)
            if native_ids:
                classification=mapper.ovo.classify_instances(list(classes))
                if len(classification['classes'])!=len(native_ids):raise ValueError('classification/ID order mismatch')
                for oid,ci,score in zip(native_ids,np.atleast_1d(classification['classes']),np.atleast_1d(classification['conf'])):
                    owned=obj==oid;instance[owned]=int(oid)+1
                    if ci>=0:semantic[owned]=ids[int(ci)];confidence[owned]=float(score)
            np.savez_compressed(a.output/'surface.npz',xyz=xyz,labels=semantic,instance_ids=instance,confidence=confidence)
            m.update(objects=len(native_ids),surface_points=len(xyz),surface=record(a.output/'surface.npz'))
        mapper.save_representation=save_and_export
        if a.reuse_run:save_and_export()
        else:mapper.run()
        m.update(status='complete',wall_s=time.perf_counter()-started,
                 confidence='native OVO query similarity, fixed before GT projection',
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 peak_torch_vram_bytes=torch.cuda.max_memory_allocated(),
                 timing_scope='cached-map semantic requery only' if a.reuse_run else 'native OVO mapping and semantic export')
    except BaseException as exc:
        m['status']='failed';m['failures'].append(dict(type=type(exc).__name__,message=str(exc)));raise
    finally:write(a.output/'manifest.json',m)


if __name__=='__main__':main()
