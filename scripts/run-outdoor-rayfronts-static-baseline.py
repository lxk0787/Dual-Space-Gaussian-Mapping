#!/usr/bin/env python3
"""Shared road adapter for released RayFronts-family encoders and mapper.

No GT is loaded. Compatible serialized maps may be re-queried without image
inference; incompatible geometry must be rebuilt, never upsampled as a fix.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import random
import subprocess
import sys
import time
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path('/data/external/RayFronts')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['kitti360', 'semantickitti'], required=True)
    p.add_argument('--encoder', choices=['rayfronts', 'naclip_3d', 'trident_3d', 'conceptfusion'], required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reuse-map', type=Path)
    p.add_argument('--reuse-manifest', type=Path)
    p.add_argument('--recover-query-oom',action='store_true',help='Reuse complete geometry saved before a documented query OOM; do not remap inputs')
    p.add_argument('--smoke-frames', type=int, default=0)
    p.add_argument('--full-job',type=Path,help='Frozen full-observation job; historical defaults unchanged')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    if a.encoder=='conceptfusion':os.environ['HF_HOME']='/checkpoints/RayFronts/HF'
    else:os.environ.pop('HF_HOME',None)
    os.environ.setdefault('TORCH_HOME', '/checkpoints/torch-hub')
    sys.path[:0] = [str(ROOT / 'src'), str(UPSTREAM), str(UPSTREAM / 'scripts')]
    sys.modules['rerun'] = types.ModuleType('rerun')
    from gmmapro.outdoor.findanything_gt_input import record
    cfg_path = ROOT / 'configs/benchmark/outdoor_static_matched_export_v3.json'
    cfg = json.loads(cfg_path.read_text())
    settings = cfg['rayfronts_family_adapter']
    full_job=json.loads(a.full_job.read_text()) if a.full_job else None
    seed=int(full_job['seed']) if full_job else 0
    manifest = dict(status='starting', dataset=a.dataset, encoder=a.encoder,
                    config=record(cfg_path), command=sys.argv, gpu=a.gpu, seed=0,
                    code=record(__file__), integration_commit=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    upstream_commit=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip(),
                    upstream_dirty=subprocess.check_output(['git','-C',str(UPSTREAM),'status','--short'],text=True),
                    failures=[], mapping_reused=bool(a.reuse_map), instance_output=False)
    write(a.output/'manifest.json', manifest)
    write(a.output/'resolved_config.json', cfg)
    started_all = time.perf_counter()
    try:
        import torch
        from rayfronts.mapping.semantic_voxel_map import SemanticVoxelMap
        import eval_utils
        manifest['seed']=seed
        manifest['full_job']=record(a.full_job) if a.full_job else None
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        manifest['gpu_state'] = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'],text=True)
        manifest['software'] = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__)
        if a.dataset == 'kitti360':
            from gmmapro.outdoor import Kitti360Dataset, Kitti360DatasetConfig
            data = Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'), end=11468, step=11, max_depth_m=80))
            old = load_module('kitti_adapter', ROOT/'scripts/run-kitti360-rayfronts-baseline.py')
            classes, raw_ids = old.CLASS_NAMES, old.LABEL_IDS
        else:
            from gmmapro.outdoor import SemanticKittiDataset, SemanticKittiDatasetConfig
            data = SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'), end=4071, max_depth_m=80))
            old = load_module('sk_adapter', ROOT/'scripts/run-semantickitti-rayfronts-baseline.py')
            classes, raw_ids = old.CLASSES, old.RAW_IDS
        frames = list(map(int, data.selected_indices()))
        if full_job:
            from gmmapro.evaluation.outdoor_full import load_dataset
            if full_job['dataset']!=a.dataset:raise ValueError('job dataset mismatch')
            data=load_dataset(full_job);frames=list(map(int,data.selected_indices()))
            reference=full_job['selected_frames']
        else:
            reference = json.loads((Path('/runs/outdoor-u18-road-odds-20260922')/('full-'+a.dataset)/'manifest.json').read_text())['selected_frames']
        if frames != reference:
            raise ValueError('dataset frames differ from frozen U18 inputs')
        if a.smoke_frames:
            frames = frames[:a.smoke_frames]
        manifest.update(selected_frames=frames, class_names=list(classes), label_ids=raw_ids.tolist(), voxel_m=.5, vox_accum_period=1)
        if bool(a.reuse_map) != bool(a.reuse_manifest):
            raise ValueError('map reuse requires original manifest')
        if a.reuse_map:
            prior = json.loads(a.reuse_manifest.read_text())
            args = prior.get('arguments', prior.get('resolved_args', {}))
            voxel = prior.get('voxel_m', args.get('voxel_m'))
            saved_frames = prior.get('selected_frames', [r['frame_id'] for r in prior.get('frame_records', [])])
            if voxel != .5 or saved_frames != frames or prior.get('upstream_commit',prior.get('rayfronts_commit')) != manifest['upstream_commit']:
                raise ValueError('incompatible cached voxel size, frames or upstream commit')
            # Only the audited SK adapters have period=1, full80m RGB/LiDAR
            # inputs and matching encoder settings. Other caches fail closed.
            expected_encoder = prior.get('encoder', 'trident_3d' if 'TridentEncoder' in prior.get('condition','') else None)
            recovered_oom=a.recover_query_oom and prior.get('status')=='failed' and any(e.get('type')=='OutOfMemoryError' for e in prior.get('failures',[])) and a.reuse_map.name=='map.pt'
            audited_v3=full_job and prior.get('dataset')==a.dataset and (prior.get('status')=='complete' or recovered_oom) and prior.get('encoder')==a.encoder and prior.get('seed')==seed and prior.get('config',{}).get('sha256')==record(cfg_path)['sha256'] and prior.get('vox_accum_period')==1
            if not audited_v3 and (a.dataset != 'semantickitti' or expected_encoder != a.encoder or prior.get('max_depth_m') != 80):
                raise ValueError('cache does not satisfy audited sensor/encoder contract')
            manifest['reused_map'] = record(a.reuse_map)
            manifest['reused_manifest'] = record(a.reuse_manifest)
        checkpoints = []
        if a.encoder == 'rayfronts':
            from rayfronts.image_encoders.naradio import NARadioEncoder
            size = tuple(((v+15)//16)*16 for v in data.image_size)
            enc = NARadioEncoder(model_version='radio_v2.5-l', lang_model='siglip', input_resolution=size,
                                 return_radio_features=True, compile=False, amp=True, device='cuda')
            checkpoints = [Path('/checkpoints/torch-hub/hub/checkpoints/radio-v2.5-l_half.pth.tar')]
        elif a.encoder == 'naclip_3d':
            from rayfronts.image_encoders.naclip.naclip import NACLIPEncoder
            checkpoints = [Path('/checkpoints/RayFronts/NACLIP/ViT-L-14-336px.pt')]
            size = (224,224)
            enc = NACLIPEncoder(model_version=str(checkpoints[0]),gauss_std=7.0,device='cuda')
        elif a.encoder == 'trident_3d':
            from rayfronts.image_encoders.trident.trident import TridentEncoder
            original = torch.hub.load
            def cached(repo, model, *args, **kwargs):
                if repo == 'facebookresearch/dino:main' and model == 'dino_vitb16':
                    return original('/root/.cache/torch/hub/facebookresearch_dino_main',model,*args,source='local',**kwargs)
                return original(repo,model,*args,**kwargs)
            torch.hub.load = cached
            checkpoints = [Path('/root/.cache/clip/ViT-L-14.pt'), Path('/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth'), Path('/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth')]
            size=(512,512)
            try:
                enc=TridentEncoder(device='cuda',clip_type='openai',model_type='ViT-L/14',vfm_model='dino',sam_model_type='vit_l',sam_ckpt=str(checkpoints[-1]))
            finally:
                torch.hub.load=original
        else:
            from rayfronts.image_encoders.conceptfusion import ConceptFusionEncoder
            checkpoints=[Path('/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth')]
            checkpoints+=sorted(Path('/checkpoints/RayFronts/HF/hub/models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K/snapshots').glob('*/open_clip_pytorch_model.bin'))
            size=(480,640)
            enc=ConceptFusionEncoder(device='cuda',sam_model='vit_l',sam_model_path=str(checkpoints[0]),open_clip_model='ViT-L-14',open_clip_pretrained_dataset='laion2b_s32b_b82k')
        manifest['checkpoints']=[record(x) for x in checkpoints]
        manifest['rgb_encoder_resolution']=list(size)
        mapper=SemanticVoxelMap(torch.as_tensor(data.intrinsics,dtype=torch.float32,device='cuda'),device='cuda',visualizer=None,encoder=enc,feat_compressor=None,interp_mode='bilinear',max_pts_per_frame=-1,vox_size=.5,vox_accum_period=1,windowing=False)
        timing=[]
        with torch.inference_mode():
            if a.reuse_map:
                mapper.load(a.reuse_map)
            else:
                manifest['status']='mapping'
                write(a.output/'manifest.json',manifest)
                for i,frame in enumerate(data):
                    if i >= len(frames): break
                    if int(frame.frame_id)!=frames[i]:raise ValueError('frame ordering mismatch')
                    rgb=torch.as_tensor(np.asarray(frame.rgb),device='cuda',dtype=torch.float32).permute(2,0,1)[None]/255
                    rgb=torch.nn.functional.interpolate(rgb,size=size,mode='bilinear',align_corners=False)
                    dep=np.asarray(frame.depth_m,np.float32)
                    dep=np.where(np.isfinite(dep)&(dep>0),dep,np.inf)
                    depth=torch.as_tensor(dep,device='cuda')[None,None]
                    pose=torch.as_tensor(frame.world_from_camera,device='cuda',dtype=torch.float32)[None]
                    t=time.perf_counter();mapper.process_posed_rgbd(rgb,depth,pose);torch.cuda.synchronize()
                    timing.append(dict(frame_id=int(frame.frame_id),latency_s=time.perf_counter()-t))
                    if (i+1)%50==0:
                        write(a.output/'progress.json',dict(completed=i+1,total=len(frames)))
                        print(a.dataset,a.encoder,i+1,'/',len(frames),flush=True)
                mapper.accum_semantic_voxels()
                mapper.save(a.output/'map.pt')
            manifest['status']='querying';write(a.output/'manifest.json',manifest)
            text=enc.encode_labels(list(classes))
            indices=[];confidences=[]
            # Official function denoises PER CHUNK. Preserve its exact100k
            # boundaries, not a global-max approximation or plain argmax.
            for begin in range(0,len(mapper.global_vox_xyz),settings['query_chunk_size']):
                feat=mapper.global_vox_feat[begin:begin+settings['query_chunk_size']]
                aligned=enc.align_spatial_features_with_language(feat[:,:,None,None]).squeeze(-1).squeeze(-1)
                predicted=eval_utils.compute_semseg_preds(aligned,text,.5,.1,100000)
                indices.append(predicted.cpu().numpy())
                if full_job:
                    similarity=eval_utils.utils.compute_cos_sim(text,aligned,softmax=True)
                    confidence=similarity.gather(1,(predicted-1).clamp(min=0)[:,None]).squeeze(1)
                    confidences.append(torch.where(predicted>0,confidence,0).cpu().numpy())
            indices=np.concatenate(indices)
            labels=np.zeros(len(indices),np.uint16);valid=indices>0;labels[valid]=raw_ids[indices[valid]-1]
            xyz=mapper.global_vox_xyz.cpu().numpy().astype(np.float32)
            fields=dict(xyz=xyz,labels=labels)
            if full_job:fields['confidence']=np.concatenate(confidences).astype(np.float32)
            np.savez_compressed(a.output/'surface.npz',**fields)
        write(a.output/'timing.json',timing)
        manifest.update(status='complete',surface=record(a.output/'surface.npz'),surface_points=len(xyz),wall_s=time.perf_counter()-started_all,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_vram_bytes=torch.cuda.max_memory_allocated(),smoke=bool(a.smoke_frames))
    except BaseException as exc:
        manifest.update(status='failed');manifest['failures'].append(dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        write(a.output/'manifest.json',manifest)


if __name__ == '__main__':
    main()
