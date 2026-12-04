#!/usr/bin/env python3
"""Frozen indoor RayFronts-family baseline worker, with GT-free map creation.

Map uses official released encoders and SemanticVoxelMap. OVI-8/18 and RF-12
are distinct frame protocols. GT is accessed only in the scoring stage.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RF = Path('/data/external/RayFronts')


def bounded_cosine(original, torch, point_limit=8192):
    """Bound broadcast GEMM scratch, NOT the 100k prompt-denoising window.

    The official scorer still sees all 100k points before its class max.
    Each output row is an independent cosine; no approximation is introduced.
    """
    def compute(vec1,vec2,softmax=False):
        if len(vec2)<=point_limit:return original(vec1,vec2,softmax=softmax)
        return torch.cat([original(vec1,vec2[i:i+point_limit],softmax=softmax)
                          for i in range(0,len(vec2),point_limit)],dim=0)
    return compute


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--reuse-map', type=Path)
    parser.add_argument('--smoke-frames', type=int, default=0)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu),
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME='/checkpoints/torch-hub')
    if job['method'] == 'ConceptFusion':
        os.environ['HF_HOME'] = '/checkpoints/RayFronts/HF'
    sys.path[:0] = [str(ROOT/'src'), str(RF), str(RF/'scripts')]
    sys.modules['rerun'] = types.ModuleType('rerun')
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.evaluation.outdoor_full import write_json
    manifest = dict(status='starting', job=record(args.job), command=sys.argv, failures=[],
                    integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=RF,text=True).strip(),
                    upstream_dirty=subprocess.check_output(['git','status','--short','-uno'],cwd=RF,text=True),
                    source=record(__file__), seed=job['seed'], gpu=args.gpu,
                    scientific_scope='released RayFronts encoder + mapping implementation, not full original papers pipelines',
                    semantic_gt_used_for_mapping=False, native_instance_output=False)
    write_json(args.output/'manifest.json', manifest)
    started = time.perf_counter()
    try:
        import torch
        from rayfronts.mapping.semantic_voxel_map import SemanticVoxelMap
        import eval_utils
        eval_utils.utils.compute_cos_sim=bounded_cosine(eval_utils.utils.compute_cos_sim,torch)
        manifest['cosine_scratch_point_limit']=8192
        manifest['prompt_denoising_window']=100000
        seed=job['seed'];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        if job['dataset']=='replica':
            from rayfronts.datasets.replica import NiceReplicaDataset
            data=NiceReplicaDataset(job['data_root'],job['scene'],rgb_resolution=(480,640),depth_resolution=(480,640),frame_skip=job['step']-1)
        else:
            from rayfronts.datasets.scannet import ScanNetDataset
            data=ScanNetDataset(job['data_root'],job['scene'],rgb_resolution=(480,640),depth_resolution=(480,640),frame_skip=job['step']-1,load_semseg=False)
        if len(data._poses_4x4)<max(job['selected_frames'])+1:raise ValueError('incomplete source frames')
        paths=[]
        if job['method']=='NACLIP-3D':
            from rayfronts.image_encoders.naclip.naclip import NACLIPEncoder
            paths=[Path('/checkpoints/RayFronts/NACLIP/ViT-L-14-336px.pt')]
            encoder=NACLIPEncoder(model_version=str(paths[0]),gauss_std=7.,device='cuda')
        elif job['method']=='Trident-3D':
            from rayfronts.image_encoders.trident.trident import TridentEncoder
            original=torch.hub.load
            def cached(repo, model, *a, **kw):
                if repo=='facebookresearch/dino:main' and model=='dino_vitb16':
                    return original('/root/.cache/torch/hub/facebookresearch_dino_main',model,*a,source='local',**kw)
                return original(repo,model,*a,**kw)
            torch.hub.load=cached
            paths=[Path('/root/.cache/clip/ViT-L-14.pt'),Path('/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth'),Path('/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth')]
            try:encoder=TridentEncoder(device='cuda',clip_type='openai',model_type='ViT-L/14',vfm_model='dino',sam_model_type='vit_l',sam_ckpt=str(paths[-1]))
            finally:torch.hub.load=original
        elif job['method']=='ConceptFusion':
            from rayfronts.image_encoders.conceptfusion import ConceptFusionEncoder
            paths=[Path('/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth')]
            paths+=sorted(Path('/checkpoints/RayFronts/HF/hub/models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K/snapshots').glob('*/open_clip_pytorch_model.bin'))
            encoder=ConceptFusionEncoder(device='cuda',sam_model='vit_l',sam_model_path=str(paths[0]),open_clip_model='ViT-L-14',open_clip_pretrained_dataset='laion2b_s32b_b82k')
        else:raise ValueError('unregistered method')
        manifest.update(checkpoints=[record(p) for p in paths],software=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda),
                        gpu_state=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'],text=True))
        mapper=SemanticVoxelMap(data.intrinsics_3x3.to('cuda'),device='cuda',visualizer=None,encoder=encoder,feat_compressor=None,interp_mode='bilinear',max_pts_per_frame=-1,vox_size=.05,vox_accum_period=4,windowing=False)
        selected=job['selected_frames'][:args.smoke_frames] if args.smoke_frames else job['selected_frames']
        timing=[];skipped=[]
        with torch.inference_mode():
            if args.reuse_map:
                prior=json.loads((args.reuse_map.parent/'manifest.json').read_text())
                original_job=json.loads(Path(prior['job']['path']).read_text())
                keys=['dataset','scene','method','seed','selected_frames','input_hash']
                if prior['status']!='complete' or any(original_job[k]!=job[k] for k in keys):raise ValueError('incompatible feature map reuse')
                if prior['smoke']:raise ValueError('cannot reuse smoke map')
                mapper.load(args.reuse_map);manifest['reused_map']=record(args.reuse_map)
            else:
                for index,frame in enumerate(data):
                    if index>=len(selected):break
                    frame_id=index*job['step']
                    if frame_id!=selected[index]:raise ValueError('selected frame ordering differs')
                    if not torch.isfinite(frame['pose_4x4']).all():
                        skipped.append(frame_id);continue
                    t=time.perf_counter()
                    mapper.process_posed_rgbd(frame['rgb_img'][None].to('cuda'),frame['depth_img'][None].to('cuda'),frame['pose_4x4'][None].to('cuda'))
                    torch.cuda.synchronize();timing.append(dict(frame_id=frame_id,latency_s=time.perf_counter()-t))
                    if (index+1)%20==0:
                        write_json(args.output/'progress.json',dict(completed=index+1,total=len(selected)))
                        print(job['scene'],job['method'],index+1,'/',len(selected),flush=True)
                if len(timing)+len(skipped)!=len(selected):raise ValueError('incomplete iterator')
                mapper.accum_semantic_voxels();mapper.save(args.output/'map.pt')
            xyz=mapper.global_vox_xyz.cpu().numpy().astype(np.float32)
            exports={}
            for condition,vocab in job['vocabularies'].items():
                classes=vocab['names'];ids=np.asarray(vocab['ids'],np.uint16)
                # Released ConceptFusion indoor config uses literal prompts.
                text=encoder.encode_prompts(classes) if job['method']=='ConceptFusion' else encoder.encode_labels(classes)
                predictions=[];confidences=[]
                for begin in range(0,len(xyz),100000):
                    features=mapper.global_vox_feat[begin:begin+100000]
                    aligned=encoder.align_spatial_features_with_language(features[:,:,None,None]).squeeze(-1).squeeze(-1)
                    pred=eval_utils.compute_semseg_preds(aligned,text,.5,.1,100000)
                    similarity=eval_utils.utils.compute_cos_sim(text,aligned,softmax=True)
                    score=similarity.gather(1,(pred-1).clamp(min=0)[:,None]).squeeze(1)
                    predictions.append(pred.cpu().numpy());confidences.append(torch.where(pred>0,score,0).cpu().numpy())
                indices=np.concatenate(predictions);labels=np.zeros(len(xyz),np.uint16)
                valid=indices>0;labels[valid]=ids[indices[valid]-1]
                path=args.output/('surface_'+condition+'.npz')
                np.savez_compressed(path,xyz=xyz,labels=labels,confidence=np.concatenate(confidences).astype(np.float32))
                exports[condition]=record(path)
        write_json(args.output/'timing.json',timing)
        write_json(args.output/'resolved_config.json',dict(job,voxel_m=.05,vox_accum_period=4,rgb_resolution=[480,640],depth_resolution=[480,640],prediction_thresh=.1,prompt_denoising_thresh=.5,query_chunk_size=100000))
        manifest.update(status='complete',selected_frames=selected,invalid_pose_frames=skipped,smoke=bool(args.smoke_frames),exports=exports,
                        surface_points=len(xyz),wall_s=time.perf_counter()-started,
                        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_torch_vram_bytes=torch.cuda.max_memory_allocated(),
                        map=record(args.output/'map.pt') if not args.reuse_map else record(args.reuse_map))
    except BaseException as exc:
        manifest.update(status='failed');manifest['failures'].append(dict(type=type(exc).__name__,message=str(exc)));raise
    finally:write_json(args.output/'manifest.json',manifest)


if __name__=='__main__':main()
