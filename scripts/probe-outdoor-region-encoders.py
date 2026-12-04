#!/usr/bin/env python3
"""Fixed three-scene frontend gate. No geometry rerun, no GT during encoding."""
import argparse
from pathlib import Path
import json
import os
import time
import hashlib
import subprocess

import numpy as np


def evaluate_saved(a,data,ids,shape,manifest):
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.evaluation.semantic_kitti import _confusion,semantic_metrics_from_confusion
    rows=manifest['frames']
    # GT is loaded only after every image has been encoded and persisted.
    cm=np.zeros((len(ids)+1,len(ids)+1),np.int64);window_cache={}
    tartan_gt={f.frame_id:f for f in data} if a.dataset=='tartanground' else {}
    def remap(values):
        out=np.zeros(values.shape,np.uint16)
        for i,raw in enumerate(ids,1):out[values==raw]=i
        return out
    from gmmapro.evaluation.outdoor_queries import _pixels,kitti360_packet
    for row in rows:
        fid=row['frame_id']
        with np.load(a.output/f'{fid:06d}.npz') as z:prediction=z['labels']
        if a.dataset=='tartanground':
            f=tartan_gt[fid]
            yy,xx=np.indices(f.depth_m.shape,dtype=np.float64)
            range_m=f.depth_m*np.sqrt(1+((xx-f.intrinsics[0,2])/f.intrinsics[0,0])**2+((yy-f.intrinsics[1,2])/f.intrinsics[1,1])**2)
            valid=np.isfinite(range_m)&(f.depth_m>0)&(range_m<=80)&(f.ground_truth_labels>0)
            gt=remap(f.ground_truth_labels[valid]);pred=remap(prediction[valid])
            query_source=[record(data._image_path(fid,'seg','_seg.png')),record(data._image_path(fid,'depth','_depth.png'))]
        else:
            if a.dataset=='semantickitti':
                qpath=Path('/runs/outdoor-common-canonical-dev100-r2/queries')/f'{fid:06d}.npz'
                with np.load(qpath) as z:q={k:z[k] for k in z.files}
                camera=data.scan_camera_points(data.read_scan(fid));query_source=[record(qpath)]
            else:
                q,meta=kitti360_packet(data,fid,window_cache=window_cache)
                pose=data._world_from_camera[fid];camera=(q['query_xyz']-pose[:3,3])@pose[:3,:3]
                query_source=meta['sources']
            pixels,inside=_pixels(camera,data.intrinsics,shape)
            valid=q['observed_mask']&q['static_mask']&(q['ranges_m']<=80)&inside
            gt=remap(q['gt_semantic_raw'][valid]);pred=remap(prediction.ravel()[pixels[valid]])
        row['query_sources']=query_source
        row['gt_and_prediction_hash']=hashlib.sha256(gt.tobytes()+pred.tobytes()).hexdigest()
        row['gt_hash']=hashlib.sha256(gt.tobytes()).hexdigest()
        row['query_selection_hash']=hashlib.sha256(np.flatnonzero(valid).astype(np.int64).tobytes()).hexdigest()
        row['points']=int((gt>0).sum())
        cm+=_confusion(pred,gt,tuple(range(1,len(ids)+1)))
    metrics=semantic_metrics_from_confusion(cm,class_count=len(ids))
    metrics['fixed_taxonomy_miou']=float(np.mean(metrics['class_iou']))
    manifest.update(status='complete',frames=rows,metrics=metrics,
        evaluation_contract='frontend-native-taxonomy-v2: observed static LiDAR queries or valid Tartan RGB-D pixels; Euclidean sensor range<=80m',
        latency_mean_s=float(np.mean([r['latency_s'] for r in rows])),
        latency_after_first_mean_s=float(np.mean([r['latency_s'] for r in rows[1:]])),
        scene_bootstrap95=None,reason='one development scene per distinct dataset; do not pool denominators')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=('semantickitti','kitti360','tartanground'),required=True)
    p.add_argument('--encoder',choices=('dense_b32','shared_b16','siglip'),required=True)
    p.add_argument('--proposals',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--evaluate-only',action='store_true')
    a=p.parse_args()
    if a.output.exists() and not a.evaluate_only:raise FileExistsError(a.output)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    import torch,cv2
    from gmmapro.outdoor.proposals import load_proposal_frame
    from gmmapro.outdoor.semantic_map import SemanticFrame
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.outdoor.segmentation import ProposalCLIPSemanticProvider
    from gmmapro.evaluation.semantic_kitti import _confusion,semantic_metrics_from_confusion,OFFICIAL_CLASS_NAMES
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    if a.dataset=='semantickitti':
        from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
        data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,end=100,step=10,max_depth_m=80.))
        names=tuple(OFFICIAL_CLASS_NAMES[1:]);ids=(10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81)
        image_path=data.image_path;shape=data.image_size;sequence='08'
    elif a.dataset=='kitti360':
        from gmmapro.outdoor.kitti360 import Kitti360Dataset,Kitti360DatasetConfig
        data=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),sequence=0,end=243,step=11,max_depth_m=80.))
        names=('road','sidewalk','building','wall','fence','pole','traffic light','traffic sign','vegetation','terrain','sky','person','rider','car','truck','bus','train','motorcycle','bicycle')
        ids=(7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33)
        image_path=data._image_path;shape=data.image_size;sequence='0000'
    else:
        from gmmapro.outdoor.tartanground import TartanGroundDataset,TartanGroundDatasetConfig
        data=TartanGroundDataset(TartanGroundDatasetConfig(Path('/data/datasets/tartanground'),scene='Downtown',end=1100,step=110,max_depth_m=80.))
        names=data.class_names[1:];ids=tuple(range(1,len(names)+1))
        image_path=lambda f:data._image_path(f,'image','.png')
        shape=(480,640);sequence='Downtown/P0000'
    frames=list(data.selected_indices())[:10]
    prompts=[n.replace('-',' ') if n!='trunk' else 'tree trunk' for n in names]
    if a.evaluate_only:
        path=a.output/'manifest.json'
        manifest=json.loads(path.read_text())
        if manifest['dataset']!=a.dataset or manifest['encoder']!=a.encoder or manifest['selected_frames']!=frames:
            raise ValueError('cannot change frozen probe when resuming evaluation')
        for row in manifest['frames']:
            if record(row['output']['path'])['sha256']!=row['output']['sha256']:
                raise ValueError('prediction changed since encoding')
        manifest.setdefault('failure_history',[]).extend(manifest['failures'])
        manifest['failures']=[]
        manifest['evaluation_source']=record(__file__)
        try:
            evaluate_saved(a,data,ids,shape,manifest)
        except BaseException as exc:
            manifest.update(status='failed',failures=[dict(type=type(exc).__name__,message=str(exc))])
            raise
        finally:
            path.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        return
    a.output.mkdir(parents=True)
    manifest=dict(schema='outdoor-region-encoder-probe-v1',dataset=a.dataset,sequence=sequence,
        selected_frames=frames,encoder=a.encoder,target_names=list(names),target_ids=list(ids),prompts=prompts,
        gpu=a.gpu,gpu_name=torch.cuda.get_device_name(),seed=0,gt_used_in_encoding=False,failures=[],
        stage='frontend only, not 3D map or full-system comparison',region_limit=48,
        overlap='highest proposal quality, deterministic proposal index tie; no model confidence threshold',
        descriptor='one masked crop for SigLIP, not OVI six-crop; full-frame fractional masks for B32/B16',
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source=record(__file__),status='running')
    def publish():
        (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    publish()
    try:
        start=time.perf_counter()
        if a.encoder=='siglip':
            from gmmapro.outdoor.siglip_regions import SigLIPRegionEncoder
            encoder=SigLIPRegionEncoder(prompts)
            manifest['model']=encoder.provenance
        else:
            shared=a.encoder=='shared_b16'
            encoder=ProposalCLIPSemanticProvider(prompts,a.proposals,ids,device='cuda',retain_region_class_scores=True,
                region_descriptor_provider='native_shared_naclip' if shared else 'dense_mask_naclip_reduced_kk_gaussian_v1',
                dense_local_completion=shared,local_encoder_provider='native_naclip',
                local_encoder_checkpoint='/checkpoints/CLIP/ViT-B-16.pt',local_encoder_sliding=shared)
            manifest['model']=encoder.feature_provenance
        torch.cuda.synchronize();manifest['initialization_s']=time.perf_counter()-start
        rows=[]
        for fid in frames:
            rgb=cv2.cvtColor(cv2.imread(str(image_path(fid))),cv2.COLOR_BGR2RGB)
            if rgb.shape[:2]!=shape:rgb=cv2.resize(rgb,(shape[1],shape[0]))
            start=time.perf_counter()
            proposals=load_proposal_frame(a.proposals/f'{fid:06d}.npz',image_shape=shape)
            masks=proposals.masks;areas=masks.reshape(len(masks),-1).sum(1) if len(masks) else np.empty(0)
            order=sorted(np.flatnonzero(areas>0).tolist(),key=lambda i:(-float(proposals.scores[i]),int(areas[i]),i))[:48]
            labels=np.zeros(shape,np.uint16);priority=np.full(shape,-1.,np.float32)
            if a.encoder=='siglip':
                features,kept=encoder.encode_regions(rgb,masks[order])
                with torch.inference_mode():classes=(features@encoder.text.T).argmax(1).cpu().numpy()
                assignments=[(order[int(k)],int(ids[c])) for k,c in zip(kept,classes)]
            else:
                dummy=SemanticFrame(fid,rgb,np.ones(shape,np.float32),np.eye(4),np.eye(3))
                encoder.predict(dummy)
                assignments=[(r.entity_id-1,int(ids[int(np.argmax(r.class_logits))])) for r in encoder.last_region_class_evidence]
            for index,label in assignments:
                update=masks[index] & (float(proposals.scores[index])>priority)
                labels[update]=label;priority[update]=float(proposals.scores[index])
            torch.cuda.synchronize();latency=time.perf_counter()-start
            target=a.output/f'{fid:06d}.npz'
            np.savez_compressed(target,labels=labels,confidence=np.maximum(priority,0))
            rows.append(dict(frame_id=fid,latency_s=latency,regions=len(assignments),output=record(target),
                rgb=record(image_path(fid)),proposals=record(a.proposals/f'{fid:06d}.npz')))
        manifest['frames']=rows;manifest['peak_torch_vram_bytes']=torch.cuda.max_memory_allocated()
        evaluate_saved(a,data,ids,shape,manifest)
    except BaseException as exc:
        manifest.update(status='failed',failures=[dict(type=type(exc).__name__,message=str(exc))]);raise
    finally:publish()
    print(a.dataset,a.encoder,manifest['metrics']['fixed_taxonomy_miou'],manifest['latency_mean_s'],flush=True)


if __name__=='__main__':main()
