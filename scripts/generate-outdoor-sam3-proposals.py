#!/usr/bin/env python3
"""Frozen SAM3-PVS fixed-grid frontend; sensor list reused, masks never reused."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--dataset', choices=('kitti360','semantickitti','tartanground'),
                   help='Required for legacy reference manifests lacking dataset metadata')
    p.add_argument('--smoke-frames', type=int, choices=(0, 2), default=0)
    p.add_argument('--config', type=Path, default=ROOT/'configs/benchmark/outdoor_u7_sam3_frontend_v1.json')
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    import numpy as np
    import torch
    from PIL import Image
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.outdoor.proposals import OutdoorProposalConfig, select_overlapping_proposals, save_proposal_frame
    from gmmapro.outdoor.sam3_frontend import fixed_point_grid, best_prompt_masks, mask_boxes
    cfg = json.loads(a.config.read_text())
    ref = json.loads((a.reference_cache/'manifest.json').read_text())
    dataset=a.dataset or ref.get('dataset')
    if dataset is None or (ref.get('dataset') is not None and dataset != ref['dataset']):
        raise ValueError('explicit dataset required and must match reference metadata')
    if ref['status'] != 'complete' or ref['gt_used'] or ref['semantic_labels_used'] or ref['failures']:
        raise ValueError('reference sensor list is not a validated complete cache')
    ids = ref['selected_frames'][:a.smoke_frames] if a.smoke_frames else ref['selected_frames']
    if [r['frame_id'] for r in ref['frames']] != ref['selected_frames']:
        raise ValueError('reference sensor order mismatch')
    output_shape=ref.get('output_shape')
    if output_shape is None:
        # Legacy sensor cache stores raster dimensions only in each NPZ header.
        # Read shape, never use old predicted masks as SAM3 prompts.
        first=a.reference_cache/f'{ids[0]:06d}.npz'
        if record(first)!=ref['frames'][0]['output']:
            raise ValueError('reference raster metadata bytes changed')
        with np.load(first,allow_pickle=False) as packed:
            output_shape=packed['mask_shape'][1:].tolist()
    revision = subprocess.check_output(['git','-C',cfg['upstream_root'],'rev-parse','HEAD'], text=True).strip()
    if revision != cfg['upstream_commit']: raise ValueError('SAM3 upstream revision mismatch')
    checkpoint = record(cfg['checkpoint'])
    if checkpoint['sha256'] != cfg['checkpoint_sha256']: raise ValueError('checkpoint SHA mismatch')
    sys.path.insert(0,cfg['upstream_root'])
    a.output.mkdir(parents=True)
    manifest = dict(schema=cfg['schema'], status='initializing', config=cfg, argv=sys.argv,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source=record(__file__),checkpoint=checkpoint,upstream_commit=revision,
        reference_sensor_manifest=record(a.reference_cache/'manifest.json'),
        selected_frames=ids,frames=[],failures=[],gt_used=False,semantic_labels_used=False,
        dataset=dataset,scene=ref.get('scene',8 if dataset=='semantickitti' else 0),output_shape=output_shape,seed=cfg['seed'],
        prompt_strategy=cfg['prompt_strategy'],gpu=a.gpu,torch=torch.__version__,python=sys.version,
        device_name=torch.cuda.get_device_name(0),frontend_only=True)
    def publish():
        temp=a.output/'manifest.tmp'
        temp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        temp.replace(a.output/'manifest.json')
    publish()
    try:
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        torch.set_num_threads(4)
        np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        capture=io.StringIO()
        begin=time.perf_counter()
        with contextlib.redirect_stdout(capture):
            model=build_sam3_image_model(checkpoint_path=cfg['checkpoint'],load_from_HF=False,
                enable_inst_interactivity=True,compile=False,device='cuda')
        manifest['load_log']=capture.getvalue()
        if 'missing_keys=' in manifest['load_log']:
            raise RuntimeError('SAM3 official loader reported missing keys; refusing random-weight inference')
        processor=Sam3Processor(model,resolution=cfg['resolution'],device='cuda')
        manifest['load_seconds']=time.perf_counter()-begin
        manifest['parameters']=sum(p.numel() for p in model.parameters())
        height,width=output_shape
        points=fixed_point_grid(height,width,cfg['grid_rows'],cfg['grid_columns'])
        batch=cfg['prompt_batch_size']
        def infer(image):
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                state=processor.set_image(image)
                masks,scores=[],[]
                for start in range(0,len(points),batch):
                    coords=points[start:start+batch]
                    out=model.predict_inst(state,point_coords=coords,point_labels=np.ones(coords.shape[:2],np.int32),multimask_output=True)
                    m,s=best_prompt_masks(out[0],out[1],height,width)
                    masks.append(m);scores.append(s)
                return np.concatenate(masks),np.concatenate(scores)
        warm=time.perf_counter()
        infer(Image.new('RGB',(width,height)))
        torch.cuda.synchronize()
        manifest['warmup_seconds']=time.perf_counter()-warm
        torch.cuda.reset_peak_memory_stats()
        manifest['status']='running';publish()
        selection=OutdoorProposalConfig(**cfg['proposal_selection'])
        for row in ref['frames'][:len(ids)]:
            rgb=Path(row['rgb']['path'])
            if record(rgb)!=row['rgb']: raise ValueError('sensor image bytes changed')
            # Match existing FastSAM RGB resize using OpenCV, not PIL's different filter.
            import cv2
            raw=cv2.imread(str(rgb))
            if raw is None: raise FileNotFoundError(rgb)
            if raw.shape[:2]!=(height,width): raw=cv2.resize(raw,(width,height),interpolation=cv2.INTER_LINEAR)
            image=Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB))
            begin=time.perf_counter()
            masks,scores=infer(image);torch.cuda.synchronize()
            network_s=time.perf_counter()-begin
            selected=select_overlapping_proposals(masks,scores,mask_boxes(masks),None,selection,
                source='SAM3-PVS fixed point grid, no text/GT; '+revision)
            output=a.output/f'{row["frame_id"]:06d}.npz'
            save_proposal_frame(output,selected)
            manifest['frames'].append(dict(frame_id=row['frame_id'],rgb=row['rgb'],output=record(output),
                raw_masks=len(masks),cached_masks=len(selected.masks),network_s=network_s,
                processing_and_write_s=time.perf_counter()-begin))
            if len(manifest['frames'])%25==0:
                publish();print(json.dumps(dict(frames=len(manifest['frames']),total=len(ids),last_s=network_s)),flush=True)
        manifest.update(status='smoke_complete' if a.smoke_frames else 'complete',peak_vram_bytes=torch.cuda.max_memory_allocated())
    except BaseException as error:
        manifest.update(status='failed',failures=[dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())])
        raise
    finally: publish()


if __name__=='__main__': main()
