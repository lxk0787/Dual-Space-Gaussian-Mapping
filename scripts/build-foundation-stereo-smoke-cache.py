#!/usr/bin/env python3
"""Bounded native-resolution official-model depth cache, sensor-only and pinned."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import cv2
import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import read_calibration
from gmmapro.outdoor.stereo_rectification import StereoPairRectification
from gmmapro.outdoor.foundation_stereo_runtime import load_offline_model


def validate_frame_scope(start, end, allow_full_sequence=False):
    if start < 0 or end <= start:
        raise ValueError("nonempty nonnegative frame range required")
    if end - start > 200 and not (allow_full_sequence and start == 0 and end == 4071):
        raise ValueError("long run requires explicit --allow-full-sequence and exact sequence-08 frames 0..4070")


def compatible_reuse_rows(path, manifest):
    """Reuse only hash-verified original-model depth, never unverified NPZs."""
    if path is None:
        return {}
    old = json.loads((path / 'manifest.json').read_text())
    if (old.get('status') != 'complete' or old.get('schema') != manifest['schema'] or
            old.get('gt_semantics_instances_accessed') is not False):
        raise ValueError('reuse cache must be complete sensor-only stereo-depth-cache-v1')
    if old.get('dataset','semantickitti') != manifest.get('dataset','semantickitti'):
        raise ValueError('reuse cache contract mismatch: dataset')
    for key in ('sequence', 'camera', 'depth_quantity', 'max_depth_m', 'upstream_commit'):
        if old.get(key) != manifest.get(key):
            raise ValueError(f'reuse cache contract mismatch: {key}')
    for key in ('cfg.yaml', 'model_best_bp2.pth'):
        if old['models'][key]['sha256'] != manifest['models'][key]['sha256']:
            raise ValueError(f'reuse model mismatch: {key}')
    for key in ('calibration', 'runtime_module'):
        if old[key]['sha256'] != manifest[key]['sha256']:
            raise ValueError(f'reuse execution contract mismatch: {key}')
    rows = {row['frame_id']: row for row in old['frames']}
    if len(rows) != len(old['frames']):
        raise ValueError('duplicate reuse frame IDs')
    return rows


def main(args):
    dataset_name = getattr(args, 'dataset', 'semantickitti')
    if dataset_name == 'semantickitti':
        validate_frame_scope(args.start, args.end, args.allow_full_sequence)
    if args.manifest_interval < 1:
        raise ValueError('manifest interval must be positive')
    selected = list(range(args.start, args.end))
    if dataset_name == 'kitti360':
        source = json.loads(Path('/runs/kitti360-v22-public9/seq0000/seed-0/manifest.json').read_text())
        selected = source['selected_frames']
        if len(selected) != 955 or (args.kitti360_frame_count == 955 and not args.allow_full_sequence):
            raise ValueError('KITTI360 full955 requires explicit full authorization')
        selected = selected[:args.kitti360_frame_count]
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest={"schema":"stereo-depth-cache-v1","status":"running","sequence":8,"camera":2,
        "selected_frames":selected,"frames":[],"failures":[],"gt_semantics_instances_accessed":False,
        "benchmark_metrics_valid":False,"depth_quantity":"camera_z_metres",
        "scope":"sensor-only FoundationStereo original forward; depth stage, not a complete FindAnything benchmark",
        "full_sequence_authorized":args.allow_full_sequence,
        "reused_frames":0,"inferred_frames":0,
        "started_utc":datetime.now(timezone.utc).isoformat(),"script":record(__file__),
        "argv":sys.argv,"python":sys.version,"max_depth_m":args.max_depth_m}
    manifest.update(dataset=dataset_name, sequence=0 if dataset_name=='kitti360' else 8,
                    camera=0 if dataset_name=='kitti360' else 2)
    def save():
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    save()
    try:
        gpu_state=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.used,utilization.gpu","--format=csv,noheader"],text=True)
        rows=[r.split(",") for r in gpu_state.splitlines()]
        uuid=next(r[1].strip() for r in rows if int(r[0])==args.gpu)
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=uuid,
                          HF_HUB_OFFLINE="1",XFORMERS_DISABLED="1")
        import torch
        torch.set_num_threads(4);cv2.setNumThreads(1)
        torch.manual_seed(0); np.random.seed(0)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        manifest.update(gpu_state=gpu_state,gpu_uuid=uuid,gpu_index=args.gpu,
            models={name:record(args.checkpoint/name) for name in ("cfg.yaml","model_best_bp2.pth")},
            upstream_commit=subprocess.check_output(["git","-C",str(args.upstream),"rev-parse","HEAD"],text=True).strip(),
            upstream_dirty=subprocess.check_output(["git","-C",str(args.upstream),"status","--porcelain"],text=True),
            runtime_module=record(Path(__file__).resolve().parents[1]/"src/gmmapro/outdoor/foundation_stereo_runtime.py"))
        save();start=time.perf_counter()
        model,config,load_info=load_offline_model(args.upstream,args.checkpoint)
        from omegaconf import OmegaConf
        manifest.update(load=load_info,model_config=OmegaConf.to_container(config,resolve=True),model_load_s=time.perf_counter()-start)
        model=model.cuda()
        from core.utils.utils import InputPadder
        save()
        seq=args.dataset_root/"dataset/sequences/08"
        if not seq.is_dir():seq=args.dataset_root/"sequences/08"
        calibration=(args.dataset_root/'calibration/perspective.txt' if dataset_name=='kitti360' else seq/'calib.txt')
        manifest["calibration"]=record(calibration)
        reuse_rows = compatible_reuse_rows(args.reuse_cache, manifest)
        manifest['reuse_cache'] = record(args.reuse_cache / 'manifest.json') if args.reuse_cache else None
        if dataset_name == 'kitti360':
            rows = dict(line.split(':',1) for line in calibration.read_text().splitlines() if ':' in line)
            projections = {k:np.fromstring(rows[v],sep=' ').reshape(3,4) for k,v in [('P2','P_rect_00'),('P3','P_rect_01')]}
        else:
            projections=read_calibration(calibration)
        rect=None
        for frame in selected:
            left_path=seq/f"image_2/{frame:06d}.png";right_path=args.right_dir/f"{frame:06d}.png"
            if dataset_name == 'kitti360':
                from gmmapro.outdoor.kitti360 import Kitti360Dataset
                roots=[args.dataset_root/'data_2d_raw/2013_05_28_drive_0000_sync',
                       args.dataset_root/'2013_05_28_drive_0000_sync']
                left_path=Kitti360Dataset._first_existing(*[r/'image_00/data_rect'/f'{frame:010d}.png' for r in roots])
                right_path=Kitti360Dataset._first_existing(*[r/'image_01/data_rect'/f'{frame:010d}.png' for r in roots])
            if dataset_name == 'semantickitti' and not right_path.is_file() and args.right_archive is not None:
                # Extract only the requested existing archive member. No full
                # dataset extraction or network request; never overwrite images.
                member=f"dataset/sequences/08/image_3/{frame:06d}.png"
                args.right_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(args.right_archive) as archive:
                    info=archive.getinfo(member)
                    if info.file_size > 10_000_000:
                        raise ValueError("unexpected stereo PNG size")
                    payload=archive.read(member)  # zip CRC is validated
                with right_path.open("xb") as stream: stream.write(payload)
            inputs={"left_image":record(left_path),"right_image":record(right_path)}
            left,right=cv2.imread(str(left_path)),cv2.imread(str(right_path))
            if left is None or right is None:raise ValueError("missing stereo image")
            if rect is None:
                rect=StereoPairRectification.from_projection(projections["P2"],projections["P3"],left.shape[:2])
                manifest.update(image_size=list(left.shape[:2]),rectification=rect.manifest(),stereo_calibration=asdict(rect.calibration))
            if frame in reuse_rows:
                row = reuse_rows[frame]
                for key in ('left_image', 'right_image'):
                    if row[key]['sha256'] != inputs[key]['sha256']:
                        raise ValueError(f'reuse RGB changed: {frame}/{key}')
                for key, suffix in (('depth', '.npy'), ('disparity', '_disparity.npy')):
                    origin = Path(row[key]['path'])
                    if record(origin)['sha256'] != row[key]['sha256']:
                        raise ValueError(f'reuse depth changed: {frame}/{key}')
                    shutil.copyfile(origin, args.output / f'{frame:06d}{suffix}')
                manifest['frames'].append(dict(row, **inputs,
                    depth=record(args.output / f'{frame:06d}.npy'),
                    disparity=record(args.output / f'{frame:06d}_disparity.npy'),
                    cached=True, source_inference_s=row['inference_s'], inference_s=0.))
                manifest['reused_frames'] += 1
                if len(manifest['frames']) % args.manifest_interval == 0:
                    save()
                continue
            l,r=rect.images(left,right)
            tensors=[torch.as_tensor(np.ascontiguousarray(image[:,:,::-1])).permute(2,0,1)[None].float().cuda() for image in (l,r)]
            padder=InputPadder(tensors[0].shape,divis_by=32,force_square=False)
            tensors=padder.pad(*tensors)
            torch.cuda.synchronize();start=time.perf_counter()
            with torch.inference_mode(),torch.autocast("cuda",enabled=True):
                disparity=model.forward(*tensors,iters=int(config.valid_iters),test_mode=True)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            disparity=padder.unpad(disparity.float()).cpu().numpy().reshape(left.shape[:2])
            rect_depth=rect.calibration.depth(disparity,remove_invisible=True)
            depth=rect.restore_depth(rect_depth,max_depth_m=args.max_depth_m)
            if not np.isfinite(depth).any():raise ValueError("all-invalid official disparity depth")
            np.save(args.output/f"{frame:06d}.npy",depth,allow_pickle=False)
            np.save(args.output/f"{frame:06d}_disparity.npy",disparity,allow_pickle=False)
            manifest["frames"].append(dict(frame_id=frame,depth=record(args.output/f"{frame:06d}.npy"),
                disparity=record(args.output/f"{frame:06d}_disparity.npy"),inference_s=elapsed,
                valid_fraction=float(np.isfinite(depth).mean()),valid_within_10m_fraction=float(np.mean(np.isfinite(depth)&(depth<=10))),
                peak_vram_bytes=torch.cuda.max_memory_allocated(),**inputs))
            manifest['inferred_frames'] += 1
            if record(left_path)!=inputs["left_image"] or record(right_path)!=inputs["right_image"]:raise ValueError("input changed")
            if len(manifest['frames']) % args.manifest_interval == 0:
                save()
        manifest["status"]="complete"
    except Exception as error:
        manifest.update(status="failed",failures=[{"type":type(error).__name__,"message":str(error)}]);raise
    finally:
        manifest["finished_utc"]=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps({"status":manifest["status"],"frames":manifest["frames"]},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('semantickitti','kitti360'),default='semantickitti')
    p.add_argument('--kitti360-frame-count',type=int,choices=(2,955),default=2)
    p.add_argument("--dataset-root",type=Path,default=Path("/data/datasets/semantic_kitti"))
    p.add_argument("--right-dir",type=Path,default=Path("/runs/findanything-stereo-preflight/right"))
    p.add_argument("--right-archive",type=Path,help="optional already downloaded color zip; extract only missing selected images")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--end",type=int,default=2)
    p.add_argument('--allow-full-sequence', action='store_true')
    p.add_argument('--reuse-cache', type=Path, help='Hash-verified completed original-model prefix; no network rerun for matching frames')
    p.add_argument('--manifest-interval', type=int, default=1)
    p.add_argument("--upstream",type=Path,default=Path("/data/external/FoundationStereo"))
    p.add_argument("--checkpoint",type=Path,default=Path("/checkpoints/FoundationStereo/11-33-40"))
    p.add_argument("--max-depth-m",type=float,default=80.)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    main(p.parse_args())
