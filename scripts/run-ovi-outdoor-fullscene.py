#!/usr/bin/env python3
"""Run frozen OVI sparse-depth adaptation on a verified complete dev scene."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[1]
OVI = ROOT / 'third_party/OVI-MAP'


def validate_frames(source, scene):
    ids = source['source_frame_ids']
    if source['semantic_or_instance_ground_truth_exported'] is not False:
        raise ValueError('sensor-only input required')
    expected = {'seq08': 4071, 'seq0000': 955}[scene]
    if len(ids) != expected or ids != sorted(set(ids)):
        raise ValueError('complete unique ordered registered scene required')
    if source['dense_ovi_indices'] != list(range(expected)):
        raise ValueError('OVI indices must enumerate all source frames')
    if scene == 'seq08' and ids != list(range(4071)):
        raise ValueError('SemanticKITTI complete seq08 required')
    if scene == 'seq0000':
        ref = json.loads(Path('/runs/kitti360-v22-public9/seq0000/seed-0/manifest.json').read_text())
        if ids != ref['selected_frames']:
            raise ValueError('KITTI source frames differ from frozen full v22')
    return expected


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache-root', type=Path, required=True)
    p.add_argument('--cropformer-cache', type=Path, required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--full-job',type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    source_path = a.cache_root / a.scene / 'ovi_adapter_manifest.json'
    source = json.loads(source_path.read_text())
    job=json.loads(a.full_job.read_text()) if a.full_job else None
    if job:
        if source['semantic_or_instance_ground_truth_exported'] or source['source_frame_ids']!=job['selected_frames']:
            raise ValueError('frozen input job mismatch')
        count=len(job['selected_frames'])
        if source['dense_ovi_indices']!=list(range(count)):raise ValueError('non-dense OVI input index')
    else:count = validate_frames(source, a.scene)
    masks_path = a.cropformer_cache / 'cropformer_manifest.json'
    masks = json.loads(masks_path.read_text())
    if [r['frame_id'] for r in masks['records']] != list(range(count)):
        raise ValueError('incomplete CropFormer cache')
    for r in masks['records']:
        if record(r['output'])['sha256'] != r['sha256']:
            raise ValueError('changed CropFormer cache')
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(a.gpu),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='6', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH'] = os.pathsep.join(map(str, (ROOT/'src', OVI, OVI/'scripts', OVI/'mapping_ros_ws/devel/lib')))
    command = [sys.executable, str(OVI/'scripts/panoptic_mapping_.py'),
        '--dataset','scannet_nyu','--task','Nyu40','--scene_num',a.scene,
        '--data_folder',str(a.cache_root.resolve()),'--result_folder',str(a.output.resolve()),
        '--start','0','--end',str(count),'--step','1','--data_association','2',
        '--inst_association','4','--seg_graph_confidence','3','--use_temp_panoptics',
        '--temp_panoptics_folder',str(a.cropformer_cache.resolve()),'--num_threads','6',
        '--map_backend','ovi_tsdf','--entity_geometry_source','cropformer_sparse_depth',
        '--depth_scale','100','--raycast_max_depth_m','80','--tsdf_max_ray_length_m','80',
        '--tsdf_voxel_size_m','0.2','--visible_area_threshold_pixels','256',
        '--view_bbox_voxel_m','0.2','--vlm_name','siglip-l-16-384','--seed',str(job['seed'] if job else 0),'--deterministic']
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'],text=True)
    a.output.mkdir(parents=True)
    manifest = dict(status='running', scene=a.scene, selected_frames=source['source_frame_ids'],
        source=record(source_path), masks=record(masks_path), command=command, gpu_state=gpu,
        integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        ovi_commit=subprocess.check_output(['git','-C',str(OVI),'rev-parse','HEAD'],text=True).strip(),
        script=record(__file__), failures=[], seed=job['seed'] if job else 0)
    path = a.output/'fullscene_manifest.json'
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    start = time.monotonic()
    try:
        with (a.output/'mapping.log').open('w') as log:
            done = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        manifest['returncode'] = done.returncode
        if done.returncode:
            raise RuntimeError('OVI mapping failed; see mapping.log')
        if not (a.output/'cropformer_inst'/f'instance_mesh_{count}.ply').is_file():
            raise RuntimeError('missing final full-scene OVI mesh')
        manifest['status'] = 'mapped'
    except Exception as exc:
        manifest.update(status='failed',failures=[dict(type=type(exc).__name__,message=str(exc))])
        raise
    finally:
        manifest['mapping_command_wall_s'] = time.monotonic()-start
        path.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()
