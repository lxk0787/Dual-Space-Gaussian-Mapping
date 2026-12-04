#!/usr/bin/env python3
"""Native FindAnything input adapter for the frozen full KITTI360 LiDAR/RGB drive."""
import argparse
import json
from pathlib import Path
import numpy as np
from gmmapro.outdoor import Kitti360Dataset, Kitti360DatasetConfig
from gmmapro.outdoor.findanything_gt_input import build_configs, opencv_yaml, record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--depth-cache', type=Path, help='Verified complete FoundationStereo KITTI955 cache')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    data = Kitti360Dataset(Kitti360DatasetConfig(root=Path('/data/datasets/kitti360'),
        sequence=0, start=0, end=11468, step=11, max_depth_m=80.))
    reference = Path('/runs/kitti360-v22-public9/seq0000/seed-0/manifest.json')
    ids = list(data.selected_indices())
    if ids != json.loads(reference.read_text())['selected_frames'] or len(ids) != 955:
        raise ValueError('exact registered full KITTI3600000 required')
    stereo_rows = {}
    if a.depth_cache:
        stereo = json.loads((a.depth_cache/'manifest.json').read_text())
        if (stereo.get('dataset')!='kitti360' or stereo['status']!='complete' or
                stereo['selected_frames']!=ids or stereo['gt_semantics_instances_accessed'] or
                stereo['depth_quantity']!='camera_z_metres' or stereo['max_depth_m']!=80):
            raise ValueError('complete sensor-only metric KITTI955 stereo cache required')
        stereo_rows = {row['frame_id']:row for row in stereo['frames']}
        if sorted(stereo_rows)!=ids: raise ValueError('stereo frame rows mismatch')
    camera_template = Path('/data/external/OKVIS2-X/config/replica/okvis2.yaml')
    mapping_template = Path('/data/external/OKVIS2-X/config/vbr/se2-driving.yaml')
    camera, mapping = build_configs(camera_template, mapping_template, data.intrinsics, data.image_size, 80.)
    a.output.mkdir(parents=True)
    (a.output/'depth').mkdir()
    info = dict(schema='findanything-gt-rgbd-v1', status='preparing', seed=0,
        dataset='KITTI-360', sequence=0, coordinate_frame='kitti360_world',
        depth_format='float32-le-metric-z-invalid-zero', max_depth_m=80.,
        gt_semantics_instances_accessed=False, frames=[], failures=[],
        timestamp_note='Frame-ID-derived monotonic 10Hz adapter clock; original timestamps unavailable; not runtime timing',
        sources=[record(reference), record(camera_template), record(mapping_template),
                 *[record(p) for p in sorted(data.calibration_dir.glob('*.txt'))],
                 record(data.pose_dir/'cam0_to_world.txt')],
        exporter=record(__file__), adaptation='Official eSAM/CLIP and native object mapping; sparse camera-projected LiDAR sensor input shared with OVI/RayFronts, not stereo-depth or paper SLAM reproduction')
    if stereo_rows:
        info.update(depth_source='FoundationStereo original forward, native rectified stereo pairs',
            stereo_manifest=record(a.depth_cache/'manifest.json'),
            stereo_model_variant=stereo.get('model_config',{}).get('vit_size','unrecorded'),
            stereo_models=stereo.get('models',{}),
            adaptation='Official FoundationStereo/eSAM/CLIP and native object mapping; KITTI calibration/GT-pose adapter, not official paper SLAM reproduction')
    try:
        for f in data:
            if f.ground_truth_labels is not None:
                raise ValueError('GT must not enter mapping input')
            depth = np.asarray(f.depth_m, dtype='<f4').copy()
            if stereo_rows:
                row=stereo_rows[f.frame_id]
                if record(data._image_path(f.frame_id))['sha256']!=row['left_image']['sha256']:
                    raise ValueError('stereo left RGB mismatch')
                source=Path(row['depth']['path'])
                if record(source)['sha256']!=row['depth']['sha256']: raise ValueError('stereo depth changed')
                depth=np.asarray(np.load(source,allow_pickle=False),dtype='<f4').copy()
                if depth.shape!=f.depth_m.shape: raise ValueError('stereo depth shape mismatch')
            depth[~np.isfinite(depth) | (depth <= 0) | (depth > 80)] = 0
            path = a.output/'depth'/f'{f.frame_id:06d}.f32'
            depth.tofile(path)
            rgb = data._image_path(f.frame_id)
            info['frames'].append(dict(frame_id=int(f.frame_id), timestamp_ns=str((int(f.frame_id)+1)*100000000),
                world_from_camera=f.world_from_camera.ravel().tolist(), rgb_path=str(rgb.resolve()), depth_path=str(path.resolve()),
                rgb=record(rgb), lidar=record(data._velodyne_path(f.frame_id)), depth=record(path)))
        for name, cfg in [('camera.yaml', camera), ('mapping.yaml', mapping)]:
            (a.output/name).write_text(opencv_yaml(cfg))
        info.update(status='complete', selected_frame_count=len(ids),
            camera_config=record(a.output/'camera.yaml'), mapping_config=record(a.output/'mapping.yaml'))
    except Exception as exc:
        info.update(status='failed', failures=[dict(type=type(exc).__name__, message=str(exc))])
        raise
    finally:
        (a.output/'input.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=info['status'], frames=len(ids))))


if __name__ == '__main__':
    main()
