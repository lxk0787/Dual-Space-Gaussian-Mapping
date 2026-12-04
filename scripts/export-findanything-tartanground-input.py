#!/usr/bin/env python3
"""Export a registered TartanGround sensor trajectory without reading label images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from gmmapro.outdoor import TartanGroundDataset, TartanGroundDatasetConfig
from gmmapro.outdoor.findanything_gt_input import build_configs, opencv_yaml, record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scene', default='Downtown')
    p.add_argument('--dataset-root',type=Path,default=Path('/data/datasets/tartanground'))
    p.add_argument('--end',type=int,help='Explicit complete raw trajectory length for newly registered scenes')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    end=a.end if a.end is not None else {'Downtown':1125,'ConstructionSite':621,'AbandonedCable':1587}[a.scene]
    data = TartanGroundDataset(TartanGroundDatasetConfig(root=a.dataset_root,
        scene=a.scene, sequence='P0000', start=0, end=end, step=11,
        max_depth_m=100., output_resolution=(480, 640)))
    ids = list(data.selected_indices())
    if len(data._poses)!=end or ids != list(range(0, end, 11)):
        raise ValueError('complete registered TartanGround trajectory required')
    camera_template = Path('/data/external/OKVIS2-X/config/replica/okvis2.yaml')
    mapping_template = Path('/data/external/OKVIS2-X/config/vbr/se2-driving.yaml')
    camera, mapping = build_configs(camera_template, mapping_template, data.intrinsics, (480, 640), 100.)
    a.output.mkdir(parents=True)
    (a.output/'rgb').mkdir()
    (a.output/'depth').mkdir()
    info = dict(schema='findanything-gt-rgbd-v1', status='preparing', seed=0,
        sequence=0, dataset='TartanGround', scene=a.scene, trajectory='Data_omni/P0000',
        coordinate_frame='rayfronts_rdf_world', depth_format='float32-le-metric-z-invalid-zero',
        max_depth_m=100., gt_semantics_instances_accessed=False, frames=[], failures=[],
        timestamp_note='No recorded wall timestamps consumed; monotonically increasing frame_id-derived 10Hz adapter clock; not measured runtime',
        sources=[record(data.pose_path), record(camera_template), record(mapping_template)],
        exporter=record(__file__), adaptation='Sensor GT pose/RGB-D adapter; official native object mapping and eSAM/CLIP; not SLAM reproduction')
    try:
        # Deliberately do not call dataset iterator: that iterator exposes GT semantic images.
        for fid in ids:
            rgb_source = data._image_path(fid, 'image', '.png')
            depth_source = data._image_path(fid, 'depth', '_depth.png')
            rgb = cv2.imread(str(rgb_source), cv2.IMREAD_COLOR)
            if rgb is None:
                raise FileNotFoundError(rgb_source)
            rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
            depth = cv2.resize(data._decode_depth(depth_source), (640, 480), interpolation=cv2.INTER_NEAREST)
            depth[~np.isfinite(depth) | (depth <= 0) | (depth > 100)] = 0
            rgb_path = a.output/'rgb'/f'{fid:06d}.png'
            depth_path = a.output/'depth'/f'{fid:06d}.f32'
            if not cv2.imwrite(str(rgb_path), rgb):
                raise RuntimeError('RGB write failed')
            np.asarray(depth, dtype='<f4').tofile(depth_path)
            info['frames'].append(dict(frame_id=fid, timestamp_ns=str((fid+1)*100000000),
                world_from_camera=data._poses[fid].ravel().tolist(), rgb_path=str(rgb_path.resolve()),
                depth_path=str(depth_path.resolve()), rgb=record(rgb_path), depth=record(depth_path),
                sensor_depth=record(depth_source), sensor_rgb=record(rgb_source)))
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
