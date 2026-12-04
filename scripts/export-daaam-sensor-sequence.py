#!/usr/bin/env python3
"""Export sensor-only registered frames to the official DAAAM image loader."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['kitti360', 'semantickitti', 'tartanground'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-fps', type=float, required=True,
                   help='Declared source timebase; never silently assume consecutive sampled frames are 30 Hz')
    p.add_argument('--smoke-frames', type=int, choices=[0, 2], default=0)
    p.add_argument('--stereo-input', type=Path, help='Existing complete FindAnything input.json with hashed stereo depth; separate sensor adaptation')
    a = p.parse_args()
    if not np.isfinite(a.source_fps) or a.source_fps <= 0:
        raise ValueError('Invalid declared source FPS')
    if a.output.exists():
        raise FileExistsError(a.output)
    adapter = UnifiedCandidateAdapter(a.dataset, 'U7', a.output, 'cpu', a.smoke_frames)
    data = adapter.make_dataset(None)
    stereo_rows = {}
    if a.stereo_input:
        stereo = json.loads(a.stereo_input.read_text())
        if stereo['status'] != 'complete' or stereo.get('gt_semantics_instances_accessed') is not False:
            raise ValueError('Complete sensor-only stereo input required')
        if stereo['depth_format'] != 'float32-le-metric-z-invalid-zero':
            raise ValueError('Metric camera-Z depth required')
        if not (stereo.get('stereo_manifest') or stereo.get('stereo_cache_provenance')):
            raise ValueError('Verified stereo provenance required, not arbitrary depth replacement')
        stereo_rows = {r['frame_id']: r for r in stereo['frames']}
        if not set(adapter.selected).issubset(stereo_rows):
            raise ValueError('Missing stereo frames')
    # DAAAM's stock loader uses idx/fps. Preserve explicit original timestamps
    # for our transport adapter when posed KITTI frames have irregular gaps.
    gaps = np.diff(adapter.selected)
    step = int(gaps[0]) if len(gaps) else int(adapter.scope['step'])
    uniform = not len(gaps) or bool(np.all(gaps == step))
    for sub in ('rgb', 'depth', 'pose'):
        (a.output / sub).mkdir(parents=True)
    rows = []; poses = []
    for idx, f in enumerate(data):
        if f.ground_truth_labels is not None:
            raise ValueError('Ground truth must not enter sensor export')
        rgb = a.output / 'rgb' / f'{idx:06d}.png'
        depth = a.output / 'depth' / f'{idx:06d}.npy'
        if not cv2.imwrite(str(rgb), cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR)):
            raise IOError(rgb)
        depth_value = np.asarray(f.depth_m, dtype=np.float32)
        stereo_record = None
        if stereo_rows:
            sr = stereo_rows[f.frame_id]
            for key in ('rgb', 'depth'):
                if record(Path(sr[key]['path']))['sha256'] != sr[key]['sha256']:
                    raise ValueError('Stereo source changed: ' + key)
            original_rgb = cv2.cvtColor(cv2.imread(sr['rgb']['path']), cv2.COLOR_BGR2RGB)
            if not np.array_equal(original_rgb, f.rgb):
                raise ValueError('Stereo RGB differs from selected sensor frame')
            if not np.allclose(np.asarray(sr['world_from_camera']).reshape(4, 4), f.world_from_camera, atol=2e-6, rtol=0.):
                raise ValueError('Stereo camera pose differs')
            depth_value = np.fromfile(sr['depth']['path'], dtype='<f4').reshape(depth_value.shape)
            stereo_record = sr['depth']
        np.save(depth, depth_value)
        poses.append(np.asarray(f.world_from_camera).reshape(16))
        if not idx:
            camera = dict(width=f.rgb.shape[1], height=f.rgb.shape[0],
                          intrinsics=np.asarray(f.intrinsics).tolist(), distortion=[0.] * 5)
            (a.output / 'camera_info.json').write_text(json.dumps(camera, indent=2) + '\n')
        rows.append(dict(index=idx, original_frame_id=int(f.frame_id), timestamp_seconds=(f.frame_id - adapter.selected[0]) / a.source_fps,
                         rgb=record(rgb), depth=record(depth), stereo_depth_source=stereo_record))
    np.savetxt(a.output / 'pose/poses.txt', np.asarray(poses), fmt='%.12g')
    manifest = dict(status='complete', dataset=a.dataset, frames=rows, gt_used=False,
                    selected_frames=adapter.selected, source_fps=a.source_fps, selected_fps=a.source_fps / step,
                    uniform_selected_timebase=uniform, explicit_timestamps_required=not uniform,
                    original_frame_id_offset=adapter.selected[0], smoke_frames=a.smoke_frames,
                    loader='Official DAAAM ImageSequenceDataset; 16-value row-major poses (code, not docstring)',
                    depth_scale=1., pose=record(a.output / 'pose/poses.txt'),
                    camera=record(a.output / 'camera_info.json'), source=record(Path(__file__)),
                    condition='Sensor export only. Native DAAAM depth cap/config and declared timebase must be reported independently.')
    if a.stereo_input:
        manifest.update(stereo_input=record(a.stereo_input),
                        condition='Dense stereo sensor adaptation: reused user-approved FoundationStereo-Small depth, same RGB/pose/frame list. Not a controlled map-backend ablation or paper DAAAM sensor reproduction.')
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(status='complete', frames=len(rows), output=str(a.output))))


if __name__ == '__main__':
    main()
