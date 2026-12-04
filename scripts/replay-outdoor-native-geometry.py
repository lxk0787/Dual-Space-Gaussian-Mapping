#!/usr/bin/env python3
"""Frozen native geometry replay; no semantic, instance, model, or GT inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def record(path):
    path = Path(path)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def native_options(gm):
    # Identical names/defaults to the frozen SemanticKITTI runner; the
    # resulting CUDA map is checked against its archived native binary.
    fields = {
        'max_depth_m': ('max_depth_m', 10.),
        'hellinger_occupied_scale': ('hellinger_occupied_scale', 5.),
        'hellinger_free': ('hellinger_free_squared', .4),
        'hellinger_oversized': ('hellinger_oversized_squared', .4),
        'min_gaussian_length': ('min_gaussian_length_m', .6),
        'frame_max_scale': ('frame_max_scale', 4.),
        'fusion_max_scale': ('fusion_max_scale', 10.),
        'minimum_pixels': ('minimum_pixels', 6),
        'minimum_lines': ('minimum_lines', 3),
        'preserve_details_far_objects': ('preserve_details_far_objects', False),
        'preserve_details_min_range_m': ('preserve_details_min_range_m', 0.),
        'adaptive_threshold_scale': ('adaptive_threshold_scale', 1.),
        'noise_threshold': ('noise_threshold_m', .2),
    }
    return {dest: gm.get(source, default) for dest, (source, default) in fields.items()}


def summarize_components(components):
    if not components:
        return dict(count=0, max_axis_2sigma_m=None, tail=[])
    covariance = np.asarray([row['covariance'] for row in components], np.float64)
    if not np.isfinite(covariance).all():
        raise ValueError('nonfinite native covariance')
    eigenvalues = np.linalg.eigvalsh(covariance)
    axis = 2. * np.sqrt(np.maximum(eigenvalues[:, -1], 0.))
    order = sorted(range(len(components)), key=lambda i: (-axis[i], int(components[i]['component_id'])))
    return dict(count=len(components), max_axis_2sigma_m=float(axis.max()),
        median_axis_2sigma_m=float(np.median(axis)), p95_axis_2sigma_m=float(np.percentile(axis, 95)),
        count_above_10m=int((axis > 10.).sum()), count_above_100m=int((axis > 100.).sum()),
        negative_eigenvalue_count=int((eigenvalues[:, 0] < 0.).sum()),
        tail=[dict(component_id=int(components[i]['component_id']), axis_2sigma_m=float(axis[i]),
            measurement_count=int(components[i]['measurement_count']),
            mean=np.asarray(components[i]['mean']).tolist(), covariance=covariance[i].tolist())
            for i in order[:10]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--native-build-dir', type=Path)
    parser.add_argument('--num-threads', type=int, default=4)
    parser.add_argument('--end', type=int, help='Exclusive prefix end; omitted replays all recorded frames')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.cuda and args.gpu is None:
        parser.error('--cuda requires an explicitly selected --gpu')
    if args.cuda:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    build = args.native_build_dir or ROOT / 'third_party/GMMap' / ('build-cuda' if args.cuda else 'build-cpu')
    sys.path.insert(0, str(build / 'python'))
    from gmmapro.backends.gmmap_instance import load_native_module, native_config_from_camera
    from gmmapro.outdoor.lidar_geometry import organized_lidar_config_from_mapping
    from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
    from gmmapro.outdoor.semantic_map import GaussianSemanticMap, SemanticPrediction
    from gmmapro.outdoor.config import gaussian_semantic_config_from_mapping

    config_path = args.reference_run / 'resolved_config.json'
    manifest_path = args.reference_run / 'manifest.json'
    config = json.loads(config_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    selected = manifest['selected_frames']
    if args.end is not None:
        selected = [frame for frame in selected if frame < args.end]
    if not selected or selected != list(range(selected[0], selected[-1] + 1)):
        raise ValueError('this diagnostic requires a contiguous recorded frame prefix')
    gm, data_config = config['gmmap'], config['dataset']
    if config.get('input', {}).get('depth_source', 'lidar') != 'lidar':
        raise ValueError('native diagnostic is restricted to LiDAR reference inputs')
    organized = organized_lidar_config_from_mapping(gm, default_max_range_m=float(data_config['max_depth_m']))
    data = SemanticKittiDataset(SemanticKittiDatasetConfig(
        root=Path('/data/datasets/semantic_kitti'), sequence=int(manifest.get('sequence', 8)),
        camera=int(data_config.get('camera', 2)), start=selected[0], end=selected[-1] + 1,
        max_depth_m=float(data_config['max_depth_m']), organized_lidar=organized))
    if list(data.selected_indices()) != selected:
        raise ValueError('reference/data frame mismatch')
    module = load_native_module()
    native_config = native_config_from_camera(height=data.geometry_image_size[0], width=data.geometry_image_size[1],
        intrinsics=data.geometry_intrinsics, num_threads=args.num_threads, use_cuda=args.cuda,
        native_module=module, **native_options(gm))
    native = module.InstanceMap(native_config)
    # The production geometry/lineage path is reused. Zero labels prevent all
    # semantic updates and do not supply an oracle or model prediction.
    mapper = GaussianSemanticMap(native, gaussian_semantic_config_from_mapping(gm))
    args.output.mkdir(parents=True)
    frames = []
    start = time.perf_counter()
    for frame in data:
        prediction = SemanticPrediction(labels=np.zeros(frame.depth_m.shape, np.uint16),
            confidence=np.zeros(frame.depth_m.shape, np.float32))
        before = time.perf_counter()
        mapper.integrate(frame, prediction)
        frames.append(dict(frame_id=int(frame.frame_id), integrate_s=time.perf_counter() - before,
            geometry_views=len(frame.geometry_views), statistics=dict(native.component_statistics())))
    native_path = args.output / 'map.gmmap'
    native.save(str(native_path))
    snapshots = {name: summarize_components(native.query_components([-1e8]*3, [1e8]*3, occupied))
        for name, occupied in [('occupied', True), ('free', False)]}
    reference_map = args.reference_run / 'maps/gmmap/map.gmmap'
    result = dict(schema='native-geometry-replay-v1', diagnostic_only=True, frames=frames,
        selected_frames=selected, cuda=args.cuda, physical_gpu=args.gpu if args.cuda else None,
        wall_s=time.perf_counter() - start, components=snapshots,
        native_map=record(native_path), reference_native_map=record(reference_map),
        native_binary_exact=record(native_path)['sha256'] == record(reference_map)['sha256'],
        native_binding=record(module.__file__), config=record(config_path), manifest=record(manifest_path),
        code=record(__file__), native_options=native_options(gm), gt_used=False, models_run=False,
        caveat='Geometry-only diagnostic; CPU/CUDA component IDs need not correspond if clustering differs.')
    (args.output / 'replay.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: {key: value for key, value in row.items() if key != 'tail'} for name, row in snapshots.items()}, indent=2))


if __name__ == '__main__':
    main()
