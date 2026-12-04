#!/usr/bin/env python3
"""Official DAAAM core with explicit ROS-free graph/metadata transport.

Not the ROS paper runtime: native FastSAM/BoTSORT/DAM/PE/Khronos algorithms
and CODa thresholds are retained; only transport and visualization differ.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml
from gmmapro.outdoor.findanything_gt_input import record

# Spawn imports the entry module before unpickling upstream worker classes.
# Match the parent's orchestrator-first import order to avoid the upstream
# assignment.schemas -> pipeline.__init__ -> orchestrator import cycle.
if __name__ == '__mp_main__':
    import daaam.pipeline


def feature_snapshot(corrections):
    # Same payload as SceneGraphService.save_data / ROS metadata consumer.
    return {'features': {str(key): {'clip_feature': value.selectframe_clip_feature,
                                   'sentence_embedding_feature': value.embedding}
                         for key, value in sorted(corrections.items())}}


def bounded_depth(depth, low, high):
    # The official Python integration converts metres to uint16 millimetres.
    # Apply the native configured range BEFORE conversion, so >65.535m cannot
    # wrap into a false near surface. No replacement/inpainting of valid depth.
    return np.where(np.isfinite(depth) & (depth >= low) & (depth <= high), depth, 0.).astype(np.float32)


def native_world_from_protocol(dataset):
    transform = np.eye(4)
    if dataset in ('tartanground', 'semantickitti'):
        # Their existing protocol world uses camera0 RDF axes. Hydra places
        # require +Z up: map (right, down, forward) -> (right, forward, up).
        transform[:3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
    elif dataset != 'kitti360':
        raise ValueError('Unknown world coordinate convention')
    return transform


def native_timestamp(seconds):
    # Native TimeStamp is uint64 ns; ExternalTracker subtracts its 10s window
    # without saturation. Preserve all relative timing with a fixed epoch.
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError('Invalid relative sensor timestamp')
    return float(seconds) + 1_000_000.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--max-frames', type=int, default=2)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    os.environ.setdefault('HF_HOME', '/checkpoints/huggingface')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    a.output.mkdir(parents=True)
    start = time.monotonic()
    native = Path('/data/external/DAAAM-ROS/config/hydra_config/coda_dataset_khronos.yaml')
    state = dict(status='running', method='DAAAM official core + ROS-free transport adapter',
                 gpu=a.gpu, seed=0, argv=sys.argv, gt_used=False, metrics=None,
                 input=record(a.input / 'manifest.json'), pipeline=record(a.config),
                 native_hydra=record(native), source=record(Path(__file__)), failures=[],
                 condition='CODa thresholds/maxdepth20m. PT instead of TensorRT. No ROS GUI sinks. Metadata delivered at the native backend sink phase from atomic snapshots. Not the ROS paper runtime. No GT class words during mapping.')
    state['upstream_commits'] = {name: subprocess.check_output(['git', '-C', '/data/external/' + name, 'rev-parse', 'HEAD'], text=True).strip()
                                 for name in ('DAAAM', 'DAAAM-ROS', 'Khronos-DAAAM', 'Hydra-ROS-DAAAM')}
    state['hydra_archive_commit'] = 'f9fc834b07f1c9d3207fee674747f17c41a75262'
    state['upstream_tracking_source'] = record(Path('/data/external/DAAAM/src/daaam/tracking/services.py'))
    state['upstream_dirty'] = subprocess.check_output(['git', '-C', '/data/external/DAAAM', 'status', '--short'], text=True)
    target = a.output / 'status.json'
    def save():
        target.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
    save()
    try:
        import torch
        torch.manual_seed(0); np.random.seed(0)
        torch.set_num_threads(4)
        import hydra_python
        from daaam.config import PipelineConfig
        from daaam.datasets import ImageSequenceDataset
        from daaam.hydra.runner import HydraPipelineRunner
        plugin = ctypes.CDLL('/data/daaam-install/lib/libdaaam_transport.so', mode=ctypes.RTLD_GLOBAL)
        state['transport_library'] = record(Path('/data/daaam-install/lib/libdaaam_transport.so'))
        state['device_name'] = torch.cuda.get_device_name(0)
        state['gpu_snapshot'] = subprocess.check_output(['nvidia-smi', '-i', a.gpu, '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv'], text=True)
        config = PipelineConfig.from_yaml(str(a.config))
        config.output_dir = str(a.output)
        # Ultralytics may rewrite CUDA_VISIBLE_DEVICES to logical "0" in the
        # parent. New spawned processes must explicitly select our physical GPU.
        config.grounding.cuda_device = a.gpu
        config.hydra.zmq_url = None
        input_manifest = json.loads((a.input / 'manifest.json').read_text())
        state['timestamp_epoch_offset_s'] = 1_000_000.
        world_transform = native_world_from_protocol(input_manifest['dataset'])
        state['native_world_from_protocol'] = world_transform.tolist()
        from scipy.spatial.transform import Rotation
        class RangeSafeDataset(ImageSequenceDataset):
            def __getitem__(self, idx):
                f = super().__getitem__(idx)
                f.timestamp = native_timestamp(input_manifest['frames'][idx]['timestamp_seconds'])
                if f.transform is not None:
                    f.transform = np.asarray(f.transform).copy()  # Loader returns a cached pose reference.
                    f.transform[:3] = world_transform[:3, :3] @ f.transform[:3]
                    f.transform[3:] = Rotation.from_matrix(world_transform[:3, :3] @ Rotation.from_quat(f.transform[3:]).as_matrix()).as_quat()
                    f.lin_vel, f.ang_vel = self._compute_frame_velocity(f.transform, f.timestamp)
                f.depth_image = bounded_depth(f.depth_image, config.depth.depth_lb, config.depth.depth_ub)
                return f
        data = RangeSafeDataset(a.input, config={'fps': input_manifest['selected_fps']}, depth_scale=1., compute_velocities=False)
        state['depth_adapter'] = 'Apply unchanged native configured range before upstream uint16-mm conversion; invalid depth0, no filling'
        hydra_config = yaml.safe_load(native.read_text())
        # Visualization is not a map stage. Preserve the metadata consumer with
        # a transport-equivalent sink instead of deleting semantic feedback.
        removed = hydra_config['frontend']['traversability_places'].pop('sinks')
        previous = hydra_config['backend']['sinks']
        if previous != [{'type': 'RosMetaDataListener'}]:
            raise ValueError('Unexpected upstream sink config')
        metadata = a.output / 'features.json'
        hydra_config['backend']['sinks'] = [{'type': 'DaaamFileMetadata', 'path': str(metadata)}]
        resolved = a.output / 'hydra.yaml'
        resolved.write_text(yaml.safe_dump(hydra_config, sort_keys=False))
        state['removed_visualization_only'] = removed
        state['resolved_hydra'] = record(resolved)
        config.to_yaml(str(a.output / 'pipeline_resolved.yaml'))
        runner = HydraPipelineRunner(config, data, hydra_config_path=str(resolved),
                                     output_dir=a.output, enable_logging=True, show_progress=False,
                                     target_fps=None, match_ros_log_dir=False, zmq_url=None)
        os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
        callbacks = []
        def callback(frame_id, frame, label_image, color_image, stats):
            t = time.monotonic()
            service = runner.orchestrator.scene_graph_service
            graph = runner.hydra.pipeline.graph  # Native binding returns a clone.
            service.update_scene_graph(graph.to_binary(), True)
            with service.correction_lock:
                payload = feature_snapshot(service.corrections)
            temp = metadata.with_suffix('.tmp')
            temp.write_text(json.dumps(payload, allow_nan=False))
            temp.replace(metadata)
            np.savez_compressed(a.output / f'labels-{frame_id:06d}.npz', labels=label_image)
            callbacks.append(dict(frame_id=frame_id, unique_ids=int(len(np.unique(label_image))),
                                  annotations=len(payload['features']),
                                  visual_features=sum(bool(x['clip_feature']) for x in payload['features'].values()),
                                  transport_s=time.monotonic()-t))
        frames = min(a.max_frames, len(data)) if a.max_frames else len(data)
        state['expected_frames'] = frames; save()
        try:
            stats = runner.run(max_frames=frames, frame_callback=callback)
            if stats['frames_processed'] != frames or stats.get('hydra_frames_processed') != frames:
                raise RuntimeError('Official runner returned without processing the expected frames')
            health = runner.orchestrator.get_health_status()
            state['health'] = health
            for service in ('assignment_service', 'grounding_service'):
                if any(not w['is_alive'] for w in health[service].get('workers', [])):
                    raise RuntimeError('Official worker died: ' + service)
            state['native_stats'] = {k: v for k, v in stats.items() if isinstance(v, (int, float, str))}
        finally:
            runner.shutdown()
            # The upstream shutdown saves before worker joins. Persist the
            # final drained corrections too; do not lose late DAM output.
            final_export = a.output / 'final_drained'
            final_export.mkdir(exist_ok=True)
            runner.orchestrator.scene_graph_service.save_data(final_export)
            (a.output / 'callback_timing.json').write_text(json.dumps(callbacks, indent=2) + '\n')
        state['status'] = 'mapping_complete_needs_evaluation' if not a.max_frames else 'engineering_smoke_complete'
        state['elapsed_s'] = time.monotonic() - start
        state['frames_processed'] = len(callbacks)
        state['annotations_at_last_frame'] = callbacks[-1]['annotations'] if callbacks else 0
        state['visual_features_at_last_frame'] = callbacks[-1]['visual_features'] if callbacks else 0
        save()
    except BaseException as e:
        state.update(status='failed', elapsed_s=time.monotonic() - start)
        state['failures'].append(dict(type=type(e).__name__, error=str(e)))
        save()
        raise


if __name__ == '__main__':
    main()
