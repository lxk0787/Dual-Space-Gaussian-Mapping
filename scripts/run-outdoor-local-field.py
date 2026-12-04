#!/usr/bin/env python3
"""Online local-publication control; leaves the frozen v1 observer untouched."""
import argparse
import importlib.util
import json
from pathlib import Path

from gmmapro.outdoor.config import load_extended_benchmark_json
from gmmapro.outdoor import organized_lidar_config_from_mapping
from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.outdoor.local_field_observer import LocalFieldObserver
from gmmapro.outdoor.unified_candidate import validate_proposals

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('kitti360', 'semantickitti'), required=True)
    parser.add_argument('--stage', choices=('F', 'D'), default='F')
    parser.add_argument('--diffusion-lambda', type=float, choices=(0., .1, .3), default=.1)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--proposals', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--sensor-job', type=Path)
    parser.add_argument('--smoke-frames', type=int, choices=(0, 2), default=0)
    args = parser.parse_args()
    config_path = ROOT / 'configs/benchmark/outdoor_field_v1.json'
    local_path = ROOT / 'configs/benchmark/outdoor_field_local_publication_v1.json'
    config = json.loads(config_path.read_text())
    local = json.loads(local_path.read_text())
    settings = dict(config['field'], stage=args.stage, diffusion_lambda=args.diffusion_lambda)
    sensor = None if args.sensor_job is None else json.loads(args.sensor_job.read_text())
    class Adapter(FieldDatasetAdapter):
        def make_observer(self, resolved, provider, graph):
            if graph is None:
                raise ValueError('local field requires the unmodified causal tracker')
            self.observer = LocalFieldObserver(settings, args.output, args.proposals,
                graph.config, capture_regions=True)
            return self.observer
        def evaluate(self, surface, selected):
            if selected != self.selected:
                raise ValueError('changed selected frames')
            return dict(status='mapping_only_ready_for_v4_scorer', accuracy_evaluated=False)
    adapter = Adapter(args.dataset, 'U18', args.output, args.gpu,
                      args.smoke_frames, sensor_job=sensor)
    spec = importlib.util.spec_from_file_location('original_outdoor_runner',
        ROOT / 'scripts/run-semantickitti-outdoor-benchmark.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runtime = runner.arguments(['--config', str(ROOT / config['reference_config']),
        '--runs-root', str(args.output), '--gpu', str(args.gpu), '--methods', 'gmmap',
        '--instance-proposal-cache', str(args.proposals), '--gmmap-cuda',
        '--gmmap-native-build-dir', str(config['native_build']), '--num-threads', '4',
        '--sequence', str(sensor['sequence']) if sensor else ('0' if args.dataset == 'kitti360' else '8'),
        '--seed', str(sensor['seed']) if sensor else '0'])
    resolved = adapter.resolve(load_extended_benchmark_json(runtime.config))
    organized = organized_lidar_config_from_mapping(resolved['gmmap'], default_max_range_m=80.)
    data = adapter.make_dataset(organized)
    validate_proposals(json.loads((args.proposals / 'manifest.json').read_text()),
                       adapter.scope, data, args.proposals, args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / 'startup_resolved_config.json', resolved)
    atomic_json(args.output / 'field_resolved_config.json', dict(settings=settings,
        local_publication=local, config_sha256=digest(config_path), local_config_sha256=digest(local_path),
        capture_only=False, capture_regions=True))
    runner.main(runtime, adapter)


if __name__ == '__main__':
    main()
