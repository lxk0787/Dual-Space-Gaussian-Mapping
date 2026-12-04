#!/usr/bin/env python3
"""Independent local-only publication control; never changes a frozen run.

Uses a completed full F/D replay and checks the unchanged base publication
against the paired R replay. No geometry/front-end/optimizer is rerun. This is a
decode experiment, not an online proof or an automatically selected candidate.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.outdoor.field_snapshot import QuerySnapshot
from gmmapro.outdoor.local_core_refinement import decode_local_surface

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field-run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--replay', type=Path, help='explicit cache path if outside the reference directory')
    parser.add_argument('--hard-control', type=Path, required=True,
                        help='paired completed R replay, not GT or an oracle')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    field = read(args.field_run / 'manifest.json')
    control = read(args.hard_control / 'manifest.json')
    cache = args.replay or args.reference / 'replay'
    cache_manifest = read(cache / 'manifest.json')
    if (field.get('status') != 'complete' or field.get('stage') not in ('F', 'D')
            or control.get('status') != 'complete' or control.get('stage') != 'R'):
        raise ValueError('need complete F/D and R replays')
    if cache_manifest.get('status') != 'complete' or cache_manifest.get('gt_used') is not False:
        raise ValueError('incomplete or invalid causal cache')
    sha = digest(cache / 'manifest.json')
    if field.get('source_replay_sha256') != sha or control.get('source_replay_sha256') != sha:
        raise ValueError('not the same full causal replay')
    if field['frames'] != len(cache_manifest['records']) or control['frames'] != field['frames']:
        raise ValueError('truncated replay')
    for name, expected in cache_manifest['publication_binding']['reference_files'].items():
        if digest(args.reference / name) != expected:
            raise ValueError('changed reference publication: ' + name)
    runtime = read(ROOT / 'configs/benchmark/outdoor_field_v1.json')
    sys.path.insert(0, str(Path(runtime['native_build']) / 'python'))
    backend = QuerySnapshot.load(args.field_run / 'field_map/field_query.npz')
    resolved = read(args.reference / 'startup_resolved_config.json')['evaluation']
    radii = {int(k): v for k, v in resolved['hierarchical_ellipsoid']['core_radius_by_label'].items()}
    tick = time.perf_counter()
    with np.load(args.reference / 'raw_predictions/gmmap_instance_decode_inputs.npz', allow_pickle=False) as data:
        xyz, labels, confidence, ids, base_ids, statistics = decode_local_surface(
            backend, data['xyz'], data['labels'], data['confidence'], data['core_ids'],
            resolved.get('online_instance_graph', {}), radii)
    control_surface = args.hard_control / 'raw_predictions/gmmap.npz'
    with np.load(control_surface, allow_pickle=False) as old:
        for key, value in [('xyz', xyz), ('labels', labels), ('confidence', confidence), ('instance_ids', base_ids)]:
            if not np.array_equal(old[key], value):
                raise ValueError('paired R publication mismatch: ' + key)
    elapsed = time.perf_counter() - tick
    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / 'raw_predictions'
    raw.mkdir()
    np.savez_compressed(raw / 'gmmap.npz', xyz=xyz, labels=labels,
                        confidence=confidence, instance_ids=ids)
    source_files = [args.field_run / 'manifest.json', args.field_run / 'field_map/field_query.npz',
                    args.hard_control / 'manifest.json', control_surface,
                    args.reference / 'startup_resolved_config.json', cache / 'manifest.json',
                    ROOT / 'src/gmmapro/outdoor/local_core_refinement.py', Path(__file__).resolve(),
                    ROOT / 'configs/benchmark/outdoor_field_local_publication_v1.json']
    atomic_json(args.output / 'manifest.json', dict(status='complete',
        condition='local_only_publication_v1', accuracy_evaluated=False,
        online_verified=False, frames=field['frames'], parent_stage=field['stage'],
        decode_s=elapsed, statistics=statistics, paired_R_control_bitwise_equal=True,
        source_hashes={str(p): digest(p) for p in source_files},
        prediction_sha256=digest(raw / 'gmmap.npz'),
        limitation='final readout control; not proof of end-to-end online parity or improved accuracy'))
    atomic_json(args.output / 'resolved_config.json', dict(
        local=read(ROOT / 'configs/benchmark/outdoor_field_local_publication_v1.json'),
        inherited_field=field['resolved_field']))
    print(json.dumps(dict(decode_s=elapsed, **statistics), indent=2))


if __name__ == '__main__':
    main()
