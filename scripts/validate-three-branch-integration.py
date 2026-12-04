#!/usr/bin/env python3
"""Exercise integrated readout on accepted full frozen maps, without frontends.

This is bitwise output equivalence, NOT another online run or accuracy sweep.
Indoor injects the published immutable model into the actual bank decode path;
online update/resolver invalidation is covered separately by deterministic tests.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('office0', 'room0', 'kitti360-0000', 'semantickitti-0008')


def read(path):
    return json.loads(Path(path).read_text())


def indoor(scene, accepted):
    from plyfile import PlyData
    from gmmapro.representation import LineageGaussianBank, LineageGMMConfig
    from gmmapro.evaluation.gmm_compression import load_model
    result = read(accepted / scene / 'manifest.json')['result']
    model_path = Path(result['reference_run']) / 'serialized_map/lineage_instance_gmm.bin'
    model = load_model(model_path)
    bank = LineageGaussianBank(LineageGMMConfig(enabled=True, incremental=True,
        component_weight_mode='responsibility_confidence', decode_score_mode='unified_responsibility'))
    # Freeze published sufficient-statistics output, not geometry or GT fitting.
    bank._model = model
    bank._model_revision = bank._revision
    ply = PlyData.read(accepted / scene / 'candidate.ply')['vertex']
    xyz = np.column_stack([ply[k] for k in ('x', 'y', 'z')])
    labels = bank.decode(xyz)
    changed = int(np.count_nonzero(labels != ply['label']))
    if changed:
        raise AssertionError('indoor integrated labels changed: ' + str(changed))
    return dict(points=len(xyz), equal_fields=['instance_labels'], changed=changed,
        frozen_semantics_unchanged=True, query_builds=bank._shared_readout.builds,
        model_sha256=digest(model_path))


def outdoor(scene, accepted, reference):
    from gmmapro.outdoor.field_backend import FieldBackend
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.outdoor.field_observer import decode_surface
    replay = Path(read(reference / 'tasks' / ('replay-R-' + scene + '.json'))['output'])
    capture = Path(read(reference / 'tasks' / ('capture-' + scene + '.json'))['output'])
    backend = FieldBackend.load(replay / 'field_map')
    config = FieldConfig.from_mapping(read(ROOT / 'configs/benchmark/outdoor_three_branch_v1.json')['field'])
    if asdict(replace(config, object_query_policy='legacy')) != asdict(backend.config):
        raise AssertionError('reference parameters changed beyond readout policy')
    backend.config = config
    with np.load(capture / 'raw_predictions/gmmap_instance_decode_inputs.npz', allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    evaluation = read(capture / 'startup_resolved_config.json')['evaluation']
    radii = {int(k): v for k, v in evaluation['hierarchical_ellipsoid']['core_radius_by_label'].items()}
    decoded = decode_surface(backend, values['xyz'], values['labels'], values['confidence'],
        values['core_ids'], evaluation.get('online_instance_graph', {}), radii)
    keys = ('xyz', 'labels', 'confidence', 'instance_ids')
    with np.load(accepted / scene / 'candidate.npz', allow_pickle=False) as z:
        for key, value in zip(keys, decoded):
            if not np.array_equal(value, z[key], equal_nan=True):
                raise AssertionError('integrated output changed: ' + key)
    return dict(points=len(decoded[0]), equal_fields=list(keys), changed=0,
        query_builds=backend._shared_readout.builds, resolved_field=asdict(config))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=list(SCENES))
    p.add_argument('--accepted', type=Path, default=Path('/runs/unified-u1c-development-20261008'))
    p.add_argument('--reference', type=Path, default=Path('/runs/outdoor-field-v1-full-20260929'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__).resolve(), ROOT / 'src/gmmapro/representation/lineage_gmm.py',
        ROOT / 'src/gmmapro/outdoor/field_backend.py', ROOT / 'src/gmmapro/core/gaussian_object_query.py',
        ROOT / 'src/gmmapro/core/causal_exclusion.py', ROOT / 'src/gmmapro/outdoor/field_support.py',
        ROOT / 'third_party/GMMap/src/python/ellipsoid_support.h',
        ROOT / 'third_party/GMMap/src/python/bindings.cpp',
        ROOT / 'src/gmmapro/core/readout_cache.py', ROOT / 'configs/benchmark/outdoor_three_branch_v1.json']
    import gmmap_cpp
    status = dict(schema='three_branch_integration_validation_v1', status='running',
        online_mapping_rerun=False, threshold_changes=False, gt_used=False, failures=[], scenes={},
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        native_binding_sha256=digest(Path(gmmap_cpp.__file__)),
        sources={str(path.relative_to(ROOT)): digest(path) for path in source_paths})
    for scene in args.scenes:
        start = time.perf_counter()
        try:
            manifest = read(args.accepted / scene / 'manifest.json')
            if manifest['status'] != 'complete':
                raise ValueError('incomplete accepted source')
            # Validate all bound raw source hashes before claiming equivalence.
            for name, sha in manifest['result']['sources'].items():
                if digest(Path(name)) != sha:
                    raise ValueError('accepted source hash mismatch: ' + name)
            candidate = Path(manifest['result']['candidate_surface'])
            if digest(candidate) != manifest['result']['candidate_surface_sha256']:
                raise ValueError('accepted prediction hash mismatch')
            row = indoor(scene, args.accepted) if scene in SCENES[:2] else outdoor(scene, args.accepted, args.reference)
            row.update(status='complete', elapsed_s=time.perf_counter()-start,
                accepted_manifest_sha256=digest(args.accepted / scene / 'manifest.json'))
            status['scenes'][scene] = row
            print(scene, json.dumps(row), flush=True)
        except Exception as error:
            status['failures'].append(dict(scene=scene, error=str(error), traceback=traceback.format_exc()))
            print(scene, 'FAILED', str(error), flush=True)
        atomic_json(args.output / 'validation.json', status)
    status['status'] = 'failed' if status['failures'] else 'complete'
    atomic_json(args.output / 'validation.json', status)
    if status['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
