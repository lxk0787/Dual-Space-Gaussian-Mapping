#!/usr/bin/env python3
"""Readout-only provisional language control on a completed parent-prior stream."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.outdoor.field_snapshot import QuerySnapshot
from gmmapro.outdoor.object_language_bank import TrackLanguageBank
from gmmapro.outdoor.coverage_field_readout import coverage_probabilities
from gmmapro.outdoor.provisional_language_readout import query_provisional_language


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-prior', type=Path, required=True)
    parser.add_argument('--field-run', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); root = Path(__file__).resolve().parents[1]
    parent = json.loads((args.parent_prior/'manifest.json').read_text())
    parent_config = json.loads((args.parent_prior/'resolved_config.json').read_text())
    source = json.loads((args.field_run/'manifest.json').read_text())
    cache = json.loads((args.cache/'manifest.json').read_text()); replay_sha = digest(args.cache/'manifest.json')
    if (parent.get('status') != 'complete' or not parent.get('same_surface_and_R_identity')
            or parent_config.get('condition') != 'parent_prior_semantic_readout_v1'
            or source.get('status') != 'complete' or source.get('stage') != 'O'
            or source.get('source_replay_sha256') != replay_sha
            or cache.get('status') != 'complete' or cache.get('gt_used') is not False
            or source['frames'] != parent['frames'] or source['frames'] != len(cache['records'])):
        raise ValueError('need completed same-stream parent-prior/O/cache inputs')
    features = args.cache/'query_features.npz'
    if digest(features) != cache['publication_binding']['query_features_sha256']:
        raise ValueError('changed same-encoder text features')
    required = [args.field_run/'manifest.json', args.field_run/'field_map/field_query.npz',
                args.cache/'manifest.json', features]
    if parent_config.get('field') != source.get('resolved_field'):
        raise ValueError('parent-prior and O field configurations differ')
    if digest(args.parent_prior/'raw_predictions/gmmap.npz') != parent['prediction_sha256']:
        raise ValueError('mutated parent-prior prediction')
    for path, sha in parent.get('sources', {}).items():
        if digest(path) != sha:
            raise ValueError('mutated parent-prior input: ' + path)
    parent_hashes = set(parent.get('sources', {}).values())
    for path in required:
        if digest(path) not in parent_hashes:
            raise ValueError('parent-prior is not bound to source: ' + str(path))
    runtime = json.loads((root/'configs/benchmark/outdoor_field_v1.json').read_text())
    native_python = Path(runtime['native_build'])/'python'; sys.path.insert(0, str(native_python))
    backend = QuerySnapshot.load(args.field_run/'field_map/field_query.npz')
    bank_path = args.field_run/'field_map/field_language_bank.npz'
    bank = TrackLanguageBank.load(bank_path)
    expected = {int(r['track_id']):np.asarray(r['prototype'],np.float32)
                for r in backend.bank.records(stable_only=True)}
    actual = {int(r['track_id']):np.asarray(r['prototype'],np.float32)
              for r in bank.records(stable_only=True)}
    if set(expected) != set(actual) or any(not np.array_equal(expected[k],actual[k]) for k in expected):
        raise ValueError('full bank and frozen stable query bank disagree')
    with np.load(features, allow_pickle=False) as payload:
        text, label_ids = payload['features'], payload['label_ids']
    with np.load(args.parent_prior/'raw_predictions/gmmap.npz', allow_pickle=False) as payload:
        xyz, instances = payload['xyz'].copy(), payload['instance_ids'].copy()
    with np.load(args.field_run/'raw_predictions/gmmap.npz', allow_pickle=False) as payload:
        if not np.array_equal(xyz, payload['xyz']):
            raise ValueError('provisional semantics require unchanged full surface')
    args.output.mkdir(parents=True, exist_ok=False); raw = args.output/'raw_predictions'; raw.mkdir()
    semantic = np.zeros(len(xyz), np.uint16); confidence = np.zeros(len(xyz), np.float32)
    counters = dict(surface_points=len(xyz), known_semantics=0, recovered_from_parent=0,
                    no_finite_prototype=0, field_real_mass_sum=0.,
                    provisional_real_mass_sum=0., available_mass_sum=0.)
    backoff = bool(parent_config.get('backoff_active_unknown', False)); tick = time.perf_counter()
    chunk = backend.config.query_chunk_points
    for start in range(0, len(xyz), chunk):
        selected = slice(start, start + chunk)
        ids, probability, _ = coverage_probabilities(backend, xyz[selected], backoff_active_unknown=backoff)
        labels, scores, _, diagnostic = query_provisional_language(
            probability, ids, bank, text, label_ids, top_k=backend.config.top_k)
        semantic[selected], confidence[selected] = labels, scores
        known_mass = np.asarray(probability[:, 1:].sum(1)).ravel()
        provisional_mass = np.asarray(diagnostic['probability'][:, 1:].sum(1)).ravel()
        counters['known_semantics'] += int(np.count_nonzero(labels))
        counters['no_finite_prototype'] += int(np.count_nonzero((known_mass > 0) & (diagnostic['available_mass'] == 0)))
        counters['field_real_mass_sum'] += float(known_mass.sum())
        counters['provisional_real_mass_sum'] += float(provisional_mass.sum())
        counters['available_mass_sum'] += float(diagnostic['available_mass'].sum())
        atomic_json(args.output/'progress.json', dict(points=min(start+chunk, len(xyz)), total=len(xyz)))
    with np.load(args.parent_prior/'raw_predictions/gmmap.npz', allow_pickle=False) as payload:
        counters['recovered_from_parent'] = int(np.count_nonzero((payload['labels'] == 0) & (semantic != 0)))
    np.savez_compressed(raw/'gmmap.npz', xyz=xyz, labels=semantic, confidence=confidence, instance_ids=instances)
    with np.load(raw/'gmmap.npz', allow_pickle=False) as payload:
        assert np.array_equal(payload['xyz'], xyz) and np.array_equal(payload['instance_ids'], instances)
    binaries = sorted(native_python.glob('gmmap_cpp*.so'))
    if len(binaries) != 1:
        raise ValueError('expected exactly one pinned native field binary')
    source_files = required + [bank_path, args.field_run/'raw_predictions/gmmap.npz',
        args.parent_prior/'manifest.json', args.parent_prior/'resolved_config.json',
        args.parent_prior/'raw_predictions/gmmap.npz', Path(__file__).resolve(),
        root/'src/gmmapro/outdoor/provisional_language_readout.py',
        root/'src/gmmapro/outdoor/coverage_field_readout.py'] + binaries
    atomic_json(args.output/'resolved_config.json', dict(
        condition='provisional_language_parent_prior_readout_v1', field=source['resolved_field'],
        backoff_active_unknown=backoff, identity='paired R unchanged; provisional semantics are not committed identity',
        visual_encoder='unchanged full O object/region bank',
        reliability='min(observation_count / bank.minimum_observations, 1); removed mass is unknown',
        coverage='exact inherited parent-prior function and conservative active-gap policy'))
    atomic_json(args.output/'manifest.json', dict(
        status='complete', accuracy_evaluated=False, online_verified=False, frames=source['frames'],
        decode_seconds=time.perf_counter()-tick, statistics=counters,
        coverage=dict(parent_prior_condition=parent_config['condition'],
                      backoff_active_unknown=backoff, points=len(xyz)),
        same_surface_and_R_identity=True, prediction_sha256=digest(raw/'gmmap.npz'),
        sources={str(path): digest(path) for path in source_files},
        limitation='development readout control only; provisional semantics never alter committed tracks or geometry'))
    print(json.dumps(counters, indent=2))


if __name__ == '__main__':
    main()
