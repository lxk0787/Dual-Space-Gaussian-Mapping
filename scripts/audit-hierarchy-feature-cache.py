#!/usr/bin/env python3
"""Inspect all cached observations for recoverable local language information.

This reports available evidence, not a GT error attribution or new method.
"""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import zipfile
import numpy as np
from gmmapro.outdoor.field_replay import FieldObservation, atomic_json, digest
from gmmapro.outdoor.field_regions import REGION_BASE


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True, type=Path); a = p.parse_args()
    capture = Path('/runs/outdoor-field-v1-full-20260929/attempts/capture-kitti360-0000/a1/replay')
    manifest = json.loads((capture/'manifest.json').read_text())
    if manifest['status'] != 'complete' or manifest['gt_used']: raise ValueError('incomplete/oracle capture')
    dimensions = set(); schemas = set(); counts = dict(object_vectors=0, residual_vectors=0, total_vectors=0)
    expected = {f.name+'.npy' for f in fields(FieldObservation)} | {
        name+'.npy' for name in ('geometry_ids', 'geometry_means', 'geometry_covariances', 'geometry_removed', 'lineage_json')}
    for index, record in enumerate(manifest['records']):
        path = capture/record['file']
        if path.parent != capture or record['index'] != index or digest(path) != record['sha256']:
            raise ValueError('cache hash/order/path mismatch')
        with zipfile.ZipFile(path) as z:
            if set(z.namelist()) != expected: raise ValueError('unrecognized feature cache schema')
            schemas.add(tuple(sorted(z.namelist())))
        with np.load(path, allow_pickle=False) as z:
            ids, features, weights = z['feature_ids'], z['features'], z['feature_weights']
            if features.ndim != 2 or len(ids) != len(features) or weights.shape != ids.shape: raise ValueError('alignment')
            if z['index'].item() != index or z['frame_id'].item() != record['frame_id']: raise ValueError('identity')
            if not z['feature_fresh'].item() and len(ids): raise ValueError('stale features')
            dimensions.add(features.shape[1]); counts['total_vectors'] += len(ids)
            counts['object_vectors'] += int(np.count_nonzero((ids > 0) & (ids < REGION_BASE)))
            counts['residual_vectors'] += int(np.count_nonzero(ids >= REGION_BASE))
    atomic_json(a.output, dict(status='complete', frames=len(manifest['records']),
        feature_dimensions=sorted(dimensions), counts=counts, schemas=[list(s) for s in sorted(schemas)],
        source=str(capture), manifest_sha256=digest(capture/'manifest.json'), all_frame_hashes_verified=True,
        pooled_vectors_only=True, dense_patch_features_cached=False, pixel_language_features_cached=False,
        gt_read=False, accuracy_cause_proven=False,
        conclusion='Region pooled vectors plus geometric pixel correspondences cannot uniquely reconstruct local image descriptors. '
                   'A genuinely local pooling experiment needs the original encoder feature map or a new forward pass.'))


if __name__ == '__main__': main()
