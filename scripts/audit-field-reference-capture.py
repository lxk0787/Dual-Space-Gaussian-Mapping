#!/usr/bin/env python3
"""Audit fresh control captures against the frozen historical B18 surfaces."""
import argparse
from pathlib import Path
import numpy as np
from gmmapro.evaluation.field_suite import DEV, REFERENCE, output, states
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tasks = states(args.root)
    records = []
    for scene in DEV:
        if tasks['capture-' + scene]['status'] != 'complete':
            raise ValueError('incomplete capture: ' + scene)
        dataset = scene.rsplit('-', 1)[0]
        current = output(args.root, 'capture-' + scene) / 'raw_predictions/gmmap.npz'
        reference = Path(REFERENCE['B18'] + dataset) / 'raw_predictions/gmmap.npz'
        stats = {}
        with np.load(current, allow_pickle=False) as a, np.load(reference, allow_pickle=False) as b:
            for key in ('xyz', 'labels', 'confidence', 'instance_ids'):
                left, right = a[key], b[key]
                if left.shape != right.shape:
                    raise ValueError('control shape mismatch: ' + scene + '/' + key)
                delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
                exact = bool(np.array_equal(left, right))
                stats[key] = dict(shape=list(left.shape), exact=exact,
                    max_abs_delta=float(delta.max(initial=0)), mean_abs_delta=float(delta.mean()),
                    changed_values=int(np.count_nonzero(left != right)))
                if key in ('labels', 'instance_ids') and not exact:
                    raise ValueError('control labels changed: ' + scene + '/' + key)
                if not np.isfinite(delta).all() or delta.max(initial=0) > 1e-6:
                    raise ValueError('control float difference exceeds fixed tolerance: ' + scene + '/' + key)
        records.append(dict(scene=scene, arrays=stats,
            current=dict(path=str(current), sha256=digest(current)),
            reference=dict(path=str(reference), sha256=digest(reference))))
    atomic_json(args.output, dict(status='labels_exact_geometry_confidence_within_1e-6',
        scenes=records, limitation='not byte-identical float fields; AP rankings not assumed identical without scoring'))


if __name__ == '__main__':
    main()
