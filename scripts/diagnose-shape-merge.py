#!/usr/bin/env python3
"""Frozen object-GMM compression stress test, not an online/AP experiment.

Published counts are rounded, so this cannot reconstruct original W/S/Q or
causal merge history. Compare Ward and shape costs on the SAME reconstructed
moments; never promote a candidate using agreement with the baseline as GT.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from plyfile import PlyData

from gmmapro.evaluation.gmm_compression import GaussianModel, load_model, save_model
from gmmapro.core.gaussian_object_query import from_object_model
from gmmapro.representation.incremental_instance_gmm import IncrementalObjectMixture, WeightedSurfaceCell
from gmmapro.outdoor.field_replay import atomic_json, digest


def covariance(records):
    v = records['covariance_upper'].astype(float)
    return v[:, [[0, 1, 2], [1, 3, 4], [2, 4, 5]]]


def compress(model, weight, ratio):
    rows = []
    for label in np.unique(model.records['label']):
        records = model.records[model.records['label'] == label]
        mixture = IncrementalObjectMixture(minimum_cells=2, shape_merge_weight=weight)
        for i, (record, cov) in enumerate(zip(records, covariance(records))):
            values, vectors = np.linalg.eigh(cov - np.eye(3)*model.covariance_floor_m**2)
            raw = (vectors * np.maximum(values, 0.)) @ vectors.T
            component = mixture._new_component()
            if not 0 < record['weight'] <= 1.:
                raise ValueError('requires published responsibility-confidence model')
            mass = float(record['count'])
            for part in (0, 1):
                key = (i, part)
                component.add(key, WeightedSurfaceCell(record['mean'], raw, mass/2., mass/(2*float(record['weight']))))
                mixture._membership[key] = component.component_id
            mixture._components.append(component)
        mixture.set_target(max(1, int(np.ceil(len(records)*ratio))))
        rows.append(mixture.records(int(label), model.covariance_floor_m, 'responsibility_confidence'))
    data = np.concatenate(rows)
    return GaussianModel(data, len(data), model.source_instance_count, model.covariance_floor_m, model.support_sigma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    status = dict(schema='shape_merge_stress_v1', ratio=.75, weight=.25, gt_used=False,
                  online_mapping_rerun=False, accepted_default_changed=False, cases={}, failures=[])
    root = Path(__file__).resolve().parents[1]
    status['sources'] = {p: digest(root/p) for p in ('scripts/diagnose-shape-merge.py',
        'src/gmmapro/core/gaussian_shape.py', 'src/gmmapro/representation/incremental_instance_gmm.py')}
    models = {}
    for scene in ('office0', 'room0'):
        try:
            accepted = Path('/runs/unified-u1c-development-20261008')/scene
            manifest = json.loads((accepted/'manifest.json').read_text())
            source = Path(manifest['result']['reference_run'])/'serialized_map/lineage_instance_gmm.bin'
            model = load_model(source)
            ply = PlyData.read(accepted/'candidate.ply')['vertex']
            indices = np.linspace(0, len(ply)-1, min(100000, len(ply)), dtype=int)
            points = np.column_stack([ply[k][indices] for k in ('x', 'y', 'z')])
            labels = from_object_model(model).decode(points)[0]
            result = dict(source=str(source), source_sha256=digest(source), source_components=model.component_count,
                          source_bytes=source.stat().st_size, sampled_points=len(points), conditions={})
            models[scene] = [('accepted', model)]
            for name, weight in (('ward', 0.), ('shape', .25)):
                start = time.perf_counter(); candidate = compress(model, weight, .75)
                seconds = time.perf_counter()-start
                path = args.output/(scene+'-'+name+'.bin'); receipt = save_model(candidate, path)
                prediction = from_object_model(candidate).decode(points)[0]
                result['conditions'][name] = dict(merge_s=seconds, components=candidate.component_count,
                    model_bytes=path.stat().st_size, model_sha256=digest(path),
                    changed_fraction=float(np.mean(labels != prediction)),
                    unlabeled_fraction=float(np.mean(prediction == 0)),
                    note='agreement with accepted prediction is NOT accuracy or GT')
                models[scene].append((name, candidate))
            status['cases'][scene] = result
            print(scene, result, flush=True)
        except Exception as error:
            status['failures'].append(dict(scene=scene, error=repr(error)))
        atomic_json(args.output/'stress.json', status)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    fig, axes = plt.subplots(3, 2, figsize=(13, 15), constrained_layout=True)
    for col, (scene, variants) in enumerate(models.items()):
        for row, (name, model) in enumerate(variants):
            ax = axes[row, col]
            # Fixed world X/Z projection; no image-coordinate vertical flip.
            for record, cov in zip(model.records, covariance(model.records)):
                c = cov[np.ix_([0, 2], [0, 2])]
                values, vectors = np.linalg.eigh(c)
                angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
                color = plt.cm.tab20(int(record['label']) % 20)
                ax.add_patch(Ellipse(record['mean'][[0, 2]], 4*np.sqrt(max(values[1], 0.)),
                    4*np.sqrt(max(values[0], 0.)), angle=angle, facecolor='none', edgecolor=color, lw=.45, alpha=.6))
            ax.autoscale_view(); ax.set_aspect('equal'); ax.set_title(scene+' '+name+' (2 sigma)')
            ax.set_xlabel('world X (m)'); ax.set_ylabel('world Z (m)')
    fig.savefig(args.output/'object_ellipsoids.png', dpi=150); plt.close(fig)
    if status['failures']:
        raise SystemExit(str(status['failures']))


if __name__ == '__main__':
    main()
