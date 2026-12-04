#!/usr/bin/env python3
"""Read-only class-loss diagnosis from completed SemanticKITTI artifacts.

Counts at different stages have different units; they are not retention ratios.
This script neither changes predictions nor chooses mapping parameters.
"""
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
         "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
         "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
         "pole", "traffic-sign")
RAW_IDS = (10, 11, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 70, 71, 72, 80, 81)


def confusion_destinations(confusion, names, target_counts):
    """Our evaluator stores prediction rows, GT columns, unknown last."""
    cm = np.asarray(confusion, dtype=np.int64)
    count = len(names)
    if cm.shape != (count + 1, count + 1) or np.any(cm < 0):
        raise ValueError("invalid confusion matrix")
    if not np.array_equal(cm[:, :count].sum(axis=0), target_counts):
        raise ValueError("GT column totals do not match evaluator target counts")
    labels = tuple(names) + ("unknown",)
    result = []
    for column, name in enumerate(names):
        total = int(cm[:, column].sum())
        order = sorted(range(count + 1), key=lambda i: (-int(cm[i, column]), i))
        predicted = int(cm[column, :].sum())
        origins = sorted(range(count + 1), key=lambda i: (-int(cm[column, i]), i))
        result.append(dict(class_name=name, gt_query_count=total,
            correct_query_count=int(cm[column, column]),
            predicted_query_count=predicted,
            precision=float(cm[column, column] / predicted) if predicted else None,
            prediction_gt_origins=[dict(gt_class=labels[i], count=int(cm[column, i]),
                                         fraction=float(cm[column, i] / predicted) if predicted else None)
                                   for i in origins[:5]],
            destinations=[dict(predicted_class=labels[i], count=int(cm[i, column]),
                               fraction=float(cm[i, column] / total) if total else None)
                          for i in order[:5]]))
    return result


def main():
    run = Path('/runs/outdoor-common-environments-v1/full-U3-semantickitti')
    output = ROOT / 'reports/latest/outdoor_common_environments'
    read = lambda path: json.loads(path.read_text())
    if read(run / 'unified_status.json')['status'] != 'complete':
        raise ValueError('full U3 scene must finish first')
    metrics_path = run / 'evaluation/metrics.json'
    metrics = read(metrics_path)
    sem = metrics['semantic_official']
    if metrics['frames'] != 4071:
        raise ValueError('not the full registered scan sequence')
    rows = confusion_destinations(sem['confusion'], NAMES, sem['target_points'])
    table_path = run / 'maps/gmmap/semantic_table.npz'
    modes_path = run / 'maps/gmmap/semantic_local_modes.npz'
    surface_path = run / 'raw_predictions/gmmap.npz'
    with np.load(table_path) as table, np.load(modes_path) as modes, np.load(surface_path) as surface:
        for row, raw_id, iou in zip(rows, RAW_IDS, sem['class_iou']):
            selected = modes['class_ids'] == raw_id
            active = selected & (modes['states'] == 1)
            row.update(raw_label_id=raw_id, iou=float(iou),
                parent_class_evidence_entries=int(np.sum(table['class_ids'] == raw_id)),
                retained_active_modes=int(np.sum(active)),
                retained_active_modes_observations_ge8=int(np.sum(active & (modes['observations'] >= 8))),
                decoded_surface_samples=int(np.sum(surface['labels'] == raw_id)))
    registry_path = ROOT / 'reports/latest/outdoor_unified_candidates/u1_scene_wise.json'
    comparison = {'GMMap-U3': list(sem['class_iou'])}
    for row in read(registry_path)['rows']:
        if row['scene'] != 'semantickitti_08' or row['method'] not in (
                'GMMap-U1', 'RayFronts', 'OVI-adapted', 'FindAnything-adapted'):
            continue
        m = row['metrics']
        values = m.get('per_class_iou', m.get('class_iou'))
        if isinstance(values, dict):
            values = [values[name] for name in NAMES]
        if len(values) != len(NAMES):
            raise ValueError('baseline class alignment mismatch')
        comparison[row['method']] = values
    result = dict(scene='SemanticKITTI 08', frames=4071, candidate='U3',
        protocol='Official 19-class all-return evaluation, <=0.5m surface NN; not front-camera 10m',
        qualification='Final snapshot diagnostics, not causal survival ratios. Evidence entries, modes, '
                      'surface samples and GT scan queries have different units. No GT-fed mapping/tuning.',
        rows=rows, per_class_iou=comparison, sources=[record(p) for p in
            (metrics_path, table_path, modes_path, surface_path, registry_path)])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'class-support-semantickitti.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = list(comparison)
    values = np.asarray([comparison[m] for m in methods]).T
    fig, ax = plt.subplots(figsize=(9, 10))
    heat = ax.imshow(values, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    ax.set(xticks=range(len(methods)), xticklabels=methods,
           yticks=range(len(NAMES)), yticklabels=NAMES,
           title='SemanticKITTI 08: all 4071 scans, same GT/evaluator')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    for i in range(len(NAMES)):
        for j in range(len(methods)):
            ax.text(j, i, f'{values[i,j]:.3f}', ha='center', va='center',
                    color='black' if values[i,j] > .55 else 'white', fontsize=8)
    fig.colorbar(heat, ax=ax, label='Class IoU')
    fig.tight_layout()
    fig.savefig(output / 'class-support-comparison-semantickitti_08.png', dpi=160)
    plt.close(fig)
    print(json.dumps(dict(status='complete', rows=len(rows), sources=result['sources'][:1])))


if __name__ == '__main__':
    main()
