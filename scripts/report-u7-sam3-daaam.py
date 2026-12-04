#!/usr/bin/env python3
"""Rebuild the frozen SAM3-to-U7 ablation report; incomplete runs stay missing."""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import ROOT, SCENES

spec = importlib.util.spec_from_file_location('report_helper', ROOT / 'scripts/report-outdoor-unified-candidate.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
RUNS = Path('/runs/outdoor-daaam-sam3-20260922')
BASE = Path('/runs/outdoor-common-environments-v1')
NAME = 'U7-SAM3-PVS-grid'


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), p50=float(np.median(a)), p95=float(np.percentile(a, 95))) if len(a) else None


def checked_record(value):
    actual = record(Path(value['path']))
    if actual['sha256'] != value['sha256']:
        raise ValueError('Source changed: ' + value['path'])
    return actual


def overlay(rgb, item):
    checked_record(item['output'])
    with np.load(item['output']['path']) as z:
        shape = tuple(z['mask_shape'].astype(int))
        masks = np.unpackbits(z['packed_masks'], axis=1, count=shape[1] * shape[2]).reshape(shape).astype(bool)
    if masks.shape[1:] != rgb.shape[:2]:
        raise ValueError('Proposal overlay resolution mismatch')
    result = rgb.astype(float) / 255
    colors = np.random.default_rng(0).uniform(.1, .95, (len(masks), 3))
    for i in np.argsort(-masks.sum(axis=(1, 2)), kind='stable'):
        result[masks[i]] = .45 * result[masks[i]] + .55 * colors[i]
    return result


def proposals_plot(dataset, manifest, output):
    reference = h.read(manifest['reference_sensor_manifest']['path'])
    refs = {r['frame_id']: r for r in reference['frames']}
    selected = [manifest['frames'][i] for i in np.linspace(0, len(manifest['frames']) - 1, 3).astype(int)]
    fig, axes = plt.subplots(3, 3, figsize=(14, 9))
    for col, item in enumerate(selected):
        checked_record(item['rgb'])
        with np.load(item['output']['path']) as z:
            height, width = z['mask_shape'][1:]
        rgb = np.asarray(Image.open(item['rgb']['path']).convert('RGB').resize((int(width), int(height))))
        axes[0, col].imshow(rgb)
        axes[0, col].set_title('Frame ' + str(item['frame_id']))
        axes[1, col].imshow(overlay(rgb, refs[item['frame_id']]))
        axes[2, col].imshow(overlay(rgb, item))
    for row, label in zip(axes, ('RGB', 'U7 FastSAM proposals', 'SAM3 PVS-grid proposals')):
        row[0].set_ylabel(label)
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(dataset + ' — first / middle / last; RGB resized to frozen proposal raster; colors ≠ track IDs')
    fig.tight_layout(); fig.savefig(output / ('proposals-' + dataset + '.png'), dpi=130); plt.close(fig)


def daaam_plots(output):
    """Show native output coverage, not a guessed dense semantic completion."""
    for path in sorted(RUNS.glob('daaam-surface-*/manifest.json')):
        m = h.read(path); dataset = m['dataset']
        condition = path.parent.name[len('daaam-surface-'):]
        checked_record(m['surface']); checked_record(m['run_status'])
        run_status = h.read(m['run_status']['path'])
        run = Path(m['run_status']['path']).parent
        checked_record(run_status['input'])
        inputs = h.read(run_status['input']['path'])['frames']
        with np.load(m['surface']['path']) as z:
            xyz = z['xyz']; known = z['labels'] != 0
            axes = (0, 1) if dataset == 'kitti360' else (0, 2)
            fig, ax = plt.subplots(figsize=(10, 5))
            grey = np.flatnonzero(~known)[::max(1, int((~known).sum()) // 30000)]
            color = np.flatnonzero(known)[::max(1, int(known.sum()) // 30000)]
            ax.scatter(xyz[grey, axes[0]], xyz[grey, axes[1]], s=.3, c='lightgrey', label='Unknown native support')
            ax.scatter(xyz[color, axes[0]], xyz[color, axes[1]], s=3, c='tab:red', label='Native support with PE class')
            ax.set_aspect('equal'); ax.legend(markerscale=3)
            ax.set(xlabel='World ' + 'XYZ'[axes[0]] + ' (m)', ylabel='World ' + 'XYZ'[axes[1]] + ' (m)',
                   title=f'DAAAM {dataset}: unlabeled support={m["unlabeled_fraction"]:.5%}; not GT accuracy')
            fig.tight_layout(); fig.savefig(output / ('daaam-support-' + condition + '.png'), dpi=140); plt.close(fig)
        fig, axs = plt.subplots(2, 3, figsize=(14, 6))
        selected = np.linspace(0, len(inputs) - 1, 3).astype(int)
        for col, idx in enumerate(selected):
            frame = inputs[idx]; checked_record(frame['rgb'])
            rgb = np.asarray(Image.open(frame['rgb']['path']).convert('RGB'))
            with np.load(run / f'labels-{idx:06d}.npz') as z:
                ids = z['labels']
            if ids.shape != rgb.shape[:2]:
                raise ValueError('Native DAAAM labels/RGB shape mismatch')
            vis = rgb.astype(float) / 255
            for label in np.unique(ids):
                if label == 0:
                    continue
                color = np.random.default_rng(int(label)).uniform(.15, .95, 3)
                vis[ids == label] = .45 * vis[ids == label] + .55 * color
            axs[0, col].imshow(rgb); axs[0, col].set_title('Frame ' + str(frame['original_frame_id']))
            axs[1, col].imshow(vis)
        for row, name in zip(axs, ('RGB', 'Native DAAAM pseudo-ID')):
            row[0].set_ylabel(name)
            for ax in row:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(dataset + ' — fixed first / middle / last; tracked 2D masks ≠ supported 3D objects')
        fig.tight_layout(); fig.savefig(output / ('daaam-proposals-' + condition + '.png'), dpi=130); plt.close(fig)


def instance_support_plot(dataset, output):
    """Same world viewport; colors are within-method IDs, NOT cross-method matches."""
    suffix = 'Downtown' if dataset == 'tartanground' else dataset
    native = RUNS / ('daaam-surface-' + suffix + ('' if dataset == 'tartanground' else '-stereo') + '-epoch')
    if not (native / 'manifest.json').exists():
        return
    candidates = [('U7 FastSAM', BASE / ('full-U7-' + suffix) / 'raw_predictions/gmmap.npz'),
                  (NAME, RUNS / ('u7-sam3-full-' + dataset) / 'raw_predictions/gmmap.npz'),
                  ('DAAAM native object support (diagnostic adapter)', native / 'surface.npz')]
    if not all(p.is_file() for _, p in candidates):
        return
    axes = (0, 1) if dataset == 'kitti360' else (0, 2)
    fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True, sharey=True)
    bounds = []
    for ax, (name, path) in zip(axs, candidates):
        with np.load(path) as z:
            points = z['xyz'][:, axes]; ids = z['instance_ids'].astype(np.uint64)
            bounds.append((points.min(0), points.max(0)))
            grey = np.flatnonzero(ids == 0); known = np.flatnonzero(ids != 0)
            grey = grey[::max(1, len(grey) // 25000)]
            known = known[::max(1, len(known) // 50000)]
            colors = np.stack([((ids[known] * 1664525 + k) % 65521) / 65521 for k in (1013904223, 2654435761, 2246822519)], axis=1)
            ax.scatter(points[grey, 0], points[grey, 1], c='lightgrey', s=.2, rasterized=True)
            ax.scatter(points[known, 0], points[known, 1], c=colors, s=.4, rasterized=True)
            ax.set_title(name + f' — {len(np.unique(ids[ids != 0]))} predicted IDs; this count is not GT accuracy')
            ax.set_ylabel('World ' + 'XYZ'[axes[1]] + ' (m)'); ax.set_aspect('equal')
    lower = np.min([b[0] for b in bounds], axis=0); upper = np.max([b[1] for b in bounds], axis=0)
    axs[0].set_xlim(lower[0], upper[0]); axs[0].set_ylim(lower[1], upper[1])
    axs[-1].set_xlabel('World ' + 'XYZ'[axes[0]] + ' (m)')
    fig.suptitle(dataset + ' — same world viewport; no GT alignment; grey = instance ID0; colors are not matched across methods')
    fig.tight_layout(); fig.savefig(output / ('instance-support-' + dataset + '.png'), dpi=140); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'reports/latest/outdoor_u7_sam3_daaam_20260922')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    registry = ROOT / 'reports/latest/outdoor_scene_entity_owned_20260921/scene_wise.json'
    rows = []; failures = []; paired = []
    keep = {'GMMap-U7', 'RayFronts', 'OVI-adapted', 'FindAnything-adapted', 'FindAnything-StereoSmall-adapted'}
    for r in h.read(registry)['rows']:
        if r['method'] not in keep:
            continue
        r = dict(r)
        for source in r.get('sources', []):
            checked_record(source)
        r['reused_registry'] = record(registry)
        rows.append(r)
    for dataset, scene in SCENES.items():
        run = RUNS / ('u7-sam3-full-' + dataset)
        row = dict(dataset=dataset, scene=scene, method=NAME, status='pending', metrics=None)
        rows.append(row)
        status_file = run / 'unified_status.json'
        if not status_file.exists():
            continue
        status = h.read(status_file); row['status'] = status['status']
        if status['status'] != 'complete':
            failures.extend(status.get('failures', [])); continue
        try:
            base = BASE / ('full-U7-' + ('Downtown' if dataset == 'tartanground' else dataset))
            manifest = h.read(run / 'manifest.json'); old = h.read(base / 'manifest.json')
            config = h.read(run / 'resolved_config.json'); old_config = h.read(base / 'resolved_config.json')
            if config != old_config:
                raise ValueError('Frozen U7 resolved config changed')
            if manifest['selected_frames'] != old['selected_frames'] or manifest['failures']:
                raise ValueError('Frame selection/failure mismatch')
            proposal = h.read(status['proposal_manifest']['path']); checked_record(status['proposal_manifest'])
            if proposal['status'] != 'complete' or proposal['selected_frames'] != manifest['selected_frames']:
                raise ValueError('Incomplete SAM3 proposals')
            if proposal['gt_used'] or proposal['semantic_labels_used']:
                raise ValueError('Forbidden prompt information')
            row.update(status='validated_complete', metrics=h.finite(h.evaluate_metrics(dataset, run)),
                       frames=len(manifest['selected_frames']),
                       sources=[record(run / f) for f in ('manifest.json', 'resolved_config.json', 'scene_metrics.json')],
                       frontend_manifest=record(Path(status['proposal_manifest']['path'])))
            metrics_file = run / 'evaluation' / {'kitti360': 'scene_metrics.json', 'semantickitti': 'metrics.json', 'tartanground': 'summary.json'}[dataset]
            row['sources'].append(record(metrics_file))
            if dataset == 'kitti360':
                final_eval = h.read(metrics_file)
                row['sources'].extend(record(Path(final_eval[k + '_eval']['result'])) for k in ('semantic', 'instance'))
            row['frontend'] = {k: proposal.get(k) for k in ('checkpoint', 'upstream_commit', 'gpu', 'device_name', 'load_seconds', 'warmup_seconds', 'peak_vram_bytes')}
            row['frontend'].update(inference_s=stats([x['network_s'] for x in proposal['frames']]),
                                   processing_and_write_s=stats([x['processing_and_write_s'] for x in proposal['frames']]),
                                   masks=stats([x['cached_masks'] for x in proposal['frames']]))
            timing = h.read(run / 'frame_timing.json')
            row['timing'] = {k: stats([x[k] for x in timing if k in x]) for k in
                            ('frame_processing_wall_s', 'frame_input_s', 'segmentation_s', 'gmmap_integration_s', 'online_instance_s', 'object_language_bank_s')}
            row['resources'] = dict(peak_rss_bytes=manifest['peak_rss_bytes'], peak_vram_bytes=manifest['peak_vram_bytes'],
                                    wall_timing=manifest['wall_timing'], map=h.compact_resources(h.read(run / 'scene_metrics.json')['gmmap']))
            ref = next(r for r in rows if r['method'] == 'GMMap-U7' and r['scene'] == scene)
            scalar = ('semantic_miou', 'semantic_fmiou', 'semantic_macc', 'semantic_accuracy', 'instance_ap25', 'instance_ap50', 'instance_ap75')
            paired.append(dict(scene=scene, identical_resolved_config=True, identical_frames=True,
                               delta={k: row['metrics'][k] - ref['metrics'][k] for k in scalar if k in row['metrics'] and k in ref['metrics']}))
            before = ref['metrics'].get('class_iou', ref['metrics'].get('per_class_iou'))
            after = row['metrics'].get('class_iou', row['metrics'].get('per_class_iou'))
            if isinstance(before, dict) and isinstance(after, dict):
                names = list(before)
                before, after = [before[n] for n in names], [after[n] for n in names]
            elif isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
                names = [str(i) for i in range(len(before))]
                if dataset == 'semantickitti' and len(before) == len(h.SK_NAMES):
                    names = list(h.SK_NAMES)
            else:
                names = []
            if names:
                before = np.asarray([np.nan if v is None else v for v in before])
                after = np.asarray([np.nan if v is None else v for v in after])
                fig, ax = plt.subplots(figsize=(12, 4)); xs = np.arange(len(names))
                ax.bar(xs - .2, before, .4, label='U7 FastSAM')
                ax.bar(xs + .2, after, .4, label=NAME)
                ax.set_xticks(xs); ax.set_xticklabels(names, rotation=65, ha='right')
                ax.set(ylabel='Semantic class IoU', title=scene + ' — complete class order, absent GT is missing not zero')
                ax.legend(); fig.tight_layout(); fig.savefig(a.output / ('paired-classes-' + dataset + '.png'), dpi=150); plt.close(fig)
            fig, axes = plt.subplots(2, 1, figsize=(10, 6))
            old_timing = h.read(base / 'frame_timing.json')
            axes[0].plot([x['frame_processing_wall_s'] for x in old_timing], lw=.6, label='U7 cached FastSAM')
            axes[0].plot([x['frame_processing_wall_s'] for x in timing], lw=.6, label='U7 cached SAM3')
            axes[0].set_ylabel('Mapping wall s/frame'); axes[0].legend()
            axes[1].plot([x['network_s'] for x in proposal['frames']], lw=.6, label='SAM3 inference')
            axes[1].plot([x['processing_and_write_s'] for x in proposal['frames']], lw=.6, label='Frontend incl. selection/cache write')
            axes[1].set(xlabel='Selected frame index', ylabel='Frontend s/frame'); axes[1].legend()
            fig.suptitle(scene + ' — frontend cache is not free; not end-to-end FPS')
            fig.tight_layout(); fig.savefig(a.output / ('timing-' + dataset + '.png'), dpi=140); plt.close(fig)
            h.plot_ellipsoids(dataset, run, a.output)
            proposals_plot(dataset, proposal, a.output)
        except Exception as e:
            row.update(status='validation_failed', metrics=None)
            failures.append(dict(scene=scene, error=str(e)))
    for f in sorted(RUNS.glob('*/failure.json')):
        failures.append(dict(source=record(f), failure=h.read(f)))
    result = dict(status='complete' if sum(r['method'] == NAME and r['status'] == 'validated_complete' for r in rows) == 3 else 'in_progress',
                  rows=rows, paired=paired, failures=failures, seed_std=None, bootstrap95=None,
                  limitations='Three different native development protocols, seed0: no cross-dataset mean or significance claim. SAM3 image PVS grid, not video tracking. DAAAM metrics absent until official pipeline and evaluator complete.')
    h.write(a.output / 'scene_wise.json', h.finite(result))
    daaam_plots(a.output)
    for dataset in SCENES:
        instance_support_plot(dataset, a.output)
    for scene in SCENES.values():
        chart_rows = [dict(r, method='U7 original' if r['method'] == 'GMMap-U7' else r['method']) for r in rows]
        # The helper compares against published-method adapters. U7 changes are also shown below.
        h.plot_class_comparison(scene, chart_rows, a.output, primary_method=NAME)
    fmt = lambda v: 'N/A' if v is None else f'{v:.5f}'
    lines = ['# SAM3 → frozen U7 / official DAAAM execution', '',
             'Only proposal masks change. U7 geometry, association, structural/language modules and evaluator stay frozen. Same full frame lists; no GT/text prompts. Existing baselines are reused, not rerun.', '',
             '## Semantics', '', '| Scene | Method | Status | mIoU | f-mIoU | mAcc | Accuracy |', '|---|---|---|---:|---:|---:|---:|']
    for scene in SCENES.values():
        for r in rows:
            if r['scene'] == scene:
                m = r.get('metrics') or {}
                lines.append('| ' + ' | '.join([scene, r['method'], r['status']] + [fmt(m.get(k)) for k in ('semantic_miou', 'semantic_fmiou', 'semantic_macc', 'semantic_accuracy')]) + ' |')
    lines += ['', '## KITTI-360 instances (official building/car)', '', '| Method | AP25 | AP50 | AP75 | APall |', '|---|---:|---:|---:|---:|']
    for r in rows:
        if r['scene'] == SCENES['kitti360']:
            m = r.get('metrics') or {}
            lines.append('| ' + ' | '.join([r['method']] + [fmt(m.get(k)) for k in ('instance_ap25', 'instance_ap50', 'instance_ap75', 'instance_ap')]) + ' |')
    lines += ['', '## SemanticKITTI instances / panoptic (F1 is not AP)', '', '| Method | Matched mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['scene'] != SCENES['semantickitti']:
            continue
        m = r.get('metrics') or {}; inst = m.get('instance') or {}; pq = m.get('panoptic') or {}; four = m.get('four_d_panoptic') or {}
        vals = [inst.get('matched_instance_miou', inst.get('matched_miou'))]
        vals += [inst.get('one_to_one_f1_' + k, inst.get('f1_' + k)) for k in ('25', '50', '75')]
        vals += [pq.get('pq_mean', pq.get('pq')), four.get('lstq')]
        lines.append('| ' + ' | '.join([r['method']] + [fmt(v) for v in vals]) + ' |')
    lines += ['', 'Downtown has no verified persistent 3D instance GT: instance metrics N/A, not zero.', '',
              'KITTI-360: 955 posed frames / 44 static GT windows / Cityscapes19. SemanticKITTI08: 4071 scans / official19 / final-map retrospective NN≤0.5m, not causal online recognition. Downtown: 103 frames / RayFronts32 / 1m grid, k=5.',
              'FindAnything-StereoSmall is the user-approved existing checkpoint, not paper-default UniMatch. OVI/FindAnything are sensor/protocol adapters; semantic-only baselines have no invented instance predictions.',
              'One development trajectory per dataset, seed0. No seed std/scene bootstrap CI or statistically significant claim. Different datasets/protocols are not pooled.', '',
              'Interpretation and cost: [three-scene SAM3 conclusions (Chinese)](SAM3结论.md).', '',
              'Visualization: `proposals-*.png` (fixed first/middle/last, not cherry-picked), `ellipsoids-*.png` (occupied/free rows, labeled world axes), `timing-*.png`, `class-comparison-*.png`, `instance-support-*.png` (same world viewport, within-method instance colors, ID0 grey). Negative coordinates do not imply upside-down images.', '',
              'Official DAAAM: [native execution and dense-output diagnostic](DAAAM.md), with complete provenance in `daaam_status.json`. Dense diagnostic results are not its published NaVQA/SG3D scores and do not establish superiority over DAAAM. Raw runs, checkpoints, caches and logs stay under `/runs/outdoor-daaam-sam3-20260922/`.']
    (a.output / 'README.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=result['status'], paired=paired, failures=failures)))


if __name__ == '__main__':
    main()
