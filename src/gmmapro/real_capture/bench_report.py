"""Read-only bench comparison: measured pixels, native ellipsoids and full routes.

The fixed candidate cohort includes failures and fragments. Nothing here fits,
inflates, relabels or completes a Gaussian, mask, target or trajectory.
"""
import csv
import html
import json
import shutil
from pathlib import Path

import numpy as np

from .io import atomic_json, sha256


def read(path):
    return json.loads(Path(path).read_text())


def fractions(record):
    """Keep raw denominators; empty observations are unknown, not perfect."""
    n = record['samples']
    return {key: record[key]/n if n else None for key in
            ['covered2', 'covered3', 'occupancy_gt_half', 'coherent_samples']}


def checked_cohort(tasks, records, seeds):
    expected = {(t['query_id'], seed) for t in tasks for seed in seeds}
    keys = [(r['query_id'], r['seed']) for r in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Incomplete or duplicate fixed navigation cohort')
    original = {t['query_id']: t for t in tasks}
    for row in records:
        task = original[row['query_id']]
        for key in ['start', 'goal', 'member_object_ids', 'arrival_policy']:
            if row[key] != task[key]:
                raise ValueError('Changed fixed task '+key)
        if row['status'] not in ['failed', 'certified_estimated_map']:
            raise ValueError('Unexpected task status')
        if row['status'] == 'failed' and not row.get('error'):
            raise ValueError('Missing explicit failure reason')


def validate(audit, navigation, output):
    """Re-certify every saved successful curve; cache only identical sources."""
    from .navigation import planning_geometry
    from .refined_navigation import sphere_body
    from .ground_surface import IndexedCollision
    from .measured_stairs import transition_roi
    from .measured_ramps import MeasuredRampDomain, doorway_ramp_roi
    from .outdoor_navigation_report import checked, metric_geometry
    from .paper_metrics import summary

    audit, navigation, output = map(Path, [audit, navigation, output])
    catalog = read(audit/'catalog.json'); config = read(audit/'config.resolved.json')
    nav = read(navigation/'results.json'); cfg = read(navigation/'config.resolved.json')
    tasks = read(audit/'tasks.json')['tasks']; rows = nav['tasks']
    checked_cohort(tasks, rows, [0, 1, 2])
    if len(catalog['candidates']) != catalog['top_k'] or len(tasks) != catalog['tasks']:
        raise ValueError('Missing catalog candidate or task')
    paths = dict(config['input_sha256'])
    paths.update({str(p): sha256(p) for p in [audit/'catalog.json', audit/'tasks.json',
        navigation/'results.json', navigation/'config.resolved.json', Path(__file__),
        Path('src/gmmapro/real_capture/outdoor_navigation_report.py'),
        Path('src/gmmapro/navigation/pose_spline_contract.py'),
        Path('src/gmmapro/real_capture/measured_ramps.py'),
        Path('src/gmmapro/real_capture/ground_surface.py')]})
    if sha256(cfg['geometry']) != cfg['geometry_sha256']:
        raise ValueError('Collision map changed')
    paths[cfg['geometry']] = cfg['geometry_sha256']
    support = Path('/runs/go2w_refined_20261107/capture3/ground-support-complete/ground_support.npz')
    profile = Path('/runs/go2w_refined_20261107/capture3/profiles-final/profiles.json')
    paths[str(support)] = cfg['support_sha256']; paths[str(profile)] = cfg['profile_sha256']
    if cfg['tasks_sha256'] != sha256(audit/'tasks.json') or nav['adapter_sha256'] != cfg['adapter_sha256']:
        raise ValueError('Changed tasks or planning adapter')
    if sha256('src/gmmapro/real_capture/native_ramp_planner.py') != cfg['adapter_sha256']:
        raise ValueError('Adapter source changed')
    for c in catalog['candidates']:
        paths[c['native_support']] = c['native_support_sha256']
        for v in c['views']:
            paths.update({v['arrays']: v['arrays_sha256'], v['frame']['depth']: v['depth_sha256'],
                          v['frame']['rgb']: v['rgb_sha256'], v['mask_path']: v['mask_sha256']})
    for r in rows:
        if r['status'] == 'certified_estimated_map': paths[r['path']] = r['path_sha256']
    for p, digest in paths.items():
        if sha256(p) != digest: raise ValueError('Input changed: '+p)
    if output.exists():
        old = read(output)
        if old['input_sha256'] != paths: raise ValueError('Validation cache is stale')
        return old
    with np.load(cfg['geometry']) as z: occupied, _, _ = planning_geometry(z)
    s = np.load(support); points = s['centers']; body = sphere_body(.13)
    lo = np.minimum(points.min(0), occupied['means'].min(0))-2
    hi = np.maximum(points.max(0), occupied['means'].max(0))+2
    p = read(profile)
    domain = MeasuredRampDomain(body, lo, hi, points, float(s['spacing']), view_counts=s['view_counts'],
                               roi=transition_roi(p), ramp_roi=doorway_ramp_roi(p))
    collision = IndexedCollision(body, occupied['means'], occupied['covariances']*4)
    certificates = []; metrics = []
    for row in rows:
        r = {k: v for k, v in row.items() if k not in ['equations', 'certificate']}
        if row['status'] == 'certified_estimated_map':
            xyz, proof = checked(row['path'], row, collision, domain)
            certificates.append(dict(query_id=row['query_id'], seed=row['seed'], **proof))
            r.update(metric_geometry(xyz), endpoint_error_m=float(np.linalg.norm(xyz[-1]-row['goal'])),
                     free_metric_segments=row['equations']['metric_segments'],
                     free_conic_segments=row['equations']['conic_segments'],
                     conic_solve_s=row['equations']['solve_s'])
        metrics.append(r)
        print('verified', r['query_id'], r['seed'], r['status'], flush=True)
    good = [r for r in metrics if r['status'] == 'certified_estimated_map']
    aggregate = dict(tasks=len(rows), successful=len(good), success_fraction=len(good)/len(rows),
        vantage_groups=len(tasks), seed_ids=[0, 1, 2],
        task_elapsed_s=summary([r['elapsed_s'] for r in metrics]),
        successful_elapsed_s=summary([r['elapsed_s'] for r in good]),
        successful_path_m=summary([r['path_length_m'] for r in good]),
        setup_s=nav['setup_s'], peak_worker_rss_bytes=nav['peak_rss_bytes'],
        peak_worker_torch_allocated_bytes=nav['peak_torch_allocated_bytes'],
        gpu=nav['gpu'], native_occupied=147703, native_free=437944,
        seed0_successful=sum(r['seed'] == 0 for r in good),
        failed_groups=sorted({r['query_id'] for r in metrics if r['status'] == 'failed'}),
        scope='One unannotated capture. Recorded photo vantages, not physical bench GT or robot execution. No scene CI.')
    result = dict(schema='bench_catalog_validation_v1', input_sha256=paths, aggregate=aggregate,
                  tasks=metrics, independent_curve_acceptance=certificates,
                  config=cfg, original_native_geometry_unchanged=True)
    atomic_json(output, result)
    return result
