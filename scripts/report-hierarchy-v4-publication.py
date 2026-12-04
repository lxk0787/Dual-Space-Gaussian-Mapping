#!/usr/bin/env python3
"""Validate exact publication evidence, report all timing samples and failures."""
import argparse
import ast
import json
from pathlib import Path
import platform
import shutil
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT/'reports/latest/hierarchical_observed_support_v3_20261009'


def read(path): return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(); p.add_argument('--runs', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path); a = p.parse_args()
    results = {}; files = {}; validated = a.runs/'validated'
    for scene in ('office0', 'kitti360-0000'):
        results[scene] = {}
        for engine in ('reference', 'current'):
            rows = []
            for trial in (2, 3, 4):
                folder = validated/f'{scene}-{engine}-{trial}'
                manifest = read(folder/'manifest.json'); result = read(folder/'result.json')
                if manifest['status'] != 'complete' or not result['archive_arrays_bitwise_exact']:
                    raise ValueError('failed/missing parity')
                for path, sha in manifest['source_sha256'].items():
                    if digest(path) != sha: raise ValueError('source changed '+path)
                if scene == 'kitti360-0000' and not result['published_model_exact']: raise ValueError('model changed')
                rows.append(result); files[str(folder/'result.json')] = digest(folder/'result.json')
            results[scene][engine] = dict(samples=rows, statistics={
                key:dict(mean=float(np.mean([r[key] for r in rows])), median=float(np.median([r[key] for r in rows])),
                         std=float(np.std([r[key] for r in rows])), repeats=len(rows))
                for key in ('load_s', 'save_s', 'build_s', 'peak_rss_through_load', 'peak_rss_through_build', 'peak_rss_through_save')
                if rows[0].get(key) is not None})
        reference = results[scene]['reference']['samples'][0]
        for records in results[scene].values():
            for record in records['samples']:
                if reference['array_sha256'] != record['array_sha256'] or reference['source_sha256'] != record['source_sha256']:
                    raise ValueError('not the same exact workload')
    full = results['kitti360-0000']['current']['samples'][0]
    if not full['full_readout_exact'] or full['decoded_points'] != 1635788: raise ValueError('missing full outdoor parity')
    indoor = read(validated/'office0-final-parity/result.json')
    if not indoor['all_local_arrays_exact'] or indoor['points'] != 5093892: raise ValueError('missing full indoor parity')
    if indoor['code_sha256'] != digest(ROOT/'src/gmmapro/core/observed_surface.py'): raise ValueError('indoor source changed')
    # Decode and semantics are unchanged, not simply coincidentally equal APs.
    path = 'src/gmmapro/core/observed_surface.py'
    original = subprocess.check_output(['git', 'show', '46d71be:'+path], text=True)
    nodes = lambda code: {n.name:ast.dump(n, include_attributes=False) for n in ast.parse(code).body if isinstance(n, ast.ClassDef)}
    if nodes(original)['FiniteSurfaceQuery'] != nodes((ROOT/path).read_text())['FiniteSurfaceQuery']:
        raise ValueError('query algorithm changed')
    for path in ('src/gmmapro/core/ownership_semantics.py', 'src/gmmapro/outdoor/view_split_language.py'):
        if subprocess.check_output(['git', 'show', '46d71be:'+path]) != (ROOT/path).read_bytes(): raise ValueError('semantic policy changed')
    tests = {}
    for name in ('tests', 'ctest'):
        path = validated/(name+'.xml'); root = ET.parse(path).getroot()
        suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
        counts = {key:sum(int(s.get(key, 0)) for s in suites) for key in ('tests', 'failures', 'errors', 'skipped')}
        if counts['failures'] or counts['errors']: raise ValueError('test suite failed')
        tests[name] = dict(counts=counts, source=str(path), sha256=digest(path))
    audit = read(a.runs/'feature_cache_audit_final.json')
    if audit['status'] != 'complete' or audit['frames'] != 955: raise ValueError('missing full cache audit')
    a.output.mkdir(parents=True, exist_ok=True)
    historical = read(PREVIOUS/'scene_wise.json')
    selected = []
    for r in historical:
        if (r['scene']=='office0' and r['method']=='v2') or (r['scene']=='kitti360-0000' and r['method'] in ('v2', 'v2-identity-only')):
            selected.append(dict(scene=r['scene'], condition=r['method']+' + v4 exact engineering', metrics=r['metrics'],
                                 score_reused=True, scope='frozen prediction equivalence, not a new mapping run', source=r['source']))
    failures = [dict(path=str(path), details=read(path)) for path in a.runs.glob('**/manifest.json') if read(path)['status']=='failed']
    atomic_json(a.output/'benchmark.json', results)
    atomic_json(a.output/'scene_wise.json', selected)
    atomic_json(a.output/'aggregate.json', {r['scene']+'/'+r['condition']:{
        'n_scenes':1, 'n_seeds':1, 'ci_informative':False,
        'metrics':{key:dict(mean=value, scene_std=0., seed_std=None, scene_bootstrap_95ci=[value,value])
                   for key,value in r['metrics'].items() if value is not None}}
        for r in selected})
    atomic_json(a.output/'historical_comparison.json', historical)
    atomic_json(a.output/'feature_cache_audit.json', audit)
    atomic_json(a.output/'validation.json', dict(tests=tests, indoor=indoor, outdoor_full_parity=full,
        failures=failures, performance_repeat_count=3, performance_repeats_are_not_accuracy_seeds=True,
        platform=platform.platform(), device='CPU only', raw_result_sha256=files,
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()))
    atomic_json(a.output/'summary.json', dict(status='complete', accuracy_thresholds_changed=False,
        semantic_candidate_enabled=False, full_mapping_rerun=False, end_to_end_speed_measured=False,
        finite_surface_query_ast_unchanged=True, serialized_arrays_exact=True,
        statistics_scope='one development scene per domain, seed 0 frozen accuracy; no informative multi-scene CI',
        failed_attempt_count=len(failures)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for ax, scene in zip(axes, ('office0', 'kitti360-0000')):
        names = ['load_s', 'save_s'] if scene == 'office0' else ['load_s', 'build_s', 'save_s']
        for index, engine in enumerate(('reference', 'current')):
            stats = results[scene][engine]['statistics']
            ax.bar(np.arange(len(names))+(index-.5)*.36, [stats[n]['median'] for n in names], .35, label=engine)
            for j, name in enumerate(names):
                ax.scatter(np.full(3, j+(index-.5)*.36), [r[name] for r in results[scene][engine]['samples']], s=14, c='black')
        ax.set_xticks(range(len(names)), [n.replace('_s', '') for n in names]); ax.set_ylabel('Seconds')
        ax.set_title(scene+' isolated operations'); ax.legend()
    fig.savefig(a.output/'operation_times.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    names = ['peak_rss_through_load', 'peak_rss_through_build', 'peak_rss_through_save']
    for index, engine in enumerate(('reference', 'current')):
        stats = results['kitti360-0000'][engine]['statistics']
        ax.bar(np.arange(3)+(index-.5)*.36, [stats[n]['median']/1e9 for n in names], .35, label=engine)
    ax.set_xticks(range(3), ['through load', 'through model build', 'through save'])
    ax.set_ylabel('Process high-water RSS (GB, decimal)'); ax.legend()
    ax.set_title('KITTI-360 cumulative phase peaks, not whole mapper memory')
    fig.savefig(a.output/'phase_peak_memory.png', dpi=160); plt.close(fig)
    reused = {}
    for name in ('office0_ellipsoid_rows.png', 'kitti360-0000_ellipsoid_rows.png', 'office0_semantic_qualitative.png'):
        shutil.copy2(PREVIOUS/name, a.output/name)
        reused[name] = dict(source=str(PREVIOUS/name), sha256=digest(PREVIOUS/name), reason='unchanged geometry/prediction')
    atomic_json(a.output/'reused_visualizations.json', reused)
    print(json.dumps({scene:{engine:data['statistics'] for engine,data in engines.items()} for scene,engines in results.items()}), flush=True)


if __name__ == '__main__': main()
