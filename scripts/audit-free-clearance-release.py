#!/usr/bin/env python3
"""Independent published-artifact audit + same-task engineering tradeoffs."""
import importlib.util
import json
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.navigation.ompl_common import save, sha


def main():
    repo = Path(__file__).resolve().parents[1]
    report = repo/'reports/latest/navigation_free_clearance_20261105'
    read = lambda p: json.loads(Path(p).read_text())
    release = read(report/'release_validation.json')
    assert release['records'] == 9900 and release['new_records'] == 2700 and release['missing'] == 0
    for name, digest in release['artifacts'].items(): assert sha(report/name) == digest, name
    spec = importlib.util.spec_from_file_location('published_clearance', repo/'scripts/report-free-clearance-navigation.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert sha(repo/'scripts/report-free-clearance-navigation.py') == release['producer_sha256']
    scene_rows = read(report/'scene_wise.json'); by = {(r['scene'], r['method']): r for r in scene_rows}
    assert len(by) == 330
    sources = read(report/'sources.json'); assert len(sources) == len({r['path'] for r in sources}) == 9900
    new_hashes = 0
    for record in sources:
        path = Path(record['path'])
        if path.parent.name in mod.NEW:
            assert sha(path) == record['sha256'], path
            new_hashes += 1
    assert new_hashes == 2700
    root = Path('/runs/navigation-free-clearance-full-v2')
    for scene, method in by:
        if method not in mod.NEW: continue
        complete = read(root/'workers'/scene/method/'complete.json')
        assert (complete['queries'], complete['success']) == (by[scene, method]['requests'], by[scene, method]['successes'])
    aggregate = {r['method']: r for r in read(report/'aggregate.json') if r['group'] == 'all'}
    timing = read(report/'same_gpu_timing.json'); assert len(timing['rows']) == 144
    latency = {}
    for method in sorted({r['method'] for r in timing['rows']}):
        rows = [r for r in timing['rows'] if r['method'] == method]
        assert len(rows) == 24
        for scene in {r['scene'] for r in rows}:
            rr = [r for r in rows if r['scene'] == scene]
            assert sorted(r['position'] for r in rr) == list(range(6))
            assert {(r['task'], r['repeat']) for r in rr} == {(t, r) for t in range(2) for r in range(3)}
        times = [r['query_s'] for r in rows]
        latency[method] = dict(n=24, mean_s=float(np.mean(times)), p50_s=float(np.percentile(times, 50)),
            p95_s=float(np.percentile(times, 95)), max_s=float(max(times)), scenes=4)
    scenes = sorted({r['scene'] for r in scene_rows}); comparisons = {}
    for key in ['arc_length_m_mean', 'curvature_energy_per_m_mean', 'normalized_jerk_energy_mean', 'sampled_surface_clearance_min_m_mean']:
        delta = [by[s, 'splat_clearance_conic'][key]-by[s, 'splat_clearance_corridor'][key] for s in scenes]
        comparisons[key] = mod.old.interval(delta)
    save(report/'same_gpu_latency_distribution.json', dict(methods=latency, timing_sha256=sha(report/'same_gpu_timing.json'),
        note='Point estimates from24 same-GPU timings/method on4 development scenes. Use same_gpu_paired.json for paired scene mean CIs. Not full-test timing or physical validation.'))
    save(report/'conic_vs_primary.json', dict(base='splat_clearance_corridor', candidate='splat_clearance_conic',
        all_same_900_success_cases=all(aggregate[m]['successes'] == 900 for m in ['splat_clearance_corridor', 'splat_clearance_conic']),
        scene_paired_quality_delta=comparisons,
        note='Post-hoc tradeoff analysis, NOT a change to the preregistered primary or parameters.'))
    save(report/'hardware_snapshot.json', dict(nvidia=subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,name,driver_version', '--format=csv'], text=True),
        recorded_query_gpu=timing['gpu'], note='Read-only post-run device/driver snapshot. Resource load is not claimed exclusive.'))
    methods = ['splat_ground', 'splat_ground_free_corridor', 'splat_free_corridor_metric']+mod.NEW
    labels = ['Splat ground', 'Legacy free corridor', 'Previous free QP', 'Sparse-equivalent QP', 'Free corridor + clearance', 'Free SOCP + clearance']
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes[0, 0].bar(range(6), [aggregate[m]['successes'] for m in methods], color=['#727b88']*3+['#99ada1', '#168364', '#ce6735'])
    axes[0, 0].set_ylim(0, 930); axes[0, 0].set_ylabel('Physically accepted /900 (full axis)')
    for i, m in enumerate(methods): axes[0, 0].text(i, aggregate[m]['successes']+5, str(aggregate[m]['successes']), ha='center')
    axes[0, 1].bar(range(6), [latency[m]['mean_s'] for m in methods]); axes[0, 1].set_ylabel('Matched query mean / seconds')
    axes[0, 1].set_title('Four dev scenes, six balanced positions, shared GPU')
    axes[1, 0].bar(range(6), [aggregate[m]['scene_statistics']['sampled_surface_clearance_min_m_mean']['mean']*1000 for m in methods])
    axes[1, 0].set_ylabel('Macro minimum-clearance diagnostic / mm')
    axes[1, 0].set_title('Each success subset differs: paired deltas in JSON')
    axes[1, 1].bar(range(6), [aggregate[m]['peak_rss_bytes']/1e9 for m in methods]); axes[1, 1].set_ylabel('Observed peak process RSS / GB')
    axes[1, 1].set_title('Separate full batches; VRAM and native map size unchanged')
    for ax in axes.ravel():
        ax.set_xticks(range(6)); ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=9); ax.grid(axis='y', alpha=.2)
    fig.suptitle('Native-free planning: success + clearance + sparse computation\nCosts remain: longer / higher-curvature paths than base Splat; not certified physical probability', fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(report/'summary_advantages.png', dpi=155); plt.close(fig)
    save(report/'independent_audit.json', dict(valid=True, source_sha256=sha(__file__),
        producer_sha256=release['producer_sha256'], records=9900, new_prediction_hashes_checked=2700,
        worker_summaries_checked=90, balanced_timing_queries=144,
        supplement_sha256={n: sha(report/n) for n in ['same_gpu_latency_distribution.json', 'conic_vs_primary.json', 'summary_advantages.png', 'hardware_snapshot.json']}))
    print('Independent release audit passed', report)


if __name__ == '__main__': main()
