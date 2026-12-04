#!/usr/bin/env python3
"""Validated all-method comparison, paired quality and layered 3D gallery."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import platform
from functools import lru_cache
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from gmmapro.navigation.ompl_common import save, sha, ray_scene
from gmmapro.navigation.pose_spline_contract import bernstein_matrix

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('rich_previous', REPO/'scripts/report-free-equations-navigation.py')
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
NEW = ['splat_sparse_corridor', 'splat_clearance_corridor', 'splat_clearance_conic']
METHODS = old.BASE+old.NEW+NEW
SELECT = ['splat_ground', 'splat_ground_free_corridor', 'ground_rrt_uncapped',
          'splat_sparse_corridor', 'splat_clearance_corridor', 'splat_clearance_conic']
LABELS = ['Splat ground', 'Legacy free corridor', 'RRT uncapped', 'Sparse free QP',
          'Free corridor + clearance', 'Free SOCP + clearance']
COLORS = ['#6551a1', '#e29a29', '#4578b9', '#a35b8c', '#13815d', '#df4b45']
read = old.read


@lru_cache(None)
def differential_basis(degree):
    t, w = np.polynomial.legendre.leggauss(64)
    t = (t+1)/2
    return bernstein_matrix(degree-1, t), bernstein_matrix(degree-2, t), w/2


def geometric_turning(spans, path):
    """Parameterization-invariant geometric diagnostics, not gait dynamics."""
    if spans is None:
        edges = np.diff(np.asarray(path)[:, :3], axis=0)
        edges = edges[np.linalg.norm(edges, axis=1) > 1e-10]
        unit = edges/np.linalg.norm(edges, axis=1)[:, None]
        turn = np.arccos(np.clip(np.sum(unit[:-1]*unit[1:], axis=1), -1, 1)).sum()
        return dict(total_turn_rad=float(turn), curvature_energy_per_m=None,
            curvature_note='Polyline corners: total turn defined, squared curvature undefined.')
    cp = np.asarray(spans)[:, :, :3]; degree = cp.shape[1]-1
    if degree < 2:
        return dict(total_turn_rad=None, curvature_energy_per_m=None, curvature_note='Degree below2')
    B1, B2, w = differential_basis(degree)
    v = np.einsum('ti,sik->stk', B1, degree*np.diff(cp, axis=1))
    a = np.einsum('ti,sik->stk', B2, degree*(degree-1)*np.diff(cp, n=2, axis=1))
    speed = np.linalg.norm(v, axis=2); cross = np.linalg.norm(np.cross(v, a), axis=2)
    if np.any(speed <= 1e-10):
        return dict(total_turn_rad=None, curvature_energy_per_m=None,
            curvature_note='Degenerate sampled velocity; not treated as zero bending.')
    return dict(total_turn_rad=float(np.sum(w*cross/speed**2)),
        curvature_energy_per_m=float(np.sum(w*cross**2/speed**5)),
        curvature_note='64-point Gauss-Legendre numerical geometric diagnostic, not exact bound.')


def stats(rows):
    result = old.stat(rows)
    for metric in ['matrix_nnz', 'matrix_bytes', 'clearance_auxiliaries', 'clearance_cost', 'clearance_max_deficit_m']:
        result[metric+'_mean'] = old.average([r['equations'].get(metric) for r in rows])
    for key in ['corridor_hits', 'collision_set_calls', 'seed_nodes_before', 'seed_nodes_after']:
        result[key+'_mean'] = old.average([r.get('free_query', {}).get(key) for r in rows])
    result['success_weighted_directness'] = float(np.mean([
        r['straight_distance_m']/r['quality']['arc_length_m'] if r['success'] else 0. for r in rows]))
    result['budget_success'] = {str(t): sum(r['success'] and r['query_s'] <= t for r in rows)/len(rows)
        for t in [.1, .25, .5, 1, 2, 5, 15, 60]}
    result['physical_with_sampled_clearance'] = {str(t): sum(
        r['success'] and r['quality']['sampled_surface_clearance_min_m'] >= t for r in rows)/len(rows)
        for t in [.005, .01, .02, .05]}
    for key in ['total_turn_rad', 'curvature_energy_per_m']:
        result[key+'_mean'] = old.average([r['quality'].get(key) for r in rows if r['success']])
    return result


def table(rows):
    f = lambda v: '—' if v is None else f'{v:.4g}'
    lines = ['|场景/分组|方法|成功/请求|成功率|宏弧长 m†|query mean/P95 s‡|最小净空均值 m†|jerk能量†|',
             '|---|---|---:|---:|---:|---|---:|---:|']
    for r in rows:
        arc = r.get('scene_statistics', {}).get('arc_length_m_mean', {}).get('mean', r['arc_length_m_mean'])
        lines.append(f"|{r.get('scene',r.get('group'))}|{r['method']}|{r['successes']}/{r['requests']}|{r['success_rate']:.2%}|{f(arc)}|{f(r['query_mean_s'])}/{f(r['query_p95_s'])}|{f(r['sampled_surface_clearance_min_m_mean'])}|{f(r['normalized_jerk_energy_mean'])}|")
    return '\n'.join(lines)


def gallery(scene, rows, out, pdf):
    import plotly.graph_objects as go
    inp = old.INPUTS/scene; packet = read(inp/'tasks.json'); geometry = read(inp/'geometry.json')
    folder = out/'visual_gallery'; folder.mkdir(exist_ok=True)
    chosen = [next(r for r in rows if r['method'] == m and r['seed'] == 0 and r['task'] == 0) for m in SELECT]
    fig = plt.figure(figsize=(19, 13))
    ax = fig.add_subplot(2, 2, 1, projection='3d')
    triangles = np.load(inp/'mesh.npz')['triangles']
    old.asset3d(ax, geometry, packet, False, triangles)
    ax.set_title('COMPLETE original synthetic asset (not camera RGB)')
    ax = fig.add_subplot(2, 2, 2, projection='3d'); old.asset3d(ax, geometry, packet, True)
    for r, label, color in zip(chosen, LABELS, COLORS):
        if r.get('path'):
            p = old.display_path(r)
            ax.plot(*p[:, :3].T, c=color if r['success'] else 'red',
                ls='-' if r['success'] else '--', lw=1.7, label=label)
    old.route_view(ax, chosen, packet); ax.legend(fontsize=8)
    ax.set_title('Roof cutaway + all fixed-task methods (true metric aspect)')
    for index, name, color in [(3, 'occupied', '#ca5b48'), (4, 'free', '#3e9fb4')]:
        ax = fig.add_subplot(2, 2, index, projection='3d'); old.asset3d(ax, geometry, packet, True)
        data = np.load(inp/(name+'_geometry.npz')); count = min(96, len(data['means']))
        ax.scatter(*data['means'].T, s=.08, c=color, alpha=.08, rasterized=True)
        for i in np.linspace(0, len(data['means'])-1, count, dtype=int):
            points = old.wire(data['means'][i], data['covariances'][i], sigma=2 if name == 'occupied' else 3)
            for part in np.split(np.array([[np.nan if v is None else v for v in p] for p in points], float), [17, 34]):
                ax.plot(*part.T, c=color, alpha=.65, lw=.5)
        r = chosen[4]
        if r.get('path'):
            p = old.display_path(r); ax.plot(*p[:, :3].T, c='black' if r['success'] else 'red', lw=2)
        ax.set_title(f"Native {name}: ALL {len(data['means']):,} centers + {count} display ellipsoids\nALL components used in planning, not this display subset")
    fig.suptitle(scene+' | fixed task0 / seed0, not success-selected', fontsize=16)
    fig.tight_layout(h_pad=3); fig.savefig(folder/(scene+'-3d.jpg'), dpi=135); pdf.savefig(fig); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    for method, label, color, ax in zip(SELECT, LABELS, COLORS, axes.ravel()):
        old.floor(ax, geometry, packet)
        rr = [r for r in rows if r['method'] == method and r['seed'] == 0]
        for r in rr:
            if r.get('path'):
                p = old.display_path(r); ax.plot(*p[:, :2].T, color=color if r['success'] else 'red',
                    ls='-' if r['success'] else '--', lw=1)
        ax.set_title(label+f" | {sum(r['success'] for r in rr)}/10")
    fig.suptitle(scene+' | ALL seed0 tasks, dashed red = rejected, XY overview')
    fig.tight_layout(); fig.savefig(folder/(scene+'-paths.jpg'), dpi=130); pdf.savefig(fig); plt.close(fig)
    if 'two_storey' in scene:
        fig, axes = plt.subplots(1, 3, figsize=(21, 7)); threshold = (.55+packet['tasks'][0]['goal'][2])/2
        for level in [0, 1]:
            old.floor(axes[level], geometry, packet, level)
            for r, label, color in zip(chosen, LABELS, COLORS):
                if not r.get('path'): continue
                p = old.display_path(r); keep = p[:, 2] < threshold if level == 0 else p[:, 2] >= threshold
                q = p[:, :2].copy(); q[~keep] = np.nan
                axes[level].plot(*q.T, c=color, lw=1.8, label=label)
            axes[level].set_title('Lower floor' if level == 0 else 'Upper floor (no roof obstruction)')
        for r, label, color in zip(chosen, LABELS, COLORS):
            if not r.get('path'): continue
            p = old.display_path(r); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
            axes[2].plot(s, p[:, 2], c=color, label=label)
        axes[0].legend(fontsize=7); axes[2].set_xlabel('Distance along path / m'); axes[2].set_ylabel('Body center z / m')
        axes[2].grid(alpha=.2); fig.suptitle(scene+' | floor separation is visualization only')
        fig.tight_layout(); fig.savefig(folder/(scene+'-floors.jpg'), dpi=140); pdf.savefig(fig); plt.close(fig)
    plot = go.Figure()
    plot.add_trace(go.Mesh3d(x=triangles[:, :, 0].ravel(), y=triangles[:, :, 1].ravel(), z=triangles[:, :, 2].ravel(),
        i=np.arange(len(triangles))*3, j=np.arange(len(triangles))*3+1, k=np.arange(len(triangles))*3+2,
        color='#aeb9c1', opacity=.13, name='Complete original mesh (toggle)', visible='legendonly', showlegend=True))
    for part in geometry['parts']:
        if part.get('shape') == 'cylinder':
            from gmmapro.navigation.ground_benchmark import cylinder_triangles
            tri = cylinder_triangles(part['center'], part['radius'], part['size'][2])
        else:
            tri = old.box_faces(part)
        deck = part['role'] == 'upper_floor'
        plot.add_trace(go.Mesh3d(x=tri[:, :, 0].ravel(), y=tri[:, :, 1].ravel(), z=tri[:, :, 2].ravel(),
            i=np.arange(len(tri))*3, j=np.arange(len(tri))*3+1, k=np.arange(len(tri))*3+2,
            color='#bd9d72' if part['role'] in ['upper_floor', 'landing', 'stair_tread'] else '#94a6b2',
            opacity=.2 if not deck else .04, visible='legendonly' if deck else True,
            legendgroup='deck' if deck else 'cutaway', showlegend=False, name='Deck toggle' if deck else 'Cutaway asset'))
    for name, color, sigma in [('occupied', '#ca5b48', 2), ('free', '#349db5', 3)]:
        data = np.load(inp/(name+'_geometry.npz')); wires = []
        for i in np.linspace(0, len(data['means'])-1, min(96, len(data['means'])), dtype=int):
            wires.extend(old.wire(data['means'][i], data['covariances'][i], sigma=sigma))
        x, y, z = zip(*wires)
        plot.add_trace(go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(color=color, width=2),
            name=f'Native {name} / 96 display ellipsoids, full map in computation', visible='legendonly'))
    for r, label, color in zip(chosen, LABELS, COLORS):
        if not r.get('path'):
            plot.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], name=label+' NO PATH')); continue
        p = old.display_path(r)
        plot.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines',
            line=dict(color=color if r['success'] else 'red', width=7, dash='solid' if r['success'] else 'dash'),
            name=label+(' ACCEPTED' if r['success'] else ' REJECTED')))
    r = chosen[4]
    if r.get('path'):
        p = old.display_path(r); body = []
        for i in np.linspace(0, len(p)-1, 8, dtype=int): body.extend(old.wire(p[i, :3], np.eye(3)*.23**2))
        x, y, z = zip(*body); plot.add_trace(go.Scatter3d(x=x, y=y, z=z, mode='lines',
            name='Actual .23m sphere proxy', line=dict(color='black', width=2)))
        plot.add_trace(go.Scatter3d(x=p[[0, -1], 0], y=p[[0, -1], 1], z=p[[0, -1], 2],
            mode='markers+text', text=['START', 'GOAL'], marker=dict(size=6)))
    plot.update_layout(title=scene+' | fixed task0 / seed0, complete mesh toggle + roof cutaway',
        scene=dict(aspectmode='data', zaxis_title='z / m'), height=900)
    plot.write_html(folder/(scene+'.html'), include_plotlyjs='../../navigation_free_equations_20261105/visual_gallery/plotly.min.js')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('/runs/navigation-free-clearance-full-v2'))
    p.add_argument('--out', type=Path, default=Path('/runs/navigation-free-clearance-report-v2'))
    p.add_argument('--publish', type=Path, default=REPO/'reports/latest/navigation_free_clearance_20261105')
    args = p.parse_args(); cfg = read(args.root/'manifest.json'); done = read(args.root/'complete.json')
    if args.publish.exists():
        prior = read(args.publish/'release_validation.json')
        assert prior['producer_sha256'] == sha(__file__), 'Use a new release path for changed producer'
        assert all(sha(args.publish/name) == value for name, value in prior['artifacts'].items()), 'Published artifact changed'
        assert prior['records'] == 9900 and prior['missing'] == 0
        print('existing immutable report verified', args.publish, flush=True)
        return
    assert not done['failed_workers'] and done['finished_workers'] == 90
    for name, value in cfg['source']['sources'].items(): assert sha(REPO/name) == value, name
    gate = read('/runs/navigation-free-clearance-dev-v2/gate.json'); assert gate['passed'] and gate['config_sha256'] == cfg['config_sha256']
    scenes = cfg['scenes']; rows = []; sources = []; oldcfg = read('/runs/navigation-free-equations-full-v1/manifest.json')
    old_inventory_path = REPO/'reports/latest/navigation_free_equations_20261105/sources.json'
    old_inventory = {r['path']: r['sha256'] for r in read(old_inventory_path)}
    for scene in scenes:
        for name, value in cfg['inputs'][scene].items():
            assert sha(old.INPUTS/scene/name) == value == oldcfg['inputs'][scene][name]
        mesh_path = old.INPUTS/scene/'mesh.npz'; mesh = ray_scene(np.load(mesh_path)['triangles']); mesh_sha = sha(mesh_path)
        packet = read(old.INPUTS/scene/'tasks.json')
        for method in METHODS:
            root = (args.root if method in NEW else old.RRT if method == 'ground_rrt_uncapped' else
                    old.OLD if method in old.BASE else Path('/runs/navigation-free-equations-full-v1'))
            for seed in [0, 1, 2]:
                for task in range(10):
                    path = root/'workers'/scene/method/f'query-{seed}-{task:02d}.json'; r = read(path)
                    assert (r['scene'], r['method'], r['seed'], r['task']) == (scene, method, seed, task)
                    digest = sha(path)
                    if method not in NEW: assert digest == old_inventory[str(path)], 'frozen baseline changed'
                    sources.append(dict(path=str(path), sha256=digest))
                    if r.get('path'):
                        r['quality'] = old.enriched(r, scene, mesh, mesh_sha)
                        r['quality'].update(geometric_turning(r.get('spans'), r['path']))
                    if r['success']: assert r['physical_validation']['valid'] and r['solver_success']
                    official = r.get('details', {}).get('official', {})
                    r['phases'] = {k: official.get('times_'+k) for k in ['astar', 'collision_set', 'polytope', 'opt']}
                    r['equations'] = r.get('details', {}).get('equations', {})
                    if 'straight_distance_m' not in r:
                        t = packet['tasks'][task]; r['straight_distance_m'] = float(np.linalg.norm(np.array(t['start'])[:3]-np.array(t['goal'])[:3]))
                    r.pop('spans', None)
                    if seed != 0: r.pop('path', None)
                    elif r.get('path'): r['path'] = old.display_path(r).tolist()
                    r['details'] = {key: value for key, value in r.get('details', {}).items() if key in
                        ['first_solution_s', 'shortcut_s', 'iterations', 'nodes', 'edge_checks', 'attempts']}
                    rows.append(r)
        print('metrics complete', scene, flush=True)
    assert len(rows) == 9900
    assert len({(r['scene'], r['method'], r['seed'], r['task']) for r in rows}) == 9900
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    scene_rows = [dict(scene=s, method=m, **stats([r for r in rows if r['scene'] == s and r['method'] == m])) for s in scenes for m in METHODS]
    metrics = ['success_rate', 'arc_length_m_mean', 'query_mean_s', 'sampled_surface_clearance_min_m_mean',
        'normalized_jerk_energy_mean', 'kinematic_retime_s_mean', 'success_weighted_directness',
        'matrix_bytes_mean', 'assembly_s_mean', 'solve_s_mean', 'peak_rss_bytes', 'peak_vram_bytes']
    metrics += ['total_turn_rad_mean', 'curvature_energy_per_m_mean']
    metrics += ['corridor_hits_mean', 'collision_set_calls_mean']
    aggregate = []
    for group in ['all', 'nondevelopment26_exploratory', 'easy', 'medium', 'hard', 'stairs']:
        chosen = [s for s in scenes if group == 'all' or s.startswith(group+'_') or
            (group == 'stairs' and 'two_storey' in s) or
            (group == 'nondevelopment26_exploratory' and s not in cfg['config']['development_scenes'])]
        for method in METHODS:
            rr = [r for r in rows if r['scene'] in chosen and r['method'] == method]
            sr = [r for r in scene_rows if r['scene'] in chosen and r['method'] == method]
            scalar_keys = sorted(set(metrics) | {key for r in sr for key, value in r.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)})
            aggregate.append(dict(group=group, method=method, **stats(rr),
                scene_statistics={key: old.interval([r.get(key) for r in sr]) for key in scalar_keys},
                budget_scene_statistics={key: old.interval([r['budget_success'][key] for r in sr]) for key in sr[0]['budget_success']},
                clearance_threshold_scene_statistics={key: old.interval([r['physical_with_sampled_clearance'][key] for r in sr])
                    for key in sr[0]['physical_with_sampled_clearance']}))
    pairs = []
    for base, candidate in [('splat_free_corridor_metric', NEW[0]), (NEW[0], NEW[1]),
            ('splat_ground_free_corridor', NEW[1]), ('splat_ground', NEW[1]),
            ('splat_free_conic_metric', NEW[2])]:
        b = {(r['scene'], r['seed'], r['task']): r for r in rows if r['method'] == base}
        c = {(r['scene'], r['seed'], r['task']): r for r in rows if r['method'] == candidate}
        joint = [key for key in b if b[key]['success'] and c[key]['success']]
        quality = {}
        for key in ['arc_length_m', 'sampled_surface_clearance_min_m', 'normalized_jerk_energy',
                    'kinematic_retime_s', 'total_turn_rad', 'curvature_energy_per_m']:
            quality[key] = old.interval([old.average([c[k]['quality'][key]-b[k]['quality'][key] for k in joint
                if k[0] == s and c[k]['quality'][key] is not None and b[k]['quality'][key] is not None]) for s in scenes])
        pairs.append(dict(base=base, candidate=candidate, gains=sum(c[k]['success'] and not b[k]['success'] for k in b),
            losses=sum(b[k]['success'] and not c[k]['success'] for k in b), joint=len(joint), joint_quality_delta=quality,
            success_delta=old.interval([old.average([int(c[k]['success'])-int(b[k]['success']) for k in b if k[0] == s]) for s in scenes])))
    timing = read('/runs/navigation-free-clearance-timing-v2/timing.json'); assert len(timing['rows']) == 144
    timing_means = {m: [old.average([r['query_s'] for r in timing['rows'] if r['scene'] == s and r['method'] == m])
        for s in cfg['config']['development_scenes']] for m in sorted({r['method'] for r in timing['rows']})}
    timing_pairs = []
    for base in ['splat_ground', 'splat_ground_free_corridor', 'splat_free_corridor_metric', NEW[0]]:
        for candidate in NEW:
            if candidate == base: continue
            delta = np.array(timing_means[candidate])-timing_means[base]
            timing_pairs.append(dict(base=base, candidate=candidate, paired_scene_delta_s=old.interval(delta),
                relative_mean_change=float(delta.mean()/np.mean(timing_means[base]))))
    payloads = dict(scene_wise=scene_rows, aggregate=aggregate, paired=pairs, sources=sources,
        seed_wise=[dict(seed=seed, method=method, **stats([r for r in rows if r['seed'] == seed and r['method'] == method]))
                   for method in METHODS for seed in [0, 1, 2]],
        quality_undefined_scenes=[dict(scene=r['scene'], method=r['method'],
            reason='No physically accepted path; quality undefined, not zero') for r in scene_rows if r['successes'] == 0],
        resolved=cfg, development_gate=gate, same_gpu_timing=timing,
        same_gpu_summary={m: old.interval(v) for m, v in timing_means.items()}, same_gpu_paired=timing_pairs,
        matrix_microbenchmark=read('/runs/navigation-sparse-matrices-v2/benchmark.json'),
        execution_status=read(args.root/'status.json'),
        worker_setups=[dict(scene=s, method=m, **read(args.root/'workers'/s/m/'setup.json')) for s in scenes for m in NEW],
        map_resources=[dict(scene=s,
            native_gmmap_bytes=(old.INPUTS/s/'map.gmmap').stat().st_size,
            occupied_npz_bytes=(old.INPUTS/s/'occupied_geometry.npz').stat().st_size,
            free_npz_bytes=(old.INPUTS/s/'free_geometry.npz').stat().st_size,
            occupied_components=len(np.load(old.INPUTS/s/'occupied_geometry.npz')['means']),
            free_components=len(np.load(old.INPUTS/s/'free_geometry.npz')['means']),
            shared_legacy_atlas=read(Path('/runs/navigation-ground-full-v1/atlas')/s/'manifest.json')) for s in scenes],
        failures=[{k: v for k, v in r.items() if k not in ['path', 'details']} for r in rows if not r['success']])
    inventory = "import json,sys,importlib.metadata as m; print(json.dumps(dict(python=sys.version, packages={k:m.version(k) for k in ['torch','clarabel','numpy','scipy','cvxpy','dijkstra3d','open3d','sympy']})))"
    payloads['environment'] = dict(platform=platform.platform(), postprocessor_python=sys.version,
        solver=json.loads(subprocess.check_output(['/data/external/navigation_benchmarks/splatplan-env/bin/python', '-c', inventory], text=True)),
        timing_gpu=timing['gpu'], source_note='Package inventory only; no environment credentials exported.')
    features = {}
    for method in NEW:
        rr = [r for r in rows if r['method'] == method]
        features[method] = dict(sparse_queries=sum(r['equations'].get('sparse_assembly', False) for r in rr),
            hinge_queries=sum(r['equations'].get('clearance_auxiliaries', 0) > 0 for r in rr),
            conic_queries=sum(r['equations'].get('soc_constraints', 0) > 0 for r in rr),
            fallbacks=sum(len(r.get('details', {}).get('attempts', [])) > 1 for r in rr))
    payloads['feature_usage'] = features
    for name, data in payloads.items(): save(out/(name+'.json'), data)
    with (out/'scene_wise.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(scene_rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(scene_rows)
    (out/'SCENE_METRICS.md').write_text('# 全30景×11方法\n\n'+table(scene_rows))
    text = '# 原生自由走廊＋稀疏凸净空优化：完整评测\n\n30完整资产、300任务、seeds0/1/2，11方法共9900条；新跑2700、复用7200。\n\n'
    text += table([r for r in aggregate if r['group'] == 'all'])
    text += '\n\n†路径质量按各自成功集合统计；必须同时看paired.json共同成功配对。\n‡历史与新运行硬件负载不同，主表query时间不能作因果提速结论；仅same_gpu_*是同卡开发集计时。\n'
    text += '\n球r=.23m、occupied2σ、原生free3σ、原Dijkstra/任务域/端点/实体连续验收均未改变。净空hinge是软偏好，全部原硬约束仍保留；不是校准碰撞概率。\n'
    text += '\n控制点数/面数归一不等于走廊段数或物理时间分配不变；本轮目标仍分段加和。曲率能量另作参数化无关的数值诊断。\n'
    text += '\n矩阵条目等价不等于浮点求解路径逐位相同。开发24/24通过后冻结，未按30景改参数；26个非开发景只是探索性验证，并非全新未见测试集。\n'
    text += '\n指标另含成功时限曲线、成功加权直达率（不是SPL）、净空阈值成功率、分阶段耗时、稀疏数组字节/非零数、soft deficit、RSS/VRAM。归一化jerk和运动学时间伸缩不是步态动力学。\n'
    text += '\n[完整PDF](free_clearance.pdf) · [逐场景表](SCENE_METRICS.md) · [可旋转3D图集](visual_gallery/index.html) · [完整前轮图集](../navigation_free_equations_20261105/visual_gallery/index.html)\n'
    (out/'README.md').write_text(text)
    with PdfPages(out/'free_clearance.pdf') as pdf:
        fig = plt.figure(figsize=(17, 12))
        fig.text(.05, .94, 'Native-free corridors + sparse convex clearance shaping', fontsize=22, va='top')
        paragraphs = [
            'Frozen full native occupied/free maps -> official voxel seed -> occupied/free corridor -> sparse Bezier QP/SOCP.',
            'Same sphere r=.23m, occupied2sigma, free3sigma, endpoints, ground/stair support and original-mesh continuous validation.',
            'Sparse assembly exactly reproduces pinned official matrix entries on tested cases. No dense global block allocation.',
            'Free quadratic: exact integral of fixed anisotropic Mahalanobis metric, lambda=.001 inherited without retuning.',
            'New soft clearance: u >= delta-(b-a.P)/||a||, u>=0, minimize beta*u^2.',
            'delta=.023m (.1 robot radius), beta=100, up to8 occupied objective planes per segment; every control participates.',
            'All original occupied planes remain HARD, irrespective of the8-plane OBJECTIVE cap. Free never cancels occupied.',
            'Fixed seed midpoint / free center selects objective planes. No mesh, GT witness or evaluation result enters planning.',
            'Four fixed development scenes, tasks0/1 seed0:24/24 physical passes, mean primary length ratio1.001699.',
            'Parameters frozen before all30. Nondevelopment26 is exploratory, NOT a fresh unseen test after repeated iterations.',
            'New3 methods x900, reused8 methods x900:9900 records. All failures retained, no sigma/body/task relaxation.',
            'Splat upstream files unchanged. Common ground adaptation is NOT the original aerial paper task verbatim.',
            'Complete synthetic assets are not camera RGB. Roof cutaway, ellipsoid subset and path rounding are display-only.'
        ]
        fig.text(.05, .86, '\n\n'.join(paragraphs), fontsize=12, va='top')
        fig.text(.06, .09, r'$J=J_{official}+\lambda\int(p-c_f)^TQ_f^{-1}(p-c_f)dt+\beta\sum w_i u_i^2$', fontsize=19)
        pdf.savefig(fig); plt.close(fig)
        fmt = lambda v: '--' if v is None else f'{v:.4g}'
        for group in ['all', 'nondevelopment26_exploratory', 'easy', 'medium', 'hard', 'stairs']:
            rr = [r for r in aggregate if r['group'] == group]
            fig, ax = plt.subplots(figsize=(21, 12)); ax.axis('off'); data = []
            for r in rr:
                ci = r['scene_statistics']['success_rate']['ci95']
                data.append([r['method'], f"{r['successes']}/{r['requests']}", f"{r['success_rate']:.2%}",
                    f'{ci[0]:.3f}/{ci[1]:.3f}', fmt(r['scene_statistics']['arc_length_m_mean']['mean']),
                    f"{r['query_mean_s']:.3f}/{r['query_p95_s']:.3f}", fmt(r['sampled_surface_clearance_min_m_mean']),
                    fmt(r['normalized_jerk_energy_mean']), fmt(r['curvature_energy_per_m_mean'])])
            tab = ax.table(cellText=data, colLabels=['Method', 'Physical', 'Success', 'Scene CI95', 'Macro arc m',
                'Query mean/P95 s', 'Sampled clear m', 'Normalized jerk', 'Curvature energy'], loc='center', cellLoc='center')
            tab.auto_set_font_size(False); tab.set_fontsize(8); tab.scale(1, 2.8)
            ax.set_title('Group: '+group+' | complete frozen protocol', fontsize=18, pad=30)
            fig.text(.03, .11, 'Quality uses each accepted subset: see paired.json for common-success effects. Undefined is --, never0.\n'
                '10,000 scene bootstrap, seed0. Repeated planning seeds are not independent new scenes.\n'
                'Historical/shared hardware times are descriptive only; causal timing uses same_gpu_* on four development scenes.\n'
                'Normalized jerk and motion retiming are diagnostics, not gait dynamics. Sampled clearance is not primary safety proof.', fontsize=11)
            pdf.savefig(fig); plt.close(fig)
        for start in range(0, len(scenes), 5):
            rr = [r for r in scene_rows if r['scene'] in scenes[start:start+5]]
            fig, ax = plt.subplots(figsize=(21, 17)); ax.axis('off')
            data = [[r['scene'], r['method'], f"{r['successes']}/{r['requests']}", fmt(r['arc_length_m_mean']),
                f"{r['query_mean_s']:.2f}/{r['query_p95_s']:.2f}", fmt(r['sampled_surface_clearance_min_m_mean']),
                fmt(r['normalized_jerk_energy_mean'])] for r in rr]
            tab = ax.table(cellText=data, colLabels=['Scene', 'Method', 'Physical', 'Arc m', 'Query mean/P95 s',
                'Sampled clear m', 'Normalized jerk'], loc='center', cellLoc='center')
            tab.auto_set_font_size(False); tab.set_fontsize(7); tab.scale(1, 1.6)
            ax.set_title(f'Complete scene-wise metrics {start+1}-{min(start+5, len(scenes))}', fontsize=17)
            pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(20, 12)); totals = [r for r in aggregate if r['group'] == 'all']
        for ax, key, title in [(axes[0, 0], 'success_rate', 'Physical success / ALL tasks'),
                (axes[0, 1], 'arc_length_m_mean', 'Length on each success subset, m'),
                (axes[1, 0], 'sampled_surface_clearance_min_m_mean', 'Sampled minimum surface clearance, m'),
                (axes[1, 1], 'success_weighted_directness', 'Success-weighted directness, NOT SPL')]:
            ax.bar(range(len(totals)), [r[key] for r in totals]); ax.set_xticks(range(len(totals)))
            ax.set_xticklabels([r['method'] for r in totals], rotation=65, ha='right', fontsize=7); ax.set_title(title)
        fig.suptitle('Frozen native GMMap / .23m sphere / complete assets; failures retained'); fig.tight_layout()
        fig.savefig(out/'overview.png', dpi=145); pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(16, 8)); names = list(timing_means)
        ax.bar(range(len(names)), [np.mean(timing_means[n]) for n in names]); ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha='right'); ax.set_ylabel('Query seconds')
        ax.set_title('Same explicit GPU, all six cyclic positions, equal warmups\nFour development scenes / 144 timings; shared server, not exclusive')
        fig.tight_layout(); fig.savefig(out/'matched_timing.png', dpi=140); pdf.savefig(fig); plt.close(fig)
        for s in scenes: gallery(s, [r for r in rows if r['scene'] == s], out, pdf)
    index = '<!doctype html><meta charset="utf-8"><h1>Full assets / native occupied-free / paths</h1><p>Fixed task0 seed0; cutaway is display-only. All seed0 tasks in static panels. Synthetic assets, not camera RGB.</p>'
    for s in scenes:
        index += f'<h2>{s}</h2><a href="{s}.html">Rotate 3D / toggle original mesh and ellipsoids</a><br><img width="900" src="{s}-3d.jpg"><br><img width="900" src="{s}-paths.jpg">'
        if 'two_storey' in s: index += f'<br><img width="1100" src="{s}-floors.jpg">'
    (out/'visual_gallery/index.html').write_text(index)
    result = dict(valid=True, records=len(rows), new_records=sum(r['method'] in NEW for r in rows),
        scenes=len(scenes), methods=len(METHODS), missing=0, producer_sha256=sha(__file__),
        baseline_inventory_sha256=sha(old_inventory_path),
        artifacts={str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'release_validation.json'})
    save(out/'release_validation.json', result)
    if args.publish.exists():
        prior = read(args.publish/'release_validation.json')
        assert prior['producer_sha256'] == result['producer_sha256'] and prior['artifacts'] == result['artifacts'], 'Use a new release path'
    else:
        staging = args.publish.with_name('.'+args.publish.name+'.validated-'+str(os.getpid()))
        assert not staging.exists(); shutil.copytree(out, staging); os.rename(staging, args.publish)
    print('validated and published', args.publish, flush=True)


if __name__ == '__main__': main()
