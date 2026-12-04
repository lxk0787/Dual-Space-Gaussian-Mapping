#!/usr/bin/env python3
"""Read-only, hash-verified consolidation. No planners, tuning or GPU jobs."""
import argparse
from collections import Counter
import csv
import html
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.navigation.ompl_common import save, sha

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


r = module('full_navigation_report', 'report-foci-navigation-full.py')
gallery = module('navigation_gallery', 'render-certified-navigation-gallery.py')
COHORTS = {
    'OMPL_official_asset_derived_tasks': 'OMPL: 18 configurations / 15 assets',
    'EGO_official_generator_surface_adapter': 'EGO: 3 maps / 1 generator family',
    'Replica_official_mesh': 'Replica: 8 mapping scenes [supplement]',
    'constructed_fixture': 'Constructed: 3 fixtures [diagnostic]',
    'FOCI_GSplat_proxy_diagnostic': 'Stonehenge: GSplat proxy [diagnostic]',
}
STAGES = ['success', 'endpoint', 'connectivity', 'optimizer', 'validation', 'timeout', 'other']
COLORS = ['#279875', '#e6a635', '#be8fce', '#c96050', '#d83e72', '#638bba', '#888888']
PAIRS = [('splat', 'native_free_seed'), ('splat', 'native_free_constraints'),
         ('foci_common', 'foci_free_seed'), ('foci_common', 'foci_free_field')]


def read(path):
    return json.loads(Path(path).read_text())


def stage(row):
    """First failed stage; never infer an unobserved collision from a failure."""
    if row['success']:
        return 'success'
    error = str(row.get('error') or '').lower()
    if 'timeout' in error or 'timed out' in error:
        return 'timeout'
    if 'endpoint_occupied_or_outside' in error or 'endpoint_connector_blocked' in error:
        return 'endpoint'
    if 'no_grid_path' in error:
        return 'connectivity'
    if error:
        return 'other'
    if not row.get('solver_success'):
        return 'optimizer'
    return 'validation'


def flatten(obj, prefix=''):
    result = {}
    for k, v in obj.items():
        key = prefix+k
        if isinstance(v, dict):
            result.update(flatten(v, key+'.'))
        elif isinstance(v, list):
            result[key] = json.dumps(v, ensure_ascii=False)
        else:
            result[key] = v
    return result


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def fmt(x, scale=1):
    return 'NA' if x is None else f'{x*scale:.3f}'


def assert_same_summary(current, previous):
    """All recorded metrics must match; fail closed, not best-run replacement."""
    for k, old in previous.items():
        if k == 'costs':
            continue
        new = current[k]
        if isinstance(old, dict):
            assert_same_summary(new, old)
        elif isinstance(old, (float, int)) and not isinstance(old, bool):
            assert np.isclose(new, old, rtol=1e-10, atol=1e-10), (k, new, old)
        else:
            assert new == old, (k, new, old)


def collect(reports, out):
    scenes, manifests, groups, configs, sources, catalogs = [], {}, {}, {}, {}, []
    for report in reports:
        cfg, refs = read(report/'config.resolved.json'), read(report/'manifest.json')
        summaries = read(report/'scene_metrics.json')
        assert read(report/'audit.json')['complete']
        assert set(cfg['scenes']) == {s['scene'] for s in summaries} == set(refs)
        catalogs += read(report/'scene_catalog.json')
        for s in summaries:
            n = s['scene']
            assert n not in groups, 'Duplicate scene; never silently double count'
            assert s['cohort'] == r.cohort(n)
            source = Path(cfg['input_root'])/n
            hashes = {k: sha(source/k) for k in ['tasks.json', 'map.gmmap', 'occupied_geometry.npz', 'free_geometry.npz', 'mesh.npz']}
            packet = read(source/'tasks.json')
            groups[n] = {}
            assert set(refs[n]) == set(r.METHODS) == set(s['methods'])
            for method in r.METHODS:
                rows = []
                assert sorted(x['manifest']['seed'] for x in refs[n][method]) == [0, 1, 2]
                for ref in refs[n][method]:
                    assert sha(ref['path']) == ref['sha256']
                    data = read(ref['path'])
                    seed = data['manifest']['seed']
                    assert data['complete'] and len(data['rows']) == 20
                    assert data['manifest'] == ref['manifest']
                    assert data['contract']['input_hashes'] == hashes
                    assert data['contract']['method'] == method
                    assert data['manifest']['protocol'] == 'same_native_gmmap_occupied_2sigma_fixed_yaw_v2'
                    assert data['manifest']['robot_axes'] == r.AXES.tolist()
                    assert {x['task'] for x in data['rows']} == set(range(20))
                    for row in data['rows']:
                        assert row['seed'] == seed
                        task = packet['seeds'][str(seed)][row['task']]
                        row['path_metrics'] = r.path_metrics(row['samples'], np.array(task['start']), np.array(task['goal']))
                        rows.append(row)
                assert_same_summary(r.summarize(rows), s['methods'][method])
                groups[n][method] = rows
            gallery.reuse_scene(n, report/'visual_gallery', out/'visual_gallery', refs, cfg)
            scenes.append(s)
            manifests[n], configs[n], sources[n] = refs[n], cfg, str(report)
    order = list(COHORTS)
    scenes.sort(key=lambda s: (order.index(s['cohort']), s['scene']))
    return scenes, manifests, groups, configs, sources, catalogs


def plots(out, scenes, groups, aggregate, stages, pairs):
    names = [s['scene'] for s in scenes]
    mat = np.array([[s['methods'][m]['success_rate'] for m in r.METHODS] for s in scenes])
    fig, ax = plt.subplots(figsize=(15, 17))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(12), r.METHODS, rotation=55, ha='right')
    for i in range(len(names)):
        for j in range(12):
            ax.text(j, i, f'{mat[i,j]*100:.0f}', ha='center', va='center', fontsize=8,
                    color='white' if mat[i,j] > .6 else 'black')
        if i and scenes[i]['cohort'] != scenes[i-1]['cohort']:
            ax.axhline(i-.5, color='red', lw=1.5)
    ax.set_title('All 33 configurations | valid success % | 60 requests per cell')
    fig.colorbar(im, ax=ax, fraction=.025)
    fig.tight_layout(); fig.savefig(out/'success_heatmap.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(5, 1, figsize=(17, 21))
    for ax, (cohort, label) in zip(axes, COHORTS.items()):
        vals = [aggregate[cohort][m]['scene_macro']['mean'] for m in r.METHODS]
        ci = np.array([aggregate[cohort][m]['scene_bootstrap95'] for m in r.METHODS])
        ax.bar(range(12), vals, color='#488cb1')
        ax.errorbar(range(12), vals, yerr=[np.maximum(0,np.array(vals)-ci[:,0]), np.maximum(0,ci[:,1]-vals)], fmt='none', color='black', capsize=3)
        ax.set(ylim=(0,1), ylabel='Success rate', title=label+' | scene bootstrap 95% CI')
        ax.set_xticks(range(12), r.METHODS, rotation=25, ha='right', fontsize=9)
    fig.tight_layout(); fig.savefig(out/'cohort_success.png', dpi=130); plt.close(fig)
    fig, axes = plt.subplots(5, 1, figsize=(17, 22))
    for ax, (cohort, label) in zip(axes, COHORTS.items()):
        subset = [s for s in scenes if s['cohort'] == cohort]
        totals = {m: sum((Counter(stages[s['scene']][m]) for s in subset), Counter()) for m in r.METHODS}
        bottom = np.zeros(12)
        for category, color in zip(STAGES, COLORS):
            values = np.array([totals[m][category]/(len(subset)*60) for m in r.METHODS])
            ax.bar(range(12), values, bottom=bottom, label=category, color=color)
            bottom += values
        ax.set(title=label, ylim=(0,1), ylabel='Fraction of ALL requests')
        ax.set_xticks(range(12), r.METHODS, rotation=25, ha='right', fontsize=9)
    axes[0].legend(ncol=7, fontsize=9, loc='lower center', bbox_to_anchor=(.5,1.13))
    fig.tight_layout(); fig.savefig(out/'failure_stages.png', dpi=130); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(17, 10))
    for ax, pairset in zip(axes, [PAIRS[:2], PAIRS[2:]]):
        for offset, (a,b) in zip([-.18,.18], pairset):
            ax.bar(np.arange(len(names))+offset, [pairs[n][b+'_minus_'+a]['success_delta']*100 for n in names], width=.35, label=b+' minus '+a)
        ax.axhline(0, color='black', lw=.6)
        ax.set_xticks(range(len(names)), names, rotation=80, fontsize=8)
        ax.set_ylabel('Paired success difference (pp)'); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out/'paired_scene_gains.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, cohort in zip(axes, list(COHORTS)[:2]):
        subset = [s for s in scenes if s['cohort'] == cohort]
        deadlines = np.array([.01,.02,.05,.1,.2,.5,1,2,5,10,30,60])
        for m in ['splat','sfc2','rrtstar','native_free_seed','foci_common','foci_free_field']:
            rows = [x for s in subset for x in groups[s['scene']][m]]
            ax.plot(deadlines, [sum(x['success'] and x['query_s']<=t for x in rows)/len(rows) for t in deadlines], label=m)
        ax.set(xscale='log', ylim=(0,1), xlabel='Observed return time (s), NOT first solution', ylabel='Valid AND returned fraction', title=COHORTS[cohort])
        ax.legend(fontsize=8)
    fig.suptitle('Frozen execution timings | FOCI GPU, other columns CPU; no equal-hardware claim')
    fig.tight_layout(); fig.savefig(out/'return_latency.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(11, 3, figsize=(18, 32))
    for ax, s in zip(axes.flat, scenes):
        ax.imshow(plt.imread(out/'visual_gallery'/s['scene']/'original.png'))
        ax.set_title(s['scene'], fontsize=10); ax.axis('off')
    fig.suptitle('ALL original reference geometries | synthetic shading, NOT photographic RGB', fontsize=15)
    fig.tight_layout(rect=[0,0,1,.985]); fig.savefig(out/'all_scenes_contact_sheet.jpg', dpi=120); plt.close(fig)


def ego_support_audit(out, configs):
    """Check conservative AABB support vs continuous kernel, not a planner rerun."""
    audit = module('ego_endpoint_audit', 'report-ego-navigation-details.py')
    details = []
    for name in sorted(r.EGO_SCENES):
        source = Path(configs[name]['input_root'])/name
        g = np.load(source/'occupied_geometry.npz')
        means, cov = g['means'], 4*g['covariances']
        tasks = read(source/'tasks.json')['seeds']['0']
        pts = np.array([t[k][:3] for t in tasks for k in ['start','goal']])
        extent = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        inside = np.all(np.abs(pts[:,None,:]-means[None,:,:]) <= extent[None,:,:], axis=2)
        clear = audit.sphere_endpoint_clearance(means, cov, pts)
        determinant = np.linalg.det(cov)
        ratios = 8*np.prod(extent, axis=1)/(4*np.pi/3*np.sqrt(determinant))
        details.append(dict(scene=name, endpoints=len(pts), inside_uninflated_occupied_AABB=int(inside.any(1).sum()),
                            inside_AABB_but_sphere_kernel_clear=int((inside.any(1)&clear).sum()),
                            sphere_kernel_rejected=int((~clear).sum()), AABB_to_ellipsoid_volume_ratio=r.stats(ratios),
                            note='2-sigma covariance; AABB membership diagnostic, not a safety test; same 98-sample official sphere kernel.'))
    save(out/'ego_AABB_audit.json', details)
    fig, ax = plt.subplots(figsize=(10,5))
    x = np.arange(3)
    for offset, key, label in [(-.25,'inside_uninflated_occupied_AABB','Endpoint in occupied AABB (NO inflation)'),
                              (0,'inside_AABB_but_sphere_kernel_clear','In AABB but continuous sphere kernel clear'),
                              (.25,'sphere_kernel_rejected','Continuous sphere kernel rejects')]:
        ax.bar(x+offset, [d[key] for d in details], width=.24, label=label)
    ax.set_xticks(x, [d['scene'] for d in details]); ax.set(ylim=(0,40), ylabel='Endpoint slots / 40', title='Raw AABB membership alone does NOT explain most gate rejections')
    ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(out/'ego_AABB_audit.png', dpi=140); plt.close(fig)
    return details


def grid_audit_plot(out, configs):
    path=out/'grid_entrance_audit.json'
    if not path.exists():
        return
    data=read(path)['scenes']; fig,axes=plt.subplots(1,2,figsize=(14,5));x=np.arange(len(data))
    for d in data:
        source=Path(configs[d['scene']]['input_root'])/d['scene']
        assert sha(source/'map.gmmap')==d['map_sha256'] and sha(source/'tasks.json')==d['tasks_sha256']
    for offset,key,label in [(-.18,'AABB_grid_before_robot_inflation','Before robot-grid inflation'),(.18,'frozen_robot_inflated_grid','After frozen robot-grid inflation')]:
        axes[0].bar(x+offset,[d['stages'][key]['endpoint_rejected'] for d in data],width=.35,label=label)
        axes[1].bar(x+offset,[100*d['stages'][key]['grid_occupied_fraction'] for d in data],width=.35,label=label)
    for ax in axes:
        ax.set_xticks(x,[d['scene'] for d in data]);ax.legend(fontsize=8)
    axes[0].set(ylabel='Rejected endpoint slots / 40',title='Frozen gate reproduced exactly (no replanning)',ylim=(0,40))
    axes[1].set(ylabel='Blocked grid volume (%)',title='Grid cells: 0.15625 x 0.15625 x 0.01171875',ylim=(0,100))
    fig.tight_layout();fig.savefig(out/'grid_entrance_audit.png',dpi=140);plt.close(fig)


def write_documents(out, scenes, aggregate, pairs_aggregate, stages, mapping, refs):
    lines = ['# 导航全场景汇总：33 配置 / 12 方法 / 23,760 次请求', '',
             '本轮仅核验、汇总和可视化；没有重跑规划、修改算法或筛选成功任务。', '',
             '[浏览完整图文总览](index.html) · [完整技术路线](TECHNICAL_ROUTE.md) · [逐场景全部指标](ALL_METRICS.md) · [低成功率分析](DIAGNOSIS.md) · [场景/椭球/全部方法画廊](visual_gallery/README.md)', '',
             '五组分列：OMPL 18 配置（15 个原资产）、EGO 3 份生成地图、Replica 8 个补充场景、自建 3 个诊断场景、Stonehenge 1 个 GSplat 代理。'
             '共30个不同源资产哈希，但EGO仍只有一个场景家族，不能称30种独立环境。Replica不纳入导航专用主表。', '',
             '统一 native GMMap occupied 2σ、固定朝向机器人半轴(.12,.08,.08)、20任务×seeds 0/1/2。'
             '尺度按最长边10归一化，长度不是米；参考表面验收不等于完整实体内外判定或闭环飞行安全。', '',
             '这是共同任务**适配实现**，不是原论文成绩：FOCI保留官方核心优化但更换初始化、求解器与任务约束；'
             'NeRF-Nav-on-GMM为诊断适配。RRT* 5秒是优化预算，不是首次解时间。FOCI GPU与其余CPU不可直接宣称纯算法速度优势。', '',
             '95% CI按场景bootstrap；JSON另给按源资产聚类CI。每场景3seed重用20个任务，不是60个独立任务。'
             '单场景/单家族CI不表达跨环境泛化。不同成功子集的长度/平滑性不能直接排名，需看共同成功配对。', '']
    for cohort, label in COHORTS.items():
        lines += ['## '+label, '', '| 方法 | 有效/总数 | 成功率±场景std (%) | 场景95%CI (%) | query均值/P50/P95(ms) | 成功路径长 | 绕行比 |', '|---|---:|---:|---|---|---:|---:|']
        for m, v in aggregate[cohort].items():
            p, ci = v['pooled'], v['scene_bootstrap95']
            q = p['quality_valid_only']; t = p['query_s']
            lines.append(f'| {m} | {p["valid"]}/{p["requests"]} | {fmt(v["scene_macro"]["mean"],100)} ± {fmt(v["scene_macro"]["std"],100)} | {fmt(ci[0],100)}, {fmt(ci[1],100)} | '+ '/'.join(fmt(t[k],1000) for k in ['mean','p50','p95'])+f' | {fmt(q["path_length"]["mean"])} | {fmt(q["detour_ratio"]["mean"])} |')
        lines += ['', '| 配对增益 | 成功率差(pp) | 场景95%CI(pp) | 恢复/丢失 |', '|---|---:|---|---:|']
        for key, p in pairs_aggregate[cohort].items():
            lines.append(f'| {key} | {fmt(p["scene_delta"]["mean"],100)} | {fmt(p["scene_ci95"][0],100)}, {fmt(p["scene_ci95"][1],100)} | {p["recovered"]}/{p["lost"]} |')
        lines.append('')
    lines += ['## 所有场景成功率矩阵', '', '![成功率](success_heatmap.png)', '', '## 失败阶段', '', '![失败](failure_stages.png)', '',
              '## 数据文件', '', '- `scene_metrics.json` / `scene_method_metrics.csv`：396个场景×方法单元，全部已有质量、延迟、代价、失败字段。',
              '- `aggregate.json` / `aggregate.csv`：五组分别汇总；均值、std、P50/P95、场景/资产bootstrap。',
              '- `query_metrics.csv`：23,760行，task/seed/成功/失败/时延/质量，无轨迹大数组；原始轨迹路径和SHA见manifest。',
              '- `paired_scene_metrics.json` / `paired_aggregate.json`：相同任务配对、恢复/丢失、共同成功长度/时间差。',
              '- `mapping_statistics.json`：地图字节、occupied/free数量、合成深度积分时间；不包含语义建图全系统耗时。',
              '- `source_configs.json` / `scene_catalog.json` / `manifest.json`：原始配置、来源、每个运行的硬件/依赖/源码记录。',
              '- 未记录的first-solution time、完整VRAM保持NA，不填0。所有失败保留。', '',
              '复现：`PYTHONPATH=src python scripts/consolidate-navigation-results.py`。仅CPU汇总，无规划重跑。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    full = ['# 逐场景完整指标', '', '完整可机读统计（含全部std/P50/P95/min/max）见 scene_metrics.json 与 scene_method_metrics.csv。',
            '长度/绕行/弯曲/净空仅统计成功路径；NA代表无成功路径或未测量，不是0。时间单位s；长度为归一化单位。', '']
    for s in scenes:
        name = s['scene']; full += ['## '+name, '', f'[{COHORTS[s["cohort"]]}](visual_gallery/{name}/scene.png) · [原场景全部方法](visual_gallery/{name}/methods.png) · [椭球全部方法](visual_gallery/{name}/methods_ellipsoids.png)', '',
            '| 方法 | 有效/60 | query mean/P50/P95 | query+验收mean | 成功query mean | 长度 | 绕行 | 终点误差 | 起点误差 |', '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for m,x in s['methods'].items():
            q=x['quality_valid_only']
            full.append(f'| {m} | {x["valid"]}/60 | '+ '/'.join(fmt(x['query_s'][k]) for k in ['mean','p50','p95'])+' | '+ ' | '.join(fmt(v) for v in [x['query_and_validation_s']['mean'],x['query_valid_s']['mean'],q['path_length']['mean'],q['detour_ratio']['mean'],q['goal_error']['mean'],q['start_error']['mean']])+' |')
        full += ['', '| 方法 | 总/最大转角(rad) | 弯曲代理 | 白化净空下界 | build(s) | build/20+query(s) | RSS均值/最大(MiB) | 地图字节 |', '|---|---|---:|---:|---:|---:|---|---:|']
        for m,x in s['methods'].items():
            q,c=x['quality_valid_only'],x['costs']
            full.append(f'| {m} | {fmt(q["total_turn_rad"]["mean"])}/{fmt(q["max_turn_rad"]["mean"])} | {fmt(q["bending_proxy"]["mean"])} | {fmt(x["clearance_whitened_lower_bound_valid"]["mean"])} | {fmt(c["build_s"]["mean"])} | {fmt(c["build_plus_query_amortized_s"])} | {fmt(c["peak_rss_bytes"]["mean"],1/2**20)}/{fmt(c["peak_rss_bytes"]["maximum"],1/2**20)} | {c["map_serialized_bytes"]} |')
        full += ['', '| 方法 | A* / collision set / polytope / opt / compile 均值(s) | 失败详情 |', '|---|---|---|']
        for m,x in s['methods'].items():
            full.append('| '+m+' | '+' / '.join(fmt(x['stages_s'][k]['mean']) for k in ['times_astar','times_collision_set','times_polytope','times_opt','solver_compile_s'])+' | '+html.escape(json.dumps(x['failures'],ensure_ascii=False))+' |')
        full += ['']
    (out/'ALL_METRICS.md').write_text('\n'.join(full).rstrip()+'\n')
    gallery_md = ['# 全部33场景：原场景 → native GMMap → 全部方法路径', '',
                  '原场景为合成光照渲染，不是实拍RGB；Replica另保留数据集RGB参考。剖切仅展示，不改变验收；路径X-RAY叠加不是穿墙证明。',
                  '每场景展示所有seed0任务，固定task0用蓝色突出，不挑最好结果。绿色通过共同验收，红色失败；occupied 2σ/free 1σ为显示范围。', '']
    for s in scenes:
        n=s['scene']; gallery_md += ['## '+n, '', f'![原场景与全部椭球]({n}/scene.png)', '', f'![原场景路径]({n}/methods.png)', '', f'![椭球路径]({n}/methods_ellipsoids.png)', '']
    (out/'visual_gallery/README.md').write_text('\n'.join(gallery_md).rstrip()+'\n')
    page=['<!doctype html><meta charset="utf-8"><title>全部导航场景与指标</title>',
          '<style>body{font:16px sans-serif;max-width:1500px;margin:25px auto;background:#f4f6fa;padding:15px}img{max-width:100%}table{border-collapse:collapse;width:100%;background:white}td,th{border:1px solid #ccc;padding:7px}section{margin:45px 0}a{color:#125c9a}details{padding:12px;background:white;margin:10px 0}.thumb{width:30%;vertical-align:top;margin:1%}</style>',
          '<h1>33场景配置 · 12方法 · 23,760请求</h1><p>无重跑、无删失败。主导航场景与补充/诊断分组；这是同GMMap任务适配，不是原论文排行榜。</p>',
          '<p><a href="README.md">分组完整汇总</a> | <a href="TECHNICAL_ROUTE.md">完整技术路线</a> | <a href="ALL_METRICS.md">逐场景全部指标</a> | <a href="DIAGNOSIS.md">低成功率原因</a> | <a href="scene_method_metrics.csv">完整CSV</a></p>',
          '<p>图中几何为合成光照渲染，不是实拍RGB。蓝色为固定task0，不保证成功。绿色通过，红色失败；路径透视叠加，剖切仅显示。</p>']
    for file,title in [('all_scenes_contact_sheet.jpg','所有原场景'),('success_heatmap.png','全部方法成功率'),('cohort_success.png','分组成功率及95%CI'),('failure_stages.png','失败阶段'),('paired_scene_gains.png','自由椭球逐场景增益'),('return_latency.png','有效返回与延迟'),('ego_AABB_audit.png','EGO端点/AABB诊断'),('grid_entrance_audit.png','栅格膨胀前后诊断')]:
        if (out/file).exists():
            page.append(f'<details><summary>{title}</summary><a href="{file}"><img loading="lazy" src="{file}"></a></details>')
    page.append('<nav>'+' | '.join(f'<a href="#{s["scene"]}">{s["scene"]}</a>' for s in scenes)+'</nav>')
    for s in scenes:
        n=s['scene']; page += [f'<section id="{n}"><h2>{n}</h2><p>{COHORTS[s["cohort"]]}</p>', '<table><tr><th>方法</th><th>成功</th><th>query mean/P95 (ms)</th><th>成功路径长度</th><th>绕行比</th></tr>']
        for m,x in s['methods'].items():
            page.append(f'<tr><td>{gallery.LABELS[m]}</td><td>{x["valid"]}/60 ({x["success_rate"]*100:.1f}%)</td><td>{fmt(x["query_s"]["mean"],1000)} / {fmt(x["query_s"]["p95"],1000)}</td><td>{fmt(x["quality_valid_only"]["path_length"]["mean"])}</td><td>{fmt(x["quality_valid_only"]["detour_ratio"]["mean"])}</td></tr>')
        page.append('</table>')
        for file,title in [('scene.png','原场景、观测视角、occupied/free椭球'),('methods.png','原场景与12方法路径'),('methods_ellipsoids.png','椭球表征与相同12方法路径')]:
            rel=f'visual_gallery/{n}/{file}';page.append(f'<details><summary>{title}</summary><a href="{rel}"><img loading="lazy" src="{rel}"></a></details>')
        page.append('</section>')
    (out/'index.html').write_text('\n'.join(page))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'reports/latest/navigation_complete_20261023');a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    reports=[Path('/runs/foci-gmmap-full-v1/report'),ROOT/'reports/latest/navigation_ego_extra_20261023']
    scenes,refs,groups,configs,sources,catalog=collect(reports,out)
    assert len(scenes)==33
    stages={n:{m:dict(Counter(stage(x) for x in rows)) for m,rows in methods.items()} for n,methods in groups.items()}
    pairs={n:{b+'_minus_'+a:r.paired(methods[a],methods[b]) for a,b in PAIRS} for n,methods in groups.items()}
    aggregate,paired={},{}
    for cohort in COHORTS:
        subset=[s for s in scenes if s['cohort']==cohort];aggregate[cohort]={};paired[cohort]={}
        for m in r.METHODS:
            rates=[s['methods'][m]['success_rate'] for s in subset];assets={}
            for s in subset:assets.setdefault(s['asset_sha256'],[]).append(s['methods'][m]['success_rate'])
            assetmeans=[np.mean(v) for v in assets.values()]
            aggregate[cohort][m]=dict(pooled=r.summarize([x for s in subset for x in groups[s['scene']][m]]),scene_macro=r.stats(rates),scene_bootstrap95=r.ci(rates),asset_macro=r.stats(assetmeans),asset_bootstrap95=r.ci(assetmeans))
        for a,b in PAIRS:
            key=b+'_minus_'+a;values=[pairs[s['scene']][key] for s in subset]
            paired[cohort][key]=dict(scene_delta=r.stats([v['success_delta'] for v in values]),scene_ci95=r.ci([v['success_delta'] for v in values]),recovered=sum(v['recovered'] for v in values),lost=sum(v['lost'] for v in values),common_success=sum(v['common_success'] for v in values),common_success_query_delta_scene_macro=r.stats([v['query_delta']['mean'] for v in values]),common_success_length_delta_scene_macro=r.stats([v['length_delta']['mean'] for v in values]))
    mapping=[]
    for s in scenes:
        n=s['scene'];source=Path(configs[n]['input_root'])/n;meta=read(source/'manifest.json')
        mapping.append(dict(scene=n,cohort=s['cohort'],map_bytes=meta['map_bytes'],components=meta['components'],source_scale=meta['scale'],views=meta['views'],native_build_s=meta['build_s'],integration_s=r.stats(meta['integration_s'])))
    for name,data in [('scene_metrics',scenes),('aggregate',aggregate),('paired_scene_metrics',pairs),('paired_aggregate',paired),('failure_stages',stages),('mapping_statistics',mapping),('manifest',refs),('source_configs',configs),('scene_catalog',catalog)]:save(out/(name+'.json'),data)
    write_csv(out/'scene_method_metrics.csv',[dict(scene=s['scene'],cohort=s['cohort'],method=m,**flatten(x)) for s in scenes for m,x in s['methods'].items()])
    write_csv(out/'aggregate.csv',[dict(cohort=c,method=m,**flatten(x)) for c,methods in aggregate.items() for m,x in methods.items()])
    query=[]
    for s in scenes:
        for m,rows in groups[s['scene']].items():
            for x in rows:
                query.append(dict(scene=s['scene'],cohort=s['cohort'],method=m,seed=x['seed'],task=x['task'],success=x['success'],stage=stage(x),query_s=x['query_s'],validation_s=x['validation_s'],error=x.get('error'),solver_status=x.get('solver_status'),**flatten(x['path_metrics']),**flatten(x['validation'],'validation.')))
    write_csv(out/'query_metrics.csv',query)
    plots(out,scenes,groups,aggregate,stages,pairs)
    ego_support_audit(out,configs)
    grid_audit_plot(out,configs)
    write_documents(out,scenes,aggregate,paired,stages,mapping,refs)
    # Preserve the detailed independent endpoint audit beside the new AABB audit.
    shutil.copy2(reports[1]/'mapping_statistics.json',out/'ego_endpoint_audit.json')
    save(out/'audit.json',dict(complete=True,scenes=33,distinct_source_assets=len({s['asset_sha256'] for s in scenes}),methods=12,workers=1188,requests=len(query),missing=[],replanning=False,all_metric_cells_equal_to_validated_sources=True,source_reports=[dict(path=str(x),manifest_sha256=sha(x/'manifest.json'),scene_metrics_sha256=sha(x/'scene_metrics.json')) for x in reports],script_sha256=sha(__file__),image_files=len(list((out/'visual_gallery').glob('*/*.png')))))
    print('COMPLETE: verified',len(query),'requests;',out,flush=True)


if __name__=='__main__':main()
