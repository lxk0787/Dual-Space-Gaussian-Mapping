#!/usr/bin/env python3
"""Read existing predictions/reports only. No planner, GPU or metric retuning."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO/'reports/latest/navigation_free_clearance_20261105'
METHODS = ['splat_clearance_conic', 'splat_clearance_corridor', 'splat_ground', 'ground_rrt_uncapped']
LABELS = dict(zip(METHODS, ['最佳综合候选：完整椭球SOCP＋净空', '原冻结主候选：走廊QP＋净空', '官方Splat＋共同地面适配', '项目RRT-Connect（不限时）']))
GROUPS = ['all', 'easy', 'medium', 'hard']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interval(values):
    x = np.array(values, float)
    if not len(x):
        return dict(n=0, mean=None, std=None, ci95=None)
    boot = x[np.random.default_rng(0).integers(len(x), size=(10000, len(x)))].mean(1)
    return dict(n=len(x), mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x)>1 else 0.,
        ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def endpoint(blob, method, task):
    """Use saved endpoint diagnostic; RRT's missing field is derived from path."""
    if method == 'ground_rrt_uncapped':
        row = json.loads(blob)
        return float(np.linalg.norm(np.asarray(row['path'][-1][:3])-np.asarray(task['goal'][:3]))), row['success']
    text = blob.decode()
    match = re.search(r'"endpoint_errors_m"\s*:\s*(\[[^\]]*\])', text)
    if match is None:
        raise ValueError('returned trajectory lacks endpoint evidence')
    success = re.search(r'^  "success":\s*(true|false)', text, re.M)
    if success is None:
        raise ValueError('missing top-level success')
    error = float(json.loads(match.group(1))[1])
    if not np.isfinite(error) or error < 0:
        raise ValueError('invalid goal error')
    return error, success.group(1) == 'true'


def main():
    aggregate = {(r['group'], r['method']): r for r in read(SOURCE/'aggregate.json')}
    source_rows = [r for r in read(SOURCE/'sources.json') if Path(r['path']).parent.name in METHODS]
    assert len(source_rows) == 3600
    timings = read(SOURCE/'same_gpu_timing.json')['rows']
    task_root = Path('/runs/navigation-ground-field-v1/inputs')
    tasks = {}; endpoints = []
    for item in source_rows:
        path = Path(item['path']); scene, method = path.parent.parent.name, path.parent.name
        if scene not in tasks:
            tasks[scene] = {t['task']: t for t in read(task_root/scene/'tasks.json')['tasks']}
        blob = path.read_bytes(); assert hashlib.sha256(blob).hexdigest() == item['sha256'], path
        task_id = int(path.stem.split('-')[-1]); error, success = endpoint(blob, method, tasks[scene][task_id])
        endpoints.append(dict(scene=scene, method=method, error_m=error, success=success))
    result = []
    for group in GROUPS:
        for method in METHODS:
            a = aggregate[group, method]
            rr = [r for r in endpoints if r['method'] == method and (group == 'all' or r['scene'].startswith(group+'_'))]
            assert len(rr) == a['requests'] and sum(r['success'] for r in rr) == a['successes']
            scenes = sorted({r['scene'] for r in rr})
            goal = dict(all_returned=interval([np.mean([r['error_m'] for r in rr if r['scene'] == s]) for s in scenes]),
                all_returned_max_m=max(r['error_m'] for r in rr), returned=len(rr),
                physically_accepted=interval([np.mean([r['error_m'] for r in rr if r['scene'] == s and r['success']]) for s in scenes]))
            tt = [r for r in timings if r['method'] == method and (group == 'all' or r['scene'].startswith(group+'_'))]
            matched = None
            if tt:
                times = [r['query_s'] for r in tt]; sites = sorted({r['scene'] for r in tt})
                matched = dict(n_queries=len(tt), n_scenes=len(sites), mean_s=float(np.mean(times)),
                    p50_s=float(np.percentile(times, 50)), p95_s=float(np.percentile(times, 95)),
                    scene_mean=interval([np.mean([r['query_s'] for r in tt if r['scene'] == s]) for s in sites]))
            result.append(dict(group=group, method=method, label=LABELS[method],
                requests=a['requests'], successes=a['successes'], success=a['scene_statistics']['success_rate'],
                length_m=a['scene_statistics']['arc_length_m_mean'], goal_error=goal,
                historical_query=dict(mean_s=a['query_mean_s'], p50_s=a['query_p50_s'], p95_s=a['query_p95_s'],
                    sum_s=a['query_mean_s']*a['requests'], scene_mean=a['scene_statistics']['query_mean_s']),
                matched_query=matched, max_worker_rss_bytes=a['peak_rss_bytes'], peak_torch_allocated_vram_bytes=a['peak_vram_bytes'],
                diagnostics={key: a['scene_statistics'][key] for key in ['detour_success_mean',
                    'sampled_surface_clearance_min_m_mean', 'curvature_energy_per_m_mean',
                    'normalized_jerk_energy_mean', 'kinematic_retime_s_mean']},
                phase_means={key: a.get(key) for key in ['astar_mean_s', 'collision_set_mean_s', 'polytope_mean_s',
                    'opt_mean_s', 'assembly_s_mean', 'solve_s_mean', 'first_solution_mean_s', 'shortcut_mean_s']}))
    provenance = dict(date='2026-11-06', source_report=str(SOURCE), evaluation_algorithm_commit='cb7b8f9',
        aggregation_script_sha256=sha(__file__), input_hashes={name: sha(SOURCE/name) for name in
            ['aggregate.json', 'sources.json', 'same_gpu_timing.json', 'release_validation.json', 'independent_audit.json']},
        prediction_hashes_checked=3600, planning_reruns=0,
        best_candidate_note='Post-hoc comprehensive candidate, not a change to preregistered corridor primary or a claim of all-metric dominance.',
        memory_note='max_worker_rss is maximum individual-worker ru_maxrss across the batch, NOT concurrent batch RSS sum. VRAM is torch.max_memory_allocated; RRT does not use CUDA.',
        time_note='Historical runs differ in scheduling/GPU load; matched timings cover4 development scenes only. Sum(query_s) is not batch wall-clock or execution travel time.',
        endpoint_note='Euclidean trajectory-endpoint distance to requested goal, not physical robot execution error; all returned paths, including rejected collisions.',
        missing=['RRT matched-GPU timing', 'concurrent batch total RSS peak', 'uniform per-method batch wall-clock', 'robot closed-loop final-goal distance'])
    out = Path('/runs/navigation-comparison-summary-20261106'); out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 最佳候选、Splat与RRT：统一结果汇总（不重跑）', '',
        '完整椭球SOCP为当前综合候选；原冻结主候选仍为走廊QP。各方法全场景统一使用同一配置，不逐场景混选。', '',
        '完整路线：RGB-D/位姿→原生GMMap occupied/free→官方GSplatVoxel/Dijkstra初始化→机身膨胀occupied硬分离面＋原生free局部凸域→精确free二次代价＋软净空→稀疏Bezier QP/SOCP→独立原实体连续验收。', '',
        '整体系统另有2D掩膜、3D–2D跟踪和对象级开放语义；本轮几何规划不运行这些前端，目标是固定坐标而非文本检索。', '',
        '## 指标含义', '',
        '- 成功：返回轨迹＋精确端点＋原实体连续碰撞验收＋连续地面/楼梯域；不是只有求解器返回。',
        '- 弧长：Bezier数值积分/RRT折线求和，先每景成功路径平均再场景宏平均；不同成功集合不能直接归因。',
        '- 终点误差：所有返回轨迹末端到指定目标的欧氏距离，单位μm；不是闭环导航误差。',
        '- 历史query：规划请求，含RRT搜索/简化或Splat初始化/走廊/样条，不含建图、冷初始化、GT验收和机器人执行。',
        '- 同卡query：同GPU、相同预热/轮换位置，只覆盖4开发景。按难度为简单1景6条、中等1景6条、困难2景12条/方法。',
        '- RSS：批次最大单worker进程常驻内存；不是全部并发worker求和峰值；GB=10^9 bytes。',
        '- VRAM：PyTorch allocated峰值，不是整卡nvidia-smi总量。',
        '- 最小净空：到原mesh表面的采样距离减机器人半径，诊断指标，不代替连续验收。',
        '- 曲率能量：几何弯曲诊断；RRT折线拐角平方曲率未定义，不填0。',
        '- 时间伸缩：1m/s与1m/s²导数凸包上界下的保守运动学时长，不是机器人实测行驶时间。', '']
    for group, label in [('all', '总体'), ('easy', '简单'), ('medium', '中等'), ('hard', '困难')]:
        lines += ['## '+label, '', '|方法|成功/请求|成功率|宏弧长m|终点均值/最大μm|历史query均值/P50/P95s|最大worker RSS GB|VRAM GB|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in [x for x in result if x['group'] == group]:
            q=r['historical_query'];g=r['goal_error']
            lines.append(f"|{r['label']}|{r['successes']}/{r['requests']}|{r['success']['mean']:.2%}|{r['length_m']['mean']:.3f}|{g['all_returned']['mean']*1e6:.3f}/{g['all_returned_max_m']*1e6:.3f}|{q['mean_s']:.3f}/{q['p50_s']:.3f}/{q['p95_s']:.3f}|{r['max_worker_rss_bytes']/1e9:.3f}|{r['peak_torch_allocated_vram_bytes']/1e9:.3f}|")
        lines += ['', '|方法|同卡子集景数/请求|同卡均值/P50/P95s|', '|---|---:|---:|']
        for r in [x for x in result if x['group'] == group]:
            q=r['matched_query']
            lines.append(f"|{r['label']}|{str(q['n_scenes'])+'/'+str(q['n_queries']) if q else '未测'}|{format(q['mean_s'],'.3f')+'/'+format(q['p50_s'],'.3f')+'/'+format(q['p95_s'],'.3f') if q else '—'}|")
        lines += ['']
    lines += ['## 统计/来源与边界', '',
        'summary.json含全部分组mean/std/10000次场景bootstrap95%CI、端点补统计、额外质量和阶段耗时。provenance.json固定来源哈希。',
        '900条请求是300个任务的3种子重复，不是900个独立场景。零失败不等于零部署风险。',
        '当前为30完整合成资产；球r=.23m、occupied2σ、free3σ、固定共同地面/楼梯域，不是完整机器狗闭环/动力学验证。',
        '缺失项明确保留：RRT同卡计时、并发批次总RSS峰值、统一逐方法wall-clock、实机执行到目标距离。未重新规划或调参。', '',
        '[完整78页PDF](../navigation_free_clearance_20261105/free_clearance.pdf) · [30场景交互图集](../navigation_free_clearance_20261105/visual_gallery/index.html) · [原330行逐场景表](../navigation_free_clearance_20261105/SCENE_METRICS.md)']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    validation = dict(valid=True, rows=len(result), groups=GROUPS, methods=METHODS,
        hashes={p.name: sha(p) for p in out.iterdir() if p.name in ['README.md', 'summary.json', 'provenance.json']})
    (out/'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    target = REPO/'reports/latest/navigation_comparison_20261106'
    if target.exists():
        assert all(sha(target/name) == value for name, value in validation['hashes'].items()), 'Existing release differs'
    else:
        shutil.copytree(out, target)
    print('Published read-only aggregation:', target)


if __name__ == '__main__':
    main()
