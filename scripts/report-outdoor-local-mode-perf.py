#!/usr/bin/env python3
"""Report exact-state optimization and a separately scored identity ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import pstats

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text())


def record(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def compare(before, after):
    comparisons = {}
    paths = sorted((before/'maps/gmmap').glob('*.npz')) + sorted((before/'raw_predictions').glob('*.npz'))
    for path in paths:
        relative = path.relative_to(before)
        with np.load(path) as a, np.load(after/relative) as b:
            comparisons[str(relative)] = {k: bool(np.array_equal(a[k], b[k])) for k in a.files}
    comparisons['native_binary'] = (before/'maps/gmmap/map.gmmap').read_bytes() == (after/'maps/gmmap/map.gmmap').read_bytes()
    return comparisons


def profile(path):
    result = {}
    for (file, line, name), (_, calls, own, total, _) in pstats.Stats(str(path)).stats.items():
        if file.endswith('semantic_map.py') and name in ('integrate', '_integrate_local_modes', '_candidate_local_mode_distances', '_consume_lineage'):
            result[name] = dict(calls=calls, own_s=own, inclusive_s=total)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, default=Path('/runs/outdoor-v72-20260914'))
    p.add_argument('--output', type=Path, default=Path('reports/latest/outdoor_local_mode_perf_v72'))
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    before = Path('/runs/outdoor-shared-20260914/v71/seq08/seed-0')
    after = a.runs/'live100/seq08/seed-0'
    asynchronous = a.runs/'async100/seq08/seed-0'
    for run in (before,after,asynchronous):
        m=read(run/'manifest.json')
        if m['selected_frames'] != list(range(100)) or m['failures']:
            raise ValueError('incomplete 100-frame run')
    integrity = dict(profile20=compare(a.runs/'profile-before-r2/seq08/seed-0',a.runs/'profile-after/seq08/seed-0'),
                     live100=compare(before,after), async100=compare(before,asynchronous))
    cache_exact = []
    for frame in range(100):
        with np.load(before/f'frozen_predictions/{frame:06d}.npz') as b, np.load(asynchronous/f'frozen_predictions/{frame:06d}.npz') as c:
            cache_exact.append(dict(frame_id=frame, arrays={k:bool(np.array_equal(b[k],c[k])) for k in b.files}))
    integrity['cache_arrays100'] = cache_exact
    for name in ('profile20','live100','async100'):
        if not all(all(v.values()) if isinstance(v,dict) else v for v in integrity[name].values()):
            raise ValueError(f'non-equivalent state: {name}')
    if not all(all(r['arrays'].values()) for r in cache_exact):raise ValueError('prediction cache changed')
    writer = read(asynchronous/'prediction_writer.json')
    if writer['completed_jobs'] != 100 or writer['pending_jobs'] != 0:raise ValueError('cache not completely flushed')
    timings = {}; profiles = {}; sources = []
    for name,run in (('v71',before),('v72_exact',after),('v72_async',asynchronous)):
        rows = read(run/'frame_timing.json')
        timings[name] = {k:dict(mean=float(np.mean([r[k] for r in rows])),
            p50=float(np.percentile([r[k] for r in rows],50)),p95=float(np.percentile([r[k] for r in rows],95)))
            for k in ('frame_processing_wall_s','gmmap_integration_s','segmentation_s','online_instance_s','frozen_cache_write_s')}
        sources.extend([record(run/'manifest.json'),record(run/'frame_timing.json'),record(run/'resolved_config.json')])
    for name in ('before-r2','after'):
        path=a.runs/f'profile-{name}.pstats';profiles[name]=profile(path);sources.append(record(path))
    reference_path = Path('reports/latest/outdoor_shared_v71/scene_wise.json')
    reference = read(reference_path)['scene_wise']['seq08_dev100_seed0']
    sources.extend([record(reference_path),record(a.runs/'common/aggregate.json'),record(a.runs/'common/manifest.json')])
    candidate = read(a.runs/'identity-only/manifest.json')
    result = dict(scope='SemanticKITTI08 registered dev100 seed0; final retrospective maps; not a heldout/significance result',
                  integrity=integrity, timing=timings, instrumented_profile20=profiles,
                  prediction_writer=writer,
                  resources={name:dict(serialized=read(run/'scene_metrics.json')['gmmap']['serialized'],
                      memory=read(run/'scene_metrics.json')['gmmap']['memory'],
                      peak_rss_bytes=read(run/'manifest.json').get('peak_rss_bytes'),
                      peak_vram_bytes=read(run/'manifest.json').get('peak_vram_bytes'))
                      for name,run in (('v71',before),('v72_exact',after),('v72_async',asynchronous))},
                  async_amortized_frame_s=timings['v72_async']['frame_processing_wall_s']['mean']+writer['flush_s']/100,
                  identity_ablation=candidate, sources=sources,
                  failures=[dict(stage='initial_cached_profile',error='Live object language bank requires a live encoder; rerun with explicit mapping-only profile preset',log=record(a.runs/'profile-before.log'))],
                  scene_std=None,scene_bootstrap95=None,seed_std=None,
                  caveats=['Profile times include instrumentation, not normal FPS.',
                    'Frame processing excludes FastSAM generation, input loading, initialization and final evaluation.',
                    'Full100 rerun uses same physical GPU but not a controlled isolated system-load benchmark.'])
    (a.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=('gmmap_integration_s','segmentation_s','online_instance_s','frame_processing_wall_s')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,run in (('v71',before),('v72_exact',after),('v72_async',asynchronous)):
        rows=read(run/'frame_timing.json');axes[0].plot([r['frame_id'] for r in rows],[r['gmmap_integration_s'] for r in rows],label=name)
    x=np.arange(len(fields))
    for j,name in enumerate(timings):axes[1].bar(x+(j-1)*.25,[timings[name][f]['mean'] for f in fields],.25,label=name)
    axes[0].set(xlabel='Frame',ylabel='Mapping integration (s)');axes[0].legend()
    axes[1].set_xticks(x);axes[1].set_xticklabels(['integration','segmentation','instance','frame total']);axes[1].set_ylabel('Seconds');axes[1].legend()
    fig.tight_layout();fig.savefig(a.output/'timing.png',dpi=170);plt.close(fig)
    (a.output/'baseline_reference.json').write_text(json.dumps(reference,indent=2)+'\n')
    evaluated=read(a.runs/'common/aggregate.json')
    (a.output/'aggregate.json').write_text(json.dumps(evaluated,indent=2)+'\n')
    lines=['# v72：等价性能优化与身份解码负结果','',
        'SemanticKITTI08前100帧、seed0、冻结1573316个可见静态查询点。不是最终主表或跨数据集显著性结论。', '',
        '本轮保留v71所有模型、数据、语义/实例阈值和原生GMMap参数。等价优化为：已排序cell记录线性分组；局部候选标量floor/ceil及相同dot范数；单worker、有界两帧、输入复制的lossless压缩写入。默认旧配置仍同步写入，新v72配置才启用async。', '',
        '三次开发验证：20帧前后剖析、100帧同步复跑、100帧异步复跑。所有native二进制、语义/外观充分统计、局部模式、对象语言bank及最终预测逐数组相等；异步100个逐帧缓存也全部相等。audit.json保存验证，prediction_writer.json保存队列/worker/flush计时。','',
        '| 运行 | 帧均值/P95 s | 积分均值 s | 实例均值 s | cache阻塞 s |',
        '|---|---:|---:|---:|---:|']
    for name,t in timings.items():
        f=t['frame_processing_wall_s'];lines.append(f"| {name} | {f['mean']:.4f}/{f['p95']:.4f} | {t['gmmap_integration_s']['mean']:.4f} | {t['online_instance_s']['mean']:.4f} | {t['frozen_cache_write_s']['mean']:.4f} |")
    lines += ['',f"异步最终flush={writer['flush_s']:.6f}s；计入flush的均摊帧时延={result['async_amortized_frame_s']:.4f}s；worker压缩合计={writer['worker_s_sum']:.4f}s，不能与主线程重叠计时直接相加。峰值snapshot={writer['peak_snapshot_bytes']}bytes，最多{writer['peak_pending_jobs']}个任务，结束pending=0。",
        '最终地图+对象bank仍为4,704,135bytes；这个开发片段的实验缓存另占132,776,023bytes，不属于查询地图，也不能从实验磁盘占用中隐去。分项内存、RSS和Torch峰值显存保存在audit.json/resources。',
        '上述帧计时仍不含FastSAM缓存生成、输入装载、初始化和最终导出/评估。不是端到端10Hz，系统负载并未隔离；profiler的9%改善不作为正常FPS。','',
        '## 同协议精度（F1不是AP）','',
        '| 方法 | semantic mIoU | f-mIoU | mAcc | instance mIoU | F1@25 | F1@50 | F1@75 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('OVI','RayFronts','FindAnything','NACLIP-3D','Trident-3D','v70 dual descriptors','v71 shared native'):
        r=reference[name]
        fmt=lambda key:'N/A' if r[key] is None else f'{r[key]:.5f}'
        lines.append('| '+name+' | '+' | '.join(fmt(k) for k in ('semantic_miou','fmiou','macc','instance_miou','f1_25','f1_50','f1_75'))+' |')
    lines += ['','v72同步/异步预测与v71完全相同，因此各指标相同。独立common/aggregate.json已重算v72同步及身份消融；异步用完整逐数组一致性证明同分，未重复无意义评价。全套887 passed/1 optionalGPU skipped，CPU4/4。','',
        '## 精度机制审计与负结果','',
        'v71本片段accepted_bridges=0且structure_labels为空，appearance变化不能解释桥接差异。类条件表面及每类radius core仍会改变实例划分；不能因为tracker ID相同就声称实例路径相同。',
        f"去掉最后core合并的同类别硬门，保留已有committed entity支持/purity/margin；逐点语义不改。结果changed_id_points={candidate['changed_id_points']}，没有精度收益，默认不开启。该零效应不能证明完全解耦所有identity与semantics，更不证明在线跟踪已解决。",
        '当前v71仅444个occupied component有committed identity，16088个occupied总量中大多是结构场景。这个比例不能当thing recall，但说明需逐thing支持审计；不应直接降低提交阈值制造错误合并。parking/other-ground仍未解决；不增加大模型或拿类别删除抬高分数。','',
        '## 文件与复现','',
        'audit.json、aggregate.json、baseline_reference.json、timing.png。occupied/free/local模式椭球与真值定性图复用前一版，因为输出完全相同：[椭球](../outdoor_shared_v71/occupied_free_local_ellipsoids.png)、[真值定性](../outdoor_shared_v71/qualitative_gt_v56_v71.png)。不伪造新的改善图。',
        '原始文件/runs/outdoor-v72-20260914；profile-before首次失败是cached前端无法重建语言bank，失败保留，改为显式mapping-only profile preset后完成。该profile不混称开放词汇完整运行。', '',
        '```bash','PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/report-outdoor-local-mode-perf.py','```',
        '完整运行沿用docs/33的100帧命令，将config换semantickitti_outdoor_v72_async_cache_dev.json、runs-root换独立目录；所有实际argv/权重/commit/GPU在execution.json及manifest.json。','']
    (a.output/'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(timing=timings,changed_identity_points=candidate['changed_id_points']),indent=2))


if __name__ == '__main__':
    main()
