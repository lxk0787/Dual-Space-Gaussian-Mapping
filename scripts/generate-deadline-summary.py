#!/usr/bin/env python3
"""Regenerate the deadline index from validated, protocol-separated reports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/latest/deadline_20260912'
INDOOR = ROOT / 'reports/latest/indoor_ovi_protocol_v25'
METRICS = ('instance_miou', 'instance_ap25', 'instance_ap50', 'instance_ap75',
    'semantic_miou', 'semantic_fmiou', 'semantic_macc', 'semantic_instance_ap25',
    'semantic_instance_ap50', 'semantic_instance_ap_all')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def source(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def storage_comparison():
    """Actual persistent artifacts; not peak process memory or checkpoints."""
    paths = {
        'RayFronts': Path('/runs/semantickitti-rayfronts-80m-dev100/seq08/rayfronts_map.pt'),
        'NACLIP-3D': Path('/runs/deadline-20260912-outdoor-baselines/semantickitti-naclip3d-80m-dev100/seq08/rayfronts_map.pt'),
        'Trident-3D': Path('/runs/deadline-20260912-outdoor-baselines/semantickitti-trident-80m-dev100/seq08/rayfronts_map.pt'),
    }
    rows = {name: dict(path=str(path), serialized_bytes=path.stat().st_size)
        for name, path in paths.items() if path.is_file()}
    run = Path('/runs/deadline-20260912-outdoor-dev/v56-fastsam-language/seq08/seed-0')
    files = sorted(path for path in (run / 'maps/gmmap').rglob('*') if path.is_file())
    if files:
        rows['v56'] = dict(serialized_bytes=sum(path.stat().st_size for path in files),
            paths=[dict(path=str(path), bytes=path.stat().st_size) for path in files],
            scope='persistent map, instance evidence and object language bank; not peak RSS/VRAM')
    return rows


def write_storage_figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(rows)
    values = [rows[name]['serialized_bytes'] / 1_000_000 for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, values, color=['#4c78a8' if name != 'v56' else '#e45756' for name in names])
    ax.bar_label(bars, labels=[f'{value:.2f}' for value in values], padding=3)
    ax.set_ylim(0, max(values, default=1) * 1.18)
    ax.set_ylabel('Actual persistent map bytes / 1,000,000')
    ax.set_title('Same 100-frame input: serialized maps, not peak memory')
    fig.tight_layout()
    fig.savefig(OUT / 'serialized_storage.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--finalize', action='store_true', help='deadline handoff, not scientific target achievement')
    args = parser.parse_args()
    indoor = read(INDOOR / 'aggregate.json')
    ovo = read(OUT / 'indoor/ovo18_adapted_aggregate.json')
    common = read(OUT / 'outdoor_baselines/comparison_metrics.json')
    full80m = read(OUT / 'outdoor_baselines/full80m_comparability_audit.json')
    payload = dict(schema='deadline-index-v1', generated_utc=datetime.now(timezone.utc).isoformat(),
        deadline_utc='2026-09-12T07:00:00Z', deadline_handoff=args.finalize,
        all_research_targets_achieved=False,
        sources=[source(p) for p in (INDOOR/'aggregate.json', OUT/'indoor/ovo18_adapted_aggregate.json',
            OUT/'outdoor_baselines/comparison_metrics.json')], indoor={})
    lines = ['# 2026-09-12 室内外评测与开发总入口', '',
        '用户截止时间：北京时间 9 月 12 日 15:00（UTC 07:00）。', '',
        '**当前不能声称“室内全面持平、室外显著超过全部基线、基本实时”已经实现。** '
        '这里把已完成的完整数据集、短开发实验、历史协议及缺失项分别列出，未用论文数字补填本地运行。', '',
        '## 三个目标的实际状态', '',
        '|目标|已有可验证结果|仍缺少|', '|---|---|---|',
        '|完整室内评测|Replica 8 场景和 ScanNet 18 场景的 OVI、v25、历史方法；本轮补齐 OVO ScanNet18|OVI 论文全部其他基线的本地同协议执行；ScanNet200 论文口径不能用 NYU40 冒充|',
        '|室外效果、速度与存储|修复 eSAM 坐标契约；轻量 FastSAM 前端隔离；等价积分加速 10.36%；实例更新等价加速约 14%|显著优于全部方法、端到端实时、完整序列与多种子确认均未达成|',
        '|完整室外评测|历史 KITTI-360 public9、SemanticKITTI public11；新增 80m 开发前缀真实基线及 Trident 完整 4,071 帧|最新算法与所有真实系统在两个完整数据集上的统一矩阵，缺项不作零分|', '',
        '## 室内：完整实例与语义指标', '',
        '所有随机阶段先在场景内平均 seeds 0/1/2，再做场景宏平均；OVO 确定性运行单 seed。'
        '下面的 instance mP25/50/75 是 OVI 官方脚本 `AP` 键对应的工作点精度，不能解释为 PR 曲线面积。'
        'semantic-instance AP 则沿用其官方独立评测定义。', '']
    for protocol, title in [('replica_ovi8', 'Replica OVI-8'), ('scannet_ovi18_nyu40', 'ScanNet OVI-18 / NYU40')]:
        methods = indoor[protocol]
        payload['indoor'][protocol] = methods
        lines += [f'### {title}', '',
            '|方法|完成 cells|inst mIoU|mP25|mP50|mP75|sem mIoU|f-mIoU|mAcc|SI-AP25|SI-AP50|SI-APall|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, value in methods.items():
            means = [value['aggregate'][metric]['macro_mean'] for metric in METRICS]
            if not np.isfinite(means).all():
                raise ValueError(f'nonfinite complete metric: {protocol}/{name}')
            lines.append(f"|{name}|{value['successful_cells']}/{value['expected_cells']}|" + '|'.join(f'{x:.4f}' for x in means) + '|')
        if protocol == 'scannet_ovi18_nyu40':
            lines.append('|OVO adapted（seed0）|18/18|' + '|'.join(
                f"{ovo['aggregate']['ovo_adapted'][m]['mean']:.4f}" for m in METRICS) + '|')
        lines += ['', '逐场景数值、标准差与 scene-bootstrap 95% CI 保存在 '
            '[完整室内报告](../indoor_ovi_protocol_v25/README.md)；新增 OVO 的同 seed 配对见 '
            '[本轮室内审计](indoor/README.md)。', '']
    lines += ['Replica v25 相对 OVI：语义 mIoU **+0.0239**，但 instance mIoU **−0.0267**、mP50 **−0.0154**。'
        'ScanNet v25：mP50 **+0.0100**，但语义 mIoU **−0.0126**。不能只选正指标宣称全面持平。', '',
        '室内 v25 保留 OVI 在线身份和 TSDF shadow/common surface；紧凑 GMM 文件大小不等于包含 TSDF 的整机存储。'
        '既有端到端速度约 Replica 0.1889 FPS、ScanNet 0.2906 FPS，不能宣称实时。', '',
        '## 室外：相同查询协议的系统比较', '',
        'SemanticKITTI08 **0–99 帧开发集**，固定 19 类，传感器可见静态查询，80m，0.5m 最近表面投影，最终地图 retrospective。'
        '保留各系统原生前端，同一 GT/查询/评测代码；不是同前端表征消融，也不是完整序列或论文原始排行榜。', '',
        '|方法|fixed19 mIoU|f-mIoU|mAcc|unknown|inst mIoU|F1@25|F1@50|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, value in common['methods'].items():
        instance = value['instance']
        sem = [value[k] for k in ('fixed19_miou', 'frequency_weighted_iou', 'mean_accuracy', 'unknown_fraction')]
        tail = 'N/A|N/A|N/A' if instance is None else '|'.join(f'{x:.4f}' for x in [
            instance['matched_instance_miou'], instance['metrics']['one_to_one_f1_25'], instance['metrics']['one_to_one_f1_50']])
        lines.append(f'|{name}|' + '|'.join(f'{x:.4f}' for x in sem) + '|' + tail + '|')
    payload['outdoor_common'] = common
    lines += ['', 'v56 的语义 mIoU 仅略高于 RayFronts，约 **+0.0011**；这不是统计显著的“远超”。'
        'v56 instance mIoU 仍低于 OVI，虽然 F1 更高。RayFronts/NACLIP/Trident 原生没有实例身份，'
        '不把语义连通域当成原生实例、不填零分。', '',
        '当前薄小类主要问题：trunk 被分到 vegetation；traffic-sign 被分到 pole/building；person 被分到 building。'
        '二维 FastSAM 提议覆盖改善很大，但旧三维图只能 merge、不能 split，信息没有充分进入三维空间支持。'
        '局部分区 v57/v58 产生小碎片，实例指标下降；增加共视/支持间隙门控的 v59/v60 没有有效分裂，指标不变；'
        'v61 类别路由使整体语义及 F1 下降，均不升级为最佳版。', '',
        '同一查询点上的阶段审计：交通标志原先正确的 7,111 个点中，有 5,196 个在最终地图失去正确类别；'
        '但 person 的正确点由前端 383 增到地图 865，trunk 则前端和地图均为 0。'
        '因此不能把所有薄小类失败都归因于 Gaussian 吞并。直接连续查询的 sign 正确点为 3,853，'
        '还低于现有表面查询的 4,086；简单替换解码器也没有提升证据。'
        '这些是 GT 仅用于统计的只读诊断，不是用 GT 优化的主方法结果。', '',
        '当前 v56 使用轻量结构语义前端和对象级 CLIP 证据的混合路线。固定 19 类成绩本身不等于验证任意开放词汇查询；'
        '自由空间不携带实例或语义，语言向量不复制到每个 Gaussian。', '',
        '完整 19 类图表和各系统说明见 [室外基线报告](outdoor_baselines/README.md)。'
        '旧 KITTI-360 public9、SemanticKITTI public11 使用各自历史完整协议，'
        '不能把其高分与这里的 100 帧/80m 数字直接比较。', '',
        '## 已验证的性能工程', '',
        '两步等价优化将同一 100 帧积分均值从 **0.294595 → 0.270236 → 0.264084 s/frame**，下降 **10.36%**。'
        '每次精确回放均通过 122 项地图/数组/预测/状态检查。FastSAM 提议另需约 0.074 s/frame，'
        '还需计入语义网络、I/O 和导出，因此缓存积分 FPS 不等于端到端 FPS。', '',
        '阶段分析中原生深度积分约 84.6 ms/输入帧（每帧 4 个投影视图）；其余局部模式、lineage、查询和语言还有开销。'
        '这不是简单换一张更大 GPU 就会消失的问题。', '',
        '最新 v56 提议提升/栅格化优化通过 **123/123** 项一致性检查：'
        'proposal lift **41.32 → 33.94 ms**，online instance **98.01 → 84.31 ms**；'
        'integration + online 合计 **368.64 → 351.44 ms/frame**（约 −4.67%，仍不含全部前端/I/O）。'
        '同一共享代码在 KITTI-360 v22 的 87 帧复测中保持预测/状态一致，但计时变化仅 −0.12%，属于噪声；'
        '不把 SemanticKITTI 的加速比例推广到所有数据集。', '',
        'RayFronts 开发运行记录的 native `process_posed_rgbd` 均值约 **24.52 ms**，'
        '也不包含全部 I/O 和最终文本查询，但足以说明本方案尚无运行速度优势。'
        '当前可验证优势主要是序列化紧凑性，而非“已实时且全面更准”。', '',
        '## 已完成与在途的完整 80m 序列', '',
        '完整序列与 100 帧开发前缀分开报告，以下是 all-return 官方语义 API 口径。'
        'API `Acc avg` 是 aggregate point accuracy，不是 mean class accuracy。'
        '新方案及 RayFronts 的完整同协议进度与可比性以 '
        '[完整序列审计](outdoor_baselines/full80m_comparability_audit.json) 为准；未完成项不填入得分表。', '',
        '这些配置在 sequence08 的前缀开发，因此完整08只算同一开发轨迹的长程验证，不是独立 held-out 泛化结果。', '',
        '## 图表与原始结果在哪里', '',
        '- [室内完整对比与逐场景差值](indoor/README.md)',
        '- [室外统一基线、逐类差值、历史序列覆盖](outdoor_baselines/README.md)',
        '- [室外开发消融、性能曲线、占据/自由椭球](outdoor_development/README.md)',
        '- [同帧 RGB/GT 传感器点/二维提议](outdoor_development/05_verified_proposal_overlay_frame0.png)',
        '- [高对比度 occupied/free 与局部模式椭球](outdoor_development/04_v47_exact_geometry_high_contrast.png)',
        '- [异常大协方差的只读 native 审计](outdoor_development/geometry_diagnostic/README.md)',
        '- [v56 完整序列运行进度快照](outdoor_development/full_v56/progress_20260912T0655Z.json)',
        '- 大型预测、地图、模型缓存、运行日志仍在 `/runs/deadline-20260912-*`，不提交 Git。', '',
        '## 复现入口', '', '```bash',
        'OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-deadline-summary.py',
        '```', '', '各子报告给出原始路径、输入与代码哈希；`summary.json` 保存本页源报告哈希及完整室内聚合。', '']
    payload['serialized_storage'] = storage_comparison()
    payload['full80m_audit'] = full80m
    active_run = Path('/runs/deadline-20260912-outdoor-dev/v56-fastsam-language-full/seq08/seed-0')
    cached_ids = sorted(int(path.stem) for path in (active_run / 'frozen_predictions').glob('*.npz'))
    payload['full_v56_progress'] = dict(run=str(active_run), expected_frames=4071,
        saved_prediction_frames=len(cached_ids), latest_saved_frame=cached_ids[-1] if cached_ids else None,
        contiguous_from_zero=cached_ids == list(range(len(cached_ids))),
        metrics_complete=(active_run / 'scene_metrics.json').is_file(),
        note='Saved frontend predictions precede geometry integration; this is progress, not completed mapping or partial benchmark metrics.')
    full_table = ['', '|完整08 / 80m 方法|已完成建图帧|官方 mIoU|API Acc avg|',
        '|---|---:|---:|---:|']
    for key, name in [('trident_full80m', 'Trident-3D'), ('existing_rayfronts_fullseq08', 'RayFronts'),
                      ('naclip3d_full80m', 'NACLIP-3D'), ('our_v56_full80m', 'v56')]:
        value = full80m.get(key, {})
        miou, accuracy = value.get('semantic_api_miou'), value.get('semantic_api_acc_avg_point_accuracy')
        scores = '待完成|待完成' if miou is None or accuracy is None else f'{miou:.5f}|{accuracy:.5f}'
        full_table.append(f"|{name}|{value.get('frames', '运行中')}|{scores}|")
    insertion = lines.index('## 图表与原始结果在哪里')
    lines[insertion:insertion] = full_table + ['']
    write_storage_figure(payload['serialized_storage'])
    lines += ['## 紧凑表征的实际存储', '',
        '以下为同一100帧输入下的真实序列化地图；v56包含对象级语言bank。'
        '不包含网络权重、输入缓存、导出采样点，也不是运行峰值内存。', '',
        '|方法|真实持久文件 bytes|', '|---|---:|']
    for name, value in payload['serialized_storage'].items():
        lines.append(f"|{name}|{value['serialized_bytes']:,}|")
    lines += ['', '![serialized map storage](serialized_storage.png)', '']
    validation_root = Path('/runs/deadline-20260912-validation')
    pytest_log = validation_root / 'pytest-final.log'
    ctest_log = validation_root / 'ctest-final.log'
    if pytest_log.is_file() and ctest_log.is_file():
        pytest_text, ctest_text = pytest_log.read_text(), ctest_log.read_text()
        match = re.search(r'^(\d+) passed in [\d.]+s$', pytest_text, flags=re.MULTILINE)
        if not match or '100% tests passed, 0 tests failed out of 3' not in ctest_text:
            raise ValueError('final validation logs are incomplete or have failures/skips')
        payload['validation'] = dict(pytest_passed=int(match.group(1)), ctest_passed=3,
            explicit_cuda_device=3, source_logs=[source(pytest_log), source(ctest_log)])
        lines += ['## 最终软件验证', '',
            f"Python/OVI 测试 **{match.group(1)} 项全部通过**；GMMap CPU ctest **3/3**。"
            '启用可选 CUDA projection 测试时显式选择 GPU3，没有将 skipped 当 passed。', '',
            '```bash',
            'CUDA_VISIBLE_DEVICES=3 GMMAP_TEST_CUDA_PROJECTION=1 OPENBLAS_NUM_THREADS=1 '
            'PYTHONPATH=src:third_party/OVI-MAP:third_party/OVI-MAP/scripts '
            'pytest -q tests third_party/OVI-MAP/scripts/tests',
            'ctest --test-dir third_party/GMMap/build-cpu --output-on-failure', '```', '']
    for relative in ('outdoor_baselines/full80m_comparability_audit.json',
                     'outdoor_baselines/coverage_audit.json', 'outdoor_development/development.json'):
        path = OUT / relative
        if path.is_file():
            payload['sources'].append(source(path))
    # Bring existing validated all-scene visuals under this single report root.
    for prefix in ('01_', '02_', '03_'):
        for path in INDOOR.glob(prefix + '*.png'):
            shutil.copy2(path, OUT / 'indoor' / ('frozen_v25_' + path.name))
    write(OUT / 'summary.json', payload)
    (OUT / 'README.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
