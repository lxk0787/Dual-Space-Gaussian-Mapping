#!/usr/bin/env python3
"""Publish only completed/hash-checked engineering results, not a new AP table."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('/runs/gaussian-shape-coherent-20261008'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); root = Path(__file__).resolve().parents[1]
    sources = {'benchmark.json': a.runs/'benchmark-release/benchmark.json',
               'shape_stress.json': a.runs/'shape-stress-verified/stress.json',
               'validation.json': a.runs/'parity-release/validation.json',
               'replay.json': a.runs/'causal-replay-release/replay.json'}
    records = {key: json.loads(path.read_text()) for key, path in sources.items()}
    for record in records.values():
        if record.get('failures') or record.get('status', 'complete') != 'complete':
            raise ValueError('incomplete or failed receipt')
        for path, expected in record.get('sources', {}).items():
            if digest(root/path) != expected:
                raise ValueError('changed source '+path)
    benchmark, stress, parity = [records[k] for k in ('benchmark.json', 'shape_stress.json', 'validation.json')]
    if set(benchmark['cases']) != {'kitti360-0000', 'semantickitti-0008'}:
        raise ValueError('missing outdoor development case')
    if set(stress['cases']) != {'office0', 'room0'} or len(parity['scenes']) != 4:
        raise ValueError('missing indoor or parity scene')
    if any(not r['exact'] or not r['readout']['exact_labels_confidence_overrides'] for r in benchmark['cases'].values()):
        raise ValueError('query mismatch')
    if any(r['changed'] != 0 for r in parity['scenes'].values()):
        raise ValueError('full-surface mismatch')
    test = a.runs/'pytest-verified.log'
    if '1395 passed, 1 skipped' not in test.read_text():
        raise ValueError('unexpected test completion')
    logs = [test, a.runs/'ctest-cpu.log', a.runs/'ctest-cuda-build.log']
    for log in logs[1:]:
        if '100% tests passed, 0 tests failed out of 4' not in log.read_text():
            raise ValueError('ctest incomplete')
    a.output.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items(): shutil.copy2(source, a.output/name)
    for log in logs: shutil.copy2(log, a.output/log.name)
    shutil.copy2(a.runs/'shape-stress-verified/object_ellipsoids.png', a.output/'object_ellipsoids.png')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    rows = []
    for ax, (scene, case) in zip(axes, benchmark['cases'].items()):
        old, new = case['readout']['pointwise_s'], case['readout']['auto_s']
        ax.plot(range(1, len(old)+1), old, 'o-', label='2b619e6 readout')
        ax.plot(range(1, len(new)+1), new, 'o-', label='coherent + segmented + unique-parent')
        ax.set_title(scene+' 300k points'); ax.set_xlabel('paired repeat'); ax.set_ylabel('CPU seconds'); ax.legend(fontsize=8)
        rows.append(f"| {scene} | {np.mean(old):.3f} | {np.mean(new):.3f} | {np.percentile(new,95):.3f} | {np.mean(old)/np.mean(new):.2f}× |")
    fig.savefig(a.output/'readout_performance.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    stress_rows = []
    for ax, (scene, case) in zip(axes, stress['cases'].items()):
        cs = case['conditions']
        ax.bar(['Ward', 'shape'], [100*cs[k]['changed_fraction'] for k in ('ward', 'shape')])
        ax.set_title(scene+' compression stress'); ax.set_ylabel('Changed vs accepted labels (%)\nNOT error against GT')
        stress_rows.append(f"| {scene} | {case['source_components']} → {cs['shape']['components']} | {case['source_bytes']} → {cs['shape']['model_bytes']} | {100*cs['ward']['changed_fraction']:.3f}% | {100*cs['shape']['changed_fraction']:.3f}% |")
    fig.savefig(a.output/'shape_stress.png', dpi=180); plt.close(fig)
    lines = ['# 高斯论文借鉴与代码优化验证', '',
        '2026-10-08。已接受配置的精确性能优化通过；形状合并候选完成实现，但没有稳定精度收益证据，默认关闭。', '',
        '论文机制、源码适用性、推导和实现边界见 [详细技术说明](../../../docs/70_高斯形状合并与空间相干查询.md)。', '',
        '## 完整读出性能', '',
        'CPU 4 线程，冻结地图均匀取 300k 点，预热后五次交替配对。计时包括本次 native 查询、稀疏实例概率、排他规则和旧标签审计；不含分割、VLM、建图积分，不是整机 FPS。', '',
        '| 开发场景 | 原读出均值 s | 新读出均值 s | 新读出 P95 s | 加速 |',
        '|---|---:|---:|---:|---:|'] + rows + ['',
        '参考为 2b619e6 的原始 CSR 归约和逐点 graph decode 加逐点 native 查询，不是重复查询更重的更早版本。主机共享负载下的工程测量，不作为论文实时性主表。', '',
        '连续 16 点不排序的早期实现无稳定收益，保留于 `/runs/gaussian-shape-coherent-20261008/coherent-benchmark/`。只启用 Morton 批查询时整段读出仅改善约 3%；主要后续收益来自分段归约和唯一 parent 解码。', '',
        '## 精度与可撤回性验证', '',
        f"四个完整冻结表面共 {sum(r['points'] for r in parity['scenes'].values()):,} 个点，变化数为零。室内核对实例标签，语义输入和算法未改；室外核对 xyz、语义、置信度和实例 ID。", '',
        'KITTI-360 0000 与 SemanticKITTI 08 各 20 个真实因果缓存帧通过逐帧标签、图状态、置信度和 override 对照。不是把最终地图倒灌到历史帧。没有重跑网络，也没有新的 AP/mIoU 改善声明。', '',
        'Python/OVI：1395 passed，1 个需显式 GPU 的可选测试跳过。GMMap CPU ctest：4/4；CUDA-capable 构建 ctest：4/4，后者仍是 CPU 测试路径，不算 GPU kernel 实测。', '',
        '## 形状候选与压缩压力测试', '',
        '新增 shape_weight=0.25 候选，固定已有实例 ID，对每个对象的冻结 GMM 降到约 75% component。原始在线矩未完整保存在该模型中，因此从已发布 count/mean/covariance 重建相同的控制输入。它是离线表示压力测试，不是在线实验。', '',
        '| 场景 | component 数 | 实例 GMM payload 字节 | Ward 标签变化率 | shape 标签变化率 |',
        '|---|---:|---:|---:|---:|'] + stress_rows + ['',
        '变化率是相对于既有预测，不是相对于真值的错误率。字节仅为实例 GMM 二进制，绝非包含 native occupied/free、对象语言表和观测账本的完整地图。室内两场景结果方向不一致，不调整阈值追求聚合分数，不启用该候选作为默认。', '',
        '单测发现并修复了撤回远处观测后的矩相消问题。早期失败日志仍保留在 runs 的 pytest-release.log；最终 pytest-verified.log 已通过。', '',
        '## 运行入口与复现', '',
        '精确优化入口：`scripts/run-three-branch.py --profile indoor|outdoor --runtime coherent`。默认不执行，加入 `--execute` 才运行。算法仍是已接受的 three_branch_indoor_v1 或室外 R/U1c。', '',
        '形状候选只通过 `run-replica-benchmark.py --gmmap-config-preset three_branch_shape_merge_dev_v1` 显式选择。没有把它夹带到上述 coherent 默认配置中。', '',
        '```bash',
        'export PYTHONPATH=src:/runs/gmmap-build-shape-coherent-v1-cuda/python',
        'export CUDA_VISIBLE_DEVICES=',
        'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4',
        'python scripts/benchmark-coherent-support.py --output /runs/NEW/coherent-benchmark',
        'python scripts/diagnose-shape-merge.py --output /runs/NEW/shape-stress',
        'python scripts/validate-three-branch-integration.py --output /runs/NEW/parity',
        'python scripts/validate-query-reuse-replay.py --output /runs/NEW/replay',
        'ctest --test-dir third_party/GMMap/build-cpu --output-on-failure',
        '```', '',
        '## 图表', '',
        '- [完整读出性能](readout_performance.png)',
        '- [形状压力测试](shape_stress.png)',
        '- [两个室内场景的实例椭球对比](object_ellipsoids.png)：accepted、Ward、shape 三行，统一世界 X/Z 坐标和 2σ；不是 GT 几何。', '',
        '尚未证明形状候选能提升在线 AP/mIoU，也未完成 UfM* 深度不确定性校准、G²SR 网络训练、M2-SMap 超二次曲面重建或 Gleanmer 芯片复现。这些不作为本轮已完成成果。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    atomic_json(a.output/'manifest.json', dict(schema='gaussian_shape_coherent_report_v1',
        sources={str(path): digest(path) for path in sources.values()},
        integration_parent='2b619e6', source_head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        gmmap_commit=subprocess.check_output(['git','-C','third_party/GMMap','rev-parse','HEAD'], text=True).strip(),
        ovi_commit=subprocess.check_output(['git','-C','third_party/OVI-MAP','rev-parse','HEAD'], text=True).strip(),
        accepted_shape_candidate=False, new_accuracy_evaluation=False))


if __name__ == '__main__': main()
