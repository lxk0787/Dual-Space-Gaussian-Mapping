#!/usr/bin/env python3
"""Join validated U1 reports, retaining protocol and baseline caveats."""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/latest/outdoor_unified_candidates'
RUNS=Path('/runs/outdoor-unified-20260915')
SCENES=('kitti360_0000','semantickitti_08','tartanground_Downtown_P0000',
        'tartanground_ConstructionSite_P0000','tartanground_AbandonedCable_P0000')
RUN_NAMES=('full-kitti360','full-semantickitti','full-tartanground','full-ConstructionSite','full-AbandonedCable')


def read(p):return json.loads(Path(p).read_text())


def contract_gate(contracts,expected):
    if len(contracts)!=expected:return dict(status='pending_full_runs',completed=len(contracts),expected=expected)
    for key in ('candidate','base_resolved_sha','policy_sha'):
        if len({c[key] for c in contracts})!=1:raise ValueError('mixed candidates: '+key)
    if any(c['smoke_frames'] or c['gt_in_mapping'] for c in contracts):raise ValueError('smoke or oracle in full table')
    return dict(status='complete_same_candidate',completed=expected,expected=expected,
        candidate=contracts[0]['candidate'],base_resolved_sha=contracts[0]['base_resolved_sha'],policy_sha=contracts[0]['policy_sha'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=REPORT);a=p.parse_args()
    three=read(REPORT/'u1_scene_wise.json');tartan=read(REPORT/'tartan_three/scene_wise.json')
    rows=list(three['rows'])
    rows.extend(dict(r,scene='tartanground_'+r['scene']+'_P0000') for r in tartan['rows'] if r['scene']!='Downtown')
    contracts=[];resources=[];coverage={};execution_failures=[]
    for name in ('findanything-small-lane.json','findanything-small-lane-r2.json',
                 'unified-lane-kitti.json','unified-lane-other.json'):
        path=RUNS/name
        if path.exists():execution_failures.extend(dict(lane=name,**f) for f in read(path).get('failures',[]))
    for scene,name in zip(SCENES,RUN_NAMES):
        run=RUNS/name
        row=next(r for r in rows if r['scene']==scene and r['method']=='GMMap-U1')
        if row['status']!='validated_complete':continue
        manifest=read(run/'manifest.json');contracts.append(manifest['unified_contract'])
        m=read(run/'scene_metrics.json')['gmmap'];t=read(run/'frame_timing.json');lat=[f['frame_processing_wall_s'] for f in t]
        resources.append(dict(scene=scene,frames=len(manifest['selected_frames']),
            map_with_object_bank_bytes=m['serialized']['total_with_object_language_bank'],
            object_bank_bytes=m['serialized']['object_language_bank_serialized'],
            accounted_map_memory_bytes=m['memory']['total_accounted'],
            occupied=m['statistics']['occupied_components'],free=m['statistics']['free_components'],
            mapping_mean_s=float(np.mean(lat)),mapping_p95_s=float(np.percentile(lat,95)),
            peak_rss_bytes=manifest['peak_rss_bytes'],peak_vram_bytes=manifest['peak_vram_bytes'],
            note='Mapping timing uses cached proposals; not end-to-end online FPS'))
    for scene in ('ConstructionSite','AbandonedCable'):
        path=RUNS/f'findanything-{scene}-evaluation/official_aligned_prediction.npz'
        if not path.exists():continue
        with np.load(path) as z:
            gt=z['ground_truth'];pred=z['prediction'];valid=gt!=0;known=valid&(pred!=0)
        coverage[scene]=dict(unknown_fraction_at_valid_GT=float(np.mean(pred[valid]==0)),
            accuracy_conditioned_on_nonunknown_prediction=float(np.mean(pred[known]==gt[known])),
            note='Diagnostic only, not a substitute metric. Unknown cause not yet isolated; do not claim paper reproduction.',source=record(path))
    gate=contract_gate(contracts,5)
    result=dict(contract_validation=gate,rows=rows,resources=resources,findanything_coverage_audit=coverage,
        sources=[record(REPORT/'u1_scene_wise.json'),record(REPORT/'tartan_three/scene_wise.json')],
        failures=three['failures']+tartan['failures']+execution_failures,tartanground_aggregate=tartan['aggregate'],
        cross_dataset_macro=None,seed_std=None,accuracy_promotion='Not established; negative transfer must remain visible',
        protocol_note='Same candidate, different native dataset evaluation contracts; full DEVELOPMENT trajectories, single seed; no significance claim.')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'overview.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# 统一室外候选 U1：完整轨迹验证','',
        f"统一配置校验：`{gate['status']}`，已完成 {len(contracts)}/5 条轨迹。这是开发验证，不是独立测试主表。",'',
        '同一 FastSAM-s / SegFormer-B0 / NACLIP-CLIP、GMMap 几何/稀疏证据/身份/解码规则；仅传感器、量程、词表 ID 和数据集官方评测适配不同。',
        '历史 KITTI v22、SK v56、Downtown v17 不是同一个系统，不能拼成统一方法。','',
        '## 语义比较','',
        '每格为 mIoU / f-mIoU（%）。缺失不记零；FindAnything 是显式适配诊断，不是论文结果复现。','',
        '| 场景 | U1 | RayFronts | FindAnything adapted | OVI adapted |', '|---|---:|---:|---:|---:|']
    def pair(r):
        if r is None or r.get('metrics') is None:return '待完成 / N/A'
        m=r['metrics'];return f"{100*m['semantic_miou']:.2f} / {100*m['semantic_fmiou']:.2f}"
    for scene in SCENES:
        vals=[]
        for method in ('GMMap-U1','RayFronts','FindAnything-adapted','OVI-adapted'):
            if method=='FindAnything-adapted' and scene=='kitti360_0000':method='FindAnything-StereoSmall-adapted'
            vals.append(pair(next((r for r in rows if r['scene']==scene and r['method']==method),None)))
        lines.append('| '+scene+' | '+' | '.join(vals)+' |')
    lines+=['','KITTI FindAnything 仅显示新 FoundationStereo-Small 955 帧结果；旧稀疏 LiDAR 分数仍留在详细表，但不冒充立体前端。',
        'TartanGround 无确认的持久三维实例 GT，实例指标为 N/A。KITTI 官方实例 AP 与 SemanticKITTI F1/PQ/LSTQ 不混算；详见 [实例表](RESULTS.md)。',
        '', '## 地图与耗时','',
        '| 场景 | 帧 | occupied / free | 总序列化 MiB（含对象语言表） | 建图 mean / P95 秒 |',
        '|---|---:|---:|---:|---:|']
    for r in resources:
        lines.append(f"| {r['scene']} | {r['frames']} | {r['occupied']} / {r['free']} | {r['map_with_object_bank_bytes']/2**20:.2f} | {r['mapping_mean_s']:.3f} / {r['mapping_p95_s']:.3f} |")
    lines+=['','上述时间含本轮建图路径，但使用缓存 FastSAM 提议，不能宣称为端到端实时 FPS；完整 RSS/VRAM/分项字节在 overview.json。',
        '', '## 对比边界和结果可信度','',
        'FindAnything 新增 TartanGround 结果出现大量 unknown（ConstructionSite 75.30%，AbandonedCable 59.49%），需要继续定位覆盖/融合/导出影响，不能当作已充分验证的论文级基线。',
        '统一配置完成不等于精度通过。当前 Downtown 与 ConstructionSite 的 U1 mIoU 低于 RayFronts；不得只用 f-mIoU 的局部增益宣称整体超越。',
        '三个 TartanGround 场景的 scene mean/std/bootstrap95 在 [明细](tartan_three/scene_wise.json)；尚缺任一场景的方法不计算不完整均值。跨数据集不汇总一个总 mIoU。',
        '', '## 可视化入口','',
        '[TartanGround 三场景](tartan_three/README.md)：逐类 IoU、GT/预测/错误、occupied/free 椭球、逐帧时延。',
        '本目录 `class-comparison-*`、`ellipsoids-*`、`timing-*` 为三个原始开发场景图。原始预测和运行配置位于 `/runs/outdoor-unified-20260915/`。',
        '', '复现：先运行 report-outdoor-unified-candidate.py 和 report-unified-tartan-three.py，再运行 report-unified-outdoor-overview.py；统一 `PYTHONPATH=src`。']
    (a.output/'OVERVIEW.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(gate))


if __name__=='__main__':main()
