#!/usr/bin/env python3
"""Render validated static-protocol pilot results; never rebuild maps."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/runs/outdoor-static-unified-v2-20260922')
OUT = ROOT/'reports/latest/outdoor_static_unified_v2'
METHODS = ['U18','U7','RayFronts','OVI-adapted','FindAnything-adapted']
RANGES = ['0-10m','10-20m','20-40m','40-80m']


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def fmt(v):
    return 'N/A' if v is None else f'{v:.4f}'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table = []
    details = {}
    manifests = {}
    per_class_instances = {}
    for dataset,dirname in [('kitti360','kitti360-pilot-final'),('semantickitti','semantickitti-pilot')]:
        run=RAW/dirname
        m=json.loads((run/'manifest.json').read_text())
        if m['status']!='complete' or m['failures'] or m['evaluated_frames']!=32:
            raise ValueError(f'incomplete run {run}')
        a=json.loads((run/'aggregate.json').read_text())
        if len(a)!=30: raise ValueError('missing conditions')
        manifests[dataset]=m
        details[dataset]=a
        per_class_instances[dataset] = {}
        for method in METHODS:
            rows = [json.loads(path.read_text()) for path in sorted((run/'frame_metrics'/method).glob('*-native-0.5m.json'))]
            if len(rows) != 32: raise ValueError('missing frame-level metrics')
            classes = {}
            for c in m['native_thing_ids']:
                values = [row['all'].get('instance_by_class',{}).get(str(c)) for row in rows]
                if values[0] is None:
                    classes[str(c)] = None
                    continue
                count = sum(v['gt_objects'] for v in values)
                size = sum(v['gt_object_points'] for v in values)
                classes[str(c)] = dict(name=m['native_taxonomy'].get(str(c),'absent-from-native-semantic-eval'),
                    gt_object_observations=count, gt_object_points=size,
                    miou=sum(v['matched_iou_sum'] for v in values)/count if count else None,
                    f_miou=sum(v['size_weighted_iou_sum'] for v in values)/size if size else None)
            per_class_instances[dataset][method] = classes
        for vocab in ('native','common13'):
            names=list(m['native_taxonomy'].values()) if vocab=='native' else list(COMMON_TAXONOMY.values())
            # Serialized native dict preserves evaluator insertion order.
            points=None
            for method in METHODS:
                key=f'{method}/{vocab}/0.5m'
                v=a[key]['all']; s,i=v['semantic'],v['instance']
                if points is not None and points!=v['points']: raise ValueError('support mismatch')
                points=v['points']
                table.append(dict(dataset=dataset,method=method,vocabulary=vocab,points=points,
                    semantic_miou=s['miou_fixed_taxonomy'],semantic_f_miou=s['frequency_weighted_iou'],
                    instance_miou=i['miou'] if i else None,instance_f_miou=i['f_miou'] if i else None,
                    unknown_semantic_fraction=float(np.asarray(s['confusion'])[-1,:-1].sum()/max(points,1))))
            fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
            for method in METHODS:
                vals=[a[f'{method}/{vocab}/0.5m'][r] for r in RANGES]
                axes[0].plot(RANGES,[v['semantic']['miou_fixed_taxonomy'] for v in vals],marker='o',label=method)
                axes[1].plot(RANGES,[v['semantic']['frequency_weighted_iou'] for v in vals],marker='o',label=method)
            axes[0].set_title('Semantic mIoU (fixed vocabulary)');axes[1].set_title('Semantic f-mIoU')
            for ax in axes: ax.set_ylim(0,1);ax.grid(alpha=.2);ax.set_xlabel('LiDAR observation range')
            axes[1].legend(fontsize=8)
            fig.suptitle(f'{dataset} / {vocab} / static final-map 32-observation pilot, 5-NN 0.5m')
            fig.savefig(OUT/f'{dataset}_{vocab}_semantic_range.png',dpi=160);plt.close(fig)
            fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
            for method in METHODS:
                vals=[a[f'{method}/{vocab}/0.5m'][r]['instance'] for r in RANGES]
                if vals[0] is None:continue
                for ax,metric in zip(axes,['miou','f_miou']):
                    ax.plot(RANGES,[v[metric] for v in vals],marker='o',label=method)
            axes[0].set_title('Instance matched mIoU');axes[1].set_title('Instance size-weighted f-mIoU (custom)')
            for ax in axes: ax.set_ylim(0,1);ax.grid(alpha=.2);ax.set_xlabel('Range-clipped regions, >=50 GT points')
            axes[1].legend(fontsize=8)
            fig.suptitle(f'{dataset} / {vocab} / static final-map 32-observation pilot, 5-NN 0.5m')
            fig.savefig(OUT/f'{dataset}_{vocab}_instance_range.png',dpi=160);plt.close(fig)
            matrix=np.array([a[f'{method}/{vocab}/0.5m']['all']['semantic']['class_iou'] for method in METHODS])
            fig,ax=plt.subplots(figsize=(14,4.8),layout='constrained')
            im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
            ax.set_xticks(range(len(names)),names,rotation=60,ha='right');ax.set_yticks(range(len(METHODS)),METHODS)
            for y in range(len(METHODS)):
                for x in range(len(names)):ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',fontsize=7,color='white' if matrix[y,x]<.5 else 'black')
            ax.set_title(f'{dataset} / {vocab}: per-class semantic IoU, 5-NN 0.5m pilot')
            fig.colorbar(im,ax=ax)
            fig.savefig(OUT/f'{dataset}_{vocab}_class_iou.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for method in METHODS:
            vals=[a[f'{method}/native/{r}m']['all'] for r in (.5,1.,2.)]
            axes[0].plot([.5,1,2],[v['semantic']['miou_fixed_taxonomy'] for v in vals],marker='o',label=method)
            if vals[0]['instance'] is not None:
                axes[1].plot([.5,1,2],[v['instance']['miou'] for v in vals],marker='o',label=method)
        axes[0].set_title('Semantic mIoU');axes[1].set_title('Instance matched mIoU')
        for ax in axes:ax.set_xlabel('Projection radius (m)');ax.set_ylim(0,1);ax.grid(alpha=.2)
        axes[1].legend(fontsize=8);fig.suptitle(f'{dataset}: predeclared radius sensitivity (main=0.5m)')
        fig.savefig(OUT/f'{dataset}_radius_sensitivity.png',dpi=160);plt.close(fig)
    hashes={m['frozen_config']['sha256'] for m in manifests.values()}
    if len(hashes)!=1: raise ValueError('protocol mismatch')
    write(OUT/'scene_wise.json',table)
    write(OUT/'aggregate.json',details)
    write(OUT/'manifests.json',manifests)
    write(OUT/'instance_by_class.json',per_class_instances)
    audit=RAW/'audit/static_gt_instance_audit.json'
    write(OUT/'instance_annotation_audit.json',json.loads(audit.read_text()))
    write(OUT/'provenance.json',dict(runs={d:record(RAW/n/'manifest.json') for d,n in
        [('kitti360','kitti360-pilot-final'),('semantickitti','semantickitti-pilot')]},
        audit=record(audit),audit_code=record(RAW/'audit/audit_static_gt_instances.py'),report_script=record(__file__),
        uncertainty='one sequence/dataset, seed0; no valid scene bootstrap CI',
        superseded_trial=str(RAW/'kitti360-pilot'),failures=[]))
    lines=['# 统一静态最终地图协议：两数据集重评试验','',
        '这是两条完整建图轨迹各均匀抽取32个观测时刻的开发诊断，不是全序列/官方榜单结果。',
        '所有方法复用已有最终地图，未重跑前端或建图；五种方法同一查询包、5-NN和距离阈值。',
        '主结果0.5m；1m/2m是预先声明的敏感性分析，不按得分择优。',
        '语义主表为KITTI官方3D的15类/SemanticKITTI19类固定词表mIoU，另外提供common13。',
        'instance f-mIoU是自定义GT对象点数加权的一对一matched IoU，不是官方AP；RayFronts没有原生实例输出，记N/A。','',
        '| 数据集 | 方法 | 语义mIoU | 语义f-mIoU | 实例mIoU | 实例f-mIoU |',
        '|---|---|---:|---:|---:|---:|']
    for row in table:
        if row['vocabulary']=='native':
            lines.append('| '+row['dataset']+' | '+row['method']+' | '+' | '.join(fmt(row[k]) for k in
                ['semantic_miou','semantic_f_miou','instance_miou','instance_f_miou'])+' |')
    lines+=['','## 必须一起阅读的限制','',
        '- KITTI-360静态PLY与SemanticKITTI逐帧LiDAR密度不同；不跨数据集混算一个平均分。',
        '- KITTI扩大实例诊断用9个标注类别（当前0000实际6类）；官方3D榜单仅building/car。',
        '- SemanticKITTI实例GT保留完整packed label。不能只用高16位，也不能把thing高位0丢掉。',
        '- 静态按标注判定：SK先去moving原始类；不能凭高16位曾出现moving就全局删除同号静止对象。',
        '- 这是静态GT评价，不是给建图输入用GT去除动态；旧地图的动态残影仍可造成误报。',
        '- 实例匹配按观测、按距离带裁剪后重算，不代表远处整物体tracking准确率；重复观测计权。',
        '- 原生表面采样密度不同，五邻居覆盖尺度因方法而异；半径敏感性应与主表一起看。',
        '- 仅一次确定性重评；不虚构3 seeds标准差或独立场景95% CI。',
        '- OVI/FindAnything为已保存的项目室外适配结果，不冒充作者原始论文成绩。FindAnything此表为既有稀疏深度适配。','',
        '## 观察到的差异（不是最终优越性结论）','',
        '- U18相对U7：KITTI语义mIoU +.0127、实例mIoU +.0049；SK +.0067/+.0032。',
        '- SK实例f-mIoU由U7 .7366降至U18 .7291，说明均值提高不代表所有大物体都更好。',
        '- KITTI RayFronts语义mIoU在0.5m/2m为.1979/.3293，U18为.3445/.3478；',
        '  不应把0.5m下的大差距都归因于语义网络，更不能将协议变化写成算法改进。',
        '- SK 40–80m只有1个满足50点阈值的GT实例观测，实例零分不能当作统计稳定结论。',
        '- 旧SK自定义实例诊断的upper16编码不能直接和本表比较；官方逐类panoptic及语义指标需分别核查。','',
        '验证：项目+OVI测试1099 passed / 1 skipped（GPU replay opt-in）；GMMap CPU ctest 3/3。',
        '初次测试命令中两个测试文件名拼错，未执行任何测试；修正后相关35项与完整测试均通过。','',
        '## 文件','',
        '- `complete_metrics/README.md`：冻结后完整质量指标表及CSV；由 `scripts/export-outdoor-static-metrics.py` 单独验证导出。',
        '- `aggregate.json`：两个词表×3半径×5距离范围的完整结果、混淆矩阵和匹配指标。',
        '- `scene_wise.json`：0.5m主表；`manifests.json`与`provenance.json`：输入、配置和代码hash。',
        '- `instance_by_class.json`：主协议逐类实例matched mIoU/f-mIoU、GT对象及点数；无GT记null。',
        '- `instance_annotation_audit.json`：44个KITTI静态窗口和4071个SK标签文件审计。',
        '- `*_semantic_range.png`、`*_instance_range.png`：近/中/远距离；`*_class_iou.png`：逐类热图。',
        '- 原始GT查询、逐观测/逐类别JSON及投影预测：`/runs/outdoor-static-unified-v2-20260922/`。','',
        '详见 `docs/51_室外统一静态评价协议.md`。重现命令：','',
        '```bash','PYTHONPATH=src python scripts/report-outdoor-static-unified.py','```','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps(table,indent=2))


if __name__=='__main__':main()
