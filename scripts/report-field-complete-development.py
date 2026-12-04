#!/usr/bin/env python3
"""Publish complete two-sequence controls, with strict semantic AP availability."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    script = Path(__file__).with_name('audit-field-semantic-ap-availability.py')
    spec = importlib.util.spec_from_file_location('strict_ap', script)
    strict = importlib.util.module_from_spec(spec); spec.loader.exec_module(strict)
    sys.path.insert(0, '/data/external/kitti360Scripts')
    source_manifest = strict.read(args.input/'manifest.json')
    sources = {}; scores = {}
    for item in source_manifest['sources']:
        key = item['scene'], item['method']
        if key in scores: raise ValueError('duplicate source method/scene')
        manifest = Path(item['path'])/'manifest.json'
        ap, available, provenance = strict.verified_score(dict(
            manifest=str(manifest), sha256=item['manifest_sha256']))
        m = strict.read(manifest)
        strict.checked_manifest_record(m, 'aggregate', manifest.parent/'aggregate.json')
        scores[key] = ap, available
        sources[str(manifest)] = provenance
    rows = strict.read(args.input/'scene_wise.json'); corrections = []; seen = set()
    for row in rows:
        key = row['scene'], row['method'], row['identity'], row['range'], row['seed']
        if key in seen or row['seed'] != 0: raise ValueError('duplicate or nonzero seed row')
        seen.add(key)
        values, detail = strict.strict_metrics(*scores[(row['scene'],row['method'])],
            row['identity']+'-native-0.5m', row['range'], row['scene'].rsplit('-',1)[0], 'native')
        for metric, value in values.items():
            old = row['metrics'][metric]
            same = old is None and value is None or (strict.finite(old) and strict.finite(value) and abs(old-value)<1e-15)
            if not same:
                corrections.append(dict(key=list(key),metric=metric,before=old,after=value,availability=detail[metric]))
                row['metrics'][metric] = value
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'scene_wise.json', rows)
    atomic_json(args.output/'semantic_ap_corrections.json', corrections)
    for name in ('per_class.json','kitti360-0000-class-iou.png','semantickitti-0008-class-iou.png'):
        shutil.copyfile(args.input/name,args.output/name)
    metrics = ('semantic_miou','semantic_fmiou','instance_miou','instance_fmiou','ap25','ap50','ap75',
        'semantic_instance_ap25','semantic_instance_ap50','semantic_instance_apall','fragment','merge','unlabeled')
    lines = ['# 完整开发序列与独立改进对照','',
        'KITTI-360 0000：955 个选定帧；SemanticKITTI 08：4071 个选定帧。仅两个已暴露开发序列、seed 0；不是全部序列最终结果。',
        '冻结 v4 静态/已观察/80 m、0.5 m 发布网格、5-NN/0.5 m 查询。native 和统一 CC26 适配分别列出。', '',
        '## 结论','',
        '- R 是通过冻结非劣门控的候选，不是优于 B18 的证据；其语义结果与 B18 一致。',
        '- F/D 增加的表面分区降低 AP50，不能称为改进；LocalOnly 消除该额外分区但未取得实质性收益。',
        '- O/S 的纯对象语义与稀疏表面读出失败。ParentPrior、Provisional、Posterior 均未恢复原混合语义精度，因此没有晋升。',
        '- 可微责任加权和对象后验混合已实现，但可微不保证观测、身份或对象语言特征正确。',
        '- R 在 SemanticKITTI 的 semantic mIoU 仍低于 RayFronts，AP50 低于 Trident-3D 的 CC26 适配。不能宣称全面超越。',
        '- ConceptFusion 存在不可用 AP；GT 存在类别的缺失不会被跳过来抬高宏平均。', '',
        '## 全距离带主要指标','', '|场景|方法|实例来源|'+'|'.join(metrics)+'|',
        '|---|---|---|'+'|'.join(['---:']*len(metrics))+'|']
    for row in rows:
        if row['range']!='all': continue
        values = ['N/A' if not strict.finite(row['metrics'][k]) else f"{row['metrics'][k]:.4f}" for k in metrics]
        lines.append('|'+ '|'.join([row['scene'],row['method'],row['identity']]+values)+'|')
    lines += ['', '逐类别 IoU/主要混淆见 per_class.json；逐距离带、mAcc/OA/PQ/SQ/RQ 等完整数值见 scene_wise.json。',
        '原始 manifest、hash 与缺失值修正记录保留；不自动改动科学参数或冻结主队列。']
    (args.output/'README.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = ['B18','R','F','LocalOnly','O','S','ParentPrior','Provisional','Posterior']
    fig, axes = plt.subplots(2,2,figsize=(15,8))
    for col,scene in enumerate(('kitti360-0000','semantickitti-0008')):
        for i,metric in enumerate(('semantic_miou','ap50')):
            values = [next(r['metrics'][metric] for r in rows if r['scene']==scene and r['method']==method
                and r['identity']=='native' and r['range']=='all') for method in methods]
            ax=axes[i,col];ax.bar(methods,values);ax.tick_params(axis='x',rotation=45)
            ax.axhline(values[0],color='red',linestyle='--',label='B18');ax.set_title(scene+' / '+metric);ax.legend()
    fig.tight_layout();fig.savefig(args.output/'control_metrics.png',dpi=160);plt.close(fig)
    atomic_json(args.output/'manifest.json',dict(status='validated_development_only', sources=sources,
        original_manifest=dict(path=str(args.input/'manifest.json'),sha256=digest(args.input/'manifest.json')),
        code={str(p):digest(p) for p in (Path(__file__),script)},
        inputs={str(p):digest(p) for p in args.input.iterdir() if p.is_file()},
        outputs={p.name:digest(p) for p in args.output.iterdir() if p.is_file()},
        correction_count=len(corrections), full_cohort=False, test_aggregate_tuning=False))


if __name__=='__main__':main()
