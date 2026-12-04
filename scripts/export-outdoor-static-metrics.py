#!/usr/bin/env python3
"""Validate protocol lock and export all existing metrics; no remapping/inference."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY
from gmmapro.evaluation.outdoor_static import aggregate_packets

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/latest/outdoor_static_unified_v2'
LOCK = ROOT / 'configs/benchmark/outdoor_static_unified_v2.lock.json'
METHODS = ['U18', 'U7', 'RayFronts', 'OVI-adapted', 'FindAnything-adapted']
SCOPES = ['all', '0-10m', '10-20m', '20-40m', '40-80m']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_lock(root, lock):
    for path, expected in lock['files'].items():
        if sha(Path(root) / path) != expected:
            raise ValueError('Frozen protocol/code changed: ' + path)


def verify_record(rec):
    if sha(rec['path']) != rec['sha256']:
        raise ValueError('Artifact hash mismatch: ' + rec['path'])


def mean_defined(values):
    valid = [float(v) for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def summarize_extra(frames):
    values = [f['instance'] for f in frames]
    if all(v is None for v in values):
        return {key: None for key in ('fragment_error_frame_mean', 'merge_error_frame_mean',
            'unlabeled_thing_frame_mean', 'unlabeled_defined_frames', 'fragmented_gt_observations',
            'merged_pred_observations')}
    if any(v is None for v in values):
        raise ValueError('Inconsistent native instance availability')
    return dict(
        fragment_error_frame_mean=mean_defined([v['fragment_merge']['fragmentation_error'] for v in values]),
        merge_error_frame_mean=mean_defined([v['fragment_merge']['merge_error'] for v in values]),
        unlabeled_thing_frame_mean=mean_defined([v['unlabeled_thing_fraction'] for v in values]),
        unlabeled_defined_frames=sum(v['unlabeled_thing_fraction'] is not None for v in values),
        fragmented_gt_observations=sum(v['fragment_merge']['fragmented_gt_instances'] for v in values),
        merged_pred_observations=sum(v['fragment_merge']['merged_pred_instances'] for v in values))


def class_instance(values):
    if all(v is None for v in values):
        return dict(instance_miou=None, instance_f_miou=None, gt_objects=None, predicted_objects=None)
    if any(v is None for v in values):
        raise ValueError('Missing per-class instance metric')
    n = sum(v['gt_objects'] for v in values)
    size = sum(v['gt_object_points'] for v in values)
    result = dict(instance_miou=sum(v['matched_iou_sum'] for v in values)/n if n else None,
        instance_f_miou=sum(v['size_weighted_iou_sum'] for v in values)/size if size else None,
        gt_objects=n, predicted_objects=sum(v['predicted_objects'] for v in values))
    for threshold in (25, 50, 75):
        for metric, source in [('precision', 'one_to_one_precision'), ('recall', 'one_to_one_recall'), ('f1', 'one_to_one_f1_')]:
            result[f'instance_{metric}{"_" if metric == "f1" else ""}{threshold}_frame_mean'] = mean_defined([
                v['precision_recall_f1'][source+str(threshold)] for v in values])
    return result


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: 'N/A' if row.get(k) is None else row[k] for k in fields})


def table(rows, columns):
    lines = ['| ' + ' | '.join(columns) + ' |', '|'+'|'.join(['---']*len(columns))+'|']
    for row in rows:
        cells = []
        for key in columns:
            value = row[key]
            cells.append('N/A' if value is None else f'{value:.4f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def main():
    lock = json.loads(LOCK.read_text())
    validate_lock(ROOT, lock)
    manifests = json.loads((REPORT/'manifests.json').read_text())
    published = json.loads((REPORT/'aggregate.json').read_text())
    rows, semantic_classes, instance_classes, frame_records = [], [], [], []
    for dataset, manifest in manifests.items():
        if manifest['status'] != 'complete' or manifest['failures'] or manifest['missing_frames']:
            raise ValueError('Incomplete evaluation: ' + dataset)
        verify_record(manifest['frozen_config'])
        verify_record(manifest['aggregate'])
        run = Path(manifest['aggregate']['path']).parent
        raw = json.loads((run/'aggregate.json').read_text())
        if raw != published[dataset]:
            raise ValueError('Published aggregate differs from validated raw source')
        if len(manifest['query_packets']) != 32:
            raise ValueError('Frozen query count changed')
        for query in manifest['query_packets']:
            verify_record(query)
        for method in METHODS:
            for vocab in ('native', 'common13'):
                taxonomy = manifest['native_taxonomy'] if vocab == 'native' else {str(k):v for k,v in COMMON_TAXONOMY.items()}
                things = manifest['native_thing_ids'] if vocab == 'native' else [9,10,11,12,13]
                for radius in (0.5, 1.0, 2.0):
                    paths = [run/'frame_metrics'/method/f'{frame:06d}-{vocab}-{radius}m.json' for frame in manifest['selected_frames']]
                    frames = [json.loads(p.read_text()) for p in paths]
                    frame_records.extend(dict(path=str(p),sha256=sha(p)) for p in paths)
                    key = f'{method}/{vocab}/{radius}m'
                    if aggregate_packets(frames, len(taxonomy)) != raw[key]:
                        raise ValueError('Per-frame/aggregate mismatch: ' + key)
                    for scope in SCOPES:
                        v = raw[key][scope]; s, i = v['semantic'], v['instance']
                        identity = dict(dataset=dataset,method=method,vocabulary=vocab,radius_m=radius,range=scope)
                        row = dict(identity, query_frames=len(frames), points=v['points'],
                            semantic_miou=s['miou_fixed_taxonomy'], semantic_f_miou=s['frequency_weighted_iou'],
                            semantic_macc_gt_present=s['mean_accuracy'], semantic_accuracy=s['accuracy'],
                            semantic_unknown_fraction=float(np.asarray(s['confusion'])[-1,:-1].sum()/max(v['points'],1)),
                            instance_miou=i['miou'] if i else None, instance_f_miou=i['f_miou'] if i else None,
                            gt_object_observations=i['gt_object_observations'] if i else None,
                            predicted_object_observations=i['predicted_object_observations'] if i else None,
                            frames_without_retained_gt=i['frames_with_no_gt'] if i else None)
                        for threshold in (25,50,75):
                            for metric,source in [('precision','one_to_one_precision'),('recall','one_to_one_recall'),('f1','one_to_one_f1_')]:
                                row[f'instance_{metric}{"_" if metric == "f1" else ""}{threshold}_frame_mean'] = i['frame_macro_precision_recall_f1'][source+str(threshold)] if i else None
                        row.update(summarize_extra([f[scope] for f in frames]))
                        row.update(instance_AP25=None,instance_AP50=None,instance_AP75=None,
                            semantic_instance_AP=None,scene_bootstrap_95_CI=None,seed_std=None)
                        rows.append(row)
                        for index,(class_id,name) in enumerate(taxonomy.items()):
                            semantic_classes.append(dict(identity,class_id=int(class_id),class_name=name,
                                iou=s['class_iou'][index],recall=s['class_recall'][index],gt_points=s['target_points'][index],
                                gt_frequency=s['target_points'][index]/max(v['points'],1)))
                        for class_id in things:
                            values=[f[scope].get('instance_by_class',{}).get(str(class_id)) for f in frames]
                            instance_classes.append(dict(identity,class_id=class_id,
                                class_name=taxonomy.get(str(class_id), {25:'rider',28:'bus',31:'train'}.get(class_id,'not-in-semantic-eval')),
                                **class_instance(values)))
    if len(rows)!=300: raise ValueError('Missing condition/range rows')
    output = REPORT/'complete_metrics'
    output.mkdir(exist_ok=True)
    csv_write(output/'all_metrics.csv',rows)
    csv_write(output/'semantic_per_class.csv',semantic_classes)
    csv_write(output/'instance_per_class.csv',instance_classes)
    (output/'all_metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    (output/'validation.json').write_text(json.dumps(dict(status='complete',protocol_lock_sha256=sha(LOCK),
        exported_rows=len(rows),semantic_class_rows=len(semantic_classes),instance_class_rows=len(instance_classes),
        verified_query_packets=64,verified_frame_metric_files=len(frame_records),
        frame_metric_files=frame_records, report_script_sha256=sha(__file__),failures=[]),indent=2)+'\n')
    lines=['# 冻结协议：完整指标清单','',
        '协议：outdoor-static-final-map-v2；固定配置SHA256 `46fb0badfda906c11f32f9c2ea93faec10cdb7fe1602d8f59a1685eb32344972`。',
        '范围：两个数据集各一条轨迹、各32个固定查询时刻、5个已评估方案。不是全序列评价。',
        '这是纯汇总：不改算法、GT支持、阈值、类别、匹配或已发布分数，不运行模型/GPU。',
        '主表5-NN/0.5m；1m/2m、common13均为预先登记的补充条件，不替换主表。',
        '完整CSV包含300个条件/距离行、逐类语义与实例指标。数值0–1，N/A不表示0。','',
        '## 指标口径','',
        '- semantic mIoU：固定词表平均；f-mIoU：GT类别点数频率加权；mAcc：GT出现类平均召回；accuracy：点准确率。',
        '- instance mIoU/f-mIoU：一对一最大IoU匹配后GT对象等权/点数加权，漏检0；无GT为N/A。',
        '- P/R/F1：各阈值最大基数匹配，32个观测的算术平均，保留无GT帧的既有零值；不是AP。',
        '- fragment/merge：原逐帧错误率平均，不是发生碎片/合并的对象比例；诊断包含小于50点的对象。',
        '- thing未标注率：存在GT thing点的观测等权平均；另报有定义的帧数；不是按点池化。',
        '- 显著碎片计数沿用原代码：重叠达到max(10点, 该对象1%)；这些计数不是AP的50点入选门槛。',
        '- AP25/50/75、semantic-instance AP、tracking/ID-switch未在此协议计算，明确N/A；不能搬入旧协议数字。',
        '- 本轮没有重跑建图，端到端FPS、存储、RSS/VRAM不属于这张质量汇总，不将评价耗时冒充建图性能。',
        '- 仅seed0且每数据集一条轨迹；不伪造随机seed std或独立场景bootstrap CI。',
        '- RayFronts无原生实例输出；OVI/FindAnything是项目适配，FindAnything为已有稀疏深度版本，非论文上限。','']
    for dataset in manifests:
        lines+=['## '+dataset,'']
        main_rows=[r for r in rows if r['dataset']==dataset and r['vocabulary']=='native' and r['radius_m']==.5 and r['range']=='all']
        for title,cols in [('语义',['method','semantic_miou','semantic_f_miou','semantic_macc_gt_present','semantic_accuracy','semantic_unknown_fraction']),
            ('实例',['method','instance_miou','instance_f_miou','instance_f1_25_frame_mean','instance_f1_50_frame_mean','instance_f1_75_frame_mean']),
            ('实例P/R@50和错误诊断',['method','instance_precision50_frame_mean','instance_recall50_frame_mean','fragment_error_frame_mean','merge_error_frame_mean','unlabeled_thing_frame_mean'])]:
            lines+=['### '+title,'']+table(main_rows,cols)+['']
        for method in METHODS:
            selected=[r for r in rows if r['dataset']==dataset and r['vocabulary']=='native' and r['radius_m']==.5 and r['method']==method and r['range']!='all']
            lines+=['### '+method+'：距离分段','']+table(selected,['range','points','semantic_miou','semantic_f_miou','instance_miou','instance_f_miou','instance_f1_50_frame_mean','gt_object_observations'])+['']
    lines+=['## 未在本协议评价的方案/条件','',
        'NACLIP-3D、Trident3D、FindAnything-StereoSmall、其他历史版本：尚无本协议结果，不能混入其旧协议分数。',
        '全输入帧逐观测重评（KITTI955/SK4071）、其他序列与seeds1/2尚未完成；本清单不声称覆盖这些范围。','',
        '## 复现','', '```bash','PYTHONPATH=src python scripts/export-outdoor-static-metrics.py','```','']
    (output/'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='complete',metrics=len(rows),semantic_classes=len(semantic_classes),instance_classes=len(instance_classes))))


if __name__ == '__main__':
    main()
