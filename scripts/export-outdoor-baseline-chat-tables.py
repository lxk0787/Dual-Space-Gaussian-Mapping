#!/usr/bin/env python3
"""Reproducible full primary-radius tables for the user-facing handoff."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

METHODS=['OVI','RayFronts','NACLIP-3D','Trident-3D','ConceptFusion']
def number(v):return None if v in [None,'','N/A'] else float(v)
def fmt(v):return 'N/A' if v is None else f'{v:.4f}'
def macro(rows,key):
    seq=defaultdict(list)
    for r in rows:seq[r['sequence']].append(number(r.get(key)))
    means=[float(np.mean(v)) for v in seq.values() if all(x is not None for x in v)]
    return float(np.mean(means)) if means else None
def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(row)+' |' for row in rows]

def main(root):
    cov=json.loads((root/'report/coverage.json').read_text())
    if cov['validated_evaluations']!=300 or cov['failures'] or cov['validation_errors']:raise ValueError('not complete')
    with (root/'report/metrics_scene_seed_range.csv').open() as f:raw=list(csv.DictReader(f))
    rows=[r for r in raw if r['vocabulary']=='native' and r['radius_m']=='0.5']
    aggregate=json.loads((root/'report/aggregate.json').read_text())
    lookup={(r['dataset'],r['method'],r['instance_condition'],r['distance']):r for r in aggregate if r['vocabulary']=='native' and r['radius_m']==.5}
    lines=['# 完整主半径指标','', '数值0–1；KITTI-3609序列、SemanticKITTI11序列；每序列三seed平均后按场景等权。缺GT实例的场景不伪造0。AP缺分数不剔除场景/类别求平均。','']
    for dataset in ['kitti360','semantickitti']:
        lines+=['## '+dataset,'']
        conditions=[('OVI','native'),('OVI','cc26')]+[(m,'cc26') for m in METHODS[1:]]
        for title,fields in [
            ('语义',['semantic_miou','semantic_f_miou','semantic_mAcc','semantic_accuracy']),
            ('实例',['instance_miou','instance_f_miou','instance_AP25','instance_AP50','instance_AP75','instance_APall']),
            ('语义实例/全景',['semantic_instance_AP25','semantic_instance_AP50','semantic_instance_AP75','semantic_instance_APall','pq','sq','rq']),
            ('诊断',['fragment_error_frame_mean','merge_error_frame_mean','unlabeled_thing_frame_mean','semantic_unlabeled_fraction']),
            ('实例P/R/F1',['one_to_one_precision25','one_to_one_recall25','one_to_one_f1_25','one_to_one_precision50','one_to_one_recall50','one_to_one_f1_50','one_to_one_precision75','one_to_one_recall75','one_to_one_f1_75'])]:
            output=[]
            for method,identity in conditions:
                if title=='语义' and identity=='native':continue
                rs=[r for r in rows if (r['dataset'],r['method'],r['instance_condition'],r['distance'])==(dataset,method,identity,'all')]
                stats=lookup[(dataset,method,identity,'all')]['metrics'];vals=[]
                for key in fields:
                    if key in stats:value=stats[key]['mean']
                    elif 'AP' in key and any(number(r[key]) is None and int(r['gt_object_observations'])>0 for r in rs):value=None
                    else:value=macro(rs,key)
                    vals.append(fmt(value))
                output.append([method+(' (native)' if identity=='native' else ' +CC26')]+vals)
            lines+=['### '+title,'']+table(['method']+fields,output)+['']
        for key in ['semantic_miou','semantic_f_miou','instance_miou','instance_f_miou']:
            output=[]
            for method,identity in conditions:
                if key.startswith('semantic') and identity=='native':continue
                output.append([method+(' (native)' if identity=='native' else ' +CC26')]+[fmt(lookup[(dataset,method,identity,scope)]['metrics'][key]['mean']) for scope in ['0-10m','10-20m','20-40m','40-80m']])
            lines+=['### 距离 '+key,'']+table(['method','0–10m','10–20m','20–40m','40–80m'],output)+['']
        output=[]
        for seq in sorted({int(r['sequence']) for r in rows if r['dataset']==dataset}):
            row=[str(seq)]
            for method in METHODS:
                identity='native' if method=='OVI' else 'cc26'
                rs=[r for r in rows if r['dataset']==dataset and int(r['sequence'])==seq and r['method']==method and r['instance_condition']==identity and r['distance']=='all']
                values=[]
                for key in ['semantic_miou','instance_miou','instance_AP50']:
                    v=[number(r[key]) for r in rs];values.append(fmt(float(np.mean(v)) if all(x is not None for x in v) else None))
                row.append(' / '.join(values))
            output.append(row)
        lines+=['### 逐场景：semantic mIoU / instance mIoU / AP50（OVI原生，其他+CC26）','']+table(['sequence']+METHODS,output)+['']
        output=[]
        for method,identity in conditions:
            stats=lookup[(dataset,method,identity,'all')]['metrics'];row=[method+' '+identity]
            for key in ['semantic_miou','instance_miou','instance_AP50']:
                s=stats[key];ci=s['scene_bootstrap_95_ci'];row.append(fmt(s['mean'])+' ± '+fmt(s['std'])+(' ['+', '.join(fmt(v) for v in ci)+']' if ci else ' [N/A]'))
            output.append(row)
        lines+=['### 场景均值±std [scene-bootstrap95%CI]','']+table(['method','semantic mIoU','instance mIoU','AP50'],output)+['']
    with (root/'report/resources.csv').open() as f:resources=list(csv.DictReader(f))
    output=[]
    for dataset in ['kitti360','semantickitti']:
        for method in METHODS:
            rs=[r for r in resources if r['dataset']==dataset and r['method']==method];row=[dataset,method]
            for key,scale in [('total_serialized_bytes',2**30),('peak_rss_bytes',2**30),('peak_vram_bytes',2**30),('timed_mapping_fps',1),('latency_p50_s',1),('latency_p95_s',1)]:
                value=macro(rs,key);valid=sum(number(r.get(key)) is not None for r in rs)
                row.append(fmt(value/scale if value is not None else None)+f' ({valid}/{len(rs)})')
            output.append(row)
    lines+=['## 资源','', '场景等权均值；括号为有效seed单元数/总数。FPS为各管线已记录计时，不是严格同口径端到端FPS；OVI前端CropFormer缓存。RSS/VRAM不包括未记录阶段，缺项不伪造。','']+table(['dataset','method','serialized GiB','RSS GiB','VRAM GiB','timed FPS','P50 s','P95 s'],output)
    (root/'report/chat_tables.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/outdoor-baselines-full-v4-20260922'));main(p.parse_args().root)
