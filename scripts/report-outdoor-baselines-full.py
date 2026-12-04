#!/usr/bin/env python3
"""Validated partial/full tables. Never average away failed or missing sequences."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from gmmapro.evaluation.outdoor_full import digest,write_json,taxonomy
from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY

def read(p):return json.loads(Path(p).read_text())
def csvwrite(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def average(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None
def stats(values):
    x=np.asarray(values,float)
    if not len(x):return dict(mean=None,std=None,scene_bootstrap_95_ci=None,n=0)
    ci=None
    if len(x)>1:
        samples=np.random.default_rng(0).choice(x,(10000,len(x)),replace=True).mean(1)
        ci=np.quantile(samples,[.025,.975]).tolist()
    return dict(mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else None,scene_bootstrap_95_ci=ci,n=len(x))

def resources(job,parent):
    """Report actual native serialization, never substitute exported NPZ size."""
    manifest_path=Path(parent['result']['manifest']);native=read(manifest_path)
    runtime=Path(parent['result']['source_runtime']);reused=False
    if native.get('mapping_reused'):
        reused=True;original=read(native['reused_manifest']['path'])
        if original.get('mapping_reused'):
            # Keep original provenance and do not call query latency mapping FPS.
            old=original.get('reused_manifest')
            original=read(old['path']) if old else original
        performance=original
        timingpath=Path(original.get('code',{}).get('path','/nonexistent')).parent/'nonexistent'
        original_dir=Path(native['reused_manifest']['path']).parent
        if (original_dir/'timing.json').exists():timingpath=original_dir/'timing.json'
    else:performance=native;timingpath=runtime/'timing.json'
    if job['method']=='OVI':
        performance=read(runtime/'performance.json');reused=job['seed']==0 and str(runtime).startswith('/runs/outdoor-fullscene-baselines-20260914')
    serial=performance.get('serialization',{})
    map_path=runtime/'map.pt'
    if not map_path.is_file() and native.get('reused_map'):map_path=Path(native['reused_map']['path'])
    timing=read(timingpath) if timingpath.is_file() else []
    latency=[v['latency_s'] for v in timing if 'latency_s' in v]
    frames=len(job['selected_frames']);total=sum(latency)
    row=dict(dataset=job['dataset'],sequence=job['sequence'],method=job['method'],seed=job['seed'],
        native_map_bytes=serial.get('native_map_serialized',map_path.stat().st_size if map_path.is_file() else None),
        object_table_bytes=serial.get('object_table_serialized'),total_serialized_bytes=serial.get('total_serialized',map_path.stat().st_size if map_path.is_file() else None),
        native_export_bytes=Path(parent['result']['surface']).stat().st_size,
        peak_rss_bytes=performance.get('peak_rss_bytes'),peak_vram_bytes=performance.get('peak_vram_bytes'),
        latency_mean_s=float(np.mean(latency)) if latency else performance.get('elapsed_s',0)/frames if performance.get('elapsed_s') else None,
        latency_p50_s=float(np.quantile(latency,.5)) if latency else performance.get('latency_p50_s'),
        latency_p95_s=float(np.quantile(latency,.95)) if latency else performance.get('latency_p95_s'),
        timed_mapping_fps=len(latency)/total if total else performance.get('end_to_end_fps'),
        mapping_reused=reused,vlm_queries=performance.get('vlm_queries'),source_manifest=str(manifest_path),
        resource_note='OVI mapping FPS uses cached CropFormer: not total frontend-inclusive FPS. Re-query wall time is never mapping FPS.')
    for key,val in performance.get('map_statistics',{}).items():
        if isinstance(val,(int,float)):row['map_'+key]=val
    return row

def build(root):
    plan=read(root/'plan.json');tasks=[read(root/'tasks'/f'{n}.json') for n in plan['tasks']]
    signature=[(t['id'],t['status'],t.get('finished')) for t in tasks]+[('report_code',digest(__file__),None)]
    report=root/'report';report.mkdir(exist_ok=True)
    stamp=report/'status_signature.json'
    if stamp.exists() and read(stamp)==[list(s) for s in signature]:return
    counts=dict(Counter(t['status'] for t in tasks));rows=[];classes=[];all_results={};errors=[];resource_rows=[]
    byid={t['id']:t for t in tasks}
    for task in tasks:
        if task['kind']!='evaluation' or task['status']!='complete':continue
        job=read(task['job']);out=Path(task['result']['output']);m=read(out/'manifest.json')
        try:
            if m['status']!='complete' or m['evaluated_frames']!=len(job['query_frames']):raise ValueError('incomplete frame coverage')
            for name in ['aggregate','ap']:
                if digest(m[name]['path'])!=m[name]['sha256']:raise ValueError('changed aggregate')
            aggregate=read(out/'aggregate.json');ap=read(out/'ap_aggregate.json')
            availability=read(out/'ap_availability.json') if (out/'ap_availability.json').exists() else {}
        except Exception as e:errors.append(dict(task=task['id'],error=repr(e)));continue
        all_results[task['depends']]=dict(quality=aggregate,ap=ap,manifest=m)
        parent=byid[task['depends']];resource_rows.append(dict(resources(job,parent),common_export_bytes=(out/'surface_common_grid.npz').stat().st_size))
        for condition,scopes in aggregate.items():
            variant,vocab,radius=condition.split('-')
            tax=taxonomy(job['dataset'])[0] if vocab=='native' else COMMON_TAXONOMY
            for scope,q in scopes.items():
                sem=q['semantic'];ins=q['instance'];a=ap[condition][scope]
                unavailable_semantic_ap=any(v['gt_count']>0 and v['unavailable_observations']>0
                    for group,ths in availability.get(condition,{}).get(scope,{}).items() if group!='agnostic' for v in ths.values())
                row=dict(dataset=job['dataset'],sequence=job['sequence'],split=job['split'],method=job['method'],seed=job['seed'],
                    instance_condition=variant,vocabulary=vocab,radius_m=float(radius[:-1]),distance=scope,
                    semantic_instance_ap_unavailable=unavailable_semantic_ap,
                    query_frames=len(job['query_frames']),points=q['points'],
                    semantic_miou=sem['miou_fixed_taxonomy'],semantic_f_miou=sem['frequency_weighted_iou'],semantic_mAcc=sem['mean_accuracy'],semantic_accuracy=sem['accuracy'],
                    semantic_unlabeled_fraction=sum(sem['confusion'][-1][:-1])/q['points'] if q['points'] else None,
                    **{k:v for k,v in q['panoptic'].items() if k!='classes'},
                    instance_miou=ins['miou'],instance_f_miou=ins['f_miou'],gt_object_observations=ins['gt_object_observations'],predicted_object_observations=ins['predicted_object_observations'],
                    **ins['frame_macro_precision_recall_f1'],**q['diagnostics'])
                for th in [.25,.5,.75]:
                    key=str(th);suffix=str(int(th*100))
                    row['instance_AP'+suffix]=a['agnostic'][key]
                    row['semantic_instance_AP'+suffix]=None if unavailable_semantic_ap else average([v[key] for k,v in a.items() if k!='agnostic'])
                row['instance_APall']=average([v for k,v in a['agnostic'].items() if float(k)>=.5])
                row['semantic_instance_APall']=None if unavailable_semantic_ap else average([v for k,cl in a.items() if k!='agnostic' for th,v in cl.items() if float(th)>=.5])
                rows.append(row)
                for i,(label,name) in enumerate(tax.items()):
                    classes.append(dict(dataset=job['dataset'],sequence=job['sequence'],method=job['method'],seed=job['seed'],condition=condition,distance=scope,class_id=label,class_name=name,
                        semantic_iou=sem['class_iou'][i],semantic_recall=sem['class_recall'][i],gt_points=sem['target_points'][i],
                        **q['instance_by_class'].get(str(label),{}),**{'AP'+str(int(float(t)*100)):v for t,v in a.get(str(label),{}).items()}))
    csvwrite(report/'metrics_scene_seed_range.csv',rows);csvwrite(report/'metrics_per_class.csv',classes);csvwrite(report/'resources.csv',resource_rows)
    write_json(report/'scene_wise.json',all_results)
    # Hierarchical macro: average seeds within sequence, then equally average
    # sequences. Only publish a macro when every registered scene/seed exists.
    groups=defaultdict(list)
    for row in rows:
        group=(row['dataset'],row['method'],row['instance_condition'],row['vocabulary'],row['radius_m'],row['distance'])
        groups[group].append(row)
    metrics=['semantic_miou','semantic_f_miou','semantic_mAcc','semantic_accuracy','instance_miou','instance_f_miou','instance_AP25','instance_AP50','instance_AP75','semantic_instance_AP25','semantic_instance_AP50','semantic_instance_APall','pq','sq','rq','pq_things','pq_stuff']
    macros=[]
    for group,values in sorted(groups.items()):
        expected=[s['sequence'] for s in plan['scenes'] if s['dataset']==group[0]]
        covered={(v['sequence'],v['seed']) for v in values};required={(s,seed) for s in expected for seed in [0,1,2]}
        item=dict(zip(['dataset','method','instance_condition','vocabulary','radius_m','distance'],group),complete=covered==required,
            completed_scene_seeds=len(covered),expected_scene_seeds=len(required),missing=sorted(required-covered),metrics={})
        if item['complete']:
            for metric in metrics:
                if 'AP' in metric and any(v[metric] is None and (v['semantic_instance_ap_unavailable'] or v['gt_object_observations']>0) for v in values):
                    item['metrics'][metric]=dict(stats([]),reason='undefined AP with GT present; do not omit scene/seed/class');continue
                per_scene=[average([v[metric] for v in values if v['sequence']==s]) for s in expected]
                item['metrics'][metric]=stats([v for v in per_scene if v is not None])
        macros.append(item)
    write_json(report/'aggregate.json',macros)
    failures=[dict(id=t['id'],status=t['status'],error=t.get('error')) for t in tasks if t['status'] in ['failed','blocked']]
    write_json(report/'coverage.json',dict(counts=counts,total_evaluations=300,validated_evaluations=len(all_results),failures=failures,validation_errors=errors,
        exclusions={s['key']:s['excluded_queries'] for s in plan['scenes']}))
    text=['# 室外五基线全序列统一评测（自动生成）','',f'已验证完整 scene×method×seed：{len(all_results)}/300；任务状态：`{counts}`。',
          '', 'KITTI-360 9条公开序列沿用登记的每11帧输入网格；SemanticKITTI00–10逐帧，08是官方验证，其余是训练集诊断。不是官方隐藏测试榜单。',
          '', '所有方法0.5m发布网格、5-NN、主半径0.5m；1/2m仅敏感性。原生词表与共同13类分表，静态最终地图 retrospective，非因果在线分数。',
          '', 'OVI原生实例与所有五方法+CC26适配实例分表；后者为GT无关同语义连通域，不代表原论文原生实例能力。AP使用真实语义置信度排序，不把F1冒充AP；APall=.50:.05:.95，semantic-instance按有GT类别平均。',
          '', '语义f-mIoU=frequency weighted IoU；实例f-mIoU为自定义GT物体大小加权匹配IoU。ID switches无法从最终地图计算，N/A；未保存的原生内存分项不伪造。',
          '', '非有限组件置信度使相关AP标N/A，不填0、不剔除困难类别或场景来抬高mAP；其他不依赖置信度的指标仍计算，原始预测标签保留。',
          '', '主质量表：metrics_scene_seed_range.csv；逐类：metrics_per_class.csv；资源：resources.csv；完整逐帧与预测见各evaluation目录。',
          '', 'aggregate.json仅在完整场景/三个seed齐全时发布宏均值、std和场景bootstrap95%CI。任何失败和缺失保留coverage.json。训练/验证身份逐行列出，不能把全公开集合宏均值当泛化成绩。',
          '', '## 已完成主半径原生词表（逐场景，不挑最好seed）','', '| Dataset | Seq | Method | Seed | Identity | sem mIoU | sem f-mIoU | inst mIoU | AP25 | AP50 | AP75 |','|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        if r['vocabulary']=='native' and r['radius_m']==.5 and r['distance']=='all':
            vals=[r[k] for k in ['dataset','sequence','method','seed','instance_condition','semantic_miou','semantic_f_miou','instance_miou','instance_AP25','instance_AP50','instance_AP75']]
            text.append('| '+' | '.join('N/A' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v) for v in vals)+' |')
    (report/'README.md').write_text('\n'.join(text)+'\n')
    if rows:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        main=[r for r in rows if r['instance_condition']=='cc26' and r['vocabulary']=='native' and r['radius_m']==.5 and r['distance']=='all' and r['seed']==0]
        if main:
            fig,axes=plt.subplots(2,1,figsize=(max(10,len(main)*.3),8))
            labels=[f"{r['dataset']} {r['sequence']}\n{r['method']}" for r in main]
            for ax,key in zip(axes,['semantic_miou','instance_AP50']):
                ax.bar(np.arange(len(main)),[r[key] if r[key] is not None else np.nan for r in main]);ax.set_ylabel(key);ax.set_ylim(0,1)
                ax.set_xticks(np.arange(len(main)));ax.set_xticklabels(labels,rotation=75,ha='right',fontsize=7)
            fig.suptitle('Completed full-observation seed 0 cells (partial coverage, not macro)');fig.tight_layout();fig.savefig(report/'completed_cells.png',dpi=150);plt.close(fig)
    write_json(stamp,[list(s) for s in signature])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);build(p.parse_args().root)
