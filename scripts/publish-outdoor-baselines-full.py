#!/usr/bin/env python3
"""Publish only fully validated 300-cell results; optional low-cost wait mode."""
import argparse
import csv
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from gmmapro.evaluation.outdoor_full import ROOT,digest,write_json

METHODS=['OVI','RayFronts','NACLIP-3D','Trident-3D','ConceptFusion']
def read(p):return json.loads(Path(p).read_text())
def val(s):return None if s in ['',None,'N/A'] else float(s)
def mean(x):return float(np.mean(x)) if x else None
def fmt(v):return 'N/A' if v is None else f'{v:.4f}'

def publish(root,out):
    spec=importlib.util.spec_from_file_location('report',ROOT/'scripts/report-outdoor-baselines-full.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.build(root)
    report=root/'report';coverage=read(report/'coverage.json')
    if coverage['validated_evaluations']!=300 or coverage['validation_errors'] or coverage['failures']:raise ValueError('full results not ready; refuse partial final table')
    if out.exists() and (out/'manifest.json').exists():raise FileExistsError('version final publication rather than overwriting it')
    out.mkdir(parents=True,exist_ok=True)
    with (report/'metrics_scene_seed_range.csv').open() as f:rows=list(csv.DictReader(f))
    aggregate=read(report/'aggregate.json');write_json(out/'aggregate.json',aggregate);write_json(out/'coverage.json',coverage)
    # The machine-readable CSV is compact; huge raw predictions and class CSV
    # remain in /runs and are hashed in the publication manifest.
    import shutil
    for name in ['metrics_scene_seed_range.csv','resources.csv']:shutil.copyfile(report/name,out/name)
    selected=[r for r in rows if r['vocabulary']=='native' and r['radius_m']=='0.5' and r['distance']=='all']
    fields=['semantic_miou','semantic_f_miou','semantic_mAcc','instance_miou','instance_f_miou','instance_AP25','instance_AP50','instance_AP75','semantic_instance_AP50','pq']
    scene_rows=[]
    groups=defaultdict(list)
    for r in selected:groups[(r['dataset'],int(r['sequence']),r['method'],r['instance_condition'])].append(r)
    for (dataset,seq,method,identity),rs in sorted(groups.items()):
        if len(rs)!=3 or {r['seed'] for r in rs}!={'0','1','2'}:raise ValueError('incomplete seed triplet')
        row=dict(dataset=dataset,sequence=seq,method=method,identity=identity,split=rs[0]['split'],metrics={})
        for key in fields:
            values=[val(r[key]) for r in rs]
            row['metrics'][key]=dict(mean=mean(values) if all(v is not None for v in values) else None,
                seed_std=float(np.std(values,ddof=1)) if all(v is not None for v in values) else None,seed_values=values)
        scene_rows.append(row)
    write_json(out/'scene_summary.json',scene_rows)
    audit=[]
    for path in sorted((root/'tasks').glob('*ConceptFusion*.json')):
        t=read(path)
        if t['kind']!='mapping':continue
        with np.load(t['result']['surface']) as z:
            bad=~np.isfinite(z['confidence']);labels=z['labels'];k,n=np.unique(labels[bad],return_counts=True)
            audit.append(dict(task=t['id'],points=len(bad),nonfinite_confidence_points=int(bad.sum()),fraction=float(bad.mean()),
                affected_labels={str(a):int(b) for a,b in zip(k,n)},surface=t['result']['surface']))
    write_json(out/'conceptfusion_numerical_audit.json',audit)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=[]
    for dataset in ['kitti360','semantickitti']:
        seqs=sorted({r['sequence'] for r in scene_rows if r['dataset']==dataset})
        lookup={(r['sequence'],r['method']):r for r in scene_rows if r['dataset']==dataset and r['identity']=='cc26'}
        for keys,name in [(['semantic_miou','semantic_f_miou','semantic_mAcc'],'semantic'),(['instance_miou','instance_f_miou','instance_AP50'],'instance_cc26')]:
            fig,axes=plt.subplots(1,3,figsize=(16,max(5,len(seqs)*.48)))
            for ax,key in zip(axes,keys):
                a=np.array([[lookup[(s,method)]['metrics'][key]['mean'] if lookup[(s,method)]['metrics'][key]['mean'] is not None else np.nan for method in METHODS] for s in seqs])
                im=ax.imshow(a,vmin=0,vmax=1,cmap='viridis');ax.set_title(key)
                ax.set_xticks(range(5));ax.set_xticklabels(METHODS,rotation=40,ha='right');ax.set_yticks(range(len(seqs)));ax.set_yticklabels([f'{s:04d}' for s in seqs])
                for i in range(len(seqs)):
                    for j in range(5):ax.text(j,i,'N/A' if np.isnan(a[i,j]) else f'{a[i,j]:.3f}',ha='center',va='center',color='white' if np.isnan(a[i,j]) or a[i,j]<.55 else 'black',fontsize=8)
            fig.suptitle(dataset+' | full registered observations | three-seed mean | static adapted protocol');fig.tight_layout()
            filename=f'{dataset}_{name}.png';fig.savefig(out/filename,dpi=170);plt.close(fig);figures.append(filename)
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,key in zip(axes,['semantic_miou','instance_miou']):
            for method in METHODS:
                vals=[]
                for distance in ['0-10m','10-20m','20-40m','40-80m']:
                    a=[g for g in aggregate if g['dataset']==dataset and g['method']==method and g['instance_condition']=='cc26' and g['vocabulary']=='native' and g['radius_m']==.5 and g['distance']==distance]
                    vals.append(a[0]['metrics'][key]['mean'] if a else np.nan)
                ax.plot(range(4),vals,marker='o',label=method)
            ax.set_xticks(range(4));ax.set_xticklabels(['0–10','10–20','20–40','40–80']);ax.set_xlabel('LiDAR range (m)');ax.set_title(key);ax.set_ylim(0,1);ax.legend(fontsize=8)
        fig.suptitle(dataset+' | scene macro, three seeds, +CC26 instances');fig.tight_layout();filename=f'{dataset}_range.png';fig.savefig(out/filename,dpi=170);plt.close(fig);figures.append(filename)
        byclass=defaultdict(list);names={}
        with (report/'metrics_per_class.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['dataset']==dataset and row['condition']=='cc26-native-0.5m' and row['distance']=='all':
                    c=int(row['class_id']);names[c]=row['class_name'];byclass[(row['method'],c)].append(float(row['semantic_iou']))
        classes=sorted(names);array=np.array([[mean(byclass[(method,c)]) for c in classes] for method in METHODS])
        fig,ax=plt.subplots(figsize=(max(12,len(classes)*.6),4));ax.imshow(array,vmin=0,vmax=1,cmap='viridis')
        ax.set_xticks(range(len(classes)));ax.set_xticklabels([names[c] for c in classes],rotation=55,ha='right');ax.set_yticks(range(5));ax.set_yticklabels(METHODS)
        for i in range(5):
            for j in range(len(classes)):ax.text(j,i,f'{array[i,j]:.2f}',ha='center',va='center',color='white' if array[i,j]<.55 else 'black',fontsize=8)
        ax.set_title(dataset+' | per-class semantic IoU, equal scene/seed mean (absent class = 0)');fig.tight_layout()
        filename=f'{dataset}_classes.png';fig.savefig(out/filename,dpi=170);plt.close(fig);figures.append(filename)
    lines=['# 室外五基线完整评测（300/300计算完成）','',
        '**计算完成不等于每个数值都有效**：ConceptFusion零特征向量导致非有限置信度/首类回退。受影响AP为N/A，不填0、不剔除类别。保留原始语义输出并披露缺陷，不把它当作数值正常的官方复现。',
        '', 'KITTI-360公开9序列5889个登记输入/查询帧（每11帧网格），SemanticKITTI00–10共23201帧；全部3 seeds。SK08官方验证，其他为训练诊断；KITTI公共窗口不是统一官方held-out序列划分。',
        '', '静态最终地图、80m、0.5m发布网格、5-NN主半径0.5m。AP为项目适配置信度排名AP；CC26为统一GT无关实例适配，不是RayFronts等方法的原生跟踪。OVI原生ID单列。',
        '', '## 数据集宏均值（先seed再序列等权；非官方排行榜）','',
        '| 数据集 | 方法 | 实例条件 | sem mIoU | sem f-mIoU | mAcc | inst mIoU | inst f-mIoU | AP25 | AP50 | AP75 | sem-inst AP50 | PQ |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g in aggregate:
        if g['vocabulary']=='native' and g['radius_m']==.5 and g['distance']=='all':
            vals=[g['metrics'].get(k,{}).get('mean') for k in fields]
            lines.append('| '+' | '.join([g['dataset'],g['method'],g['instance_condition']]+[fmt(v) for v in vals])+' |')
    lines+=['','mean/std/scene-bootstrap95%CI见aggregate.json；逐场景三个seed的值和std见scene_summary.json。单独SK08结果请读取seq8，不把训练集宏均值当验证成绩。',
        '', '## 文件','', '- metrics_scene_seed_range.csv：所有场景、seed、两词表、三半径、距离段完整指标。',
        '- resources.csv：实际序列化字节/内存/速度；缓存前端与重新查询资源口径不混淆。',
        '- conceptfusion_numerical_audit.json：每条序列每seed的非有限置信度数量。',
        f'- 逐类完整CSV和原始预测：{root}/report/metrics_per_class.csv，以及evaluation/。',
        '- 原34个失败、1个阻塞的快照保留在recovery_20260927/prior_tasks/，不是删掉失败。',
        '', '## 可视化','']
    for name in figures:lines.append(f'![{name}]({name})')
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'manifest.json',dict(status='complete_with_explicit_metric_unavailability',validated_evaluations=300,
        source_root=str(root),original_lock_sha256=digest(root/'source_lock.json'),recovery_plan_sha256=digest(root/'recovery_20260927/plan.json'),
        source_report={n:digest(report/n) for n in ['aggregate.json','coverage.json','metrics_scene_seed_range.csv','metrics_per_class.csv','resources.csv']},
        publication_code_sha256=digest(__file__),files={p.name:digest(p) for p in out.iterdir() if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/outdoor-baselines-full-v4-20260922'))
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_baselines_full_v4/final_20260927');p.add_argument('--wait',action='store_true');p.add_argument('--commit',action='store_true');a=p.parse_args()
    if a.wait:
        while True:
            tasks=[read(f) for f in (a.root/'tasks').glob('*.json')]
            status=read(a.root/'status.json')
            if all(t['status']=='complete' for t in tasks) and status.get('recovery') and 'finished' in status:break
            if any(t['status']=='failed' for t in tasks) and not any(t['status'] in ['pending','running'] for t in tasks):raise RuntimeError('recovery ended with failures; no final publication')
            time.sleep(45)
    publish(a.root,a.output)
    if a.commit:
        if ROOT/'reports/latest' not in a.output.resolve().parents:raise ValueError('unsafe publication target')
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
        if branch!='dev/outdoor-u7-owned-semantics':raise ValueError('active branch changed; do not auto-commit to a different branch')
        subprocess.run(['git','add','--',str(a.output)],cwd=ROOT,check=True)
        subprocess.run(['git','commit','--only','-m','Publish validated 300-cell outdoor baseline results with explicit undefined AP','--',str(a.output)],cwd=ROOT,check=True)
        subprocess.run(['git','push','origin','HEAD:main','HEAD:dev/outdoor-u7-owned-semantics'],cwd=ROOT,check=True)
