#!/usr/bin/env python3
"""Read-only experiment collation: portable slides, tables and evidence gallery.

Run with python-pptx==1.0.2, matplotlib, numpy and Pillow. No GPU/evaluator/model.
Historical protocols stay separate; missing numbers are never filled with zero.
"""
import argparse
import csv
import hashlib
import html
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LATEST = ROOT / 'reports/latest'
NAMES = {'indoor_online_v25': 'GMMap v25', 'indoor_online_v7': 'GMMap v7',
         'old_causal_gmmap': 'Causal GMMap', 'ovi_label_gmm_oracle': 'OVI-label GMM oracle',
         'ovi_tsdf': 'OVI-MAP', 'ovo_slam': 'OVO-SLAM', 'ovo_adapted_seed0': 'OVO adapted',
         'gmmap_ovi_instance_gmm': 'GMMap v7', 'rayfronts_naradio': 'RayFronts',
         'gmmap_ovi_instance_gmm_rayfronts_adapted': 'GMMap v7',
         'ovi_tsdf_rayfronts_adapted': 'OVI-MAP'}
METRICS = ['instance_miou', 'instance_ap25', 'instance_ap50', 'instance_ap75',
           'semantic_miou', 'semantic_fmiou', 'semantic_macc', 'semantic_accuracy',
           'semantic_instance_ap25', 'semantic_instance_ap50', 'semantic_instance_ap_all']
SHORT = ['Inst. mIoU', 'mP@25*', 'mP@50*', 'mP@75*', 'Sem. mIoU', 'f-mIoU',
         'mAcc', 'Accuracy', 'SI-AP25', 'SI-AP50', 'SI-APall']
COLORS = ['#147d92', '#e79c3c', '#697992', '#bba5cd', '#da6e6a', '#6b9f6d', '#8b6748']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(x):
    return 'N/A' if x is None or not math.isfinite(float(x)) else f'{x:.4f}'


def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list): return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def write_json(path, obj):
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def csv_write(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, keys, lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


class Pack:
    def __init__(self, output):
        self.out = output; self.sources = {}; self.figures = []; self.slides = []
        for d in ('figures', 'qualitative', 'tables', 'sources', 'appendix'):
            (output/d).mkdir(parents=True, exist_ok=True)

    def read(self, rel):
        p = LATEST / rel
        self.sources[rel] = dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)
        target = self.out/'sources'/rel
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, target)
        return json.loads(p.read_text())

    def savefig(self, name, caption):
        fig = plt.gcf(); fig.savefig(self.out/'figures'/f'{name}.png', dpi=180, bbox_inches='tight')
        fig.savefig(self.out/'figures'/f'{name}.pdf', bbox_inches='tight'); plt.close(fig)
        rel = f'figures/{name}.png'
        self.figures.append(dict(path=rel, caption=caption, source='tables + hashed source JSON'))
        return rel

    def copyfig(self, rel, caption):
        src = LATEST/rel
        if not src.is_file(): raise FileNotFoundError(src)
        name = '__'.join(Path(rel).parts)
        target = self.out/'qualitative'/name; shutil.copy2(src, target)
        self.sources[rel] = dict(path=str(src), sha256=sha(src), bytes=src.stat().st_size)
        self.figures.append(dict(path=str(target.relative_to(self.out)), caption=caption, source=rel))
        return str(target.relative_to(self.out))

    def slide(self, title, takeaway, image=None, notes='', body=None):
        self.slides.append(dict(title=title, takeaway=takeaway, image=image,
                               notes=notes, body=body or []))


def grouped(pack, name, title, labels, series, subtitle='', ylim=1, ylabel='Score (0–1)'):
    fig, ax = plt.subplots(figsize=(13, 5.4))
    n = len(series); width = .8/max(n, 1); x = np.arange(len(labels))
    for j, (method, values) in enumerate(series):
        bars = ax.bar(x+(j-(n-1)/2)*width, values, width, label=method, color=COLORS[j%len(COLORS)])
        if n <= 5 and len(labels) <= 5:
            ax.bar_label(bars, labels=[f'{v:.3f}' if np.isfinite(v) else '' for v in values], fontsize=8, padding=3)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, ylim); ax.set_ylabel(ylabel); ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=min(n, 4), frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=17, y=1.06); fig.text(.03, -.025, subtitle, fontsize=9)
    return pack.savefig(name, title+' / '+subtitle)


def build(output):
    pack = Pack(output)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.titlesize': 13, 'pdf.fonttype': 42})
    # Previous read-only inventory already corrected legacy public11 fixed19 vs GT-present means.
    rows = pack.read('results_inventory_20260912/metrics.json')
    for r in rows: r['evidence_scope'] = 'existing audited inventory; protocol-qualified, not latest-version guarantee'
    indoor = pack.read('indoor_ovi_protocol_v25/aggregate.json')
    indoor_raw = pack.read('indoor_ovi_protocol_v25/scene_wise.json')
    ovo = pack.read('deadline_20260912/indoor/ovo18_adapted_aggregate.json')
    classes = pack.read('scannet_protocol_class_sets_v1/aggregate.json')
    pack.read('scannet_rayfronts12_class_sets_v1/aggregate.json')
    common = pack.read('outdoor_common_environments/scene_wise.json')
    recent = pack.read('outdoor_parallel_entity_20260920/scene_wise.json')
    fragments = pack.read('outdoor_parallel_entity_20260920/fragment_audit.json')
    v28 = pack.read('indoor_v28_boundary_refresh/aggregate.json')
    v28time = pack.read('indoor_v28_boundary_refresh/timing.json')
    pack.read('outdoor_kitti360_public9_v22/aggregate.json')
    pack.read('outdoor_kitti360_public9_v22/scene_wise.json')
    pack.read('outdoor_semantickitti_v25/scene_wise.json')
    pack.read('results_inventory_20260912/historical_v30_audit.json')
    pack.read('results_inventory_20260912/kitti360_baseline_audit.json')
    pack.read('outdoor_tartanground_v17/aggregate.json')
    pack.read('outdoor_tartanground_v17/scene_wise.json')
    # Also preserve latest rejected U8–U14, never hide failures behind a 'best' row.
    pack.read('outdoor_identity_ontology_20260920/scene_wise.json')
    pack.read('outdoor_deadline_20260919/summary.json')
    tables = []; coverage = []
    pack.slide('连续椭球开放词汇建图：室内外进展汇报',
        '截至2026-09-20｜已完成结果整理；没有启动新的模型或评估', body=[
        '核心：occupied/free 连续各向异性几何 + 实例身份 + 对象级语言表示',
        '室内：v25 完整 Replica8 / ScanNet18；v28 两场景性能验证',
        '室外：历史 public9 / public11 + 当前三数据集五轨迹 + U15 负结果',
        '结论：局部精度与存储收益成立；全面超越、端到端实时尚未实现'])
    pack.slide('技术路线与实测边界', '几何可以独立积累；几何覆盖不等于实例和语义覆盖', body=[
        '室内 v25：CropFormer/深度区域 → OVI 在线关联与多视角 SigLIP → 因果增量实例 GMM → 公共表面评估',
        '室内仍保留 OVI TSDF identity/surface shadow，不能称为完全 TSDF-free',
        '室外 U3/U7：FastSAM + SegFormer-B0 + 局部/对象 CLIP → native GMMap occupied/free + 局部证据解码',
        'U15：几何独立积分 → 类别无关身份 → 对象语言 → 查询词表；实现完成但精度未通过',
        'free 不存实例/语言；语言不逐高斯复制；固定词表指标不等于已验证开放检索/导航'])
    pack.slide('读表规则：不可混用的评测口径', '每张图只在同一协议内部比较；N/A不是零分', body=[
        '室内 instance_ap25/50/75 是 OVI 发布代码的 threshold precision（mP）别名，不是PR曲线面积',
        'ScanNet OVI-18 本地语义是 NYU40，不是论文 ScanNet200；RayFronts-12 再单列',
        'KITTI-360：静态窗口、官方 building/car AP；SemanticKITTI：F1/PQ/LSTQ，不能叫AP',
        'SemanticKITTI当前分数是最终地图回查全扫描，不是每一帧严格因果预测',
        'TartanGround持久3D实例GT未验证；原生无实例的RayFronts不人工补连通域AP',
        '室内主表三种子；当前室外单seed开发/转移，不作统计显著性保证'])
    for protocol, title in [('replica_ovi8', 'Replica OVI-8'), ('scannet_ovi18_nyu40', 'ScanNet OVI-18 / NYU40')]:
        data = indoor[protocol]
        order = ['ovi_tsdf', 'old_causal_gmmap', 'indoor_online_v7', 'ovi_label_gmm_oracle', 'indoor_online_v25', 'ovo_slam']
        order = [m for m in order if m in data]
        main = []
        for method in order:
            d = data[method]
            assert d['complete'] and not d['failures']
            assert d['successful_cells'] == d['expected_cells']
            coverage.append(dict(protocol=protocol, method=method, completed=d['successful_cells'], expected=d['expected_cells']))
            main.append(dict(method=NAMES[method], coverage=f"{d['successful_cells']}/{d['expected_cells']}",
                             **{k:d['aggregate'][k]['macro_mean'] for k in METRICS if k in d['aggregate']}))
            for metric, stat in d['aggregate'].items():
                recalculated=np.mean([p['metrics'][metric]['mean'] for p in d['per_scene'].values()])
                if not np.isclose(recalculated, stat['macro_mean'], atol=1e-12): raise ValueError('macro mismatch')
        if protocol.startswith('scannet'):
            main.append(dict(method='OVO adapted (deterministic)', coverage='18/18',
                             **{k:v['mean'] for k,v in ovo['aggregate']['ovo_adapted'].items()}))
        csv_write(output/'tables'/f'{protocol}_main.csv', main)
        tables.append((title, main, ['method', 'coverage']+METRICS))
        keys = ['instance_miou','instance_ap25','instance_ap50','semantic_miou','semantic_fmiou','semantic_instance_ap50']
        fig = grouped(pack, protocol+'_main', title+' — complete local evaluation',
            ['Instance mIoU','mP@25*','mP@50*','Semantic mIoU','f-mIoU','SI-AP50'],
            [(r['method'],[r.get(k,np.nan) for k in keys]) for r in main],
            '*OVI released AP aliases are operating-point precision. Three seeds; deterministic OVO one execution.')
        take = ('语义mIoU +2.39pp，SI-AP50 +1.78pp；实例mIoU −2.67pp、mP50 −1.54pp（v25−OVI）'
                if protocol.startswith('replica') else '实例mP50 +1.00pp；语义mIoU −1.26pp，尚未全面持平OVI')
        pack.slide(title+'：完整主表', take, fig, notes='完整指标/原有场景标准差与CI见tables及sources；oracle离线、OVO不同前端。')
        scenes = sorted(data['indoor_online_v25']['per_scene'])
        delta_keys = ['instance_miou','instance_ap50','semantic_miou','semantic_fmiou','semantic_instance_ap50']
        delta = np.array([[data['indoor_online_v25']['per_scene'][s]['metrics'][k]['mean']-
                           data['ovi_tsdf']['per_scene'][s]['metrics'][k]['mean'] for k in delta_keys] for s in scenes])*100
        fig,ax=plt.subplots(figsize=(11, max(4.7,len(scenes)*.32)))
        lim=max(abs(delta).max(),1);im=ax.imshow(delta,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
        ax.set_yticks(range(len(scenes)));ax.set_yticklabels(scenes)
        ax.set_xticks(range(len(delta_keys)));ax.set_xticklabels(['Inst. mIoU','mP@50','Sem. mIoU','f-mIoU','SI-AP50'])
        for i in range(len(scenes)):
            for j in range(len(delta_keys)):ax.text(j,i,f'{delta[i,j]:+.1f}',ha='center',va='center',fontsize=9)
        ax.set_title(title+' — v25 minus OVI (percentage points)');fig.colorbar(im,ax=ax,label='pp')
        rel=pack.savefig(protocol+'_scene_delta',title+' v25−OVI逐场景差值')
        pack.slide(title+'：逐场景优势与失败', '保留所有场景；不从场景中挑赢家拼成一个版本', rel)
        paired=indoor['paired'][('replica' if protocol.startswith('replica') else 'scannet')+'_v25_minus_ovi']
        fig,ax=plt.subplots(figsize=(11,4));vals=[];errs=[]
        for k in delta_keys:
            p=paired[k]['candidate_minus_baseline'];m=p['mean']*100;ci=np.array(p['scene_bootstrap_95_ci'])*100
            vals.append(m);errs.append([m-ci[0],ci[1]-m])
        ax.errorbar(vals,range(len(vals)),xerr=np.array(errs).T,fmt='o',capsize=5,color=COLORS[0]);ax.axvline(0,color='gray',ls='--')
        ax.set_yticks(range(5));ax.set_yticklabels(['Inst. mIoU','mP@50','Sem. mIoU','f-mIoU','SI-AP50'])
        ax.set(xlabel='v25 minus OVI (pp), paired scene-bootstrap 95% CI',title=title+' — uncertainty')
        pack.savefig(protocol+'_paired_ci',title+' 原报告20,000次场景bootstrap CI，非seed CI')
    # Indoor protocol filters: version explicitly v7, never substitute latest v25.
    filterrows=[]
    for proto in ('ovi18_nyu40','rayfronts12_nyu40'):
        for condition, methods in classes[proto].items():
            for m,d in methods.items():
                filterrows.append(dict(protocol=proto,condition=condition,method=NAMES.get(m,m),
                    **{k:v['macro_mean'] for k,v in d['aggregate'].items()}))
    csv_write(output/'tables'/'scannet_dual_protocol_filters.csv',filterrows)
    tables.append(('ScanNet 双协议类别过滤（GMMap为历史v7）',filterrows,['protocol','condition','method','semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy']))
    labels=['OVI18\nobjects','OVI18\n+structure','Ray12\nobjects','Ray12\n+structure']
    combos=[(p,c) for p in ('ovi18_nyu40','rayfronts12_nyu40') for c in ('without_structure','with_structure')]
    series=[(m,[next(r['semantic_miou'] for r in filterrows if (r['protocol'],r['condition'],r['method'])==(p,c,m)) for p,c in combos]) for m in ('RayFronts','OVI-MAP','GMMap v7')]
    f=grouped(pack,'scannet_protocol_filters','ScanNet: compare within each protocol and class set',labels,series,
        'GMMap = historical v7, not v25. +structure does not make reserved void a scored class.',.65)
    pack.slide('RayFronts优势仍存在，但必须统一类别和投影协议', '严格Ray12：mIoU .4001/.3097；不是早期有选帧错误的 .3023',f)
    # Storage scopes from actual indoor leaf serialization, not small GMM model alone.
    storage=[]
    for proto in ('replica','scannet_ovi18_nyu40'):
        leaf=indoor_raw[proto]['indoor_online_v25']
        record=dict(protocol=proto)
        for k in ('compact_map_serialized','total_serialized','total_system_with_surface_control'):
            record[k]=float(np.mean([r['execution']['serialization'][k] for r in leaf]))/1e6
        storage.append(record)
    csv_write(output/'tables'/'indoor_storage_MB.csv',storage)
    fig,ax=plt.subplots(figsize=(11,4.5));x=np.arange(2)
    for i,(k,label) in enumerate([('compact_map_serialized','Compact model only'),('total_serialized','Model + observation state'),('total_system_with_surface_control','Includes OVI TSDF shadow')]):
        b=ax.bar(x+(i-1)*.25,[r[k] for r in storage],.25,label=label,color=COLORS[i]);ax.bar_label(b,fmt='%.1f',padding=3)
    ax.set_yscale('log');ax.set_ylim(1,1500);ax.set_xticks(x);ax.set_xticklabels(['Replica8','ScanNet18']);ax.set_ylabel('Serialized MB (decimal, log scale)')
    ax.legend();ax.set_title('Compact representation is not the full online system')
    f=pack.savefig('indoor_storage_scope','室内v25不同持久化边界，不能混报系统压缩率')
    pack.slide('存储优势需要明确计入什么', '紧凑模型约2.8/3.5MB；含OVI shadow的在线系统持久文件约648/496MB',f)
    f=grouped(pack,'indoor_v28_speed','Indoor engineering gate: two scenes, 200 frames', ['office0','room0'],
        [(m,[v28time[s][m]['latency_s']['mean'] for s in ('office0','room0')]) for m in ('v27','v28')],
        'Seconds per selected frame, cached frontend; not end-to-end FPS.',7,ylabel='Seconds / selected frame')
    pack.slide('室内性能工程：v28仅验证两个场景', '平均延迟 office0 3.464→2.888s，room0 6.214→4.232s；仍非实时',f,
        notes='图的数值单位是秒，不是精度。完整主表仍用v25；上游并行导致微小标签差异，不宣称精度因性能修复提高。')
    # Current outdoor coherent candidates, 5 trajectories. Retain all method-specific scope.
    current=[]
    for r in common['rows']:
        if r.get('metrics') and r['method'] in {'GMMap-U3','GMMap-U7','RayFronts','OVI-adapted','FindAnything-adapted','FindAnything-StereoSmall-adapted','NACLIP-3D','Trident-3D'}:
            current.append(r)
    for r in recent['rows']:
        if r['method'].startswith('GMMap-U15'):current.append(r)
    def flatten_metrics(m):
        out={k:v for k,v in m.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
        for group in ('instance','panoptic','four_d_panoptic'):
            for k,v in (m.get(group) or {}).items():
                if isinstance(v,(int,float)) and not isinstance(v,bool):out[group+'.'+k]=v
        return out
    outrows=[]
    for r in current:
        row=dict(scene=r['scene'],method=r['method'],status=r['status'],**flatten_metrics(r['metrics']))
        outrows.append(row)
        for k,v in flatten_metrics(r['metrics']).items():
            rows.append(dict(protocol='current_outdoor/'+r['scene'],method=r['method'],scene=r['scene'],metric=k,value=v,
                std=None,ci_low=None,ci_high=None,source=('outdoor_parallel_entity_20260920/scene_wise.json' if 'U15' in r['method'] else 'outdoor_common_environments/scene_wise.json'),evidence_scope='seed0 development/transfer; U15-RS frozen-map diagnostic'))
    csv_write(output/'tables'/'outdoor_current_all_metrics.csv',outrows)
    tables.append(('当前室外同协议系统比较；不同数据集不混合求均值',outrows,
        ['scene','method','semantic_miou','semantic_fmiou','semantic_macc','instance_ap25','instance_ap50','instance_ap75',
         'instance.matched_instance_miou','instance.one_to_one_f1_50','panoptic.pq_mean','four_d_panoptic.lstq']))
    scenes=['kitti360_0000','semantickitti_08','tartanground_Downtown_P0000','Gascola','SeasonalForestAutumn']
    def ov(method,scene,metric):
        if method=='FindAnything configured':method='FindAnything-StereoSmall-adapted' if scene=='kitti360_0000' else 'FindAnything-adapted'
        found=[r for r in outrows if r['scene']==scene and r['method']==method]
        return found[0].get(metric,np.nan) if found else np.nan
    for key,title in [('semantic_miou','Semantic mIoU'),('semantic_fmiou','Frequency-weighted IoU')]:
        f=grouped(pack,'outdoor_'+key,'Current outdoor full registered trajectories — '+title,
            ['KITTI360\n0000','SemanticKITTI\n08','TG Downtown','TG Gascola','TG Autumn forest'],
            [(m,[ov(m,s,key) for s in scenes]) for m in ('GMMap-U7','RayFronts','OVI-adapted','FindAnything configured')],
            'Different ontologies: compare methods within each scene only. U7 is an opt-in correctness fix; U3 remains frozen reference.')
        pack.slide('室外五条轨迹：'+title,'KITTI有优势；SK各类平均仍落后RayFronts，Gascola差距突出；森林接近',f,
                   notes='KITTI Find使用用户提供StereoSmall，不是论文默认前端；自然场景7/4类，Downtown32类。U7并未通过严格实例不退步门槛。')
    f=grouped(pack,'outdoor_instances','Outdoor instance metrics — separate definitions', ['KITTI360 AP25','KITTI360 AP50','SK matched mIoU','SK F1@50'],
        [(m,[ov(m,scenes[0],'instance_ap25'),ov(m,scenes[0],'instance_ap50'),ov(m,scenes[1],'instance.matched_instance_miou'),ov(m,scenes[1],'instance.one_to_one_f1_50')])
         for m in ('GMMap-U7','OVI-adapted','FindAnything configured')],
        'RayFronts native persistent IDs: N/A. TartanGround instance GT: unverified. SK F1 is NOT AP.',.7)
    pack.slide('室外实例：当前开发轨迹有优势，但不是所有基线都有实例输出', 'U7：KITTI AP50=.1878；SK F1@50=.4265；不能伪造RayFronts实例AP',f)
    # Historical full datasets from corrected inventory, not the old mislabeled headline.
    def hist(proto, method, metric):
        rr=[r for r in rows if r['protocol']==proto and r['method']==method and r['scene']=='MACRO' and r['metric']==metric]
        return rr[0]['value'] if rr else np.nan
    for proto,title,methods,keys in [
        ('kitti360_public9/static','Historical KITTI-360 public9 / static',['gmmap','rayfronts','naclip_3d','semantic_voxel'],['semantic_miou','instance_ap25','instance_ap50']),
        ('semantickitti_public11_legacy_camera10m','Historical SemanticKITTI public11 / legacy camera10m',['gmmap_v22','v30_naradio_historical','rayfronts','semantic_voxel'],['official_semantic_miou','official_semantic_fmiou','official_semantic_macc']),
        ('tartanground_rayfronts4_static','Historical TartanGround / four registered scenes',['v17_gmmap','v20_gmmap','rayfronts','naclip_3d','trident_3d','conceptfusion'],['miou','fmiou','accuracy'])]:
        sub=[r for r in rows if r['protocol']==proto and r['scene']=='MACRO']
        csv_write(output/'tables'/(proto.replace('/','_')+'_macro_long.csv'),sub)
        f=grouped(pack,proto.replace('/','_'),title,[k.replace('official_','') for k in keys],
                  [(m,[hist(proto,m,k) for k in keys]) for m in methods],
                  'Historical models/frontends; not a full-dataset validation of current U7/U15. Native missing instances remain N/A.',.8)
        pack.slide(title,'多序列历史证据与当前开发轨迹分开；版本更高不自动代表指标更高',f)
    # Reuse qualitative outputs with exact labels and explicit source versions.
    visuals=[
      ('indoor_v25_responsibility/ellipsoids/office0/occupied_free_instance_responsibility.png','Replica office0，v25开发版本：occupied/free及实例责任椭球'),
      ('indoor_v25_responsibility/ellipsoids/office1/occupied_free_instance_responsibility.png','Replica office1，v25开发版本：occupied/free及实例责任椭球'),
      ('indoor_v28_boundary_refresh/qualitative_office0.png','Replica office0：v25/v28实例、语义、occupied/free及实例GMM（开发对照）'),
      ('indoor_v28_boundary_refresh/qualitative_room0.png','Replica room0：v25/v28开发对照，非完整v28主表'),
      ('indoor_v25_responsibility/05_gt_instance_topdown.png','室内v25开发集GT实例对照，非全数据集定性证明'),
      ('scannet_rayfronts12_strict_v1/ellipsoids/scene0050_01/occupied_free_and_incremental_instance_gmm.png','ScanNet scene0050_01：历史v7，Ray12严格重跑；不是v25'),
      ('scannet_rayfronts12_strict_v1/ellipsoids/scene0231_00/occupied_free_and_incremental_instance_gmm.png','ScanNet scene0231_00：历史v7，Ray12严格重跑；不是v25'),
      ('outdoor_common_environments/u7/ellipsoids-kitti360.png','KITTI3600000：U7 occupied/free及实例局部支持'),
      ('outdoor_common_environments/u7/ellipsoids-semantickitti.png','SemanticKITTI08：U7 occupied/free及实例局部支持'),
      ('outdoor_common_environments/u7/ellipsoids-Downtown.png','Downtown：U7椭球与实例支持'),
      ('outdoor_common_environments/u7/ellipsoids-Gascola.png','Gascola：U7椭球与实例支持'),
      ('outdoor_common_environments/u7/ellipsoids-SeasonalForestAutumn.png','Autumn forest：U7椭球与实例支持'),
      ('outdoor_common_environments/qualitative-Gascola.png','Gascola：U3前端与定性结果'),
      ('outdoor_common_environments/qualitative-SeasonalForestAutumn.png','Autumn forest：U3前端与定性结果'),
      ('outdoor_common_environments/surface-errors-Gascola.png','Gascola：固定GT查询表面的错误定位'),
      ('outdoor_common_environments/surface-errors-SeasonalForestAutumn.png','Autumn forest：固定GT查询表面的错误定位'),
      ('outdoor_common_environments/class-support-comparison-semantickitti_08.png','SK08：U3与基线逐类支持和混淆诊断'),
      ('outdoor_common_environments/class-comparison-kitti360_0000.png','KITTI3600000：历史统一候选逐类对比，具体图例为准'),
      ('outdoor_parallel_entity_20260920/fragment-merge-SemanticKITTI.png','最新U15负结果：覆盖恢复后暴露严重实例碎片'),
      ('outdoor_parallel_entity_20260920/geometry-identity-kitti360-readout.png','U15-RS：冻结地图读出诊断，非当前最佳'),
      ('outdoor_parallel_entity_20260920/Downtown-GT-errors.png','U15：Downtown固定GT上的预测和错误（负结果）'),
    ]
    copied={}
    for path,caption in visuals:copied[path]=pack.copyfig(path,caption)
    for prefix in ('outdoor_kitti360_public9_v22/ellipsoids','outdoor_semantickitti_v25/ellipsoids'):
        for path in sorted((LATEST/prefix).rglob('*.png')):
            pack.copyfig(str(path.relative_to(LATEST)),'历史多序列椭球；版本/协议以所属源报告为准，不是U7')
    for s in ('office0','office1'):
        key=f'indoor_v25_responsibility/ellipsoids/{s}/occupied_free_instance_responsibility.png'
        pack.slide('室内椭球定性：'+s,'保留几何主体与实例局部支持；图中结果属于v25开发版本',copied[key])
    for name in ('kitti360','semantickitti','Gascola','SeasonalForestAutumn'):
        key='outdoor_common_environments/u7/ellipsoids-'+name+'.png'
        pack.slide('室外椭球定性：'+name,'occupied/free与实例局部支持分开展示；显示子采样不是完整组件数量',copied[key])
    pack.slide('语义失败定位：不只是小薄物体', 'parking→road、trunk→vegetation；truck还存在低precision，不能一味扩张支持',
        copied['outdoor_common_environments/class-support-comparison-semantickitti_08.png'])
    # New candidate negative results must be in the main briefing, not hidden appendix.
    f=grouped(pack,'u15_negative_gate','New architecture gate — semantic mIoU', ['KITTI360 0000','SemanticKITTI 08','TG Downtown'],
        [(m,[ov(m,s,'semantic_miou') for s in scenes[:3]]) for m in ('GMMap-U7','GMMap-U15','GMMap-U15-RS','RayFronts')],
        'U15-RS = final-map readout diagnostic, not a new online rerun. Native geometry hashes identical to U7.',.4)
    pack.slide('最新U15：实现完成，精度门控失败', '不能用新版本号代替结果；几何不变仍可因身份/语义接口退步',f)
    pack.slide('U15失败：先丢覆盖，恢复后过分割', 'SK碎片率 U7 6.7% → RS 45.1%；误合并率13.2%→12.9%',
        copied['outdoor_parallel_entity_20260920/fragment-merge-SemanticKITTI.png'],
        notes='按4071扫描审计，thing1–8，区域>=50点，两个ID各>=10%算碎片；不是室内fragment协议。')
    pack.slide('当前可支持的结论与下一步', '目标仍未闭环：禁止把局部优势写成全面超越或实时', body=[
        '已有：稳定lineage接口、对象级语言、增量实例GMM、完整室内主表与室外多协议可追溯结果',
        '室内：Replica语义提升；ScanNet mP50提升但语义仍下降，OVI shadow尚未移除',
        '室外：当前KITTI开发轨迹优于已有适配基线；SK与Gascola语义仍不及RayFronts',
        '先固定U7前端证据，分开物体track和背景region；单因素验证身份、支持解码和语义池化',
        '完整系统实时/在线恢复内存、当前版本多序列泛化、检索/导航任务、所有论文基线仍待验证'])
    # Complete long-form numbers, including historical audits and current candidates.
    for m,stats in v28['methods'].items():
        for k,s in stats.items():
            if not isinstance(s,dict) or 'scene_mean' not in s:continue
            ci=s.get('scene_bootstrap_95_ci',[None,None])
            rows.append(dict(protocol='indoor_v28_dev2_seed0',method=m,scene='MACRO',metric=k,value=s['scene_mean'],
                             std=s.get('scene_std_ddof1'),ci_low=ci[0],ci_high=ci[1],source='indoor_v28_boundary_refresh/aggregate.json',evidence_scope='two-scene development only'))
    for r in rows:
        if not isinstance(r['value'],(int,float)) or not math.isfinite(r['value']):raise ValueError('nonfinite metric')
    csv_write(output/'tables'/'all_metrics_long.csv',rows);write_json(output/'tables'/'all_metrics_long.json',rows)
    csv_write(output/'tables'/'coverage.csv',coverage)
    # Excel workbook preserves the easy-to-filter long sheet and all directly usable summary tables.
    import xlsxwriter
    book=xlsxwriter.Workbook(str(output/'完整指标.xlsx'));header=book.add_format({'bold':True,'bg_color':'#DBEEF1'})
    def sheet(name,records):
        ws=book.add_worksheet(re.sub(r'[\[\]:*?/\\]', '_', name)[:31]);cols=list(dict.fromkeys(k for r in records for k in r))
        for j,k in enumerate(cols):ws.write(0,j,k,header)
        for i,r in enumerate(records,1):
            for j,k in enumerate(cols):
                v=r.get(k)
                if v is not None:ws.write(i,j,v if isinstance(v,(str,int,float)) else json.dumps(v,ensure_ascii=False))
        ws.freeze_panes(1,2);ws.autofilter(0,0,len(records),len(cols)-1);ws.set_column(0,len(cols)-1,18);ws.set_column(0,1,31)
    sheet('全部指标_按协议筛选',rows)
    for i,(title,recs,_) in enumerate(tables):sheet(f'{i+1:02d}_{title}',recs)
    sheet('完整室内覆盖',coverage);sheet('室内存储MB',storage);book.close()
    # Protocol-aware Markdown tables + every method/scene, not only the chosen successes.
    md=['# 室内外完整对比表','', '数字均为0–1；N/A表示未提供/不适用，不是0。室内AP字段实为mP别名，KITTI AP与SK F1分列。','']
    for title,recs,cols in tables:
        md+=['## '+title,'','|'+'|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']
        for r in recs:md.append('|'+'|'.join(fmt(r.get(c)) if c not in ('method','coverage','protocol','condition','scene') else str(r.get(c,'N/A')) for c in cols)+'|')
        md.append('')
    # Historical macro rows retain protocol-qualified metric names incl. CC secondary diagnostics.
    md+=['## 历史多序列与短开发结果（长表）','','全部保留在 `all_metrics_long.csv/JSON` 和 Excel 第一张表；不与当前U7混为一个系统。',
         '原历史ScanNet/室外 README可能存在过时指标别名；以本包定义和校正库存为准。']
    (output/'tables'/'完整对比表.md').write_text('\n'.join(md)+'\n')
    # Inventory all existing report summaries, including negative work; relative links are archived source context.
    catalog=[]
    for p in sorted(LATEST.rglob('README.md')):
        rel=p.relative_to(LATEST); target=output/'appendix'/'historical_readmes'/rel
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        catalog.append(dict(report=str(rel.parent),path=str(p),snapshot=str(target.relative_to(output)),sha256=sha(p),
                            images=len(list(p.parent.glob('*.png'))),scope='historical source README; links may reference original report'))
    csv_write(output/'appendix'/'historical_report_catalog.csv',catalog)
    write_json(output/'appendix'/'historical_report_catalog.json',catalog)
    # Detail safety/protocol guide: words are native editable Chinese in PPTX, figures reproducible.
    readme='''# GMMap 室内外汇报材料包 · 2026-09-20

## 先打开哪些文件

- **汇报草稿.pptx**：16:9组会草稿，中文标题/结论可编辑，图为真实实验图；讲者备注保留协议限定。
- **index.html**：离线图册与逐页预览，无需服务器，图可直接拖入PPT。
- **完整指标.xlsx**：完整长表、当前室内/室外主表、协议过滤和覆盖；Excel可按协议/方法/场景筛选。
- **tables/完整对比表.md**：可复制主表；all_metrics_long.csv/JSON保留标准差、CI、逐场景及来源。
- **figures/**：新汇报图，PNG + 矢量PDF；qualitative/为有来源版本标注的真实椭球、GT和错误图。
- **sources/**：选定报告原始JSON快照；source_manifest.json固定SHA256；appendix收录所有已有README，不隐藏负结果。

## 汇报口径

室内完整主线是v25：Replica8和ScanNet18完整三种子。v28是office0/room0两场景性能开发，不能当完整v28主表。
Replica v25相对OVI语义mIoU +2.39pp，实例mIoU −2.67pp；ScanNet mP50 +1.00pp、语义mIoU −1.26pp。不能称全面超过OVI。
ScanNet本地OVI18为NYU40；论文ScanNet200仅作外部引用，不与本地分数混合。Ray12/OVI18共同类别过滤中GMMap仍是v7，不是v25。

室外历史public9/public11、当前KITTI0000/SK08/Downtown/Gascola/森林五轨迹、最新U15分别报告。
U3是冻结经验参考；U7是可选正确性修复，SK F1@50微降未通过严格不退步门槛，不称新最优。
最新U15/RS没有通过精度门控；RS仅冻结地图读出。几何字节相同但身份支持和语言接口改变，不能归因于原生拟合变差。
不同词表/帧选取/查询表面的结果不可跨表挑选组成“最佳系统”；不同数据集不合并做一个mIoU。

## 指标和公平性

- 室内instance_ap25/50/75是OVI发布代码的threshold precision（mP）别名，不是PR面积；SI-AP保持原定义。
- KITTI360实例为官方building/car AP；SK实例为scan-macro匹配F1、PQ/LSTQ；不可互换。SK当前是最终地图回查全扫描，并非因果在线逐帧预测。
- RayFronts/NACLIP/Trident没有原生持久实例ID时填N/A。历史语义连通域伪实例仅二级诊断，不能当原方法实例主指标。
- TartanGround持久3D实例GT未验证；自然两景7/4类，Downtown32类，类数不同不能据数值高低判断泛化。
- f-mIoU按GT频率加权；Ray类集中的“含background/结构”不意味着保留index0 void作为有效类别。
- FindAnything KITTI采用用户提供StereoSmall + 官方对象流程适配，不是论文默认深度/SLAM复现；旧稀疏深度低分单独保留。
- 论文引用分数不参与本地聚合。不同系统可用不同前端，同后端消融才要求前端固定。

## 存储与实时性

室内小GMM导出不含OVI shadow；快照、可恢复在线状态、RAM/RSS和VRAM必须分开。
室内v25记录FPS只有约0.19/0.29；v28改善但不实时。室外缓存前端mapping耗时不是端到端传感器吞吐。
当前室外一场景/数据集seed0，不具备多seed显著性；已存在的室内场景bootstrap保留，未人为制造室外CI。

## 尚未完成

全部论文基线的本地完整矩阵、ScanNet200语义复现、当前室外版本public9/public11完整转移、
严格在线因果质量评估、端到端实时/在线状态上限、完全TSDF-free室内条件、开放词汇检索和导航任务。
本包仅整理已有结果，不更新算法、不重跑评估、不隐去失败。

## 再生成

```bash
PYTHONPATH=/runs/report-tools/pptx:src OPENBLAS_NUM_THREADS=1 \\
 /opt/conda/envs/gmmappro/bin/python scripts/build-progress-briefing.py
```

所需 python-pptx==1.0.2 / lxml / XlsxWriter 已安装于/runs/report-tools/pptx，不修改研究环境。
原始预测、模型和输入数据仍在/runs、/data、/checkpoints；本包只含报告证据和可分享图表。
'''
    (output/'README.md').write_text(readme)
    outline=['# 汇报讲稿与逐页图源','']
    for i,s in enumerate(pack.slides,1):
        outline += [f'## {i:02d} {s["title"]}','','结论：'+s['takeaway'],'']
        outline += ['- '+t for t in s['body']]
        if s['image']:outline+=['',f'![图]({s["image"]})','']
        if s['notes']:outline+=['备注：'+s['notes'],'']
    (output/'汇报讲稿.md').write_text('\n'.join(outline)+'\n')
    make_ppt(pack)
    cards=[]
    for i,s in enumerate(pack.slides,1):
        cards.append(f'<section><h2>{i:02d} {html.escape(s["title"])}</h2><p>{html.escape(s["takeaway"])}</p>'+''.join('<p>'+html.escape(t)+'</p>' for t in s['body'])+
            (f'<a href="{s["image"]}"><img loading="lazy" src="{s["image"]}"></a>' if s['image'] else '')+f'<small>{html.escape(s["notes"])}</small></section>')
    gallery=['<h1>完整图册（含未放入主PPT的备份图）</h1>']
    for f in pack.figures:gallery.append(f'<section><h3>{html.escape(f["caption"])}</h3><a href="{f["path"]}"><img loading="lazy" src="{f["path"]}"></a><small>{html.escape(f["source"])}</small></section>')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>GMMap Progress Briefing</title><style>body{font:17px sans-serif;background:#edf2f6;color:#142638;margin:2rem auto;max-width:1250px}section{background:white;padding:24px;margin:24px 0;border-radius:12px;box-shadow:0 2px 10px #ccd}img{max-width:100%;max-height:85vh;object-fit:contain}h2{color:#147d92}small{color:#526174}a{color:#147d92}</style><h1>GMMap 室内外完整进展 · 2026-09-20</h1><p><a href="汇报草稿.pptx">下载PPT</a> · <a href="完整指标.xlsx">完整指标Excel</a> · <a href="README.md">口径说明</a> · <a href="tables/完整对比表.md">对比表</a></p>'+''.join(cards+gallery))
    write_json(output/'source_manifest.json',dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        generator_sha256=sha(Path(__file__)),sources=pack.sources,figures=pack.figures,
        validation=dict(indoor_complete=True,indoor_macro_recomputed=True,metric_rows=len(rows),slides=len(pack.slides),
                        figures=len(pack.figures),historical_reports=len(catalog),new_inference=False,source_failures_retained=True),
        current_outdoor_coverage='5 full registered trajectories, not entire datasets; U15 only 3',
        failures=dict(indoor=indoor['failures'],outdoor_common=common['failures'],u15=recent['failures'],u15_recovered=recent['recovered_operational_incidents'])))
    print(json.dumps(dict(output=str(output),slides=len(pack.slides),figures=len(pack.figures),metrics=len(rows),history=len(catalog))))


def make_ppt(pack):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    def text(slide,x,y,w,h,value,size=20,color=(20,38,56),bold=False):
        tf=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame
        tf.word_wrap=True;tf.margin_left=0;tf.margin_top=0
        for i,line in enumerate(value.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei'
            p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor(*color)
        return tf
    for i,s in enumerate(pack.slides,1):
        slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor(249,251,253)
        text(slide,.45,.22,12.4,.65,s['title'],27,bold=True)
        text(slide,.45,.95,12.4,.58,s['takeaway'],15,(20,125,146))
        if s['image']:
            path=pack.out/s['image'];w,h=Image.open(path).size;scale=min(12.2/w,5.1/h)
            iw,ih=w*scale,h*scale;slide.shapes.add_picture(str(path),Inches((13.333-iw)/2),Inches(1.6+(5.1-ih)/2),width=Inches(iw),height=Inches(ih))
        else:
            for j,line in enumerate(s['body']):text(slide,.65,1.85+j*.73,12,.65,'• '+line,20)
        text(slide,.45,7.08,11,.25,'GMMap  |  2026-09-20  |  协议分列 · 保留负结果 · 不宣称未验证的实时性',10,(105,118,132))
        text(slide,12.3,7.06,.6,.3,str(i),12)
        slide.notes_slide.notes_text_frame.text=s['takeaway']+'\n'+s['notes']+'\n'+('图源：'+s['image'] if s['image'] else '')
    prs.save(str(pack.out/'汇报草稿.pptx'))
    # Reload catches relationship/package corruption, and checks all slides survived.
    assert len(Presentation(str(pack.out/'汇报草稿.pptx')).slides)==len(pack.slides)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/briefings/20260920_indoor_outdoor')
    build(p.parse_args().output)
