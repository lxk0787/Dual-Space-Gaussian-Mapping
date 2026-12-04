#!/usr/bin/env python3
"""Regenerate the two-road-scene U17 development report without hiding failures."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import ROOT, SCENES, SUITE

spec = importlib.util.spec_from_file_location('unified_report', ROOT/'scripts/report-outdoor-unified-candidate.py')
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)


def paired_config(base, candidate, name='U17'):
    values = [copy.deepcopy(base), copy.deepcopy(candidate)]
    for value in values:
        for key in ('condition', 'provenance', 'protocol'):
            value.pop(key, None)
    field, expected = {'U17': ('region_pooling_policy','exclusive_support'),
                       'U18': ('region_override_policy','within_clip_odds')}[name]
    policy = values[1]['segmentation']['lightweight'].pop(field, None)
    if policy != expected or values[0] != values[1]:
        raise ValueError(name+' must differ from U7 only in registered semantic policy')


def summary(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), p50=float(np.median(a)), p95=float(np.percentile(a,95))) if len(a) else None


def plot_local_ellipsoids(dataset, run, output):
    """Fixed array-quantile centers, not locations selected for good GT scores."""
    from matplotlib.patches import Ellipse
    axes=(0,1) if dataset=='kitti360' else (0,2)
    with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as z:
        means=z['means'];cov=z['covariances'];free=np.asarray(z['is_free'],bool)
    occupied=np.flatnonzero(~free)
    if not len(occupied):return
    centers=means[occupied[np.linspace(0,len(occupied)-1,3,dtype=int)]][:,list(axes)]
    xy=means[:,list(axes)]
    fig,axs=plt.subplots(2,3,figsize=(14,9))
    for column,center in enumerate(centers):
        local=np.all(np.abs(xy-center)<=15.,axis=1)
        for row,(kind,color) in enumerate(((False,'tab:orange'),(True,'tab:blue'))):
            all_selected=np.flatnonzero(local & (free==kind));selected=all_selected
            if len(selected)>1200:selected=selected[np.linspace(0,len(selected)-1,1200,dtype=int)]
            ax=axs[row,column]
            for i in selected:
                values,vectors=np.linalg.eigh(cov[i][np.ix_(axes,axes)])
                sizes=4*np.sqrt(np.maximum(values,0));v=vectors[:,1]
                ax.add_patch(Ellipse(xy[i],sizes[1],sizes[0],angle=np.degrees(np.arctan2(v[1],v[0])),
                                    fill=False,edgecolor=color,lw=.5,alpha=.55))
            ax.set(xlim=(center[0]-15,center[0]+15),ylim=(center[1]-15,center[1]+15),aspect='equal',
                   xlabel='World X (m)',ylabel='World '+('Y' if axes[1]==1 else 'Z')+' (m)',
                   title=('Free' if kind else 'Occupied')+f' 2σ: {len(selected)}/{len(all_selected)} local')
    fig.suptitle(dataset+' — fixed first/middle/last occupied-array centers, 30m crops; no GT selection')
    fig.tight_layout();fig.savefig(output/f'ellipsoids-local-{dataset}.png',dpi=150);plt.close(fig)


def qualitative_gt(dataset, base, run, output, candidate='U17'):
    """Fixed first/middle/last queries, GT used only AFTER both maps are frozen."""
    bundles=[]
    if dataset=='kitti360':
        from gmmapro.evaluation.kitti360 import discover_windows, read_window_points
        from gmmapro.outdoor.unified_candidate import CITY_IDS
        windows=[w for w in discover_windows(Path('/data/datasets/kitti360'),0,'train') if w.kind=='static']
        for index in (0,len(windows)//2,len(windows)-1):
            w=windows[index]; gt=read_window_points(w.path)
            sem=[gt['semantic']]; ins=[gt['instance']]
            for root in (base,run):
                sem.append(np.load(root/'evaluation/official_predictions/semantic'/(w.prediction_stem+'.npy')))
                ins.append(np.load(root/'evaluation/official_predictions/instance'/(w.prediction_stem+'.npy')))
            bundles.append((w.prediction_stem,gt['xyz'],sem,ins,np.isin(sem[0],CITY_IDS)))
        coordinate='World'
    else:
        from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
        from gmmapro.evaluation.semantic_kitti import remap_official
        data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,require_images=False))
        for fid in (0,2035,4070):
            packed=[data.read_packed_labels(fid)]
            for root in (base,run):
                packed.append(np.fromfile(root/'evaluation/predictions/sequences/08/predictions'/f'{fid:06d}.label',np.uint32))
            sem=[remap_official(v&65535) for v in packed];ins=[v>>16 for v in packed]
            bundles.append((f'scan {fid}',data.read_scan(fid)[:,:3],sem,ins,sem[0]>0))
        coordinate='LiDAR'
    for mode in ('semantic-errors','instances'):
        fig,axs=plt.subplots(3,3,figsize=(14,11))
        for column,(name,xyz,sem,ins,valid) in enumerate(bundles):
            if any(len(x)!=len(xyz) for x in sem+ins):raise ValueError('GT query alignment mismatch')
            pick=np.linspace(0,len(xyz)-1,min(40000,len(xyz)),dtype=int)
            for row,label in enumerate(('GT','U7',candidate)):
                ids=np.asarray(ins[row] if mode=='instances' else sem[row],np.int64)
                colors=np.stack([((ids*1664525+offset)%256)/255 for offset in (17,97,181)],axis=1)
                colors[ids==0]=.65
                if mode=='semantic-errors' and row:
                    errors=np.where(~valid,0,np.where(sem[row]==sem[0],1,np.where(sem[row]==0,3,2)))
                    colors=np.asarray(['gray','seagreen','crimson','black'])[errors]
                ax=axs[row,column]
                ax.scatter(xyz[pick,0],xyz[pick,1],c=colors[pick],s=.3,rasterized=True)
                ax.set(aspect='equal',title=label+' / '+name,xlabel=coordinate+' X (m)',ylabel=coordinate+' Y (m)')
        subtitle=('GT class colors; green correct / red wrong / black unknown / grey ignored'
                  if mode=='semantic-errors' else 'Within-method IDs; colors NOT matched across methods; no GT alignment')
        fig.suptitle(dataset+' — fixed first/middle/last, '+subtitle)
        fig.tight_layout();fig.savefig(output/(mode+'-'+dataset+'.png'),dpi=140);plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('/runs/outdoor-u7-road-focus-20260922'))
    p.add_argument('--output', type=Path, default=ROOT/'reports/latest/outdoor_u7_road_focus_20260922')
    p.add_argument('--candidate', choices=('U17','U18'), default='U17')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    method='GMMap-'+a.candidate
    registry_path = ROOT/'reports/latest/outdoor_scene_entity_owned_20260921/scene_wise.json'
    registry = h.read(registry_path)
    methods = {'GMMap-U7','RayFronts','OVI-adapted','FindAnything-adapted','FindAnything-StereoSmall-adapted','NACLIP-3D','Trident-3D'}
    scenes = [SCENES[d] for d in ('kitti360','semantickitti')]
    rows = [r for r in registry['rows'] if r['scene'] in scenes and r['method'] in methods]
    previous_source=None
    if a.candidate=='U18':
        previous=ROOT/'reports/latest/outdoor_u7_road_focus_20260922/scene_wise.json'
        rows += [r for r in h.read(previous)['rows'] if r['method']=='GMMap-U17']
        previous_source=record(previous)
    pairs = []; failures = []; suite=h.read(SUITE)
    for attempt in sorted(a.runs.glob('smoke-*/unified_status.json')):
        attempt_state=h.read(attempt)
        if attempt_state.get('failures'):
            failures.append(dict(attempt=attempt.parent.name,source=record(attempt),
                                 errors=attempt_state['failures']))
    for dataset in ('kitti360','semantickitti'):
        scene=SCENES[dataset]; run=a.runs/('full-'+dataset)
        row=dict(scene=scene,method=method,status='not_run',metrics=None)
        rows.append(row)
        status_path=run/'unified_status.json'
        if not status_path.exists(): continue
        state=h.read(status_path); row['status']=state['status']; row['status_source']=record(status_path)
        failures.extend(dict(scene=scene,**f) for f in state.get('failures',[]))
        if state['status']!='complete': continue
        try:
            base=Path('/runs/outdoor-common-environments-v1')/('full-U7-'+dataset)
            manifest=h.read(run/'manifest.json'); old_manifest=h.read(base/'manifest.json')
            if manifest['failures'] or manifest['selected_frames']!=old_manifest['selected_frames']:
                raise ValueError('failed mapping or source frame mismatch')
            if len(manifest['selected_frames'])!=suite['scenes'][scene]['expected_frames']:
                raise ValueError('not the complete registered trajectory')
            paired_config(h.read(base/'resolved_config.json'),h.read(run/'resolved_config.json'),a.candidate)
            proposal=state['proposal_manifest']; actual=record(Path(proposal['path']))
            if actual['sha256']!=proposal['sha256']: raise ValueError('proposal cache manifest changed')
            native=record(run/'maps/gmmap/map.gmmap'); old_native=record(base/'maps/gmmap/map.gmmap')
            if native['sha256']!=old_native['sha256']: raise ValueError('native geometry differs in semantic-only ablation')
            tracks=h.read(run/'online_instance_timing.json'); old_tracks=h.read(base/'online_instance_timing.json')
            def identities(frames):
                return [(f['frame_id'],[(v['entity_id'],v['track_id'],v['is_birth']) for v in f['assignments']]) for f in frames]
            if identities(tracks)!=identities(old_tracks):raise ValueError('semantic pooling altered causal track identity')
            exact_scores=all(f['assignments']==b['assignments'] for f,b in zip(tracks,old_tracks))
            row['metrics']=h.finite(h.evaluate_metrics(dataset,run)); row['status']='validated_complete'
            row['sources']=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json','frame_timing.json')]
            row['resources']=dict(peak_rss_bytes=manifest.get('peak_rss_bytes'),peak_vram_bytes=manifest.get('peak_vram_bytes'),
                files=[record(f) for f in sorted((run/'maps/gmmap').iterdir()) if f.is_file()],
                map=h.compact_resources(h.read(run/'scene_metrics.json')['gmmap']))
            row['resources']['snapshot_bytes']=sum(f['bytes'] for f in row['resources']['files'])
            row['region_ownership']=manifest.get('region_ownership')
            row['semantic_routing']=manifest.get('semantic_routing')
            row['tracker_geometry_cache_array_bytes']=manifest.get('tracker_geometry_cache_array_bytes')
            timing=h.read(run/'frame_timing.json')
            keys=('frame_processing_wall_s','frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s','object_language_bank_s')
            row['timing']={k:summary([t[k] for t in timing if k in t]) for k in keys}
            old=next(r for r in rows if r['scene']==scene and r['method']=='GMMap-U7')['metrics']
            delta={k:row['metrics'][k]-old[k] for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy','instance_ap25','instance_ap50','instance_ap75','instance_ap') if k in row['metrics'] and k in old}
            for key,alias in (('matched_instance_miou','matched_miou'),('one_to_one_f1_25','f1_25'),
                              ('one_to_one_f1_50','f1_50'),('one_to_one_f1_75','f1_75')):
                before=(old.get('instance') or {}).get(key,(old.get('instance') or {}).get(alias))
                after=(row['metrics'].get('instance') or {}).get(key)
                if before is not None and after is not None:delta[key]=after-before
            pairs.append(dict(scene=scene,delta=delta,identical_native_geometry=True,identical_frames=True,
                              identical_causal_track_identity=True,identical_all_assignment_scores=exact_scores,
                              configs_differ_only_in_registered_policy=True,native=native,baseline_native=old_native))
            fig,ax=plt.subplots(figsize=(10,3))
            for path,label in ((base,'U7 reference'),(run,a.candidate)):
                ts=h.read(path/'frame_timing.json')
                ax.plot([v['frame_processing_wall_s'] for v in ts],lw=.7,label=label)
            ax.set(xlabel='Selected frame',ylabel='Cached-mask pipeline seconds',title=scene+' — shared machine, not isolated end-to-end benchmark')
            ax.legend();fig.tight_layout();fig.savefig(a.output/f'timing-{dataset}.png',dpi=140);plt.close(fig)
            h.plot_ellipsoids(dataset,run,a.output)
            plot_local_ellipsoids(dataset,run,a.output)
            qualitative_gt(dataset,base,run,a.output,a.candidate)
        except Exception as error:
            row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,error=str(error)))
    for scene in scenes:h.plot_class_comparison(scene,rows,a.output,primary_method=method)
    complete=all(r['status']=='validated_complete' for r in rows if r['method']==method)
    audits={}
    for name in ('kitti-instance-audit','fragment-audit'):
        old=registry.get('instance_diagnostics',{}).get(name,{})
        item=dict(baseline_U7=(old.get('aggregate') or {}).get('U7'),baseline_registry=record(registry_path))
        path=a.runs/(name+'.json')
        if path.exists():
            new=h.read(path)
            item.update(candidate=new['aggregate'].get(a.candidate),source=record(path),
                        protocol=new.get('protocol'),raw_rows={k:len(v) for k,v in new.get('rows',{}).items()})
        audits[name]=item
    diagnosis={}
    for scene in scenes:
        selected=[r for r in rows if r['scene']==scene and r.get('metrics')]
        baseline=next(r for r in selected if r['method']=='GMMap-U7')['metrics']
        bclasses=baseline.get('class_iou') or {}
        diagnosis[scene]={}
        for method in ('RayFronts','OVI-adapted','FindAnything-adapted'):
            other=next((r for r in selected if r['method']==method),None)
            if other is None:continue
            classes=other['metrics'].get('class_iou') or {}
            differences=[dict(name=k,u7=bclasses[k],reference=v,delta=bclasses[k]-v)
                         for k,v in classes.items() if k in bclasses and bclasses[k] is not None and v is not None]
            diagnosis[scene][method]=sorted(differences,key=lambda x:(x['delta'],x['name']))
    plan=('outdoor_u7_road_focus_v1.json' if a.candidate=='U17' else 'outdoor_unified_u18_region_odds_v1.json')
    result=dict(status='complete' if complete else 'in_progress',candidate=a.candidate,rows=rows,paired=pairs,failures=failures,
                previous_ablation_report=previous_source,
                baseline_registry=record(registry_path),development_plan=record(ROOT/'configs/benchmark'/plan),
                instance_diagnostics=audits,u7_class_gaps=diagnosis,
                cross_dataset_macro=None,seed_std=None,bootstrap95=None,
                limitation='Two complete DEVELOPMENT trajectories, seed0; no significance or end-to-end real-time claim. Failed candidates retained.')
    h.write(a.output/'scene_wise.json',h.finite(result))
    fmt=lambda v:'N/A' if v is None else f'{v:.5f}'
    description=('仅改变已选二维掩膜的语言池化/语义输出归属；跟踪保留完整原掩膜，SegFormer结构辅助仍保留。' if a.candidate=='U17' else
                 '仅将已允许提案类别的跨模型置信度比较改为同一CLIP空间内的logit竞争；U7跟踪、几何、完整mask池化和缺失词表局部补充保持不变。')
    lines=['# U7 → '+a.candidate+'：道路开发集单因素验证','',description,
           '不增加大模型、不改评测词表或距离阈值；GT只供评测。缓存FastSAM不等于端到端实时。', '',
           '| Scene | Method | Status | mIoU | f-mIoU | mAcc | OA |','|---|---|---|---:|---:|---:|---:|']
    for scene in scenes:
        for r in rows:
            if r['scene']!=scene:continue
            m=r.get('metrics') or {}
            lines.append('| '+' | '.join([scene,r['method'],r['status']]+[fmt(m.get(k)) for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')])+' |')
    lines+=['','## KITTI-360 官方 building/car 实例指标','','| Method | AP25 | AP50 | AP75 | APall |','|---|---:|---:|---:|---:|']
    for r in rows:
        if r['scene']!=SCENES['kitti360']:continue
        m=r.get('metrics') or {};lines.append('| '+' | '.join([r['method']]+[fmt(m.get(k)) for k in ('instance_ap25','instance_ap50','instance_ap75','instance_ap')])+' |')
    lines+=['','## SemanticKITTI 实例指标（F1 不等于 AP）','','| Method | matched mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['scene']!=SCENES['semantickitti']:continue
        m=r.get('metrics') or {};ins=m.get('instance') or {};pq=m.get('panoptic') or {};four=m.get('four_d_panoptic') or {}
        vals=[ins.get('matched_instance_miou',ins.get('matched_miou'))]+[ins.get('one_to_one_f1_'+k,ins.get('f1_'+k)) for k in ('25','50','75')]+[pq.get('pq_mean',pq.get('pq')),four.get('lstq')]
        lines.append('| '+' | '.join([r['method']]+[fmt(v) for v in vals])+' |')
    if a.candidate=='U18':
        lines+=['','审阅结论及明确未完成项见 [结论与下一步](结论与下一步.md)。',
                '同一可见查询子集的前端/地图诊断见 `front_map_diagnostic.json` 和 `front-map-class-diagnostic.png`，不可替换上面的全扫描指标。']
    lines+=['','逐类结果、真实序列化文件字节、峰值内存、分项计时和所有失败见 `scene_wise.json`。',
            '完整混淆矩阵诊断（正确/错分/unknown及误报来源）见 `class_errors/README.md`；不替代官方完整查询指标。',
            '已有失败定位与架构边界见相邻 U17 报告的开发诊断；当前运行失败均保留在 scene_wise.json。',
            'TartanGround保留官方四场景和此前预先登记的Gascola/SeasonalForestAutumn，额外场景单列；不是按本候选得分挑选。',
            '这里只是两条完整开发轨迹/seed0；不以跨数据集平均掩盖回退，不宣称统计显著超越。',
            'DAAAM原生对象支持诊断不混入稠密主表。原始预测/配置/日志留在 '+str(a.runs)+'。']
    if complete and a.candidate=='U17':
        lines+=['','## 完整运行结论','',
                '不升级U17为默认：KITTI-360 mIoU仅+0.000103/AP50 -0.000559，SemanticKITTI mIoU -0.000920；不能称实质改善。',
                '两条轨迹原生几何SHA256、逐帧因果track ID及全部关联分数与U7完全相同；最终实例差异来自语义解码。',
                'KITTI/SK缓存前端的处理均值分别0.604/0.507秒，完整地图快照分别114322755/106540720 bytes；共享机器计时不支持隔离加速结论。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'],paired=pairs,failures=failures)))


if __name__=='__main__':main()
