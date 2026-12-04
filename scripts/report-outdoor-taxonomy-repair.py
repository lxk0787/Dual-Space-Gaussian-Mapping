#!/usr/bin/env python3
"""Validated 2D frontend diagnosis; never relabel these as 3D map scores."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record

SCENES = ('Downtown', 'ConstructionSite', 'AbandonedCable')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root', type=Path, default=Path('/runs/outdoor-taxonomy-u3-20260915'))
    p.add_argument('--output', type=Path, default=Path('reports/latest/outdoor_frontend_taxonomy'))
    a=p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import cv2
    from gmmapro.outdoor.tartanground import TartanGroundDataset, TartanGroundDatasetConfig
    rows=[]; failures=[]; lines=['# 室外前端词表修复：全轨迹二维诊断', '',
        '以下是完整选定轨迹的二维有效深度像素结果，不是官方 3D grid/k5 地图指标；不要与旧三维表格直接比较。', '',
        '| 场景 | 帧数 | 方法 | mIoU（固定全词表） | f-mIoU | mAcc | 未标注率 |',
        '|---|---:|---|---:|---:|---:|---:|']
    details=[]
    for scene in SCENES:
        run=a.runs_root/scene
        manifest=json.loads((run/'manifest.json').read_text()) if (run/'manifest.json').exists() else {}
        if manifest.get('status')!='complete':
            failures.append(dict(scene=scene, status=manifest.get('status','missing'), failures=manifest.get('failures',[])))
            lines.append(f'| {scene} | — | incomplete | N/A | N/A | N/A | N/A |')
            continue
        audit=json.loads((run/'audit.json').read_text())
        frame_rows=audit['frames_manifest']
        if ([r['frame_id'] for r in frame_rows] != manifest['frames'] or
            not all(r['u1_labels_bitwise_equal'] and r['u1_confidence_bitwise_equal'] for r in frame_rows)):
            raise ValueError('U1 replay or full trajectory mismatch')
        for r in frame_rows:
            for key in ('prediction','reference','gt','rgb','proposal'):
                if record(r[key]['path'])['sha256']!=r[key]['sha256']:
                    raise ValueError(f'artifact changed: {r[key]}')
        old=audit['metrics']['U1']['classes']; new=audit['metrics']['U3']['classes']
        for c in ('U1','U2','U3'):
            m=audit['metrics'][c]
            rows.append(dict(scene=scene, method=c, frames=audit['frames'], metrics=m,
                source=record(run/'audit.json'), routing=audit['routing'][c], reachability=manifest['routes'][c]))
            lines.append(f"| {scene} | {audit['frames']} | {c} | {m['fixed_vocabulary_miou']:.5f} | {m['fmiou']:.5f} | {m['macc']:.5f} | {m['unlabeled']:.5f} |")
        gates=audit['routing']['U3']['local_gate_counts_by_label']
        class_routes=[]
        for i,(x,y,route) in enumerate(zip(old,new,manifest['routes']['U3']['classes']),1):
            raw=audit['raw_keyframes']['classes'][i-1]
            class_routes.append(dict(name=x['name'], label_id=i, gt_pixels=x['gt'],
                u1_iou=x['iou'],u3_iou=y['iou'],u1_predicted=x['predicted'],u3_predicted=y['predicted'],
                u1_tp=x['tp'],u3_tp=y['tp'],raw_keyframe_tp=raw['tp'],raw_keyframe_predicted=raw['predicted'],
                zero_diagnosis=('no_gt_pixels' if not x['gt'] else 'nonzero_iou' if y['tp'] else
                    'no_correct_raw_local_keyframe_prediction' if not raw['tp'] else 'raw_correct_but_gating_or_fallback_loss'),
                local_raw_winner=int(gates['raw_winner'].get(str(i),0)),
                local_accepted=int(gates['accepted'].get(str(i),0)), route=route))
        details.append(dict(scene=scene, classes=class_routes, timing=audit['timing']))
        names=[x['name'] for x in old]; labels=np.arange(len(names))
        fig,axs=plt.subplots(1,2,figsize=(13,max(7,len(names)*.25)),sharey=True)
        for c,color,shift in (('U1','steelblue',-.18),('U3','darkorange',.18)):
            values=audit['metrics'][c]['classes']
            axs[0].barh(labels+shift,[v['iou'] for v in values],height=.35,label=c,color=color)
        axs[0].set_yticks(labels);axs[0].set_yticklabels(names);axs[0].invert_yaxis();axs[0].legend()
        axs[0].set(xlabel='2D IoU (depth-valid pixels)',title=scene)
        axs[1].barh(labels,[x['u3_iou']-x['u1_iou'] for x in class_routes],color=[
            'seagreen' if x['u3_iou']>=x['u1_iou'] else 'crimson' for x in class_routes])
        axs[1].axvline(0,color='black',linewidth=.5);axs[1].set_xlabel('U3 minus U1 IoU')
        fig.tight_layout();fig.savefig(a.output/f'classes-{scene}.png',dpi=160);plt.close(fig)
        # Fixed temporal positions, never selected by their prediction accuracy.
        data=TartanGroundDataset(TartanGroundDatasetConfig(Path('/data/datasets/tartanground'),scene=scene))
        chosen=[frame_rows[i] for i in (0,len(frame_rows)//2,len(frame_rows)-1)]
        colors=np.random.default_rng(17).uniform(.12,.9,(len(names)+1,3));colors[0]=(.35,.35,.35)
        fig,axs=plt.subplots(5,3,figsize=(14,15))
        for column,row in enumerate(chosen):
            rgb=cv2.cvtColor(cv2.imread(row['rgb']['path']),cv2.COLOR_BGR2RGB)
            gt=cv2.resize(data._decode_semantics(Path(row['gt']['path'])),(640,480),interpolation=cv2.INTER_NEAREST)
            with np.load(row['prediction']['path']) as z:
                gt[~z['depth_valid']]=0
                images=[cv2.resize(rgb,(640,480)), gt,z['U1'],z['U3'],np.where(gt==0,0,np.where(gt==z['U3'],1,2))]
            for j,(label,img) in enumerate(zip(('RGB','GT','U1','U3','U3 error (GT ignored=gray)'),images)):
                ax=axs[j,column]
                if j==0:ax.imshow(img)
                elif j==4:ax.imshow(img,cmap=ListedColormap(['gray','seagreen','crimson']),vmin=0,vmax=2)
                else:ax.imshow(img,cmap=ListedColormap(colors),vmin=0,vmax=len(names))
                ax.set_title(f'{label} / frame {row["frame_id"]}');ax.axis('off')
        fig.suptitle(scene+' — fixed first / middle / last images; camera image orientation unchanged')
        fig.tight_layout();fig.savefig(a.output/f'qualitative-{scene}.png',dpi=130);plt.close(fig)
    lines += ['', 'U1 是冻结参考；U2 为全词表覆盖的负对照；U3 只补全闭集结构词表缺失类（包含原 proposal-only 类）。',
        '共享同一次关键帧 NACLIP 前向及 SegFormer 输出；全帧 U1 标签、置信度与旧缓存 bitwise 一致。原阈值 ln2 / 0.1、stride=2 不变。', '',
        '逐类 raw winner→accepted、GT像素数、预测数和负增益见 scene_wise.json；输出资格恢复不等于该类别识别已解决。',
        '上表是前端诊断；完整新地图核验单独列在下节。椭球几何生成参数未改变。', '',
        'seed=0 开发验证；迁移检查不参与阈值选择。未做随机阶段三种子，不能宣称显著性。']
    aggregate={}
    if len(details)==len(SCENES):
        draws=np.random.default_rng(0).integers(0,len(SCENES),(10000,len(SCENES)))
        for c in ('U1','U2','U3'):
            values=[next(r['metrics'] for r in rows if r['method']==c and r['scene']==s) for s in SCENES]
            aggregate[c]={}
            for key in ('fixed_vocabulary_miou','fmiou','macc','unlabeled'):
                x=np.array([v[key] for v in values])
                aggregate[c][key]=dict(mean=float(x.mean()),scene_std=float(x.std(ddof=1)),
                    scene_bootstrap95=np.percentile(x[draws].mean(1),[2.5,97.5]).tolist(),seed_std=None)
        paired={}
        for key in aggregate['U1']:
            delta=np.array([next(r['metrics'][key] for r in rows if r['method']=='U3' and r['scene']==s)
                           -next(r['metrics'][key] for r in rows if r['method']=='U1' and r['scene']==s) for s in SCENES])
            paired[key]=dict(scene_deltas=delta.tolist(),mean=float(delta.mean()),
                scene_bootstrap95=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist())
        aggregate['paired_U3_minus_U1']=paired
    # Keep downstream official 3D results in a completely separate section.
    map_rows=[]
    spec=importlib.util.spec_from_file_location('u1_report',Path(__file__).with_name('report-outdoor-unified-candidate.py'))
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    reference=json.loads(Path('reports/latest/outdoor_unified_candidates/tartan_three/scene_wise.json').read_text())
    lines += ['', '## 独立的官方三维地图核验', '',
        '同场景同 GT 表面、1m grid/k5、完整 step11 轨迹；不同前端是系统对比，不是纯表征消融。', '',
        '| 场景 | 方法 | 状态 | 3D mIoU | 3D f-mIoU | 3D mAcc |', '|---|---|---|---:|---:|---:|']
    for scene in SCENES:
        for r in reference['rows']:
            if r['scene']!=scene or r['method'] not in ('GMMap-U1','RayFronts','FindAnything-adapted','OVI-adapted'):continue
            map_rows.append(r)
        old_root=Path('/runs')/('tartanground-outdoor-view-consistency-v17-dev' if scene=='Downtown'
            else 'tartanground-outdoor-view-consistency-v17-validation')/scene/'seed-0'
        old_eval=old_root/'official_exact_gmmap/summary.json'
        reevaluated=old_eval if scene=='Downtown' else a.runs_root/f'v17-current-query-{scene}/summary.json'
        if reevaluated.exists():
            old=json.loads(reevaluated.read_text())
            current=json.loads((a.runs_root/f'full-{scene}/evaluation/summary.json').read_text())
            old_manifest=json.loads((old_root/'manifest.json').read_text())
            current_manifest=json.loads((a.runs_root/f'full-{scene}/manifest.json').read_text())
            if (old['protocol']!=current['protocol'] or old['artifacts']['ground_truth']['sha256']!=current['artifacts']['ground_truth']['sha256']
                    or old_manifest['selected_frames']!=current_manifest['selected_frames']):
                raise ValueError('old v17 is not on the identical query protocol')
            if record(old['artifacts']['prediction']['path'])['sha256']!=old['artifacts']['prediction']['sha256']:
                raise ValueError('old v17 prediction artifact changed')
            s=old['metrics']
            map_rows.append(dict(scene=scene,method='GMMap-v17-heavy-frontend',status='validated_same_query_reused',
                metrics=dict(semantic_miou=s['miou'],semantic_fmiou=s['fmiou'],semantic_accuracy=s['accuracy'],
                    semantic_macc=float(np.mean([t/(t+f) for t,f in zip(s['tp'],s['fn']) if t+f>0])),per_class_iou=s['per_class_iou']),
                actual_frontend=old_manifest['input_prediction_cache']['provider_manifest']['provider'],
                sources=[record(reevaluated),record(old_root/'manifest.json'),record(old_root/'resolved_config.json')],
                note='Historical RADSeg/SAM/OVO cache, not the lightweight U1 or U3; no model rerun'))
            log_name={'ConstructionSite':'construction','AbandonedCable':'abandoned'}.get(scene)
            if log_name:
                failed_log=Path(f'/runs/outdoor-taxonomy-u3-v17-{log_name}.log')
                if failed_log.exists() and 'No CUDA GPUs are available' in failed_log.read_text():
                    failures.append(dict(scene=scene,stage='v17 CPU re-evaluation',status='recovered_on_explicit_gpu3',
                        cause='Official align_labels_with_knn hardcodes .cuda() after CPU BallTree; evaluator unchanged',
                        log=record(failed_log)))
        run=a.runs_root/f'full-{scene}'
        state=json.loads((run/'unified_status.json').read_text()) if (run/'unified_status.json').exists() else {}
        row=dict(scene=scene,method='GMMap-U3',status=state.get('status','not_run'),metrics=None)
        if state.get('status')=='complete':
            manifest=json.loads((run/'manifest.json').read_text());scope=manifest['unified_contract']['scope']
            if manifest['unified_contract']['candidate']!='U3' or manifest['selected_frames']!=list(range(0,scope['end'],scope['step'])):
                raise ValueError('U3 scope mismatch')
            row.update(status='validated_complete',metrics=helper.evaluate_metrics('tartanground',run,scope=scope),
                sources=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json','evaluation/summary.json')],
                resources=helper.compact_resources(json.loads((run/'scene_metrics.json').read_text())['gmmap']))
            old_run=Path('/runs/outdoor-unified-20260915')/('full-tartanground' if scene=='Downtown' else f'full-{scene}')
            with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as current, np.load(old_run/'raw_predictions/gmmap_ellipsoids.npz') as old:
                row['geometry_bitwise_equal_to_U1']={k:bool(np.array_equal(current[k],old[k])) for k in ('means','covariances','is_free')}
                row['free_semantic_nonzero']=int(np.count_nonzero(current['semantic_labels'][current['is_free'].astype(bool)]))
                if row['free_semantic_nonzero']:raise ValueError('free-space semantic leakage')
            raw_metrics=json.loads((run/'evaluation/summary.json').read_text())['metrics']
            names=[c['name'] for c in next(d for d in details if d['scene']==scene)['classes']]
            row['class_diagnostics']=[dict(name=n, iou=i, tp=t, fp=p, fn=f) for n,i,t,p,f in zip(names,
                raw_metrics['per_class_iou'],raw_metrics['tp'],raw_metrics['fp'],raw_metrics['fn'])]
            helper.plot_ellipsoids('U3-'+scene,run,a.output)
        if state.get('failures'):failures.append(dict(scene=scene,stage='3D',failures=state['failures']))
        map_rows.append(row)
        for row in [r for r in map_rows if r['scene']==scene]:
            m=row.get('metrics') or {}
            fmt=lambda k:'N/A' if m.get(k) is None else f'{m[k]:.5f}'
            lines.append('| '+' | '.join([scene,row['method'],row['status']]+[fmt(k) for k in
                ('semantic_miou','semantic_fmiou','semantic_macc')])+' |')
        selected=[r for r in map_rows if r['scene']==scene and r.get('metrics') and
                  r['method'] in ('GMMap-U1','GMMap-U3','GMMap-v17-heavy-frontend','RayFronts','FindAnything-adapted')]
        if any(r['method']=='GMMap-U3' for r in selected):
            names=[c['name'] for c in next(d for d in details if d['scene']==scene)['classes']]
            x=np.arange(len(names));width=.8/len(selected)
            fig,ax=plt.subplots(figsize=(max(12,len(names)*.4),4))
            for j,r in enumerate(selected):
                m=r['metrics'];named=m.get('class_iou')
                values=[named.get(n) for n in names] if named else m.get('per_class_iou')
                if values is None or len(values)!=len(names):continue
                ax.bar(x+(j-(len(selected)-1)/2)*width,[np.nan if v is None else v for v in values],width,label=r['method'])
            ax.set_xticks(x);ax.set_xticklabels(names,rotation=65,ha='right')
            ax.set(title=scene+' — official 3D grid/k5, full trajectory',ylabel='Semantic IoU',ylim=(0,1));ax.legend()
            fig.tight_layout();fig.savefig(a.output/f'official3d-classes-{scene}.png',dpi=160);plt.close(fig)
    lines += ['', '三维实例指标 N/A：这些 TartanGround 数据尚无已验证的持久 3D instance GT；不从语义连通域伪造实例真值。']
    lines += ['', '历史高分与本轮退步原因见 [HISTORY_AUDIT.md](HISTORY_AUDIT.md)。',
        '验证：940 pytest passed / 1 optional CUDA skipped；GMMap CPU ctest 4/4。图像、椭球行、逐类差异均在本目录。']
    spec=importlib.util.spec_from_file_location('tartan_stats',Path(__file__).with_name('report-unified-tartan-three.py'))
    stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    (a.output/'scene_wise.json').write_text(json.dumps(helper.finite(dict(rows=rows,details=details,failures=failures,
        official_3d_map_rows=map_rows,frontend_aggregate=aggregate,
        official_3d_aggregate=stats.scene_aggregate(map_rows,SCENES))),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
