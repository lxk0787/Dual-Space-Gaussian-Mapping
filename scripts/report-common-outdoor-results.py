#!/usr/bin/env python3
"""Validate common-scene transfers and retain the three-dataset references."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import yaml

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def module(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def scalar_metrics(s,names):
    return dict(semantic_miou=s['miou'],semantic_fmiou=s['fmiou'],semantic_accuracy=s['accuracy'],
        semantic_macc=float(np.mean([t/(t+f) for t,f in zip(s['tp'],s['fn']) if t+f>0])),
        class_iou=dict(zip(names,s['per_class_iou'])),
        class_counts={n:dict(tp=t,fp=p,fn=f) for n,t,p,f in zip(names,s['tp'],s['fp'],s['fn'])},instance=None)


def front_audit(run,data):
    """Saved predictions only. GT is consumed exclusively for diagnosis."""
    import cv2
    classes=len(data.class_names)
    cms={name:np.zeros((classes,classes),np.int64) for name in ('all','keyframes','skipped_keyframes')}
    for index,fid in enumerate(data.selected_indices()):
        with np.load(run/'frozen_predictions'/f'{fid:06d}.npz') as z:pred=z['labels']
        gt=cv2.resize(data._decode_semantics(data._image_path(fid,'seg','_seg.png')),(640,480),interpolation=cv2.INTER_NEAREST)
        depth=cv2.resize(data._decode_depth(data._image_path(fid,'depth','_depth.png')),(640,480),interpolation=cv2.INTER_NEAREST)
        keep=(gt>0)&np.isfinite(depth)&(depth>0)&(depth<=100)
        cm=np.bincount(gt[keep].astype(np.int64)*classes+pred[keep],minlength=classes**2).reshape(classes,classes)
        cms['all']+=cm;cms['keyframes' if index%2==0 else 'skipped_keyframes']+=cm
    result={}
    for name,cm in cms.items():
        tp=cm.diagonal()[1:];gt=cm.sum(1)[1:];pred=cm.sum(0)[1:];union=gt+pred-tp
        iou=np.divide(tp,union,out=np.zeros_like(tp,dtype=float),where=union>0)
        result[name]=dict(protocol='2D depth-valid diagnosis, NOT official 3D map metrics',
            fixed_vocab_miou=float(iou.mean()),fmiou=float(np.dot(iou,gt)/max(gt.sum(),1)),
            accuracy=float(tp.sum()/max(gt.sum(),1)),unlabeled=float(cm[1:,0].sum()/max(gt.sum(),1)),
            confusion=cm.tolist(),class_names=list(data.class_names),
            classes=[dict(name=n,tp=int(t),gt=int(g),predicted=int(p),iou=float(i))
                     for n,t,g,p,i in zip(data.class_names[1:],tp,gt,pred,iou)])
    return result


def plot_comparison(scene,runs,output,plt,names):
    """Display exactly the evaluator's saved aligned vectors, including baselines."""
    import torch
    aligned={}
    for method,directory in (('GMMap U3',runs/f'full-U3-{scene}/evaluation'),
            ('OVI adapted',runs/f'ovi-evaluation-{scene}'),
            ('FindAnything adapted',runs/f'findanything-{scene}-evaluation')):
        f=directory/'official_aligned_prediction.npz'
        if not f.exists():return
        with np.load(f) as z:
            aligned[method]=z['prediction'].copy()
            if 'xyz' not in locals():xyz=z['xyz'].copy();gt=z['ground_truth'].copy()
            else:
                np.testing.assert_array_equal(xyz,z['xyz']);np.testing.assert_array_equal(gt,z['ground_truth'])
    ray=torch.load(runs/f'rayfronts-{scene}/raw_prediction.pt',map_location='cpu')
    np.testing.assert_array_equal(ray['semseg_pred_xyz'].numpy(),xyz)
    aligned['RayFronts']=ray['semseg_pred_index'].numpy()
    sample=np.linspace(0,len(gt)-1,min(60000,len(gt))).astype(int)
    colors=np.random.default_rng(17).uniform(.12,.9,(len(names)+1,3));colors[0]=.65
    fig,axs=plt.subplots(5,2,figsize=(10,17),sharex=True,sharey=True)
    for row,(method,pred) in enumerate([('GT',gt)]+[(m,aligned[m]) for m in ('GMMap U3','RayFronts','OVI adapted','FindAnything adapted')]):
        errors=np.where(gt==0,0,np.where(gt==pred,1,2))
        for col,point_colors in enumerate((colors[pred[sample]],np.array(['gray','seagreen','crimson'])[errors[sample]])):
            ax=axs[row,col];ax.scatter(xyz[sample,0],xyz[sample,2],c=point_colors,s=.3,rasterized=True)
            ax.set(aspect='equal',title=method+(' semantics' if col==0 else ' error(red)/correct(green)'),ylabel='World Z (m)')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=colors[i+1],label=n) for i,n in enumerate(names)],loc='lower center',ncol=4)
    fig.suptitle(scene+' — identical GT query positions, fixed deterministic visualization subset')
    fig.tight_layout(rect=(0,.045,1,.98));fig.savefig(output/f'all-methods-{scene}.png',dpi=150);plt.close(fig)


def mode_lifecycle(run,names):
    reason_names={1:'native_parent_removed',2:'outside_fused_parent_support',3:'class_pruned_from_parent_top_k',4:'tentative_window_expired',5:'budget_merge',255:'other_recorded_reason'}
    with np.load(run/'maps/gmmap/semantic_local_modes.npz') as z:
        def counts(mask):
            return {reason_names[int(k)]:int(v) for k,v in zip(*np.unique(z['rollback_reason_codes'][mask],return_counts=True))}
        all_rows=np.ones(len(z['rollback_reason_codes']),bool)
        classes=[]
        for label,name in enumerate(names,1):
            keep=z['class_ids']==label
            classes.append(dict(name=name,retained=int(keep.sum()),active=int((keep&(z['states']==1)).sum()),
                observations_at_least_8=int((keep&(z['observations']>=8)).sum()),
                rollback=counts(z['rollback_class_ids']==label)))
        return dict(classes=classes,rollback=counts(all_rows),
            qualification='Cumulative lifecycle events, not point error fractions; code mapping from serialized mode schema')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,default=ROOT/'configs/benchmark/outdoor_common_environments_v1.json')
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_common_environments')
    a=p.parse_args();cfg=read(a.suite);runs=Path(cfg['runs_root']);a.output.mkdir(parents=True,exist_ok=True)
    helper=module('common_report_helper','report-outdoor-unified-candidate.py')
    stats=module('common_scene_stats','report-unified-tartan-three.py')
    from gmmapro.outdoor.tartanground import TartanGroundDataset,TartanGroundDatasetConfig
    from matplotlib.colors import ListedColormap
    import cv2
    plt=helper.plt
    reference=ROOT/'reports/latest/outdoor_unified_candidates/u1_scene_wise.json'
    old=read(reference)['rows']
    rows=[dict(r,reused_registry=record(reference)) for r in old
          if not (r['scene']=='tartanground_Downtown_P0000' and r['method']=='GMMap-v17')]
    certificate=a.output/'kitti_reuse.json'
    if certificate.exists():
        proof=read(certificate)
        if proof['status']!='analytical_policy_equivalent_reuse':raise ValueError('invalid U3 KITTI reuse certificate')
        baseline=next(r for r in rows if r['scene']=='kitti360_0000' and r['method']=='GMMap-U1')
        rows.append(dict(baseline,method='GMMap-U3',status=proof['status'],equivalence_source=record(certificate),
                         qualification=proof['explanation']))
    skrun=runs/'full-U3-semantickitti';skstate=read(skrun/'unified_status.json') if (skrun/'unified_status.json').exists() else dict(status='not_started')
    skrow=dict(scene='semantickitti_08',dataset='SemanticKITTI',method='GMMap-U3',status=skstate['status'],metrics=None)
    if skstate['status']=='complete':
        manifest=read(skrun/'manifest.json')
        if manifest['selected_frames']!=list(range(4071)) or manifest['unified_contract']['candidate']!='U3' or manifest['failures']:raise ValueError('U3 SK full source contract invalid')
        skrow.update(status='validated_complete',metrics=helper.finite(helper.evaluate_metrics('semantickitti',skrun)),
            sources=[record(skrun/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json','evaluation/metrics.json')],
            resources=dict(peak_rss_bytes=manifest['peak_rss_bytes'],peak_vram_bytes=manifest['peak_vram_bytes'],
                wall_timing=manifest['wall_timing'],map=helper.compact_resources(read(skrun/'scene_metrics.json')['gmmap'])))
        helper.plot_ellipsoids('semantickitti',skrun,a.output)
        timing=read(skrun/'frame_timing.json');skrow['timing']={}
        for key in ('frame_processing_wall_s','gmmap_integration_s','segmentation_s','online_instance_s'):
            v=[r[key] for r in timing];skrow['timing'][key]=dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))
        fig,ax=plt.subplots(figsize=(10,3));ax.plot([r['frame_processing_wall_s'] for r in timing],lw=.6)
        ax.set(title='SemanticKITTI 08 U3: full 4071 frames, cached proposals',xlabel='Frame',ylabel='Seconds')
        fig.tight_layout();fig.savefig(a.output/'timing-semantickitti.png',dpi=160);plt.close(fig)
    rows.append(skrow)
    u7path=a.output/'u7_transfer.json'
    u7transfer=read(u7path) if u7path.exists() else None
    if u7transfer:rows.extend(u7transfer['rows'])
    taxonomy=ROOT/'reports/latest/outdoor_frontend_taxonomy/scene_wise.json'
    for r in read(taxonomy)['official_3d_map_rows']:
        if r['scene']=='Downtown' and r['method'] in ('GMMap-U3','GMMap-v17-heavy-frontend'):
            rows.append(dict(r,scene='tartanground_Downtown_P0000',reused_registry=record(taxonomy)))
    failures=[];details={};lanes=[]
    if u7transfer:failures.extend(u7transfer['failures'])
    first_sk=runs/'U3-semantickitti.log'
    if first_sk.exists():failures.append(dict(method='GMMap-U3',scene='semantickitti_08',
        reason='First launch referenced a nonexistent proposal cache; stopped before inference, retry uses validated existing cache',log=record(first_sk)))
    failures.extend(dict(scene='semantickitti_08',**f) for f in skstate.get('failures',[]))
    ovi_lane_path=runs/'ovi-lane-r2.json'
    ovi_lane=read(ovi_lane_path) if ovi_lane_path.exists() else dict(stages=[])
    for attempt in sorted(runs.glob('ovi-lane*.json')):
        failures.extend(dict(attempt=str(attempt),**f) for f in read(attempt).get('failures',[]))
    for scene,e in cfg['scenes'].items():
        lane_path=runs/f'lane-{scene}.json';lane=read(lane_path) if lane_path.exists() else dict(stages=[],status='missing')
        lanes.append(dict(scene=scene,status=lane['status'],source=record(lane_path) if lane_path.exists() else None))
        failures.extend(dict(scene=scene,**f) for f in lane.get('previous_failures',[])+lane.get('failures',[]))
        data=TartanGroundDataset(TartanGroundDatasetConfig(Path(cfg['prepared_root']),scene=scene,
            start=0,end=e['end'],step=11,max_depth_m=100))
        names=data.class_names[1:];ray=runs/f'rayfronts-{scene}'/'TartanAirDataset'/scene
        gt=ray/'semseg_gt.pt';expected=list(data.selected_indices())
        scene_rows=[]
        for method in ('RayFronts','GMMap-U3','FindAnything-adapted','OVI-adapted'):
            row=dict(scene=scene,dataset='TartanGround',method=method,status='pending',metrics=None,frames=len(expected))
            scene_rows.append(row)
            try:
                if method=='RayFronts':
                    stage=next((s for s in lane['stages'] if s['name']=='rayfronts'),None)
                    if not stage or stage['status']!='complete':continue
                    c=yaml.safe_load((ray/'cfg.yaml').read_text());d=c['dataset']
                    if (d['scene_name'],d['sequence'],d['frame_skip'],d['depth_cutoff'],c['k'])!=(scene,'P0000',10,100,5):raise ValueError('RayFronts protocol mismatch')
                    if c['classes_to_eval'] or c['classes_to_ignore']:raise ValueError('class filtering differs')
                    reported=re.findall(r'\[\s*(\d+)\]\s+miou=',Path(stage['log']['path']).read_text())
                    if not reported or int(reported[-1])!=len(expected):raise ValueError('RayFronts incomplete frames')
                    with (ray/'semseg_final_class_results.csv').open() as f:classes=list(csv.DictReader(f))
                    with (ray/'semseg_final_summary_results.csv').open() as f:s=next(csv.DictReader(f))
                    if [x['label'] for x in classes]!=list(names):raise ValueError('RayFronts query taxonomy mismatch')
                    m=dict(miou=float(s['miou']),fmiou=float(s['fmiou']),accuracy=float(s['acc']),
                        per_class_iou=[float(x['iou']) for x in classes],
                        **{key:[int(x[key]) for x in classes] for key in ('tp','fp','fn')})
                    row.update(status='validated_complete',metrics=scalar_metrics(m,names),seed=c['seed'],
                        sources=[record(ray/f) for f in ('cfg.yaml','semseg_final_summary_results.csv','semseg_final_class_results.csv','semseg_gt.pt')],
                        stage_wall_s=stage['wall_s'])
                elif method=='GMMap-U3':
                    run=runs/f'full-U3-{scene}'
                    state=read(run/'unified_status.json') if (run/'unified_status.json').exists() else {}
                    row['status']=state.get('status','pending')
                    if state.get('status')!='complete':continue
                    manifest=read(run/'manifest.json');contract=manifest['unified_contract']
                    if manifest['selected_frames']!=expected or contract['gt_in_mapping'] or contract['candidate']!='U3':raise ValueError('U3 source contract mismatch')
                    ev=read(run/'evaluation/summary.json')
                    if ev['artifacts']['ground_truth']['sha256']!=record(gt)['sha256'] or ev['protocol']!=dict(knn_k=5,voxel_m=1.):raise ValueError('U3 query mismatch')
                    if record(ev['artifacts']['prediction']['path'])['sha256']!=ev['artifacts']['prediction']['sha256']:raise ValueError('U3 prediction changed')
                    metrics=read(run/'scene_metrics.json')['gmmap']
                    row.update(status='validated_complete',metrics=scalar_metrics(ev['metrics'],names),seed=0,
                        sources=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json','evaluation/summary.json')],resources=helper.compact_resources(metrics))
                    timing=read(run/'frame_timing.json')
                    row['timing']={k:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))
                        for k in ('frame_processing_wall_s','frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s','object_language_bank_s')
                        for v in [[t[k] for t in timing if k in t]] if v}
                    proposals=read(runs/f'proposals-{scene}/manifest.json')
                    # processing_and_write_s already includes network_s.
                    row['timing']['fastsam_cached_generation']={k:float(np.mean([t[k] for t in proposals['frames']])) for k in ('network_s','processing_and_write_s')}
                    row['timing']['serial_cost_estimate_s_per_frame']=row['timing']['frame_processing_wall_s']['mean']+row['timing']['fastsam_cached_generation']['processing_and_write_s']
                    row['timing']['qualification']='sum of independently measured mapping and proposal creation averages, not an end-to-end online latency measurement'
                    with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as z:
                        if np.any(z['semantic_labels'][z['is_free'].astype(bool)]):raise ValueError('free semantic leakage')
                    details[scene]=dict(frontend=front_audit(run,data),mapping=helper.compact_resources(metrics['statistics']),mode_lifecycle=mode_lifecycle(run,names))
                    lifecycle=details[scene]['mode_lifecycle']
                    fig,axs=plt.subplots(1,2,figsize=(11,4))
                    reasons=list(lifecycle['rollback']);axs[0].bar(range(len(reasons)),[lifecycle['rollback'][k] for k in reasons])
                    axs[0].set_xticks(range(len(reasons)));axs[0].set_xticklabels(reasons,rotation=40,ha='right');axs[0].set_ylabel('Cumulative rolled-back modes')
                    x=np.arange(len(names));axs[1].bar(x-.2,[r['active'] for r in lifecycle['classes']],.4,label='active')
                    axs[1].bar(x+.2,[r['observations_at_least_8'] for r in lifecycle['classes']],.4,label='retained with >=8 observations')
                    axs[1].set_xticks(x);axs[1].set_xticklabels(names,rotation=40,ha='right');axs[1].legend(fontsize=7)
                    fig.suptitle(scene+' lifecycle: expiration is not necessarily native geometric deletion')
                    fig.tight_layout();fig.savefig(a.output/f'lifecycle-{scene}.png',dpi=160);plt.close(fig)
                    helper.plot_ellipsoids(scene,run,a.output)
                    stats.plot_surface_error(scene,run,a.output,plt,method='U3')
                    fig,ax=plt.subplots(figsize=(9,3))
                    for key in ('frame_processing_wall_s','gmmap_integration_s','segmentation_s'):
                        ax.plot([t.get(key,np.nan) for t in timing],label=key)
                    ax.set(xlabel='Selected frame',ylabel='Seconds',title=scene+' U3; FastSAM cache creation excluded');ax.legend(fontsize=7)
                    fig.tight_layout();fig.savefig(a.output/f'timing-{scene}.png',dpi=150);plt.close(fig)
                    fig,axs=plt.subplots(3,3,figsize=(12,9))
                    colors=np.random.default_rng(17).uniform(.12,.9,(len(names)+1,3));colors[0]=.4
                    for column,index in enumerate((0,len(expected)//2,len(expected)-1)):
                        fid=expected[index];rgb=cv2.cvtColor(cv2.imread(str(data._image_path(fid,'image','.png'))),cv2.COLOR_BGR2RGB)
                        target=cv2.resize(data._decode_semantics(data._image_path(fid,'seg','_seg.png')),(640,480),interpolation=cv2.INTER_NEAREST)
                        with np.load(run/'frozen_predictions'/f'{fid:06d}.npz') as z:pred=z['labels']
                        rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_LINEAR)
                        for j,(name,img) in enumerate((('RGB',rgb),('GT 2D',target),('U3 frontend',pred))):
                            axs[j,column].imshow(img if j==0 else colors[img]);axs[j,column].axis('off');axs[j,column].set_title(f'{name}, frame {fid}')
                    from matplotlib.patches import Patch
                    fig.legend(handles=[Patch(color=colors[i],label=n) for i,n in enumerate(data.class_names) if i>0],loc='lower center',ncol=4)
                    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(a.output/f'qualitative-{scene}.png',dpi=140);plt.close(fig)
                elif method=='FindAnything-adapted':
                    evpath=runs/f'findanything-{scene}-evaluation/summary.json'
                    if not evpath.exists():continue
                    ev=read(evpath);export=read(runs/f'findanything-{scene}-surface/manifest.json')
                    text=read(runs/f'findanything-{scene}-text.json')
                    if export['selected_frames']!=expected or export['gt_used'] or not export['native_instance_ids']:raise ValueError('FindAnything native contract mismatch')
                    if text['class_names']!=list(names):raise ValueError('FindAnything taxonomy mismatch')
                    if ev['artifacts']['ground_truth']['sha256']!=record(gt)['sha256'] or ev['protocol']!=dict(knn_k=5,voxel_m=1.):raise ValueError('FindAnything query mismatch')
                    if record(ev['artifacts']['prediction']['path'])['sha256']!=ev['artifacts']['prediction']['sha256']:raise ValueError('FindAnything surface changed')
                    row.update(status='validated_complete',metrics=scalar_metrics(ev['metrics'],names),seed=0,
                        sources=[record(evpath),record(runs/f'findanything-{scene}-surface/manifest.json'),record(runs/f'findanything-{scene}-text.json')])
                else:
                    evpath=runs/f'ovi-evaluation-{scene}/summary.json'
                    stage=next((s for s in ovi_lane['stages'] if s['scene']==scene and s['name']=='evaluate'),None)
                    if not stage or stage['status']!='complete':
                        row.update(status='pending',reason='Native OVI retry in progress; first invalid all-skipped attempt retained')
                        continue
                    mapping=next(s for s in ovi_lane['stages'] if s['scene']==scene and s['name']=='mapping')
                    perfpath=Path(mapping['performance']['path']);perf=read(perfpath)
                    export=read(runs/f'ovi-surface-{scene}/manifest.json');ev=read(evpath)
                    sensor=read(runs/f'ovi-cache/{scene}/ovi_adapter_manifest.json')
                    if sensor['frames']['selected']!=expected or perf['attempted_frames']!=len(expected):raise ValueError('OVI frame mismatch')
                    if sensor['semantic_ground_truth_images_read'] or export['semantic_ground_truth_used_for_mapping']:raise ValueError('OVI GT leakage')
                    if export['class_names'][1:]!=list(names):raise ValueError('OVI taxonomy mismatch')
                    if ev['artifacts']['ground_truth']['sha256']!=record(gt)['sha256'] or ev['protocol']!=dict(knn_k=5,voxel_m=1.):raise ValueError('OVI query mismatch')
                    if record(ev['artifacts']['prediction']['path'])['sha256']!=ev['artifacts']['prediction']['sha256']:raise ValueError('OVI surface changed')
                    row.update(status='validated_complete',metrics=scalar_metrics(ev['metrics'],names),seed=0,
                        sources=[record(evpath),record(runs/f'ovi-surface-{scene}/manifest.json'),record(perfpath),record(ovi_lane_path)],
                        resources={k:perf[k] for k in ('completed_frames','attempted_frames','elapsed_s','end_to_end_fps','latency_p50_s','latency_p95_s','vlm_queries','peak_rss_bytes','peak_vram_bytes','map_memory','serialization')},
                        skipped_frames=mapping.get('skipped_frames',0),
                        qualification='Native OVI RGB-D/GT pose adaptation, JPEG95/cm depth, CropFormer cache inference excluded from mapping FPS; not OVI paper outdoor reproduction')
            except Exception as exc:
                row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,method=method,error=str(exc)))
        rows.extend(scene_rows)
        if all(r['status']=='validated_complete' for r in scene_rows):plot_comparison(scene,runs,a.output,plt,names)
        fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(names));valid=[r for r in scene_rows if r.get('metrics')]
        for index,row in enumerate(valid):
            ax.bar(x+(index-(len(valid)-1)/2)*.22,[np.nan if row['metrics']['class_iou'][n] is None else row['metrics']['class_iou'][n] for n in names],.22,label=row['method'])
        ax.set_xticks(x);ax.set_xticklabels(names,rotation=35,ha='right');ax.set_ylim(0,1);ax.set_ylabel('3D semantic IoU');ax.set_title(scene);ax.legend()
        fig.tight_layout();fig.savefig(a.output/f'classes-{scene}.png',dpi=160);plt.close(fig)
    lines=['# 常见室外环境：统一候选完整轨迹验证','',
        '新增自然场景是冻结U3的迁移测试，参数不按场景选赢家。工业失败历史保留在 outdoor_frontend_taxonomy/HISTORY_AUDIT.md。',
        '本表包含三个数据集的已有完整参考及新增两条自然轨迹；N/A/未跑不作0分。KITTI FindAnything旧行是稀疏LiDAR适配，StereoSmall行是用户提供FoundationStereo-Small与官方eSAM/CLIP的完整955帧结果，二者分列。',
        'Gascola=7类，SeasonalForestAutumn=4类，Downtown=32类。不同词表的mIoU不可直接排序；不提供跨数据集混合均值。', '',
        'SemanticKITTI为最终地图回查全扫描点（含moving returns）的官方19类评估；不是因果逐帧在线预测，也不是仅前视10m的FindAnything论文重建条件。详见ANALYSIS.md。', '',
        '| 场景 | 方法 | 状态 | mIoU | f-mIoU | mAcc | OA |','|---|---|---|---:|---:|---:|---:|']
    for scene in ('kitti360_0000','semantickitti_08'):
        helper.plot_class_comparison(scene,rows,a.output,primary_method='GMMap-U3')
    if certificate.exists():helper.plot_ellipsoids('kitti360',Path(proof['sources'][0]['path']).parent,a.output)
    for r in rows:
        m=r.get('metrics') or {};fmt=lambda k:'N/A' if m.get(k) is None else f'{m[k]:.5f}'
        lines.append('| '+' | '.join([r['scene'],r['method'],r['status']]+[fmt(k) for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')])+' |')
    lines+=['','## 实例指标','',
        'KITTI-360官方building/car AP；SemanticKITTI逐扫描匹配F1/PQ/LSTQ，F1不能称AP。RayFronts/NACLIP/Trident不输出持久实例ID，实例指标N/A；不凭连通域伪造。',
        '| 场景/方法 | AP25 | AP50 | AP75 | matched mIoU | F1@50 | PQ |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if not r['scene'].startswith(('kitti360','semantickitti')):continue
        m=r.get('metrics') or {};instance=m.get('instance') or {};pan=m.get('panoptic') or {}
        # Raw structures retained below, no guessing when an upstream key differs.
        values=[m.get(k) for k in ('instance_ap25','instance_ap50','instance_ap75')]
        values.extend([instance.get('matched_instance_miou',instance.get('matched_miou')),
                       instance.get('one_to_one_f1_50',instance.get('f1_50')),pan.get('pq_mean',pan.get('pq'))])
        lines.append('| '+r['scene']+'/'+r['method']+' | '+' | '.join('N/A' if v is None else f'{v:.5f}' for v in values)+' |')
    lines+=['','TartanGround全部实例指标N/A：未验证持久3D instance GT。','',
        '新场景2D keyframe/非keyframe诊断、3D逐类TP/FP/FN、计时和分项字节见 scene_wise.json。FastSAM缓存生成不包含在mapping FPS；未实测端到端不得宣称实时。',
        'U7的resources.published_bundle另列地图/对象特征快照＋最终语义/实例预测字节。快照不是完整在线tracker/identity graph的可恢复检查点，不以快照大小声称完整系统状态大小。',
        '可视化：classes-*逐类对比；qualitative-*固定首/中/末帧；surface-errors-*相同GT查询表面；ellipsoids-*分别occupied/free 2σ椭球；timing-*完整帧曲线。',
        'SemanticKITTI逐类错误去向与最终支持计数见 [class-support-semantickitti.json](class-support-semantickitti.json)，对应热图为 class-support-comparison-semantickitti_08.png。不同阶段计数单位不同，不能相除当作证据存活率。',
        '种子0转移/开发，RayFronts沿用其固定seed17；没有三个随机种子，seed std未测，不能宣称统计显著超越。新自然场景仅2个，bootstrap区间不代表大规模泛化保证。',
        '', '## 失败记录', '',json.dumps(failures,ensure_ascii=False,indent=2)]
    devpath=a.output/'development.json'
    development=read(devpath) if devpath.exists() else None
    if development:
        lines+=['','## 完整 Downtown 开发消融（非按场景选赢家）','',
            '| 候选 | mIoU | f-mIoU | 决定 |','|---|---:|---:|---|']
        for r in development['rows']:
            m=r.get('semantic_metrics',{})
            lines.append('| '+r['candidate']+' | '+('%.5f'%m['miou'] if m else 'N/A')+' | '+('%.5f'%m['fmiou'] if m else 'N/A')+' | '+r.get('decision',r['status'])+' |')
        valid=[r for r in development['rows'] if r.get('semantic_metrics')]
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,key in zip(axs,('miou','fmiou')):
            ax.bar([r['candidate'] for r in valid],[100*r['delta'][key] for r in valid]);ax.axhline(0,color='black',linewidth=.6)
            ax.set(title='Downtown '+key+' delta vs U3',ylabel='Percentage points')
        fig.tight_layout();fig.savefig(a.output/'development-deltas.png',dpi=160);plt.close(fig)
    result=dict(scope=cfg,scope_source=record(a.suite),rows=rows,details=details,failures=failures,lanes=lanes,
        new_nature_aggregate=stats.scene_aggregate(rows,tuple(cfg['scenes'])),
        tartanground_three_aggregate=stats.scene_aggregate(rows,('tartanground_Downtown_P0000',)+tuple(cfg['scenes'])),
        cross_dataset_macro=None,development=development,u7_transfer_decision=u7transfer['decision'] if u7transfer else None)
    if u7transfer:
        lines+=['','## U7完整跨场景实例验证','',u7transfer['decision'],
            '完整逐场景语义、实例、资源与配对差值见 u7_transfer.json。U7只有统一的类别无关几何缓存改动，不按场景调阈值。',
            'U7新自然场景属于重复迁移诊断，不再叫未见测试。对应occupied/free椭球保存在 u7/。']
    (a.output/'scene_wise.json').write_text(json.dumps(helper.finite(result),indent=2,allow_nan=False)+'\n')
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
