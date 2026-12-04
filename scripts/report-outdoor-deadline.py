#!/usr/bin/env python3
"""Validate complete cross-dataset candidates, retain failures and frozen baselines."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import ROOT, SK_NAMES

REFERENCE=ROOT/'reports/latest/outdoor_common_environments/scene_wise.json'
OLD=Path('/runs/outdoor-common-environments-v1')
SCENES=(('kitti360','kitti360_0000',955),('semantickitti','semantickitti_08',4071),
        ('Downtown','tartanground_Downtown_P0000',103),('Gascola','Gascola',112),
        ('SeasonalForestAutumn','SeasonalForestAutumn',145))


def read(p):return json.loads(Path(p).read_text())


def gate_delta(metrics, reference, dataset):
    delta={k:metrics[k]-reference[k] for k in ('semantic_miou','semantic_fmiou')}
    if dataset=='kitti360':
        delta.update({k:metrics[k]-reference[k] for k in ('instance_ap25','instance_ap50','instance_ap75')})
        instance=all(delta[k]>=-1e-12 for k in ('instance_ap25','instance_ap50'))
    elif dataset=='semantickitti':
        keys=('matched_instance_miou','one_to_one_f1_25','one_to_one_f1_50')
        delta.update({k:metrics['instance'][k]-reference['instance'][k] for k in keys})
        instance=all(delta[k]>=-1e-12 for k in keys)
    else:instance=None
    passed=delta['semantic_miou']>=-1e-12 and delta['semantic_fmiou']>=-.01-1e-12 and instance is not False
    return dict(delta=delta,passed=passed,instance_gate=instance)


def validate_pair(run, base, candidate, count):
    manifest=read(run/'manifest.json');original=read(base/'manifest.json')
    if manifest['failures'] or manifest['selected_frames']!=original['selected_frames'] or len(manifest['selected_frames'])!=count:
        raise ValueError('missing frames/failures or frame mismatch')
    if manifest['unified_contract']['candidate']!=candidate or manifest['unified_contract']['gt_in_mapping']:
        raise ValueError('candidate/GT mapping contract invalid')
    a=read(run/'resolved_config.json');b=read(base/'resolved_config.json')
    fixed=('object_language_bank','runtime','evaluation') if candidate=='U9' else ('input','segmentation','object_language_bank','runtime','evaluation')
    for key in fixed:
        if a[key]!=b[key]:raise ValueError('changed controlled setting '+key)
    differences={k:dict(before=b['gmmap'].get(k),after=a['gmmap'].get(k))
                 for k in set(a['gmmap'])|set(b['gmmap']) if a['gmmap'].get(k)!=b['gmmap'].get(k)}
    if candidate=='U8' and differences!={'local_surface_publication':dict(before=None,after='competitive_observed')}:
        raise ValueError('U8 has unregistered geometry/config change '+str(differences))
    if candidate=='U10' and differences!={'surface_sampling_lattice':dict(before=None,after='centered_anisotropic')}:
        raise ValueError('U10 has unregistered geometry/config change '+str(differences))
    if candidate=='U9':
        if differences:raise ValueError('U9 must preserve frozen U7 map settings')
        before=dict(b['input']);before['semantic_source']='san'
        if a['input']!=before:raise ValueError('U9 changed input beyond semantic source')
        from gmmapro.outdoor import load_extended_benchmark_json
        expected=load_extended_benchmark_json(ROOT/'configs/benchmark/outdoor_unified_u9_san_frontend_v1.json')['segmentation']
        if a['segmentation'].get('san')!=expected['san']:raise ValueError('unregistered SAN settings')
        inherited={k:v for k,v in a['segmentation'].items() if k not in ('san','inactive_inherited_settings')}
        if inherited!=b['segmentation']:raise ValueError('U9 changed unrelated segmentation settings')
    native_before=record(base/'maps/gmmap/map.gmmap');native_after=record(run/'maps/gmmap/map.gmmap')
    if native_before['sha256']!=native_after['sha256']:
        raise ValueError('full native geometry serialization changed')
    export_scope={}
    with np.load(base/'raw_predictions/gmmap_ellipsoids.npz') as x, np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as y:
        geometry={k:bool(np.array_equal(x[k],y[k])) for k in ('means','covariances','component_ids','is_free')}
        if (candidate!='U9' and not all(geometry.values())) or np.any(y['semantic_labels'][y['is_free'].astype(bool)]):
            raise ValueError('native geometry parity/free-label contract failed')
        if candidate=='U9':
            shared,ix,iy=np.intersect1d(x['component_ids'],y['component_ids'],return_indices=True)
            if not all(np.array_equal(x[k][ix],y[k][iy]) for k in ('means','covariances','is_free')):
                raise ValueError('shared exported native geometry changed')
            export_scope=dict(old_components=len(x['component_ids']),new_components=len(y['component_ids']),
                shared_components=len(shared),
                limitation='Historical ellipsoid export AABB is derived from semantic-bearing camera points. A frontend change may change exported membership, not the byte-identical native map. Evaluation GT/query scope remains fixed.')
    identical=0
    for fid in manifest['selected_frames']:
        xp=base/'frozen_predictions'/f'{fid:06d}.npz';yp=run/'frozen_predictions'/f'{fid:06d}.npz'
        if record(xp)['sha256']==record(yp)['sha256']:identical+=1;continue
        with np.load(xp) as x,np.load(yp) as y:
            identical+=int(all(np.array_equal(x[k],y[k]) for k in ('labels','confidence')))
    if candidate!='U9' and identical!=count:raise ValueError('frontend predictions differ')
    return manifest,dict(config_differences=differences,geometry_equal=geometry,frontend_equal_frames=identical,
                         native_map_bitwise_equal=True,native_map_sources=[native_before,native_after],export_scope=export_scope,
                         frontend_comparison='single SAN frontend replacement, not map-only ablation' if candidate=='U9' else 'identical cached frontend')


def class_values(row, names):
    m=row.get('metrics') or {}
    if isinstance(m.get('class_iou'),dict):return [m['class_iou'].get(n) for n in names]
    values=m.get('per_class_iou')
    if values is None:return None
    if row['scene']=='semantickitti_08':
        by_name={n.replace(' ','-'):v for n,v in zip(SK_NAMES,values)}
        return [by_name.get(n.replace(' ','-')) for n in names]
    return values if len(values)==len(names) else None


def plot_local_support(run, key, output, plt):
    """Show the actual native geometry and active local semantic supports.

    These are map primitives, not fitted GT or artist-generated illustrations.
    Limit only displayed contours; metrics always use the full saved surface.
    """
    from matplotlib.patches import Ellipse
    axes=(0,1) if key=='kitti360' else (0,2)
    native=run/'raw_predictions/gmmap_ellipsoids.npz'
    modes=run/'maps/gmmap/semantic_local_modes.npz'
    if not modes.exists():
        matches=list((run/'maps').rglob('semantic_local_modes.npz'))
        if len(matches)!=1:raise ValueError('unique serialized local modes required')
        modes=matches[0]
    with np.load(native) as z:
        centers=z['means'];cov=z['covariances'];free=np.asarray(z['is_free'],bool)
    with np.load(modes) as z:
        active=z['states']==1;means=z['spatial_mode_means'][active]
        upper=z['spatial_mode_covariance_upper'][active];labels=z['class_ids'][active]
        mcov=np.zeros((len(upper),3,3),np.float64)
        ii,jj=np.triu_indices(3);mcov[:,ii,jj]=upper;mcov[:,jj,ii]=upper
        reasons,counts=np.unique(z['rollback_reason_codes'],return_counts=True)
        audit=dict(source=record(modes),active=int(active.sum()),tentative=int(np.sum(z['states']==0)),
            rollback_events=len(z['rollback_mode_ids']),rollback_reasons=dict(zip(map(str,reasons),map(int,counts))),
            active_observation_histogram={str(k):int(np.sum(z['observations'][active]==k)) for k in np.unique(z['observations'][active])},
            active_by_class={str(k):int(np.sum(labels==k)) for k in np.unique(labels)})
    fig,axs=plt.subplots(3,1,figsize=(11,12),sharex=True,sharey=True)
    for ax,ms,cs,colors,title in (
            (axs[0],centers[~free],cov[~free],None,'Occupied native Gaussian'),
            (axs[1],centers[free],cov[free],None,'Free native Gaussian; no semantic or instance evidence'),
            (axs[2],means,mcov,labels,'Active local semantic Gaussian support; color = class ID')):
        indices=np.arange(len(ms))
        if len(indices)>1200:indices=indices[np.linspace(0,len(indices)-1,1200).astype(int)]
        for index in indices:
            value,vector=np.linalg.eigh(cs[index][np.ix_(axes,axes)])
            sizes=4*np.sqrt(np.maximum(value,0));v=vector[:,1]
            color='tab:blue' if ax is axs[1] else 'tab:orange'
            if colors is not None:color=plt.get_cmap('tab20')(int(colors[index])%20)
            ax.add_patch(Ellipse(ms[index,list(axes)],sizes[1],sizes[0],angle=np.degrees(np.arctan2(v[1],v[0])),
                                 edgecolor=color,fill=False,lw=.45,alpha=.45))
        ax.autoscale_view();ax.set_aspect('equal',adjustable='box')
        ax.set_title(title+f' — projected 2σ, shown {len(indices)}/{len(ms)}')
        ax.set_ylabel('World '+('Y' if axes[1]==1 else 'Z')+' (m)')
    axs[-1].set_xlabel('World X (m); unchanged world coordinates, not image coordinates')
    fig.suptitle(key+' — geometry vs observed local supports')
    fig.tight_layout();fig.savefig(output/f'local-support-{key}.png',dpi=150);plt.close(fig)
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root',type=Path,default=Path('/runs/outdoor-deadline-20260919'))
    p.add_argument('--candidate',default='U8')
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_deadline_20260919')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('deadline_helper',ROOT/'scripts/report-outdoor-unified-candidate.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);plt=helper.plt
    old=read(REFERENCE)['rows'];rows=[];checks=[];failures=[];contracts=[]
    for key,scene,count in SCENES:
        dataset=key if key in ('kitti360','semantickitti') else 'tartanground'
        run=a.runs_root/f'full-{a.candidate}-{key}';base=OLD/f'full-U7-{key}'
        status=read(run/'unified_status.json') if (run/'unified_status.json').exists() else {'status':'pending'}
        row=dict(scene=scene,method='GMMap-'+a.candidate,status=status['status'],frames=count,metrics=None)
        rows.append(row)
        if status['status']!='complete':continue
        try:
            manifest,parity=validate_pair(run,base,a.candidate,count);contracts.append(manifest['unified_contract'])
            metrics=helper.finite(helper.evaluate_metrics(dataset,run,scope=manifest['unified_contract']['scope']))
            reference=next(r for r in old if r['scene']==scene and r['method']=='GMMap-U7')
            gate=gate_delta(metrics,reference['metrics'],dataset)
            checks.append(dict(scene=scene,**gate,parity=parity))
            stats=read(run/'scene_metrics.json')['gmmap'];timing=read(run/'frame_timing.json')
            snapshot=int(stats['serialized']['total_with_object_language_bank'])
            pred=record(run/'raw_predictions/gmmap.npz')
            row.update(status='validated_complete',metrics=metrics,paired_u7_gate=gate,
                sources=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json')],
                resources=dict(peak_rss_bytes=manifest['peak_rss_bytes'],peak_vram_bytes=manifest['peak_vram_bytes'],
                    peak_measurement_scope='RSS: RUSAGE_SELF high-water mark; VRAM: torch.cuda.max_memory_allocated, excludes non-PyTorch native CUDA allocations and is not whole-device peak.',
                    map=helper.compact_resources(stats),snapshot_bytes=snapshot,final_prediction=pred,
                    published_bundle_bytes=snapshot+pred['bytes'],resume_capable_online_checkpoint=False),
                timing={k:dict(mean=float(np.mean([t[k] for t in timing])),p50=float(np.median([t[k] for t in timing])),
                     p95=float(np.percentile([t[k] for t in timing],95))) for k in
                     ('frame_processing_wall_s','frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s') if k in timing[0]})
            helper.plot_ellipsoids(dataset if dataset!='tartanground' else key,run,a.output)
            row['local_support_audit']=plot_local_support(run,key,a.output,plt)
            fig,ax=plt.subplots(figsize=(10,3))
            for source,label in ((base,'U7'),(run,a.candidate)):
                ts=read(source/'frame_timing.json');ax.plot([r['frame_processing_wall_s'] for r in ts],lw=.65,label=label)
            ax.set(title=scene+' full selected trajectory; cached proposals, not end-to-end FPS',xlabel='Selected frame',ylabel='Processing seconds');ax.legend()
            fig.tight_layout();fig.savefig(a.output/f'timing-{key}.png',dpi=160);plt.close(fig)
        except Exception as exc:
            row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,error=str(exc)))
    if contracts and any(len({c[k] for c in contracts})!=1 for k in ('candidate','base_resolved_sha','policy_sha')):
        raise ValueError('mixed candidate contracts')
    methods=('GMMap-U3','GMMap-U7','RayFronts','OVI-adapted','FindAnything-adapted',
             'FindAnything-StereoSmall-adapted','NACLIP-3D','Trident-3D')
    rows.extend(dict(r,reused_registry=record(REFERENCE)) for r in old if r['method'] in methods)
    for path in sorted(a.runs_root.glob(f'lane-{a.candidate}-gpu*.json')):
        failures.extend(dict(controller=record(path),**f) for f in read(path)['failures'])
    complete=all(r['status']=='validated_complete' for r in rows[:5])
    accepted=complete and all(c['passed'] for c in checks)
    result=dict(status='complete' if complete else 'incomplete',candidate=a.candidate,rows=rows,
        paired_checks=checks,accepted=accepted,failures=failures,reference=record(REFERENCE),
        cross_dataset_macro=None,seed_std=None,bootstrap95=None,
        limitation='Five full registered development/repeated-transfer scenes, three datasets, seed0; retrospective final-map evaluation. No significance or 10Hz claim. TG and semantic-only baselines have instance N/A. No per-scene winner.')
    (a.output/f'{a.candidate}_scene_wise.json').write_text(json.dumps(helper.finite(result),indent=2,allow_nan=False)+'\n')
    fmt=lambda v:'N/A' if v is None else f'{v:.5f}'
    lines=['# 室外跨数据集完整开发验证 '+a.candidate,'',
           '状态：'+result['status']+'；冻结门槛通过：'+str(accepted)+'。未完成不是零分，开发单seed不能宣称显著领先。',
           '每个候选跨场景使用统一前端/几何/跟踪策略；U9相对U7替换前端，不是地图单因素实验。同场景所有方法共用原协议，跨数据集词表/GT不同，不混算macro。',
           '原始产物：`'+str(a.runs_root)+'`；所有历史对照来源和限定在JSON。','',
           '| 场景 | 方法 | mIoU | f-mIoU | mAcc | OA |','|---|---|---:|---:|---:|---:|']
    for key,scene,_ in SCENES:
        selected=[r for r in rows if r['scene']==scene]
        for r in selected:
            m=r.get('metrics') or {}
            lines.append('| '+' | '.join([scene,r['method']]+[fmt(m.get(k)) for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')])+' |')
        ray=next((r for r in selected if r['method']=='RayFronts'),None)
        names=list((ray or {}).get('metrics',{}).get('class_iou',{}))
        if names:
            shown=[r for r in selected if r['method'] in ('GMMap-'+a.candidate,'GMMap-U7','RayFronts','OVI-adapted','FindAnything-adapted','FindAnything-StereoSmall-adapted')]
            fig,ax=plt.subplots(figsize=(max(10,len(names)*.48),4));x=np.arange(len(names));width=.8/max(len(shown),1)
            for i,r in enumerate(shown):
                v=class_values(r,names)
                if v is not None:ax.bar(x+(i-(len(shown)-1)/2)*width,[np.nan if z is None else z for z in v],width,label=r['method'])
            ax.set_xticks(x);ax.set_xticklabels(names,rotation=65,ha='right');ax.set(title=scene+' semantic IoU',ylim=(0,1));ax.legend(fontsize=7)
            fig.tight_layout();fig.savefig(a.output/f'classes-{key}.png',dpi=160);plt.close(fig)
    lines+=['','## KITTI-360 官方实例（building/car）','',
        '| 方法 | AP25 | AP50 | AP75 | APall |','|---|---:|---:|---:|---:|']
    for r in rows:
        if r['scene']=='kitti360_0000':
            m=r.get('metrics') or {};lines.append('| '+' | '.join([r['method']]+[fmt(m.get(k)) for k in ('instance_ap25','instance_ap50','instance_ap75','instance_ap')])+' |')
    lines+=['','## SemanticKITTI 实例/全景（F1不是AP）','',
        '| 方法 | matched mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['scene']=='semantickitti_08':
            m=r.get('metrics') or {};inst=m.get('instance') or {};pq=m.get('panoptic') or {};four=m.get('four_d_panoptic') or {}
            values=[inst.get('matched_instance_miou',inst.get('matched_miou'))]+[inst.get('one_to_one_f1_'+k,inst.get('f1_'+k)) for k in ('25','50','75')]+[pq.get('pq_mean',pq.get('pq')),four.get('lstq')]
            lines.append('| '+' | '.join([r['method']]+list(map(fmt,values)))+' |')
    lines+=['','## 门控、资源与限制','',
        '完整逐场景差值、所有失败、逐类IoU、mean/P50/P95、占用与模式生命周期见JSON。',
        '地图快照＋最终实例预测字节均报告；尚非包含全部在线tracker的可恢复检查点。',
        'peak RSS来自主进程RUSAGE_SELF；peak VRAM仅PyTorch allocated高水位，不包含原生GMMap CUDA分配，不能当全系统显存峰值。',
        'KITTI FindAnything-StereoSmall使用用户提供Small权重；旧稀疏深度适配单列。TG使用现有RGB-D。不是论文默认立体SLAM复现。',
        'RayFronts/NACLIP/Trident没有持久实例输出时是N/A，不伪造零分。TG无确认持久3D实例GT。',
        '缓存FastSAM、不含全部IO/初始化/最终导出的processing时延不能作为10Hz证据。',
        '椭球图保留occupied/free两行；local-support图增加active局部语义椭球第三行。KITTI世界XY，SK/TG世界XZ，不翻转原始数据。']
    (a.output/f'{a.candidate}_README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'],accepted=accepted,checks=checks,failures=failures),indent=2))


if __name__=='__main__':main()
