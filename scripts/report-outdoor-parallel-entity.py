#!/usr/bin/env python3
"""Validate U15 full trajectories and reuse same-protocol baseline metrics."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-parallel-entity-20260920')
OLD=Path('/runs/outdoor-common-environments-v1')
SCENES=[('kitti360','kitti360_0000',955),('semantickitti','semantickitti_08',4071),('Downtown','tartanground_Downtown_P0000',103)]


def read(path):return json.loads(Path(path).read_text())
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def support_figure(key,run,out,instance_caption='Observed-local instance readout (gray = no supported ID)'):
    from matplotlib.patches import Ellipse
    axes=(0,1) if key.startswith('kitti360') else (0,2)
    with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as z:
        means=z['means'];cov=z['covariances'];free=z['is_free']
    with np.load(run/'raw_predictions/gmmap.npz') as z:
        xyz=z['xyz'];ids=z['instance_ids'];labels=z['labels']
    fig,axs=plt.subplots(4,1,figsize=(12,15),sharex=True,sharey=True)
    for ax,kind,color in zip(axs[:2],(False,True),('darkorange','steelblue')):
        selected=np.flatnonzero(free==kind)
        display=selected[np.linspace(0,len(selected)-1,min(len(selected),1200)).astype(int)]
        for i in display:
            values,vectors=np.linalg.eigh(cov[i][np.ix_(axes,axes)])
            size=4*np.sqrt(np.maximum(values,0));v=vectors[:,1]
            ax.add_patch(Ellipse(means[i,list(axes)],size[1],size[0],angle=np.degrees(np.arctan2(v[1],v[0])),fill=False,edgecolor=color,lw=.4,alpha=.4))
        ax.autoscale_view();ax.set_title(('Free' if kind else 'Occupied')+f' native 2-sigma ellipses ({len(display)}/{len(selected)} displayed)')
    sample=np.linspace(0,len(xyz)-1,min(45000,len(xyz))).astype(int)
    for ax,values,title in ((axs[2],ids,instance_caption),(axs[3],labels,'Post-map open-vocabulary query (gray = unknown)')):
        colors=plt.get_cmap('tab20')((values[sample]%20)/19)
        colors[values[sample]==0]=(.6,.6,.6,1)
        ax.scatter(xyz[sample,axes[0]],xyz[sample,axes[1]],c=colors,s=.35,rasterized=True)
        ax.set_title(title)
    for ax in axs:ax.set_aspect('equal',adjustable='box');ax.set_ylabel('World '+('Y' if axes[1]==1 else 'Z')+' (m)')
    axs[-1].set_xlabel('World X (m); no coordinate reflection')
    fig.suptitle(key+' — geometry and identities before text query; not synthetic illustration')
    fig.tight_layout();fig.savefig(out/f'geometry-identity-{key}.png',dpi=140);plt.close(fig)


def lifecycle_audit(run,key,out):
    summary=read(run/'summary.json')
    with np.load(run/'maps/object_language_bank.npz') as z:
        counts=z['observation_counts'];weights=z['weights']
        concentration=np.linalg.norm(z['weighted_sums'].astype(np.float64),axis=1)/np.maximum(weights,1e-12)
    multiple=concentration[counts>=2]
    audit=dict(tracks=summary['tracks'],graph=summary['graph'],bank_observation_histogram={str(int(n)):int(np.sum(counts==n)) for n in np.unique(counts)},
        multi_observation_resultant_quantiles=None if not len(multiple) else dict(zip(('p05','p50','p95'),map(float,np.percentile(multiple,[5,50,95])))),
        interpretation='Unit-vector resultant measures multi-view consistency, not correctness or calibrated confidence')
    fig,axs=plt.subplots(1,3,figsize=(13,3.5))
    t=summary['tracks'];b=summary['bank'];g=summary['graph'];s=summary['statistics']
    axs[0].bar(['born','>=2 depth views','>=2 language views'],[t['tracks_total'],t['tracks_multi_view'],b['tracks_stable']])
    axs[1].bar(['occupied','any identity','net committed'],[s['occupied_components'],g['components_with_evidence'],g['committed_components']])
    for ax in axs[:2]:ax.tick_params(axis='x',rotation=25);ax.set_yscale('log')
    axs[0].set_title('Tracks (observation frames, not independent camera angles)');axs[1].set_title('Native components')
    axs[2].hist(multiple,bins=np.linspace(0,1.001,31));axs[2].set(xlabel='Norm(weighted sum) / total weight',title='Multi-view language consistency')
    fig.suptitle(key);fig.tight_layout();fig.savefig(out/f'lifecycle-{key}.png',dpi=140);plt.close(fig)
    return audit


def downtown_gt_audit(out):
    paths={'U7':OLD/'full-U7-Downtown/evaluation/official_aligned_prediction.npz',
           'U15':RUNS/'full-Downtown/evaluation/official_aligned_prediction.npz',
           'U15-RS':RUNS/'supported-Downtown/evaluation/official_aligned_prediction.npz'}
    xyz=gt=None;predictions={}
    for method,path in paths.items():
        with np.load(path) as z:
            if xyz is None:xyz=z['xyz'];gt=z['ground_truth']
            else:np.testing.assert_array_equal(xyz,z['xyz']);np.testing.assert_array_equal(gt,z['ground_truth'])
            predictions[method]=z['prediction']
    names=list(read(RUNS/'full-Downtown/config.resolved.json')['query_vocabulary'])
    result={}
    for method,pred in predictions.items():
        matrix=np.bincount(gt.astype(np.int64)*(len(names)+1)+pred.astype(np.int64),minlength=(len(names)+1)**2).reshape(len(names)+1,len(names)+1)
        result[method]=[dict(name=name,gt_points=int(matrix[i].sum()),true_positive=int(matrix[i,i]),
            unlabeled=int(matrix[i,0]),top_wrong=[dict(name='unlabeled' if j==0 else names[j-1],points=int(matrix[i,j]))
                for j in np.argsort(-matrix[i],kind='stable') if j!=i and matrix[i,j]>0][:3]) for i,name in enumerate(names,1)]
    colors=np.random.default_rng(17).uniform(.12,.9,(len(names)+1,3));colors[0]=.6
    sample=np.linspace(0,len(gt)-1,min(len(gt),45000)).astype(int)
    fig,axs=plt.subplots(4,2,figsize=(12,13),sharex=True,sharey=True)
    for i,(name,pred) in enumerate([('GT',gt)]+list(predictions.items())):
        error=np.where(gt==0,0,np.where(pred==gt,1,2))
        for j,c in enumerate((colors[pred[sample]],np.array(['gray','seagreen','crimson'])[error[sample]])):
            axs[i,j].scatter(xyz[sample,0],xyz[sample,2],c=c,s=.35,rasterized=True)
            axs[i,j].set(aspect='equal',ylabel='World Z (m)',title=name+(' semantic IDs' if j==0 else ' green correct / red wrong'))
    fig.suptitle('Downtown — identical official GT query points, no coordinate reflection')
    fig.tight_layout();fig.savefig(out/'Downtown-GT-errors.png',dpi=140);plt.close(fig)
    (out/'Downtown-GT-errors.json').write_text(json.dumps(dict(sources={k:record(p) for k,p in paths.items()},per_class=result),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_parallel_entity_20260920')
    a=p.parse_args()
    helper=load('u15_reference_metrics','report-outdoor-unified-candidate.py')
    baseline_path=ROOT/'reports/latest/outdoor_identity_ontology_20260920/scene_wise.json'
    baseline=read(baseline_path)['rows']
    methods={'GMMap-U7','OVI-adapted','RayFronts','FindAnything-adapted','FindAnything-StereoSmall-adapted','NACLIP-3D','Trident-3D'}
    scenes={s for _,s,_ in SCENES}
    rows=[dict(r,reused_from=record(baseline_path)) for r in baseline if r['scene'] in scenes and r['method'] in methods]
    failures=[];native_parity={};incidents=[]
    for key,scene,count in SCENES:
        run=RUNS/f'full-{key}'
        row=dict(scene=scene,method='GMMap-U15',status='pending',metrics=None)
        rows.append(row)
        try:
            m=read(run/'manifest.json');cfg=read(run/'config.resolved.json')
            recovery=run/'evaluation_recovery.json'
            recovered=read(recovery) if recovery.exists() else None
            if recovered:
                if recovered['status']!='complete' or recovered['source_manifest']['sha256']!=record(run/'manifest.json')['sha256']:
                    raise ValueError('invalid recovery proof')
                incidents.append(dict(scene=scene,original_failure=m['failures'],recovery=record(recovery)))
            elif m['status']!='complete' or m['failures']:raise ValueError('mapping/evaluation not complete')
            if len(cfg['selected_frames'])!=count or cfg['selected_frames']!=read(OLD/f'full-U7-{key}'/'manifest.json')['selected_frames']:
                raise ValueError('frame protocol changed')
            if m['contract']['vocabulary_in_identity'] or m['contract']['gt_in_mapping']:raise ValueError('identity leakage')
            status=read(run/'summary.json')
            if status['frames']!=count:raise ValueError('frame accounting mismatch')
            dataset=key if key!='Downtown' else 'tartanground'
            metrics=helper.finite(helper.evaluate_metrics(dataset,run,
                evaluation_root=Path(recovered['metrics_root']) if recovered else None,scope=cfg['scope']))
            if key=='semantickitti':
                from gmmapro.outdoor.unified_candidate import SK_NAMES
                metrics['class_iou']=dict(zip((n.replace(' ','-') for n in SK_NAMES),metrics['per_class_iou']))
            elif key=='Downtown':
                metrics['class_iou']=dict(zip(cfg['query_vocabulary'],metrics['per_class_iou']))
            row.update(status='validated_complete',frames=count,metrics=metrics,resources=status,
                sources=[record(run/f) for f in ('manifest.json','config.resolved.json','summary.json','raw_predictions/gmmap.npz')])
            pair=[record(OLD/f'full-U7-{key}'/'maps/gmmap/map.gmmap'),record(run/'maps/map.gmmap')]
            native_parity[key]=dict(identical=pair[0]['sha256']==pair[1]['sha256'],sources=pair,
                note='Same native integration parameters; export bounds and identity/readout are deliberately changed')
        except Exception as exc:
            row['status']='validation_failed';failures.append(dict(scene=scene,error=str(exc)))
    for key,scene,count in SCENES:
        run=RUNS/f'supported-{key}'
        row=dict(scene=scene,method='GMMap-U15-RS',status='pending',metrics=None)
        rows.append(row)
        try:
            m=read(run/'manifest.json');cfg=read(RUNS/f'full-{key}'/'config.resolved.json')
            if m['status']!='complete' or m['failures'] or m['selected_frames']!=cfg['selected_frames']:
                raise ValueError('incomplete or changed readout trajectory')
            if m['mapping_source']['sha256']!=record(Path(m['mapping_source']['path']))['sha256']:
                raise ValueError('readout source changed')
            if m['publication']['gt_queries_filtered'] or m['publication']['geometry_deleted']:
                raise ValueError('readout changed GT or discarded native geometry')
            dataset=key if key!='Downtown' else 'tartanground'
            metrics=helper.finite(helper.evaluate_metrics(dataset,run,scope=cfg['scope']))
            if key=='semantickitti':
                from gmmapro.outdoor.unified_candidate import SK_NAMES
                metrics['class_iou']=dict(zip((n.replace(' ','-') for n in SK_NAMES),metrics['per_class_iou']))
            elif key=='Downtown':metrics['class_iou']=dict(zip(cfg['query_vocabulary'],metrics['per_class_iou']))
            row.update(status='validated_complete',frames=count,metrics=metrics,coverage=m['coverage'],publication=m['publication'],
                spatial_decode_s=m['spatial_decode_s'],evidence='Frozen full-trajectory readout diagnostic, NOT rerun online mapping',
                sources=[record(run/f) for f in ('manifest.json','raw_predictions/gmmap.npz')])
        except Exception as exc:
            row['status']='validation_failed';failures.append(dict(scene=scene,condition='U15-RS',error=str(exc)))
    diagnostic=RUNS/'readout-Downtown'
    retry=diagnostic/'evaluation_gpu_retry/summary.json'
    if retry.exists():
        m=read(diagnostic/'manifest.json');s=read(retry);cfg=read(RUNS/'full-Downtown/config.resolved.json')
        if s['artifacts']['ground_truth']['sha256']!=cfg['scope']['ground_truth_sha256'] or s['protocol']!=dict(knn_k=5,voxel_m=1.):
            raise ValueError('retry changed protocol')
        v=s['metrics']
        rows.append(dict(scene='tartanground_Downtown_P0000',method='GMMap-U15-R',status='validated_recovered',frames=103,
            metrics=dict(semantic_miou=v['miou'],semantic_fmiou=v['fmiou'],semantic_accuracy=v['accuracy'],
                semantic_macc=float(np.mean([t/(t+f) for t,f in zip(v['tp'],v['fn']) if t+f>0])),
                class_iou=dict(zip(cfg['query_vocabulary'],v['per_class_iou'])),instance=None),
            coverage=m['coverage'],sources=[record(diagnostic/'manifest.json'),record(retry)],
            evidence='Extra Downtown publication ablation; not a cross-dataset candidate'))
        incidents.append(dict(scene='Downtown U15-R',original_failure=m['failures'],
            resolution='same raw prediction and official evaluator retried on explicitly selected GPU6',result=record(retry)))
    if failures:raise RuntimeError(json.dumps(failures))  # do not publish unvalidated final tables
    a.output.mkdir(parents=True,exist_ok=True)
    reference={r['scene']:r for r in rows if r['method']=='GMMap-U7'}
    ours={r['scene']:r for r in rows if r['method']=='GMMap-U15'}
    deltas={scene:{key:ours[scene]['metrics'][key]-reference[scene]['metrics'][key]
        for key in ('semantic_miou','semantic_fmiou','semantic_macc')} for scene in scenes}
    payload=dict(status='complete',rows=rows,native_geometry_parity=native_parity,paired_U7_semantic_delta=deltas,
        failures=failures,recovered_operational_incidents=incidents,promoted=False,seed=0,seed_std=None,bootstrap95=None,
        scope='Three full DEVELOPMENT scenes, one per dataset. Different ontologies/protocols; no pooled macro or significance claim.',
        instance_NA='TartanGround persistent instance GT unverified; RayFronts/NACLIP/Trident semantic maps do not supply official persistent instance IDs.',
        realtime_scope='Cached FastSAM; excludes proposal generation. Torch VRAM excludes native CUDA. Snapshot not full resume state.')
    (a.output/'scene_wise.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    methods_plot=['GMMap-U7','GMMap-U15','GMMap-U15-RS','RayFronts','OVI-adapted','FindAnything (configured frontend)']
    fig,axs=plt.subplots(1,2,figsize=(13,4))
    for ax,metric in zip(axs,('semantic_miou','semantic_fmiou')):
        for j,method in enumerate(methods_plot):
            values=[]
            for _,scene,_ in SCENES:
                chosen=('FindAnything-StereoSmall-adapted' if scene=='kitti360_0000' else 'FindAnything-adapted') if method.startswith('FindAnything (') else method
                values.append(next((r['metrics'].get(metric,np.nan) for r in rows if r['scene']==scene and r['method']==chosen and r.get('metrics')),np.nan))
            ax.bar(np.arange(3)+(j-2.5)*.13,values,.13,label=method)
        ax.set_xticks(range(3));ax.set_xticklabels([s[0] for s in SCENES]);ax.set_title(metric);ax.set_ylim(0,1)
    axs[0].legend(fontsize=8);fig.suptitle('Full registered trajectories; FindAnything KITTI = approved StereoSmall, not sparse-depth diagnostic')
    fig.tight_layout();fig.savefig(a.output/'semantic-comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,4))
    for ax,scene,title in zip(axs,('kitti360_0000','semantickitti_08'),('KITTI-360 official class-aware AP50','SemanticKITTI scan-macro F1@50 (NOT AP)')):
        selected=[r for r in rows if r['scene']==scene and r['method'] in {'GMMap-U7','GMMap-U15','GMMap-U15-RS','OVI-adapted',
            'FindAnything-StereoSmall-adapted' if scene=='kitti360_0000' else 'FindAnything-adapted'}]
        values=[r['metrics'].get('instance_ap50',(r['metrics'].get('instance') or {}).get('one_to_one_f1_50')) for r in selected]
        ax.bar(np.arange(len(selected)),values);ax.set_xticks(np.arange(len(selected)))
        ax.set_xticklabels([r['method'] for r in selected],rotation=30,ha='right',fontsize=8);ax.set_title(title);ax.set_ylim(0,.6)
    fig.tight_layout();fig.savefig(a.output/'instance-comparison.png',dpi=160);plt.close(fig)
    audits={}
    for key,scene,_ in SCENES:
        run=RUNS/f'full-{key}';timing=read(run/'timing.json')
        fig,ax=plt.subplots(figsize=(11,3.5))
        for metric in ('geometry_s','tracking_s','component_evidence_s','language_s','latency_s'):
            ax.plot([r[metric] for r in timing],label=metric,lw=.65)
        ax.set(xlabel='Selected frame index',ylabel='Seconds',title=scene+' (cached proposals, not end-to-end FPS)');ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(a.output/f'timing-{key}.png',dpi=150);plt.close(fig)
        support_figure(key,run,a.output)
        helper.plot_class_comparison(scene,rows,a.output,primary_method='GMMap-U15-RS')
        support_figure(key+'-readout',RUNS/f'supported-{key}',a.output)
        audits[key]=lifecycle_audit(run,key,a.output)
    (a.output/'lifecycle_audit.json').write_text(json.dumps(audits,indent=2,allow_nan=False)+'\n')
    downtown_gt_audit(a.output)
    fragment_path=RUNS/'fragment-audit.json'
    fragment=read(fragment_path)
    if any(len(fragment['rows'].get(name,[]))!=4071 for name in ('U7','U15','U15-RS')):
        raise ValueError('fragment audit must include all 4071 scans for each condition')
    fragment_summary=dict(aggregate=fragment['aggregate'],protocol=fragment['protocol'],
        source=record(fragment_path),evaluation_sources=fragment['source'],code=fragment['code'],
        gt_used_only_for_audit=True)
    (a.output/'fragment_audit.json').write_text(json.dumps(fragment_summary,indent=2,allow_nan=False)+'\n')
    fig,ax=plt.subplots(figsize=(9,4))
    for j,metric in enumerate(('fragment_fraction','merge_fraction','unlabeled_thing_fraction')):
        ax.bar(np.arange(3)+(j-1)*.24,[fragment['aggregate'][n][metric] for n in ('U7','U15','U15-RS')],.24,label=metric)
    ax.set_xticks(range(3));ax.set_xticklabels(['U7','U15','U15-RS'])
    ax.set_ylim(0,1);ax.set_title('SemanticKITTI 08: all 4071 scans; GT diagnostics, not AP')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/'fragment-merge-SemanticKITTI.png',dpi=160);plt.close(fig)
    def fmt(value):return 'N/A' if value is None else f'{value:.4f}'
    lines=['# U15：三个数据集完整开发验证','',
        '固定一套新架构；不是按场景选赢家。种子0，不是最终主表或显著性结论。',
        '全量GT/查询代码沿用既有基线；FastSAM缓存复用，mapping延迟不等于端到端实时。',
        'KITTI-360为955选定帧、44GT窗口；SemanticKITTI08为4071帧；Downtown为103选定帧。','',
        '| 场景 | 方法 | mIoU | f-mIoU | mAcc | 实例 AP25/F1@25 | AP50/F1@50 | AP75/F1@75 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for key,scene,_ in SCENES:
        for row in [r for r in rows if r['scene']==scene]:
            m=row.get('metrics') or {};ins=m.get('instance') or {}
            values=[m.get('instance_ap'+t,ins.get('one_to_one_f1_'+t)) for t in ('25','50','75')]
            lines.append('| '+scene+' | '+row['method']+' | '+' | '.join(fmt(v) for v in [m.get('semantic_miou'),m.get('semantic_fmiou'),m.get('semantic_macc')]+values)+' |')
    lines+=['','KITTI-360列是官方building/car AP；SemanticKITTI列是逐scan匹配F1，不是AP；TG实例无可靠持久GT则N/A。',
        'U15-RS仅重放冻结轨迹的解码：稳定轨迹观测支持重挂接、允许一次有效语言向量、仅发布有语言的表面。',
        '原生完整几何仍保留；GT查询点与原官方kNN/距离截断完全不变。这不是新的在线完整运行，不能宣称其FPS。',
        'FindAnything-StereoSmall 是用户已下载Small权重适配，并非论文默认UniMatch-SLAM；基线适配边界保留在JSON源记录。','',
        '| 场景 | geometry s | tracking s | component evidence s | language s | mean/P95 latency s | snapshot MiB | unlabeled semantic |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,scene,_ in SCENES:
        s=ours[scene]['resources'];t=s['timing']
        lines.append(f"| {key} | {t['geometry_s']['mean']:.3f} | {t['tracking_s']['mean']:.3f} | {t['component_evidence_s']['mean']:.3f} | {t['language_s']['mean']:.3f} | {t['latency_s']['mean']:.3f}/{t['latency_s']['p95']:.3f} | {s['total_snapshot_bytes']/2**20:.1f} | {s['semantic_unlabeled_fraction']:.3f} |")
    lines+=['','SemanticKITTI的补充实例/全景指标：','',
        '| 方法 | matched instance mIoU | PQ | LSTQ |','|---|---:|---:|---:|']
    for row in [r for r in rows if r['scene']=='semantickitti_08']:
        m=row['metrics'];ins=m.get('instance') or {};pan=m.get('panoptic') or {};four=m.get('four_d_panoptic') or {}
        lines.append('| '+row['method']+' | '+' | '.join(fmt(v) for v in [ins.get('matched_instance_miou'),pan.get('pq_mean'),four.get('lstq')])+' |')
    lines+=['','SemanticKITTI完整4071帧GT错误审计（不是官方AP）：','',
        '| 方法 | GT碎片率 | 预测误合并率 | thing点未标注率 | 每scan预测实例数 |',
        '|---|---:|---:|---:|---:|']
    for name in ('U7','U15','U15-RS'):
        v=fragment['aggregate'][name]
        lines.append('| '+name+' | '+' | '.join(fmt(v[k]) for k in ('fragment_fraction','merge_fraction','unlabeled_thing_fraction','predicted_instances'))+' |')
    lines+=['','定义：官方有效点、thing类1–8、区域至少50点；同一GT有两个正预测ID各覆盖至少10%即碎片，',
        '同一预测覆盖两个GT物体各占预测至少10%即误合并。前两项scan宏均值，未标注率按thing点数加权。',
        '这里未标注还包含被分类为stuff的点；不等同于没有几何覆盖。raw逐帧统计保留在/runs。',
        'U15的低碎片/误合并率不能解释为更好，因为85.3%的thing点没有正thing身份。',
        'RS恢复支持后碎片率升到45.1%（U7为6.7%），误合并率12.9%接近U7的13.2%；直接支持当前主要身份问题是过分割。']
    lines+=['','快照含原生图、对象语言、稀疏分布和track coreset；不是只报高斯字节，也不是完整可恢复状态。',
        '几何表示全部有效深度，不代表全部表面有视觉身份/语言证据。未标注率这里是导出表面诊断，非GT召回。',
        '图：semantic-comparison、各场景逐类比较、timing、geometry-identity（含occupied/free椭球行）。',
        '换词表/空语言/free隔离/lineage/多实例局部竞争的确定性测试见tests/test_outdoor_parallel_entities.py。',
        '原始预测、manifest、resolved配置、对象语言快照在/runs/outdoor-parallel-entity-20260920。','',
        '复现：`PYTHONPATH=src /opt/conda/envs/gmmappro/bin/python scripts/report-outdoor-parallel-entity.py`。']
    lines+=['','## 结论与定位','',
        '**不提升U15/RS为最优，不覆盖U7。尚未达到“实例/语义全面超过基线且基本实时”的目标。**','',
        '1. 原生几何哈希对照见scene_wise.json。同一native地图的新身份/语言接口可以大幅掉分，不能归因于椭球拟合本身变差。',
        '2. 组件存活多帧、轨迹多帧和语言多次观测的交集产生严重覆盖损失。R在不重新积分深度的情况下恢复大量观测支持；RS只发布有语言的语义表面，未删除完整几何或GT查询。',
        '3. 解除覆盖门槛后仍落后：本轮同时取消了U7强结构语义头、改了区域分配/聚合和最终实例decoder，不能把剩余差距单独归给CLIP或GMM。需要进一步保持前端证据一致的消融。',
        '4. residual patch是区域而非物体，把这些region ID直接当最终instance会碎片化；当前跟踪没有物体级跨片段合并。这与较好的语义覆盖不矛盾。KITTI AP本身还依赖building/car类别正确。',
        '5. geometry、tracking、语言分项时间分别列出。更低的mapping延迟不是端到端实时；原始传感器帧率、缓存前端、最终批量导出都必须分别说明。',
        '6. 对象/区域数与track coreset增多会抵消GMM的存储优势。最终快照计入这些成本，不能只报native map的字节数。','',
        '下一步应先固定U7前端证据做身份/语言接口的单因素桥接，并区分物体track与背景region；不继续根据三个数据集均值搜索半径，也不通过改GT类别或删失败场景抬分。',
        '方向上仍保留几何与身份并行、对象级词向量和查询时词表；本轮只证明接口可实现及发现错误门槛，不证明这套初始区域/跟踪方案已最优。','',
        '### RS相对U7逐类差异（诊断，不作阈值调优）','']
    class_deltas={}
    for key,scene,_ in SCENES:
        r=next(r for r in rows if r['scene']==scene and r['method']=='GMMap-U15-RS')
        names=r['metrics']['class_iou']
        b=reference[scene]['metrics'];bc=b.get('class_iou')
        if bc is None:
            cfg=read(RUNS/f'full-{key}'/'config.resolved.json')
            bc=dict(zip(cfg['query_vocabulary'],b['per_class_iou']))
        bc={n.replace('-',' '):v for n,v in bc.items()}
        differences=sorted([dict(name=n,old=bc[n.replace('-',' ')],new=v,delta=v-bc[n.replace('-',' ')])
            for n,v in names.items() if v is not None and bc.get(n.replace('-',' ')) is not None],key=lambda d:d['delta'])
        class_deltas[scene]=differences
        lines.append('- '+scene+'，下降最多：'+', '.join(f"{d['name']} {d['old']:.3f}→{d['new']:.3f}" for d in differences[:4])+'；改善项：'+
            (', '.join(f"{d['name']} {d['old']:.3f}→{d['new']:.3f}" for d in reversed(differences) if d['delta']>0) or '无')+'。')
    (a.output/'class_deltas.json').write_text(json.dumps(class_deltas,indent=2,allow_nan=False)+'\n')
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(deltas,indent=2))


if __name__=='__main__':main()
