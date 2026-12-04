#!/usr/bin/env python3
"""Validate U16's full development trajectories; reuse frozen baseline results."""
import argparse
import importlib.util
import json
import csv
import html
import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
SCENES=[('kitti360','kitti360_0000',955),('semantickitti','semantickitti_08',4071),('tartanground','tartanground_Downtown_P0000',103)]


def read(path): return json.loads(Path(path).read_text())
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def validate_run(run,count,reference,config_digest):
    m=read(run/'manifest.json');cfg=read(run/'config.resolved.json');summary=read(run/'summary.json')
    if m['status']!='complete' or m['failures']:
        raise ValueError('incomplete or failed trajectory')
    if m['config']['sha256']!=config_digest or record(m['config']['path'])['sha256']!=config_digest:
        raise ValueError('configuration differs across scenes')
    if len(cfg['selected_frames'])!=count or summary['frames']!=count or cfg['selected_frames']!=reference:
        raise ValueError('frame protocol mismatch')
    if m['contract']['gt_in_mapping'] or m['contract']['vocabulary_in_identity']:
        raise ValueError('GT or vocabulary leaked into identity')
    for source in m['source_files']:
        # Validate the recorded immutable commit, not whatever branch is live
        # during report regeneration. Dirty algorithm runs still fail this check.
        relative=Path(source['path']).relative_to(ROOT)
        content=subprocess.check_output(['git','-C',str(ROOT),'show',m['commit']+':'+str(relative)])
        if hashlib.sha256(content).hexdigest()!=source['sha256']:
            raise ValueError('source did not match the recorded commit: '+source['path'])
    state=read(run/'maps/scene_entity_state.json')
    if any(int(k)%2!=1 or int(v)%2!=1 for k,v in state['aliases'].items()):
        raise ValueError('context entered object reconciliation')
    with np.load(run/'raw_predictions/identity_surface.npz') as z:
        if np.any(z['instance_ids'][z['entity_ids']%2==0]):
            raise ValueError('context exported as instance')
    with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as z:
        if np.any(z['semantic_labels']): raise ValueError('Gaussian contains class labels')
    return m,cfg,summary,state


def fmt(x): return 'N/A' if x is None else f'{x:.4f}'


def downtown_errors(runs,output,candidate):
    paths={'U7':Path('/runs/outdoor-common-environments-v1/full-U7-Downtown/evaluation/official_aligned_prediction.npz'),
           candidate:runs/'full-tartanground/evaluation/official_aligned_prediction.npz'}
    if candidate!='U16':paths['U16']=Path('/runs/outdoor-scene-entity-20260921/full-tartanground/evaluation/official_aligned_prediction.npz')
    xyz=gt=None;predictions={}
    for name,path in paths.items():
        with np.load(path) as z:
            if xyz is None:xyz=z['xyz'];gt=z['ground_truth']
            else:
                np.testing.assert_array_equal(xyz,z['xyz']);np.testing.assert_array_equal(gt,z['ground_truth'])
            predictions[name]=z['prediction']
    vocab=read(runs/'full-tartanground/config.resolved.json')['query_vocabulary']
    n=max(vocab.values())+1
    audit={}
    for name,pred in predictions.items():
        matrix=np.bincount(gt.astype(np.int64)*n+pred.astype(np.int64),minlength=n*n).reshape(n,n)
        audit[name]=dict(confusion=matrix.tolist(),gt_counts=matrix.sum(axis=1).tolist(),
                         unlabelled_per_class=matrix[:,0].tolist())
    (output/'Downtown-GT-confusion.json').write_text(json.dumps(dict(class_vocabulary=vocab,methods=audit,
        sources={name:record(path) for name,path in paths.items()},gt_queries_unchanged=True),indent=2)+'\n')
    colors=np.random.default_rng(17).uniform(.12,.9,(n,3));colors[0]=.6
    sample=np.linspace(0,len(gt)-1,min(50000,len(gt))).astype(int)
    fig,axs=plt.subplots(len(predictions)+1,2,figsize=(12,3.3*(len(predictions)+1)),sharex=True,sharey=True)
    for i,(name,pred) in enumerate([('GT',gt)]+list(predictions.items())):
        error=np.where(gt==0,0,np.where(pred==gt,1,np.where(pred==0,3,2)))
        palettes=(colors[pred[sample]],np.array(['gray','seagreen','crimson','black'])[error[sample]])
        for j,palette in enumerate(palettes):
            axs[i,j].scatter(xyz[sample,0],xyz[sample,2],c=palette,s=.35,rasterized=True)
            axs[i,j].set(aspect='equal',ylabel='World Z (m)',title=name+(' semantic IDs' if j==0 else ' green correct / red wrong / black unknown'))
    fig.suptitle('Downtown — identical official GT query points, no reflection or selected-pixel filtering')
    fig.tight_layout();fig.savefig(output/'Downtown-GT-errors.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('/runs/outdoor-scene-entity-20260921'))
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_scene_entity_20260921')
    p.add_argument('--candidate',choices=('U16','U16O'),default='U16')
    p.add_argument('--audit-root',type=Path,default=Path('/runs/outdoor-scene-entity-20260921'))
    p.add_argument('--prior-report',type=Path)
    a=p.parse_args()
    primary='GMMap-'+a.candidate
    helper=load('u16_metrics','report-outdoor-unified-candidate.py')
    graphics=load('u16_geometry','report-outdoor-parallel-entity.py')
    source=ROOT/'reports/latest/outdoor_parallel_entity_20260920/scene_wise.json'
    baseline=read(source)
    rows=[dict(r,reused_from=record(source)) for r in baseline['rows'] if r['method']!='GMMap-U15-R']
    if a.prior_report:
        previous=read(a.prior_report)
        if previous['status']!='complete' or previous['failures']:raise ValueError('invalid prior report')
        rows.extend(dict(r,reused_from=record(a.prior_report)) for r in previous['rows'] if r['method']=='GMMap-U16')
    config_name='outdoor_scene_entity_owned_v1.json' if a.candidate=='U16O' else 'outdoor_scene_entity_v1.json'
    config_digest=record(ROOT/'configs/benchmark'/config_name)['sha256']
    failures=[];parity={};lifecycle={};control_parity={}
    for dataset,scene,count in SCENES:
        run=a.runs/f'full-{dataset}'
        key='Downtown' if dataset=='tartanground' else dataset
        old=Path('/runs/outdoor-parallel-entity-20260920')/f'full-{key}'
        row=dict(scene=scene,method=primary,status='pending',metrics=None)
        rows.append(row)
        try:
            m,cfg,s,state=validate_run(run,count,read(old/'config.resolved.json')['selected_frames'],config_digest)
            metrics=helper.finite(helper.evaluate_metrics(dataset,run,scope=cfg['scope']))
            if dataset=='semantickitti':
                from gmmapro.outdoor.unified_candidate import SK_NAMES
                metrics['class_iou']=dict(zip((n.replace(' ','-') for n in SK_NAMES),metrics['per_class_iou']))
            elif dataset=='tartanground':
                metrics['class_iou']=dict(zip(cfg['query_vocabulary'],metrics['per_class_iou']))
            row.update(status='validated_complete',frames=count,metrics=metrics,resources=s,
                       sources=[record(run/f) for f in ('manifest.json','config.resolved.json','summary.json','raw_predictions/gmmap.npz')])
            native=[record(old/'maps/map.gmmap'),record(run/'maps/map.gmmap')]
            parity[scene]=dict(identical=native[0]['sha256']==native[1]['sha256'],sources=native)
            lifecycle[scene]=state['statistics']
            if a.candidate=='U16O':
                control=a.audit_root/f'full-{dataset}'
                first=control/'maps/object_language_bank.npz';second=run/'maps/object_language_bank.npz'
                with np.load(first) as x,np.load(second) as y:
                    identical=set(x.files)==set(y.files) and all(
                        np.array_equal(x[k],y[k],equal_nan=True) if x[k].dtype.kind in 'fc' else np.array_equal(x[k],y[k])
                        for k in x.files)
                same_identity=read(control/'maps/scene_entity_state.json')==state
                if not identical or not same_identity:raise ValueError('owned-support control changed tracking or language')
                control_parity[scene]=dict(language_arrays_identical=True,identity_state_identical=True,
                    nan_policy='Missing spatial metadata NaNs compare equal; actual feature/moment arrays exact',
                    sources=[record(first),record(second),record(control/'maps/scene_entity_state.json'),record(run/'maps/scene_entity_state.json')])
        except Exception as error:
            row['status']='validation_failed';failures.append(dict(scene=scene,error=str(error)))
    if failures:
        raise RuntimeError(json.dumps(failures))  # never publish a partial final table
    a.output.mkdir(parents=True,exist_ok=True)
    downtown_errors(a.runs,a.output,a.candidate)
    comparisons={}
    for _,scene,_ in SCENES:
        ours=next(r for r in rows if r['scene']==scene and r['method']==primary)['metrics']
        old=next(r for r in rows if r['scene']==scene and r['method']=='GMMap-U7')['metrics']
        comparisons[scene]={k:ours[k]-old[k] for k in ('semantic_miou','semantic_fmiou','semantic_macc')}
    proposal_audit={dataset:dict(read(a.audit_root/f'proposal-depth-audit-{dataset}.json'),
                    report_source=record(a.audit_root/f'proposal-depth-audit-{dataset}.json')) for dataset,_,_ in SCENES}
    diagnostic_paths=[a.runs/'kitti-instance-audit.json',a.runs/'fragment-audit.json']
    diagnostics={}
    for p in diagnostic_paths:
        if not p.exists():continue
        audit=read(p)
        counts={key:len(value) for key,value in audit.pop('rows').items()}
        expected=44 if p.stem.startswith('kitti') else 4071
        if any(n!=expected for n in counts.values()):raise ValueError('partial diagnostic trajectory')
        diagnostics[p.stem]=dict(audit,source=record(p),raw_row_counts=counts,
                                raw_rows='Full per-window/scan records retained in the hashed /runs source, not duplicated in git')
    if 'fragment-audit' in diagnostics:
        d=diagnostics['fragment-audit']
        prior_path=ROOT/'reports/latest/outdoor_parallel_entity_20260920/fragment_audit.json'
        prior=read(prior_path)
        if d['protocol']!=prior['protocol']:raise ValueError('fragment diagnostic protocols differ')
        merged={'U7':prior['aggregate']['U7']}
        d['reused_aggregates']=[record(prior_path)]
        if a.prior_report and 'fragment-audit' in previous.get('instance_diagnostics',{}):
            older=previous['instance_diagnostics']['fragment-audit']
            if older['protocol']!=d['protocol']:raise ValueError('prior fragment diagnostic protocol differs')
            merged.update(older['aggregate']);d['reused_aggregates'].append(record(a.prior_report))
        merged.update(d['aggregate']);d['aggregate']=merged
    payload=dict(status='complete',rows=rows,failures=failures,seed=0,seed_std=None,bootstrap95=None,
                 scope='Three full registered DEVELOPMENT trajectories, not whole datasets. No pooled cross-ontology mean or significance claim.',
                 promoted=False,paired_U7_delta=comparisons,native_geometry_parity=parity,lifecycle=lifecycle,proposal_budget_audit=proposal_audit,
                 instance_diagnostics=diagnostics,
                 controlled_support_ablation_parity=control_parity,
                 instance_protocol='KITTI official building/car AP; SK scan-macro F1 not AP; TG persistent instance GT unavailable. Semantic-only baselines have no persistent instance outputs.',
                 timing_scope='Cached FastSAM excluded; mapping time not end-to-end FPS. Torch peak excludes native CUDA. Snapshot is not full resumable state.')
    (a.output/'scene_wise.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    for name,audit in diagnostics.items():
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        names=list(audit['aggregate'])
        for i,k in enumerate(('fragment_fraction','merge_fraction')):
            axs[0].bar(np.arange(len(names))+(i-.5)*.3,[audit['aggregate'][n][k] for n in names],.3,label=k)
        fields=('best_iou_ignoring_category','best_iou_matching_category') if name.startswith('kitti') else ('unlabeled_thing_fraction',)
        for i,k in enumerate(fields):
            axs[1].bar(np.arange(len(names))+(i-(len(fields)-1)/2)*.3,[audit['aggregate'][n][k] for n in names],.3,label=k)
        for ax in axs:ax.set_xticks(range(len(names)));ax.set_xticklabels(names);ax.set_ylim(0,1);ax.legend(fontsize=8)
        fig.suptitle(name+' — GT diagnostics, not official AP');fig.tight_layout();fig.savefig(a.output/(name+'.png'),dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar([d for d,_,_ in SCENES],[proposal_audit[d]['mean_union_recall'] for d,_,_ in SCENES])
    ax.set(ylim=(0,1),ylabel='Selected-mask union / all-proposal union',
           title='12 fixed sensor frames per dataset, valid-depth gate; NOT GT recall')
    fig.tight_layout();fig.savefig(a.output/'proposal-budget-coverage.png',dpi=160);plt.close(fig)
    methods=['GMMap-U7','GMMap-U15-RS',primary,'RayFronts','OVI-adapted','FindAnything (configured)']
    def chosen(method,scene):
        return ('FindAnything-StereoSmall-adapted' if scene=='kitti360_0000' else 'FindAnything-adapted') if method.startswith('FindAnything (') else method
    def metric(method,scene,key):
        r=next((r for r in rows if r['scene']==scene and r['method']==chosen(method,scene)),None)
        return np.nan if not r else r['metrics'].get(key,np.nan)
    fig,axs=plt.subplots(1,3,figsize=(16,4))
    for ax,key in zip(axs,('semantic_miou','semantic_fmiou','semantic_macc')):
        for i,method in enumerate(methods):
            ax.bar(np.arange(3)+(i-2.5)*.13,[metric(method,s,key) for _,s,_ in SCENES],.13,label=method)
        ax.set_xticks(range(3));ax.set_xticklabels(['KITTI3600000','SK08','Downtown']);ax.set_ylim(0,1);ax.set_title(key)
    axs[0].legend(fontsize=7);fig.tight_layout();fig.savefig(a.output/'semantic-comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,4))
    for ax,(_,scene,_) in zip(axs,SCENES[:2]):
        selected=[r for r in rows if r['scene']==scene and r['method'] in [chosen(m,scene) for m in methods] and (r['metrics'].get('instance_ap50') is not None or r['metrics'].get('instance'))]
        for j,t in enumerate(('25','50','75')):
            values=[r['metrics'].get('instance_ap'+t,(r['metrics'].get('instance') or {}).get('one_to_one_f1_'+t)) for r in selected]
            ax.bar(np.arange(len(selected))+(j-1)*.25,values,.25,label=t)
        ax.set_xticks(range(len(selected)));ax.set_xticklabels([r['method'] for r in selected],rotation=30,ha='right',fontsize=8)
        ax.set_title(scene+(' official AP' if scene.startswith('kitti') else ' scan-macro F1 (not AP)'));ax.legend()
    fig.tight_layout();fig.savefig(a.output/'instance-comparison.png',dpi=160);plt.close(fig)
    for dataset,scene,_ in SCENES:
        run=a.runs/f'full-{dataset}';timing=read(run/'timing.json')
        graphics.support_figure(dataset,run,a.output,instance_caption='Instance IDs (gray = context or no stable proposal identity)')
        helper.plot_class_comparison(scene,rows,a.output,primary_method=primary)
        fig,axs=plt.subplots(2,1,figsize=(11,6))
        for k in ('geometry_s','tracking_s','component_evidence_s','language_s','reconciliation_s','latency_s'):
            axs[0].plot([r[k] for r in timing],label=k,lw=.7)
        for k in ('proposal_fragments','context_regions','active_aliases','rollbacks'):
            axs[1].plot([r[k] for r in timing],label=k,lw=.8)
        axs[0].set_ylabel('Seconds (cached proposals)');axs[1].set_ylabel('Count');axs[1].set_xlabel('Selected frame index')
        for ax in axs:ax.legend(fontsize=8)
        fig.suptitle(scene);fig.tight_layout();fig.savefig(a.output/f'timing-lifecycle-{dataset}.png',dpi=160);plt.close(fig)
    lines=['# '+a.candidate+' 场景实体：三个数据集完整开发验证','',
           '同一冻结配置；955 / 4071 / 103 选定帧。Seed 0 开发，非最终主表、非显著性证明。',
           'DAAAM 启发的片段/物体分层；没有使用 SAM3，不声称复现 DAAAM。','',
           '| 场景 | 方法 | semantic mIoU | f-mIoU | mAcc | AP25/F1@25 | AP50/F1@50 | AP75/F1@75 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for _,scene,_ in SCENES:
        for r in (r for r in rows if r['scene']==scene):
            m=r['metrics'];ins=m.get('instance') or {}
            values=[m.get(k) for k in ('semantic_miou','semantic_fmiou','semantic_macc')]+[m.get('instance_ap'+t,ins.get('one_to_one_f1_'+t)) for t in ('25','50','75')]
            lines.append('| '+scene+' | '+r['method']+' | '+' | '.join(fmt(x) for x in values)+' |')
    lines+=['','KITTI 是 building/car 官方 AP；SK 是逐 scan 匹配 F1，不能称为 AP。',
            'TG 持久实例 GT 未核验、RayFronts 等无原生持久实例输出，实例填 N/A。',
            'FindAnything KITTI StereoSmall 是获准权重适配，不是论文默认 UniMatch-SLAM；保留其他适配条件。','',
            '| 场景 | mean/P95 latency s | geometry s | tracking s | reconciliation s | snapshot MiB | aliases / rollback |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in (r for r in rows if r['method']==primary):
        s=r['resources'];t=s['timing'];tr=s['tracks']
        lines.append(f"| {r['scene']} | {t['latency_s']['mean']:.3f}/{t['latency_s']['p95']:.3f} | {t['geometry_s']['mean']:.3f} | {t['tracking_s']['mean']:.3f} | {t['reconciliation_s']['mean']:.3f} | {s['total_snapshot_bytes']/2**20:.1f} | {tr['active_aliases']} / {tr['rollbacks']} |")
    lines+=['','快照包含 coreset、语言矩、alias 状态、稀疏证据、native occupied/free 图；不是完整恢复状态。',
            '缓存 FastSAM 未计入 mapping 时间，不能宣称端到端实时。','',
            '## 与 U7 的逐场景差值','']
    for scene,delta in comparisons.items():
        lines.append(f"- {scene}：semantic mIoU {delta['semantic_miou']:+.4f}，f-mIoU {delta['semantic_fmiou']:+.4f}，mAcc {delta['semantic_macc']:+.4f}。")
    lines+=['','## 逐类失败集（诊断，不用于逐场景调参）','']
    for _,scene,_ in SCENES:
        own=next(r['metrics'].get('class_iou',{}) for r in rows if r['scene']==scene and r['method']==primary)
        for ref in ('GMMap-U7','RayFronts'):
            other=next(r['metrics'].get('class_iou',{}) for r in rows if r['scene']==scene and r['method']==ref)
            paired=sorted(((own[n]-v,n,v,own[n]) for n,v in other.items() if v is not None and own.get(n) is not None))
            lines.append('- '+scene+' 相比 '+ref+' 下降最大的类别：'+', '.join(f'{n} {v:.3f}→{o:.3f}' for _,n,v,o in paired[:5])+'。')
    lines+=['','## GT-free 前端预算审计','',
            '每场景均匀抽取 12 个缓存帧，按实际深度有效性筛选，再检查小面积优先的 48-mask 预算。',
            '保留比例是二维提议联合覆盖，不是 GT 召回、不是准确率。审计未改变运行参数。']
    for dataset,_,_ in SCENES:
        lines.append(f"- {dataset}：平均保留联合覆盖 {proposal_audit[dataset]['mean_union_recall']:.1%}。")
    for name,audit in diagnostics.items():
        lines+=['','## '+name+'（GT 只用于诊断）','',audit['protocol'],'']
        for method,values in audit['aggregate'].items():
            lines.append('- '+method+'：'+', '.join(f'{k}={v:.4f}' for k,v in values.items())+'。')
    lines+=['','## SemanticKITTI 补充指标','',
            '| 方法 | matched instance mIoU | PQ | LSTQ |','|---|---:|---:|---:|']
    for r in (r for r in rows if r['scene']=='semantickitti_08'):
        m=r['metrics'];ins=m.get('instance') or {};pan=m.get('panoptic') or {};four=m.get('four_d_panoptic') or {}
        lines.append('| '+r['method']+' | '+' | '.join(fmt(v) for v in [ins.get('matched_instance_miou'),pan.get('pq_mean'),four.get('lstq')])+' |')
    lines+=['','不自动提升候选为最佳。若未达到现有参考，保留负结果并定位身份/语义支持原因，不按场景换配置。',
            '原生地图哈希、逐类 IoU、资源和所有源文件 SHA 见 scene_wise.json。',
            '图中包含 occupied/free 椭球行、实例与语义行、逐类基线对比、性能和生命周期。',
            '复现：`PYTHONPATH=src /opt/conda/envs/gmmappro/bin/python scripts/report-outdoor-scene-entity.py`。']
    if any(d['semantic_miou']<0 for d in comparisons.values()):
        lines+=['','## 本轮结论：未通过精度门控，不替换已有参考','',
            '已证实：新的实例先行开放查询接口可以大幅降低分割精度；原生 GMM 哈希对照用于隔离几何变化。',
            'KITTI 的无类别最佳重叠诊断仍明显落后时，不能只归因于语义分类，也不能通过换文本词表修复实例碎片。',
            'U16O 保留完整提议用于跟踪，但最终只用逐帧独占像素支持；该单因素修正未使 KITTI/Downtown 恢复到 U7，说明覆盖归属不是唯一原因。',
            '当前重识别只允许时间区间不相交的片段合并。同一时刻属于一个物体的多个部件被禁止合并，是需验证的结构性限制。',
            'KITTI 官方实例类包含 building：未被提议覆盖的建筑若只留在 context 语义层、instance=0，也会造成建筑身份空洞；背景上下文不等于永远不需要结构对象。',
            '48 个小面积优先提议也会漏掉主体区域；覆盖审计证明预算损失，但不等于证明更换排序一定提高 AP。',
            '下一轮应区分 part-of / mutually-exclusive / unknown，再评估物体级前端和重投影关联；不继续统一缩小所有高斯。',
            'DAAAM 借鉴范围见 docs/47：其完整系统使用跟踪、片段/对象层和描述性特征协调，不能简化为一次低阈值空间合并。',
            '本轮开始时 SAM3 官方下载返回401；结束时发现用户上传权重并核验归档至 /checkpoints/SAM3/sam3.pt，但尚未部署其隔离环境或运行推理。所有本文数据仍是 FastSAM + text-free NACLIP/CLIP，不是 SAM3 或 SigLIP 结果。',
            '计算均在共享服务器、最多两张物理卡；并发与缓存前端影响延迟，不能声称隔离端到端实时或显著性。']
    if a.candidate=='U16O':
        lines+=['', '本报告复现命令：`PYTHONPATH=src /opt/conda/envs/gmmappro/bin/python scripts/report-outdoor-scene-entity.py --candidate U16O --runs /runs/outdoor-scene-entity-owned-20260921 --output reports/latest/outdoor_scene_entity_owned_20260921 --prior-report reports/latest/outdoor_scene_entity_20260921/scene_wise.json`。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    fields=['scene','method','status','semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy',
            'instance_ap25','instance_ap50','instance_ap75','matched_instance_miou','scan_f1_25','scan_f1_50','scan_f1_75']
    with (a.output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for r in rows:
            m=r['metrics'];ins=m.get('instance') or {}
            line={key:r.get(key,m.get(key)) for key in fields}
            line['matched_instance_miou']=ins.get('matched_instance_miou')
            line.update({'scan_f1_'+t:ins.get('one_to_one_f1_'+t) for t in ('25','50','75')})
            writer.writerow(line)
    cards='\n'.join('<figure><a href="'+html.escape(p.name)+'"><img loading="lazy" src="'+html.escape(p.name)+'"></a><figcaption>'+html.escape(p.stem)+'</figcaption></figure>'
                    for p in sorted(a.output.glob('*.png')))
    (a.output/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+a.candidate+' 完整开发验证</title>'
        '<style>body{font:16px sans-serif;margin:30px;background:#f7f7f7;color:#222}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:20px}figure{margin:0;padding:12px;background:white}img{width:100%}figcaption{padding:8px}</style>'
        '<h1>'+a.candidate+'：三数据集完整开发验证</h1><p>未通过精度门控，不替换已有参考。种子0开发结果，非显著性证明。点击图像查看原图。</p>'
        '<p><a href="README.md">技术分析与指标表</a> · <a href="comparison.csv">CSV对比表</a> · <a href="scene_wise.json">完整逐场景JSON与来源</a></p><main>'+cards+'</main></html>')
    print(json.dumps(dict(output=str(a.output),deltas=comparisons,failures=failures),indent=2))


if __name__=='__main__':main()
