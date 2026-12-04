#!/usr/bin/env python3
"""Validate U11--U14, including negative results and analytical no-op reuse."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
IDENTITY=Path('/runs/outdoor-identity-partition-20260920')
ONTOLOGY=Path('/runs/outdoor-ontology-20260920')
OLD=Path('/runs/outdoor-common-environments-v1')
SCENES=[('kitti360','kitti360_0000',955),('semantickitti','semantickitti_08',4071),
        ('Downtown','tartanground_Downtown_P0000',103),('Gascola','Gascola',112),
        ('SeasonalForestAutumn','SeasonalForestAutumn',145)]


def read(p):return json.loads(Path(p).read_text())
def module(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def validate_frontend(run,base,candidate,count):
    m=read(run/'manifest.json');b=read(base/'manifest.json')
    if m['failures'] or m['selected_frames']!=b['selected_frames'] or len(m['selected_frames'])!=count:
        raise ValueError('frame/failure mismatch')
    if m['unified_contract']['candidate']!=candidate or m['unified_contract']['gt_in_mapping']:
        raise ValueError('candidate or GT contract')
    cfg=read(run/'resolved_config.json');old=read(base/'resolved_config.json')
    from gmmapro.outdoor import load_extended_benchmark_json
    from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter,BASES
    scene=m['unified_contract']['scope']['scene']
    if scene=='Downtown':adapter=UnifiedCandidateAdapter('tartanground',candidate,run,6)
    else:
        extra=module('report_extra_adapter','run-tartanground-unified-extra.py')
        adapter=extra.ExtraTartanAdapter(scene,run,6,0,candidate,ROOT/'configs/benchmark/outdoor_common_environments_v1.json')
    registered=adapter.resolve(load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[candidate]))
    for key in ('input','evaluation','runtime','object_language_bank','gmmap','segmentation'):
        if cfg[key]!=registered[key]:raise ValueError('unregistered change: '+key)
        if candidate=='U14' and key!='segmentation' and cfg[key]!=old[key]:
            raise ValueError('U14 must preserve original setting: '+key)
    seg=copy.deepcopy(cfg['segmentation']);policy=seg['lightweight'].pop('structure_taxonomy_policy')
    expected={'U13':'coarse_ontology_v1','U14':'coarse_unknown_only_v2'}[candidate]
    # U13 intentionally changes reachable classes, hence proposal class lists.
    changed={k for k in set(seg)|set(old['segmentation']) if seg.get(k)!=old['segmentation'].get(k)}
    if policy!=expected or (candidate=='U14' and changed):raise ValueError('unregistered frontend change')
    native=[record(p/'maps/gmmap/map.gmmap') for p in (base,run)]
    if native[0]['sha256']!=native[1]['sha256']:raise ValueError('native geometry changed')
    changed_pixels=positive_changes=filled_pixels=0
    for fid in m['selected_frames']:
        with np.load(base/'frozen_predictions'/f'{fid:06d}.npz') as x,np.load(run/'frozen_predictions'/f'{fid:06d}.npz') as y:
            known=x['labels']>0
            diff=(x['labels']!=y['labels'])|(x['confidence']!=y['confidence'])
            positive_changes+=int(np.count_nonzero(diff&known));changed_pixels+=int(diff.sum())
            filled_pixels+=int(np.count_nonzero((x['labels']==0)&(y['labels']>0)))
    if candidate=='U14' and positive_changes:raise ValueError('U14 overwrote known visual evidence')
    with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as z:
        if np.any(z['semantic_labels'][z['is_free'].astype(bool)]):raise ValueError('free semantic leakage')
    return dict(native_map_exact=True,native_sources=native,changed_pixels=changed_pixels,
        changed_known_pixels=positive_changes,filled_unknown_pixels=filled_pixels,
        changed_segmentation_sections=sorted(changed),frames=count,policy=policy)


def get(rows,scene,method):
    if method=='FindAnything':
        method='FindAnything-StereoSmall-adapted' if scene=='kitti360_0000' else 'FindAnything-adapted'
    return next(r for r in rows if r['scene']==scene and r['method']==method)


def qualitative(key,scene,rows,output):
    files=[('U7',OLD/f'full-U7-{key}'/'evaluation/official_aligned_prediction.npz')]
    files += [(c,ONTOLOGY/f'full-{c}-{key}'/'evaluation/official_aligned_prediction.npz') for c in ('U13','U14')]
    xyz=gt=None;predictions={};sources=[];missing=[]
    for name,p in files:
        with np.load(p) as z:
            if xyz is None:xyz=z['xyz'].copy();gt=z['ground_truth'].copy()
            else:np.testing.assert_array_equal(xyz,z['xyz']);np.testing.assert_array_equal(gt,z['ground_truth'])
            predictions[name]=z['prediction'].copy();sources.append(record(p))
    for method in ('OVI-adapted','FindAnything'):
        r=get(rows,scene,method)
        paths=[Path(s['path']).parent/'official_aligned_prediction.npz' for s in r.get('sources',[]) if s['path'].endswith('/summary.json')]
        if paths and paths[0].exists():
            with np.load(paths[0]) as z:
                np.testing.assert_array_equal(xyz,z['xyz']);np.testing.assert_array_equal(gt,z['ground_truth'])
                predictions[method]=z['prediction'].copy();sources.append(record(paths[0]))
        else:missing.append(method)
    ray=OLD/f'rayfronts-{key}'/'raw_prediction.pt'
    if ray.exists():
        import torch
        z=torch.load(ray,map_location='cpu',weights_only=False)
        np.testing.assert_array_equal(xyz,z['semseg_pred_xyz'].numpy())
        predictions['RayFronts']=z['semseg_pred_index'].numpy();sources.append(record(ray))
    else:missing.append('RayFronts (metrics retained, raw query-aligned view unavailable)')
    names=list(get(rows,scene,'RayFronts')['metrics']['class_iou'])
    confusions={}
    for method,pred in predictions.items():
        matrix=np.bincount(gt.astype(np.int64)*(len(names)+1)+pred.astype(np.int64),
                          minlength=(len(names)+1)**2).reshape(len(names)+1,len(names)+1)
        entries=[]
        for label,name in enumerate(names,1):
            counts=matrix[label];total=int(counts.sum())
            ranked=np.argsort(-counts,kind='stable')
            entries.append(dict(name=name,gt_points=total,true_positive=int(counts[label]),
                recall=None if not total else float(counts[label]/total),
                unlabeled_fraction=None if not total else float(counts[0]/total),
                top_wrong=[dict(predicted='unlabeled' if k==0 else names[k-1],points=int(counts[k]))
                           for k in ranked if k!=label and counts[k]>0][:3]))
        confusions[method]=entries
    colors=np.random.default_rng(17).uniform(.12,.9,(len(names)+1,3));colors[0]=.65
    sample=np.linspace(0,len(gt)-1,min(45000,len(gt))).astype(int)
    entries=[('GT',gt)]+list(predictions.items())
    fig,axs=plt.subplots(len(entries),2,figsize=(10,2.6*len(entries)),sharex=True,sharey=True)
    for i,(name,pred) in enumerate(entries):
        error=np.where(gt==0,0,np.where(gt==pred,1,2))
        for col,cs in enumerate((colors[pred[sample]],np.array(['gray','seagreen','crimson'])[error[sample]])):
            axs[i,col].scatter(xyz[sample,0],xyz[sample,2],c=cs,s=.4,rasterized=True)
            axs[i,col].set(aspect='equal',ylabel='World Z (m)',title=name+(' semantic ID' if col==0 else ' correct / error'))
    fig.suptitle(key+' — same official GT query points; no coordinate reflection')
    fig.tight_layout();fig.savefig(output/f'GT-errors-{key}.png',dpi=130);plt.close(fig)
    return dict(sources=sources,missing=missing,query_points=len(gt),per_class_errors=confusions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_identity_ontology_20260920')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    helper=module('ontology_metrics','report-outdoor-unified-candidate.py')
    detail=module('ontology_detail','report-outdoor-deadline.py')
    ref=ROOT/'reports/latest/outdoor_deadline_20260919/summary.json'
    rows=[dict(r,reused_registry=record(ref)) for r in read(ref)['rows']]
    failures=[];contracts={};checks={};artifacts={}
    for candidate in ('U11','U12','U13','U14'):
        checks[candidate]=[]
        for key,scene,count in SCENES:
            dataset=key if key in ('kitti360','semantickitti') else 'tartanground'
            row=dict(scene=scene,method='GMMap-'+candidate,frames=count,status='pending',metrics=None)
            rows.append(row)
            try:
                if candidate in ('U11','U12'):
                    run=IDENTITY/f'{candidate}-{key}';m=read(run/'manifest.json')
                    if m['status']!='complete' or m['failures'] or not m['legacy_exact'] or not m['semantic_prediction_exact'] or len(m['selected_frames'])!=count:
                        raise ValueError('incomplete/inconsistent replay')
                    source='GMMap-'+m['source_candidate'];base=get(rows,scene,source)
                    metrics=m['metrics'];row.update(evidence='full-trajectory decoder replay',decoder=m['decoder'],
                        decode_final_map_s=m['decode_s'],resources=base.get('resources'),timing=base.get('timing'),
                        resource_scope='Inherited source mapping; separate final-map decode measured, NOT a fresh online run',
                        sources=[record(run/f) for f in ('manifest.json','resolved_config.json','surface.npz')])
                    row['paired_source_gate']=detail.gate_delta(metrics,base['metrics'],dataset)
                elif dataset!='tartanground':
                    cert=ONTOLOGY/('noop-certificate.json' if candidate=='U13' else 'U14-noop-certificate.json')
                    proof=next(q for q in read(cert)['proofs'] if q['scene']==scene)
                    if not proof['controlled_config_equal'] or proof['frames']!=count or proof['full_source_head_lookup_before']!=proof['full_source_head_lookup_after']:
                        raise ValueError('no-op proof failed')
                    metrics=proof['metrics'];base=get(rows,scene,'GMMap-U7')
                    if metrics!=base['metrics']:raise ValueError('reuse metrics differ')
                    row.update(evidence='analytical_noop_reuse; NOT rerun',sources=[record(cert)],
                        resources=base.get('resources'),timing=base.get('timing'))
                else:
                    run=ONTOLOGY/f'full-{candidate}-{key}';base=OLD/f'full-U7-{key}'
                    if read(run/'unified_status.json')['status']!='complete':raise ValueError('run incomplete')
                    m=read(run/'manifest.json');parity=validate_frontend(run,base,candidate,count)
                    contracts[candidate+':'+key]=m['unified_contract']
                    metrics=helper.finite(helper.evaluate_metrics(dataset,run,scope=m['unified_contract']['scope']))
                    stats=read(run/'scene_metrics.json')['gmmap'];ts=read(run/'frame_timing.json')
                    snapshot=int(stats['serialized']['total_with_object_language_bank'])
                    row.update(evidence='fresh full-trajectory mapping and official evaluation',parity=parity,
                        sources=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json','evaluation/summary.json','raw_predictions/gmmap.npz')],
                        resources=dict(snapshot_bytes=snapshot,final_prediction=record(run/'raw_predictions/gmmap.npz'),
                            peak_rss_bytes=m['peak_rss_bytes'],peak_vram_bytes=m['peak_vram_bytes'],
                            scope='Snapshot, not resumable tracker; PyTorch VRAM excludes native CUDA',map=helper.compact_resources(stats)),
                        timing={k:dict(mean=float(np.mean([t[k] for t in ts])),p50=float(np.median([t[k] for t in ts])),p95=float(np.percentile([t[k] for t in ts],95)))
                            for k in ('frame_processing_wall_s','frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s') if k in ts[0]})
                row.update(metrics=metrics,status='validated_complete')
                gate=detail.gate_delta(metrics,get(rows,scene,'GMMap-U7')['metrics'],dataset)
                row['paired_u7_gate']=gate;checks[candidate].append(dict(scene=scene,**gate))
            except Exception as exc:
                row['status']='validation_failed';failures.append(dict(candidate=candidate,scene=scene,error=str(exc)))
    for c in ('U13','U14'):
        values=[v for k,v in contracts.items() if k.startswith(c+':')]
        if values and any(len({v[k] for v in values})!=1 for k in ('candidate','base_resolved_sha','policy_sha')):
            failures.append(dict(candidate=c,error='mixed candidate contracts'))
    for root in (IDENTITY,ONTOLOGY):
        for lane in root.glob('lane-*.json'):
            for failure in read(lane).get('failures',[]):failures.append(dict(controller=str(lane),failure=failure))
    accepted={c:len(v)==5 and all(g['passed'] for g in v) for c,v in checks.items()}
    audit=read(IDENTITY/'fragment-audit.json')
    aggregate=dict(status='complete' if not failures else 'incomplete',rows=rows,failures=failures,
        accepted=accepted,checks=checks,fragment_audit=dict(aggregate=audit['aggregate'],source=record(IDENTITY/'fragment-audit.json')),
        cross_dataset_macro=None,seed=0,seed_std=None,bootstrap95=None,
        limitation='Single-seed development/repeated transfer, retrospective final map, not significance/end-to-end realtime. Missing persistent instance GT or baseline output is N/A, never zero.')
    startup_checks=[]
    for key in ('kitti360','semantickitti'):
        smoke=ONTOLOGY/f'smoke-U14-{key}-r2'
        status=read(smoke/'unified_status.json')
        if status['status']!='smoke_complete':raise ValueError('U14 no-op startup incomplete')
        files=sorted((smoke/'frozen_predictions').glob('*.npz'))
        if len(files)!=2:raise ValueError('two startup frames required')
        for path in files:
            before=OLD/f'full-U7-{key}'/'frozen_predictions'/path.name
            with np.load(path) as x,np.load(before) as y:
                for field in ('labels','confidence'):np.testing.assert_array_equal(x[field],y[field])
        startup_checks.append(dict(scene=key,frames=2,exact_labels_confidence=True,source=record(smoke/'unified_status.json')))
    aggregate['startup_checks']=startup_checks
    aggregate['recovered_operational_incidents']=[dict(scene=k,
        error='Initial startup used an obsolete/incomplete proposal-cache path; validator stopped before mapping',
        original_log=record(ONTOLOGY/f'smoke-U14-{k}.log'),
        resolution='Retry uses the exact completed U7 cache recorded in source manifest; two-frame bitwise comparison passed')
        for k in ('kitti360','semantickitti')]
    aggregate['recovered_operational_incidents'].append(dict(
        error='Optional CUDA test initially omitted PCI_BUS_ID order, selected unsupported Blackwell with Torch cu121',
        original_log=record(Path('/runs/identity-ontology-cuda-tests-20260920.log')),
        retry_log=record(Path('/runs/identity-ontology-cuda-tests-20260920-r2.log')),
        resolution='Explicit CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6; benchmark runner already sets PCI_BUS_ID'))
    aggregate['tests']=[record(Path('/runs')/f) for f in (
        'identity-ontology-complete-tests-20260920.log','identity-ontology-cuda-tests-20260920-r2.log')]
    aggregate['baseline_coverage_gaps']=[dict(scene=scene,method=method,status='missing_same_protocol_result')
        for _,scene,_ in SCENES for method in ('NACLIP-3D','Trident-3D','ConceptFusion-3D')
        if not any(r['scene']==scene and r['method']==method for r in rows)]
    (a.output/'scene_wise.json').write_text(json.dumps(helper.finite(aggregate),indent=2,allow_nan=False)+'\n')
    if failures:raise RuntimeError('Validation failures recorded; refuse success report: '+str(failures))
    methods=['GMMap-U7','GMMap-U10','GMMap-U11','GMMap-U12','GMMap-U13','GMMap-U14','RayFronts','OVI-adapted','FindAnything']
    fig,axs=plt.subplots(2,1,figsize=(12,10))
    for ax,metric in zip(axs,('semantic_miou','semantic_fmiou')):
        z=np.array([[get(rows,s,m)['metrics'][metric] for _,s,_ in SCENES] for m in methods])
        im=ax.imshow(z,aspect='auto',vmin=0,vmax=1)
        for i in range(len(methods)):
            for j in range(5):ax.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',color='white' if z[i,j]<.55 else 'black')
        ax.set_yticks(range(len(methods)),methods);ax.set_xticks(range(5),[k for k,_,_ in SCENES]);ax.set_title(metric+'; no cross-taxonomy average')
        fig.colorbar(im,ax=ax,fraction=.015)
    fig.tight_layout();fig.savefig(a.output/'all-methods-semantic.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,key in zip(axs,('fragment_fraction','merge_fraction')):
        ax.bar(list(audit['aggregate']),[v[key] for v in audit['aggregate'].values()]);ax.set(title=key+' (defined diagnostic, not AP)',ylim=(0,.25))
    fig.tight_layout();fig.savefig(a.output/'instance-errors.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    instance_methods=[m for m in methods if m!='RayFronts']
    x=np.arange(len(instance_methods));width=.24
    for j,level in enumerate(('25','50','75')):
        axs[0].bar(x+(j-1)*width,[get(rows,'kitti360_0000',m)['metrics']['instance_ap'+level] for m in instance_methods],width,label='AP'+level)
        values=[]
        for method in instance_methods:
            inst=get(rows,'semantickitti_08',method)['metrics']['instance']
            values.append(inst.get('one_to_one_f1_'+level,inst.get('f1_'+level)))
        axs[1].bar(x+(j-1)*width,values,width,label='F1@'+level)
    for ax,title in zip(axs,('KITTI-360 official building/car AP','SemanticKITTI one-to-one F1 (NOT AP)')):
        ax.set_xticks(x,instance_methods,rotation=50,ha='right');ax.set_title(title);ax.legend();ax.set_ylim(0,.7)
    fig.tight_layout();fig.savefig(a.output/'instances-all-methods.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for j,c in enumerate(('U7','U13','U14')):
        values=[get(rows,s,'GMMap-'+c) for _,s,_ in SCENES]
        x=np.arange(5)+(j-1)*.25
        axs[0].bar(x,[v['timing']['frame_processing_wall_s']['mean'] for v in values],.25,label=c)
        axs[1].bar(x,[v['resources']['map']['serialized']['total_with_object_language_bank']/2**20 for v in values],.25,label=c)
    for ax,title in zip(axs,('Processing s/frame; cached proposals, not end-to-end','Map + object bank MiB; not resumable tracker')):
        ax.set_xticks(range(5),[k for k,_,_ in SCENES],rotation=20,ha='right');ax.set_title(title,fontsize=9);ax.legend()
    fig.tight_layout();fig.savefig(a.output/'resources.png',dpi=160);plt.close(fig)
    for key,scene,_ in SCENES:
        helper.plot_class_comparison(scene,rows,a.output,primary_method='GMMap-U14')
        run=(ONTOLOGY/f'full-U14-{key}') if key not in ('kitti360','semantickitti') else OLD/f'full-U7-{key}'
        artifacts[key]=dict(local_support=detail.plot_local_support(run,key,a.output,plt))
        if key not in ('kitti360','semantickitti'):
            artifacts[key]['qualitative']=qualitative(key,scene,rows,a.output)
            fig,ax=plt.subplots(figsize=(10,3))
            for c,r in [('U7',OLD/f'full-U7-{key}')]+[(c,ONTOLOGY/f'full-{c}-{key}') for c in ('U13','U14')]:
                ax.plot([t['frame_processing_wall_s'] for t in read(r/'frame_timing.json')],lw=.8,label=c)
            ax.set(title=key+' cached-proposal processing (NOT end-to-end)',xlabel='Selected frame',ylabel='Seconds');ax.legend()
            fig.tight_layout();fig.savefig(a.output/f'timing-{key}.png',dpi=150);plt.close(fig)
    (a.output/'visualization_manifest.json').write_text(json.dumps(artifacts,indent=2)+'\n')
    fmt=lambda v:'N/A' if v is None else f'{v:.4f}'
    lines=['# U11–U14：三数据集、五完整注册轨迹开发验证','',
        '全部来源与检查见 scene_wise.json；图集中保留真实 occupied/free 椭球和 active local support 行。',
        'KITTI-360 0000：955选定帧、44官方静态GT窗口；SemanticKITTI 08：4071帧；',
        'TartanGround Downtown/Gascola/SeasonalForestAutumn：103/112/145选定帧，均覆盖完整注册轨迹。',
        '三数据集词表/GT不同，不混算总均值。同场景方法固定评测协议；使用既有官方基线产物，不重跑。',
        '所有结果为seed0开发/重复迁移；没有三seed或独立测试显著性。f-mIoU为GT频率加权IoU。','',
        '## 语义：mIoU / f-mIoU','',
        '| 方法 | KITTI-360 0000 | SemanticKITTI 08 | Downtown | Gascola | Forest |','|---|---:|---:|---:|---:|---:|']
    for method in methods:
        vals=[get(rows,s,method)['metrics'] for _,s,_ in SCENES]
        lines.append('| '+method+' | '+' | '.join(fmt(v['semantic_miou'])+' / '+fmt(v['semantic_fmiou']) for v in vals)+' |')
    for method in ('NACLIP-3D','Trident-3D','ConceptFusion-3D'):
        cells=[]
        for _,scene,_ in SCENES:
            item=next((r for r in rows if r['scene']==scene and r['method']==method),None)
            cells.append('未完成' if item is None else fmt(item['metrics']['semantic_miou'])+' / '+fmt(item['metrics']['semantic_fmiou']))
        lines.append('| '+method+' | '+' | '.join(cells)+' |')
    lines+=['','## KITTI-360实例：官方building/car AP','',
        '| 方法 | AP25 | AP50 | AP75 | APall |','|---|---:|---:|---:|---:|']
    for method in methods:
        v=get(rows,'kitti360_0000',method)['metrics']
        lines.append('| '+method+' | '+' | '.join(fmt(v.get(k)) for k in ('instance_ap25','instance_ap50','instance_ap75','instance_ap'))+' |')
    lines+=['','## SemanticKITTI实例与全景：F1不是AP','',
        '| 方法 | matched mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |','|---|---:|---:|---:|---:|---:|---:|']
    for method in methods:
        v=get(rows,'semantickitti_08',method)['metrics'];i=v.get('instance') or {};pq=v.get('panoptic') or {}
        values=[i.get('matched_instance_miou',i.get('matched_miou'))]+[i.get('one_to_one_f1_'+t,i.get('f1_'+t)) for t in ('25','50','75')]+[pq.get('pq_mean',pq.get('pq')),(v.get('four_d_panoptic') or {}).get('lstq')]
        lines.append('| '+method+' | '+' | '.join(map(fmt,values))+' |')
    lines+=['','## 门控和解释','',str(accepted),'',
        'U11/U12只重解码冻结在线证据：xyz/类别/confidence逐位不变，语义等价复用。不是重新在线运行。',
        'U13/U14在两个KITTI词表上由全部source ID映射与resolved配置证明no-op，显式复用完整U7。',
        '三个TG场景为真实全程新运行。不能把这些无变化的复用称为新精度提升。',
        'U13为粗类适配且改变reachable路由；U14保留原路由及所有原正标签，只补未知。',
        'U11/U12未改善实例门控，不能升级默认或按场景挑赢家。U14是否通过跨场景门控以上表为准。',
        '完整SK诊断：U10误合并13.24%→20.90%；U11降到12.86%，但碎片6.71%→9.60%。',
        '诊断定义：>=50点thing区域，第二重叠实例占比>=10%；逐scan均值，不等同历史室内fragment/merge。',
        '这支持“采样填连与身份碎片有冲突”，不能推出每个旧track ID都是真实独立物体。',
        'TartanGround未验证持久3D instance GT；RayFronts等语义基线无原生持久实例输出，实例为N/A。',
        'FindAnything在KITTI/SK用用户下载FoundationStereoSmall而非论文默认UniMatch-SLAM；TG原RGB-D。',
        'OVI为室外适配版；不能把本表数值当作原论文headline。',
        '资源与逐帧mean/P50/P95见JSON：cached proposals不计离线proposal生成，不可声称端到端10Hz。',
        '序列化为地图/对象bank快照，非完整可恢复tracker；Torch峰值VRAM不含原生CUDA全部分配。',
        '目前尚未实现同时在实例和语义上显著超越全部基线、端到端实时且极低存储。','',
        '## 复现','',
        '```bash','PYTHONPATH=src python scripts/report-outdoor-identity-ontology.py',
        'PYTHONPATH=src pytest -q','ctest --test-dir third_party/GMMap/build-cpu --output-on-failure','```']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='complete',accepted=accepted,rows=len(rows),output=str(a.output))))


if __name__=='__main__':main()
