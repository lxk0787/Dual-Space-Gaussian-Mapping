#!/usr/bin/env python3
"""Validate and report every registered cell, including missing baselines."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.evaluation.outdoor_static import aggregate_packets
from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RANGES=['0-10m','10-20m','20-40m','40-80m']


def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('/runs/outdoor-static-matched-export-v3-20260922'))
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_static_matched_export_v3')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('old_export',ROOT/'scripts/export-outdoor-static-metrics.py')
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    cfg=ROOT/'configs/benchmark/outdoor_static_matched_export_v3_1.json'
    config=json.loads(cfg.read_text());cfg_hash=record(cfg)['sha256']
    h.validate_lock(ROOT,json.loads((ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json').read_text()))
    rows=[];classes=[];instance_classes=[];cells=[];all_details={};validation=[];diagnostics=[]
    for dataset in config['datasets']:
        all_details[dataset]={}
        for method in config['required_methods']:
            run=a.runs/'evaluation-semantic-first'/dataset/method
            sparse_run=a.runs/'evaluation-semantic-first-sparse-fp32-ovo'/dataset/method
            if method=='OVO-SLAM' and (sparse_run/'manifest.json').exists():
                run=sparse_run
            if not (run/'manifest.json').exists():
                cells.append(dict(dataset=dataset,method=method,status='missing',reason='no completed matched-protocol outdoor evaluation; not replaced by indoor or historical scores'))
                continue
            m=json.loads((run/'manifest.json').read_text())
            if m['status']!='complete':
                cells.append(dict(dataset=dataset,method=method,status=m['status'],failures=m['failures']));continue
            if m['failures'] or m.get('evaluated_frames')!=32 or m['config']['sha256']!=cfg_hash:
                raise ValueError('invalid result '+str(run))
            for rec in [m['source'],m['source_manifest'],m['common_surface'],m['aggregate']]+m['query_packets']+m['predictions']:
                h.verify_record(rec)
            raw=json.loads((run/'aggregate.json').read_text())
            all_details[dataset][method]=raw
            source_manifest=json.loads(Path(m['source_manifest']['path']).read_text())
            degenerate=method=='OVO-SLAM' and source_manifest.get('objects')==0
            if method=='OVO-SLAM' and not degenerate and source_manifest.get('geometry_precision')!='float32_no_tf32_mapping_and_reprojection':
                raise ValueError('OVO geometry precision roundtrip fix required')
            if degenerate:
                diagnostics.append(dict(dataset=dataset,method=method,reason='Full sparse-LiDAR adaptation completed but produced zero objects; do not rank as a validated outdoor baseline.',
                                        source_manifest=m['source_manifest'],aggregate=m['aggregate']))
            cells.append(dict(dataset=dataset,method=method,status='completed_degenerate' if degenerate else 'complete',native_instances=m['native_instances'],
                raw_points=m['input_surface_points'],common_grid_points=m['common_surface_points'],manifest=record(run/'manifest.json')))
            for vocab in ['native','common13']:
                tax=m['native_taxonomy'] if vocab=='native' else {str(k):v for k,v in COMMON_TAXONOMY.items()}
                things=m['native_thing_ids'] if vocab=='native' else [9,10,11,12,13]
                for radius in [.5,1.,2.]:
                    paths=[run/'frame_metrics'/f'{frame:06d}-{vocab}-{radius}m.json' for frame in m['selected_frames']]
                    frames=[json.loads(path.read_text()) for path in paths]
                    if aggregate_packets(frames,len(tax))!=raw[f'{vocab}/{radius}m']:
                        raise ValueError('aggregate parity failure '+str(run))
                    validation.extend(record(path) for path in paths)
                    for scope,v in raw[f'{vocab}/{radius}m'].items():
                        s,i=v['semantic'],v['instance']
                        identity=dict(dataset=dataset,method=method,vocabulary=vocab,radius_m=radius,range=scope)
                        row=dict(identity,comparison_valid=not degenerate,query_frames=32,points=v['points'],semantic_miou=s['miou_fixed_taxonomy'],
                            semantic_f_miou=s['frequency_weighted_iou'],semantic_macc=s['mean_accuracy'],semantic_accuracy=s['accuracy'],
                            unknown_fraction=float(np.asarray(s['confusion'])[-1,:-1].sum()/max(v['points'],1)),
                            instance_miou=i['miou'] if i and i['gt_object_observations'] else None,
                            instance_f_miou=i['f_miou'] if i and i['gt_object_observations'] else None,
                            gt_object_observations=i['gt_object_observations'] if i else None,
                            predicted_object_observations=i['predicted_object_observations'] if i else None)
                        if i:row.update(i['frame_macro_precision_recall_f1'])
                        row.update(h.summarize_extra([f[scope] for f in frames]))
                        row.update(AP25=None,AP50=None,AP75=None,seed_std=None,scene_bootstrap_ci=None)
                        rows.append(row)
                        for n,(cid,name) in enumerate(tax.items()):
                            classes.append(dict(identity,class_id=int(cid),class_name=name,iou=s['class_iou'][n],recall=s['class_recall'][n],gt_points=s['target_points'][n]))
                        for cid in things:
                            instance_classes.append(dict(identity,class_id=cid,class_name=tax.get(str(cid),'outside-semantic-vocabulary'),
                                **h.class_instance([f[scope].get('instance_by_class',{}).get(str(cid)) for f in frames])))
        methods=[m for m in all_details[dataset] if not any(d['dataset']==dataset and d['method']==m for d in diagnostics)]
        if not methods:continue
        for vocab in ['native','common13']:
            fig,axes=plt.subplots(1,3,figsize=(16,4),layout='constrained')
            for method in methods:
                scopes=all_details[dataset][method][f'{vocab}/0.5m']
                vals=[scopes[r] for r in RANGES]
                axes[0].plot(RANGES,[v['semantic']['miou_fixed_taxonomy'] for v in vals],'.-',label=method)
                axes[1].plot(RANGES,[v['semantic']['frequency_weighted_iou'] for v in vals],'.-',label=method)
                axes[2].plot(RANGES,[np.asarray(v['semantic']['confusion'])[-1,:-1].sum()/max(v['points'],1) for v in vals],'.-',label=method)
            for ax,title in zip(axes,['Semantic mIoU','Semantic frequency-weighted IoU','Unknown fraction']):
                ax.set_title(title);ax.set_ylim(0,1);ax.grid(alpha=.2)
            axes[-1].legend(fontsize=8)
            fig.suptitle(f'{dataset} / {vocab} / matched 0.5m grid, 5-NN 0.5m / 32-query development')
            fig.savefig(a.output/f'{dataset}_{vocab}_range.png',dpi=150);plt.close(fig)
            names=[x['class_name'] for x in classes if x['dataset']==dataset and x['method']==methods[0] and x['vocabulary']==vocab and x['range']=='all' and x['radius_m']==.5]
            matrix=np.array([all_details[dataset][m][f'{vocab}/0.5m']['all']['semantic']['class_iou'] for m in methods])
            fig,ax=plt.subplots(figsize=(14,5),layout='constrained');im=ax.imshow(matrix,vmin=0,vmax=1,aspect='auto')
            ax.set_xticks(range(len(names)),names,rotation=55,ha='right');ax.set_yticks(range(len(methods)),methods)
            for y in range(len(methods)):
                for x in range(len(names)):ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',fontsize=7,color='white' if matrix[y,x]<.5 else 'black')
            fig.colorbar(im,ax=ax);ax.set_title(f'{dataset} / {vocab}: common-grid semantic IoU')
            fig.savefig(a.output/f'{dataset}_{vocab}_classes.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for method in methods:
            native=all_details[dataset][method]['native/0.5m']
            if native['all']['instance'] is None:continue
            for ax,metric in zip(axes,['miou','f_miou']):
                ax.plot(RANGES,[native[r]['instance'][metric] if native[r]['instance']['gt_object_observations'] else np.nan for r in RANGES],'.-',label=method)
        for ax,title in zip(axes,['Instance matched IoU','Instance size-weighted IoU (custom)']):
            ax.set_title(title);ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(dataset+' / range-clipped >=50-point instances / 32-query development')
        fig.savefig(a.output/f'{dataset}_instance_range.png',dpi=150);plt.close(fig)
    # Same GT count and same canonical query hashes across all complete methods.
    for dataset in config['datasets']:
        complete=[c for c in cells if c['dataset']==dataset and c['status']=='complete']
        manifests=[json.loads(Path(c['manifest']['path']).read_text()) for c in complete]
        if manifests and any(m['query_packets']!=manifests[0]['query_packets'] for m in manifests):raise ValueError('query mismatch')
        counts={r['points'] for r in rows if r['dataset']==dataset and r['vocabulary']=='native' and r['range']=='all' and r['radius_m']==.5}
        if len(counts)>1:raise ValueError('GT support differs')
    h.csv_write(a.output/'all_metrics.csv',rows);h.csv_write(a.output/'semantic_per_class.csv',classes)
    h.csv_write(a.output/'instance_per_class.csv',instance_classes)
    write(a.output/'all_metrics.json',rows);write(a.output/'aggregate.json',all_details);write(a.output/'coverage_matrix.json',cells)
    for dataset in config['datasets']:
        old=a.runs/'evaluation-semantic-first'/dataset/'OVO-SLAM'/'manifest.json'
        if old.exists() and not any(d['dataset']==dataset and d['method']=='OVO-SLAM' for d in diagnostics):
            old_eval=json.loads(old.read_text())
            old_source=json.loads(Path(old_eval['source_manifest']['path']).read_text())
            if old_source.get('objects')==0:
                diagnostics.append(dict(dataset=dataset,method='OVO-SLAM',reason='Superseded dense-input adaptation produced zero objects; diagnostic only.',
                    manifest=record(old),source_manifest=old_eval['source_manifest'],aggregate=old_eval.get('aggregate')))
    write(a.output/'degenerate_run_diagnostics.json',diagnostics)
    attempts=[]
    for path in sorted(a.runs.glob('*/manifest.json')):
        attempt=json.loads(path.read_text())
        attempts.append(dict(directory=str(path.parent),manifest=record(path),status=attempt.get('status'),
            smoke=attempt.get('smoke'),method=attempt.get('method',attempt.get('encoder')),
            dataset=attempt.get('dataset'),objects=attempt.get('objects'),failures=attempt.get('failures',[])))
    write(a.output/'run_attempts.json',attempts)
    # Additive provenance: do not mutate completed mapping manifests. The
    # ConceptFusion runner pinned SAM but omitted CLIP's local cache hash.
    clip_paths=sorted(Path('/checkpoints/RayFronts/HF/hub/models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K/snapshots').glob('*/open_clip_pytorch_model.bin'))
    if len(clip_paths)!=1:raise ValueError('ConceptFusion checkpoint revision ambiguous')
    audit=dict(conceptfusion_clip=record(clip_paths[0]),
        conceptfusion_source=record('/data/external/RayFronts/rayfronts/image_encoders/conceptfusion.py'),
        conceptfusion_official_config=record('/data/external/RayFronts/experiments/semseg_configs/tartanair_conceptfusion.yaml'),
        note='Supplemental local cache audit, not modification of original run manifests; official encoder ViT-L-14/laion2b_s32b_b82k, SAM ViT-L.')
    audit_path=a.runs/'ovo_geometry_audit.json'
    if audit_path.exists():
        audit['ovo_sensor_roundtrip_source']=record(audit_path)
        audit['ovo_sensor_roundtrip']=json.loads(audit_path.read_text())
    write(a.output/'supplemental_source_audit.json',audit)
    write(a.output/'validation.json',dict(config=record(cfg),validated_frame_files=validation,cells=cells,
          complete_cells=sum(c['status']=='complete' for c in cells),required_cells=len(cells),failures=[c for c in cells if c['status']=='failed']))
    main=[r for r in rows if r['comparison_valid'] and r['vocabulary']=='native' and r['radius_m']==.5 and r['range']=='all']
    write(a.output/'scene_wise.json',main)
    lines=['# 室外统一静态协议：0.5m公共导出网格重评','',
        '**状态以 coverage_matrix.json 为准；有缺项就不是全部基线已完成。**','',
        'KITTI-3600000/SemanticKITTI08，完整输入轨迹955/4071帧，各32个固定查询。seed0开发重评，非官方榜单/逐帧全序列/因果在线结果。',
        '沿用v2 GT、静态过滤、原生类别、距离分段和5-NN0.5m（附1/2m）。全部预测先对语义投票，再在胜出语义内选实例，导出同原点0.5m网格；不插值、不按GT填洞。',
        'v3工程初稿联合(语义,实例)众数会因实例碎片改变语义票数，已由合成反例发现并修正为v3.1。旧evaluation目录保留但不进入新表，不混用。',
        'RayFronts系列统一0.5m/period1，并使用固定官方prompt denoising；KITTI旧1m地图重建，SK合格高维地图重查询。',
        'OVI与U18保留原生内部表示和算法。公共导出是有损适配，不等于统一原生表面覆盖；GMM25点上限等仍披露，不据此声称连续表面查询已验证。','',
        '## 完成的主结果','']
    lines+=h.table(main,['dataset','method','semantic_miou','semantic_f_miou','semantic_macc','semantic_accuracy','unknown_fraction','instance_miou','instance_f_miou'])
    lines+=['','## 原生实例指标（不是AP）','']
    lines+=h.table([r for r in main if r['instance_miou'] is not None],
        ['dataset','method','instance_miou','instance_f_miou','one_to_one_f1_25','one_to_one_f1_50','one_to_one_f1_75','fragment_error_frame_mean','merge_error_frame_mean'])
    lines+=['','## 近远距离主方法比较','']
    lines+=h.table([r for r in rows if r['comparison_valid'] and r['method'] in ['U18','OVI-adapted','RayFronts'] and r['vocabulary']=='native' and r['radius_m']==.5 and r['range']!='all'],
        ['dataset','method','range','points','semantic_miou','semantic_f_miou','unknown_fraction','instance_miou'])
    lines+=['','## 缺项（不以旧协议或室内论文分数补齐）','']
    lines+=h.table([dict(dataset=c['dataset'],method=c['method'],status=c['status']) for c in cells if c['status']!='complete'],['dataset','method','status'])
    lines+=['','## 解释与限制','',
        '- RayFronts/NACLIP/Trident/ConceptFusion无原生实例输出：N/A，不用连通域假冒原生实例算法。',
        '- OVO全程零对象的旧运行仅保留在/runs诊断产物和degenerate_run_diagnostics索引；不用失败适配的零分参与主表排名。',
        '- OVO稀疏适配主结果使用相同的关闭dense blur/3×3 erosion及float32几何设置；身份距离阈值、SAM、SigLIP和处理日程不变。sensor-only数值复核见supplemental_source_audit.json。',
        '- run_attempts.json保留失败smoke、被替代查询以及完整运行，不静默删除失败。',
        '- 有实例方法保存matched mIoU、自定义instance f-mIoU、P/R/F1@25/50/75、fragment/merge及未标注率；F1不是AP。',
        '- 无合格GT实例的距离段，instance mIoU/f-mIoU显示N/A，不把空集合评分器的0误解为方法失败；原始聚合JSON不改。',
        '- OVO是经过数值/传感器适配的vanilla GT-pose配置，不是官方已验证的道路基线；很高的unknown仍是限制，不据此宣称已击败充分调优的OVO。',
        '- 仅单序列/数据集、seed0，std与独立scene bootstrap CI不可估，不编造显著性。',
        '- 表中OVI是稀疏LiDAR适配，不是作者公布的室外分数。其它论文的室内数字不与这里混比。',
        '- TartanGround没有本轮验证的静态持久实例GT协议，不能把其官方语义表混入此静态道路表。',
        '- all_metrics.csv含全部距离、半径、native/common13指标；semantic_per_class.csv和instance_per_class.csv保留所有类与样本数。',
        '- qualitative_*.png固定选择第0/15/31个查询，包含同一GT支持上的方法比较及occupied/free Gaussian 2-sigma投影椭圆行；不是挑选最好案例。qualitative_manifest.json记录点/组件选择与源文件hash。',
        '- validation.json逐帧重算aggregate并校验输入/预测hash。原始地图、公共表面、逐帧预测和JSON在 /runs/outdoor-static-matched-export-v3-20260922/。','',
        '## 复现','', '```bash','PYTHONPATH=src python scripts/report-outdoor-matched-export.py',
        'PYTHONPATH=src python scripts/visualize-outdoor-matched-export.py','```','']
    (a.output/'README.md').write_text('\n'.join(lines))
    print(json.dumps(main,indent=2))


if __name__=='__main__':main()
