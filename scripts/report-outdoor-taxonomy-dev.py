#!/usr/bin/env python3
"""Regenerate the fixed-query outdoor taxonomy development report, not a main table."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/runs/outdoor-taxonomy-20260913')


def read(p): return json.loads(Path(p).read_text())


def record(p):
    p = Path(p)
    return dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--output', type=Path, default=ROOT/'reports/latest/outdoor_taxonomy_20260913')
    a.add_argument('--include-native-local', action='store_true')
    a.add_argument('--include-causal', action='store_true', help='Include completed v69/v70 dev ablations')
    a.add_argument('--include-shared', action='store_true', help='Include completed v71 shared-encoder dev ablation')
    args = a.parse_args()
    if args.include_shared:
        args.include_causal = True
    if args.include_causal:
        args.include_native_local = True
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    references = read(ROOT/'reports/latest/deadline_20260912/outdoor_baselines/comparison_metrics.json')
    rows, sources, details, timing, stages, inputs = {}, [], {}, {}, {}, {}
    for name in ('OVI','RayFronts','FindAnything','NACLIP-3D','Trident-3D'):
        reference = references['methods'][name]
        source = Path(reference['source']['path'])
        details[name] = read(source)[reference['source']['key']]
        sources.append(record(source))
    specs = {
        'v56 fixed native': (Path('/runs/postdeadline-20260912-native-fix/common-frozen-v55-v56/aggregate.json'), 'v56', Path('/runs/postdeadline-20260912-native-fix/v56-fastsam-language/seq08/seed-0')),
        'v63 dense region': (RUNS/'v63-common/aggregate.json','v63',RUNS/'v63-dense/seq08/seed-0'),
        'v64 local completion': (RUNS/'v64-common/aggregate.json','v64',RUNS/'v64-local/seq08/seed-0'),
        'v65 tree trunk': (RUNS/'v65-common/aggregate.json','v65',RUNS/'v65-tree-trunk/seq08/seed-0'),
    }
    if args.include_native_local:
        native_runs=Path('/runs/outdoor-local-encoder-20260913')
        specs.update({
            'v67 parent domain': (native_runs/'v67-common/aggregate.json','v67',native_runs/'v67-parent/seq08/seed-0'),
            'v68 native-scale sliding': (native_runs/'v68-common/aggregate.json','v68',native_runs/'v68-sliding/seq08/seed-0')})
    if args.include_causal:
        causal_runs = Path('/runs/outdoor-causal-abstention-20260913')
        specs.update({
            'v69 causal abstention': (causal_runs/'v69-common/aggregate.json','v69',causal_runs/'v69/seq08/seed-0'),
            'v70 dual descriptors': (causal_runs/'v70-common/aggregate.json','v70',causal_runs/'v70/seq08/seed-0')})
    if args.include_shared:
        shared_runs=Path('/runs/outdoor-shared-20260914')
        specs['v71 shared native']=(shared_runs/'v71-common/aggregate.json','v71',shared_runs/'v71/seq08/seed-0')
    for name, (source,key,run) in specs.items():
        details[name] = read(source)[f'{key}/native19/radius-0.5m']
        manifest = read(run/'manifest.json')
        if manifest['selected_frames'] != list(range(100)) or manifest['failures']:
            raise ValueError(f'incomplete or failed run: {name}')
        metrics = read(run/'scene_metrics.json')['gmmap']
        frames = read(run/'frame_timing.json')
        values = {}
        for field in ('frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s','object_language_bank_s','frozen_cache_write_s','frame_processing_wall_s'):
            if any(field not in r for r in frames):
                values[field] = None
                continue
            v = np.array([r[field] for r in frames],float)
            values[field] = dict(mean=float(v.mean()), p50=float(np.percentile(v,50)), p95=float(np.percentile(v,95)))
        timing[name] = dict(stages=values, frame_timing=frames, serialized=metrics['serialized'], memory=metrics['memory'],
            peak_rss_bytes=manifest.get('peak_rss_bytes'), peak_vram_bytes=manifest.get('peak_vram_bytes'),
            semantic_routing=manifest.get('semantic_routing'))
        inputs[name] = dict(run=str(run), manifest=record(run/'manifest.json'), resolved=record(run/'resolved_config.json'),
            scene_metrics=record(run/'scene_metrics.json'), frame_timing=record(run/'frame_timing.json'))
        sources.append(record(source))
        if key != 'v56':
            stage = source.parent.parent/f'{key}-stage/stage_loss.json'
            raw_stage = read(stage)
            stages[name] = {k:raw_stage[k] for k in ('scope','aggregate','per_class')}
            stages[name]['full_frame_attribution_source'] = record(stage)
            sources.append(record(stage))
    for name,d in details.items():
        m = d['all']
        if m['frames'] != 100 or m['evaluated_points'] != 1573316:
            raise ValueError('unaligned frozen-query comparison: '+name)
        s,i = m['semantic'],m.get('instance')
        rows[name] = dict(semantic_miou=s['miou_fixed_taxonomy'], fmiou=s['frequency_weighted_iou'],
            macc=s['mean_accuracy'], oa=s['accuracy'], unknown=s['unknown_prediction_fraction'],
            class_iou=s['class_iou'], instance_miou=i['matched_instance_miou'] if i else None,
            **{f'f1_{t}': i['metrics'][f'one_to_one_f1_{t}'] if i else None for t in (25,50,75)})
    result = dict(scope='SemanticKITTI08 frames0..99 seed0; fixed19; same 1,573,316 visible static <=80m queries; retrospective final maps',
        target_achieved=False, scene_std=None, seed_std=None, scene_bootstrap95=None,
        uncertainty_reason='Only one development sequence and seed; frames are correlated, not independent scenes.',
        scene_wise={'seq08_dev100_seed0':rows}, all_range_metrics=details, performance=timing,
        stage_attribution=stages, inputs=inputs, sources=sources,
        caveats=['F1 thresholds are NOT confidence-ranked AP. Native semantic-only systems have instance N/A.',
                 'Runtime excludes cached FastSAM generation and final evaluation; not end-to-end realtime.',
                 'Early structural reachability is necessary but not proof of positive recall.',
                 'This is an adapted native-system comparison, not paper headline reproduction or test-set evidence.'])
    (out/'scene_wise.json').write_text(json.dumps(result,indent=2)+'\n')
    names=list(rows)
    fig,ax=plt.subplots(figsize=(15,7))
    matrix=np.array([rows[n]['class_iou'] for n in names])
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks(range(19));ax.set_xticklabels(OFFICIAL_CLASS_NAMES[1:],rotation=60,ha='right')
    ax.set_yticks(range(len(names)));ax.set_yticklabels(names)
    for y in range(len(names)):
        for x in range(19): ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',fontsize=7,color='white' if matrix[y,x]<.5 else 'black')
    fig.colorbar(im,ax=ax,label='IoU; all 19 target classes retained')
    ax.set_title('Same frozen queries: all baselines and all development variants')
    fig.tight_layout();fig.savefig(out/'per_class_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,d in details.items():
        for ax,key in zip(axes,('miou_fixed_taxonomy','frequency_weighted_iou')):
            bands=['0-10m','10-20m','20-40m','40-80m']
            ax.plot(bands,[d[b]['semantic'][key] for b in bands],marker='.',label=name)
            ax.set_title(key)
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'range_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for name,d in timing.items():
        for ax,key in zip(axes,('segmentation_s','frame_processing_wall_s')):
            if any(key not in r for r in d['frame_timing']):
                continue
            ax.plot([r['frame_id'] for r in d['frame_timing']],[r[key] for r in d['frame_timing']],label=name,alpha=.7)
            ax.set_title(key);ax.set_xlabel('Frame');ax.set_ylabel('Seconds (cached proposals)')
    axes[1].axhline(.1,color='red',linestyle='--',label='10Hz budget');axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'timing_curves.png',dpi=160);plt.close(fig)
    # Full extent shared across variants within each row. Deterministic ID-order
    # subsampling is explicitly a display budget, not omission from evaluation.
    displayed_specs = ({k: specs[k] for k in ('v56 fixed native','v68 native-scale sliding',
                                             'v69 causal abstention','v70 dual descriptors')}
                       if args.include_causal else specs)
    if args.include_shared:
        displayed_specs={k:specs[k] for k in ('v56 fixed native','v70 dual descriptors','v71 shared native')}
    fig,axes=plt.subplots(3,len(displayed_specs),figsize=(4*len(displayed_specs),12),squeeze=False)
    plot_records={}
    for row,kind in enumerate(('occupied','free','semantic local modes')):
        extents=[]
        for col,(name,(_,_,run)) in enumerate(displayed_specs.items()):
            path=run/('maps/gmmap/semantic_local_modes.npz' if row==2 else 'raw_predictions/gmmap_ellipsoids.npz')
            with np.load(path,allow_pickle=False) as a:
                if row==2:
                    means=a['spatial_mode_means']; upper=a['spatial_mode_covariance_upper'];cov=np.zeros((len(means),3,3));r,c=np.triu_indices(3);cov[:,r,c]=upper;cov[:,c,r]=upper
                else:
                    mask=a['is_free'].astype(bool) == (row==1);means=a['means'][mask];cov=a['covariances'][mask]
            ax=axes[row,col];xy=means[:,[0,2]];cc=cov[:,[0,2]][:,:,[0,2]]
            radius=2*np.sqrt(np.maximum(np.diagonal(cc,axis1=1,axis2=2),0))
            extents.append((np.min(xy-radius,axis=0),np.max(xy+radius,axis=0)))
            indices=np.arange(0,len(means),max(1,int(np.ceil(len(means)/700))))
            for index in indices:
                values,vectors=np.linalg.eigh(cc[index]);direction=vectors[:,1]
                ax.add_patch(Ellipse(xy[index],4*np.sqrt(max(0,values[1])),4*np.sqrt(max(0,values[0])),
                    angle=np.degrees(np.arctan2(direction[1],direction[0])),fill=False,linewidth=.4,alpha=.5))
            ax.set_title(f'{name}: {kind}\n{len(means)} total / {len(indices)} displayed',fontsize=9)
            ax.set_xlabel('World x (m)');ax.set_ylabel('World z (m)');ax.set_aspect('equal')
            plot_records[f'{name}/{kind}']=dict(source=record(path),count=len(means),displayed=len(indices),sigma=2,axes=[0,2],axis_flip=False)
        lo=np.min([x[0] for x in extents],axis=0);hi=np.max([x[1] for x in extents],axis=0)
        for ax in axes[row]:ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1])
    fig.suptitle('2-sigma covariance projections; no coordinate flips; full shared extent within each row')
    fig.tight_layout();fig.savefig(out/'occupied_free_local_ellipsoids.png',dpi=160);plt.close(fig)
    (out/'visualization_manifest.json').write_text(json.dumps(plot_records,indent=2)+'\n')
    dataset_root=Path('/data/datasets/tartanground_expansion')
    download=read(dataset_root/'download_manifest.json')
    extraction=read(dataset_root/'extract_manifest.json')
    if download['failures'] or extraction['failures']:
        raise ValueError('TartanGround preparation has failures; do not publish completed status')
    datasets={}
    for env in read(ROOT/'configs/benchmark/tartanground_expansion_v1.json')['new_heldout_environments']:
        folder=dataset_root/'extracted'/env/'Data_omni/P0000'
        frames={k:sorted(int(p.name.split('_')[0]) for p in folder.glob(f'{k}_lcam_front/*.png')) for k in ('image','depth','seg')}
        poses=sum(bool(line.strip()) for line in (folder/'pose_lcam_front.txt').open())
        if not frames['image'] or frames['image']!=frames['depth'] or frames['image']!=frames['seg'] or poses!=len(frames['image']):
            raise ValueError('unaligned TartanGround inputs: '+env)
        datasets[env]=dict(frames=poses, selected_frame_ids=frames['image'][::11], step=11, evaluation_complete=False,
            persistent_instance_gt_verified=False, raw_label_source=record(dataset_root/'extracted'/env/'seg_label.json'))
    (out/'dataset_preparation.json').write_text(json.dumps(dict(dataset_revision=download['dataset_revision'],
        download_manifest=record(dataset_root/'download_manifest.json'), extract_manifest=record(dataset_root/'extract_manifest.json'),
        downloaded_archive_bytes=sum(r['bytes'] for r in download['files']), environments=datasets),indent=2)+'\n')
    lines=['# 室外类别路由开发：2026-09-13','',result['scope'],'',
        '不是最终主表；只有一个开发序列、seed0，不提供伪造的场景置信区间。F1不是AP。所有失败/未晋级版本均保留。','',
        '| Method | Semantic mIoU | f-mIoU | mAcc | Instance mIoU | F1@25 | F1@50 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in rows.items():
        lines.append('| '+name+' | '+' | '.join('N/A' if r[k] is None else f'{r[k]:.5f}' for k in ('semantic_miou','fmiou','macc','instance_miou','f1_25','f1_50'))+' |')
    lines += ['', '## 工程与边界','',
        '- **本轮不晋级**：v63 提高实例指标但降低固定19类语义 mIoU；v64/v65 语义只有微小变化，未修复目标类别。保持旧最优配置不动。',
        '- v64/v65 的 trunk 在40,703个真值查询点上，前端正确数仍为0；parking 在19,488个点上只有3个前端正确点，最终地图正确数为0。other-ground 只有10个真值点，本开发片段不足以支持该类效果结论。不能将问题全归于高斯覆盖。',
        '- 可达性修复已完成，但准确性修复没有完成。局部文本消歧确实进入 resolved config/特征来源，其结果仍与v64相同；不继续盲目搜阈值。',
        '- v63：区域级 dense CLIP。v64：保留旧 crop 对象特征，只补不可达类别。v65：局部分支将 trunk 消歧为 tree trunk，其他设置不变。',
        '- 不把语言特征存入 Gaussian/free；局部特征只在当前帧存在。新增完整类别路由检查，旧冻结配置不改。',
        '- 同时看 per_class_comparison、stage_attribution 和置信过滤，不能把“可输出”写成“成功识别”。',
        '- 当前曲线包含缓存读写，但不包含 FastSAM 缓存生成、离线最终查询；不宣称端到端实时。',
        '- 新增 TartanGround4 已预登记在 configs/benchmark/tartanground_expansion_v1.json，原4保留；24个归档已下载/解压/校验。SeasonalForestAutumn 1588帧（145选定）、Gascola 1224（112）、SeasideTown 578（53）、OldTownSummer 650（60），均RGB/depth/semantic/pose一一对应。新集尚无评测结果。实例GT尚未确认，不报实例指标。',
        '- KITTI-360原有public9和SemanticKITTI完整序列结果未被本轮100帧开发结果替换；各数据集、各协议单独报告。',
        '', '## 文件','',
        '- scene_wise.json：精确来源哈希、逐类/距离/阶段指标、序列化字节、内存、延迟与运行清单。',
        '- per_class_comparison.png、range_curves.png、timing_curves.png、occupied_free_local_ellipsoids.png。',
        '- 原始预测和运行缓存：/runs/outdoor-taxonomy-20260913；未提交大文件。',
        '', '## 复现','',
        '先用对应 v63/v64/v65 配置运行 run-semantickitti-outdoor-benchmark.py（seq08 0:100:1，native build /runs/gmmap-build-covariance-audit-cuda），再 evaluate-outdoor-frozen-queries.py 对 /runs/outdoor-common-canonical-dev100-r2/queries 评估；audit-outdoor-semantic-stage-loss.py 校验混淆矩阵一致。',
        '', '```bash','PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/report-outdoor-taxonomy-dev.py','```','']
    if args.include_native_local:
        name='v68 native-scale sliding'
        stage=stages[name]['per_class']['trunk']
        baseline_run=specs['v56 fixed native'][2];new_run=specs[name][2]
        with np.load(baseline_run/'maps/gmmap/object_language_bank.npz') as before,np.load(new_run/'maps/gmmap/object_language_bank.npz') as after:
            bank_identity={k:bool(np.array_equal(before[k],after[k])) for k in ('track_ids','published_track_ids','observation_counts')}
        with np.load(new_run/'raw_predictions/gmmap_ellipsoids.npz') as ellipsoids:
            free_label_count=int(np.count_nonzero(ellipsoids['semantic_labels'][ellipsoids['is_free'].astype(bool)]))
        if free_label_count:raise ValueError('free Gaussian has semantic labels')
        (out/'identity_and_free_audit.json').write_text(json.dumps(dict(object_bank_identity_equal=bank_identity,
            free_gaussians_with_semantics=free_label_count,
            does_not_claim_equal_surface_instances=True,
            before=record(baseline_run/'maps/gmmap/object_language_bank.npz'),
            after=record(new_run/'maps/gmmap/object_language_bank.npz')),indent=2)+'\n')
        lines += ['## 新增v67/v68验证','',
            '上面的“不晋级”段落只指历史v63/v64/v65，不代表新版本已通过或失败。',
            f"v68：最终语义mIoU={rows[name]['semantic_miou']:.5f}，f-mIoU={rows[name]['fmiou']:.5f}；树干IoU={rows[name]['class_iou'][15]:.5f}。",
            f"树干前端正确点={stage['both_correct']+stage['frontend_correct_map_wrong']}，最终正确点={stage['both_correct']+stage['frontend_wrong_map_correct']}，真值点={stage['gt_points']}。",
            'v67将结构类的补全支持与实体proposal union分开；v68再按NACLIP crop224/stride112局部滑窗，批量8张独立裁剪。阈值和对象身份设置不变，使用OpenAI ViT-B/16额外权重。',
            '这是本方法的前端消融，不是官方NACLIP/RayFronts完整系统。运行不使用GT；父类别关系只用于空间允许域，置信度乘积是启发式而非校准后验。',
            '10帧前端诊断、100帧建图以及完整序列必须分开；尚未证明跨场景显著提升、实例超越或10Hz实时。',
            '本轮新增原始结果：/runs/outdoor-local-encoder-20260913。',
            '', '```bash', 'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/report-outdoor-taxonomy-dev.py --include-native-local --output reports/latest/outdoor_local_semantics_v68', '```','']
        audits={}
        for tag in ('b16-front10','b16-parent-front10','b16-sliding-front10'):
            path=native_runs/tag/'audit.json'
            audits[tag]=dict(source=record(path),audit=read(path))
        (out/'frontend_gate.json').write_text(json.dumps(audits,indent=2)+'\n')
        import cv2
        from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
        from gmmapro.evaluation.semantic_kitti import SurfaceScanProjector,remap_official
        data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,end=100,max_depth_m=80.))
        projectors={}
        latest_name = 'v70 dual descriptors' if args.include_causal else 'v68 native-scale sliding'
        if args.include_shared: latest_name='v71 shared native'
        for name in ('v56 fixed native',latest_name):
            with np.load(specs[name][2]/'raw_predictions/gmmap.npz',allow_pickle=False) as a:
                projectors[name]=SurfaceScanProjector(a['xyz'],a['labels'],a['instance_ids'])
        colours=plt.get_cmap('tab20')(np.arange(20));colours[0]=[0,0,0,1]
        fig,axes=plt.subplots(3,3,figsize=(18,8))
        for row,frame in enumerate((0,50,99)):
            query=Path('/runs/outdoor-common-canonical-dev100-r2/queries')/f'{frame:06d}.npz'
            with np.load(query,allow_pickle=False) as q:
                gt=remap_official(q['gt_semantic_raw']);valid=q['observed_mask']&q['static_mask']&(q['ranges_m']<=80)&(gt>0)
                pred={'GT':gt}
                for name,engine in projectors.items(): pred[name]=remap_official(engine.project(q['query_xyz'],max_distance_m=.5)[0])
            camera=data.scan_camera_points(data.read_scan(frame))[valid]
            u=data.intrinsics[0,0]*camera[:,0]/camera[:,2]+data.intrinsics[0,2]
            v=data.intrinsics[1,1]*camera[:,1]/camera[:,2]+data.intrinsics[1,2]
            rgb=cv2.cvtColor(cv2.imread(str(data.image_path(frame))),cv2.COLOR_BGR2RGB)
            for ax,(name,labels) in zip(axes[row],pred.items()):
                ax.imshow((rgb*.45).astype(np.uint8));ax.scatter(u,v,c=colours[labels[valid]],s=1,linewidths=0)
                ax.set(xlim=(0,rgb.shape[1]),ylim=(rgb.shape[0],0),title=f'frame {frame}: {name}');ax.axis('off')
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=colours[i],label=OFFICIAL_CLASS_NAMES[i]) for i in range(20)],loc='lower center',ncol=10,fontsize=8)
        fig.suptitle('Fixed frames 0/50/99, same observed static sensor queries; unknown black; RGB image coordinates')
        fig.tight_layout(rect=(0,.1,1,.95));fig.savefig(out/('qualitative_gt_v56_v71.png' if args.include_shared else 'qualitative_gt_v56_v70.png' if args.include_causal else 'qualitative_gt_v56_v68.png'),dpi=170);plt.close(fig)
    if args.include_causal:
        audit = read(causal_runs/'cpu-gate/audit.json')
        before_run = specs['v68 native-scale sliding'][2]
        after_run = specs['v69 causal abstention'][2]
        cache_equal = {}
        for field in ('labels','confidence'):
            cache_equal[field] = True
            for frame in range(100):
                with np.load(before_run/f'frozen_predictions/{frame:06d}.npz') as b, np.load(after_run/f'frozen_predictions/{frame:06d}.npz') as c:
                    cache_equal[field] &= bool(np.array_equal(b[field],c[field]))
        if not all(cache_equal.values()):
            raise ValueError('v69 changed raw observation labels or confidence')
        with np.load(before_run/'maps/gmmap/object_language_bank.npz') as b, np.load(after_run/'maps/gmmap/object_language_bank.npz') as c:
            identity_equal = {k:bool(np.array_equal(b[k],c[k])) for k in ('track_ids','published_track_ids','observation_counts')}
        geometry_equal = {}
        with np.load(before_run/'raw_predictions/gmmap_ellipsoids.npz') as b, np.load(after_run/'raw_predictions/gmmap_ellipsoids.npz') as c:
            geometry_equal = {k:bool(np.array_equal(b[k],c[k])) for k in ('component_ids','means','covariances','is_free','appearance_mean','appearance_variance','appearance_weight')}
        if not all(identity_equal.values()) or not all(geometry_equal.values()):
            raise ValueError('v69 unexpectedly changed native geometry/appearance or track identities')
        from scipy.spatial import cKDTree
        audits = {}
        for key in ('v69 causal abstention','v70 dual descriptors'):
            run = specs[key][2]
            with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as e:
                free_count = int(np.count_nonzero(e['semantic_labels'][e['is_free'].astype(bool)]))
                if free_count: raise ValueError('free semantics')
            with np.load(before_run/'raw_predictions/gmmap.npz') as b, np.load(run/'raw_predictions/gmmap.npz') as c:
                dist, nearest = cKDTree(c['xyz']).query(b['xyz'])
                matched = dist < 1e-7
                audits[key] = dict(free_label_count=free_count, surface_points=len(c['xyz']),
                    v68_points_at_same_coordinate=int(matched.sum()),
                    semantic_changes_on_same_coordinates=int(np.count_nonzero(matched & (b['labels']!=c['labels'][nearest]))),
                    instance_id_changes_on_same_coordinates=int(np.count_nonzero(matched & (b['instance_ids']!=c['instance_ids'][nearest]))),
                    note='Numeric ID changes alone are not merge/fragment errors; compare matched-instance evaluation instead.')
        (out/'causal_integrity_audit.json').write_text(json.dumps(dict(cpu_gate=audit,
            v69_observation_arrays_equal=cache_equal,v69_bank_identity_equal=identity_equal,
            v69_native_geometry_and_appearance_equal=geometry_equal,surface_audits=audits),indent=2)+'\n')
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        frames=audit['frames']
        axes[0].plot([r['frame_id'] for r in frames],[r['abstained'] for r in frames]);axes[0].set(title='Coarse votes abstained (no label propagation)',xlabel='Frame',ylabel='Pixels')
        axes[1].plot([r['frame_id'] for r in frames],[1000*r['latency_s'] for r in frames]);axes[1].set(title='CPU-only evidence gate',xlabel='Frame',ylabel='Milliseconds')
        fig.tight_layout();fig.savefig(out/'causal_abstention_curve.png',dpi=160);plt.close(fig)
        lines += ['## v69 / v70 受控开发验证','',
            'v69只暂缓有上一真实关键帧、当前深度一致支持的父类投票；不传播细标签。v70在v69上仅改用先前v63的dense-mask对象描述，独立B16细语义不注入B32对象库。两个完整100帧结果和负结果均保留，尚不作为最终测试结论。',
            '因果完整性审计逐帧验证v69原始labels/confidence不变，native几何及appearance相同、对象ID表相同；空间支持导出及最终实例ID仍需独立检查。',
            '未实现持久存储在线缓冲用于进程恢复；最终地图可查询，但不能声称从最终序列化文件精确恢复中断的前端暂缓状态。40KB只指有限点缓冲，整帧布尔mask及临时数组由RSS计量。',
            'v69/v70运行原始文件：/runs/outdoor-causal-abstention-20260913；CPU门控：cpu-gate/audit.json；完整评估：v69-common/v70-common。',
            '不同GPU及系统负载下的墙钟小幅差别不是严格加速证据；帧处理耗时不含FastSAM缓存生成、启动/结束及全部评估。',
            '', '```bash','PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/report-outdoor-taxonomy-dev.py --include-causal --output reports/latest/outdoor_causal_semantics_v70','```','']
        lines += ['## 本轮判定与优化重点','',
            'v69保留为语义候选，v70保留为实例/语义折中候选；不覆盖v56冻结基线。v70没有同时超过所有比较方法的所有指标：例如mAcc仍低于RayFronts；只有一个开发片段，不能称统计显著。',
            'v70相较v69主要损失car/bicycle语义IoU，实例提升发生在最终语义条件化表面及实例解码；tracker本身没有新增语言关联。parking/other-ground仍为0，fence也没有解决；other-ground仅10个真值点不足以选参。',
            '下一步优先隔离几何支持、实例身份与类别解码的耦合，分别检查car/bicycle的漏检、背景误吸收与错误合并；不能再只凭bank ID不变就认定实例结果不变。',
            '', '| Condition | trunk IoU | Frame mean/P95 s | Segmentation s | Integration s | Online instance s | Cache write s | Map + object bytes |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for n in ('v68 native-scale sliding','v69 causal abstention','v70 dual descriptors')+(('v71 shared native',) if args.include_shared else ()):
            t=timing[n]['stages'];f=t['frame_processing_wall_s']
            lines.append(f"| {n} | {rows[n]['class_iou'][15]:.5f} | {f['mean']:.4f}/{f['p95']:.4f} | {t['segmentation_s']['mean']:.4f} | {t['gmmap_integration_s']['mean']:.4f} | {t['online_instance_s']['mean']:.4f} | {t['frozen_cache_write_s']['mean']:.4f} | {timing[n]['serialized']['total_with_object_language_bank']} |")
        lines += ['', '主耗时仍在积分与实例处理，而非新增约3ms的暂缓模块；cache压缩写入也约80ms。表中Frame计时不包含输入装载与FastSAM生成，不能按它声称端到端实时。',
            '测试：872 passed、1可选GPU测试跳过；GMMap CPU ctest 4/4。两个完整100帧GPU运行均无失败，报告没有重跑任何基线。KITTI-360/TartanGround新版本与长序列、三种子评估尚未完成，沿用历史结果时不替换方法版本或评测协议。','']
    if args.include_shared:
        baseline_run = specs['v70 dual descriptors'][2]
        shared_run = specs['v71 shared native'][2]
        with np.load(baseline_run/'raw_predictions/gmmap_ellipsoids.npz') as b, np.load(shared_run/'raw_predictions/gmmap_ellipsoids.npz') as c:
            geometry = {k: bool(np.array_equal(b[k], c[k])) for k in ('component_ids', 'means', 'covariances', 'is_free')}
            appearance = {k: bool(np.array_equal(b[k], c[k])) for k in ('appearance_mean', 'appearance_variance', 'appearance_weight')}
            free_semantics = int(np.count_nonzero(c['semantic_labels'][c['is_free'].astype(bool)]))
            counts = dict(occupied=int(np.count_nonzero(~c['is_free'].astype(bool))), free=int(np.count_nonzero(c['is_free'])))
        with np.load(baseline_run/'maps/gmmap/object_language_bank.npz') as b, np.load(shared_run/'maps/gmmap/object_language_bank.npz') as c:
            bank_identity = {k: bool(np.array_equal(b[k], c[k])) for k in ('track_ids', 'published_track_ids', 'observation_counts')}
        if not all(geometry.values()) or not all(bank_identity.values()) or free_semantics:
            raise ValueError('shared encoder violated geometry, bank identity or free-space invariant')
        (out/'shared_integrity_audit.json').write_text(json.dumps(dict(
            compared=['v70', 'v71'], geometry_equal=geometry, appearance_equal=appearance,
            bank_identity_equal=bank_identity, free_gaussians_with_semantics=free_semantics,
            gaussian_counts=counts,
            caveat='Appearance arrays differ; bank ID equality does NOT imply identical final class-conditioned surface or instance masks.',
            sources=[record(r/f) for r in (baseline_run,shared_run) for f in ('raw_predictions/gmmap_ellipsoids.npz','maps/gmmap/object_language_bank.npz')]),indent=2)+'\n')
        lines = ['# v71 共享语义编码器：开发验证（2026-09-14）','',
            '本页完整建图结果仅为SemanticKITTI08前100帧、seed0；三个数据集各10帧的前端对照另见[REGION_PROBES.md](REGION_PROBES.md)。不把前端诊断写成三个数据集的完整建图测试。','',
            'v71复用原生NACLIP B16的一次滑窗前向，同时得到局部类别logits和对象区域描述，移除B32对象编码器；仍保留B0结构先验。语义视觉编码器从3个减少至2个，FastSAM提议模型另计。对象bank重新建立，语言向量不进入Gaussian/free。','',
            '完整100帧：semantic mIoU .20578、f-mIoU .59628、mAcc .38486、instance mIoU .48205、F1@50 .37452。相对v70语义mIoU提高.00286，但实例mIoU下降.00700、F1@50下降.00629，不能称全面更优。RayFronts mAcc .42834仍更高；没有跨场景显著性结论。','',
            '平均帧处理.5254s（v70 .5043s），本次没有总帧加速。segmentation .0569s、integration .2896s、online instance .0969s；当前重点仍是CPU积分和实例处理。map+对象bank 4,704,135bytes，peak RSS 2,209,062,912bytes，peak Torch VRAM 674,820,096bytes；Torch峰值不是所有原生CUDA分配的总显存。帧计时不包括FastSAM缓存生成、全部输入I/O、初始化和最终评估，不能称端到端实时。','',
            'shared_integrity_audit.json验证v70/v71 native component-ID/means/covariance/free完全相同、对象bank ID与观测计数相同、free语义为0。appearance累计数组不同，最终语义条件化表面/实例分数也不同；不以对象ID不变掩盖这种耦合。','',
            '可视化：occupied_free_local_ellipsoids.png为occupied/free/局部语义模式三行，qualitative_gt_v56_v71.png对照真值；region_probe_per_class.png覆盖三个前端开发场景完整词表。原始新结果位于/runs/outdoor-shared-20260914，不提交缓存和权重。','',
            '本轮测试874 passed/1可选GPU测试跳过；CPU ctest4/4。历史段落中的测试数和“不晋级”保留其版本限定，不代表本轮状态。','',
            '```bash',
            'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/report-outdoor-taxonomy-dev.py --include-shared --output reports/latest/outdoor_shared_v71',
            'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/report-outdoor-region-probes.py --output reports/latest/outdoor_shared_v71',
            '```','', '## 历史对照及完整指标',''] + lines
    (out/'README.md').write_text('\n'.join(lines))


if __name__=='__main__': main()
