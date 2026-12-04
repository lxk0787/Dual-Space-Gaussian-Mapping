#!/usr/bin/env python3
"""Assemble validated full-scene ablations, without selecting scene-wise winners."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/runs/outdoor-deadline-20260919')
OLD = Path('/runs/outdoor-common-environments-v1')
SCENES = [('kitti360', 'kitti360_0000'), ('semantickitti', 'semantickitti_08'),
          ('Downtown', 'tartanground_Downtown_P0000'), ('Gascola', 'Gascola'),
          ('SeasonalForestAutumn', 'SeasonalForestAutumn')]
CANDIDATES = ('U8', 'U9', 'U10')


def read(path):
    return json.loads(Path(path).read_text())


def merge_reports(reports):
    rows = {}
    for report in reports:
        candidate = report['candidate']
        if report['status'] != 'complete' or report['failures']:
            raise ValueError('Refuse incomplete or failed validation: ' + candidate)
        owned = [r for r in report['rows'] if r['method'] == 'GMMap-' + candidate]
        if {r['scene'] for r in owned} != {s for _, s in SCENES} or len(owned) != 5:
            raise ValueError('Require all five registered scenes for each candidate')
        for row in report['rows']:
            key = (row['scene'], row['method'])
            if key in rows and rows[key]['metrics'] != row['metrics']:
                raise ValueError('Conflicting reused baseline: ' + str(key))
            rows[key] = row
    return list(rows.values())


def lookup(rows, scene, method):
    return next(r for r in rows if r['scene'] == scene and r['method'] == method)


def decoder_audit(candidate, key):
    base = OLD / ('full-U7-' + key)
    run = RAW / ('full-' + candidate + '-' + key)
    before = read(base / 'scene_metrics.json')['gmmap']
    after = read(run / 'scene_metrics.json')['gmmap']
    a = before['decoder']; b = after['decoder']
    compact = lambda v: {k: x for k, x in v.items() if not isinstance(x, (list, dict))}
    return dict(tracker_exact_equal=a.get('tracker') == b.get('tracker'),
                identity_graph_exact_equal=a.get('identity_graph') == b.get('identity_graph'),
                geometry_before=compact(a.get('geometry', {})), geometry_after=compact(b.get('geometry', {})),
                component_identity_before=compact(a.get('online_component_identity', {})),
                component_identity_after=compact(b.get('online_component_identity', {})),
                surface_points_before=before['surface_points'], surface_points_after=after['surface_points'],
                sources=[record(base/'scene_metrics.json'), record(run/'scene_metrics.json')])


def aligned_plot(key, scene, rows, output):
    """Only exact evaluator query positions. Never reproject or align visually."""
    files = [('GMMap-U7', OLD/('full-U7-'+key)/'evaluation/official_aligned_prediction.npz')]
    files += [('GMMap-'+c, RAW/('full-'+c+'-'+key)/'evaluation/official_aligned_prediction.npz') for c in CANDIDATES]
    for method in ('OVI-adapted', 'FindAnything-adapted'):
        row = lookup(rows, scene, method)
        summaries = [Path(s['path']) for s in row.get('sources', []) if s['path'].endswith('/summary.json')]
        files += [(method, p.parent/'official_aligned_prediction.npz') for p in summaries[:1]]
    aligned = {}; sources = []; missing = []
    xyz = gt = None
    for method, path in files:
        if not path.exists():
            missing.append(dict(method=method, path=str(path))); continue
        with np.load(path) as z:
            if xyz is None: xyz=z['xyz'].copy(); gt=z['ground_truth'].copy()
            else:
                np.testing.assert_array_equal(xyz, z['xyz']); np.testing.assert_array_equal(gt, z['ground_truth'])
            aligned[method]=z['prediction'].copy()
        sources.append(record(path))
    ray_path=OLD/('rayfronts-'+key)/'raw_prediction.pt'
    if ray_path.exists():
        import torch
        z=torch.load(ray_path, map_location='cpu', weights_only=False)
        np.testing.assert_array_equal(xyz, z['semseg_pred_xyz'].numpy())
        aligned['RayFronts']=z['semseg_pred_index'].numpy(); sources.append(record(ray_path))
    else:
        missing.append(dict(method='RayFronts', reason='No saved query-aligned raw prediction at expected path; metrics retained, no invented visualization.'))
    names=list(lookup(rows, scene, 'RayFronts')['metrics']['class_iou'])
    colors=np.random.default_rng(17).uniform(.12,.9,(len(names)+1,3)); colors[0]=.65
    sample=np.linspace(0,len(gt)-1,min(45000,len(gt))).astype(int)
    entries=[('GT',gt)]+list(aligned.items())
    fig,axs=plt.subplots(len(entries),2,figsize=(10,3*len(entries)),sharex=True,sharey=True)
    for index,(method,pred) in enumerate(entries):
        errors=np.where(gt==0,0,np.where(gt==pred,1,2))
        for col,cs in enumerate((colors[pred[sample]],np.array(['gray','seagreen','crimson'])[errors[sample]])):
            ax=axs[index,col];ax.scatter(xyz[sample,0],xyz[sample,2],c=cs,s=.4,rasterized=True)
            ax.set(aspect='equal',ylabel='World Z (m)',title=method+(' semantics' if col==0 else ' correct(green) / error(red)'))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=colors[i+1],label=n) for i,n in enumerate(names)],loc='lower center',ncol=4,fontsize=7)
    fig.suptitle(key+' — identical GT query positions; deterministic display subset')
    fig.tight_layout(rect=(0,.04,1,.985));fig.savefig(output/('GT-errors-'+key+'.png'),dpi=125);plt.close(fig)
    return dict(sources=sources,missing=missing,query_points=len(gt),display_points=len(sample))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_deadline_20260919')
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    paths=[a.output/c/(c+'_scene_wise.json') for c in CANDIDATES]
    reports=list(map(read,paths));rows=merge_reports(reports)
    spec=importlib.util.spec_from_file_location('deadline_detail',ROOT/'scripts/report-outdoor-deadline.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    diagnostics={};qualitative={}
    for key,scene in SCENES:
        ray=lookup(rows,scene,'RayFronts');names=list(ray['metrics']['class_iou'])
        base=helper.class_values(lookup(rows,scene,'GMMap-U7'),names)
        diagnostics[scene]={}
        for c in CANDIDATES:
            values=helper.class_values(lookup(rows,scene,'GMMap-'+c),names)
            differences=[dict(name=n,u7=b,candidate=v,rayfronts=ray['metrics']['class_iou'][n],delta=v-b)
                         for n,b,v in zip(names,base,values) if b is not None and v is not None]
            diagnostics[scene][c]=dict(class_changes=sorted(differences,key=lambda x:x['delta']),decoder=decoder_audit(c,key))
        if key not in ('kitti360','semantickitti'):
            qualitative[key]=aligned_plot(key,scene,rows,a.output)
    methods=['GMMap-U7','GMMap-U8','GMMap-U9','GMMap-U10','RayFronts','OVI-adapted','FindAnything']
    def row_for(scene,method):
        if method=='FindAnything':
            method='FindAnything-StereoSmall-adapted' if scene == 'kitti360_0000' else 'FindAnything-adapted'
        return lookup(rows,scene,method)
    fig,axs=plt.subplots(2,1,figsize=(12,8))
    for ax,metric in zip(axs,('semantic_miou','semantic_fmiou')):
        values=np.array([[row_for(s,m)['metrics'][metric] for _,s in SCENES] for m in methods])
        im=ax.imshow(values,aspect='auto',vmin=0,vmax=1)
        for i in range(len(methods)):
            for j in range(5):ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',color='white' if values[i,j]<.55 else 'black')
        ax.set_yticks(range(len(methods)));ax.set_yticklabels(methods)
        ax.set_xticks(range(5));ax.set_xticklabels([s[0] for s in SCENES]);ax.set_title(metric+' — no cross-taxonomy average')
        fig.colorbar(im,ax=ax,fraction=.015)
    fig.tight_layout();fig.savefig(a.output/'all-methods-semantic.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for index,c in enumerate(CANDIDATES):
        x=np.arange(5)+(index-1)*.25
        axs[0].bar(x,[lookup(rows,s,'GMMap-'+c)['timing']['frame_processing_wall_s']['mean'] for _,s in SCENES],.25,label=c)
        axs[1].bar(x,[lookup(rows,s,'GMMap-'+c)['resources']['published_bundle_bytes']/2**20 for _,s in SCENES],.25,label=c)
    for ax,title in zip(axs,('Processing mean s/frame (cached proposals, NOT end-to-end)','Map snapshot + final prediction MiB (NOT resumable tracker)')):
        ax.set_xticks(range(5));ax.set_xticklabels([k for k,_ in SCENES],rotation=20,ha='right');ax.set_title(title,fontsize=9);ax.legend()
    fig.tight_layout();fig.savefig(a.output/'resources.png',dpi=170);plt.close(fig)
    sample_source=RAW/'sampling-audit/tangent-grid-failure.png'
    shutil.copyfile(sample_source,a.output/'tangent-grid-failure.png')
    result=dict(status='complete',rows=rows,diagnostics=diagnostics,qualitative=qualitative,
                candidate_reports=list(map(record,paths)),accepted={r['candidate']:r['accepted'] for r in reports},
                promotion='none; retain U7 uniform reference, all negative results preserved',
                sampling_audit=record(RAW/'sampling-audit/sampling_audit.json'),
                source_of_sampling_figure=record(sample_source),seed=0,seed_std=None,bootstrap95=None,
                retrieval_smoke=record(RAW/'query-full-U9-Downtown.json'),
                cross_dataset_macro=None,failures=[f for r in reports for f in r['failures']])
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# 三数据集 / 五完整场景：U8–U10统一候选验证','',
           '**15次完整运行及产物校验均通过；三个候选均未通过事先冻结的跨场景精度门槛。不提升默认方案，保留U7统一参考。**',
           '这不是“目标已达到”：尚未同时超越RayFronts、OVI、FindAnything，也没有端到端实时证据。',
           '评估全部在北京时间2026-09-19 16:00前结束；报告整理在之后完成。未追加长实验。','',
           '## 范围和可比性','',
           'KITTI-360 0000：955个step=11有效姿态选定帧、44个官方静态GT窗口；SemanticKITTI 08：4071帧；',
           'TartanGround Downtown/Gascola/SeasonalForestAutumn：103/112/145个step=11选定帧，覆盖各自完整注册轨迹，不是每个原始视频帧。',
           '所有方法在各场景沿用相同已冻结评测GT、类别、查询规则；数据集之间的词表和GT形态不同，不混算macro。',
           '单seed0开发/重复迁移结果，不是独立测试主表；没有置信区间或统计显著性宣称。',
           'KITTI/SK FindAnything使用用户提供FoundationStereoSmall，非论文默认UniMatch-SLAM；TG使用现有RGB-D。',
           'OVI为室外输入适配版；RayFronts为已验证官方语义管线。已有基线直接复用，未重复占用GPU。','',
           '## 完整语义比较','',
           '每格为 **mIoU / f-mIoU**，均0–1；f-mIoU是按GT类别频率加权IoU，不是filtered mIoU。','',
           '| 方法 | KITTI-360 0000 | SemanticKITTI 08 | Downtown | Gascola | SeasonalForestAutumn |',
           '|---|---:|---:|---:|---:|---:|']
    for method in methods:
        vals=[row_for(s,method)['metrics'] for _,s in SCENES]
        lines.append('| '+method+' | '+' | '.join(f"{m['semantic_miou']:.4f} / {m['semantic_fmiou']:.4f}" for m in vals)+' |')
    lines+=['','![语义全表](all-methods-semantic.png)','',
            '## 实例比较（不能把F1当AP）','',
            '| 方法 | KITTI AP25 / AP50 / AP75 | SK matched mIoU / F1@25 / F1@50 / F1@75 |','|---|---:|---:|']
    for method in methods:
        k=row_for('kitti360_0000',method)['metrics'];s=row_for('semantickitti_08',method)['metrics'].get('instance') or {}
        fmt=lambda x:'N/A' if x is None else f'{x:.4f}'
        kval=[k.get(x) for x in ('instance_ap25','instance_ap50','instance_ap75')]
        sval=[s.get('matched_instance_miou',s.get('matched_miou'))]+[s.get('one_to_one_f1_'+x,s.get('f1_'+x)) for x in ('25','50','75')]
        lines.append('| '+method+' | '+' / '.join(map(fmt,kval))+' | '+' / '.join(map(fmt,sval))+' |')
    lines+=['','KITTI实例仅官方building/car。TG没有确认的持久3D实例GT；RayFronts等语义输出没有原生持久实例时记N/A，不生成假AP。',
            'PQ/LSTQ、mAcc/OA、NACLIP/Trident、所有逐类值及源文件校验见summary.json和各候选子报告。','',
            '## 为什么没有统一提升','',
            '- U8：把局部支持发布改成带观测可靠性的竞争。SK得到实际实例/语义增益，但KITTI AP50略退、两个自然场景mIoU略退；不能事后放宽门槛。',
            '- U9：官方SAN单语义前端替换B0+NACLIP，五场景语义均退。它也改变语义发布频率/语言特征空间，不是地图表示消融。不能因SK实例F1变好就说跟踪变好了。',
            '- U10：修复偶数短轴网格导致细长椭圆长轴完全被裁掉的真实导出缺陷，但扩大带单标签的支持会改变实例空间连通关系。语义覆盖变好不意味着身份边界正确。',
            '- 硬证据：SK四个版本的完整tracker和identity_graph诊断一致；U7/U10几何core数1459→1172，最终core数1363→1104，F1@50 .4265→.3329。问题出现在表面解码/空间支持，而不是新增tracking架构。误合并是与这些证据一致的解释，尚非逐GT对象归因证明。',
            '- 代码路径：`ellipsoid_instances.py::_radius_cores`先在同语义表面点上以固定半径BFS形成不可分core，之后`merge_instance_cores_by_entity_evidence`只能合并core、不能拆分已连通的对象。U10增加长轴点后会改变第一阶段图拓扑；后续即使有正确online ID也不能撤销这个阶段的错误连通。',
            '- 原生GMMap二进制在每个候选和U7之间逐字节一致；free标签始终为0。U9历史导出AABB随有语义观测改变，导出成员数可能不同；共享ID几何相同，正式GT查询集合不变。这是明确披露的耦合，不应称严格地图单因素。','',
            '### 逐场景类别差距（仅诊断，未据此重调本轮阈值）','']
    for key,scene in SCENES:
        names=list(lookup(rows,scene,'RayFronts')['metrics']['class_iou'])
        own=helper.class_values(lookup(rows,scene,'GMMap-U7'),names)
        ray=helper.class_values(lookup(rows,scene,'RayFronts'),names)
        gaps=sorted([(n,r-b,b,r) for n,b,r in zip(names,own,ray) if b is not None and r is not None],key=lambda t:t[1],reverse=True)[:5]
        lines.append('- '+key+'：'+ '；'.join(f'{n} U7/Ray={b:.3f}/{r:.3f}' for n,d,b,r in gaps)+ '。')
    lines+=['','## 性能与存储','',
            '| 候选 / 场景 | processing mean / P50 / P95 秒 | 地图快照 MiB | 加最终预测 MiB | 主进程RSS / PyTorch allocated峰值 GiB |','|---|---:|---:|---:|---:|']
    for c in CANDIDATES:
        for _,scene in SCENES:
            r=lookup(rows,scene,'GMMap-'+c);t=r['timing']['frame_processing_wall_s'];v=r['resources']
            lines.append(f"| {c} / {scene} | {t['mean']:.3f} / {t['p50']:.3f} / {t['p95']:.3f} | {v['snapshot_bytes']/2**20:.2f} | {v['published_bundle_bytes']/2**20:.2f} | {v['peak_rss_bytes']/2**30:.2f} / {v['peak_vram_bytes']/2**30:.2f} |")
    lines+=['','以上复用FastSAM缓存，不包含所有输入生成/初始化/最终解码；共享服务器资源、代码性能版本有差异，不能当严格性能消融或宣称实时。',
            '显存为torch.cuda.max_memory_allocated，不含原生GMMap CUDA分配，不是进程/整卡完整峰值；RSS为RUSAGE_SELF高水位。需要独立采样器才能完成总系统峰值对比。',
            '地图快照包含对象语言bank，但尚不是包含全部在线tracker的可恢复checkpoint；不能以此宣称完整系统状态极小。',
            '精确保持结果的实体归约及模式验证缓存已有确定性测试/microbenchmark；50k modes热验证约14–18ms，旧路径约89–97ms；冷缓存反而略慢，未冒充整个系统加速。',
            '![性能与存储](resources.png)','',
            '## 可视化和复现','',
            '- 各候选目录：每场景逐类柱图、完整时延曲线、occupied/free椭球两行、active局部语义椭球第三行。',
            '- `GT-errors-*.png`：三个TG场景的GT与候选/基线误差，严格相同GT查询点；Downtown缺Ray保存的逐点预测，图不伪造，指标照常保留。',
            '- `tangent-grid-failure.png`：五场景原生椭球的采样缺陷示例，非GT拟合，不等价于性能提高。',
            '- 原始预测、配置、manifest、日志：`/runs/outdoor-deadline-20260919/`。',
            '- SAN对象bank已在完整Downtown产物上用官方匹配文本空间执行CPU查询；vehicle/door各返回top-3，加载和文本编码约4.05秒、两次bank排序合计约10.9ms。仅验证链路，不是GT检索精度或导航成功率。',
            '- [U8完整表](U8/U8_README.md) / [U9完整表](U9/U9_README.md) / [U10完整表](U10/U10_README.md)。','',
            '验证：997项Python测试通过，1项显式GPU可选测试跳过；原生CPU ctest 4/4通过。测试日志保存在原始产物目录。','',
            '```bash',
            'for candidate in U8 U9 U10; do',
            '  PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /opt/conda/envs/gmmappro/bin/python scripts/report-outdoor-deadline.py \\',
            '    --candidate "$candidate" --output "reports/latest/outdoor_deadline_20260919/$candidate"',
            'done',
            'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /opt/conda/envs/gmmappro/bin/python scripts/report-outdoor-deadline-overview.py',
            '```','',
            '## 下一步（未运行）','',
            '优先在固定在线track证据下解耦语义表面覆盖与实例归属：长轴补点不能无条件复制父Gaussian top-1实例，改成只在已观测、depth-consistent实体局部支持内发布身份；其余点保留语义但实例可未定。',
            '先对已缓存的五场景做相同配置解码对照，验证GT对象级merge/fragment，而不是再叠一个大语义模型或改tracking。只有统一门槛通过才进入新完整轮次。']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='complete',candidates=result['accepted'],scenes=5,runs=15,plots=len(list(a.output.rglob('*.png'))))))


if __name__=='__main__':
    main()
