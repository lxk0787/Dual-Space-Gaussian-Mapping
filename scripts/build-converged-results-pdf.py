#!/usr/bin/env python3
"""CPU-only Chinese report from immutable, hash-checked evaluation receipts."""
import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATEST = ROOT / 'reports/latest'
CURRENT = LATEST / 'converged_full_evaluation_20261009'
SUPPLEMENT = LATEST / 'missing_baselines_unified_20260930'
RELEASE = LATEST / 'unified_indoor_outdoor_release_20261009'
spec = importlib.util.spec_from_file_location('pdf_common', ROOT / 'scripts/build-indoor-outdoor-results-pdf.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
fmt, mean = common.fmt, common.stat_mean
DATASETS = ['replica', 'scannet_ovi18_nyu40', 'kitti360', 'semantickitti']
TITLES = dict(zip(DATASETS, ['Replica · 8 场景', 'ScanNet · OVI-18 / NYU40', 'KITTI-360 · public 9', 'SemanticKITTI · 00–10']))
common.NAMES.update(converged='当前收敛版', outdoor_R_reference='历史室外 R', OVI='OVI-MAP')
common.LABELS.update(apall='APall', semantic_instance_ap75='SI-AP75', points='评测点数')
for _threshold in (25, 50, 75):
    for _key, _label in [('f1_', '1:1 F1@'), ('precision', '1:1 P@'), ('recall', '1:1 R@')]:
        common.LABELS['one_to_one_' + _key + str(_threshold)] = _label + str(_threshold)


def verify_manifest(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    outputs = manifest['outputs']
    records = ([{'path': str(directory / k), 'sha256': v} for k, v in outputs.items()]
               if isinstance(outputs, dict) else outputs)
    for record in records:
        path = Path(record['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Source hash mismatch: ' + str(path))
    return manifest


def primary(group):
    return group.get('range') == 'all' and (
        group['dataset'] in DATASETS[:2] or
        (group.get('vocabulary') == 'native' and group.get('radius_m') == .5))


def stat(value):
    if 'full_cohort' in value:
        return value['full_cohort']
    if value.get('missing_cells'):
        return None
    return dict(mean=value.get('macro_mean', value.get('mean')), scene_std=value.get('std_across_scenes'),
                ci95=value.get('scene_bootstrap_95_ci'))


def title(group):
    name = common.NAMES.get(group['method'], group['method'])
    name += ' / ' + group.get('identity', 'native')
    if group['method'] in ('ovo_slam', 'ovo_adapted'):
        name += ' [seed 0]'
    return name


def load_evidence(e):
    manifest = verify_manifest(CURRENT)
    verify_manifest(SUPPLEMENT)
    for root in (CURRENT, SUPPLEMENT):
        e.use(root / 'manifest.json')
    groups = e.read(CURRENT / 'aggregate.json')
    rows = e.read(CURRENT / 'scene_wise.json') + e.read(CURRENT / 'baseline_scene_wise.json')
    indoor = e.read(SUPPLEMENT / 'indoor_aggregate.json')
    for ds, key in zip(DATASETS[:2], ['replica_ovi8', 'scannet_ovi18_nyu40']):
        for method, record in indoor[key].items():
            groups.append(dict(dataset=ds, method=method.replace(' +CC26', ''), identity='cc26',
                               vocabulary='Replica51' if ds == 'replica' else 'NYU40',
                               radius_m=.05, range='all', metrics=record['aggregate']))
    for row in e.read(SUPPLEMENT / 'indoor_scene_wise.json'):
        ds = 'replica' if row['dataset'] == 'replica' else 'scannet_ovi18_nyu40'
        rows.append(dict(row, dataset=ds, identity='cc26', range='all', radius_m=.05,
                         vocabulary='Replica51' if ds == 'replica' else 'NYU40'))
    for group in e.read(SUPPLEMENT / 'outdoor_aggregate_primary.json'):
        groups.append(dict(group, metrics={m['metric']: m for m in group['metrics']}))
    rows.extend(e.read(SUPPLEMENT / 'outdoor_scene_wise_primary.json'))
    ovo = e.read(LATEST / 'deadline_20260912/indoor/ovo18_adapted_aggregate.json')
    groups.append(dict(dataset=DATASETS[1], method='ovo_adapted', identity='native',
                       vocabulary='NYU40', radius_m=.05, range='all', metrics=ovo['aggregate']['ovo_adapted']))
    for item in ovo['scenes']:
        rows.append(dict(dataset=DATASETS[1], method='ovo_adapted', identity='native', vocabulary='NYU40',
                         radius_m=.05, range='all', scene=item['scene'], seed=0, metrics=item['ovo_adapted']))
    for name in ['class_scene_wise.json', 'resources.json', 'readout_timing.json',
                 'failure_history.json', 'validation.json', 'execution_context.json',
                 'paired_scene_differences.json', 'gt_positive_instance_supplement.json']:
        e.use(CURRENT / name)
    full = manifest['full_conditions']
    if hashlib.sha256(Path(full['path']).read_bytes()).hexdigest() != full['sha256']:
        raise ValueError('Full-condition evidence changed')
    e.use(full['path'])
    return groups, rows, manifest


class Book(common.Book):
    def build(self, output):
        from reportlab.platypus import SimpleDocTemplate
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus.tableofcontents import TableOfContents
        from reportlab.lib.styles import ParagraphStyle

        class Document(SimpleDocTemplate):
            def afterFlowable(self, flowable):
                if hasattr(flowable, '_bookmarkName'):
                    self.canv.bookmarkPage(flowable._bookmarkName)
                    self.canv.addOutlineEntry(flowable._plain_title, flowable._bookmarkName, flowable._level, False)
                    if flowable._level == 0:
                        self.notify('TOCEntry', (0, flowable._plain_title, self.page, flowable._bookmarkName))
        toc = TableOfContents()
        toc.levelStyles = [ParagraphStyle('TOCCN', fontName='NotoSC', fontSize=8, leading=12)]
        self.story = [toc if x == '__TOC__' else x for x in self.story]

        def chrome(canvas, doc):
            canvas.saveState()
            canvas.setFont('NotoSC', 7)
            canvas.drawString(48, A4[1]-28, 'GMMap ｜ 收敛室内外技术路线与完整实验指标 ｜ 2026-10-10')
            canvas.drawString(48, 24, '冻结证据汇编；N/A 不等于 0；不同协议不混合排名')
            canvas.drawRightString(A4[0]-48, 24, str(doc.page))
            canvas.restoreState()
        doc = Document(str(output), pagesize=A4, rightMargin=48, leftMargin=48,
                       topMargin=49, bottomMargin=43, title='GMMap 室内外技术路线与完整实验指标 · 20261010')
        doc.multiBuild(self.story, onFirstPage=chrome, onLaterPages=chrome)


def narrative(b, e):
    b.p('GMMap\n室内外统一椭球建图\n技术路线与完整实验指标', 'Title')
    b.p('收敛在线配置 · 全登记序列读出验证\n2026 年 10 月 10 日', 'Heading2')
    b.p('Replica 8 + ScanNet 18 + KITTI-360 9 + SemanticKITTI 11\n46 个场景/序列，seeds 0/1/2，138/138 评测单元完成。')
    b.p('本册复用已验证预测和评分，不重新运行网络或建图。当前算法主表与历史补测基线按相同评测条件并列；算法主表不混入仅两场景验证的开发扩展。')
    b.p('阅读顺序：技术路线 → 协议与边界 → 全指标主表 → 可视化 → 逐场景全指标 → 统计与资源。PDF 内嵌原始 JSON 附件，保留逐 seed、逐类、距离敏感性和来源哈希。')
    b.heading('目录')
    b.story.append('__TOC__')
    b.heading('1 · 当前技术路线：统一契约，保留域适配器')
    b.flow([
        ('输入', '标定 RGB、深度或投影 LiDAR、给定位姿。当前结果不是本系统估计相机轨迹的 SLAM 评测。'),
        ('3D 椭球几何分支', 'native GMMap 在线积累各向异性 occupied/free Gaussian；稳定 component ID 和 add/fuse/remove 谱系事件。free 不保存实例或语言。'),
        ('2D 实体掩膜分支', '室内 CropFormer + OVI 深度几何细化；室外 FastSAM-S + 冻结辅助结构处理。帧内区域 ID 不等同于永久对象。'),
        ('3D–2D 跟踪融合', '深度提升、可见性和重投影形成身份观测。室内沿用 OVI 因果关联和合并；室外沿用因果 tracker、occupied 证据图和 geometric cores。'),
        ('对象/区域语言', '室内 OVI view coverage + SigLIP 聚合与 v25 文本门控；室外 SegFormer/NACLIP region-odds 混合语义及对象语言银行。高维语言不复制到高斯。'),
        ('连续责任查询', '统一查询 A(x,g) R(g,o)，多椭球可支持同一对象。稀疏对象责任与几何支撑分离，未承诺质量保留为 unknown。'),
        ('输出与评测', '实例 ID、语义/文本查询及表面导出。室内保留公共 TSDF mesh；室外从 native GMM 导出。导航为潜在下游用途，本册没有导航成功率实验。'),
    ])
    b.heading('2 · 实现细节、数学含义与创新边界')
    b.p('几何：令 v=x−μ，d2=transpose(v) inverse(Σ+εI) v，k=exp(−d2/2)，在有效 sigma/likelihood 支撑中归一化 A；P(x,o)=sum_g A(x,g)R(g,o)。transpose 表示转置，inverse 表示矩阵逆。这是空间责任，不把未校准的高斯密度直接当占据概率。椭球轴来自协方差特征向量/特征值，连续性和各向异性允许同一地图适应平面、细长和局部结构。')
    b.p('室内对象模型：LineageGaussianBank 维护带 multiplicity 的加权充分统计 W=sum(w)、S=sum(wx)、Q=sum(w x transpose(x))，μ=S/W、Σ=Q/W−μ transpose(μ)。多个局部支持单元增量更新，身份变化后按 lineage 重解析。目标预算 2048 不是实测组件数量保证；publication 是状态发布，不等于每次离线重拟合整张地图。')
    b.p('两层椭球不能混淆：室内 native occupied/free 几何与独立的对象 GMM 并存，native 几何不承担对象语言；室外在 native occupied 支持上积累稀疏实例责任。对象身份并非几何高斯出生时的永久 top-1 标签。撤回有状态层和保留窗口限制，不是无限历史回滚。')
    b.p('统一的内容是表示契约、GaussianObjectQuery 和生命周期失效管理；不是统一了两个域的跟踪器/编码器。室外仍保留语义辅助的 core 合并，不应描述成完全语义无关的实例系统。SigLIP 和 CLIP 特征空间不可直接互换。')
    b.p('默认工程优化：revision 查询复用、原生 R-tree 空间相干查询、分段 CSR 归约、唯一 parent 解码。有限局部切平面支持、packed_keys 账本及恢复是独立开发路径，尚未进入全部默认在线实验；不能把其收益添加到当前全量主表。')
    b.p('可主张的实现贡献：连续各向异性几何与稀疏对象责任解耦；对象级语言存储；可追溯增量支持；统一读出与精确失效管理。当前证据不能支持“所有指标胜过基线”“完全移除 TSDF”或“端到端实时”。')
    b.heading('3 · 协议、统计与完整性')
    b.table(['数据集', '登记范围与评价'], [
        ['Replica', '8 场景，各 200 个选定帧，0:2000:10，Replica51，OVI 评测。'],
        ['ScanNet', 'OVI 所选 18 序列；NYU40 本地适配，不是官方 ScanNet200。'],
        ['KITTI-360', '公开可用 9 序列；静态最终地图，15 语义/9 thing 类。'],
        ['SemanticKITTI', '00–10，共 11 序列；静态最终地图，19 语义/8 thing 类。01 无静态 thing GT。'],
    ])
    b.p('室外统一 0.5 m 发布表面、5-NN、0.5 m 最大匹配距离；1/2 m 为敏感性分析；native/common13 和 native/CC26 条件独立保存。距离带为 0–10、10–20、20–40、40–80 m。至少 50 点实例。此为本项目静态 retrospective 最终地图协议，不是官方隐藏测试榜单，也不是因果时刻查询。')
    b.p('室内实例 AP25/50/75 沿用 OVI mean-precision 别名，本册标 mP25/50/75*；室外是 confidence-ranked PR-AP。跨域不可混算。语义 f-IoU 为 GT 类频率加权 IoU；实例 f-IoU 是项目 GT 规模加权指标，不是官方 iIoU。')
    b.p('先场景内 seed 平均，再跨场景 macro。当前报告使用 10,000 次场景 bootstrap；历史补测保留原 20,000 次 bootstrap。正文 mean/std/CI 都直接读取对应冻结统计，不选择 available-case 替代完整集。3 seeds 使用冻结前端缓存，不能解读为 3 次独立前端训练。')
    b.p('OVO 室内历史结果仅 seed 0。NACLIP/Trident/ConceptFusion/RayFronts 等无原生实例输出时使用固定语义 CC26 适配，不声称官方实例成绩。完整系统使用各自前端，比较的是同评价协议下系统结果，不是控制前端相同的纯表示消融。')
    b.p('SemanticKITTI 01 无静态实例 GT，完整 11 序列实例宏统计保留 N/A。另列明确标注的 GT-positive 10 序列描述性补表；不删除 01，不把缺失填成 0。其他缺失 AP 也原样保留。')
    b.p('当前 138/138 完成，最终失败场景 0；159 次历史执行/兼容恢复失败尝试已恢复且保留日志。测试 1477 passed、1 optional GPU skipped；GMMap CPU ctest 4/4。最新评测是保存的因果地图完整重读/重评，非新一轮全部网络在线计时。')
    for path in [ROOT / 'configs/system/three_branch_converged_v1.json', ROOT / 'configs/system/three_branch_coherent_v1.json',
                 ROOT / 'docs/68_三分支椭球开放词汇建图架构.md', RELEASE / 'README.md']:
        e.use(path)


def metric_tables(b, named_values, keys, label='方法'):
    b.metrics(named_values, keys, label=label)


def resource_pages(b, e):
    records = e.read(CURRENT / 'resources.json')
    times = e.read(CURRENT / 'readout_timing.json')
    lookup = {(x['dataset'], x['scene'], x['seed']): x for x in times}
    b.heading('资源与性能：历史在线记录，不冒充本轮实时测量')
    b.p('以下逐场景列 seed 0，全部三个 seeds 分项在 PDF 附件 resources.json。MiB=2²⁰ bytes。室内总存储计入 OVI TSDF shadow；室外全文件总量包含恢复/field 文件，不能直接当部署查询快照。未记录的 RSS/VRAM 保留 N/A。本轮 decode_s 是整张最终地图读出秒数，不是每帧秒数。')
    for ds in DATASETS:
        b.heading(TITLES[ds] + ' · 资源', 2, new=False)
        storage, timing, counts = [], [], []
        for x in records:
            if x['dataset'] != ds or x['seed'] != 0:
                continue
            if ds in DATASETS[:2]:
                h=x['historical_execution']; s=h.get('serialization', {}); st=h.get('map_statistics', {})
                vals=[s.get('native_map_serialized'), s.get('compact_map_serialized'), s.get('total_system_with_surface_control'), h.get('peak_rss_bytes'), h.get('peak_vram_bytes')]
                t=[h.get('elapsed_s') / h['completed_frames'] if h.get('completed_frames') else None, h.get('latency_p50_s'), h.get('latency_p95_s')]
            else:
                h=x['historical_metrics']; s=h.get('serialized', {}); st=h.get('statistics', {})
                vals=[s.get('native_map_serialized'), s.get('total_with_object_language_bank'), x.get('all_saved_map_files_bytes'), None, None]
                ft=x.get('historical_frame_timing', {}).get('frame_processing_wall_s', {})
                t=[ft.get(k) for k in ('mean','p50','p95')]
            storage.append([x['scene']] + [fmt(v / 2**20, 2) if common.number(v) else 'N/A' for v in vals])
            timing.append([x['scene']] + [fmt(v, 3) for v in t] + [fmt(lookup[(ds,x['scene'],0)]['decode_s'], 3)])
            counts.append([x['scene']] + [fmt(st.get(k), 0) for k in ('occupied_components','free_components','objects','lineage_gmm_components')])
        b.table(['场景','native MiB','对象/查询包 MiB','含依赖/恢复 MiB','RSS MiB','VRAM MiB'], storage)
        b.table(['场景','历史 mean s/f','历史 P50 s/f','历史 P95 s/f','本轮全图读出 s'], timing)
        b.table(['场景','occupied','free','objects','对象 GMM 数'], counts)


def make_report(b, e, groups, rows):
    narrative(b,e)
    selected=[g for g in groups if primary(g)]
    for ds in DATASETS:
        subset=[g for g in selected if g['dataset']==ds]
        b.heading('主表 · ' + TITLES[ds])
        keys=sorted({k for g in subset for k in g['metrics']})
        preferred=common.IND_KEYS if ds in DATASETS[:2] else common.OUT_KEYS
        keys=[k for k in preferred if k in keys]+[k for k in keys if k not in preferred]
        metric_tables(b,[(title(g),{k:mean(v) for k,v in g['metrics'].items()}) for g in subset],keys)
    b.heading('如何解读当前差距')
    b.p('Replica：当前收敛版语义 mIoU/f-IoU 高于 OVI，但实例 mIoU/AP50/AP75 仍低于 OVI。ScanNet：AP25/AP50 略高于 OVI，语义 mIoU/f-IoU 与实例 mIoU 仍低于 OVI；不能只凭某个指标称全面超越。')
    b.p('KITTI-360：当前 native 的 AP25 高于列出的主要基线；语义 f-IoU 较强，但 RayFronts 的语义 mIoU/mAcc、Trident 的实例 AP50/AP75 更高。SemanticKITTI：当前 f-IoU 高于 RayFronts，而 mIoU/mAcc 仍低于 RayFronts。频率加权优势不等于小类均衡识别优势。')
    b.p('这轮主要证明统一读出在完整登记数据范围可执行并大体保留历史精度；不是新的显著精度突破。改进重点仍是细小类别语义覆盖、实例边界/合并与碎片控制以及在线关联开销。必须用逐类/逐场景证据定位，不能仅由椭球几何覆盖良好推导实例或语义必然正确。')
    b.heading('SemanticKITTI · GT-positive 10 序列补充（非 11 序列主表）')
    supplement=e.read(CURRENT/'gt_positive_instance_supplement.json')['groups']
    extra=e.read(SUPPLEMENT/'outdoor_gt_positive_instance_supplement.json')
    supplements=[g for g in supplement if primary(g)]
    for g in extra:
        if primary(g) and g['dataset']=='semantickitti':
            supplements.append(dict(g,metrics={m['metric']:m for m in g['metrics']}))
    keys=[k for k in common.OUT_KEYS if not k.startswith('semantic_') or k.startswith('semantic_instance')]
    metric_tables(b,[(title(g),{k:mean(v) for k,v in g['metrics'].items()}) for g in supplements],keys)
    for name in ['replica_scene_metrics.png','scannet_ovi18_nyu40_scene_metrics.png','kitti360_scene_metrics.png','semantickitti_scene_metrics.png','outdoor_distance_semantics.png']:
        b.image('当前完整评测 · '+name, CURRENT/name, '来源：2026-10-09 完整登记序列读出评测；图中协议与本册对应主表一致。')
    for name in ['instance_and_ellipsoid_views.png','office0_ellipsoid_rows.png','kitti360-0000_ellipsoid_rows.png']:
        b.image('定性示例 · '+name, RELEASE/name, '复用发布时已登记的几何/实例示例，不是本轮每个场景重新渲染。occupied/free 与局部支持层分开；开发支持子椭球不等于默认在线已启用。')
    e.use(RELEASE/'visualization_sources.json')
    for ds in DATASETS:
        b.heading('逐场景全表 · '+TITLES[ds])
        b.p('场景内 seed 均值；完整原始 seed 记录嵌入 PDF。按当前同协议来源显示所有已有方法；缺失项保留 N/A。mP* 是室内 OVI 别名；室外 AP 为 PR-AP。')
        rr=[r for r in rows if r['dataset']==ds and primary(r)]
        for scene in sorted({r['scene'] for r in rr}):
            b.heading(scene,2,new=False)
            grouped=collections.defaultdict(list)
            for r in rr:
                if r['scene']==scene:grouped[(r['method'],r['identity'])].append(r)
            named=[]
            for (method,identity), records in sorted(grouped.items()):
                seeds=[r['seed'] for r in records]
                if len(seeds)!=len(set(seeds)):raise ValueError('Duplicate scene/seed '+str((ds,scene,method,identity)))
                keys=sorted({k for r in records for k in r['metrics']})
                values={k:common.strict_average(r['metrics'].get(k) for r in records) for k in keys}
                named.append((title(dict(method=method,identity=identity)), values))
            keys=common.IND_KEYS if ds in DATASETS[:2] else common.OUT_KEYS
            metric_tables(b,named,keys,label=scene+' / 方法')
    b.heading('距离分段 · 全方法语义与实例指标')
    b.p('固定主距离门 0.5 m、native 词表；不把不同点集的距离带当成独立场景。完整其他半径/词表结果在附件 all_conditions.json。')
    for ds in DATASETS[2:]:
        for band in ['0-10m','10-20m','20-40m','40-80m']:
            gg=[g for g in groups if g['dataset']==ds and g.get('range')==band and g.get('vocabulary')=='native' and g.get('radius_m')==.5]
            if gg:
                b.heading(TITLES[ds]+' / '+band,2,new=False)
                metric_tables(b,[(title(g),{k:mean(v) for k,v in g['metrics'].items()}) for g in gg],['instance_miou','ap25','ap50','semantic_miou','semantic_fmiou','semantic_macc'])
    resource_pages(b,e)
    for ds in DATASETS:
        b.heading('统计全表 · '+TITLES[ds])
        for g in selected:
            if g['dataset']!=ds:continue
            b.heading(title(g),2,new=False)
            table=[]
            for k,v in sorted(g['metrics'].items()):
                s=stat(v) or {};ci=s.get('ci95')
                table.append([common.LABELS.get(k,k),fmt(s.get('mean')),fmt(s.get('scene_std',s.get('std'))),
                              '[{}, {}]'.format(fmt(ci[0]),fmt(ci[1])) if ci else 'N/A'])
            b.table(['指标','Mean','Scene std','95% CI'],table,[185,80,80,154.3])
    b.heading('历史其他协议：不能替代当前主表')
    protocol_history=e.read(LATEST/'scannet_protocol_class_sets_v1/aggregate.json')
    rf=protocol_history['rayfronts12_nyu40']
    more=e.read(SUPPLEMENT/'rf12_aggregate.json')
    b.p('RayFronts-12 是另一个帧/类集合协议。此处列已有历史结果，不把旧室内版本冒充当前收敛版，也不拿过滤结构类的 mIoU 与全类 OVI 指标混排。当前收敛版未在本轮重跑 RF-12。FindAnything、TartanGround 的历史开发成绩没有在本轮四数据集冻结全序列协议下验证，不能填入最新完整主表。')
    for condition,methods in rf.items():
        if not isinstance(methods,dict):continue
        merged=dict(methods);merged.update(more.get(condition,{}))
        named=[(common.NAMES.get(m,m),{k:mean(v) for k,v in rec.get('aggregate',{}).items()}) for m,rec in merged.items() if isinstance(rec,dict)]
        b.heading('RF-12 历史 / '+condition,2,new=False)
        metric_tables(b,named,common.SEM_KEYS)
    b.heading('OVI-18 历史 · 与 RayFronts 的共同类别子集比较')
    b.p('以下是已有 v7、OVI、RayFronts 的 32 对象类/37 含结构类子集结果；不是本册 NYU40 全类主表，不能把这些较高的 mIoU 混入全类排名。论文原数与本地数来自已审计的历史报告，未在本次重新核读论文或重跑模型。')
    for condition, methods in protocol_history['ovi18_nyu40'].items():
        b.heading('OVI-18 / '+condition,2,new=False)
        metric_tables(b,[(common.NAMES.get(m,m),{k:mean(v) for k,v in rec['aggregate'].items()})
                         for m,rec in methods.items()],common.SEM_KEYS)
    b.table(['论文/本地条件','S-mIoU','S-fIoU','OA'],[
        ['RayFronts 论文 / 无结构类','.4129','.4642','.5676'],
        ['RayFronts 本地 RF-12 / 无结构类','.4001','.4522','.5547'],
        ['RayFronts 论文 / 含结构类','.3229','.3904','.4915'],
        ['RayFronts 本地 RF-12 / 含结构类','.3097','.3616','.4660'],
    ])
    b.p('OVI 论文 ScanNet200：实例 mIoU/AP25/AP50/AP75=.412/.374/.240/.098；语义 mIoU/mAcc=.175/.276；语义实例 AP25/AP50/APall=.234/.157/.072。其语义词表与本地 NYU40 不同，不直接作精度差值。')
    e.use(LATEST/'scannet_protocol_class_sets_v1/README.md')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=LATEST/'converged_system_pdf_20261010')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    e=common.Evidence();groups,rows,source_manifest=load_evidence(e)
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    font=Path('/data/fonts/NotoSansSC-variable.ttf')
    import tempfile
    from pypdf import PdfReader,PdfWriter
    with tempfile.TemporaryDirectory(prefix='gmmap-pdf-') as tmp:
        regular=Path(tmp)/'NotoSC.ttf'
        instantiateVariableFont(TTFont(str(font)),{'wght':400},inplace=True).save(str(regular))
        b=Book(e,regular);make_report(b,e,groups,rows)
        b.heading('附件、复现与审计')
        b.p('PDF 附件保留当前全量逐 seed、逐类、距离/阈值、补测基线、资源和失败记录；不依赖网络链接。浏览器不显示附件时请用支持附件的桌面 PDF 阅读器。源报告以 SHA256 校验，数值不因排版而重算。不同种子、协议和缺失性在附件中完整保留。')
        b.p('冻结算法发布 34f6b23；本轮评测报告 78c0e96。GMMap 669a126，OVI 12aa03c。445 项源码/配置/patch 锁定。生成命令：PYTHONPATH=/data/python-deps/report-pdf:src:scripts python scripts/build-converged-results-pdf.py。仅 CPU 排版，不调用网络推理或 GPU。')
        files=[(k,p) for k,p in e.paths.items() if p.suffix in ('.json','.md')]
        b.table(['编号','来源'],[[str(i),k] for i,(k,p) in enumerate(files,1)],[32,467.3])
        draft=Path(tmp)/'body.pdf';b.build(draft)
        reader=PdfReader(str(draft));writer=PdfWriter();writer.clone_document_from_reader(reader)
        sources=[]
        for i,(key,path) in enumerate(files,1):
            raw=path.read_bytes()
            if re.search(rb'gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY-----',raw):
                raise ValueError('Potential credential in attachment: '+key)
            name='evidence_{:03d}_{}.gz'.format(i,re.sub(r'[^A-Za-z0-9_.-]','_',path.name))
            writer.add_attachment(name,gzip.compress(raw,mtime=0))
            sources.append(dict(name=name,path=key,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
        index=dict(schema='converged_pdf_v1',date='2026-10-10',sources=sources,
                   git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(ROOT),text=True).strip(),
                   scope='complete current four-dataset report plus compatible historical baselines; no inference rerun',
                   scene_count=source_manifest['scene_count'],seeds=[0,1,2],online_mapping_rerun=False)
        index['figure_sources']=[dict(path=k,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                 for k,p in e.paths.items() if p.suffix=='.png']
        index['generator_sources']=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                    for p in [Path(__file__).resolve(),ROOT/'scripts/build-indoor-outdoor-results-pdf.py']]
        index['font_sha256']=hashlib.sha256(font.read_bytes()).hexdigest()
        writer.add_attachment('attachment_index.json',json.dumps(index,ensure_ascii=False,indent=2).encode())
        output=args.output_dir/'GMMap_室内外技术路线与完整实验指标_20261010.pdf'
        with output.open('wb') as f:writer.write(f)
        index.update(pdf=output.name,pages=len(reader.pages),pdf_bytes=output.stat().st_size,
                     pdf_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),attachment_count=len(files)+1)
        (args.output_dir/'manifest.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({k:index[k] for k in ('pdf','pages','pdf_bytes','attachment_count')},ensure_ascii=False))


if __name__=='__main__':main()
