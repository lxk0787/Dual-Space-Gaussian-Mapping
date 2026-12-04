#!/usr/bin/env python3
"""Four-part, source-audited experiment books. CPU layout only, no inference.

Primary system cohorts are fixed; never choose each scene/metric's best version.
All numerics retain a table ledger and original JSON provenance. Undefined,
unmeasured, historical and protocol-adapted results remain distinguishable.
"""
import argparse,collections,csv,gzip,hashlib,importlib.util,json,math,re,shutil,subprocess,tempfile
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np

ROOT=Path(__file__).resolve().parents[1];LATEST=ROOT/'reports/latest'
CURRENT=LATEST/'converged_full_evaluation_20261009';NAV=LATEST/'navigation_matched_complete_20261106'
DATASETS=['replica','scannet_ovi18_nyu40','kitti360','semantickitti']
DS_NAMES=['Replica · 8 scenes / Replica51','ScanNet · OVI-18 / NYU40','KITTI-360 · public9 / static15','SemanticKITTI · 00–10 / static19']
LABELS={'instance_miou':'I-mIoU ↑','instance_fmiou':'I-fIoU ↑','instance_ap25':'mP25* ↑','instance_ap50':'mP50* ↑','instance_ap75':'mP75* ↑',
    'ap25':'AP25 ↑','ap50':'AP50 ↑','ap75':'AP75 ↑','apall':'APall ↑','semantic_miou':'S-mIoU ↑','semantic_fmiou':'S-fIoU ↑','semantic_macc':'mAcc ↑',
    'semantic_accuracy':'OA ↑','semantic_oa':'OA ↑','semantic_instance_ap25':'SI-AP25 ↑','semantic_instance_ap50':'SI-AP50 ↑','semantic_instance_ap75':'SI-AP75 ↑',
    'semantic_instance_ap_all':'SI-APall ↑','semantic_instance_apall':'SI-APall ↑','foreground_unlabeled_fraction':'Unknown ↓','fragmentation_error':'Fragment ↓',
    'merge_error':'Merge ↓','unlabeled':'Unknown ↓','fragment':'Fragment ↓','merge':'Merge ↓','pq':'PQ ↑','sq':'SQ ↑','rq':'RQ ↑',
    'instance_weighted_iou':'I-weighted-IoU ↑','points':'GT points','semantic_evaluated_vertices':'GT vertices',
    'successes':'Successes ↑','requests':'Requests','success_rate':'Success rate ↑','arc_length_m_mean':'Length (m) ↓',
    'detour_success_mean':'Detour ratio ↓','goal_error_m_mean':'Endpoint error (m) ↓',
    'safe_prefix_goal_distance_m_mean':'Safe-prefix gap (m) ↓','query_mean_s':'Query mean (s) ↓',
    'query_p50_s':'Query P50 (s) ↓','query_p95_s':'Query P95 (s) ↓','query_max_s':'Query max (s) ↓',
    'first_solution_s_mean':'First solution (s) ↓','shortcut_s_mean':'Shortcut (s) ↓',
    'service_mean_s':'Service mean (s) ↓','amortized_active_service_setup_s':'Setup-inclusive (s/query) ↓',
    'validation_compute_mean_s':'Offline validation (s)','persistence_mean_s':'Persistence (s)',
    'sampled_surface_clearance_min_m_mean':'Min clearance (m) ↑',
    'sampled_surface_clearance_p05_m_mean':'P05 clearance (m) ↑','motion_time_s_mean':'Retimed motion (s) ↓',
    'retimed_jerk_energy_mean':'Retimed jerk energy ↓','total_turn_rad_mean':'Total turn (rad) ↓',
    'curvature_energy_per_m_mean':'Curvature energy /m ↓','measured_worker_peak_rss_bytes':'Worker RSS (bytes)',
    'measured_worker_peak_pss_bytes':'Worker PSS (bytes)','measured_worker_peak_uss_bytes':'Worker USS (bytes)',
    'peak_torch_allocated_bytes':'Torch allocated (bytes)','peak_torch_reserved_bytes':'Torch reserved (bytes)'}
NAMES={'converged':'GMMap (ours)','ovi_tsdf':'OVI-MAP','OVI':'OVI adapted','ovo_slam':'OVO-SLAM [s0]','ovo_adapted':'OVO adapted [s0]',
    'OVO-SLAM':'OVO-SLAM adapted','indoor_online_v25':'v25 parent (same outputs)','indoor_online_v7':'Online-GMM v7',
    'old_causal_gmmap':'Causal GMMap','ovi_label_gmm_oracle':'OVI-label GMM [offline oracle]','outdoor_R_reference':'R parent (historical)',
    'splat_ground':'Official Splat + ground','splat_clearance_corridor':'Ours · free-QP','splat_clearance_conic':'Ours · free-SOCP',
    'rrt_cpu':'RRT-Connect CPU','rrt_cuda':'RRT CPU tree + CUDA contact','v17_gmmap':'GMMap v17 [historical]','v20_gmmap':'GMMap v20 [dev]',
    'rayfronts':'RayFronts','naclip_3d':'NACLIP-3D','trident_3d':'Trident-3D','conceptfusion':'ConceptFusion'}
METRIC_GROUPS=[['instance_miou','instance_fmiou','instance_ap25','instance_ap50','instance_ap75','ap25','ap50','ap75','apall'],
    ['semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy','semantic_oa'],
    ['semantic_instance_ap25','semantic_instance_ap50','semantic_instance_ap75','semantic_instance_ap_all','semantic_instance_apall'],
    ['pq','sq','rq','foreground_unlabeled_fraction','fragmentation_error','merge_error','unlabeled','fragment','merge']]
spec=importlib.util.spec_from_file_location('frozen_converged_pdf',ROOT/'scripts/build-converged-results-pdf.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)


def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def strict_mean(v):
    v=list(v);return float(np.mean(v)) if v and all(finite(x) for x in v) else None
def fmt(v):
    if not finite(v):return 'N/A'
    if 0<abs(v)<.0001:return f'{v:.3e}'
    if abs(v)>=1000 and float(v).is_integer():return str(int(v))
    return f'{v:.4f}'
def stats(v):
    """Never use available-case when a full-cohort result is undefined."""
    if isinstance(v,dict) and 'full_cohort' in v:
        if v['full_cohort'] is None:return dict(mean=None,std=None,ci95=None,reason='full cohort undefined / missing; no available-case fallback')
        v=v['full_cohort']
    if finite(v):return dict(mean=v,std=None,ci95=None,reason='scalar; uncertainty not measured')
    if not isinstance(v,dict):return dict(mean=None,std=None,ci95=None,reason='not reported / not defined')
    if v.get('missing_cells'):return dict(mean=None,std=None,ci95=None,reason='required scene/seed missing')
    mean=next((v[k] for k in ['mean','macro_mean','scene_mean'] if k in v),None)
    std=next((v[k] for k in ['scene_std','std_across_scenes','std','scene_std_ddof1'] if k in v),None)
    ci=v.get('ci95',v.get('scene_bootstrap_95_ci'))
    return dict(mean=mean if finite(mean) else None,std=std if finite(std) else None,ci95=ci,
                reason='' if finite(mean) else 'metric undefined / not reported')


def protocol(g):
    return (g['dataset'],g.get('vocabulary'),g.get('radius_m'),g.get('range'),g.get('cohort','registered'))


def method(g):
    label=NAMES.get(g['method'],g['method']);identity=g.get('identity')
    if identity=='cc26':label+=' + CC26'
    return label


def primary_system(g):
    if not prior.primary(g):return False
    if g['method'] in ['indoor_online_v25','indoor_online_v7','old_causal_gmmap','ovi_label_gmm_oracle','outdoor_R_reference']:return False
    if g['dataset'] in DATASETS[2:] and g['identity']=='cc26' and g['method'] in ['converged','OVI','OVO-SLAM']:return False
    return True


def metric_chunks(keys):
    used=set();chunks=[]
    for group in METRIC_GROUPS:
        current=[k for k in group if k in keys];used.update(current)
        chunks.extend(current[i:i+7] for i in range(0,len(current),7))
    rest=sorted(set(keys)-used);chunks.extend(rest[i:i+6] for i in range(0,len(rest),6));return chunks


NAV_SCENE_MACRO_KEYS={'arc_length_m_mean','detour_success_mean',
    'sampled_surface_clearance_min_m_mean','sampled_surface_clearance_p05_m_mean',
    'arcweighted_surface_clearance_mean_m_mean','motion_time_s_mean',
    'retimed_jerk_energy_mean','normalized_jerk_energy_mean','total_turn_rad_mean',
    'curvature_energy_per_m_mean','ascent_m_mean'}


def nav_value(record,key):
    """Geometry is scene macro; pooled time quantiles and actual peaks stay pooled.

    Raw aggregate arc_length_m_mean is the query-success weighted result. It
    must not be silently described as the mean of scene-success means.
    """
    if key in NAV_SCENE_MACRO_KEYS:
        return record.get('scene_statistics',{}).get(key,{}).get('mean')
    return record.get(key)


class Registry(prior.common.Evidence):
    def __init__(self,out):super().__init__();self.out=out;self.tables=[];self.figures=[]
    def table(self,title,headers,rows,notes='',section=''):
        record=dict(id=f'T{len(self.tables)+1:03d}',section=section,title=title,headers=headers,rows=rows,notes=notes)
        self.tables.append(record);return record
    def figure(self,path,caption):
        path=self.use(path);name=f'F{len(self.figures)+1:03d}_{path.stem}{path.suffix}'
        target=self.out/'figures'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(path,target)
        self.figures.append(dict(path=str(path),copy='figures/'+name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),caption=caption))
        return path


class PaperBook(prior.common.Book):
    """Landscape A4, >=8pt numeric type, repeated booktabs-like headers."""
    def __init__(self,e,font,bold,section):
        super().__init__(e,font)
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.lib.styles import ParagraphStyle
        pdfmetrics.registerFont(TTFont('NotoSCB',str(bold)))
        pdfmetrics.registerFontFamily('NotoSC',normal='NotoSC',bold='NotoSCB',italic='NotoSC',boldItalic='NotoSCB')
        self.section=section;self.width=765.;self.records=[]
        self.styles['CN'].fontSize=10;self.styles['CN'].leading=15
        self.styles['Cell'].fontSize=8.5;self.styles['Cell'].leading=12
        self.styles.add(ParagraphStyle('Numeric',parent=self.styles['Cell'],alignment=2))
        self.styles['Heading1'].fontSize=18;self.styles['Heading1'].leading=24
        self.styles['Heading2'].keepWithNext=True
    def table(self,headers,rows,widths=None,title='',notes='',rank=False,eligible=None):
        from reportlab.platypus import Paragraph,LongTable,TableStyle,Spacer,KeepTogether
        if not rows:return
        if title:self.p(title,'Heading2')
        record=self.evidence.table(title,headers,rows,notes,self.section);self.records.append(record)
        n=len(headers);first=min(220,max(150,self.width*.23))
        widths=([first]+[(self.width-first)/(n-1)]*(n-1)) if widths is None else [self.width*x/sum(widths) for x in widths]
        best={}
        if rank:
            for j in range(1,n):
                values=[r[j] for i,r in enumerate(rows) if finite(r[j]) and (eligible is None or eligible[i])]
                if values:best[j]=(min(values) if '↓' in headers[j] else max(values))
        data=[]
        for i,row in enumerate([headers]+rows):
            cells=[]
            for j,v in enumerate(row):
                text=fmt(v) if finite(v) else str(v) if v is not None else 'N/A'
                text=escape(text).replace('\n','<br/>')
                if i==0 or (j in best and finite(v) and abs(v-best[j])<1e-12 and (eligible is None or eligible[i-1])):text='<b>'+text+'</b>'
                cells.append(Paragraph(text,self.styles['Cell' if j==0 else 'Numeric']))
            data.append(cells)
        t=LongTable(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
        styles=[('LINEABOVE',(0,0),(-1,0),1,self.colors.HexColor('#172D40')),('LINEBELOW',(0,0),(-1,0),.55,self.colors.HexColor('#172D40')),
            ('LINEBELOW',(0,-1),(-1,-1),.8,self.colors.HexColor('#172D40')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
        for i,row in enumerate(rows,1):
            if 'ours' in str(row[0]).lower():styles.append(('BACKGROUND',(0,i),(-1,i),self.colors.HexColor('#edf5fa')))
        t.setStyle(TableStyle(styles));self.story.extend([t,Spacer(1,10)])
        if notes:self.p(notes,'SmallCN')
    def image(self,title,path,caption):
        from reportlab.platypus import Image
        from PIL import Image as PILImage
        path=self.evidence.figure(path,caption);self.heading(title);self.p(caption,'SmallCN')
        with PILImage.open(path) as img:w,h=img.size
        scale=min(self.width/w,410/h);self.story.append(Image(str(path),width=w*scale,height=h*scale))
    def flow(self,items):self.table(['模块','当前已验证实现'],[[a,b] for a,b in items],widths=[180,585])
    def build(self,out):
        from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak
        from reportlab.platypus.tableofcontents import TableOfContents
        from reportlab.lib.pagesizes import A4,landscape
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.enums import TA_LEFT
        class Document(SimpleDocTemplate):
            def afterFlowable(self,f):
                if hasattr(f,'_bookmarkName'):
                    self.canv.bookmarkPage(f._bookmarkName);self.canv.addOutlineEntry(f._plain_title,f._bookmarkName,f._level,False)
                    if f._level==0:self.notify('TOCEntry',(0,f._plain_title,self.page,f._bookmarkName))
        toc=TableOfContents();toc.levelStyles=[ParagraphStyle('toc',fontName='NotoSC',fontSize=9,leading=15)]
        self.story=[toc if s=='__TOC__' else s for s in self.story]
        section=self.section
        def chrome(c,d):
            c.saveState();c.setFont('NotoSC',8);c.setFillColor(self.colors.HexColor('#45566a'))
            c.drawString(38,574,'GMMap | '+section+' | 审计型实验汇编 · 2026-11-06')
            c.drawString(38,20,'N/A ≠ 0；协议分组；原始来源按 SHA256 锁定；非新推理运行')
            c.drawRightString(804,20,str(d.page));c.restoreState()
        doc=Document(str(out),pagesize=landscape(A4),leftMargin=38,rightMargin=38,topMargin=42,bottomMargin=36,
            title='GMMap '+section+' · 完整实验表格',author='GMMap project',pageCompression=1)
        doc.multiBuild(self.story,onFirstPage=chrome,onLaterPages=chrome)
    def cover(self,title,subtitle):
        self.p('GMMap · 开放词汇高斯椭球建图','Title');self.p(title,'Heading1');self.p(subtitle)
        self.p('实例与语义 · 对象级检索 · occupied/free 导航\n完整冻结版本，不逐场景拼接最高分；蓝底标识本方法，粗体仅标该表可比实测最优。')
        self.p('正文采用三线表与同协议对照；完整逐场景、额外指标、均值/标准差/95%CI、缺失与来源清单均保留。历史结果、oracle、不同词表/帧集及 CC26 适配单列，不混作官方原生结果。')
        self.heading('目录');self.story.append('__TOC__')


def scalar_groups(book,groups,title,keys=None):
    if not groups:return
    if len({protocol(g) for g in groups})!=1:raise ValueError('mixed comparison protocols: '+title)
    keys=keys or sorted({k for g in groups for k in g['metrics']})
    for i,chunk in enumerate(metric_chunks(keys),1):
        rows=[[method(g)]+[stats(g['metrics'].get(k))['mean'] for k in chunk] for g in groups]
        book.table(['Method']+[LABELS.get(k,k) for k in chunk],rows,title=title+f' · {i}',rank=True,
            eligible=['oracle' not in g['method'] for g in groups],
            notes='0–1 比例，非百分数。mP*为OVI原评估器AP别名，非confidence-ranked PR-AP。CC26为固定语义连通分量适配，非该方法原生实例输出。')


def scene_tables(book,groups,rows,datasets):
    for ds in datasets:
        chosen=[g for g in groups if g['dataset']==ds];book.heading('逐场景完整指标 · '+DS_NAMES[DATASETS.index(ds)])
        keys=sorted({k for g in chosen for k in g['metrics']});names={(g['method'],g['identity']) for g in chosen}
        rr=[r for r in rows if r['dataset']==ds and prior.primary(r) and (r['method'],r['identity']) in names]
        scenes=sorted({r['scene'] for r in rr})
        for scene in scenes:
            book.heading(scene,2,new=False);named=[]
            for g in chosen:
                r=[x for x in rr if x['scene']==scene and x['method']==g['method'] and x['identity']==g['identity']]
                if len(r)!=len({x['seed'] for x in r}):raise ValueError('Duplicate scene/seed')
                expected=1 if g['method'] in ['ovo_slam','ovo_adapted'] else 3
                values={k:strict_mean(x['metrics'].get(k) for x in r) if len(r)==expected else None for k in keys}
                named.append((method(g),values))
            for chunk in metric_chunks(keys):book.table(['Method']+[LABELS.get(k,k) for k in chunk],[[m]+[v.get(k) for k in chunk] for m,v in named],
                title=scene+' · '+', '.join(LABELS.get(k,k) for k in chunk[:2]))


def uncertainty(book,groups,title):
    book.heading(title)
    for g in groups:
        rows=[]
        for k,v in sorted(g['metrics'].items()):
            s=stats(v);ci=s['ci95'];rows.append([LABELS.get(k,k),s['mean'],s['std'],f'[{fmt(ci[0])}, {fmt(ci[1])}]' if ci else 'N/A',s['reason'] or 'scene bootstrap'])
        book.table(['Metric','Mean','Scene std','95% CI','Availability'],rows,title=g['dataset']+' / '+method(g),widths=[185,90,90,160,240])


def load(e):
    groups,rows,manifest=prior.load_evidence(e)
    for name in ['validation.json','supplement_validation.json']:
        v=e.read(NAV/name)
        for f,h in v['artifacts'].items():
            p=NAV/f
            if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError('navigation artifact changed: '+f)
    for filename in ['manifest.json','config.resolved.json','query_metrics.json','seed_wise.json','map_accounting.json',
                     'campaign_resources.json','paired_scene_deltas.json','common_success_scene_wise.json',
                     'common_success_paired_deltas.json','failures.json','independent_audit.json',
                     'rrt_cpu_cuda_agreement.json','gpu_contact_audit.json','native_cpu_binary_audit.json']:
        e.use(NAV/filename)
    return groups,rows,manifest


def mapping_book(book,e,groups,rows,datasets):
    indoor=datasets==DATASETS[:2];book.cover('01 · 室内建图' if indoor else '02 · 室外建图',
        'Replica8 + ScanNet OVI-18；当前冻结v25/收敛读出，公共TSDF表面。' if indoor else 'KITTI-360 public9 + SemanticKITTI11；静态最终地图、0.5m发布、5-NN/0.5m。')
    book.heading('研究系统与可主张边界')
    book.flow([('3D椭球几何','native GMMap持续积累occupied/free、稳定component ID与融合谱系；free无实例/语言。'),
        ('2D实体观测','室内CropFormer＋原OVI深度几何；室外FastSAM-S＋冻结结构辅助，前端并未统一为一个模型。'),
        ('3D–2D与语言','室内OVI因果identity＋lineage增量对象GMM、view coverage/SigLIP；室外因果tracker＋occupied稀疏责任与混合区域语言。'),
        ('统一查询','A(x,g)R(g,o)连续空间责任；语言持久存于对象/区域，不复制到高斯。高斯核局部可微，不意味着整套门控/top-K/argmax全局可微。')])
    book.p('室内仍保留TSDF identity与公共mesh，不能称TSDF-free或仅改变地图表示的控制变量消融。室外仍含SegFormer/NACLIP辅助语义，不是纯类别无关对象-only系统。完整全量版本与仅两个开发场景的有限支持/v4账本优化分开；本册不把局部结果晋升全量。')
    book.heading('协议与对照条件')
    book.table(['Dataset','Registered cohort / task','Evaluation / uncertainty'],[[DS_NAMES[DATASETS.index(ds)],
        '8 scenes ×3 seeds /200 frames' if ds=='replica' else '18 scenes ×3 seeds /~200 selected frames' if ds==DATASETS[1] else '9 sequences ×3 seeds' if ds=='kitti360' else '11 sequences ×3 seeds;01无静态thing GT',
        'OVI instance mP*;Replica51' if ds=='replica' else 'OVI几何协议、NYU40本地语义；不是ScanNet200榜单' if ds==DATASETS[1] else 'static retrospective final-map; native vocabulary;5-NN≤.5m'] for ds in datasets])
    book.p('统计先场景内平均三seed，再跨场景macro。当前读出统计10000次场景bootstrap；补测基线沿用20000次。OVO室内仅seed0，明确标注。系统比较允许各自前端；纯后端受控消融及oracle单列。未知/缺失值不填零、不跳过困难类。')
    book.p('S-fIoU为GT类频率加权IoU；室外I-fIoU为项目GT规模加权实例指标，不是官方iIoU。室内mP/AP别名与室外PR-AP不跨域平均。SemanticKITTI01保留在11序列语义主表；实例另给GT-positive10补表，不偷偷删01。')
    selected=[g for g in groups if primary_system(g) and g['dataset'] in datasets]
    for ds in datasets:
        book.heading('主表 · '+DS_NAMES[DATASETS.index(ds)])
        scalar_groups(book,[g for g in selected if g['dataset']==ds],DS_NAMES[DATASETS.index(ds)])
    if not indoor:
        book.heading('统一CC26身份读出对照（同语义、不同实例后处理）')
        for ds in datasets:
            gg=[g for g in groups if prior.primary(g) and g['dataset']==ds and g['identity']=='cc26' and g['method']!='outdoor_R_reference']
            scalar_groups(book,gg,ds+' / CC26')
        extra=e.read(CURRENT/'gt_positive_instance_supplement.json')['groups']
        for g in e.read(prior.SUPPLEMENT/'outdoor_gt_positive_instance_supplement.json'):
            extra.append(dict(g,metrics={m['metric']:m for m in g['metrics']}))
        eligible=[dict(g,cohort='GT-positive10') for g in extra if g['dataset']=='semantickitti' and primary_system(g)]
        book.heading('SemanticKITTI · 有静态实例GT的10序列补表')
        book.p('只按所有方法共同的GT存在性排除01。完整11序列不改，01上的误报及未定义项仍保留。')
        scalar_groups(book,eligible,'SemanticKITTI / GT-positive10',keys=sorted({k for g in eligible for k in g['metrics']}))
    else:
        book.heading('历史与表示oracle：不参与部署系统最优排名')
        for ds in datasets:
            gg=[g for g in groups if prior.primary(g) and g['dataset']==ds and g['method'] in ['converged','ovi_tsdf','indoor_online_v7','old_causal_gmmap','ovi_label_gmm_oracle']]
            scalar_groups(book,gg,ds+' / lineage history')
        protocol_tables(book,e)
    for ds in datasets:
        path=e.out/'figures'/(ds+'_paired_quality.png')
        quality_figure(path,ds,selected,rows);book.image('逐场景方法对照 · '+ds,path,'相同协议、场景内seed均值。灰色N/A不等于0；SemanticKITTI01无thing实例GT。固定0–1色标，不按方法分别拉伸。')
    if indoor:
        for n in ['instance_and_ellipsoid_views.png','office0_ellipsoid_rows.png']:
            book.image('实例与椭球示例',prior.RELEASE/n,'来源：冻结发布的真实对象/occupied/free支持。辅助局部支持开发示例不冒充默认全量启用。见来源登记。')
    else:
        for n in ['05_occupied_free_ellipsoids.png','06_strict_qualitative_kitti360-0000.png','06_strict_qualitative_semantickitti-0008.png']:
            book.image('同视域真值、预测与原生椭球',LATEST/'outdoor_field_v1/full_sequences_20260930/figures'/n,
                '固定R阶段冻结几何/语义示例；收敛版复用该几何与语义，不能把旧实例颜色当作当前全部责任输出。occupied/free分开显示。')
        book.heading('距离分段：所有方法，同一主距离门与native词表')
        for ds in datasets:
            for band in ['0-10m','10-20m','20-40m','40-80m']:
                gg=[g for g in groups if g['dataset']==ds and g.get('range')==band and g.get('radius_m')==.5 and g.get('vocabulary')=='native' and primary_method_only(g)]
                if gg:scalar_groups(book,gg,ds+' / '+band,['instance_miou','instance_fmiou','ap25','ap50','semantic_miou','semantic_fmiou','semantic_macc'])
        historical_outdoor(book,e)
    resource_tables(book,e,datasets)
    book.heading('附录 · 完整逐场景与统计表')
    scene_tables(book,selected,rows,datasets)
    uncertainty(book,selected,'完整统计：Mean / Scene std /95% CI')


def primary_method_only(g):
    if g['method'] in ['outdoor_R_reference','indoor_online_v25','indoor_online_v7','old_causal_gmmap','ovi_label_gmm_oracle']:return False
    return not (g.get('identity')=='cc26' and g['method'] in ['converged','OVI','OVO-SLAM'])


def quality_figure(path,ds,groups,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gg=[g for g in groups if g['dataset']==ds];ss=sorted({r['scene'] for r in rows if r['dataset']==ds})
    keys=['instance_miou','instance_ap50' if ds in DATASETS[:2] else 'ap50','semantic_miou','semantic_fmiou']
    fig,axes=plt.subplots(2,2,figsize=(18,max(9,len(ss)*.42)),layout='constrained')
    for ax,key in zip(axes.ravel(),keys):
        matrix=[]
        for scene in ss:
            line=[]
            for g in gg:
                rec=[r for r in rows if r['dataset']==ds and r['scene']==scene and r['method']==g['method'] and r['identity']==g['identity'] and prior.primary(r)]
                expect=1 if g['method'] in ['ovo_slam','ovo_adapted'] else 3
                value=strict_mean(r['metrics'].get(key) for r in rec) if len(rec)==expect else None
                line.append(value if value is not None else np.nan)
            matrix.append(line)
        a=np.array(matrix);cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dadde2')
        im=ax.imshow(a,aspect='auto',vmin=0,vmax=1,cmap=cmap)
        for i in range(len(ss)):
            for j in range(len(gg)):
                v=a[i,j];ax.text(j,i,f'{v:.2f}' if np.isfinite(v) else 'N/A',ha='center',va='center',fontsize=7,c='white' if np.isfinite(v) and v<.55 else 'black')
        ax.set_yticks(range(len(ss)));ax.set_yticklabels(ss,fontsize=7);ax.set_xticks(range(len(gg)));ax.set_xticklabels([method(g) for g in gg],rotation=28,ha='right',fontsize=7)
        ax.set_title(key);fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle(ds+' | same-protocol system comparison, no cross-dataset pooling');fig.savefig(path,dpi=180);plt.close(fig)


def protocol_tables(book,e):
    data=e.read(LATEST/'scannet_protocol_class_sets_v1/aggregate.json');extra=e.read(prior.SUPPLEMENT/'rf12_aggregate.json')
    book.heading('ScanNet · 双协议与类别过滤：单列，不冒充当前全40类主表')
    book.p('RF-12与OVI-18的场景、帧选择、投影和评估器不同；32对象类/37含结构类子集也不等于NYU40全40类。此处自有方案是已实际测量的v7，不伪装成最新收敛版。当前收敛版RF-12缺项明确保留。')
    for proto in ['rayfronts12_nyu40','ovi18_nyu40']:
        for condition,records in data[proto].items():
            rec=dict(records)
            if proto=='rayfronts12_nyu40':rec.update(extra.get(condition,{}))
            values=[[NAMES.get(m,m)]+[stats(v.get('aggregate',{}).get(k))['mean'] for k in ['semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy']] for m,v in rec.items() if isinstance(v,dict)]
            book.table(['Method','S-mIoU','S-fIoU','mAcc','OA'],values,title=proto+' / '+condition,
                notes='本行所在协议内比较有效；不同表的均值不能直接作方法差值。原报告逐场景和CI附在来源附件。')


def resource_tables(book,e,datasets):
    records=e.read(CURRENT/'resources.json');runtime=e.read(prior.SUPPLEMENT/'runtime.json');decode=e.read(CURRENT/'readout_timing.json')
    book.heading('资源账本：真实文件字节与历史计时，不假称本次实时复测')
    book.p('以下为冻结运行记录，不重新运行网络。不同缓存/硬件/计时范围不进行速度排名。总存储计入室内TSDF shadow；可查询包、可恢复状态、完整系统分别列示。MiB=2^20 bytes；RSS进程高水位，VRAM为Torch allocator，未记录的native CUDA不冒充已测。')
    for ds in datasets:
        values=[];counts=[]
        for r in records:
            if r['dataset']!=ds or r['seed']!=0:continue
            if ds in DATASETS[:2]:
                h=r['historical_execution'];s=h.get('serialization',{});st=h.get('map_statistics',{})
                v=[s.get('native_map_serialized'),s.get('compact_map_serialized'),s.get('total_serialized'),s.get('total_system_with_surface_control'),h.get('peak_rss_bytes'),h.get('peak_vram_bytes')]
                timing=[h.get('elapsed_s')/h['completed_frames'] if h.get('completed_frames') else None,h.get('latency_p50_s'),h.get('latency_p95_s')]
                count=[st.get(k) for k in ['occupied_components','free_components','objects','lineage_gmm_components']]+[h.get('vlm_queries')]
            else:
                h=r['historical_metrics'];s=h.get('serialized',{});st=h.get('statistics',{})
                v=[s.get('native_map_serialized'),s.get('total_with_object_language_bank'),r.get('all_saved_map_files_bytes'),None,None,None]
                t=r.get('historical_frame_timing',{}).get('frame_processing_wall_s',{});timing=[t.get(k) for k in ['mean','p50','p95']]
                count=[st.get(k) for k in ['occupied_components','free_components','objects','lineage_gmm_components']]+[st.get('vlm_queries')]
            values.append([r['scene']]+[x/2**20 if finite(x) else None for x in v])
            counts.append([r['scene']]+count+timing)
        book.table(['Scene','native MiB','query pack MiB','restart/all files MiB','incl.shadow MiB','RSS MiB','VRAM MiB'],values,title=ds+' / ours · seed0')
        book.table(['Scene','occupied','free','objects','object GMM','VLM queries','mean s/f','P50 s/f','P95 s/f'],counts,title=ds+' / counts and historical timing')
        serialization=[];memory=[];speeds=[]
        for r in records:
            if r['dataset']!=ds or r['seed']!=0:continue
            h=r.get('historical_execution',r.get('historical_metrics',{}))
            for items,target in [(h.get('serialization',h.get('serialized',{})),serialization),
                                 (h.get('map_memory',h.get('memory',{})),memory)]:
                for k,v in items.items():
                    if finite(v):target.append([r['scene'],k,v,v/2**20])
            if 'historical_execution' in r:
                speeds.append([r['scene'],h.get('completed_frames'),h.get('end_to_end_fps'),
                    h.get('elapsed_s'),'archived mapping execution; caches/frontends per source'])
            else:
                t=r.get('historical_frame_timing',{}).get('frame_processing_wall_s',{});v=t.get('mean')
                speeds.append([r['scene'],t.get('frames'),1/v if finite(v) and v>0 else None,
                    None,'cached frontend frame-processing only; NOT end-to-end'])
        for label,values in [('serialization',serialization),('accounted memory',memory)]:
            book.table(['Scene','Original field / scope','Bytes','MiB'],values,widths=[135,380,125,125],title=ds+' / exact '+label,
                notes='Exact bytes retained. TSDF shadow is already included in total_system_with_surface_control; components must not be double-counted.')
        book.table(['Scene','Frames','Historical FPS','Historical wall (s)','Timing scope'],speeds,widths=[130,80,100,115,340],title=ds+' / FPS with explicit scope')
        rr=[r for r in runtime if r['dataset']==('scannet' if ds==DATASETS[1] else ds) and r.get('seed')==0]
        if rr:
            book.table(['Method / scene','wall s','frames','native bytes','RSS MiB','Torch VRAM MiB'],[[r['method']+' / '+r['scene'],r.get('wall_s'),r.get('frames'),r.get('map_bytes'),r.get('peak_rss_bytes',0)/2**20 if r.get('peak_rss_bytes') is not None else None,r.get('peak_torch_vram_bytes',0)/2**20 if r.get('peak_torch_vram_bytes') is not None else None] for r in rr],title=ds+' / baseline original resource receipts',
                notes='mapping/export/load的原始wall记录；不把其倒数冒充完整前端端到端FPS。具体缓存和范围由runtime.json绑定。')
    book.p('当前CPU整张最终地图decode耗时另见readout_timing.json。未获得同口径比较的基线RSS、VRAM、VLM计数保留N/A，不借用论文异机FPS填空。')


def historical_outdoor(book,e):
    tg=e.read(LATEST/'outdoor_tartanground_v20/aggregate.json');scenes=e.read(LATEST/'outdoor_tartanground_v20/scene_wise.json')
    book.heading('TartanGround · 官方四场景历史语义协议（独立于当前R）')
    book.p('AbandonedCable145帧、ConstructionSite57、Downtown103、FactoryWeather277。RayFronts原协议1m网格/k=5；单seed0。没有持久3D实例GT，实例IoU/AP不是0而是未定义。历史主线v17，v20为开发候选，不以其某个高分替换当前室外统一配置。')
    book.table(['Method','S-mIoU','S-fIoU','OA'],[[NAMES.get(m,m)]+[stats(v[k])['mean'] for k in ['miou','fmiou','accuracy']] for m,v in tg['methods'].items()],title='TartanGround4 / historical local official-code comparison')
    for scene,rec in scenes.items():
        book.table(['Method','S-mIoU','S-fIoU','OA'],[[NAMES.get(m,m)]+[rec[m].get(k) for k in ['miou','fmiou','accuracy']] for m in tg['methods'] if m in rec],title='TartanGround / '+scene)
    hist=e.read(LATEST/'outdoor_u18_region_odds_20260922/scene_wise.json')
    book.heading('FindAnything等历史适配：不能填入最新20序列主表')
    book.p('以下为两条开发轨迹的旧协议/seed0完整记录，不与新静态15/19类及CC26主表混排。FindAnything-StereoSmall使用用户认可的既有权重，不称原论文默认深度前端复现；没有当前20序列统一协议的完整结果。F1不是AP。已被后续输入契约审计否决的v46–48低分不作为有效主比较。')
    for scene in sorted({r['scene'] for r in hist['rows']}):
        rr=[r for r in hist['rows'] if r['scene']==scene]
        book.table(['Method','S-mIoU','S-fIoU','mAcc','OA'],[[r['method']]+[r['metrics'].get(k) for k in ['semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy']] for r in rr],title=scene+' / historical full development trajectory')
        scalar=[]
        for r in rr:
            for k,v in r['metrics'].items():
                if k.startswith('semantic_') or k=='class_iou':continue
                if finite(v):scalar.append([r['method'],k,v])
                elif isinstance(v,dict):scalar.extend([r['method'],k+'.'+s,x] for s,x in v.items() if finite(x))
        book.table(['Method','ORIGINAL metric name','Value'],scalar,title=scene+' / instance fields, no F1-to-AP relabeling',widths=[260,390,115])


def retrieval_book(book,e):
    folder=LATEST/'retrieval_navigation_audit_20261013';e.read(folder/'manifest.json')
    book.cover('03 · 定性开放词汇检索','4张冻结地图 ×4类查询；保留全部16例与2张室外未过滤失败诊断。没有检索准确率GT，不虚构Recall@K。')
    book.heading('任务、编码空间与证据边界')
    book.flow([('对象语言索引','归一化查询与对象特征，cosine排序；稳定对象ID处理并列。室内兼容SigLIP，室外兼容NACLIP/CLIP。'),
        ('空间支持显示','室内来自v25显式实例的增量对象GMM，与完整主表来源一致；室外旧快照仅含dominant occupied父支持，非完整独占对象表面。'),
        ('可视化','显示top1/2/3、真实RGB投影与occupied/free上下文。2σ仅作显示约定，非3D95%概率；不是像素mask，也未做遮挡裁剪。')])
    book.p('类别、同义词、属性、功能四类；属性/功能只有探索性相似度，不是已验证的可供性推理。空间关系、否定和不存在目标拒识尚未测量。室外grounded候选过滤改变了排名，未过滤例同样保留。cosine跨编码器/场景不可比较为同一置信概率。')
    all_queries=[]
    for scene in ['office0','room0','kitti360-0000','semantickitti-0008']:
        d=e.read(folder/scene/'retrieval.json');rows=[]
        for q in d['queries']:
            ranks=q['ranking'];rows.append([q['type'],q['query'],' / '.join(str(x['object_id']) for x in ranks),
                ' / '.join(fmt(x['cosine']) for x in ranks),q['target_component_count'],str(q.get('rgb_frame',''))])
            all_queries.append(dict(scene=scene,**q,encoder=d['encoder'],geometry=d['geometry'],language=d['language'],accuracy_measured=False))
        book.table(['Type','Query','Top3 IDs','Raw cosine','Components','RGB frame'],rows,title=scene+' / ALL queries',widths=[95,195,95,190,90,100])
        for q in d['queries']:
            book.image(scene+' · '+q['type']+' · '+q['query'],folder/scene/q['figure'],
                '所有预设查询逐个展示，不按GT挑图。'+('室内显式对象增量GMM支持。' if scene in ['office0','room0'] else '室外仅已有dominant父支持；grounded候选子集，不冒充完整责任表。'))
        fail=folder/scene/'unfiltered_diagnostic.png'
        if fail.exists():book.image(scene+' · 原始未过滤检索诊断',fail,'与grounded过滤图并列保留。原始语义top对象可能缺少dominant父支持；不能据此断言完整稀疏责任几何不存在。')
    save(e.out/'retrieval_queries.json',all_queries)
    book.heading('未完成量化项：不是用相似度替代准确率')
    book.table(['Measure / baseline','Status','Reason'],[
        ['Recall@1/5、mAP、grounding accuracy','未测量','没有该16查询的独立人工/GT相关性标注。'],
        ['OVI / ConceptGraphs / RayFronts 检索数值比较','未测量','未完成共同查询/对象GT下的检索benchmark。'],
        ['关系/否定/拒识','未测量','未实现同一可复现任务定义与监督。'],
        ['对象与原生椭球展示','16/16＋2诊断','只证明接口与实际空间支持可视化，不证明语言推理成功率。']])


NAV_KEYS=[['success_rate','arc_length_m_mean','detour_success_mean','goal_error_m_mean','safe_prefix_goal_distance_m_mean'],
    ['query_mean_s','query_p50_s','query_p95_s','query_max_s','first_solution_s_mean','shortcut_s_mean'],
    ['service_mean_s','amortized_active_service_setup_s','validation_compute_mean_s','persistence_mean_s'],
    ['sampled_surface_clearance_min_m_mean','sampled_surface_clearance_p05_m_mean','motion_time_s_mean','retimed_jerk_energy_mean','total_turn_rad_mean','curvature_energy_per_m_mean'],
    ['measured_worker_peak_rss_bytes','measured_worker_peak_pss_bytes','measured_worker_peak_uss_bytes','peak_torch_allocated_bytes','peak_torch_reserved_bytes']]


def navigation_book(book,e):
    agg=e.read(NAV/'aggregate.json');scenes=e.read(NAV/'scene_wise.json');audit=e.read(NAV/'acceptance_audit.json')
    book.cover('04 · 统一GMMap导航规划','30完整程序化实体场景、10任务/场景、3seeds、5方法；4500次新查询。球r=.23m、occupied2σ、free3σ，固定地面/楼梯域。')
    book.heading('算法与公平比较条件')
    book.flow([('共同地图','完整实体资产→深度观测→native GMMap occupied/free。固定同一地图、起终点、机器人和独立GT验收，不把显示抽样当实际稀疏地图。'),
        ('Splat基线','官方固定提交e996e229：GSplatVoxel/Dijkstra→碰撞集合→支撑面走廊→Bezier优化，加共同地面/精确端点适配。'),
        ('free增强','保留occupied硬约束；native free局部凸域复用＋可微Mahalanobis积分＋净空hinge QP；SOCP在支持段另加free椭球控制点约束。'),
        ('RRT控制','直接在同一椭球上连续验碰，不转体素；CPU树/最近邻/shortcut。不限时、无迭代上限；GPU版本仅CUDA窄相，不是全GPU RRT或OMPL。')])
    book.p('每场景同CPU核/GPU、独立常驻worker、同任务预热与循环次序。RSS为kernel高水位，独立监测器避开计时核。1549条受smaps自干扰pilot排除且保存。主表全部重新规划；地图/atlas缓存和物理评分的等价缓存复用。不是建图实时FPS，也不是实机/步态/动力学闭环评估。')
    for group in ['all','easy','medium','hard']:
        book.heading('主表 · '+group+' / '+('900' if group=='all' else '300')+' requests per method')
        rr=[r for r in agg if r['group']==group]
        for keys in NAV_KEYS:
            book.table(['Method']+[LABELS.get(k,k) for k in keys],[[NAMES.get(r['method'],r['method'])]+[nav_value(r,k) for k in keys] for r in rr],title=group+' / quantitative metrics',
                notes='seconds / metres / bytes按字段后缀；弧长为成功集合场景宏平均。折线平方曲率未定义，不填0；RRT的有限jerk来自同路径C2拐点停车retiming，非动力学实测。')
    book.heading('验证器与物理接触审计')
    book.table(['Method','Original /900','Original rejected','Refinement recovered','Certified /900','Positive contact','Unresolved'],[[NAMES.get(r['method'],r['method'])]+[r[k] for k in ['original_acceptances','original_rejections','additionally_certified_by_subdivision','certified_after_refinement','positive_contact_rejections','unresolved_rejections']] for r in audit['summary']])
    book.p('原主表不覆盖。一个RRT任务是原验证器细分深度不足；其余22例找到了真实线段点接触见证，穿入.250–13.356mm。900对CPU/CUDA路径逐点一致，不是独立两份证据。所有失败与原始source manifest保留。')
    book.p('共同成功样本：SOCP比Splat最小净空约+21.64mm、弧长约+.94m。query差值CI不跨0，但成功率差值CI含0，不宣称统计显著成功提升。所有30场景曾参与开发，不是未见测试。Splat系含setup allocated VRAM峰值均2.131GB；不能把较低query-only显存说成总峰值下降。')
    book.p('联合规划wall15431.093s；同时RSS/PSS/USS峰值10.261/8.034/7.654GB。单worker峰值与联合峰值分列；RSS共享页会重复计数，PSS/USS补充。离线GT验收79.036s与排版155.471s另计。')
    book.heading('指标定义与计时/资源边界')
    book.table(['Metric family','Meaning / denominator / limitations'],[
        ['Success / requests','求解器返回、端点、完整原mesh连续安全验收及地面/楼梯域同时通过；保留每个失败。'],
        ['Length / detour','真实Bezier弧长或折线长度，成功样本先场景均值再宏平均；detour为长度/起终点直线距离，不同成功集合需另看paired表。'],
        ['Endpoint / safe prefix gap','末点误差与离线首次未认证前缀至目标余距不同；返回终点准确不能证明路径安全，也不是实机最终到达距离。'],
        ['Query / P50 / P95 / max','预热后同步规划时间，排除建图、冷启动、保存、IPC与GT验收；RRT含搜索与shortcut。P50/P95不取场景分位数的平均。'],
        ['Service / setup-inclusive','请求至结果含保存/IPC；active service+冷启动/预热按请求摊销，非整机从零建图耗时。'],
        ['First solution / shortcut','RRT首次找到树路径及之后几何简化的独立计时；CUDA仅窄相，不包含GPU树更新。'],
        ['Clearance','原mesh采样表面的距离减机器人半径；min/P05为诊断，不替代连续安全证书。'],
        ['Motion time / jerk','共同速度/加速度上界下的离线retiming。折线拐点停车使C2时间轨迹有有限jerk，不是实机动力学验证。'],
        ['RSS / PSS / USS','RSS计共享页，PSS按共享数分摊，USS为独占页；worker峰值和同一时刻联合批次峰值不等同。'],
        ['VRAM','PyTorch含setup的allocated/reserved高水位，不是整卡占用。query峰值不可冒充含初始化总峰值。'],
        ['Matrix / solver / free support','矩阵bytes/nnz、变量/约束/迭代、free覆盖段比例和残差按原字段保留；无该阶段的指标为N/A。']])
    for name in ['summary.png','success_time_curves.png','scene_success_latency.png','campaign_memory.png']:
        book.image('导航完整结果 · '+name,NAV/name,'来源：2026-11-06新鲜4500条匹配评测。相同地图/机器人/任务；保留失败，RSS为真实同时存活进程求和，不是历史峰值相加。')
    book.heading('附录 · 全30场景逐方法完整指标')
    scalar_keys=[k for k,v in scenes[0].items() if finite(v)]+[k for r in scenes for k,v in r.items() if finite(v) and k not in scenes[0]]
    scalar_keys=sorted(set(scalar_keys))
    # Every numeric scene field, including diagnostics/solver counts, is retained.
    for scene in sorted({r['scene'] for r in scenes}):
        rr=[r for r in scenes if r['scene']==scene];book.heading(scene,2,new=False)
        for i in range(0,len(scalar_keys),7):
            keys=scalar_keys[i:i+7];book.table(['Method']+keys,[[NAMES.get(r['method'],r['method'])]+[r.get(k) for k in keys] for r in rr],title=scene+' / supplementary scalars')
    book.heading('附录 · 所有分组指标的统计不确定性')
    for r in agg:
        ss=r['scene_statistics'];tab=[]
        for k,s in sorted(ss.items()):
            ci=s.get('ci95');tab.append([k,s.get('mean'),s.get('std'),f'[{fmt(ci[0])}, {fmt(ci[1])}]' if ci else 'N/A',s.get('n')])
        book.table(['Metric','Mean','Scene std','95% CI','n scenes'],tab,title=r['group']+' / '+NAMES.get(r['method'],r['method']))
    for scene in sorted({r['scene'] for r in scenes}):
        for suffix in ['-3d.jpg','-paths.jpg']+(['-floors.jpg'] if 'two_storey' in scene else []):
            book.image(scene+' · '+suffix,NAV/'visual_gallery'/(scene+suffix),'原完整实体、occupied/free与全部方法路径。固定task0/seed0或所有seed0任务，非成功挑选。CPU/GPU RRT路径重合；显示抽样椭球不等于计算只用这些组件。')


def coverage_book(book,e,groups):
    book.cover('00 · 实验总览与论文主表导航','建图46场景/序列×3seeds完整读出；检索16例定性；导航4500次新匹配查询。2026-11-06汇编，不重跑前端/网络。')
    book.heading('阅读路径与证据等级')
    book.table(['Volume','Contents','Evidence status'],[
        ['01 室内','Replica8/ScanNet18、OVI/OVO与3种语义地图CC26、oracle/history、RF12双协议、全部场景/CI/资源','当前冻结完整读出；计时多为历史；TSDF成本不能隐藏'],
        ['02 室外','KITTI9/SemanticKITTI11、OVI/RayFronts/NACLIP/Trident/ConceptFusion/OVO、GT-positive10、远近距离、Tartan/FindAnything补表','主表同协议；历史开发与全量分开'],
        ['03 定性检索','所有类别/同义词/属性/功能查询、top3及实际椭球/RGB、未过滤失败','无独立retrieval GT；不虚构准确率'],
        ['04 导航','Splat、free-QP/free-SOCP、CPU/GPU RRT、全部30景/3难度/资源/拒绝审计','最新4500新规划；原指标及细分修正同时保留']])
    book.p('本册选覆盖最完整的统一冻结版本，不对每场景或指标拼赢家。只有两个开发场景的有限支持/紧凑账本收益不添加到默认全量结果。原始预测及大地图在/runs，源表、图像和生成器均以SHA256登记。')
    coverage=[['GMMap ours','8×3','18×3 NYU40','v7历史12×3','9×3','11×3','v17历史4×s0'],
        ['OVI','8×3','18×3 NYU40','12×3适配','9×3适配','11×3适配','仅Downtown局部'],
        ['OVO-SLAM','8×s0','18×s0适配','未测','9×3适配','11×3适配','未测'],
        ['RayFronts','未测','仅32/37类子协议','12×3','9×3','11×3','4×s0'],
        ['NACLIP / Trident / ConceptFusion','8×3 +CC26','18×3 +CC26','12×3语义','9×3 +CC26','11×3 +CC26','4×s0'],
        ['FindAnything','未测','未测','未测','仅0000旧协议','仅08旧协议','仅Downtown旧协议']]
    book.table(['Method','Replica8','OVI18','RF12','KITTI9','SemanticKITTI11','Tartan4'],coverage,title='覆盖矩阵：未测不是0，适配不是原论文复现')
    for ds in DATASETS:
        book.heading('核心结果 · '+DS_NAMES[DATASETS.index(ds)])
        gg=[g for g in groups if primary_system(g) and g['dataset']==ds]
        indoor=ds in DATASETS[:2];keys=['instance_miou','instance_ap25' if indoor else 'ap25','instance_ap50' if indoor else 'ap50','semantic_miou','semantic_fmiou','semantic_macc','semantic_instance_ap50']
        scalar_groups(book,gg,ds,keys)
    book.heading('核心结果 · 导航：同地图、同任务、同设备计时')
    agg=e.read(NAV/'aggregate.json');rr=[r for r in agg if r['group']=='all']
    book.table(['Method','Success /900','Length m','Query mean s','P95 s','Worker RSS GB','VRAM GB'],
        [[NAMES.get(r['method'],r['method']),str(r['successes'])+'/900',nav_value(r,'arc_length_m_mean'),r['query_mean_s'],r['query_p95_s'],
          r['measured_worker_peak_rss_bytes']/1e9,r['peak_torch_allocated_bytes']/1e9] for r in rr],title='4500 fresh queries / five methods',
        notes='所有30场景为冻结开发场景，非未见测试；r=.23m球、静态图。SOCP是统一候选，不是按场景混选。CPU/GPU RRT为CPU树、后者仅CUDA碰撞。')
    book.p('free方法同时降低query耗时、提高部分困难任务成功数与净空，但弧长更长、retiming更慢；不能宣称全面支配。成功率配对CI含0；没有实机闭环、步态或未见场景验证。细分验收另恢复1个RRT任务，原877/900与补充878/900均保留。')
    book.image('导航 · 成功率、长度与计算成本',NAV/'summary.png','当前匹配评测，不借用历史耗时；其余三档难度、全部30景和900对CPU/GPU一致性见导航分卷。')
    book.image('三维几何与地面规划示例',NAV/'visual_gallery/hard_09_two_storey_switchback-3d.jpg',
        '完整程序化实体场景渲染，不是实拍RGB；同一occupied/free表征上的Splat、free-QP/SOCP和RRT。全部场景与失败见导航分卷。')
    for scene in ['office0','kitti360-0000']:
        folder=LATEST/'retrieval_navigation_audit_20261013'/scene;rec=e.read(folder/'retrieval.json');q=rec['queries'][0]
        book.image('定性检索 · '+scene,folder/q['figure'],'真实输入RGB、对象空间支持和occupied/free上下文。这里只展示接口；无独立检索GT，不计算准确率。完整16例与2诊断见检索分卷。')
    book.heading('指标和不可混用项')
    book.table(['Metric / condition','Definition / restriction'],[
        ['I-mIoU / I-fIoU','类别无关实例重叠；I-fIoU是GT规模加权，不是官方iIoU。'],
        ['mP25/50/75*','OVI发布代码均值precision别名；保留原值，不伪称confidence-ranked PR-AP。'],
        ['S-mIoU / S-fIoU / mAcc / OA','类均衡IoU / GT类频率加权IoU /类均衡召回 /全点正确率。'],
        ['SI-AP / PQ SQ RQ','语义实例联合成绩；无原生实例的语义图只列显式CC26派生输出。'],
        ['ScanNet','本地NYU40全类、RF32/37类及论文ScanNet200不同，分别成表。'],
        ['Protocol class sets','有/无结构类同时列示，但不能拿过滤版与全类别混排。'],
        ['Statistics','scene seed mean→scene macro；std与10000/20000次scene-bootstrapCI保留来源。'],
        ['Failure / undefined','无GT实例、缺scene/seed、置信度不可用分别登记，N/A不可回退available-case。'],
        ['Qualitative retrieval','cosine不是存在概率；没有GT就没有accuracy/Recall@K。'],
        ['Navigation','球r=.23m、静态已知图；路径验收不等于实机执行，GPU RRT仅窄相。']])


def publish(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    if (out/'validation.json').exists():raise ValueError('Use a NEW output directory; preserve validated publications')
    e=Registry(out);groups,rows,source_manifest=load(e)
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    fonts=out.parent/'paper-fonts';fonts.mkdir(exist_ok=True);paths=[]
    for weight in [400,700]:
        path=fonts/f'NotoSC-{weight}.ttf'
        if not path.exists():instantiateVariableFont(TTFont('/data/fonts/NotoSansSC-variable.ttf'),{'wght':weight},inplace=True).save(str(path))
        paths.append(path)
    volumes=[]
    jobs=[('00_overview.pdf','实验总览',lambda b:coverage_book(b,e,groups)),
        ('01_indoor.pdf','室内建图',lambda b:mapping_book(b,e,groups,rows,DATASETS[:2])),
        ('02_outdoor.pdf','室外建图',lambda b:mapping_book(b,e,groups,rows,DATASETS[2:])),
        ('03_retrieval.pdf','定性检索',lambda b:retrieval_book(b,e)),
        ('04_navigation.pdf','导航规划',lambda b:navigation_book(b,e))]
    for filename,title,fn in jobs:
        b=PaperBook(e,*paths,title);fn(b);b.build(out/filename);volumes.append(out/filename);print('Built',filename,'tables',len(b.records),flush=True)
    save(out/'tables.json',e.tables)
    save(out/'mapping_groups.json',groups);save(out/'mapping_scene_seed.json',rows)
    save(out/'coverage.json',dict(mapping_scenes=46,mapping_scene_seeds=138,navigation_queries=4500,navigation_scenes=30,retrieval_examples=16,
        selected_config='frozen converged, not per-scene maxima',inference_rerun=False,scoring_rerun=False,
        primary_scene_names={ds:sorted({r['scene'] for r in rows if r['dataset']==ds and prior.primary(r)}) for ds in DATASETS}))
    with (out/'mapping_aggregate.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['dataset','method','identity','vocabulary','radius_m','range','metric','mean','std','ci_low','ci_high','availability'])
        for g in groups:
            for k,v in g['metrics'].items():
                s=stats(v);ci=s['ci95'] or [None,None];w.writerow([g.get(x) for x in ['dataset','method','identity','vocabulary','radius_m','range']]+[k,s['mean'],s['std'],*ci,s['reason']])
    # Each number table is also reusable in LaTeX; escape all source labels.
    def tex(s):
        s=str(s);return ''.join({'\\':'\\textbackslash{}','_':'\\_','%':'\\%','&':'\\&','#':'\\#','{':'\\{','}':'\\}'}.get(c,c) for c in s)
    latex=[]
    for t in e.tables:
        latex+=['% '+t['id']+' '+t['title'],'\\begin{table*}[t]','\\centering\\small','\\begin{tabular}{'+'l'+'r'*(len(t['headers'])-1)+'}','\\toprule',
            ' & '.join(tex(h) for h in t['headers'])+' \\\\','\\midrule']
        latex+=[' & '.join(tex(fmt(v) if finite(v) else v if v is not None else 'N/A') for v in row)+' \\\\' for row in t['rows']]
        latex+=['\\bottomrule','\\end{tabular}','\\caption{'+tex(t['title'])+'}','\\end{table*}','']
    (out/'tables_booktabs.tex').write_text('\n'.join(latex))
    from pypdf import PdfReader,PdfWriter
    writer=PdfWriter();page=0;volume_meta=[]
    for file in volumes:
        r=PdfReader(str(file));writer.append(r,outline_item=file.stem);volume_meta.append(dict(file=file.name,pages=len(r.pages),start_page=page+1));page+=len(r.pages)
    sources=[dict(path=k,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for k,p in e.paths.items()]
    save(out/'sources.json',dict(inputs=sources,figures=e.figures,source_manifest_reference=source_manifest['schema']))
    writer.add_metadata({'/Title':'GMMap complete indoor/outdoor retrieval/navigation experiments','/Author':'GMMap project','/Subject':'Same-protocol audited tables, complete scenes, uncertainty and qualitative evidence'})
    for filename in ['tables.json','mapping_aggregate.csv','mapping_groups.json','mapping_scene_seed.json','coverage.json','retrieval_queries.json','sources.json']:
        writer.add_attachment(filename+'.gz',gzip.compress((out/filename).read_bytes(),mtime=0))
    # Self-contained numeric evidence, including all seeds, classes, sensitivities,
    # source manifests and all 4500 navigation queries. No maps/weights/data.
    attachment_index=[]
    for i,(name,path) in enumerate(e.paths.items()):
        if path.suffix!='.json':continue
        content=path.read_bytes()
        if re.search(rb'gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY',content):
            raise ValueError('Refusing credential-shaped evidence attachment: '+name)
        filename=f'evidence_{i:03d}_{path.name}.gz';writer.add_attachment(filename,gzip.compress(content,mtime=0))
        attachment_index.append(dict(attachment=filename,source=name,sha256=hashlib.sha256(content).hexdigest()))
    save(out/'pdf_attachments.json',attachment_index)
    writer.add_attachment('pdf_attachments.json',(out/'pdf_attachments.json').read_bytes())
    with (out/'GMMap_完整实验表格与可视化_20261106.pdf').open('wb') as f:writer.write(f)
    save(out/'manifest.json',dict(schema='paper_experiment_compendium_v1',date='2026-11-06',integration=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        volumes=volume_meta,total_pages=page,table_count=len(e.tables),figure_count=len(e.figures),source_count=len(sources),inference_rerun=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),font_sha256=hashlib.sha256(Path('/data/fonts/NotoSansSC-variable.ttf').read_bytes()).hexdigest()))
    lines=['# GMMap完整实验表格与可视化 · 2026-11-06','','论文风格三线表、横版A4、目录书签；4领域分卷与一册完整总PDF。只排版已验证证据，不运行网络、不重建图、不改参数。','',
        '[完整总册](GMMap_完整实验表格与可视化_20261106.pdf) · [总览](00_overview.pdf) · [室内](01_indoor.pdf) · [室外](02_outdoor.pdf) · [定性检索](03_retrieval.pdf) · [导航](04_navigation.pdf)','',
        f'{page}页，{len(e.tables)}张数值表，{len(e.figures)}幅高分辨率图。表格可复用：mapping_aggregate.csv、tables.json、tables_booktabs.tex。',
        '','主线为完整验证的冻结收敛版，非逐场景拼最高分。室内仍有OVI/TSDF identity；ScanNet为NYU40本地评测；室外5-NN/.5m静态最终地图。CC26与native身份明确；SemanticKITTI01无实例GT，保留11序列主表并另列10序列实例表。',
        '','RF12和结构类过滤、TartanGround、FindAnything历史适配单列，不冒充新全量主表。定性检索无准确率真值；保留全部16例与未过滤诊断。导航采用4500条新匹配计时，CPU/GPU900对路径一致，877/900原验收和878/900细分认证同时列明。',
        '','不同协议不混排；N/A不填零。资源历史计时不冒充本轮端到端FPS。主表所有数值都有来源文件SHA，完整原始预测/地图仍在/runs。',
        '','生成命令：`CUDA_VISIBLE_DEVICES= PYTHONPATH=/data/python-deps/report-pdf:src:scripts python scripts/build-paper-experiments.py --output /runs/NEW`。',
        '','全部输入/图像来源见sources.json；PDF附带压缩数值附件（含逐seed、类别、距离/词表/门限敏感性与4500次导航原记录），对照索引pdf_attachments.json。验证清单见validation.json。',
        '','总览适合汇报与论文主表选取；各分卷后半为完整审计附录，不建议将全部附录直接作为投稿正文。LaTeX源表需booktabs与支持中文/Unicode的引擎。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    # Content validation is separate from rendering and never modifies source reports.
    missing=[(t['id'],i) for t in e.tables for i,r in enumerate(t['rows']) if len(r)!=len(t['headers'])]
    assert not missing
    assert len({x['id'] for x in e.tables})==len(e.tables)
    assert source_manifest['scene_count']==46
    outputs={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='validation.json'}
    save(out/'validation.json',dict(valid=True,rows_validated=sum(len(t['rows']) for t in e.tables),tables=len(e.tables),figures=len(e.figures),pages=page,
        source_hashes_checked=len(sources),mapping_scene_count=46,navigation_queries=4500,retrieval_accuracy_not_fabricated=True,outputs=outputs))
    print(json.dumps(dict(output=str(out),pages=page,tables=len(e.tables),figures=len(e.figures)),ensure_ascii=False))


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);publish(parser.parse_args())
