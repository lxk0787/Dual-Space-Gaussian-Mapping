#!/usr/bin/env python3
"""Build a compact technical-and-metrics PDF for the navigation workstream."""
import argparse, json, os, subprocess, hashlib
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Image, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def fmt(x):
    if x is None: return 'N/A'
    if isinstance(x,float): return f'{x:.3f}'
    return str(x)


def table(headers, rows, widths=None):
    data=[[Paragraph(str(x),styles['Cell']) for x in headers]]
    data += [[Paragraph(str(x),styles['Cell']) for x in row] for row in rows]
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#2f4858')),('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('GRID',(0,0),(-1,-1),.3,colors.HexColor('#b6c2c9')),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f1f5f7')]),
        ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
    ]))
    return t


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--ompl-catalog',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    # ReportLab 4 passes usedforsecurity to hashlib.md5, while this container's
    # Python/OpenSSL build does not accept it.
    try:
        hashlib.md5(usedforsecurity=False)
    except TypeError:
        from reportlab.pdfbase import pdfdoc, cidfonts
        from reportlab.lib import utils
        legacy_md5=lambda *args, **kwargs: hashlib.md5(*args)
        pdfdoc.md5=cidfonts.md5=utils.md5=legacy_md5
    font=Path('/data/fonts/NotoSansSC-variable.ttf'); regular=a.out.parent/'NotoSansSC-Regular.ttf'; regular.parent.mkdir(parents=True,exist_ok=True)
    if not regular.exists():
        from fontTools.ttLib import TTFont as FTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        f=FTFont(str(font)); instantiateVariableFont(f,{'wght':400},inplace=True).save(str(regular))
    pdfmetrics.registerFont(TTFont('NotoSC',str(regular)))
    global styles
    s=getSampleStyleSheet(); styles={
        'Title':ParagraphStyle('T',parent=s['Title'],fontName='NotoSC',fontSize=24,leading=30,alignment=TA_CENTER,textColor=colors.HexColor('#173042')),
        'H1':ParagraphStyle('H1',parent=s['Heading1'],fontName='NotoSC',fontSize=16,leading=21,textColor=colors.HexColor('#173042'),spaceBefore=12,spaceAfter=8),
        'H2':ParagraphStyle('H2',parent=s['Heading2'],fontName='NotoSC',fontSize=11,leading=15,textColor=colors.HexColor('#2f4858'),spaceBefore=8,spaceAfter=5),
        'Body':ParagraphStyle('B',parent=s['BodyText'],fontName='NotoSC',fontSize=9,leading=14,wordWrap='CJK',spaceAfter=6),
        'Cell':ParagraphStyle('C',parent=s['BodyText'],fontName='NotoSC',fontSize=7.1,leading=9,wordWrap='CJK'),
        'Small':ParagraphStyle('S',parent=s['BodyText'],fontName='NotoSC',fontSize=7.5,leading=11,wordWrap='CJK'),
    }
    out=a.out;out.parent.mkdir(parents=True,exist_ok=True)
    rep=json.loads((a.report/'representation_summary.json').read_text()); planners=json.loads((a.report/'planner_summary.json').read_text())
    catalog=json.loads(a.ompl_catalog.read_text()); story=[]
    def h(t,l=1):story.append(Paragraph(t,styles['H1' if l==1 else 'H2']))
    def b(t):story.append(Paragraph(t,styles['Body']))
    story += [Paragraph('GMMap 导航：技术方案、回退审计与场景基准',styles['Title']),Spacer(1,.4*cm),
              Paragraph('统一椭球表征 × occupied/free 双空间 × 可验证路径｜2026-10-20',styles['Body'])]
    b('本册把当前导航工作拆为两个互不混淆的实验轴：① 同一 A* 规划器读取点云与 GMMap，比较表征；② 同一 GMMap/任务上运行 Splat-Nav/FOCI 等规划器，比较规划算法。所有旧中心点成功率均不作为安全结论。')
    h('1. native-free 为什么大量回退')
    b('当前 native-free 仅替换 Splat-Nav 的 A* 初始路径回调，不修改官方占据网格、碰撞集合、走廊生成或 Bézier 优化。GMMap free Gaussian 被展开为均值和主轴偏移候选；候选必须落在官方可导航栅格中，候选边必须通过闭体素 slab 检查，并且起点、终点也必须能接入图。任一条件失败立即调用官方 A*。')
    b('主要触发原因：场景尺度差异导致固定 0.15 边长过短；自由椭球是观测支持而非连通自由空间，候选图会断开；端点投影到 occupied voxel；即使 free 图找到路线，后续官方优化仍可能失败。新版代码记录 fallback_reasons、candidate_count、edge_count，并令边长至少为 3 倍最大 voxel 尺寸。')
    rows=[]
    for f in sorted((a.report/'planner_summary.json').parent.glob('planner_summary.json')): pass
    # Existing summary rows have per-run counts. Keep the exact measured table.
    for x in planners:
        rows.append([x['run'],x['method'],x['n'],x['planner_success'],x['valid_success'],fmt(x['valid_success_rate']),x['failures']])
    story.append(table(['run','method','tasks','planner success','independent valid','rate','failure reasons'],rows,[4.1*cm,3.0*cm,1.2*cm,2.0*cm,2.0*cm,1.4*cm,6.2*cm]))
    b('固定 0.15 边长版 Stonehenge 三个 seed 的 native-free hits/fallbacks 分别为 1/9、0/10、1/9；自适应边长版（max(0.15, 3×最大 voxel 尺寸)）仍为 1/9、0/10、1/9。新版逐任务原因是 endpoint_occupied：4、7、4 次，以及 free_graph_disconnected：5、3、5 次。Replica office0/office2 仍为 0/6。Stonehenge native-free 相比原版独立有效任务从 19/30 增至 20/30，不能称为显著提升；其主要作用仍是候选初始化实验。')
    h('2. 当前技术路线')
    story.append(Image(str(a.report/'replica_office0_validated_3d.png'),width=15*cm,height=10.8*cm))
    b('输入 RGB-D/深度和位姿后，GMMap 在线积分 occupied/free 各向异性 Gaussian。occupied 只保存稀疏实例证据，free 永不保存实例或语言。2D 实体掩膜、深度/法向边界和重投影形成跨视角身份观测；对象级语言向量保存在对象表。导航层把 occupied 支持转成硬碰撞候选，把 free 支持转成候选通道/软代价，再经过同一椭球接触复核。')
    story.append(table(['层','实现','输出/边界'],[
        ['几何','native GMMap occupied/free；稳定 component ID；lineage add/fuse/remove','少量连续各向异性椭球；free 无语义'],
        ['实例','2D mask + lifting + reprojected evidence；对象/椭球多对多责任','可撤回 identity；不强迫高斯永久 top-1'],
        ['语义','对象级 SigLIP/开放词汇特征聚合','高维特征不复制到 Gaussian'],
        ['导航','椭球膨胀、候选图、Splat-Nav/FOCI 规划器接口','free 只能建议；官方 occupied veto 保留'],
    ],[2.0*cm,8.5*cm,6.2*cm]))
    h('3. 已验证导航指标')
    rows=[]
    for x in rep: rows.append([x['scene'],x['axis'],x['n'],x['planner_success'],x['valid_success'],fmt(x['valid_success_rate']),x['failures']])
    story.append(table(['scene','representation','tasks','planner success','independent valid','rate','failures'],rows,[3.0*cm,3.3*cm,1.2*cm,2.0*cm,2.0*cm,1.4*cm,5.8*cm]))
    b('全 6 个开发场景、108 个任务的独立有效率：pointcloud 35/108=32.4%，GMMap occupied 50/108=46.3%，GMMap occupied+free 50/108=46.3%。free 分支在当前任务集没有增加有效率，说明目前 free 候选尚未形成可测增益。')
    h('4. 场景扩充：公开三维规划资产')
    b('现有 Replica/Stonehenge/合成走廊、柱阵、门洞仍保留。新增 OMPL.app 3-D 公共资产登记，选择隔间、扭曲通道、公寓、家庭室内和 alpha 环境；这些资产自带 world、robot、起终点、工作空间和 benchmark budget。当前只完成资产登记，未把未运行资产伪装成指标。')
    catrows=[]
    for x in catalog['scenes'][:24]:
        catrows.append([x['scene_id'],x['world'],x['robot'],str(x['start']),str(x['goal']),x['time_limit'],x['run_count']])
    story.append(table(['scene','world','robot','start','goal','time limit','runs'],catrows,[2.2*cm,3.2*cm,2.3*cm,3.2*cm,3.2*cm,1.4*cm,1.0*cm]))
    b('OMPL.app 资产与 Splat-Nav 的 Flightgate、Statues、Stonehenge、Old Union 共同构成后续主表候选。新增资产必须先做 DAE→mesh→GMMap 原生深度积分，再使用同任务清单运行 pointcloud/voxel/GMMap 与 Splat-Nav/FOCI；不能只下载模型就宣称导航结果。')
    h('5. 可信性、失败与下一步')
    story.append(Image(str(a.report/'representation_valid_success.png'),width=15*cm,height=6.3*cm))
    story.append(Spacer(1,.15*cm))
    story.append(Image(str(a.report/'failure_categories.png'),width=15*cm,height=5.2*cm))
    story.append(Spacer(1,.15*cm))
    story.append(Image(str(a.report/'replica_office2_validated_3d.png'),width=15*cm,height=10.8*cm))
    b('当前 independent valid 是逐段采样的椭球接触复核，不是连续时间物理安全证明；planner success 也不是 collision-free success。office2 的原规划路径全部被独立复核判为碰撞，room0 三种表征均无可行路径。失败没有删除。')
    b('下一步优先级：① 完成 OMPL 资产的统一 mesh/GMMap 原生建图和 20 episode×3 seed；② 将 free 候选从均值点图升级为带空间覆盖的局部连续图，并按地图 revision 增量失效；③ 用统一 swept-contact/FOCI 协议复核路径；④ 再比较 Splat-Nav、FOCI、RRT*/A*、voxel 和 GMMap。')
    h('6. 复现与来源')
    b('源代码提交 d0ba5bf 已推送至 lxk0787/0802。导航复核报告：reports/latest/navigation_validated_20261018；原始运行：/runs/navigation-validated-20261018。单测 1535 passed、2 skipped；GMMap CPU ctest 4/4。OMPL catalog 是元数据登记，不含私有/大型数据。')
    b('公开来源：Splat-Nav 官方仓库列出的 Flightgate、Statues、Stonehenge、Adirondacks/Old Union 场景及 Splat-Plan/RRT* 基线；OMPL.app resources/3D 的 world/robot/cfg 资产。PDF 不把这些来源的论文数字直接当作本项目结果。')
    doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=1.4*cm,leftMargin=1.4*cm,topMargin=1.4*cm,bottomMargin=1.4*cm,title='GMMap Navigation Technical Plan and Metrics')
    def footer(canvas,doc):
        canvas.saveState();canvas.setFont('NotoSC',7);canvas.setFillColor(colors.HexColor('#687780'));canvas.drawString(1.4*cm,.65*cm,'GMMap navigation evidence · measured vs pending assets separated');canvas.drawRightString(A4[0]-1.4*cm,.65*cm,str(doc.page));canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(out)


if __name__=='__main__':main()
