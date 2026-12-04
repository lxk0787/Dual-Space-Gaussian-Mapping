#!/usr/bin/env python3
"""Publish the audited indoor/outdoor evidence as one Chinese PDF.

CPU only. No inference, score recomputation, or source-report mutation.
Optional PDF attachments preserve unrounded scene/seed/class/sensitivity data.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
LATEST = ROOT / "reports/latest"
OUTDOOR = "outdoor_field_v1/full_sequences_20260930"
INDOOR = "indoor_ovi_protocol_v25"
IND_KEYS = ["instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
            "semantic_miou", "semantic_fmiou", "semantic_macc", "semantic_accuracy",
            "semantic_instance_ap25", "semantic_instance_ap50", "semantic_instance_ap_all",
            "foreground_unlabeled_fraction", "fragmentation_error", "merge_error"]
OUT_KEYS = ["instance_miou", "instance_fmiou", "ap25", "ap50", "ap75",
            "semantic_miou", "semantic_fmiou", "semantic_macc", "semantic_oa",
            "semantic_instance_ap25", "semantic_instance_ap50", "semantic_instance_apall",
            "pq", "sq", "rq", "unlabeled", "fragment", "merge"]
SEM_KEYS = ["semantic_miou", "semantic_fmiou", "semantic_macc", "semantic_accuracy"]
LABELS = {
    "instance_miou": "I-mIoU", "instance_fmiou": "I-fIoU",
    "instance_ap25": "mP25*", "instance_ap50": "mP50*", "instance_ap75": "mP75*",
    "ap25": "AP25", "ap50": "AP50", "ap75": "AP75",
    "semantic_miou": "S-mIoU", "semantic_fmiou": "S-fIoU", "semantic_macc": "mAcc",
    "semantic_accuracy": "OA", "semantic_oa": "OA",
    "semantic_instance_ap25": "SI-AP25", "semantic_instance_ap50": "SI-AP50",
    "semantic_instance_ap_all": "SI-APall", "semantic_instance_apall": "SI-APall",
    "foreground_unlabeled_fraction": "未标注↓", "fragmentation_error": "碎片↓",
    "merge_error": "吞并↓", "unlabeled": "未标注↓", "fragment": "碎片↓", "merge": "吞并↓",
    "pq": "PQ", "sq": "SQ", "rq": "RQ",
}
NAMES = {
    "indoor_online_v25": "我们 v25", "indoor_online_v7": "我们 v7",
    "old_causal_gmmap": "旧 causal GMMap", "ovi_label_gmm_oracle": "OVI-label GMM oracle",
    "ovi_tsdf": "OVI-MAP", "ovo_slam": "OVO-SLAM", "ovo_adapted": "OVO-SLAM adapted",
    "gmmap_ovi_instance_gmm": "我们 v7", "gmmap_ovi_instance_gmm_rayfronts_adapted": "我们 v7 / RF适配",
    "ovi_tsdf_rayfronts_adapted": "OVI / RF适配", "rayfronts_naradio": "RayFronts/NARADIO",
    "selected": "我们 R", "conceptfusion": "ConceptFusion", "naclip_3d": "NACLIP-3D",
    "rayfronts": "RayFronts", "trident_3d": "Trident-3D", "v17_gmmap": "我们 v17（TG）",
    "v20_gmmap": "我们 v20（TG候选）", "gmmap_v25": "我们 v25",
    "indoor_v26_frozen_redecode": "我们 v26 重解码", "indoor_v27_index_refresh": "我们 v27",
    "indoor_v28_boundary_refresh": "我们 v28 工程版",
}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def fmt(value, digits=4):
    if not number(value):
        return "N/A"
    return ("{:,.0f}" if digits == 0 else "{:,." + str(digits) + "f}").format(value)


def stat_mean(stat):
    if not isinstance(stat, dict):
        return stat if number(stat) else None
    # A missing full-cohort statistic must NEVER fall back to available-case.
    if "full_cohort" in stat:
        return stat_mean(stat["full_cohort"])
    for key in ("macro_mean", "mean", "scene_mean"):
        if key in stat:
            return stat[key]
    return None


def strict_average(values):
    values = list(values)
    return sum(values) / len(values) if values and all(number(v) for v in values) else None


def short_method(method, identity=None):
    return NAMES.get(method, method) + (" / " + identity if identity else "")


def normalized_stats(stat):
    if isinstance(stat, dict) and "full_cohort" in stat:
        stat = stat["full_cohort"]
    if not isinstance(stat, dict):
        return (stat_mean(stat), None, None)
    std = next((stat[k] for k in ("std_across_scenes", "std", "scene_std_ddof1") if k in stat), None)
    ci = stat.get("scene_bootstrap_95_ci", stat.get("ci95"))
    return stat_mean(stat), std, ci


class Evidence:
    def __init__(self, supplement=None):
        self.paths = {}
        self.supplement=Path(supplement) if supplement else None
        if self.supplement:
            manifest=json.loads(self.use(self.supplement/'manifest.json').read_text())
            if manifest['status'] not in ('complete','complete_with_failures'):
                raise ValueError('supplement not finalized')
            for rec in manifest['outputs']:
                path=self.use(rec['path'])
                if hashlib.sha256(path.read_bytes()).hexdigest()!=rec['sha256']:raise ValueError('supplement hash mismatch')

    def use(self, path):
        path = Path(path)
        if not path.is_absolute():
            path = LATEST / path
        if not path.is_file():
            raise FileNotFoundError(path)
        key = str(path.relative_to(ROOT)) if ROOT in path.parents else str(path)
        self.paths[key] = path
        return path

    def read(self, path):
        data=json.loads(self.use(path).read_text())
        if not self.supplement:return data
        def extra(name):return json.loads(self.use(self.supplement/name).read_text())
        if str(path)==INDOOR+'/aggregate.json':
            for key,methods in extra('indoor_aggregate.json').items():data[key].update(methods)
        elif str(path)=='scannet_protocol_class_sets_v1/aggregate.json':
            for condition,methods in extra('rf12_aggregate.json').items():data['rayfronts12_nyu40'][condition].update(methods)
        elif str(path) in [OUTDOOR+'/'+name for name in ('aggregate_primary.json','scene_wise_primary.json','gt_positive_instance_supplement.json','class_scene_primary.json')]:
            data+=extra('outdoor_'+Path(path).name)
        return data


class Book:
    def __init__(self, evidence, font):
        # ReportLab 4 uses the Python >=3.9 keyword for non-security PDF IDs.
        # This research environment is Python 3.8. Preserve the exact MD5
        # operation locally; scientific evidence hashes remain SHA256.
        try:
            hashlib.md5(usedforsecurity=False)
        except TypeError:
            from reportlab.pdfbase import pdfdoc, cidfonts
            from reportlab.lib import utils
            legacy_md5 = lambda *a, **kw: hashlib.md5(*a)
            pdfdoc.md5 = cidfonts.md5 = utils.md5 = legacy_md5
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        pdfmetrics.registerFont(TTFont("NotoSC", str(font)))
        pdfmetrics.registerFontFamily("NotoSC", normal="NotoSC", bold="NotoSC", italic="NotoSC", boldItalic="NotoSC")
        self.colors = colors
        self.evidence = evidence
        self.story = []
        self.blocks = []
        self.headings = 0
        self.styles = getSampleStyleSheet()
        for name in self.styles.byName:
            self.styles[name].fontName = "NotoSC"
        self.styles.add(ParagraphStyle("CN", fontName="NotoSC", fontSize=9.4, leading=15, wordWrap="CJK", spaceAfter=7))
        self.styles.add(ParagraphStyle("Cell", fontName="NotoSC", fontSize=7.5, leading=10.2, wordWrap="CJK"))
        self.styles.add(ParagraphStyle("SmallCN", parent=self.styles["CN"], fontSize=7.4, leading=11))
        self.styles["Title"].fontSize = 27
        self.styles["Title"].leading = 39
        self.styles["Heading1"].fontSize = 17
        self.styles["Heading1"].leading = 25
        self.styles["Heading1"].textColor = colors.HexColor("#123655")
        self.styles["Heading2"].fontSize = 11.5
        self.styles["Heading2"].leading = 17
        self.styles["Heading2"].textColor = colors.HexColor("#12677a")

    def p(self, text, style="CN"):
        from reportlab.platypus import Paragraph
        self.story.append(Paragraph(escape(str(text)).replace("\n", "<br/>"), self.styles[style]))
        self.blocks.append(dict(kind='p',text=str(text),style=style))

    def heading(self, title, level=1, new=True):
        from reportlab.platypus import PageBreak, Paragraph
        if new and self.story:
            self.story.append(PageBreak())
        p = Paragraph(escape(title), self.styles["Heading" + str(level)])
        self.headings += 1
        p._bookmarkName = "section" + str(self.headings)
        p._level = level - 1
        p._plain_title = title
        self.story.append(p)
        self.blocks.append(dict(kind='heading',text=title,level=level))

    def table(self, headers, rows, widths=None):
        from reportlab.platypus import Paragraph, LongTable, TableStyle, Spacer
        if not rows:
            self.p("无有效记录。")
            return
        self.blocks.append(dict(kind='table',headers=list(headers),rows=[list(row) for row in rows]))
        width = 499.3
        if widths is None:
            first = 142 if len(headers) >= 5 else 162
            widths = [first] + [(width - first) / (len(headers) - 1)] * (len(headers) - 1)
        data = [[Paragraph(escape(str(c)).replace("\n", "<br/>"), self.styles["Cell"]) for c in row]
                for row in [headers] + rows]
        t = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), self.colors.HexColor("#dceaf3")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [self.colors.white, self.colors.HexColor("#f4f7fa")]),
            ("LINEBELOW", (0, 0), (-1, 0), .6, self.colors.HexColor("#7497ac")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        self.story.extend([t, Spacer(1, 8)])

    def metrics(self, rows, keys, label="方法", groups=None):
        # rows = [(method label, metric->scalar)]
        groups = groups or [keys[i:i + 5] for i in range(0, len(keys), 5)]
        for group in groups:
            self.table([label] + [LABELS.get(k, k) for k in group],
                       [[name] + [fmt(values.get(k)) for k in group] for name, values in rows])

    def image(self, title, path, caption):
        from reportlab.platypus import Image
        from PIL import Image as PILImage
        path = self.evidence.use(path)
        self.heading(title)
        self.p(caption)
        with PILImage.open(path) as im:
            w, h = im.size
        scale = min(499 / w, 595 / h)
        self.story.append(Image(str(path), width=w * scale, height=h * scale))
        self.blocks.append(dict(kind='image',path=str(path),width_cm=w*scale/72*2.54,height_cm=h*scale/72*2.54))

    def flow(self, items):
        from reportlab.platypus import Table, TableStyle, Paragraph, Spacer
        self.blocks.append(dict(kind='table',headers=['阶段','机制'],rows=[list(x) for x in items]))
        data = []
        for i, (title, description) in enumerate(items):
            data.append([Paragraph(escape(title), self.styles["Heading2"]), Paragraph(escape(description), self.styles["CN"])])
            if i < len(items) - 1:
                data.append(["↓", "↓"])
        t = Table(data, colWidths=[150, 349])
        t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "NotoSC"),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, -1), self.colors.HexColor("#edf4f6")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 8)]))
        self.story.extend([t, Spacer(1, 12)])

    def build(self, output):
        from reportlab.platypus import SimpleDocTemplate
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus.tableofcontents import TableOfContents
        from reportlab.lib.styles import ParagraphStyle

        class Document(SimpleDocTemplate):
            def afterFlowable(self, flowable):
                if hasattr(flowable, "_bookmarkName"):
                    self.canv.bookmarkPage(flowable._bookmarkName)
                    self.canv.addOutlineEntry(flowable._plain_title, flowable._bookmarkName, flowable._level, False)
                    if flowable._level == 0:
                        self.notify("TOCEntry", (0, flowable._plain_title, self.page, flowable._bookmarkName))

        toc = TableOfContents()
        toc.levelStyles = [ParagraphStyle("TOCCN", fontName="NotoSC", fontSize=8.1, leading=12.6, spaceBefore=3)]
        # The placeholder is after the cover and first overview page.
        self.story = [toc if item == "__TOC__" else item for item in self.story]

        def chrome(canvas, doc):
            canvas.saveState()
            canvas.setFont("NotoSC", 7)
            canvas.setFillColor(self.colors.HexColor("#526475"))
            canvas.drawString(48, A4[1] - 28, "GMMap × OVI-MAP ｜ 室内外技术路线与实验全表 ｜ 2026-09-30")
            canvas.drawString(48, 24, "数据来源：冻结报告；N/A ≠ 0；不同协议不混合排名")
            canvas.drawRightString(A4[0] - 48, 24, str(doc.page))
            canvas.restoreState()

        doc = Document(str(output), pagesize=A4, rightMargin=48, leftMargin=48,
                       topMargin=49, bottomMargin=43, title="GMMap 室内外技术路线与完整实验指标",
                       author="GMMap × OVI-MAP 项目 · 本地证据汇编")
        doc.multiBuild(self.story, onFirstPage=chrome, onLaterPages=chrome)


def agg_indoor(e):
    data = e.read(INDOOR + "/aggregate.json")
    ovo = e.read("deadline_20260912/indoor/ovo18_adapted_aggregate.json")
    sets = []
    for key, title in [("replica_ovi8", "Replica · OVI-8"), ("scannet_ovi18_nyu40", "ScanNet · OVI-18 / NYU40")]:
        methods = collections.OrderedDict()
        for method in ["ovi_tsdf", "ovo_slam", "old_causal_gmmap", "indoor_online_v7", "ovi_label_gmm_oracle", "indoor_online_v25", "NACLIP-3D +CC26", "Trident-3D +CC26", "ConceptFusion +CC26"]:
            if method in data[key]:
                methods[method] = data[key][method]
        if key.startswith("scannet"):
            methods["ovo_adapted"] = {"aggregate": ovo["aggregate"]["ovo_adapted"],
                                     "successful_cells": 18, "expected_cells": 18,
                                     "per_scene": {x["scene"]: {"metrics": {k: {"mean": v} for k, v in x["ovo_adapted"].items()}, "seeds": [0]} for x in ovo["scenes"]}}
        sets.append((title, methods))
    return data, sets


def statistics_page(b, title, methods, keys):
    b.heading(title)
    b.p("均值、跨场景标准差与场景 bootstrap 95% CI 均直接读取冻结汇总，不把帧或 seed 当成独立场景。N/A 保留缺失传播；种子标准差详见 PDF 附件原始逐 seed 记录。")
    rows = []
    for name, metrics in methods:
        for key in keys:
            mean, std, ci = normalized_stats(metrics.get(key))
            rows.append([name, LABELS.get(key, key), fmt(mean), fmt(std),
                         "[{}, {}]".format(fmt(ci[0]), fmt(ci[1])) if ci and len(ci) == 2 else "N/A"])
    b.table(["方法", "指标", "Mean", "Scene std", "95% CI"], rows,
            [140, 83, 64, 67, 145.3])


def outdoor_scalar(group):
    return {m["metric"]: stat_mean(m) for m in group["metrics"]}


def scene_average(rows, keys):
    return {k: strict_average(x["metrics"].get(k) for x in rows) for k in keys}


def narrative(b, e):
    from reportlab.platypus import Spacer
    b.story.append(Spacer(1, 85))
    b.p("GMMap × OVI-MAP", "Title")
    b.p("室内外技术路线\n与完整实验指标汇编", "Title")
    b.story.append(Spacer(1, 24))
    b.p("冻结数据截至 2026 年 9 月 30 日\n室内：Replica 8 / ScanNet 18，以及 RayFronts-12 语义协议\n室外：KITTI-360 9 / SemanticKITTI 11，以及 TartanGround 历史四场景")
    b.p("主线：室内 online instance GMM v25；室外 selected R。本文“最佳”指有完整冻结证据的当前主线 / Pareto 方案，不指逐场景挑最好版本。")
    b.p("包含完整质量指标、逐场景表、远近距离、性能与存储、可视化和不确定性。完整精度 JSON、逐 seed 与逐类别数据以压缩附件嵌入本 PDF。")
    b.heading("阅读导航与核心结论")
    b.p("先读技术路线与总表；组会展示可直接使用图版。后半部分逐场景表及统计附录保留全部方法，不仅展示优势结果。所有质量数值使用 0–1 单位，乘 100 即百分比；速度、内存另标单位。")
    b.table(["范围", "已完成的证据", "不能据此宣称"], [
        ["室内 v25", "Replica 8×3；ScanNet 18×3。Replica 语义有增益，ScanNet 中等 IoU 实例匹配改善。", "全面超越 OVI；去掉 TSDF；全系统实时。"],
        ["室外 R", "20 序列×3 seeds；5 基线全量复评；静态最终地图协议。", "全面超越 RayFronts/Trident；已完成 FindAnything 同协议20序列；可微模块带来增益。"],
        ["TartanGround", "旧 v17/v20 与四种语义基线四场景。", "当前 R 已统一验证；有持久3D实例 GT/AP。"],
        ["缺失与边界", "SemanticKITTI 01 无有效静态实例 GT；FindAnything/DAAAM 仅局部适配诊断。", "将 N/A 填零、删除失败后求均值、历史适配分数视作论文复现。"],
    ])
    b.p("室内 v25 的 Replica S-mIoU=0.2995（OVI=0.2755），但 I-mIoU=0.3373（OVI=0.3641）；ScanNet S-mIoU=0.2356（OVI=0.2482）。室外 R 的 KITTI-360 / SemanticKITTI S-mIoU=0.2735 / 0.2666，仍低于 RayFronts 的 0.2968 / 0.2820；fIoU 较高并不等于宏平均更好。")
    b.heading("目录")
    b.story.append("__TOC__")

    b.heading("1 · 室内主线：OVI 身份 + 可撤回增量实例 GMM")
    b.flow([
        ("输入与二维实体", "RGB-D、GT pose、缓存 CropFormer 类别无关实体；保留 OVI 深度分割及几何细化。"),
        ("在线身份形成", "保留 OVI TSDF/LabelVoxel 的空间关联、superpoint 合并与 lineage。身份不由单个大 Gaussian 的 top-1 永久决定。"),
        ("并行连续几何", "native GMMap 在线维护 occupied/free 几何；该分支不保存实例身份或语言特征。"),
        ("可撤回实例证据", "按 lineage 累计局部表面充分统计量，带观测 multiplicity；有效性变化触发提交、移除或重分配，不把遮挡直接当反证。"),
        ("增量实例 GMM", "按对象累计质量、一阶矩、二阶矩；有界增量更新、局部分裂/融合、软预算分配。一个对象可由多个各向异性椭球共同表示。"),
        ("语义与最终读出", "保留 OVI view coverage 与对象级 SigLIP 聚合；v23文本门控、v24稀疏责任、v25责任加权解码；统一公共表面评测。"),
    ])
    b.p("这不是 OVI-label GMM oracle：oracle 先冻结最终 OVI ID，再离线独立拟合每个实例；当前主线在帧流中维护 GMM，并允许历史 lineage 撤回。每 50 帧落盘不等于每 50 帧批量重建。")
    b.heading("1.1 · 室内数学机制、实现细节与边界")
    b.p("冲突表面 cell 的实例责任：r_i = n_i^α / Σ_j n_j^α，其中 n_i 为独立视角证据；当前 α=1。几何质量只计一次，按责任分配到 top-K 实例；resolver merge/split 后重算。硬共识门仍先执行。")
    b.p("可更新充分统计量为 W=Σw、S=Σwx、Q=Σwxxᵀ；μ=S/W，Σ=Q/W−μμᵀ。撤回对同一组统计量做对应减量，因此不是只增不减的错误累积。原始 lineage-local 1 cm 统计聚合到模型 cell；不是把所有高斯统一缩成 1 cm。")
    b.p("v25 每组件 q_k=身份质量/责任分配前几何质量；有效支撑内分数 log(q_k)−½d_M²，查询沿用 3σ 截断。代码实际将同一实例的组件分数做 logsumexp，不是逐组件 max。重叠组件仍有累计偏置；v26 max 解码在开发集降低 mP50，未升级默认。")
    b.p("语言仍在对象表中，free Gaussian 不保存身份/语言。v23 仅在上下文模板 top-1 分数和 top-1/top-2 margin 都超过裸类名时切换文本结果；SigLIP 图像特征、视角覆盖、对象聚合保持不变。v25相对OVI不是纯几何单因素实验，应将文本门控也记入方法差异。")
    b.p("关键限制：此路线保留 OVI identity shadow，而且 TSDF 生成公共评测表面。最终点标签由实例 GMM 解码，但身份输入仍来自 TSDF。因此只能称 common-surface / OVI-online→incremental-GMM，不能称完整 TSDF-free。轻量实例表示的字节也不能代替完整系统字节。")
    b.p("v28 属于 v25 参数上的索引/边界刷新工程验证，只完成 office0/room0 seed0；未替代 v25 全量主表。TrackFirst、anchors、partition 等是历史探索分支，不把它们同时描述成当前生效模块。")
    b.p("来源：docs/10、docs/16；v23/v24/v25 配置链；src/gmmapro/representation/{lineage_gmm,incremental_instance_gmm}.py。")

    b.heading("2 · 室外主线：native GMMap + 稀疏责任场 R")
    b.flow([
        ("登记帧与几何输入", "KITTI-360 / SemanticKITTI 各自冻结的 RGB、几何深度与位姿适配；遵循同一 final-map 评分规则，不把官方全部原始扫描等同于选定帧。"),
        ("类别无关实体", "共享 FastSAM-S proposals，几何约束的因果实体跟踪；室外主线不是室内 CropFormer/SigLIP 的直接复用。"),
        ("native 连续空间", "在线 occupied/free GMMap；稳定 component ID、空间索引与 lineage；occupied 保存稀疏可撤回身份支持，free 排除身份和语义。"),
        ("R 局部责任读出", "根据局部几何支持归一化实例证据，结合表面 identity 输出；R 为完成全量评测的候选，不等于全部研究模块同时启用。"),
        ("混合开放语义", "沿用 B18/U18 语义路由：SegFormer-B0 结构分支 + NACLIP/OpenCLIP ViT-B/16 局部/实体证据 + region odds。语言向量不复制到每个 Gaussian。"),
        ("统一导出与评测", "0.5 m 原点对齐发布格；5-NN / 0.5 m 主阈值；0–80 m observed/static GT；原生 ID 与统一 CC26 实例化分列。"),
    ])
    b.p("当前最终实例 core 仍部分依赖预测语义类别，不是严格 query-invariant 的纯类别无关身份体系；纯对象语言 O 分支未通过精度门控。不能为了叙事统一而写成‘室内外完全同一前端、先实例再一次语义注入’。")
    b.heading("2.1 · 可微性做了什么，哪些改进尚未成立")
    b.p("Gaussian 的连续可微支撑可写作 g_k(x)=exp[−½(x−μ_k)ᵀΣ_k⁻¹(x−μ_k)]，其位置梯度 ∇log g_k=−Σ_k⁻¹(x−μ_k)。各向异性协方差有利于平面、细长结构与远近尺度，但并不自动给出正确身份或语义。")
    b.p("已开发 F 局部可微责任、边界约束扩散、可撤回局部 mode、对象语言读出及回放测试。全量最终采用的是 R：两个开发序列语义与 B18 相同，实例略降但通过非退化门控；F、扩散、O-only、父分布回退没有证明整体精度提升。不得把这些模块的‘已实现’写成‘主表已受益’。")
    b.p("工程有效项是索引增量维护：R/F 在两个完整开发序列通过逐帧与最终数组等价；R 的场更新耗时降低，F 的 KITTI 对照却变慢。没有统一隔离测量的端到端 FPS，不能将 GPU 利用率或缓存 replay 耗时说成系统实时性能。")
    b.p("为什么还没有全面超过：大类 car/building/vegetation/terrain 支撑较好，使频率加权分数较高；person、sidewalk、truck、motorcycle、parking 等仍限制宏平均。几何覆盖≠具有可靠语言证据；大 Gaussian 跨对象支持≠两个对象该合并。具体误差见逐类附录，不根据本轮全量结果反调阈值。")
    b.p("存储必须分四层：native+对象/局部语义核心文件、责任场查询包、恢复日志、运行内存。当前含重复功能的完整快照最高约370 MB，RSS最高约9.79 GB，尚不能宣称‘极低存储、基本实时’已实现。")

    b.heading("3 · 指标词典与可比性规则")
    b.table(["指标", "本报告解释"], [
        ["S-mIoU / mAcc / OA", "按协议类别的 IoU 均值 / 类别召回均值 / 全点评价准确率。词表、GT过滤和 void 处理不同不能直接排名。"],
        ["S-fIoU（f-mIoU）", "RayFronts 定义：Σ_c GT频率_c × IoU_c；不是F1，也不是 foreground-only mIoU。大面积类别权重更大。"],
        ["I-mIoU / I-fIoU", "按相应实例评测器进行实例匹配后的均值/GT实例规模加权IoU。室内若未记录实例fIoU不补造。"],
        ["室内 mP25/50/75*", "OVI代码历史字段 instance_ap25/50/75；是给定IoU阈值的实例precision别名，不是置信度排序PR面积。本文改标mP*，原键保留于附件。"],
        ["室外 AP25/50/75", "冻结v4代码的confidence排序与IoU匹配AP；不同于旧SemanticKITTI逐帧F1，不能互换。"],
        ["SI-AP25/50/all", "加入语义类别正确性约束的实例AP；all沿用对应评测器阈值集合。缺少有效置信度时N/A，不静默跳类。"],
        ["PQ / SQ / RQ", "同语义且IoU>0.5匹配后的panoptic quality及分解；不是单纯几何覆盖率。"],
        ["碎片 / 吞并 / 未标注", "碎片=已标注GT前景中不属每个GT主导预测ID的点比例；吞并=已标注预测前景中不属每个预测主导GT对象的点比例；未标注=GT前景中预测ID为0的点比例。吞并0.33不是33%的物体合并。"],
        ["std / 95% CI", "先seed均值后场景等权宏平均；std跨场景，CI场景bootstrap。共享前端缓存的三seed不代表独立训练复现。"],
        ["N/A", "无GT、无有效预测置信度、未运行或未记录；理由随协议说明。不可用0替代。"],
    ])
    b.heading("3.1 · 数据集、序列与协议范围")
    b.table(["协议", "数据与规则", "状态"], [
        ["Replica OVI-8", "office0–4；room0–2；每场景200个选定帧。固定公共mesh、前端缓存、OVI评测器。", "8场景×3seeds；OVO确定性seed0。"],
        ["ScanNet OVI-18", "场景ID见逐场景附录；本地NYU40 GT，不是论文ScanNet200语义表。", "v25/v7/OVI 54格；OVO18适配seed0。"],
        ["ScanNet RF-12", "RayFronts帧/投影协议；结构类包含与不包含两份评分，其他方法适配。", "12场景×3；v7不是v25；不与OVI-18混算。"],
        ["KITTI-360 v4", "0000/0002/0003/0004/0005/0006/0007/0009/0010；15语义类、9things。", "9序列×3；开发已用0000。"],
        ["SemanticKITTI v4", "00–10；19语义类、8things；与KITTI统一5NN/0.5m/静态观察GT评分。", "11序列×3；开发已用08。01实例GT为空。"],
        ["TartanGround 历史", "AbandonedCable、ConstructionSite、Downtown、FactoryWeather；语义协议。", "4场景；不是当前R完整统一评测。"],
    ])
    b.p("室外为 retrospective static final-map 适配评测，非官方盲测排行榜，且静态GT过滤不等于建图输入完全无动态物体。发布格是统一表面导出间距，不是Gaussian固定分辨率。1m/2m距离阈值与common13是已保存敏感性分析，只在附录/附件展示，不替换冻结主阈值。")
    b.p("不要求不同论文使用相同前端才算公平：同一数据、GT、帧与评分规则下可比较完整系统。只有声称‘地图后端单因素消融’时，才需冻结前端、语义模型和输入。上述两类实验在本报告分开。")


def make_report(e, b):
    narrative(b, e)
    if e.supplement:
        b.heading('补测说明 · 室内三基线与室外 OVO-SLAM')
        b.p('本次新增 NACLIP-3D、Trident-3D、ConceptFusion 的 Replica-8、ScanNet OVI-18、RayFronts-12 三种协议，以及 OVO-SLAM 的室外20序列。每项登记seed0/1/2，参数冻结，失败与缺失均保留。')
        b.p('室内三方法采用 RayFronts 官方发布的对应编码器与 SemanticVoxelMap 实现，不冒充每篇原论文完整系统复现。三者不原生输出实例ID；+CC26是在预测5cm地图上按同语义26邻接生成的统一代理实例，生成时不访问GT。原生语义指标与代理实例指标必须区分。')
        b.p('室内SI-AP继续使用OVI官方map_pred_mesh生成的实例置信度（该实例顶点数／同语义类别最大实例顶点数），不以RF余弦概率排序。室外v4则使用导出的原生置信度，非有限值使相关AP不可用。ConceptFusion已有的非有限余弦置信度保留，未填零或删除标签。两套AP协议不能混为一个指标。')
        b.p('OVO-SLAM保留原生身份、SAM2.1与SigLIP融合；室外适配仅处理稀疏LiDAR深度和float32坐标。native与CC26分行。已完成地图只在严格验证帧、seed、上游提交与配置一致后复用。')
        b.p('新补测结果合并进以下同协议总表和逐场景表，不修改历史分数。源数据、三seed、逐类、失败日志及额外性能记录附在PDF中。')
    indoor, indoor_sets = agg_indoor(e)
    for title, methods in indoor_sets:
        b.heading("4 · 室内完整指标｜" + title)
        rows = [(short_method(m), {k: stat_mean(v) for k, v in a["aggregate"].items()}) for m, a in methods.items()]
        b.metrics(rows, IND_KEYS, groups=[IND_KEYS[:4], IND_KEYS[4:8], IND_KEYS[8:]])
        b.p("* mP列对应原报表名AP；不是室外PR-AP。OVO为确定性seed0，ScanNet OVO-adapted另有前端类别覆盖差异；完整系统对照不等于地图后端单因素消融。")
        b.table(["方法", "成功/登记 scene×seed", "说明"], [[short_method(m), str(a.get("successful_cells")) + "/" + str(a.get("expected_cells")),
            "离线表示oracle，非在线" if "oracle" in m else "确定性单seed" if "ovo" in m else "冻结三seeds"] for m, a in methods.items()])

    classes = e.read("scannet_protocol_class_sets_v1/aggregate.json")
    for protocol in ("ovi18_nyu40", "rayfronts12_nyu40"):
        b.heading("5 · ScanNet 双类别过滤｜" + protocol)
        for condition, methods in classes[protocol].items():
            b.heading("包含结构类" if condition == "with_structure" else "不含结构类", 2, False)
            b.metrics([(short_method(m), {k: stat_mean(v) for k, v in a["aggregate"].items()}) for m, a in methods.items()], SEM_KEYS)
        b.p("这里的我们是旧 online GMM v7，不是v25。包含/排除的是wall、floor、ceiling、door、window等结构类；void并不因此自动变成有效背景类别。RF-12未记录mAcc的地方保持N/A。")
    b.heading("5.1 · 论文原表参考：不并入本地均值")
    b.metrics([(m, {k: v for k, v in d.items() if number(v)}) for m, d in classes["paper_reported"].items()], IND_KEYS[:11], groups=[IND_KEYS[:4], SEM_KEYS, IND_KEYS[8:11]])
    b.p("来源为已归档的OVI-MAP Table 2/3与RayFronts Table II摘录，完整路径在附件。论文ScanNet200、本地NYU40、RF筛类条件并非同一任务；数值不相同不等于复现失败。此页不声称重新核验论文最新版本。")
    b.heading("5.2 · OVI / OVO论文原表：Replica与ScanNet")
    paper_rows = [
        ("Replica / OVO", [.427, .328, .236, .111, .249, None, .340, None, .281, .175, .091]),
        ("Replica / OVI", [.363, .767, .508, .220, .265, None, .322, None, .345, .212, .085]),
        ("Replica / OVI 30FPS", [None, None, None, None, .270, None, .325, None, .318, .177, .080]),
        ("ScanNet / OVO", [.398, .144, .074, .020, .146, None, .278, None, .194, .126, .055]),
        ("ScanNet / OVI", [.412, .374, .240, .098, .175, None, .276, None, .234, .157, .072]),
        ("ScanNet / OVI 30FPS", [None, None, None, None, .163, None, .254, None, .211, .144, .070]),
    ]
    b.metrics([(name, dict(zip(IND_KEYS[:11], values))) for name, values in paper_rows], IND_KEYS[:11],
              groups=[IND_KEYS[:4], IND_KEYS[4:8], IND_KEYS[8:11]])
    b.p("来自docs/05归档；表中30 FPS是论文条件名，不是本项目实测速度。论文Replica的GT二维实例条件 I-mIoU / mP50 / mP75为0.539 / 0.657 / 0.388；这是更强输入的oracle，不是主方法，也不是当前GMM表示上界。")

    outdoor = e.read(OUTDOOR + "/aggregate_primary.json")
    supplement = e.read(OUTDOOR + "/gt_positive_instance_supplement.json")
    groups = {dataset: [g for g in outdoor if g["dataset"] == dataset and g["range"] == "all"] for dataset in ("kitti360", "semantickitti")}
    for dataset, gs in groups.items():
        b.heading("6 · 室外完整指标｜" + dataset + " / v4主协议")
        rows = [(short_method(g["method"], g["identity"]), outdoor_scalar(g)) for g in gs]
        b.metrics(rows, OUT_KEYS, groups=[OUT_KEYS[:5], OUT_KEYS[5:9], OUT_KEYS[9:12], OUT_KEYS[12:]])
        b.p("native为方法自带身份，CC26为语义表面统一26邻接连通实例化；两种实例协议分行。SI指标要求类别正确。语义不因identity导出方式改变，因此重复行不是额外实验。")
        if dataset == "semantickitti":
            b.p("11序列严格主表的实例IoU/AP为N/A：01无有效静态实例GT，不能删除后仍称11序列均值。PQ等有定义项仍保留01。ConceptFusion另有置信度缺失，不能跳过失败类。")
    b.heading("6.1 · SemanticKITTI：有实例GT的10序列补充")
    b.p("事后按所有方法共享的GT存在性排除01，仅用于描述实例能力；不是替代11序列主表，也不是按预测优劣筛场景。01上的预测误报记录嵌入PDF附件。")
    b.metrics([(short_method(g["method"], g["identity"]), outdoor_scalar(g)) for g in supplement if g["dataset"] == "semantickitti"], OUT_KEYS,
              groups=[OUT_KEYS[:5], OUT_KEYS[9:12], OUT_KEYS[12:]])

    tg = e.read("outdoor_tartanground_v20/aggregate.json")
    b.heading("7 · TartanGround：四场景历史完整语义结果")
    tgkeys = ["miou", "fmiou", "accuracy"]
    b.table(["方法", "S-mIoU", "S-fIoU", "OA"], [[short_method(m)] + [fmt(stat_mean(a.get(k))) for k in tgkeys] for m, a in tg["methods"].items()])
    b.p("v17为该历史协议的冻结主线，v20宏mIoU稍高但fIoU/OA略降，未整体替代。OVI只跑过Downtown，不能填入四场景平均；持久3D实例GT未建立，实例IoU/AP/PQ均N/A。四场景只证明历史语义适配，未证明当前R同等表现。")
    tgs = e.read("outdoor_tartanground_v20/scene_wise.json")
    for scene, a in tgs.items():
        b.heading(scene, 2, False)
        b.table(["方法", "S-mIoU", "S-fIoU", "OA"], [[short_method(m)] + [fmt(a[m].get(k)) for k in tgkeys] for m in tg["methods"] if m in a])
        if scene == "Downtown":
            b.table(["额外局部对照", "S-mIoU", "S-fIoU", "OA"],
                    [["OVI-adapted（仅1/4场景）"] + [fmt(tg["ovi_adapted_downtown_only"].get(k)) for k in tgkeys]])

    hist = e.read("outdoor_u18_region_odds_20260922/scene_wise.json")
    sam = e.read("outdoor_u7_sam3_daaam_20260922/scene_wise.json")
    historical = {(x["scene"], x["method"]): x for x in sam["rows"]}
    historical.update({(x["scene"], x["method"]): x for x in hist["rows"]})
    b.heading("8 · FindAnything / SAM3 / U7–U18：历史适配结果")
    b.p("这些是旧协议的局部完整轨迹，不是最新v4的20序列主表。FindAnything按用户提供FoundationStereo-Small权重的结果专门标名；不能称官方论文深度前端完全复现。低分同时受深度、稀疏输入、投影/词表适配影响，不拿来声称全面超越原论文。")
    for scene in sorted({k[0] for k in historical}):
        rows = [v for (s, m), v in historical.items() if s == scene]
        b.heading(scene + " · 旧协议语义", 2, False)
        b.metrics([(x["method"], x["metrics"]) for x in rows], SEM_KEYS)
    # Preserve each scalar instance output with its ORIGINAL name: F1 != AP.
    for scene in sorted({k[0] for k in historical}):
        b.heading("8.1 · 历史实例字段原义｜" + scene)
        rows = []
        for (s, method), record in historical.items():
            if s != scene:
                continue
            metrics = record["metrics"]
            for key, val in metrics.items():
                if key.startswith("semantic_") or key == "class_iou":
                    continue
                if number(val):
                    rows.append([method, key, fmt(val)])
                elif isinstance(val, dict):
                    for sub, value in val.items():
                        if number(value):
                            rows.append([method, key + "." + sub, fmt(value, 0 if "points" in sub else 4)])
        b.table(["方法", "原始指标名（不可互换）", "值"], rows, [153, 268, 78.3])
        b.p("未有实例输出的语义地图，不在此补造原生实例AP；最新统一CC26结果见第6节。完整嵌套统计和失败状态见附件。")
    b.heading("8.2 · DAAAM：稀疏场景图的密集评测诊断")
    b.table(["范围", "原生对象 / 描述ID", "未标注", "mIoU / fIoU", "AP25 / 50 / 75"], [
        ["KITTI-360 dense stereo", "40 / 324", "0.99422", "0.00007 / 0.00007", "0.00086 / 0 / 0"],
        ["Downtown sensor", "4 / 22", "0.99981", "0 / 0", "N/A"],
        ["SemanticKITTI", "未完整", "N/A", "N/A", "N/A"],
    ])
    b.p("仅为已归档DAAAM.md中的healthy-worker/epoch修正后dense-output诊断，不是NaVQA/SG3D论文评分。DAAAM图背景描述不等于密集表面标签；minobs8/query120、深度有效像素≥25%、体积过滤等与稀疏选帧相互作用。低密集覆盖不能证明其场景图任务失败。此前worker/时钟无效尝试未升级主结果。")

    b.heading("9 · 性能与存储：室内完整系统及紧凑表示")
    for dataset, a in indoor["execution"].items():
        b.heading(dataset, 2, dataset != "replica_v25")
        b.table(["计量项", "场景均值", "单位 / 范围"], [[k, fmt(stat_mean(v), 4 if "fps" in k or k.endswith("_s") else 0), "bytes（未压为MB）" if "bytes" in k else "按原字段"] for k, v in a["aggregate"].items()])
    b.p("紧凑序列化包含增量状态；system_with_surface_control另含OVI关联shadow。实测RSS/VRAM不能与文件字节互换。Replica宏FPS约0.1889、ScanNet约0.2906，不支持实时结论。")
    b.p("本汇总中其余室内基线未附同口径execution记录，性能比较为N/A，不借用不同硬件的论文FPS填充。旧原始来源仍通过附件保留，质量主表不受影响。")
    v28 = e.read("indoor_v28_boundary_refresh/aggregate.json")
    b.heading("9.1 · v28工程验证：仅office0/room0，200帧seed0")
    b.metrics([(short_method(m), {k: stat_mean(v) for k, v in a.items() if isinstance(v, dict)}) for m, a in v28["methods"].items()], IND_KEYS[:11], groups=[IND_KEYS[:4], IND_KEYS[4:7], IND_KEYS[8:11]])
    b.table(["场景", "v27 mapper总秒", "v28 mapper总秒", "mean秒/帧 v27→v28", "P95 v27→v28"], [
        ["office0", "707.49", "592.34", "3.464→2.888", "4.635→3.830"],
        ["room0", "1266.29", "869.51", "6.214→4.232", "9.220→6.403"],
    ])
    b.p("native GMMap几何逐位一致；上游像素标签有轻微非确定性，因此不把微小精度差归功于索引优化。两场景v28结果不冒充v25的全量重测。")

    runtime = e.read(OUTDOOR + "/runtime_summary.json")
    b.heading("9.2 · 室外真实字节、Gaussian数量与实测内存")
    b.p("以下对三个seed记录取严格均值。MB/GB使用十进制10⁶/10⁹；core含语言，combined含责任场与恢复包。实时FPS和完整进程VRAM没有可靠可比测量，均N/A；Torch allocation不是完整GPU峰值。")
    rows = []
    for scene in sorted({x["scene"] for x in runtime}):
        rr = [x for x in runtime if x["scene"] == scene]
        avg = lambda k: strict_average(x.get(k) for x in rr)
        rows.append([scene, fmt(avg("occupied_components"), 0), fmt(avg("free_components"), 0),
                     fmt(avg("physical_core_map_language_bytes") / 1e6, 2), fmt(avg("physical_combined_core_and_field_bytes") / 1e6, 2),
                     fmt(avg("measured_process_peak_rss_bytes") / 1e9, 2)])
    b.table(["序列", "occupied", "free", "core MB", "combined MB", "RSS GB"], rows, [137, 75, 69, 71, 80, 67.3])

    if e.supplement:
        b.heading('9.3 · 新增基线的运行记录')
        runtime=e.read(e.supplement/'runtime.json')
        b.p('wall包含模型装载、建图和语义导出，不含CPU评分；缓存重新查询不是建图FPS。显存为Torch allocation峰值而非整个设备峰值。以下仅展示非缓存运行的场景/seed等权均值；原始每项记录在附件，不据此声称实时。')
        rows=[]
        for protocol,method in sorted({(r['protocol'],r['method']) for r in runtime}):
            rr=[r for r in runtime if (r['protocol'],r['method'])==(protocol,method) and not r['reused']]
            avg=lambda k: strict_average(r.get(k) for r in rr)
            rows.append([protocol+' / '+method,len(rr),fmt(avg('wall_s'),1),fmt(avg('map_bytes'),0),fmt(avg('peak_rss_bytes'),0),fmt(avg('peak_torch_vram_bytes'),0)])
        b.table(['协议 / 方法','记录数','wall s','map bytes','RSS bytes','Torch VRAM bytes'],rows)
        supplement_manifest=e.read(e.supplement/'manifest.json')
        for rec in supplement_manifest.get('figures',[]):
            if hashlib.sha256(Path(rec['path']).read_bytes()).hexdigest()!=rec['sha256']:raise ValueError('changed supplement figure')
            b.image('补测对比图 · '+Path(rec['path']).stem,rec['path'],'冻结协议的完整队列统计；CC26仅为代理实例。空白柱表示N/A，不是零分。')

    # Figures stay honest about protocol and use already validated visual assets.
    figures = [
        ("图版 · Replica完整对比", INDOOR + "/01_replica_ovi_8_aggregate.png", "旧图AP字段在本报告解释为OVI mP别名；单位/协议同第4节。"),
        ("图版 · ScanNet完整对比", INDOOR + "/01_scannet_ovi_18_nyu40_aggregate.png", "NYU40适配；不可与论文ScanNet200语义表混用。"),
        ("图版 · 室内 office0 结构与边界", "indoor_v28_boundary_refresh/qualitative_office0.png", "两场景工程分支的定性图，不是全量v28主表。保留原图图例与条件。"),
        ("图版 · 室内 room0 结构与边界", "indoor_v28_boundary_refresh/qualitative_room0.png", "图示差异不能代替逐场景完整量化表。"),
        ("图版 · 室外完整数据集", OUTDOOR + "/figures/01_full_cohort_dataset.png", "SemanticKITTI完整11序列实例AP缺失，不以部分序列均值填充。"),
        ("图版 · 室外20序列", OUTDOOR + "/figures/02_per_scene_three_seed.png", "所有序列均保留；三个seed共用固定前端。"),
        ("图版 · 远近距离", OUTDOOR + "/figures/03_distance_bands.png", "同一0.5m主阈值下按0–10、10–20、20–40、40–80m分带。"),
        ("图版 · 真实文件与RSS", OUTDOOR + "/figures/04_exact_bytes_and_measured_rss.png", "不要把查询子集或内存估算值当完整地图文件大小。"),
        ("图版 · occupied / free 椭球", OUTDOOR + "/presentation/ellipsoids_global_local.png", "展示2σ，查询3σ；保持世界坐标轴方向。R未启用可微子mode，不虚构子椭球行。"),
        ("图版 · KITTI-360真值与预测", OUTDOOR + "/presentation/kitti360-0000.png", "固定首/中/末帧；包含GT、OVI、RayFronts、当前候选与正确性。局部窗口按几何选取。"),
        ("图版 · SemanticKITTI真值与预测", OUTDOOR + "/presentation/semantickitti-0008.png", "XZ投影来自几何范围，非标签/分数选取；不是翻转或修改评测坐标。"),
    ]
    for title, path, caption in figures:
        b.image(title, path, caption)

    b.heading("10 · 目前已完成、未完成与合理结论")
    b.table(["目标", "现有证据", "结论"], [
        ["少量连续、各向异性表示", "室内实例GMM约2048软预算；室外完整地图数十万组件且有free分支。", "机制成立；长序列不等于一直只有少量组件。"],
        ["室内全面持平或略超OVI", "Replica语义改善；ScanNet mP25/50改善；其他指标回退。", "部分成立，非全面。"],
        ["室外远超所有基线", "fIoU较高；宏mIoU低于RayFronts，KITTI AP50低于OVI/Trident。", "未达成。"],
        ["真正持续在线", "增量矩与可撤回lineage已实现；静态最终地图评测已完成。", "在线更新存在，不代表有全程在线精度/延迟保证。"],
        ["纯对象开放词汇", "室内对象级SigLIP；室外仍有结构闭集分支与局部语义证据。", "室外纯对象替代未通过；不能隐去前端类别限制。"],
        ["端到端实时/极低存储", "室内低FPS；室外缺隔离公平计时，恢复包较大。", "未达成；有工程进展但不能宣称完成。"],
        ["FindAnything全量公平对比", "有局部历史适配及用户权重结果。", "最新20序列缺失，不宣称超越。"],
    ])
    b.p("后续优先验证应分开：身份形成/合并错误、几何覆盖、语言证据覆盖与类别可分性、运行时索引成本。现有逐类低IoU只定位症状，不能单凭它证明‘深度吞掉小物体’或‘Gaussian本身不够好’。本报告不新增调参、不回写历史指标。")

    # Full scene tables for indoor: use saved scene means, never best seeds.
    for title, methods in indoor_sets:
        scenes = sorted({s for a in methods.values() for s in a["per_scene"]})
        for scene in scenes:
            b.heading("附录A · " + title + " / " + scene)
            rows = []
            for method, a in methods.items():
                item = a["per_scene"].get(scene, {})
                vals = item.get("metrics", {})
                rows.append((short_method(method), {k: stat_mean(v) for k, v in vals.items()}))
            b.metrics(rows, IND_KEYS, groups=[IND_KEYS[:4], IND_KEYS[4:8], IND_KEYS[8:]])
            b.p("场景内seed均值；OVO为确定性seed0。原始逐seed指标及源文件哈希嵌入附件。oracle为固定OVI标签后的离线表示上界，非GT上界。")

    for protocol in ("ovi18_nyu40", "rayfronts12_nyu40"):
        for condition, methods in classes[protocol].items():
            b.heading("附录B · " + protocol + " / " + condition)
            b.table(["场景 / 方法"] + [LABELS[k] for k in SEM_KEYS],
                    [[scene + " / " + short_method(m)] + [fmt(v.get(k)) for k in SEM_KEYS]
                     for m, a in methods.items() for scene, v in a["per_scene"].items()])

    scene_rows = e.read(OUTDOOR + "/scene_wise_primary.json")
    all_rows = [x for x in scene_rows if x["range"] == "all"]
    for scene in sorted({x["scene"] for x in all_rows}):
        b.heading("附录C · 室外完整质量指标 / " + scene)
        ss = [x for x in all_rows if x["scene"] == scene]
        identities = list(dict.fromkeys((x["method"], x["identity"]) for x in ss))
        rows = [(short_method(m, i), scene_average([x for x in ss if x["method"] == m and x["identity"] == i], OUT_KEYS)) for m, i in identities]
        b.metrics(rows, OUT_KEYS, groups=[OUT_KEYS[:5], OUT_KEYS[5:9], OUT_KEYS[9:12], OUT_KEYS[12:]])
        b.p("原词表、0.5m、0–80m、固定静态观察GT；seed0/1/2均值。01无有效静态实例GT，实例IoU/AP保留N/A。")

    for dataset in groups:
        for band in ["0-10m", "10-20m", "20-40m", "40-80m"]:
            b.heading("附录D · 距离分带 / " + dataset + " / " + band)
            bandgroups = [g for g in outdoor if g["dataset"] == dataset and g["range"] == band]
            b.metrics([(short_method(g["method"], g["identity"]), outdoor_scalar(g)) for g in bandgroups], OUT_KEYS,
                      groups=[OUT_KEYS[:5], OUT_KEYS[5:9], OUT_KEYS[9:12], OUT_KEYS[12:]])
            b.p("严格全队列统计：某带某序列无实例GT时，不删除它计算另一个较高均值。available-case诊断仅在附件。")

    # Per-class IoU for every outdoor scene, not merely selected failure examples.
    class_rows = e.read(OUTDOOR + "/class_scene_primary.json")
    names = ["selected", "OVI", "RayFronts", "NACLIP-3D", "Trident-3D", "ConceptFusion"] + (['OVO-SLAM'] if e.supplement else [])
    for scene in sorted({x["scene"] for x in class_rows}):
        b.heading("附录E · 逐类语义IoU / " + scene)
        ss = [x for x in class_rows if x["scene"] == scene and x["identity"] == "cc26"]
        categories = sorted({(x["class_id"], x["class_name"]) for x in ss})
        rows = []
        for cid, cname in categories:
            row = [cname]
            for method in names:
                vv = [x["iou"] for x in ss if x["class_id"] == cid and x["method"] == method]
                row.append(fmt(strict_average(vv)))
            rows.append(row)
        b.table(["类别", "我们 R", "OVI", "RayFronts", "NACLIP", "Trident", "ConceptFusion"]+(['OVO'] if e.supplement else []), rows,
                [116] + [383.3 / len(names)] * len(names))
        b.p("同一CC26记录中的语义输出；各方法该类别三seed均值。GT不存在或指标不可用显示N/A；不是用N/A排除零分。附件另含逐类recall、GT点数及实例细项。")

    for title, methods in indoor_sets:
        statistics_page(b, "附录F · 统计区间 / " + title,
                        [(short_method(m), a["aggregate"]) for m, a in methods.items()], IND_KEYS)
    for dataset, gs in groups.items():
        statistics_page(b, "附录F · 统计区间 / " + dataset,
                        [(short_method(g["method"], g["identity"]), {m["metric"]: m for m in g["metrics"]}) for g in gs], OUT_KEYS)
    statistics_page(b, "附录F · SemanticKITTI 10条GT-positive补充区间",
                    [(short_method(g["method"], g["identity"]), {m["metric"]: m for m in g["metrics"]}) for g in supplement if g["dataset"] == "semantickitti"], OUT_KEYS[:5] + OUT_KEYS[9:12])
    statistics_page(b, "附录F · TartanGround四场景区间", list(tg["methods"].items()), ["miou", "fmiou", "accuracy"])

    dev = e.read("outdoor_field_v1/development_complete/scene_wise.json")
    for scene in sorted({x["scene"] for x in dev}):
        b.heading("附录G · 室外开发正/负对照 / " + scene)
        b.p("B7/B18、R、F、对象语言/扩散等开发对照保留，不把未通过门控的方案从历史记录删除。开发已暴露两个序列，不能称其为未见测试。")
        ss = [x for x in dev if x["scene"] == scene and x.get("range") == "all"]
        b.metrics([(short_method(x["method"], x.get("identity")), x["metrics"]) for x in ss], OUT_KEYS,
                  groups=[OUT_KEYS[:5], OUT_KEYS[5:9], OUT_KEYS[9:12], OUT_KEYS[12:]])

    # Capture source documentation/config hashes as well as numeric sources.
    for p in [ROOT / "AGENTS.md", ROOT / "docs/03_严格评测协议.md", ROOT / "docs/10_OVI在线关联与GMMap表征消融.md",
              ROOT / "docs/16_可撤回实例责任解码.md", ROOT / "docs/05_官方结果复现目标.md",
              LATEST / INDOOR / "README.md", LATEST / "indoor_v28_boundary_refresh/README.md",
              LATEST / OUTDOOR / "README.md", LATEST / "outdoor_u7_sam3_daaam_20260922/DAAAM.md",
              LATEST / "scannet_protocol_class_sets_v1/README.md",
              ROOT / "configs/benchmark/ovi_instance_gmm_2048_incremental_v23_prompt_ensemble.json",
              ROOT / "configs/benchmark/ovi_instance_gmm_2048_incremental_v24_fractional_responsibility.json",
              ROOT / "configs/benchmark/ovi_instance_gmm_2048_incremental_v25_responsibility_decoder.json"]:
        e.use(p)
    for p in [INDOOR + "/scene_wise.json", INDOOR + "/manifest.json", "indoor_v28_boundary_refresh/scene_wise.json",
              "indoor_v28_boundary_refresh/timing.json", "indoor_v28_boundary_refresh/manifest.json",
              OUTDOOR + "/completeness.json", OUTDOOR + "/gt_eligibility.json", OUTDOOR + "/no_gt_sequence_predictions.json",
              OUTDOOR + "/execution_history.json", OUTDOOR + "/paired_24_family.json", OUTDOOR + "/manifest.json"]:
        e.use(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=Path("/data/fonts/NotoSansSC-variable.ttf"))
    parser.add_argument("--sensitivity-root", type=Path, default=Path("/runs/outdoor-field-final-reviewed-v2-20260929/strict_ap"))
    parser.add_argument('--supplement',type=Path,help='Finalized report-missing-baselines output')
    parser.add_argument('--odt',action='store_true',help='Also publish editable ODF text document')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    e = Evidence(args.supplement)
    # A variable Noto font defaults to weight 100 in ReportLab; instantiate
    # regular 400 for legible printed Chinese rather than rendering hairlines.
    from fontTools.ttLib import TTFont as FontToolsTTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    font = FontToolsTTFont(str(args.font))
    effective_font = args.font
    if "fvar" in font:
        regular = instantiateVariableFont(font, {"wght": 400}, inplace=True)
        effective_font = args.output_dir / "NotoSansSC-Regular.ttf"
        regular.save(str(effective_font))
    b = Book(e, effective_font)
    make_report(e, b)
    # Full scene/seed/threshold/vocabulary records are embedded losslessly.
    for filename in ("full_cohort.json", "scene_wise.json", "corrections.json"):
        e.use(args.sensitivity_root / filename)
    b.heading("附录H · PDF附件、来源与复现")
    b.p("本PDF除正文表格外，嵌入以下原始证据包（gzip压缩JSON）。使用支持附件的桌面PDF阅读器打开附件面板；部分浏览器内置预览不显示附件。不是在线链接：离线复制本PDF也保留数据。")
    b.p("附件包含全部室内场景/seed、室外20序列×3seed×方法×距离带、原词表/common13、0.5/1/2m阈值、逐类别结果、计时/字节/失败记录及冻结manifest；数值保留原始精度。正文只将同协议主表四舍五入至4位小数。")
    b.p("附件不含RGB-D、检查点、原始点云或秘密凭据；原始预测仍在/runs，路径及哈希在manifest。存储字节/峰值口径不能从附件体积推断。")
    b.p("生成命令：PYTHONPATH=/data/python-deps/report-pdf:src:scripts python scripts/build-indoor-outdoor-results-pdf.py --output-dir <新目录>。依赖ReportLab 4.4.3、pypdf 4.3.1、Pillow及嵌入Noto Sans SC字体。生成不调用GPU、不重跑模型、不变更阈值。")
    attachment_files = []
    for n, (key, path) in enumerate(e.paths.items(), 1):
        if path.suffix.lower() not in (".json", ".md"):
            continue
        if re.search(rb"gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY-----", path.read_bytes()):
            raise ValueError("Refusing potential credential attachment: " + key)
        # ASCII attachment names avoid pypdf4 reader interoperability problems
        # with UTF-16 embedded-file names; original Unicode paths remain indexed.
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", path.name)
        name = "evidence_{:03d}_{}.gz".format(n, safe_name)
        attachment_files.append((name, key, path))
    b.table(["附件名", "来源路径（仓库相对路径或/runs）"], [[n, k] for n, k, p in attachment_files], [158, 341.3])
    draft = args.output_dir / "report-body.pdf"
    odt_metadata=None
    if args.odt:
        from document_odf import write_odt
        odt_path=args.output_dir/'GMMap_室内外技术路线与完整实验指标_补测版.odt'
        odt_metadata=write_odt(odt_path,b.blocks)
        odt_metadata.update(path=odt_path.name,sha256=hashlib.sha256(odt_path.read_bytes()).hexdigest())
    b.build(draft)
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    reader = PdfReader(str(draft))
    writer.clone_document_from_reader(reader)
    for name, key, path in attachment_files:
        writer.add_attachment(name, gzip.compress(path.read_bytes(), mtime=0))
    source_records = [{"path": key, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
                      for key, path in e.paths.items()]
    index = {"schema": "gmmap-evidence-pdf-v1", "date": "2026-09-30", "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip(),
             "attachments": [{"name": n, "source": k} for n, k, p in attachment_files], "sources": source_records,
             "scope": "frozen existing results only; no new experiments; full-cohort missingness preserved"}
    writer.add_attachment("attachment_index.json", json.dumps(index, ensure_ascii=False, indent=2).encode())
    final = args.output_dir / "GMMap_室内外技术路线与完整实验指标_20260930.pdf"
    with final.open("wb") as handle:
        writer.write(handle)
    manifest = dict(index, pdf=str(final.name), pages=len(reader.pages), attachments_count=len(attachment_files) + 1,
                    pdf_bytes=final.stat().st_size, pdf_sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
                    font_sha256=hashlib.sha256(args.font.read_bytes()).hexdigest())
    if odt_metadata:manifest['odt']=odt_metadata
    if args.supplement:manifest['supplement']=str(args.supplement)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("pdf", "pages", "attachments_count", "pdf_bytes", "pdf_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
