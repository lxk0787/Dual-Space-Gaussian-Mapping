#!/usr/bin/env python3
"""Validate/publish matched development results and native baseline failures."""
import csv
import json
from pathlib import Path
import pstats
import shutil

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, SurfaceScanProjector, remap_official
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/latest/outdoor_common_native_findanything_v1"
COMMON=Path("/runs/outdoor-common-dev100-r3")
FIND=Path("/runs/findanything-foundation-dev100")
BEFORE=Path("/runs/semantickitti-v46-dev100-profile/seq08/seed-0")
AFTER=Path("/runs/semantickitti-v46-short-parent-dev100/seq08/seed-0")
CONTROL=Path("/runs/semantickitti-v46-committed-support-dev100/seq08/seed-0")


def read(p):return json.loads(Path(p).read_text())


def write(p,value):Path(p).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def summary_time(values):
    a=np.asarray(values,float)
    return dict(n=len(a),mean=float(a.mean()),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)))


def verify_state():
    rows=[]
    for a in sorted(BEFORE.glob("maps/gmmap/*.npz"))+sorted(BEFORE.glob("raw_predictions/*.npz")):
        b=AFTER/a.relative_to(BEFORE)
        with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
            equal=x.files==y.files and all(np.array_equal(x[k],y[k],equal_nan=True) if x[k].dtype.kind in "fc" else np.array_equal(x[k],y[k]) for k in x.files)
        rows.append(dict(relative_path=str(a.relative_to(BEFORE)),arrays_exact=bool(equal),before=record(a),after=record(b)))
    native_equal=record(BEFORE/"maps/gmmap/map.gmmap")["sha256"]==record(AFTER/"maps/gmmap/map.gmmap")["sha256"]
    if not native_equal or not all(r["arrays_exact"] for r in rows):raise ValueError("performance change altered persistent state")
    return dict(native_map_binary_exact=native_equal,npz_arrays=rows,
        profiling_reference=record(BEFORE/"manifest.json"),candidate=record(AFTER/"manifest.json"))


def main():
    manifest=read(COMMON/"manifest.json")
    if manifest["status"]!="complete" or manifest["frames"]!=100:raise ValueError("incomplete common comparison")
    aggregate=read(COMMON/"aggregate.json")
    methods=("gmmap_v46","rayfronts_80m","findanything_native_80m")
    rows={m:aggregate[f"{m}/native19/radius-0.5m"] for m in methods}
    native=read(FIND/"runtime-80m-r2/manifest.json")
    if native["status"]!="complete" or native["completion"]["selected_frames"]!=100:raise ValueError("native failure")
    depth=read(FIND/"depth-r1/manifest.json")
    if depth["status"]!="complete" or depth["selected_frames"]!=list(range(100)):raise ValueError("depth failure")
    timing=list(csv.DictReader((FIND/"runtime-80m-r2/native/timing.csv").open()))
    if [int(r["frame_id"]) for r in timing]!=list(range(100)):raise ValueError("missing runtime frames")
    exact=verify_state()
    OUT.mkdir(parents=True,exist_ok=True)
    timings={"foundation_inference_only":summary_time([r["inference_s"] for r in depth["frames"]]),
        "findanything_native_network":summary_time([r["network_s"] for r in timing]),
        "findanything_native_integration":summary_time([r["integration_s"] for r in timing]),
        "findanything_network_integration_sum":summary_time([r["latency_s"] for r in timing]),
        "sum_depth_inference_native_latency_not_full_e2e":summary_time([float(r["latency_s"])+d["inference_s"] for r,d in zip(timing,depth["frames"])]),
        "gmmap_historical_unprofiled":summary_time([r["gmmap_integration_s"] for r in read(CONTROL/"frame_timing.json")]),
        "gmmap_profiled_reference_not_latency_baseline":summary_time([r["gmmap_integration_s"] for r in read(BEFORE/"frame_timing.json")]),
        "gmmap_short_parent_unprofiled":summary_time([r["gmmap_integration_s"] for r in read(AFTER/"frame_timing.json")])}
    failures=[dict(path="/runs/findanything-foundation-smoke/depth-r1",reason="OmegaConf ListConfig JSON serialization; stale running manifest, actual traceback retained"),
        dict(path="/runs/findanything-foundation-smoke/runtime-r1",reason="OpenCV 4.2 rejects null in inlined model training metadata"),
        dict(path="/runs/findanything-foundation-dev100/runtime-80m-r1",reason="CPU contract expected exactly 2 frames; separated 2-frame contract from complete 100-frame run"),
        dict(path="/runs/findanything-foundation-smoke/runtime-r2",reason="10m two-frame integration exits0 but final objects0; not a valid paper accuracy result"),
        dict(path="/runs/outdoor-common-dev100-r1",reason="operator interrupted repeated NN sensitivity work; partial results retained with interruption.json"),
        dict(path="/runs/outdoor-common-dev100-r2",reason="completed but superseded: cached distance must retain float64 for exact radius comparisons; label hash dtype canonicalized, r3 re-evaluates all100 frames"),
        dict(path="/runs/outdoor-common-kitti360-query-smoke-r1",reason="frame0 no GT window, frame11 no pose; frame22 query succeeds; not a complete KITTI-360 comparison")]
    # Cache change must preserve the already generated overlap metrics exactly.
    compared=0
    for old in sorted(Path("/runs/outdoor-common-dev100-r1/frame_metrics").glob("*.json")):
        new=COMMON/"frame_metrics"/old.name
        if new.exists():
            a,b=read(old),read(new)
            for key in ("scopes","query_packet_sha256","prediction_alignment"):
                if a[key]!=b[key]:raise ValueError("query-cache changed metric: "+old.name)
            compared+=1
    full=read(FIND/"fullscan-evaluation-r1/metrics.json")
    full["semantic_official"]["miou_fixed19"]=float(np.mean(full["semantic_official"]["class_iou"]))
    result=dict(scope="seq08 100 frames seed0 development, retrospective not causal",target_achieved=False,
        primary_rows=rows,all_radius_and_taxonomy=aggregate,findanything_fullscan=full,
        timings=timings,performance_state_equivalence=exact,query_cache_overlap_rows_exact=compared,
        native_completion=native["completion"],failures=failures,
        missing_baselines=manifest["missing_baselines"],scene_bootstrap_ci=None,seed_std=None,
        feature_code_audit="Original VLProcessor normalizes HWC feature array along dimension1 (width), not last feature dimension; do not attribute performance solely to representation before auditing this behavior. No core code fix applied.")
    write(OUT/"scene_wise.json",result)
    write(OUT/"aggregate.json",aggregate)
    fig,ax=plt.subplots(figsize=(14,7));x=np.arange(19)
    for j,m in enumerate(methods):ax.bar(x+(j-1)*.25,rows[m]["all"]["semantic"]["class_iou"],.25,label=m)
    ax.set_xticks(x,OFFICIAL_CLASS_NAMES[1:],rotation=60,ha="right");ax.set_ylabel("IoU; same observed/static LiDAR queries")
    ax.legend();ax.set_title("seq08 0–99, seed0; fixed19 retrospective diagnostic; all classes retained")
    fig.tight_layout();fig.savefig(OUT/"per_class_iou.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    ranges=("0-10m","10-20m","20-40m","40-80m")
    for m in methods:
        for ax,key in zip(axes,("miou_fixed_taxonomy","frequency_weighted_iou")):
            ax.plot(ranges,[rows[m][r]["semantic"][key] for r in ranges],marker="o",label=m);ax.set_title(key)
    axes[0].legend(fontsize=8);fig.suptitle("Native19, nearest surface <=0.5m; all range bands shown")
    fig.tight_layout();fig.savefig(OUT/"range_curves.png",dpi=150);plt.close(fig)
    dataset=SemanticKittiDataset(SemanticKittiDatasetConfig(Path("/data/datasets/semantic_kitti"),sequence=8,start=0,end=100,max_depth_m=80.))
    projectors={}
    for method in methods:
        with np.load(manifest["method_sources"][method]["path"],allow_pickle=False) as data:
            ids=data["instance_ids"] if "instance_ids" in data else np.zeros(len(data["xyz"]),np.uint32)
            projectors[method]=SurfaceScanProjector(data["xyz"],data["labels"],ids)
    fig,axes=plt.subplots(2,4,figsize=(17,6))
    colors=plt.get_cmap("tab20")(np.arange(20));colors[0]=[0.,0.,0.,1.]
    for row,frame in enumerate((0,99)):
        with np.load(COMMON/f"queries/{frame:06d}.npz",allow_pickle=False) as q:
            gt=remap_official(q["gt_semantic_raw"])
            mask=q["observed_mask"]&q["static_mask"]&(q["ranges_m"]<=80)&(gt>0)
            predictions={"GT":gt}
            for method in methods:predictions[method]=remap_official(projectors[method].project(q["query_xyz"],max_distance_m=.5)[0])
        camera=dataset.scan_camera_points(dataset.read_scan(frame))[mask]
        u=dataset.intrinsics[0,0]*camera[:,0]/camera[:,2]+dataset.intrinsics[0,2]
        v=dataset.intrinsics[1,1]*camera[:,1]/camera[:,2]+dataset.intrinsics[1,2]
        rgb=cv2.cvtColor(cv2.imread(str(dataset.image_path(frame))),cv2.COLOR_BGR2RGB)
        for ax,(name,labels) in zip(axes[row],predictions.items()):
            ax.imshow((rgb*.35).astype(np.uint8));ax.scatter(u,v,c=colors[labels[mask]],s=1,linewidths=0)
            ax.set_title(f"frame {frame}: {name}",fontsize=10);ax.set_xlim(0,rgb.shape[1]);ax.set_ylim(rgb.shape[0],0);ax.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=colors[i],label=OFFICIAL_CLASS_NAMES[i]) for i in range(20)],loc="lower center",ncol=7,fontsize=8)
    fig.suptitle("Same static observable LiDAR returns; unknown prediction shown black, never removed")
    fig.tight_layout(rect=(0,.16,1,.94));fig.savefig(OUT/"qualitative_gt_and_methods.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,5))
    ax.plot([r["gmmap_integration_s"] for r in read(AFTER/"frame_timing.json")],label="GMMap integration (cached frontend, not e2e)")
    ax.plot([float(r["latency_s"])+d["inference_s"] for r,d in zip(timing,depth["frames"])],label="FindAnything native + depth inference (not complete e2e)")
    ax.axhline(.1,color="red",linestyle="--",label="10Hz budget");ax.set_xlabel("Selected frame");ax.set_ylabel("seconds")
    ax.legend();fig.tight_layout();fig.savefig(OUT/"timing_curves.png",dpi=150);plt.close(fig)
    source=ROOT/"reports/latest/outdoor_v46_committed_support/occupied_free_and_local_modes.png"
    shutil.copy2(source,OUT/"occupied_free_and_local_modes.png")
    lines=["# 室外统一查询与原生 FindAnything：首个100帧开发对比", "",
        "**后续审计更新：本页 FindAnything native-size 输入未满足发布 eSAM 固定提示网格的尺寸契约；仅保留为历史诊断，不能据此宣称超越。修正输入后的结果见 [v47/v48](../outdoor_canonical_esam_v47_v48/README.md)。**", "",
        "2026-09-12。**未达成‘室外全面远超、基本实时’；不将本页适配结果冒充论文复现或最终主表。**",
        "SemanticKITTI08，0–99帧、seed0；三方均为最终地图回投历史扫描。真值查询、静态mask、0.5m最近邻、完整19类相同。",
        "系统比较允许各自前端：GMMap/RayFronts用LiDAR，FindAnything用原生eSAM/CLIP和用户上传的FoundationStereo。不是同深度表征消融。",
        "语义主表采用当前LiDAR的相机z-buffer深度一致可见点；不依赖任何方法预测来筛点。完整扫描附表另列。", "",
        "|方法|fixed19 mIoU|f-mIoU|mAcc|OA|unknown|instance mIoU|F1@25|F1@50|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in methods:
        s=rows[m]["all"]["semantic"];i=rows[m]["all"]["instance"]
        ins="—|—|—" if i is None else f"{i['matched_instance_miou']:.4f}|{i['metrics']['one_to_one_f1_25']:.4f}|{i['metrics']['one_to_one_f1_50']:.4f}"
        lines.append(f"|{m}|{s['miou_fixed_taxonomy']:.4f}|{s['frequency_weighted_iou']:.4f}|{s['mean_accuracy']:.4f}|{s['accuracy']:.4f}|{s['unknown_prediction_fraction']:.4f}|{ins}|")
    lines += ["", "实例为无语义门控的一对一分区诊断，F1不是AP。mIoU在68个存在GT实例的帧上平均；F1均值保留全部100帧，另32帧无GT实例，不混淆分母。RayFronts无原生实例ID，标记缺失，不填零。",
        "mAcc采用统一内核的GT-present类平均，JSON保留完整混淆矩阵及固定19类mIoU；后续论文须同时声明分母。", "",
        "## 对当前方案真正有用的诊断", "",
        "我方mIoU与RayFronts接近，但不是全面领先；f-mIoU优势主要来自点数多的road/terrain等。",
        "可见点上仍落后：traffic-sign约.210/.471、person约.128/.348、car约.312/.460、vegetation约.223/.362（我方/RayFronts）。",
        "优势：terrain约.551/0、bicycle约.354/.041、road约.800/.762、building约.509/.479。不能只报加权指标掩盖小类损失。",
        "此前输入→地图审计已显示vegetation/sign有正确证据在地图阶段丢失；parking/trunk等输入已接近零，需分别处理前端与后端，不能只统一缩小椭球。", "",
        "![逐类](per_class_iou.png)", "![远近](range_curves.png)", "![同一真值点定性对照](qualitative_gt_and_methods.png)", "",
        "## FindAnything：已运行，但仍不宜据此宣称超越论文", "",
        "100帧完成，210个最终对象、无异步丢帧。几何/跟踪/对象特征仍为原生实现，只做GT RGB-D同步输入适配。",
        f"完整LiDAR扫描附表：fixed19 mIoU={full['semantic_official']['miou_fixed19']:.6f}，f-mIoU={full['semantic_official']['frequency_weighted_iou']:.6f}；这不是论文10m裁剪任务。",
        "两帧10m条件最终对象为0，80m有8个；整个100帧10m重建附协议内GT thing points=0，所以不能用该片段验证论文实例能力。",
        "原始VLProcessor将HWC特征沿dim=1归一化，实际是宽度轴；这与按语言特征维归一化不同，需审计影响。没有擅自改基线、更没有把低分解释为论文方法固有缺陷。",
        "公开SemanticKITTI sequence manifest/评测适配仍未提供；这里使用原模型的本地固定19类文本模板。软件为LibTorch2.1.1/CUDA12.1，FoundationStereo在已有Py3.11/Torch2.5.1环境运行，与作者Torch2.4.1版本有差异。", "",
        "## 性能工程：完成了什么、还差什么", "",
        "cProfile显示100帧integrate累计41.0s（含profiling额外成本），local-mode更新18.7s、lineage消费6.4s；不是只看GPU利用率就能解决。",
        "新增短parent索引路径：只有少量局部mode时直接检查同一空间网格键，否则保留旧网格查询；候选集、排序、计数全部相同。",
        "100帧优化前后native二进制地图、全部NPZ持久数组和原始预测严格一致。1100-mode/300k-point微测约.516→.509s，仅小幅变化，不宣称显著加速。",
        f"未剖析历史积分均值{timings['gmmap_historical_unprofiled']['mean']:.4f}s，新运行{timings['gmmap_short_parent_unprofiled']['mean']:.4f}s；不是受控重复统计，不据此给确定加速比。",
        "仍需减少局部mode的Python匹配/线性代数调用与逐事件迁移开销，保留可撤回证据；不能删除自由空间或语言bank来伪造同功能实时结果。",
        "统一评测索引按查询内容缓存，三半径/两词表不重复搜索；重跑前后所有重叠帧指标精确一致。", "",
        "![计时](timing_curves.png)", "",
        "## 椭球及复现", "",
        "下面复用已验证v46椭球图；本轮仅索引加速，地图数组未变。上行occupied/free、下行局部mode；KITTI-360与SemanticKITTI坐标显示均按标定，无倒置截图。",
        "![几何与局部支撑](occupied_free_and_local_modes.png)", "",
        "KITTI-360新query入口：frame22成功；frame0无GT窗口、frame11无pose，失败均保存。它仍不是KITTI-360统一全基线表，dynamic PLY点数尚未枚举，不称静态/动态完整审计。",
        "没有重跑全公开序列。OVI/NACLIP匹配seq08片段、逐时刻因果表、三seeds/独立序列CI与完整含语言bank内存对比仍缺失。", "",
        "完整来源、失败、计时、逐类/范围/半径/词表数据：[scene_wise.json](scene_wise.json)；原始逐帧JSON与query packet位于`/runs/outdoor-common-dev100-r3/`。",
        "复现命令及环境见`docs/27_室外统一查询与FindAnything开发验证.md`。752 Python测试通过，1 GPU-opt-in跳过；GMMap CPU ctest3/3。",
        "源码依据：[FindAnything官方代码](https://github.com/ethz-mrl/OKVIS2-X)、[FoundationStereo官方代码](https://github.com/NVlabs/FoundationStereo)。"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    write(OUT/"manifest.json",dict(generator=record(__file__),source_common=record(COMMON/"manifest.json"),
        source_native=record(FIND/"runtime-80m-r2/manifest.json"),source_depth=record(FIND/"depth-r1/manifest.json"),
        reused_ellipsoid_figure=record(source),artifacts=[record(p) for p in sorted(OUT.iterdir()) if p.name!="manifest.json"]))
    print(OUT)


if __name__=="__main__":main()
