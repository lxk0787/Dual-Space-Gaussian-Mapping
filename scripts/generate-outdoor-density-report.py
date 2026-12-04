#!/usr/bin/env python3
"""Validated positive/negative v40-v44 results and frozen error attribution."""
from pathlib import Path
import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/latest/outdoor_v40_v42_density"
RUNS={"v34":Path("/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0"),
      "v40":Path("/runs/semantickitti-v40-density-redecode-dev100"),
      "v41":Path("/runs/semantickitti-v41-partition-density-redecode-dev100"),
      "v42":Path("/runs/semantickitti-v42-support-distribution-redecode-dev100"),
      "v43":Path("/runs/semantickitti-v43-temporal-density-redecode-dev100"),
      "v44":Path("/runs/semantickitti-v44-compact-taper-redecode-dev100")}
CANDIDATES=tuple(name for name in RUNS if name!="v34")
APIS={"v34":Path("/runs/semantickitti-v39-official-subsets/v34-reference")}
APIS.update({name:Path(f"/runs/semantickitti-{name}-official-subset") for name in CANDIDATES})
spec=importlib.util.spec_from_file_location("prior_report",ROOT/"scripts/generate-outdoor-v39-graph-report.py")
prior=importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def four_d_stop_lsq_audit(confusion):
    # Local confusion stores evaluated classes then unknown, pred rows / GT
    # columns. This is a permutation of eval_np.Panoptic4DEval's layout after
    # it zeros ignored-GT columns. The released code counts nonzero unions,
    # including unknown predictions; it does NOT always divide by fixed 19.
    conf=np.asarray(confusion,np.float64)
    if (conf.ndim!=2 or conf.shape[0]!=conf.shape[1] or conf.shape[0]<2
            or np.any(conf<0) or not np.isfinite(conf).all() or np.any(conf[:,-1])):
        raise ValueError("finite evaluated-class confusion with empty unknown-GT column required")
    tp=conf.diagonal();union=conf.sum(0)+conf.sum(1)-tp
    denominator=int(np.count_nonzero(union))
    if not denominator: raise ValueError("empty confusion cannot define LSQ")
    iou=np.divide(tp,union,out=np.zeros_like(tp),where=union>0)
    return {"union_positive_class_count_including_unknown":denominator,
            "unknown_predictions_count_toward_denominator":bool(union[-1]>0),
            "reproduced_raw_four_d_stop_lsq":float(iou.sum()/denominator),
            "fixed_evaluated_class_count":len(tp)-1,
            "fixed_class_lsq_diagnostic":float(iou[:-1].mean())}


def qualitative():
    dataset=SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path("/data/datasets/semantic_kitti"),
        sequence=8,start=0,end=100,max_depth_m=80.,require_images=False))
    g=prior.archive(RUNS["v34"]/"raw_predictions/gmmap_ellipsoids.npz")
    modes=prior.archive(RUNS["v34"]/"maps/gmmap/semantic_local_modes.npz")
    for frame in (0,99):
        scan=dataset.read_scan(frame)
        gt=unpack_panoptic_labels(dataset.read_packed_labels(frame))
        inverse=np.linalg.inv(dataset._world_from_cam0[frame]@dataset._velo_to_cam0)
        rotation,translation=inverse[:3,:3],inverse[:3,3]
        fig,axes=plt.subplots(4,3,figsize=(18,19))
        selected=np.arange(0,len(scan),2)
        for column,name in enumerate(("GT","v34","v42")):
            semantic,identity=gt if name=="GT" else unpack_panoptic_labels(np.fromfile(
                RUNS[name]/f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label",np.uint32))
            for row,(values,label) in enumerate(((identity,"instance IDs; colors not GT-matched"),
                                                 (semantic,"semantic raw IDs"))):
                axes[row,column].scatter(scan[selected,0],scan[selected,1],c=prior.colors(values[selected]),
                    s=.3,linewidths=0,rasterized=True)
                axes[row,column].set_title(f"{name}: {label}")
            if name=="GT":
                for row in (2,3):
                    axes[row,column].text(.5,.5,"GT has no Gaussian primitives",ha="center",transform=axes[row,column].transAxes)
                continue
            means=g["means"]@rotation.T+translation
            for free,color,cap in ((False,"#2878B5",1200),(True,"#999999",600)):
                ids=np.flatnonzero(g["is_free"]==free)
                ids=ids[::max(1,int(np.ceil(len(ids)/cap)))]
                for i in ids:
                    prior.ellipse(axes[2,column],means[i],rotation@g["covariances"][i]@rotation.T,color)
            axes[2,column].set_title("SAME occupied blue / free gray; 2σ subsample")
            ids=np.flatnonzero(modes["states"]==1)
            ids=ids[::max(1,int(np.ceil(len(ids)/1800)))]
            for i in ids:
                u=modes["spatial_mode_covariance_upper"][i]
                covariance=np.array([[u[0],u[1],u[2]],[u[1],u[3],u[4]],[u[2],u[4],u[5]]])
                prior.ellipse(axes[3,column],rotation@modes["spatial_mode_means"][i]+translation,
                    rotation@covariance@rotation.T,prior.colors([modes["class_ids"][i]])[0])
            axes[3,column].set_title("SAME frozen active local modes; 2σ")
        for axis in axes.flat:
            axis.set_xlim(-20,60);axis.set_ylim(-40,40);axis.set_aspect("equal")
            axis.set_xlabel("current LiDAR x: forward [m]");axis.set_ylabel("current LiDAR y: left [m]")
        fig.suptitle(f"Seq08 frame{frame}: fixed endpoints, final map; v42 support distribution, not selected best")
        fig.tight_layout(rect=(0,0,1,.978));fig.savefig(OUT/f"qualitative_frame{frame:06d}.png",dpi=130);plt.close(fig)


def main():
    source=RUNS["v34"]
    original=prior.archive(source/"raw_predictions/gmmap.npz")
    rows,inputs={},{}
    for name,run in RUNS.items():
        manifest=read(run/"manifest.json"); api=read(APIS[name]/"official_api/summary.json")
        api_manifest=read(APIS[name]/"manifest.json")
        if (manifest.get("failures") or manifest["selected_frames"]!=list(range(100))
                or api_manifest["status"]!="complete" or any(c["returncode"] for c in api["commands"])
                or api_manifest["source_run_manifest"]!=record(run/"manifest.json")):
            raise ValueError(f"failed/stale source or official API: {name}")
        metrics=read(run/"scene_metrics.json")["gmmap"]
        brief=prior.semantic_brief(metrics["semantic_official"])
        lsq_audit=four_d_stop_lsq_audit(metrics["semantic_official"]["confusion"])
        if abs(lsq_audit["reproduced_raw_four_d_stop_lsq"]-api["scores"]["four_d_panoptic"]["classification_quality"])>1e-12:
            raise ValueError("4D-StOP LSQ denominator could not be reproduced")
        if abs(brief["fixed19_miou"]-api["scores"]["semantic"]["iou_mean"])>1e-12:
            raise ValueError("official and local semantic mismatch")
        if name!="v34":
            raw=prior.archive(run/"raw_predictions/gmmap.npz")
            if any(not np.array_equal(raw[k],original[k]) for k in ("xyz","instance_ids")):
                raise ValueError("surface or identities changed")
            for row in manifest["frames"]:
                for key in ("prediction","source_prediction"):
                    if record(row[key]["path"])!=row[key]:
                        raise ValueError("frozen scan output changed")
        rows[name]={"semantic":brief,"official_api":api["scores"],"run":str(run),
            "four_d_stop_lsq_audit":lsq_audit,
            "field_build_s":manifest.get("field_build_s"),"field_decode_s":manifest.get("field_decode_s"),
            "density_diagnostics":manifest.get("density_diagnostics"),"all_source_metrics":metrics}
        inputs[name]={k:record(run/k) for k in ("manifest.json","resolved_config.json","scene_metrics.json",
                                               "raw_predictions/gmmap.npz")}
        inputs[name]["official_api"]=record(APIS[name]/"official_api/summary.json")
        inputs[name]["official_manifest"]=record(APIS[name]/"manifest.json")
        inputs[name]["official_commands"]=api["commands"]
        inputs[name]["packed_predictions"]=[record(run/f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label")
                                            for frame in range(100)]
    error_path=Path("/runs/semantickitti-v34-surface-error-audit-dev100/audit.json")
    errors=read(error_path)
    if errors["status"]!="complete" or len(errors["frames"])!=100:
        raise ValueError("error attribution not complete")
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/"surface_error_attribution.json",errors)
    write(OUT/"scene_wise.json",{"scope":"SemanticKITTI08 frames0..99 seed0 only; frozen surface decoder experiment",
        "cases":rows,"failures":[],"unchanged_geometry_and_identity":True,
        "decision":"do not promote v40/v41/v42/v43/v44: fixed19 mIoU regresses against frozen source",
        "reference_instance_category_agnostic":rows["v34"]["all_source_metrics"]["instance_official_category_agnostic_scan_macro"],
        "instance_note":"IDs and distances identical by exact checks; class-agnostic geometry unchanged, not remeasured improvement"})
    differences={name:{key:rows[name]["semantic"][key]-rows["v34"]["semantic"][key]
        for key in ("fixed19_miou","fmiou","accuracy_all_valid_gt","unlabeled")} for name in CANDIDATES}
    write(OUT/"aggregate.json",{"scene_count":1,"seed_count":1,"paired_development_changes":differences,
        "scene_std":None,"seed_std":None,"scene_bootstrap_95_ci":None,
        "reason":"one sequence/seed; correlated frames are not independent scenes","promoted":False})
    y=np.arange(19)
    fig,axes=plt.subplots(1,2,figsize=(16,8))
    for offset,(name,row) in zip(np.linspace(-.32,.32,len(rows)),rows.items()):
        axes[0].barh(y+offset,row["semantic"]["class_iou"],height=.12,label=name)
    for offset,name in zip(np.linspace(-.3,.3,len(CANDIDATES)),CANDIDATES):
        axes[1].barh(y+offset,np.array(rows[name]["semantic"]["class_iou"])-rows["v34"]["semantic"]["class_iou"],height=.14,label=name)
    for axis in axes:
        axis.set_yticks(y,OFFICIAL_CLASS_NAMES[1:]);axis.invert_yaxis();axis.legend();axis.grid(axis="x",alpha=.15)
    axes[0].set_xlabel("Full-scan class IoU");axes[1].set_xlabel("Delta from same frozen v34 map");axes[1].axvline(0,color="black",lw=.5)
    fig.tight_layout();fig.savefig(OUT/"class_iou_and_deltas.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,8))
    palettes=("#4daf4a","#999999","#ff9900","#e41a1c")
    for axis,key,title in zip(axes,("full_scan_counts","input_correct_counts"),
        ("All valid full-scan GT","Only visible input-CORRECT points (GT diagnostic)")):
        counts=np.array(errors[key]);fractions=counts/np.maximum(counts.sum(axis=1,keepdims=True),1)
        left=np.zeros(19)
        for i,(category,color) in enumerate(zip(errors["categories"],palettes)):
            axis.barh(y,fractions[:,i],left=left,label=category,color=color);left+=fractions[:,i]
        axis.set_yticks(y,OFFICIAL_CLASS_NAMES[1:]);axis.invert_yaxis();axis.set_xlim(0,1);axis.set_title(title)
    axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.05),fontsize=8)
    fig.tight_layout();fig.savefig(OUT/"error_sources.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    names=CANDIDATES
    build=[rows[n]["field_build_s"] for n in names];decode=[rows[n]["field_decode_s"] for n in names]
    axes[0].bar(names,build,label="build");axes[0].bar(names,decode,bottom=build,label="decode");axes[0].legend()
    axes[0].set_title("One final 29,884-point surface, CPU seconds; NOT FPS")
    axes[1].bar(names,[rows[n]["density_diagnostics"]["changed"] for n in names]);axes[1].set_title("Relabelled surface samples; identity unchanged")
    fig.tight_layout();fig.savefig(OUT/"decode_cost.png",dpi=150);plt.close(fig)
    qualitative()
    lines=["# 室外 v40–v44：连续证据解码及真实错误分解", "",
        "**本轮实现/测试/官方子集评估完成，但五个候选均未通过宏mIoU门控，不替换默认方案。**",
        "目录沿用v40_v42名称；追加v43时间折扣及v44紧支撑渐消，之前负结果保留。",
        "仅SemanticKITTI08前100帧seed0开发。复用同一v34地图/前端缓存，不重新积分。",
        "全部XYZ、instance ID及投影距离逐点不变；改动只在表面语义解码。不是在线追踪改进。", "",
        "|方案|官方fixed19 mIoU|f-mIoU|全有效GT accuracy|官方API accuracy|PQ|LSTQ|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name,row in rows.items():
        s=row["semantic"];a=row["official_api"]
        values=[s["fixed19_miou"],s["fmiou"],s["accuracy_all_valid_gt"],a["semantic"]["accuracy_mean"],a["panoptic"]["pq_mean"],a["four_d_panoptic"]["lstq"]]
        lines.append("|"+name+"|"+"|".join(f"{v:.6f}" for v in values)+"|")
    lines += ["", "既有匹配80m RayFronts语义后端适配器：fixed19 mIoU=.154881、f-mIoU=.362054。",
        "这是已运行的语义适配基线，不冒充FindAnything/RayFronts完整原生系统复现或原生实例输出。",
        "官方API accuracy排除unknown预测分母；全有效GT accuracy包含，二者不可混称。",
        "表中LSTQ是未修改的4D-StOP原生输出：其LSQ按union非零类别数（含unknown预测）取平均，",
        "并非固定19类。v34的分母18，v40–v43为19，v44为20；各分母已从同一混淆矩阵独立复现，",
        "scene_wise.json同时保留原LSQ与fixed19诊断。不能把原LSTQ变化全归因于身份变化，AQ保持相同。",
        "所有API真实运行semantic/PQ/4D-StOP LSTQ、无点数截断。1序列1seed不虚构scene CI或显著性。", "",
        "## 为什么不能只看有利的指标", "",
        "v40/v41/v42交通标志IoU约从.103升至.180，road/sidewalk也改善，但自行车从.227跌到.061–.078。",
        "f-mIoU/accuracy偏向点数多的结构类，宏mIoU仍下降。v41虽PQ提高，但仍不是整体通过。",
        "中心最近的实例并不代表整个宽kernel属于该实例；v42改为支持分布后仍未恢复小物体。",
        "v43仅沿用原模式解码的更新次数折扣，mIoU=.146891、自行车IoU=.109221，仍未恢复v34。",
        "v44只替换为S-BKI形状的紧支撑语义核，保持原σ、质量、协方差、margin；宏mIoU降至.136469，不采用。",
        "它不是缩小native几何Gaussian，也不是S-BKI原生地图复现。单纯收紧语义作用范围仍不足。",
        "因此重复观测质量过大也不是充分解释；并未在这些解码实验中修改前端或在线身份。",
        "因此不能再把误差单独归因于top-1解码；需进一步分解局部观测质量、跨帧矩合并与类证据质量。",
        "代码还显示field使用原始semantic_table，而原surface保留context graph/region/native-parent支持政策；",
        "当前解码未逐项复现这套导出政策，下一项先做证据来源一致性门控，不再按类别堆保护阈值。",
        "这些KDE后验不是真正校准的语义置信度，几何密度高也不等于类别正确。", "",
        "![逐类别与差值](class_iou_and_deltas.png)", "",
        "## 冻结v34的错误来源", "",
        "全有效GT：44.83%正确，35.93%在.5m内无导出样本，4.55%已有正确类别近邻却被其他类别抢走，14.69%附近无正确类别支持。",
        "只看二维已判对、最终地图却判错的点：40.44%无样本、49.32%类别支持竞争、10.25%无正确类别支持。",
        "GT只做诊断，不能把oracle分类用回解码。无样本不证明native连续几何缺失，采样/范围/语义支持也会造成它。",
        "![错误来源](error_sources.png)", "",
        "## 性能、身份与存储边界", "",
        "一次最终表面field build+decode约.14–.22s，7,161个kernel；不是每帧完整在线时延。",
        "kernel数组873,642B、临时分数矩阵3,825,152B，不复制SigLIP/CLIP特征。native地图与对象语言bank未改。",
        "已有实例ID保持一致，所以类别无关实例分割没有增益；PQ/LSTQ变化来自语义端，不写成AP或tracking提升。",
        "![一次解码成本](decode_cost.png)", "",
        "## 固定端点定性图", "",
        "固定frame0/99，保留GT、v34与支持分布候选v42的图，不根据成功/失败挑帧。",
        "第三行occupied/free；第四行active local modes。几何/模式完全相同，区别只有语义标签解码。",
        "坐标为LiDAR x向前/y向左，不翻转轴；负y表示右侧。实例颜色未匹配GT，不能仅凭颜色判merge。",
        "![frame0](qualitative_frame000000.png)", "![frame99](qualitative_frame000099.png)", "",
        "[实现/公式/顺序登记](../../../docs/24_室外表面证据竞争解码.md)；[逐场景JSON](scene_wise.json)；[统计边界](aggregate.json)。",
        "复现：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-outdoor-density-report.py`。",
        "原始逐帧预测、resolved config与运行manifest全部在上表JSON所列`/runs`，不提交大产物。"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    write(OUT/"manifest.json",{"generator":record(__file__),"helper":record(ROOT/"scripts/generate-outdoor-v39-graph-report.py"),
        "inputs":inputs,"error_audit":record(error_path),"artifacts":[record(p) for p in sorted(OUT.iterdir()) if p.name!="manifest.json"],
        "failures":[]})
    print(OUT)


if __name__=="__main__":main()
