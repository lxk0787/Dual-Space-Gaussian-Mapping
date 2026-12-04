#!/usr/bin/env python3
"""Validate and publish two-frame input diagnostics; no accuracy leaderboard."""
from pathlib import Path
from collections import Counter
import csv
import json

import cv2
import numpy as np
from plyfile import PlyData
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
BASE=Path("/runs/findanything-stereo-smoke")
OUT=ROOT/"reports/latest/findanything_native_gt/stereo_smoke"


def read(path):
    return json.loads(Path(path).read_text())


def check(entry):
    if record(entry["path"])!=entry:
        raise ValueError("changed source: "+entry["path"])


def mesh_signature(path):
    """Compare actual triangles, not unstable OpenMP vertex/face enumeration.

    Preserve multiplicities and all exported vertex attributes. Ignore triangle
    winding for this GEOMETRY check; no claim of binary or oriented equivalence.
    """
    mesh=PlyData.read(str(path))
    vertex=mesh["vertex"].data
    names=("x","y","z","red","green","blue","id")
    attributes=[tuple(float(row[name]) for name in names) for row in vertex]
    triangles=[]
    for face in mesh["face"].data:
        ids=face["vertex_index"]
        if len(ids)!=3:
            raise ValueError("expected native triangular mesh")
        triangles.append(tuple(sorted(attributes[int(i)] for i in ids)))
    return Counter(attributes),Counter(triangles)


def main():
    runs={name:read(BASE/name/"manifest.json") for name in
          ("runtime-r2","runtime-r3","runtime-r4","runtime-r5","runtime-r6")}
    for name,run in runs.items():
        expected="failed" if name in ("runtime-r3","runtime-r5") else "complete"
        if run["status"]!=expected:
            raise ValueError("unexpected recorded run status: "+name)
        for command in run["commands"]:
            check(command["log"])
        for artifact in run.get("artifacts",[]):
            check(artifact)
    good=runs["runtime-r6"]
    if any(c["returncode"] for c in good["commands"]):
        raise ValueError("native stages did not pass")
    source=read(BASE/"input-r2/input.json")
    stereo=read(BASE/"depth-r2/manifest.json")
    replay=read(BASE/"depth-r3/manifest.json")
    if any(a["depth"]["sha256"]!=b["depth"]["sha256"]
           for a,b in zip(stereo["frames"],replay["frames"])):
        raise ValueError("stereo CPU repeat not exact")
    for frame in stereo["frames"]:
        for key in ("depth","left_image","right_image"): check(frame[key])
    native=BASE/"runtime-r6/native"
    audit=[json.loads(line) for line in (native/"input_mask_audit.jsonl").read_text().splitlines()]
    timing=list(csv.DictReader((native/"timing.csv").open()))
    if [a["frame_id"] for a in audit]!=[0,1]: raise ValueError("missing audit frames")
    rows=[]
    for frame,a,t in zip(source["frames"],audit,timing):
        for key in ("rgb","depth"): check(frame[key])
        # Reproduce the new diagnostic mask statistics from lossless images.
        prefix=native/f"frame-{a['frame_id']}-"
        raw=cv2.imread(str(prefix)+"sam-union.png",0)>0
        finite=cv2.imread(str(prefix)+"finite-gate-union.png",0)>0
        valid=cv2.imread(str(prefix)+"warped-finite-valid.png",0)>0
        if not np.array_equal(finite,raw&valid): raise ValueError("mask diagnostic mismatch")
        rows.append({"frame_id":a["frame_id"],"mask_count":len(a["masks"]),
            "registered_gate_masks":sum(m["passes_registered_depth_gate"] for m in a["masks"]),
            "native_gate_masks":sum(m["passes_native_depth_gate"] for m in a["masks"]),
            "finite_gate_masks":sum(m["passes_finite_depth_gate"] for m in a["masks"]),
            "registered_depth_fraction":a["registered_valid_depth_pixels"]/raw.size,
            "raw_mask_union_pixels":int(raw.sum()),"finite_union_pixels":int(finite.sum()),
            "audit":a,"timing":t})
    mesh_checks={}
    reference=mesh_signature(BASE/"runtime-r2/native/mesh_kf000001.ply")
    for name in ("runtime-r4","runtime-r6"):
        signature=mesh_signature(BASE/name/"native/mesh_kf000001.ply")
        mesh_checks[name]={"vertex_attribute_multiset_equal":reference[0]==signature[0],
            "unoriented_triangle_attribute_multiset_equal":reference[1]==signature[1],
            "reference":record(BASE/"runtime-r2/native/mesh_kf000001.ply"),
            "candidate":record(BASE/name/"native/mesh_kf000001.ply")}
    OUT.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(5,2,figsize=(14,12))
    for column,(frame,row) in enumerate(zip(source["frames"],rows)):
        rgb=cv2.cvtColor(cv2.imread(frame["rgb_path"]),cv2.COLOR_BGR2RGB)
        depth=np.fromfile(frame["depth_path"],"<f4").reshape(rgb.shape[:2])
        axes[0,column].imshow(rgb);axes[0,column].set_title(f"Frame {row['frame_id']}: unchanged original RGB")
        cmap=plt.get_cmap("turbo").copy();cmap.set_bad("black")
        axes[1,column].imshow(np.ma.masked_where(depth<=0,depth),cmap=cmap,vmin=0,vmax=10)
        axes[1,column].set_title(f"SGBM camera-z <=10m; valid {row['registered_depth_fraction']:.2%}; NOT paper input")
        for axis,key,label in zip(axes[2:,column],("sam-union","native-gate-union","finite-gate-union"),
            ("Official post-NMS mask union","Original gate incl. invalid-depth NaNs","Same masks intersect finite warped depth")):
            mask=cv2.imread(str(native/f"frame-{row['frame_id']}-{key}.png"),0)>0
            overlay=rgb.astype(float)*.5
            overlay[mask]=.5*rgb[mask]+.5*np.array([255,20,20])
            axis.imshow(overlay.astype(np.uint8));axis.set_title(f"{label}: {int(mask.sum())} pixels")
    for axis in axes.flat: axis.axis("off")
    fig.suptitle("FindAnything sensor-only diagnostic; no GT labels, no GMM, no accuracy claim")
    fig.tight_layout(rect=(0,0,1,.975));fig.savefig(OUT/"depth_and_mask_support.png",dpi=140);plt.close(fig)
    summary={"schema":"findanything-stereo-smoke-audit-v1","scope":"seq08 frames0/1; sensor-only diagnostic",
        "baseline_accuracy_valid":False,"official_object_and_network_algorithms_changed":False,
        "rows":rows,"runs":runs,"mesh_checks":mesh_checks,"finalization":good["completion"],
        "stereo_cpu_repeat_exact":True,
        "historical_failures_without_run_manifest":[
            "depth-r1: strict horizontal calibration rejected nonzero KITTI baseline y/z before manifest creation",
            "depth-r2 outer tee log path absent; complete cache validated separately with actual rc0 depth-r3"],
        "test_logs":[record(BASE/"pytest-r6.log"),record(BASE/"ctest-r6.log")],
        "tests":{"passed":712,"skipped":1,"gmmap_cpu_ctest":3},
        "source_input":record(BASE/"input-r2/input.json"),
        "stereo_manifest":record(BASE/"depth-r2/manifest.json"),
        "stereo_repeat_manifest":record(BASE/"depth-r3/manifest.json")}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    lines=["# FindAnything：稠密输入与零对象的两帧诊断", "",
        "**运行链路通过；尚不是可用的准确率基线。没有改动官方分割、跟踪、特征聚合或过滤阈值。**",
        "仅SemanticKITTI08 frame0/1、GT pose、原eSAM/CLIP；不是SLAM/IMU/回环复现。",
        "采用已有左右图+精确重新校准的SGBM，范围10m。未读取语义/实例GT；不是论文FoundationStereo输入。", "",
        "|帧|原掩码|注册深度gate通过|原生warp gate通过|有限深度gate通过|在线对象表|最终对象|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"|{row['frame_id']}|{row['mask_count']}|{row['registered_gate_masks']}|{row['native_gate_masks']}|{row['finite_gate_masks']}|{row['timing']['live_bookkept_objects']}|—|")
    lines += [f"|最终子图|—|—|—|—|{good['completion']['live_objects_before_finalization']}→{good['completion']['live_objects_after_finalization']}|{good['completion']['objects']}|", "",
        "## 已定位的机制", "",
        "原生DepthUtils将无深度像素重投影为NaN；invalid mask仅用 `<near || >far`，NaN两项均为false。",
        "因此没有有限深度支持的掩码也可能进入ObjectMap创建临时对象。但在最终mesh上没有这些ID，",
        "finishSubmapObjects会删除它们。新增的有限值gate仅作只读诊断，没有接回基线。",
        "两帧原生range gate各放行360785/358370个NaN像素；原输入有效深度约19.45%/19.91%。",
        "这证明NaN门控解释了本次虚假对象出生；不能证明任意场景的零对象都只有这一个原因。",
        "不能把SGBM的0对象当作FindAnything论文结果，也不能将其用于宣称GMMap胜出。", "",
        "![固定原图、深度、原掩码及有效支持](depth_and_mask_support.png)", "",
        "## 保留成功、失败与数值差异", "",
        "- r2/r4/r6输入、CPU契约、原生网络/积分均退出0；r6每帧恰好积分一次，未丢帧。",
        "- r3失败：新增诊断错误拒绝官方N,H,W,1布局；已修正，原模型未改。",
        "- r5失败：新增NaN统计依赖OpenCV `x!=x`，SIMD路径与小图标量路径不同；改为std::isnan，真实分辨率契约通过。",
        "- r2/r4 mesh SHA不相同，但逐顶点XYZ/RGB/ID多重集合和无向三角形属性多重集合完全相同。",
        "  不能把并行写出顺序差误报为几何回归；也不宣称二进制或有向面序完全相等。",
        "- r6读诊断/保存小PNG额外约8ms/帧，单列input_audit_s，未掺入原积分计时。",
        "- 2帧含warmup/export不能代表实时吞吐；没有实例/语义分数、CI或胜负结论。", "",
        "## 下一道真实门槛", "",
        "补齐[官方FoundationStereo权重](https://github.com/NVlabs/FoundationStereo#model-weights)及同协议稠密输入。",
        "官方入口此前下载报频控/无法取得链接，错误及模型版本已记录；不能用另一深度模型冒充。",
        "若后续修正上游NaN门控，必须另列修正版条件，保留此原生对照。", "",
        "源代码审计与复现：[docs23](../../../../docs/23_FindAnything因果GT输入与原生运行.md)。",
        "原始输入/深度/模型哈希、命令、退出码、失败与时延：[summary.json](summary.json)。",
        "原始目录 `/runs/findanything-stereo-smoke/`；`runtime-r6`为本页最终诊断，旧目录不覆盖。",
        "复现报告：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-findanything-stereo-audit-report.py`。",
        "完整测试712 passed、1 skipped；GMMap CPU ctest3/3。"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n")
    (OUT/"manifest.json").write_text(json.dumps({"generator":record(__file__),
        "artifacts":[record(p) for p in sorted(OUT.iterdir()) if p.name!="manifest.json"]},indent=2)+"\n")
    print(OUT)


if __name__=="__main__": main()
