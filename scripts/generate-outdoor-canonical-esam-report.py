#!/usr/bin/env python3
"""Publish every canonical-input development result; no winner selection."""
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, SurfaceScanProjector, remap_official
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/outdoor_canonical_esam_v47_v48"
COMMON = Path("/runs/outdoor-common-canonical-dev100-r2")
FIND = Path("/runs/findanything-foundation-dev100")
RUNS = {name: Path(f"/runs/semantickitti-{suffix}-dev100/seq08/seed-0")
        for name, suffix in (("v46", "v46-committed-support"),
                             ("v47", "v47-canonical-esam"),
                             ("v48", "v48-canonical-language"))}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def timing(values):
    a = np.asarray(values, float)
    return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)), n=len(a))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = read(COMMON / "manifest.json")
    assert source["status"] == "complete" and source["frames"] == 100
    aggregate = read(COMMON / "aggregate.json")
    metrics, rows, times, equality = {}, {}, {}, {}
    for name, path in RUNS.items():
        assert read(path / "manifest.json")["selected_frames"] == list(range(100))
        m = read(path / "scene_metrics.json")["gmmap"]
        metrics[name] = m
        s, i = m["semantic_official"], m["instance_official_category_agnostic_scan_macro"]
        rows[name] = dict(semantic_miou_fixed19=float(np.mean(s["class_iou"])),
                         frequency_weighted_iou=s["frequency_weighted_iou"],
                         mean_accuracy=s["mean_accuracy"], instance=i,
                         serialized=m["serialized"], memory=m["memory"])
        ft = read(path / "frame_timing.json")
        assert [r["frame_id"] for r in ft] == list(range(100))
        times[name] = {k: timing([r[k] for r in ft if k in r]) for k in
                       ("gmmap_integration_s", "online_instance_s", "segmentation_s")}
        # Geometry equivalence is separate from changed tracking/semantic state.
        native = path / "maps/gmmap/map.gmmap"
        equality[name] = dict(native_geometry_exact_v46=native.read_bytes() ==
                             (RUNS["v46"] / "maps/gmmap/map.gmmap").read_bytes())
        assert equality[name]["native_geometry_exact_v46"]
        if name == "v47":
            for npz in sorted((RUNS["v46"] / "maps/gmmap").glob("*.npz")):
                with np.load(npz) as a, np.load(path / "maps/gmmap" / npz.name) as b:
                    exact = a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
                equality[name][npz.name] = bool(exact)
                assert exact, npz.name
    native = read(FIND / "runtime-canonical-80m-r1/manifest.json")
    assert native["status"] == "complete" and native["completion"]["selected_frames"] == 100
    nt = list(csv.DictReader((FIND / "runtime-canonical-80m-r1/native/timing.csv").open()))
    assert [int(r["frame_id"]) for r in nt] == list(range(100))
    depth = read(FIND / "depth-r1/manifest.json")
    times["findanything_network_integration"] = timing([float(r["latency_s"]) for r in nt])
    times["foundation_stereo_inference"] = timing([r["inference_s"] for r in depth["frames"]])
    full_find = read(FIND / "fullscan-canonical-evaluation-r1/metrics.json")
    fail = [dict(path="/runs/outdoor-common-canonical-dev100-r1", reason="strict loader rejected 2 orphan CSV object IDs; retained failed run"),
            dict(path="/runs/findanything-canonical-network-build-r1.log", reason="CPU synthetic test used incorrect resize area expectation; corrected test to OpenCV reference and reran")]
    result = dict(scope="SemanticKITTI08 0:100:1 seed0 development; retrospective final map", target_achieved=False,
                  promotion="no new overall winner; preserve v46 and both explicit input ablations",
                  fullscan_rows=rows, fullscan_complete_metrics=metrics,
                  common_observed_static=aggregate, findanything_fullscan=full_find,
                  timing=times, native_geometry_and_v47_state_checks=equality,
                  findanything_completion=native["completion"],
                  orphan_object_ids=source["findanything_orphan_csv_objects"],
                  failures=fail, seed_std=None, scene_bootstrap_95ci=None,
                  missing="OVI/NACLIP matched prefix, full sequences, independent scene CI, causal snapshot series, end-to-end deadline measurement")
    write(OUT / "scene_wise.json", result)
    write(OUT / "aggregate.json", aggregate)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for key in ("semantic_miou_fixed19", "frequency_weighted_iou"):
        axes[0].plot(list(rows), [r[key] for r in rows.values()], marker="o", label=key)
    for key in ("matched_instance_miou", "one_to_one_f1_25", "one_to_one_f1_50", "one_to_one_f1_75"):
        axes[1].plot(list(rows), [r["instance"][key] for r in rows.values()], marker="o", label=key)
    for ax in axes:
        ax.legend(fontsize=8); ax.set_ylim(0, .75)
    fig.suptitle("Full LiDAR scan / 19 classes; 100-frame development, not AP")
    fig.tight_layout(); fig.savefig(OUT / "fullscan_ablation.png", dpi=160); plt.close(fig)
    methods = ("gmmap_v47", "rayfronts_80m", "findanything_canonical_80m")
    fig, ax = plt.subplots(figsize=(15, 5)); x = np.arange(19)
    for j, method in enumerate(methods):
        s = aggregate[f"{method}/native19/radius-0.5m"]["all"]["semantic"]
        ax.bar(x + (j-1)*.25, s["class_iou"], .25, label=method)
    ax.set_xticks(x, OFFICIAL_CLASS_NAMES[1:], rotation=55, ha="right"); ax.legend()
    ax.set_title("Same static visible GT points; complete19 denominator; unknown retained")
    fig.tight_layout(); fig.savefig(OUT / "common_per_class.png", dpi=160); plt.close(fig)
    # Render precisely the same query subset for GT and every method.
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        Path("/data/datasets/semantic_kitti"), sequence=8, start=0, end=100, max_depth_m=80.))
    projectors = {}
    for method in methods:
        with np.load(source["method_sources"][method]["path"]) as a:
            projectors[method] = SurfaceScanProjector(a["xyz"], a["labels"],
                a["instance_ids"] if "instance_ids" in a else np.zeros(len(a["xyz"]), np.uint32))
    colors = plt.get_cmap("tab20")(np.arange(20)); colors[0] = [0., 0., 0., 1.]
    fig, axes = plt.subplots(2, 4, figsize=(17, 6))
    for row, frame in enumerate((0, 99)):
        with np.load(COMMON / f"queries/{frame:06d}.npz") as q:
            gt = remap_official(q["gt_semantic_raw"])
            mask = q["observed_mask"] & q["static_mask"] & (q["ranges_m"] <= 80) & (gt > 0)
            predictions = {"GT": gt}
            predictions.update({m: remap_official(p.project(q["query_xyz"], max_distance_m=.5)[0])
                                for m, p in projectors.items()})
        camera = dataset.scan_camera_points(dataset.read_scan(frame))[mask]
        u = dataset.intrinsics[0, 0] * camera[:, 0] / camera[:, 2] + dataset.intrinsics[0, 2]
        v = dataset.intrinsics[1, 1] * camera[:, 1] / camera[:, 2] + dataset.intrinsics[1, 2]
        rgb = cv2.cvtColor(cv2.imread(str(dataset.image_path(frame))), cv2.COLOR_BGR2RGB)
        for ax, (name, labels) in zip(axes[row], predictions.items()):
            ax.imshow((rgb * .35).astype(np.uint8))
            ax.scatter(u, v, c=colors[labels[mask]], s=1, linewidths=0)
            ax.set_title(f"frame {frame}: {name}", fontsize=9)
            ax.set_xlim(0, rgb.shape[1]); ax.set_ylim(rgb.shape[0], 0); ax.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=colors[i], label=OFFICIAL_CLASS_NAMES[i]) for i in range(20)],
               loc="lower center", ncol=7, fontsize=8)
    fig.suptitle("Same observable static GT returns; unknown retained in black; canonical-input FindAnything")
    fig.tight_layout(rect=(0, .16, 1, .94))
    fig.savefig(OUT / "qualitative_gt_methods.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (title, count, scale) in zip(axes, (("Original 8x8 / traced 640x480", 8, 1), ("Fast 6x6 / traced 320x240", 6, .5))):
        x, y = np.meshgrid(np.arange(count)*640*scale/count+.5, np.arange(count)*480*scale/count+.5)
        ax.scatter(x, y, label="frozen grid on native 1226x370 input", s=12)
        ax.scatter(x/(640*scale)*1226, y/(480*scale)*370, label="canonical resize mapped to original", marker="+", s=22)
        ax.axhline(370, color="red", linestyle="--"); ax.set_xlim(0, 1226); ax.set_ylim(460, 0)
        ax.set_title(title + " (coverage schematic)"); ax.legend(fontsize=7); ax.set_xlabel("Original-image u"); ax.set_ylabel("v (down)")
    fig.tight_layout(); fig.savefig(OUT / "fixed_prompt_grid.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 4))
    for name, path in RUNS.items():
        ax.plot([r["gmmap_integration_s"] for r in read(path / "frame_timing.json")], label=name+" integration only")
    ax.axhline(.1, color="red", linestyle="--", label="10Hz deadline")
    ax.set_xlabel("frame"); ax.set_ylabel("seconds"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "timing.png", dpi=160); plt.close(fig)
    ellipsoid = ROOT / "reports/latest/outdoor_v46_committed_support/occupied_free_and_local_modes.png"
    shutil.copy2(ellipsoid, OUT / ellipsoid.name)
    lines = ["# eSAM 输入契约修复：v47/v48 短开发消融", "",
             "**未达到‘室外远超、基本实时’。不升级为新最优，不以适配失败的基线低分宣布胜利。**", "",
             "SemanticKITTI08，100帧、seed0。单开发片段，没有独立序列CI/三seed；最终地图回投是retrospective，不是逐时刻因果表。", "",
             "## 改动与结论", "",
             "发布的原版/fast eSAM trace 分别固化640×480的8×8、320×240的6×6提示点。除以当前输入宽高不会重新生成全图提示网格。",
             "修复只对网络RGB做双线性尺寸适配，官方NMS后最近邻还原mask/缩放box。原始深度、标定和位姿不动。未知checkpoint SHA拒绝猜测尺寸。",
             "FindAnything C++适配commit983788a；保留原生输入对照。原版VLProcessor宽度轴归一化疑点仍未改，未发布的论文数据/文本配置也未补齐，不能称论文复现。", "",
             "FindAnything的整个VLProcessor看到canonical RGB，因此CLIP的输入尺寸也改变；此处没有把语义增益单独归因于eSAM。提示网格图展示覆盖机理，不是逐常量像素级重绘。", "",
             "![提示覆盖](fixed_prompt_grid.png)", "",
             "v47只换实体提议、语义缓存与后端阈值不变；v48额外重算依赖mask的原有SegFormer-B0/OpenCLIP语义并保存对象语言bank。没有新增重型网络。",
             "两者native几何二进制均与v46完全相同；v47全部持久地图NPZ数组也相同，差异来自在线身份轨迹的最终实例解码，不是椭球几何变好。", "",
             "|完整扫描开发消融|fixed19 mIoU|f-mIoU|instance mIoU|F1@25|F1@50|F1@75|", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        i = row["instance"]
        lines.append(f"|{name}|{row['semantic_miou_fixed19']:.4f}|{row['frequency_weighted_iou']:.4f}|{i['matched_instance_miou']:.4f}|{i['one_to_one_f1_25']:.4f}|{i['one_to_one_f1_50']:.4f}|{i['one_to_one_f1_75']:.4f}|")
    lines += ["", "F1不是AP。这里是同一完整LiDAR扫描诊断；无类别门控版本已保存，不能同下一张可见静态点表混用。", "",
              "![完整扫描](fullscan_ablation.png)", "",
              "|相同可见静态查询 / 19类 / 0.5m最近邻|mIoU|f-mIoU|mAcc|unknown|instance mIoU|F1@50|", "|---|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        a = aggregate[f"{method}/native19/radius-0.5m"]["all"]; s, i = a["semantic"], a["instance"]
        inst = "—|—" if i is None else f"{i['matched_instance_miou']:.4f}|{i['metrics']['one_to_one_f1_50']:.4f}"
        lines.append(f"|{method}|{s['miou_fixed_taxonomy']:.4f}|{s['frequency_weighted_iou']:.4f}|{s['mean_accuracy']:.4f}|{s['unknown_prediction_fraction']:.4f}|{inst}|")
    lines += ["", "三方查询完全相同，系统前端可以不同：FindAnything用双目稠密深度，另两方LiDAR。mAcc为GT-present均值；实例mIoU在68个含GT实例帧平均，F1保留全部100帧。RayFronts无原生实例ID，不填零。",
              "尺寸修复使FindAnything可见点mIoU从.0588升到.1231；说明此前低分包含输入适配问题，不能归因于方法本身。最终303对象，其中2个CSV身份没有mesh支持，显式保留并在JSON列出，不伪造几何、不静默删除。",
              "我方与RayFronts宏mIoU仍接近；traffic-sign/person/car/vegetation仍落后。加权指标优势主要来自road/terrain，不能用大类掩盖小类不足。", "",
              "![逐类](common_per_class.png)", "![同查询真值对照](qualitative_gt_methods.png)", "",
              "## 速度与存储", "",
              f"v48完整对象语言bank序列化{rows['v48']['serialized']['object_language_bank_serialized']}字节，总记录{rows['v48']['serialized']['total_with_object_language_bank']}字节；这是序列化文件清单口径，非完整Python进程内存。",
              f"v48积分均值{times['v48']['gmmap_integration_s']['mean']:.4f}s，另在线身份{times['v48']['online_instance_s']['mean']:.4f}s、语义{times['v48']['segmentation_s']['mean']:.4f}s；还未包含全部I/O、离线提议生成和最终导出，不能把其倒数写作端到端FPS。",
              "主要成本仍是Python局部mode匹配和lineage消费。当前GPU提议约毫秒级，不应先换更大的分割模型，也不能靠丢自由空间/语言bank伪造实时性。", "",
              "![计时](timing.png)", "",
              "## 椭球与限制", "",
              "下图复用已验证v46：上行occupied/free，下行local modes。v47几何及持久语义mode逐数组相同；不是v48局部语义mode的新截图。", "",
              "![椭球](occupied_free_and_local_modes.png)", "",
              "756 Python测试通过、1显式GPU opt-in跳过；GMMap CPU ctest3/3；原生FindAnything CPU输入/恢复mask契约通过。",
              "两个失败均保留：最初CPU resize面积期望写错、strict orphan loader拒绝canonical输出；后者仅通过显式选项保留孤立对象bank并逐ID记录。",
              "原始逐帧指标、配置、manifest与数组位于scene_wise.json记录的/runs路径；没有覆盖v22/v46或重新跑全部序列。下一步需要受控改进局部证据保留与批量lineage计算，不继续盲调全局sigma。",
              "复现命令：[文档28](../../../docs/28_eSAM固定提示网格与室外短消融.md)。"]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    write(OUT / "manifest.json", dict(generator=record(__file__), common=record(COMMON / "manifest.json"),
          sources={name: {f: record(p / f) for f in ("manifest.json", "resolved_config.json", "scene_metrics.json")} for name, p in RUNS.items()},
          reused_ellipsoid=record(ellipsoid), artifacts=[record(p) for p in sorted(OUT.iterdir()) if p.name != "manifest.json"]))
    print(OUT)


if __name__ == "__main__":
    main()
