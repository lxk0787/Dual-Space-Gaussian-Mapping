#!/usr/bin/env python3
"""Validate paired cached runs, official subset APIs and negative v39 result."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/outdoor_v39_anchored_graph"
RUNS = {
    "v34 reference": Path("/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0"),
    "cached control": Path("/runs/semantickitti-v39-graph-control-dev100/seq08/seed-0"),
    "v39 anchored": Path("/runs/semantickitti-v39-anchored-graph-dev100/seq08/seed-0"),
}
APIS = {name: Path("/runs/semantickitti-v39-official-subsets") / sub
        for name, sub in zip(RUNS, ("v34-reference", "control", "anchored"))}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def archive(path):
    with np.load(path, allow_pickle=False) as a:
        return dict(a)


def semantic_brief(metric):
    c = np.asarray(metric["confusion"], np.int64)
    if c.shape != (20, 20) or len(metric["class_iou"]) != 19:
        raise ValueError("expected official classes 1..19 and LAST unknown slot")
    valid = int(c[:, :19].sum())
    return {"fixed19_miou": float(np.mean(metric["class_iou"])), "gt_present_miou": metric["miou"],
            "fmiou": metric["frequency_weighted_iou"], "accuracy_all_valid_gt": metric["accuracy"],
            "unlabeled": float(c[-1, :19].sum() / max(valid, 1)),
            "api_accuracy_nonignored_predictions": float(np.diag(c)[:19].sum() / max(c[:19, :19].sum(), 1)),
            "class_iou": metric["class_iou"], "valid_points": valid}


def colors(ids):
    ids = np.asarray(ids, np.uint64)
    c = np.stack([((ids * 2654435761) >> shift) & 255 for shift in (0, 8, 16)], axis=1).astype(float)/255
    c[ids == 0] = .75
    return c


def ellipse(axis, center, covariance, color):
    values, vectors = np.linalg.eigh(covariance[:2, :2])
    axis.add_patch(Ellipse(center[:2], 4*np.sqrt(max(values[1], 0)), 4*np.sqrt(max(values[0], 0)),
        angle=np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])), fill=False, linewidth=.3, edgecolor=color, alpha=.45))


def visuals():
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path("/data/datasets/semantic_kitti"), sequence=8,
        start=0, end=100, max_depth_m=80., require_images=False))
    for frame in (0, 99):
        scan = dataset.read_scan(frame)
        gt = unpack_panoptic_labels(dataset.read_packed_labels(frame))
        sensor_from_world = np.linalg.inv(dataset._world_from_cam0[frame] @ dataset._velo_to_cam0)
        rotation, translation = sensor_from_world[:3, :3], sensor_from_world[:3, 3]
        fig, axes = plt.subplots(4, 3, figsize=(18, 19))
        selected = np.arange(0, len(scan), 2)
        for col, name in enumerate(("GT", "cached control", "v39 anchored")):
            sem, inst = gt if col == 0 else unpack_panoptic_labels(np.fromfile(
                RUNS[name] / f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label", dtype=np.uint32))
            for row, (labels, title) in enumerate(((inst, "instance IDs (not GT-matched colors)"), (sem, "semantic raw IDs"))):
                axes[row, col].scatter(scan[selected, 0], scan[selected, 1], c=colors(labels[selected]), s=.3, linewidths=0, rasterized=True)
                axes[row, col].set_title(f"{name}: {title}")
            if col == 0:
                for row in (2, 3):
                    axes[row, col].text(.5, .5, "GT has no Gaussian primitives", transform=axes[row, col].transAxes, ha="center")
                continue
            g = archive(RUNS[name] / "raw_predictions/gmmap_ellipsoids.npz")
            means = g["means"] @ rotation.T + translation
            for free, color, cap in ((False, "#2878B5", 1200), (True, "#999999", 600)):
                ids = np.flatnonzero(g["is_free"] == free)
                ids = ids[::max(1, int(np.ceil(len(ids)/cap)))]
                for i in ids:
                    ellipse(axes[2, col], means[i], rotation @ g["covariances"][i] @ rotation.T, color)
            axes[2, col].set_title("occupied blue / free gray; 2σ, deterministically subsampled")
            modes = archive(RUNS[name] / "maps/gmmap/semantic_local_modes.npz")
            ids = np.flatnonzero(modes["states"] == 1)
            ids = ids[::max(1, int(np.ceil(len(ids)/1800)))]
            for i in ids:
                u = modes["spatial_mode_covariance_upper"][i]
                covariance = np.array([[u[0],u[1],u[2]],[u[1],u[3],u[4]],[u[2],u[4],u[5]]])
                mean = rotation @ modes["spatial_mode_means"][i] + translation
                ellipse(axes[3, col], mean, rotation @ covariance @ rotation.T, colors([modes["class_ids"][i]])[0])
            axes[3, col].set_title("active local modes, persistent evidence classes; 2σ")
        for axis in axes.flat:
            axis.set_xlim(-20, 60); axis.set_ylim(-40, 40); axis.set_aspect("equal")
            axis.set_xlabel("current LiDAR x: forward [m]"); axis.set_ylabel("current LiDAR y: left [m]")
        fig.suptitle(f"Seq08 frame {frame}; fixed metric XY view; no inversion; native geometry/modes SAME across paired graph runs")
        fig.tight_layout(rect=(0, 0, 1, .978)); fig.savefig(OUT / f"qualitative_frame{frame:06d}.png", dpi=130); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, audit, inputs = {}, {}, {}
    for name, run in RUNS.items():
        manifest, metrics = read(run / "manifest.json"), read(run / "scene_metrics.json")["gmmap"]
        if manifest["failures"] or manifest["selected_frames"] != list(range(100)) or (manifest["sequence"], manifest["seed"]) != (8, 0):
            raise ValueError(f"failed/different source case: {name}")
        api_manifest = read(APIS[name] / "manifest.json")
        api = read(APIS[name] / "official_api/summary.json")
        if api_manifest["status"] != "complete" or any(r["returncode"] for r in api["commands"]):
            raise ValueError("official subset API failed")
        if api_manifest["source_run_manifest"] != record(run / "manifest.json"):
            raise ValueError("official subset source changed")
        brief = semantic_brief(metrics["semantic_official"])
        scores = api["scores"]
        if abs(brief["fixed19_miou"] - scores["semantic"]["iou_mean"]) > 1e-12:
            raise ValueError("local fixed19 and official API mIoU disagree")
        if abs(brief["api_accuracy_nonignored_predictions"] - scores["semantic"]["accuracy_mean"]) > 1e-12:
            raise ValueError("official conditional accuracy convention disagrees")
        rows[name] = {"source": str(run), "semantic": brief, "all_local_metrics": metrics,
                      "official_subset": scores, "manifest": manifest}
        inputs[name] = {"metrics": record(run / "scene_metrics.json"), "manifest": record(run / "manifest.json"),
                        "resolved_config": record(run / "resolved_config.json"), "api_summary": record(APIS[name] / "official_api/summary.json"),
                        "api_manifest": record(APIS[name] / "manifest.json")}
    a, b = RUNS["cached control"], RUNS["v39 anchored"]
    ca, cb = read(a / "resolved_config.json"), read(b / "resolved_config.json")
    differences = {k: [ca["gmmap"].get(k), cb["gmmap"].get(k)] for k in ca["gmmap"].keys() | cb["gmmap"].keys() if ca["gmmap"].get(k) != cb["gmmap"].get(k)}
    if differences != {"graph_update_rule": ["legacy", "anchored_bilateral"]}:
        raise ValueError("unexpected map config difference")
    for key in ("dataset", "input", "segmentation", "evaluation"):
        if ca[key] != cb[key]:
            raise ValueError(f"different paired {key}")
    for rel in ("maps/gmmap/map.gmmap", "maps/gmmap/semantic_table.npz", "maps/gmmap/semantic_local_modes.npz", "raw_predictions/gmmap_ellipsoids.npz"):
        before, after = record(a / rel), record(b / rel)
        if before["sha256"] != after["sha256"]:
            raise ValueError(f"paired geometry/evidence changed: {rel}")
        audit[rel] = {"identical": True, "control": before, "candidate": after}
    if any(rows[n]["all_local_metrics"]["object_language_bank"] is not None for n in ("cached control", "v39 anchored")):
        raise ValueError("unexpected bank reconstruction")
    paired = {k: rows["v39 anchored"]["semantic"][k]-rows["cached control"]["semantic"][k]
              for k in ("fixed19_miou", "gt_present_miou", "fmiou", "accuracy_all_valid_gt", "unlabeled")}
    paired["instance_f1_50"] = rows["v39 anchored"]["all_local_metrics"]["instance_official_scan_macro"]["one_to_one_f1_50"] - rows["cached control"]["all_local_metrics"]["instance_official_scan_macro"]["one_to_one_f1_50"]
    write(OUT / "scene_wise.json", {"scope": "seq08 0:100 seed0 online mapping from cached frontend; retrospective final map evaluation",
        "cases": rows, "paired_changes": paired, "native_and_evidence_audit": audit, "config_difference": differences,
        "decision": "reject v39 as default: fixed19 mIoU and instance F1@50 regress", "failures": []})
    write(OUT / "aggregate.json", {"scene_count": 1, "seed_count": 1, "paired_changes": paired,
        "scene_std": None, "seed_std": None, "scene_bootstrap_ci": None, "status": "development only; no statistical superiority claim"})
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    y = np.arange(19)
    for offset, name in zip((-.24, 0, .24), RUNS):
        axes[0].barh(y+offset, rows[name]["semantic"]["class_iou"], height=.23, label=name)
    axes[0].set_yticks(y, OFFICIAL_CLASS_NAMES[1:]); axes[0].invert_yaxis(); axes[0].legend(); axes[0].set_xlabel("class IoU, unknown predicted points count as FN")
    ci = np.asarray(rows["cached control"]["semantic"]["class_iou"])
    di = np.asarray(rows["v39 anchored"]["semantic"]["class_iou"])-ci
    axes[1].barh(y, di); axes[1].set_yticks(y, OFFICIAL_CLASS_NAMES[1:]); axes[1].invert_yaxis(); axes[1].axvline(0,color="black",lw=.5)
    axes[1].set_xlabel("v39 minus paired control"); fig.tight_layout(); fig.savefig(OUT / "class_iou_deltas.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for name in ("cached control", "v39 anchored"):
        frame_rows = read(RUNS[name] / "frame_timing.json")
        for axis, key in zip(axes, ("gmmap_integration_s", "online_instance_s")):
            axis.plot([r["frame_id"] for r in frame_rows], [r[key] for r in frame_rows], label=name)
            axis.set_title(key); axis.set_xlabel("selected frame"); axis.set_ylabel("seconds"); axis.legend()
    fig.tight_layout(); fig.savefig(OUT / "timing_curves.png", dpi=160); plt.close(fig)
    lines = ["# Outdoor v39 — 固定观测图传播：负结果保留", "",
             "仅 SemanticKITTI 08 前 100 帧、seed0。两侧同一 class/confidence 与 eSAM 缓存，原生 GMMap 及稀疏证据逐字节相同，唯一地图参数差异为图更新规则。", "",
             "|方法|官方 fixed19 mIoU|f-mIoU|全有效 GT accuracy|官方 API accuracy|PQ|LSTQ|instance mIoU|F1@25|F1@50|F1@75|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        s = row["semantic"]; api = row["official_subset"]; ins = row["all_local_metrics"]["instance_official_scan_macro"]
        values = [s["fixed19_miou"],s["fmiou"],s["accuracy_all_valid_gt"],api["semantic"]["accuracy_mean"],
                  api["panoptic"]["pq_mean"],api["four_d_panoptic"]["lstq"],ins["matched_instance_miou"],
                  ins["one_to_one_f1_25"],ins["one_to_one_f1_50"],ins["one_to_one_f1_75"]]
        lines.append("|"+name+"|"+"|".join(f"{v:.6f}" for v in values)+"|")
    lines += ["", "## 重要定义", "",
              "官方 semantic API 的 `getacc()` 分母是非 ignored 预测的 TP+FP，不包括 unknown 预测；所以约 .70 与本地全有效 GT accuracy 约 .45 是不同口径。两种均报告，不能混称 accuracy。",
              "官方 fixed19 mIoU 与本地 `class_iou` 19项均值逐位口径核验一致，unknown 预测仍作为 false negative，并未为了提高分数过滤它们。",
              "官方 API 的 `--limit` 是每帧点数，不是帧数。独立评估器用只读软链接精确选择100帧，不截点、不改类别。semantic/PQ 为 SemanticKITTI 发布代码，LSTQ 为固定 4D-StOP 代码；它们的原始混淆/聚合定义各自保留。",
              "这是官方代码的明确开发子集，不是完整序列主表或服务器提交。原始 run 的 `official_api_ran=false` 不倒填修改，新增执行记录独立在 `/runs/semantickitti-v39-official-subsets/`。",
              "F1@IoU 是 scan-macro one-to-one F1，不是 PR 面积 AP；语义、类别无关实例、PQ/SQ/RQ 与 LSTQ 明细都在 JSON。", "",
              "## 判定与差距", "",
              f"v39 相对严格配对 control：fixed19 mIoU {paired['fixed19_miou']:+.6f}，f-mIoU {paired['fmiou']:+.6f}，F1@50 {paired['instance_f1_50']:+.6f}。未通过门控，不推广、不启动全序列。",
              "图传播的 semantic_graph_label_changes 从158降到68，却没有提高整体准确率：有些旧图消息是在修复原二维噪声，不能把所有类别变化当作错误。减少传播不是充分条件。",
              "cached control 也未精确重现历史 v34：历史 native map 与当前构建不同，旧版还在线提取并保存对象语言特征。本次只利用冻结低维类别缓存；不能把差值全部归因于图或语言 bank。",
              "匹配80m的 RayFronts语义后端适配器既有 fixed19 mIoU=.154881、f-mIoU=.362054，仍高于这些 GMMap 条件；其语义连通域不能冒充官方原生实例基线。",
              "报告保留完整 resolved config 和 execution。继承 config 内的早期 KITTI360 development_record 是历史备注，实际序列、帧、缓存、GPU 以 run execution/manifest 为准，不用旧备注代替运行事实。", "",
              "![逐类差值](class_iou_deltas.png)", "![分项计时](timing_curves.png)", "",
              "两条件积分约 .308s/frame，identity约 .047s/frame，表面导出约1.1s一次；不含网络重新推理，不能称10Hz端到端。",
              "序列化3,723,114B不包含被关闭的对象语言bank，也不等于完整可恢复系统的所有持久化成本。", "",
              "## 固定帧图（不按优势挑图）", "",
              "![frame0](qualitative_frame000000.png)", "![frame99](qualitative_frame000099.png)", "",
              "坐标为当前 LiDAR x前/y左，不翻转轴；负y是右侧空间，不代表上下颠倒。第三行 occupied/free，第四行 active局部模式。", "",
              "## 复现", "",
              "映射命令和算法边界见 [docs/22](../../../docs/22_室外固定观测语义图开发.md)。",
              "`PYTHONPATH=src python scripts/evaluate-semantickitti-frozen-subset.py --run <run> --output <new-output>` 运行官方子集 API。",
              "`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-outdoor-v39-graph-report.py` 重建本报告。",
              "本次两映射、三组官方API均无失败；此前失败和负结果仍保留在对应报告中。单开发序列/seed不虚构95%CI。"]
    (OUT / "README.md").write_text("\n".join(lines)+"\n")
    visuals()
    write(OUT / "manifest.json", {"status": "complete", "failures": [], "inputs": inputs,
        "generator": record(__file__), "official_subset_runner": record(ROOT / "scripts/evaluate-semantickitti-frozen-subset.py"),
        "outputs": [record(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"]})
    print(json.dumps({"report": str(OUT), "paired": paired}, indent=2))


if __name__ == "__main__":
    main()
