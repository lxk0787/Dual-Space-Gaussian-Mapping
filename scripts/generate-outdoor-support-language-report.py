#!/usr/bin/env python3
"""Regenerate the bounded outdoor support/language development audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/ellipsoid_system_review/outdoor_upgrade"
RUNS = {
    "NARADIO / mean-K": "semantickitti-v30-compact-cpu-dev100",
    "NARADIO / exact": "semantickitti-v32-support-naradio-dev100",
    "NARADIO / residual": "semantickitti-v32-fallback-naradio-dev100",
    "light / mean-K": "semantickitti-v30-lightweight-compact-dev100",
    "light / exact": "semantickitti-v32-support-lightweight-dev100",
    "light / residual": "semantickitti-v32-fallback-lightweight-dev100",
    "NARADIO / 80m evidence": "semantickitti-v33-range-evidence-naradio-dev100",
    "light / 80m evidence": "semantickitti-v33-range-evidence-lightweight-dev100",
    "light / language bank": "semantickitti-v30-object-language-bank-dev100",
    "light / language control": "semantickitti-v30-language-control-dev100",
    "light / 80m + language bank": "semantickitti-v33-object-language-bank-dev100",
    "light / corrected crops + bank": "semantickitti-v34-mask-crop-language-dev100",
}
FIELDS = ("semantic_miou", "semantic_fmiou", "instance_miou", "instance_f1_25", "instance_f1_50")
LABELS = ("semantic mIoU (19)", "f-mIoU", "instance mIoU", "instance F1@25", "instance F1@50")
CLASSES = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist", "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic-sign")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar(path):
    metric = read(path / "scene_metrics.json")["gmmap"]
    semantic = metric["semantic_official"]
    instance = metric["instance_official_scan_macro"]
    timing = read(path / "frame_timing.json")
    manifest = read(path / "manifest.json")
    config = read(path / "resolved_config.json")
    target = np.asarray(semantic["target_points"], np.float64)
    confusion = np.asarray(semantic["confusion"], np.float64)
    # This evaluator uses rows=prediction, columns=GT, with ignore at last row.
    unlabelled = confusion[-1, :19]
    correct = np.diag(confusion)[:19]
    denom = np.maximum(target, 1)
    serialized = metric["serialized"]
    return {
        "run": str(path), "frames": [int(row["frame_id"]) for row in timing],
        "semantic_miou": float(np.mean(semantic["class_iou"])),
        "semantic_fmiou": semantic["frequency_weighted_iou"],
        "semantic_macc_present_classes": semantic["mean_accuracy"],
        "semantic_macc_fixed19": float(np.mean(semantic["class_recall"])),
        "semantic_oa": semantic["accuracy"],
        "instance_miou": instance["matched_instance_miou"],
        "instance_f1_25": instance["one_to_one_f1_25"],
        "instance_f1_50": instance["one_to_one_f1_50"],
        "instance_f1_75": instance["one_to_one_f1_75"],
        "instance_precision50": instance["one_to_one_precision50"],
        "instance_recall50": instance["one_to_one_recall50"],
        "mean_gt_instances": instance["scan_macro_gt_instances"],
        "mean_predicted_instances": instance["scan_macro_predicted_instances"],
        "class_iou": semantic["class_iou"], "class_gt_points": target.tolist(),
        "class_correct_fraction": (correct / denom).tolist(),
        "class_unlabeled_fraction": (unlabelled / denom).tolist(),
        "class_wrong_fraction": ((target - correct - unlabelled) / denom).tolist(),
        "unlabeled_fraction": float(unlabelled.sum() / max(target.sum(), 1)),
        "integration_s": metric["integration_s"],
        "peak_rss_bytes": manifest.get("peak_rss_bytes"),
        "peak_vram_bytes": manifest.get("peak_vram_bytes"),
        "online_instance_s": metric["online_instance_s"],
        "timing_mean": {key: float(np.mean([row.get(key, 0) for row in timing])) for key in ("segmentation_s", "object_language_bank_s", "valid_depth_pixels", "valid_geometry_pixels")},
        "serialized_bytes": serialized["total_serialized"],
        "total_with_language_bytes": serialized.get("total_with_object_language_bank", serialized["total_serialized"]),
        "instance_surface_export_bytes": (path / "raw_predictions/gmmap.npz").stat().st_size,
        "deployment_bundle_bytes": serialized.get("total_with_object_language_bank", serialized["total_serialized"]) + (path / "raw_predictions/gmmap.npz").stat().st_size,
        "bundle_scope": "serialized query-artifact files: map/evidence + optional language bank + final instance surface; not an integrated-ID/full-resume checkpoint",
        "full_tracker_checkpoint_available": False,
        "occupied_components": metric["statistics"]["occupied_components"],
        "free_components": metric["statistics"]["free_components"],
        "statistics": metric["statistics"],
        "object_language_bank": metric.get("object_language_bank"),
        "range": {key: {
            "semantic_miou": float(np.mean(value["semantic"]["class_iou"])),
            "semantic_fmiou": value["semantic"]["frequency_weighted_iou"],
            "instance_miou": value["instance"]["matched_instance_miou"],
            "instance_f1_50": value["instance"]["one_to_one_f1_50"],
        } for key, value in metric["multiscale_range"].items() if isinstance(value, dict) and "semantic" in value},
        "camera_evidence_max_depth_m": config["dataset"]["max_depth_m"],
        "prediction_cache_source": manifest.get("prediction_cache_source") or manifest.get("prediction_cache_written"),
        "input_source_sha256": (manifest.get("source_fingerprint") or {}).get("sha256"),
        "native_geometry_sha256": sha(path / "maps/gmmap/map.gmmap"),
        "source_files": {filename: sha(path / filename) for filename in ("scene_metrics.json", "manifest.json", "resolved_config.json", "frame_timing.json")},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, missing = {}, []
    for name, directory in RUNS.items():
        path = Path("/runs") / directory / "seq08/seed-0"
        if not (path / "scene_metrics.json").is_file():
            missing.append({"method": name, "run": str(path), "status": "not completed / not yet run"})
            continue
        rows[name] = scalar(path)
        if rows[name]["frames"] != list(range(100)):
            raise ValueError(f"not the frozen 100-frame development prefix: {path}")
    paired = {}
    for name, row in rows.items():
        baseline = "NARADIO / mean-K" if name.startswith("NARADIO") else "light / mean-K"
        if name == baseline or "language" in name:
            continue
        paired[name] = {"baseline": baseline, "delta": {field: row[field] - rows[baseline][field] for field in (*FIELDS, "unlabeled_fraction")}, "native_geometry_identical": row["native_geometry_sha256"] == rows[baseline]["native_geometry_sha256"]}
    benchmark_path = Path("/runs/outdoor-v32-engineering/support_query_microbenchmark.json")
    benchmark = read(benchmark_path) if benchmark_path.is_file() else None
    baselines = {}
    for depth, directory in ((10, "semantickitti-rayfronts-dev100-chunked"), (80, "semantickitti-rayfronts-80m-dev100"), (80, "semantickitti-rayfronts-80m-voxel03-dev100")):
        base = Path("/runs") / directory / "seq08"
        metric_file = base / "evaluation/metrics.json"
        if not metric_file.is_file():
            missing.append({"method": directory, "run": str(base), "status": "RayFronts metrics missing / not completed"})
            continue
        metric = read(metric_file); manifest = read(base / "manifest.json")
        frames = sorted(int(path.stem) for path in (base / "evaluation/predictions/sequences/08/predictions").glob("*.label"))
        if frames != list(range(100)):
            raise ValueError("RayFronts evaluated frame set is not 0:100")
        semantic, instance = metric["semantic_official"], metric["instance_official_scan_macro"]
        if semantic["target_points"] != rows["light / mean-K"]["class_gt_points"]:
            raise ValueError("RayFronts semantic evaluation GT differs")
        baselines[f"RayFronts / {depth}m / voxel {manifest['voxel_m']}"] = {
            "run": str(base), "camera_evidence_max_depth_m": depth,
            "depth_provenance": "recorded in resolved configuration/manifest" if depth == 80 else "audited hardcoded legacy wrapper; not recorded in original manifest",
            "semantic_miou": float(np.mean(semantic["class_iou"])), "semantic_fmiou": semantic["frequency_weighted_iou"],
            "instance_miou": instance["matched_instance_miou"], "instance_f1_25": instance["one_to_one_f1_25"], "instance_f1_50": instance["one_to_one_f1_50"],
            "class_iou": semantic["class_iou"], "class_gt_points": semantic["target_points"],
            "semantic_macc_fixed19": float(np.mean(semantic["class_recall"])),
            "semantic_macc_present_classes": semantic["mean_accuracy"],
            "semantic_oa": semantic["accuracy"],
            "frames": frames, "serialized_bytes": manifest["serialized_bytes"], "mapping_s_mean": manifest["mapping_s_mean"],
            "peak_rss_bytes": manifest["peak_rss_bytes"], "peak_vram_bytes": manifest["peak_vram_bytes"],
            "deployment_bundle_bytes": manifest["serialized_bytes"] + (base / "rayfronts_surface.npz").stat().st_size,
            "instance_warning": "local semantic-CC adapter diagnostic only: no official RayFronts instance output is evaluated; not a method-level instance ranking",
            "timing_scope": "synchronized process_posed_rgbd includes live encoder and semantic voxel fusion; excludes IO, host preprocessing, final text decode/export/evaluation",
            "metric_sha256": sha(metric_file), "manifest_sha256": sha(base / "manifest.json"),
        }
    payload = {"schema_version": 1, "protocol": "SemanticKITTI-08 0:100:1, seed 0, final-map retrospective full-scan reconstruction; fixed 19 semantic classes", "instance_metric": "per-scan matched-GT-instance mIoU and one-to-one threshold F1, then scan-macro; not sequence-global PR-area AP", "uncertainty": "single development sequence/seed; no defensible scene bootstrap CI or across-scene std", "rows": rows, "paired": paired, "matched_range_baselines": baselines, "missing": missing, "support_microbenchmark": benchmark}
    (OUT / "scene_wise.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    query_source = Path("/runs/outdoor-v32-engineering/object_language_queries_v34.json")
    if query_source.is_file():
        query_payload = read(query_source)
        query_payload["source_sha256"] = sha(query_source)
        query_payload["source_run"] = str(query_source)
        (OUT / "object_language_queries.json").write_text(json.dumps(query_payload, indent=2, sort_keys=True) + "\n")
    names = [name for name in rows if "language" not in name]
    fig, axes = plt.subplots(1, 5, figsize=(20, 5.5))
    for ax, field, label in zip(axes, FIELDS, LABELS):
        values = [rows[name][field] for name in names]
        bars = ax.bar(np.arange(len(names)), values)
        ax.bar_label(bars, fmt="%.3f", rotation=90, fontsize=7, padding=3)
        ax.set_xticks(np.arange(len(names)), names, rotation=60, ha="right", fontsize=7)
        ax.set(title=label, ylim=(0, max(values) * 1.22))
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Development only: all negative controls retained")
    fig.tight_layout(); fig.savefig(OUT / "01_metrics.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(16, max(4, len(names) * .55)))
    values = np.asarray([rows[name]["class_iou"] for name in names])
    im = ax.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(19), CLASSES, rotation=50, ha="right"); ax.set_yticks(range(len(names)), names)
    for y, x in np.ndindex(values.shape):
        label = "N/A" if rows[names[y]]["class_gt_points"][x] == 0 else f"{values[y, x]:.2f}"
        ax.text(x, y, label, ha="center", va="center", color="white" if values[y, x] < .45 else "black", fontsize=7)
    ax.set_title("Per-class IoU; N/A = no GT points, retained as 0 in fixed-19 headline")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(OUT / "02_class_iou.png", dpi=180); plt.close(fig)

    selected = [name for name in names if name.startswith("light")]
    fig, axes = plt.subplots(len(selected), 1, figsize=(16, 3 * len(selected)), squeeze=False)
    for ax, name in zip(axes[:, 0], selected):
        row = rows[name]; bottom = np.zeros(19)
        for field, label, color in (("class_correct_fraction", "correct", "#368a72"), ("class_wrong_fraction", "wrong class", "#bf594d"), ("class_unlabeled_fraction", "unlabeled", "#a5acb5")):
            data = np.asarray(row[field]); ax.bar(range(19), data, bottom=bottom, label=label, color=color); bottom += data
        ax.set_xticks(range(19), CLASSES, rotation=35, ha="right", fontsize=8)
        ax.set(title=name, ylim=(0, 1.02), ylabel="fraction of GT class")
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.suptitle("Failure decomposition: missing semantic evidence is not an instance merge")
    fig.tight_layout(); fig.savefig(OUT / "03_failure_decomposition.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    range_names = ("0-10m", "10-20m", "20-40m", "40-80m")
    for name in names:
        for ax, field in zip(axes, ("semantic_miou", "semantic_fmiou", "instance_f1_50")):
            ax.plot(range(4), [rows[name]["range"][key][field] for key in range_names], marker="o", label=name)
            ax.set_xticks(range(4), range_names); ax.set_title(field); ax.grid(alpha=.2)
    axes[-1].legend(fontsize=6)
    fig.suptitle("Range-stratified full-scan evaluation (same fixed 19 classes)")
    fig.tight_layout(); fig.savefig(OUT / "04_range.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, values, label in zip(axes, ([rows[name]["integration_s"]["mean"] for name in names], [rows[name]["serialized_bytes"] / 1e6 for name in names], [rows[name]["unlabeled_fraction"] for name in names]), ("map integration s/frame", "serialized map MB (not RSS)", "unlabeled GT-point fraction")):
        ax.bar(range(len(names)), values); ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7); ax.set_title(label); ax.grid(axis="y", alpha=.2)
    fig.suptitle("Shared CPU load; cached-front timings are not end-to-end FPS")
    fig.tight_layout(); fig.savefig(OUT / "05_resources.png", dpi=180); plt.close(fig)

    comparison_rows = {**baselines, **{name: row for name, row in rows.items() if name in ("light / mean-K", "light / 80m evidence", "light / corrected crops + bank")}}
    compare_names = list(comparison_rows)
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw={"width_ratios": [2, 1]})
    values = np.asarray([comparison_rows[name]["class_iou"] for name in compare_names])
    im = axes[0].imshow(values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    axes[0].set_xticks(range(19), CLASSES, rotation=55, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(compare_names)), compare_names, fontsize=8)
    for y, x in np.ndindex(values.shape):
        axes[0].text(x, y, f"{values[y, x]:.2f}", ha="center", va="center", color="white" if values[y, x] < .45 else "black", fontsize=6)
    axes[0].set_title("Semantic class IoU: RayFronts released mapper adaptation")
    axes[1].barh(range(len(compare_names)), [comparison_rows[name]["deployment_bundle_bytes"] / 1e6 for name in compare_names])
    axes[1].set_yticks(range(len(compare_names)), compare_names, fontsize=7)
    axes[1].set(xlabel="serialized map + instance surface + optional object language (MB)", title="Query artifacts; not integrated-ID/full-resume state or RSS")
    axes[1].grid(axis="x", alpha=.2)
    fig.suptitle("Same 100 GT scans / same 19-class evaluator; compare matching camera evidence ranges")
    fig.tight_layout(); fig.savefig(OUT / "10_matched_range_baselines.png", dpi=170); plt.close(fig)

    ellipsoid_source = ROOT / "reports/latest/outdoor_native_gmmap_v30/06_ellipsoid_rows_xy.png"
    shutil.copy2(ellipsoid_source, OUT / "06_reference_occupied_free_local_ellipsoids.png")
    lines = ["# 室外支持查询、证据范围与对象语言库开发验证", "", "仅 sequence 08 的前100帧、seed0；不是完整序列或论文主表，不据此给跨场景置信区间。", "", "| 方法 | semantic mIoU19 | f-mIoU | instance mIoU | F1@25 | F1@50 | 未标注率 | map MB |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{row[key]:.4f}" for key in FIELDS) + f" | {row['unlabeled_fraction']:.4f} | {row['serialized_bytes'] / 1e6:.2f} |")
    lines += ["", "完整逐类别正确/误分/未标注率、远近分层、配对差值、字节与原始路径见 `scene_wise.json`。实例mIoU是逐scan匹配GT实例的IoU均值，F1也是逐scan后macro；不是sequence-global AP。mIoU19包含不存在类别的零项；逐类别N/A用于避免把没有GT误说成预测失败。", "", "`06_reference_occupied_free_local_ellipsoids.png` 是 v30 参考模型：第一行 occupied/free，第二行 active 局部语义模式。坐标轴不翻转；负 y 合法。exact/residual 对照是否几何相同由JSON中的native map SHA验证。", "", "## 方法状态", "", "完整 exact 候选扩大支持后实例mIoU略增但主要指标回退，不推广。residual 仅给没有 mean-K 支持的点补候选；其局部查询不修改原有winner，但新增证据仍可能影响后续累积，不保证完整地图预测不变。", "", "原10m相机证据截断与80m全LiDAR几何/评测不是同一范围。80m evidence 是显式传感器范围开发对照，不是给本方法改评测掩码；评测点和19类不变，若比较各论文系统必须给它们相同观测权限。", "", "语言库为独立对象级OpenCLIP特征，不参与地图/身份竞争；最新8帧可撤回，旧帧提交为FP32充分统计。显式merge/remove接口不代表已与所有跟踪分裂/合并事件自动接线。对象坐标来自轨迹摘要，不是可直接执行的导航目标。", "", "## 预登记开发运行的缺失项", ""]
    lines += [f"- {row['method']}: {row['status']}" for row in missing] or ["无本脚本登记的缺失项。"]
    lines += ["", "重建命令：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-outdoor-support-language-report.py`。", ""]
    lines += ["## 相同提升范围的官方 RayFronts 语义后端与本地实例诊断", "", "RayFronts保持官方NARADIO和SemanticVoxelMap，只适配传感器输入/导出。双方相机提升范围一致；GMMap另有360° occupied/free几何，因此这是系统对照，不是只换表征。下面RayFronts实例列仅是本地semantic-CC adapter diagnostic：此处没有评测RayFronts官方实例输出，不能用于方法级实例排名。所有实例列均为scan-macro。", "", "| 方法 | semantic mIoU19 | f-mIoU | instance mIoU（Ray仅本地CC） | F1@25（同左） | F1@50（同左） |", "|---|---:|---:|---:|---:|---:|"]
    comparison = {**baselines, **{name: row for name, row in rows.items() if name in ("light / mean-K", "light / 80m evidence", "light / corrected crops + bank")}}
    for name, row in comparison.items():
        lines.append(f"| {name} | " + " | ".join(f"{row[key]:.4f}" for key in FIELDS) + " |")
    lines += ["", "不能拿本方法80m与RayFronts10m声称公平优势。本报告fixed19 full-scan headline未裁到80m；[0,80)只是分层诊断范围。这不是100帧官方服务器提交分数。", "", "存储列为已序列化几何/证据文件；JSON的deployment_bundle_bytes是另加对象语言库和最终实例表面的serialized query-artifact bundle。它不是已统一ID、验证reload的端到端开放词汇实例地图，也不是完整tracker/graph恢复checkpoint或RSS。语言track ID与最终几何instance ID不是一一对应，后者仍经过最终几何分组和保守track合并。gmmap_ellipsoids.npz是可由native map再生的审计导出，不重复计入模型文件。", "", "公开11序列目前仅6/11完成，不能生成11序列aggregate；详见 `PUBLIC_RUN_STATUS.md` 的时间点快照。上面的无缺失仅指12个预登记100帧开发条件，不代表研究目标均完成。", ""]
    lines += ["## 可视化与复现入口", "", "- `01`–`05`：完整开发消融、类别错误分解、远近分层和资源开销。", "- `06`：occupied/free和局部模式椭球；`07`：固定首尾帧GT/预测/椭球对应图。", "- `08`：原灰色CLIP裁剪与mask坐标修复；`09`：实际技术流程；`10`：同范围RayFronts类别与部署文件比较。", "- `object_language_queries.json`：新文本的对象排名与位置，仅为功能验证，不是GT检索准确率。", "- `REPRODUCE.md`：源码提交、缓存、复现命令和已知限制。", "- `checkpoint_content_audit.json`：当前权重内容审计；不能倒填为旧运行时的文件哈希。", ""]
    fig, ax = plt.subplots(figsize=(17, 8)); ax.set(xlim=(0, 17), ylim=(0, 8)); ax.axis("off")
    nodes = {
        "lidar": (1.8, 6.5, "360-degree LiDAR / pose\nfixed native 80m radial range", "#d8e9f0"),
        "geometry": (6.1, 6.5, "native occupied + free GMM\nmean / covariance / stable ID", "#bfdbc4"),
        "occupancy": (11.0, 6.5, "continuous occupancy queries\nnot yet navigation success", "#bfdbc4"),
        "rgb": (1.8, 3.8, "RGB + eSAM masks\nSegFormer-B0 / CLIP-B32", "#f2dfb4"),
        "lift": (6.1, 3.8, "front-camera lift z <= 80m\nlocal class modes / causal tracks", "#f2dfb4"),
        "decode": (11.0, 3.8, "geometry instance grouping\n+ conservative track consensus", "#f2dfb4"),
        "text": (1.8, 1.0, "new text prompt\nno remapping required", "#d8d2e5"),
        "bank": (6.1, 1.0, "object-only language bank\nFP32 moments + FP16 prototype", "#d8d2e5"),
        "query": (11.0, 1.0, "track ranking + centroid / AABB\nretrieval accuracy not certified", "#d8d2e5"),
    }
    for x, y, label, color in nodes.values():
        ax.add_patch(FancyBboxPatch((x - 1.65, y - .58), 3.3, 1.16, boxstyle="round,pad=.08", facecolor=color, edgecolor="#586f6b"))
        ax.text(x, y, label, ha="center", va="center", fontsize=9)
    for left, right in (("lidar", "geometry"), ("geometry", "occupancy"), ("rgb", "lift"), ("lift", "decode"), ("text", "bank"), ("bank", "query")):
        x0, y0, *_ = nodes[left]; x1, y1, *_ = nodes[right]
        ax.annotate("", xy=(x1 - 1.78, y1), xytext=(x0 + 1.77, y0), arrowprops={"arrowstyle": "->", "lw": 1.4})
    ax.annotate("component support / lineage", xy=(6.1, 4.47), xytext=(6.1, 5.4), ha="center", fontsize=9, arrowprops={"arrowstyle": "->"})
    ax.annotate("assigned track + masked-crop feature", xy=(6.1, 1.67), xytext=(6.1, 2.62), ha="center", fontsize=9, arrowprops={"arrowstyle": "->"})
    ax.text(15.0, 4.0, "Always separate:\n\nfree: no labels\n\noccupied: sparse IDs\n\nobjects: language\n\nfinal instance IDs\n!= all track IDs", ha="center", va="center", fontsize=11)
    ax.set_title("Implemented outdoor development pipeline: shape, identity and language have separate roles", fontsize=14)
    fig.tight_layout(); fig.savefig(OUT / "09_current_outdoor_architecture.png", dpi=170); plt.close(fig)
    (OUT / "README.md").write_text("\n".join(lines))
    print(json.dumps({"output": str(OUT), "completed": len(rows), "missing": len(missing)}))


if __name__ == "__main__":
    main()
