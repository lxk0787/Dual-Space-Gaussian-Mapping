#!/usr/bin/env python3
"""Compare cached 2D evidence and final-map predictions on identical visible returns.

Prediction-only inputs are frozen before loading GT. This is diagnostic-only:
the visible subset is not substituted for the official full-scan headline.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels
from gmmapro.evaluation.semantic_kitti import SemanticKittiProtocol, evaluate_semantic_arrays, semantic_metrics_from_confusion
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, remap_official

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0")
OUT = ROOT / "reports/latest/outdoor_visible_evidence_audit"


def record(path):
    content = path.read_bytes()
    return {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def correctness_transitions(target, original, final):
    """Official IDs in [0, 19]; ignored GT never enters the accounting."""
    arrays = [np.asarray(value) for value in (target, original, final)]
    if any(a.ndim != 1 or a.shape != arrays[0].shape or a.dtype.kind not in "iu"
           or np.any(a < 0) or np.any(a > 19) for a in arrays):
        raise ValueError("aligned one-dimensional official integer IDs required")
    target, original, final = arrays
    result = np.zeros((19, 2, 2), np.int64)
    valid = target > 0
    np.add.at(result, (target[valid] - 1, (original[valid] == target[valid]).astype(int),
                      (final[valid] == target[valid]).astype(int)), 1)
    return result


def official_class_ious(metrics):
    """Evaluator slots 0..18 are classes 1..19; unknown is LAST, not first."""
    matrix = np.asarray(metrics["confusion"], np.int64)
    if matrix.shape != (20, 20):
        raise ValueError("expected 19 official classes plus last unknown slot")
    return np.asarray(semantic_metrics_from_confusion(matrix, class_count=19)["class_iou"])


def save_report(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    payload = OUT / "visible_evidence_audit.json"
    payload.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    first, final = [output["metrics"][key] for key in ("current_2d_evidence", "retrospective_final_map")]
    values = np.asarray(output["transitions_gt_class_by_input_correct_by_final_correct"])
    present = values.sum(axis=(1, 2)) > 0
    indices = np.flatnonzero(present)
    a, b = official_class_ious(first), official_class_ious(final)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    y = np.arange(len(indices))
    axes[0].barh(y - .18, a[indices], height=.35, label="cached 2D evidence")
    axes[0].barh(y + .18, b[indices], height=.35, label="retrospective final GMM map")
    axes[0].set_yticks(y, [OFFICIAL_CLASS_NAMES[i + 1] for i in indices]); axes[0].invert_yaxis()
    axes[0].set_xlabel("IoU on SAME visible LiDAR returns"); axes[0].legend()
    denominator = np.maximum(values.sum(axis=(1, 2)), 1)
    lost = values[:, 1, 0] / denominator
    recovered = values[:, 0, 1] / denominator
    axes[1].barh(y - .18, lost[indices], height=.35, label="input correct -> final wrong")
    axes[1].barh(y + .18, recovered[indices], height=.35, label="input wrong -> final correct")
    axes[1].set_yticks(y, [OFFICIAL_CLASS_NAMES[i + 1] for i in indices]); axes[1].invert_yaxis()
    axes[1].set_xlabel("fraction of visible class GT"); axes[1].legend()
    for axis in axes:
        axis.grid(axis="x", alpha=.15)
    fig.suptitle("SemanticKITTI 08, frames 0-99, seed 0; DIAGNOSTIC subset, not full-scan headline")
    fig.tight_layout(); fig.savefig(OUT / "input_vs_final_visible.png", dpi=160); plt.close(fig)
    lines = ["# 室外可见点：二维证据到最终地图的损失审计", "",
             "仅 SemanticKITTI 08 前 100 帧、seed 0 开发诊断。两行使用完全相同的当前相机 z-buffer 获胜 LiDAR 点。",
             "这不是 full-scan headline，也不是同一时刻的因果比较：最终地图包含后续帧信息。不可与完整 360° 扫描指标混列。", "",
             "|同一可见点集合|GT-present mIoU|f-mIoU|accuracy|", "|---|---:|---:|---:|",
             f"|缓存二维预测|{first['miou']:.6f}|{first['frequency_weighted_iou']:.6f}|{first['accuracy']:.6f}|",
             f"|v34 最终地图|{final['miou']:.6f}|{final['frequency_weighted_iou']:.6f}|{final['accuracy']:.6f}|", "",
             "`mIoU` 为现有评价器的 GT-present 宏平均；完整 19 类宏平均也在 JSON 中另存，缺席类别不能悄悄改变分母。", "",
             "|类别|二维 IoU|地图 IoU|正确证据被损失 / 类 GT|错误证据被恢复 / 类 GT|", "|---|---:|---:|---:|---:|"]
    for i in indices:
        lines.append(f"|{OFFICIAL_CLASS_NAMES[i+1]}|{a[i]:.6f}|{b[i]:.6f}|{lost[i]:.6f}|{recovered[i]:.6f}|")
    lines += ["", "主要结论：植被、交通标志、建筑存在明显的地图阶段损失，不能全部归因于分割模型。",
              "但 parking、trunk、fence 在输入端已接近零；仅改几何不能凭空产生正确类别证据。",
              "二维区域误分类、局部支持不足、跨区域融合/导出竞争需要分别验证，当前审计不能区分这三个子环节的因果贡献。", "",
              "![可见点证据损失](input_vs_final_visible.png)", "",
              "椭球与固定帧 GT/预测图见 [v37 诊断](../outdoor_v37_residual_surface/README.md)，几何未改动，避免重复绘图。", "",
              "复现：`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/audit-outdoor-visible-evidence.py`。不重跑网络或建图。",
              "预测与缓存先读取，GT 只用于计数；JSON 保存每帧预测内容 SHA256、混淆矩阵、四种正确/错误转移。",
              "单序列单 seed 不提供虚假的 scene CI 或 seed 方差。"]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    files = [OUT / name for name in ("README.md", "input_vs_final_visible.png", "visible_evidence_audit.json")]
    (OUT / "manifest.json").write_text(json.dumps({"artifacts": [record(p) for p in files],
        "source_manifest": record(SOURCE / "manifest.json"), "code": output["code"], "failures": []}, indent=2) + "\n")


def main():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    if manifest["failures"] or manifest["selected_frames"] != list(range(100)):
        raise ValueError("source is not the successful frozen 100-frame case")
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path("/data/datasets/semantic_kitti"),
                                    sequence=8, start=0, end=100, max_depth_m=80., require_images=False))
    protocol = SemanticKittiProtocol("official")
    confusions = {name: np.zeros((20, 20), np.int64) for name in ("current_2d_evidence", "retrospective_final_map")}
    # Prediction rows / GT columns; evaluator maps classes 1..19 to slots
    # 0..18 and appends the UNKNOWN slot at index 19 (not index zero).
    transitions = np.zeros((19, 2, 2), np.int64)
    source_records = []
    visible_count = 0
    for frame in range(100):
        scan = dataset.read_scan(frame)
        _, indices = dataset.project_scan_depth(scan, return_indices=True)
        visible = indices >= 0
        cache_path = SOURCE / f"frozen_predictions/{frame:06d}.npz"
        packed_path = SOURCE / f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"
        with np.load(cache_path, allow_pickle=False) as cache:
            labels = cache["labels"]
        if labels.shape != indices.shape:
            raise ValueError("prediction cache does not use the calibrated RGB resolution")
        selected = indices[visible]
        input_labels = labels[visible]
        final_labels = unpack_panoptic_labels(np.fromfile(packed_path, dtype=np.uint32))[0][selected]
        # Only now read GT for diagnostic accounting, never for inference.
        gt = unpack_panoptic_labels(dataset.read_packed_labels(frame))[0][selected]
        for name, prediction in (("current_2d_evidence", input_labels), ("retrospective_final_map", final_labels)):
            evaluated = evaluate_semantic_arrays(prediction, gt, remap_official(gt) > 0, protocol)
            confusions[name] += np.asarray(evaluated["confusion"], np.int64)
        target = remap_official(gt)
        original = remap_official(input_labels)
        final = remap_official(final_labels)
        transitions += correctness_transitions(target, original, final)
        visible_count += len(gt)
        source_records.append({"frame": frame, "cache": record(cache_path), "final": record(packed_path)})
    output = {"scope": "SemanticKITTI08 100 frames seed0, SAME current-camera z-buffer winners for both rows; not full-scan metrics or causal prefix comparison",
              "visible_returns": visible_count, "metrics": {name: semantic_metrics_from_confusion(c, class_count=19) for name, c in confusions.items()},
              "transitions_gt_class_by_input_correct_by_final_correct": transitions.tolist(),
              "sources": source_records, "code": record(Path(__file__)), "failures": []}
    for metrics in output["metrics"].values():
        metrics["fixed_19_class_miou"] = float(official_class_ious(metrics).mean())
    output["correction"] = "Report revision: class plot/fixed19 originally mis-indexed the last unknown slot. Headline GT-present/frequency/accuracy and correctness transitions were unaffected. See regression test."
    save_report(output)
    print({name: {key: values[key] for key in ("miou", "frequency_weighted_iou", "accuracy")} for name,values in output["metrics"].items()})


if __name__ == "__main__":
    main()
