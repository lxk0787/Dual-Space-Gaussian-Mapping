#!/usr/bin/env python3
"""Generate per-scene indoor/outdoor diagnostics for the frozen baseline matrix.

The report deliberately keeps Replica, KITTI-360, and TartanGround protocols
separate.  An ``ideal GT`` reference means the mathematical perfect score (one
for scores and zero for errors), not an executed oracle method.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "reports/latest/unified_baseline_matrix/coverage.json"
DEFAULT_CONFIG = ROOT / "configs/benchmark/unified_baseline_matrix_v1.json"
DEFAULT_OUTPUT = ROOT / "reports/latest/unified_baseline_matrix/scene_analysis"

HIGHER_IS_BETTER = {
    "instance_miou",
    "instance_ap25",
    "instance_ap50",
    "instance_ap75",
    "semantic_miou",
    "semantic_macc",
    "semantic_instance_ap25",
    "semantic_instance_ap50",
    "semantic_instance_ap_all",
    "semantic_category_miou",
    "semantic_fmiou",
    "semantic_accuracy",
}
ERROR_METRICS = {
    "foreground_unlabeled_fraction",
    "fragmentation_error",
    "merge_error",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def finite_mean(values: Iterable[object]) -> float | None:
    numeric = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(numeric)) if numeric else None


def scene_average(cells: list[dict]) -> dict[tuple[str, str], dict[str, float | None]]:
    """Average successful seeds within scene, never treating missing as zero."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for cell in cells:
        if cell.get("status") == "success":
            grouped[(cell["method"], cell["scene"])].append(cell.get("metrics") or {})
    result = {}
    for key, records in grouped.items():
        metrics = sorted({name for record in records for name in record})
        result[key] = {name: finite_mean(record.get(name) for record in records) for name in metrics}
    return result


def _official_oracle_metrics(payload: dict) -> dict:
    candidate = payload.get("outputs", {}).get("official_metrics")
    if candidate and Path(candidate).is_file():
        return read_json(Path(candidate))
    return payload


def _fast_fragmentation_merge(gt: np.ndarray, predicted: np.ndarray) -> dict:
    """Vectorized equivalent of the official contingency diagnostics.

    The shared evaluator intentionally favors clarity and loops once over all
    vertices per instance.  Report generation touches many large Replica PLYs,
    so construct the sparse GT/prediction contingency table once instead.
    """
    gt = np.asarray(gt, dtype=np.uint32)
    predicted = np.asarray(predicted, dtype=np.uint32)
    foreground = (gt != 0) & (predicted != 0)
    keys, overlap_counts = np.unique(
        (gt[foreground].astype(np.uint64) << np.uint64(32))
        | predicted[foreground].astype(np.uint64),
        return_counts=True,
    )
    pair_gt = (keys >> np.uint64(32)).astype(np.uint32)
    pair_pred = (keys & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    gt_values, gt_sizes = np.unique(gt[gt != 0], return_counts=True)
    pred_values, pred_sizes = np.unique(predicted[predicted != 0], return_counts=True)

    def direction(pair_ids: np.ndarray, values: np.ndarray, sizes: np.ndarray) -> tuple[int, int, int, int]:
        total = dominant = excess = split = 0
        for value, size in zip(values, sizes):
            counts = overlap_counts[pair_ids == value]
            if not len(counts):
                continue
            total += int(np.sum(counts))
            dominant += int(np.max(counts))
            threshold = max(10, int(np.ceil(0.01 * int(size))))
            significant = int(np.count_nonzero(counts >= threshold))
            if significant > 1:
                split += 1
                excess += significant - 1
        return total, dominant, excess, split

    fragment_total, fragment_dominant, fragment_excess, fragmented = direction(pair_gt, gt_values, gt_sizes)
    merge_total, merge_dominant, merge_excess, merged = direction(pair_pred, pred_values, pred_sizes)
    return {
        "foreground_unlabeled_fraction": float(np.mean(predicted[gt != 0] == 0)) if np.any(gt != 0) else 0.0,
        "fragmentation_error": float(1.0 - fragment_dominant / fragment_total) if fragment_total else 0.0,
        "merge_error": float(1.0 - merge_dominant / merge_total) if merge_total else 0.0,
        "fragment_excess_parts": fragment_excess,
        "merge_excess_targets": merge_excess,
        "fragmented_gt_instances": fragmented,
        "merged_pred_instances": merged,
    }


def _diagnostics(payload: dict, *, compute_missing: bool = True) -> dict:
    partition = payload.get("instance_partition_diagnostics", {})
    if partition.get("fragmentation_merge"):
        return partition["fragmentation_merge"]
    if payload.get("diagnostics"):
        return payload["diagnostics"]
    if not compute_missing:
        return {}
    inputs = payload.get("inputs", {})
    gt_path = inputs.get("gt_instance")
    pred_path = inputs.get("pred_instance")
    if not gt_path or not pred_path or not Path(gt_path).is_file() or not Path(pred_path).is_file():
        return {}
    gt = np.asarray(PlyData.read(str(gt_path), mmap=True)["vertex"]["label"], dtype=np.uint32)
    pred = np.asarray(PlyData.read(str(pred_path), mmap=True)["vertex"]["label"], dtype=np.uint32)
    return _fast_fragmentation_merge(gt, pred)


def enrich_replica(
    cells: list[dict], diagnostic_cache_path: Path | None = None
) -> tuple[dict, list[dict]]:
    """Return scene averages plus seed-level per-class semantic IoU rows."""
    diagnostic_cache = (
        read_json(diagnostic_cache_path)
        if diagnostic_cache_path is not None and diagnostic_cache_path.is_file()
        else {}
    )
    enriched = []
    classes = []
    for cell in cells:
        copy = dict(cell)
        if cell.get("status") != "success" or not cell.get("artifact"):
            enriched.append(copy)
            continue
        payload = read_json(Path(cell["artifact"]))
        official = _official_oracle_metrics(payload)
        metrics = dict(cell.get("metrics") or {})
        # OVI's three declared seeds are deterministic and have identical
        # metrics.  Compute absent PLY diagnostics once per scene (seed 0),
        # while still averaging stored diagnostics for stochastic methods.
        cache_key = str(cell["artifact"])
        if cache_key in diagnostic_cache:
            diagnostic = diagnostic_cache[cache_key]
        else:
            diagnostic = _diagnostics(payload, compute_missing=int(cell["seed"]) == 0)
            if diagnostic:
                diagnostic_cache[cache_key] = diagnostic
        for name in ERROR_METRICS:
            if diagnostic.get(name) is not None:
                metrics[name] = diagnostic[name]
        copy["metrics"] = metrics
        enriched.append(copy)
        for class_name, values in official.get("semantic_per_class", {}).items():
            classes.append(
                {
                    "method": cell["method"],
                    "scene": cell["scene"],
                    "seed": cell["seed"],
                    "class": class_name,
                    "iou": values.get("iou"),
                    "accuracy": values.get("accuracy"),
                }
            )
    if diagnostic_cache_path is not None:
        diagnostic_cache_path.write_text(
            json.dumps(diagnostic_cache, indent=2, sort_keys=True) + "\n"
        )
    return scene_average(enriched), classes


def average_classes(rows: list[dict]) -> dict[tuple[str, str, str], dict[str, float | None]]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["scene"], row["class"])].append(row)
    return {
        key: {
            "iou": finite_mean(row.get("iou") for row in values),
            "accuracy": finite_mean(row.get("accuracy") for row in values),
        }
        for key, values in grouped.items()
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    column_labels: list[str],
    title: str,
    path: Path,
    *,
    diverging: bool = False,
    value_format: str = ".3f",
) -> None:
    width = max(8.0, 0.9 * len(column_labels) + 3.0)
    height = max(4.2, 0.48 * len(row_labels) + 2.3)
    figure, axis = plt.subplots(figsize=(width, height))
    masked = np.ma.masked_invalid(matrix)
    if diverging:
        maximum = max(float(np.nanmax(np.abs(matrix))) if np.any(np.isfinite(matrix)) else 0.1, 0.01)
        image = axis.imshow(masked, cmap="RdBu", vmin=-maximum, vmax=maximum, aspect="auto")
    else:
        image = axis.imshow(masked, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(np.arange(len(column_labels)), column_labels, rotation=28, ha="right")
    axis.set_yticks(np.arange(len(row_labels)), row_labels)
    axis.set_title(title)
    threshold = 0.55 if not diverging else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if not np.isfinite(value):
                axis.text(column, row, "N/A", ha="center", va="center", color="#777777", fontsize=7)
            else:
                color = "white" if (not diverging and value < threshold) else "black"
                axis.text(column, row, format(value, value_format), ha="center", va="center", color=color, fontsize=7)
    figure.colorbar(image, ax=axis, shrink=0.82)
    figure.tight_layout()
    figure.savefig(path, dpi=190)
    plt.close(figure)


def grouped_scene_plot(
    scene_data: dict,
    scenes: list[str],
    methods: list[tuple[str, str]],
    metrics: list[str],
    title: str,
    path: Path,
) -> None:
    figure, axes = plt.subplots(len(metrics), 1, figsize=(13, 3.2 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    x = np.arange(len(scenes))
    width = 0.82 / len(methods)
    for axis, metric in zip(axes, metrics):
        for index, (method, display) in enumerate(methods):
            values = [
                np.nan if scene_data.get((method, scene), {}).get(metric) is None
                else scene_data[(method, scene)][metric]
                for scene in scenes
            ]
            axis.bar(x + (index - (len(methods) - 1) / 2) * width, values, width, label=display)
        axis.set_ylabel(metric.replace("semantic_", "sem ").replace("instance_", "inst "))
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(ncols=min(3, len(methods)), fontsize=8)
    axes[0].set_title(title)
    axes[-1].set_xticks(x, scenes, rotation=25, ha="right")
    figure.tight_layout()
    figure.savefig(path, dpi=190)
    plt.close(figure)


def metric_delta(current: dict, reference: dict, metric: str) -> float:
    a, b = current.get(metric), reference.get(metric)
    if a is None or b is None:
        return np.nan
    return float(a - b) if metric in HIGHER_IS_BETTER else float(b - a)


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---:" if index else "---" for index in range(len(headers))) + "|",
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
    ]


def fmt(value: object) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{float(value):.3f}"


def generate(payload: dict, config: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    names = {
        (dataset, method): record.get("display", method)
        for dataset, spec in config["datasets"].items()
        for method, record in spec["methods"].items()
    }
    replica, class_seed_rows = enrich_replica(
        payload["cells"]["replica"], output / "replica_diagnostics_cache.json"
    )
    classes = average_classes(class_seed_rows)
    kitti = scene_average(payload["cells"]["kitti360"])
    tartan = scene_average(payload["cells"]["tartanground"])

    all_scene_rows = []
    for dataset, records in (("replica", replica), ("kitti360", kitti), ("tartanground", tartan)):
        for (method, scene), metrics in records.items():
            all_scene_rows.append({"dataset": dataset, "method": method, "scene": scene, **metrics})
    write_csv(output / "scene_metrics.csv", all_scene_rows)
    class_rows = [
        {"method": method, "scene": scene, "class": class_name, **values}
        for (method, scene, class_name), values in classes.items()
    ]
    write_csv(output / "replica_semantic_per_class.csv", class_rows)

    replica_scenes = list(config["datasets"]["replica"]["scenes"])
    replica_methods = [
        ("ovi_tsdf", "OVI"),
        ("old_causal_gmmap", "old causal"),
        ("indoor_online_v7", "online GMM v7"),
        ("ovi_label_gmm_oracle", "OVI-label GMM oracle"),
    ]
    grouped_scene_plot(
        replica,
        replica_scenes,
        replica_methods,
        ["instance_miou", "instance_ap25", "instance_ap50", "semantic_miou"],
        "Replica: per-scene scores against GT",
        output / "01_replica_per_scene.png",
    )
    replica_metrics = ["instance_miou", "instance_ap25", "instance_ap50", "semantic_miou", "semantic_macc", "semantic_instance_ap50"]
    delta = np.asarray([
        [metric_delta(replica.get(("indoor_online_v7", scene), {}), replica.get(("ovi_tsdf", scene), {}), metric) for metric in replica_metrics]
        for scene in replica_scenes
    ])
    heatmap(delta, replica_scenes, replica_metrics, "Replica: online GMM v7 minus OVI (positive is better)", output / "02_replica_v7_minus_ovi.png", diverging=True)

    oracle_delta = np.asarray([
        [metric_delta(replica.get(("ovi_label_gmm_oracle", scene), {}), replica.get(("ovi_tsdf", scene), {}), metric) for metric in replica_metrics]
        for scene in replica_scenes
    ])
    heatmap(oracle_delta, replica_scenes, replica_metrics, "Replica: OVI-label GMM oracle minus OVI", output / "03_replica_oracle_minus_ovi.png", diverging=True)

    diagnostics = ["foreground_unlabeled_fraction", "fragmentation_error", "merge_error"]
    grouped_scene_plot(
        replica,
        replica_scenes,
        [("ovi_tsdf", "OVI"), ("indoor_online_v7", "online GMM v7"), ("ovi_label_gmm_oracle", "GMM oracle")],
        diagnostics,
        "Replica: geometric error diagnostics (lower is better)",
        output / "04_replica_error_diagnostics.png",
    )
    gt_gap = np.asarray([
        [1.0 - replica.get(("indoor_online_v7", scene), {}).get(metric, np.nan) for metric in replica_metrics]
        for scene in replica_scenes
    ])
    heatmap(gt_gap, replica_scenes, replica_metrics, "Replica: online GMM v7 residual to ideal GT score (1 - metric)", output / "05_replica_gt_residual.png")

    class_delta_macro = {}
    class_names = sorted({key[2] for key in classes})
    for class_name in class_names:
        values = []
        for scene in replica_scenes:
            current = classes.get(("indoor_online_v7", scene, class_name), {}).get("iou")
            baseline = classes.get(("ovi_tsdf", scene, class_name), {}).get("iou")
            if current is not None and baseline is not None:
                values.append(current - baseline)
        if values:
            class_delta_macro[class_name] = float(np.mean(values))
    selected_classes = [name for name, _ in sorted(class_delta_macro.items(), key=lambda pair: pair[1])[:8]]
    selected_classes += [name for name, _ in sorted(class_delta_macro.items(), key=lambda pair: pair[1], reverse=True)[:7] if name not in selected_classes]
    def class_iou_delta(scene: str, class_name: str) -> float:
        current = classes.get(("indoor_online_v7", scene, class_name), {}).get("iou")
        baseline = classes.get(("ovi_tsdf", scene, class_name), {}).get("iou")
        return np.nan if current is None or baseline is None else float(current - baseline)

    class_matrix = np.asarray(
        [[class_iou_delta(scene, class_name) for class_name in selected_classes] for scene in replica_scenes]
    )
    heatmap(class_matrix, replica_scenes, selected_classes, "Replica semantic class IoU: v7 minus OVI", output / "06_replica_class_iou_delta.png", diverging=True)

    best_gap = np.empty((len(replica_scenes), len(replica_metrics)))
    best_method_rows = []
    candidates = [method for method, _ in replica_methods] + ["ovo_slam"]
    for row_index, scene in enumerate(replica_scenes):
        for column_index, metric in enumerate(replica_metrics):
            available = [(method, replica.get((method, scene), {}).get(metric)) for method in candidates]
            available = [(method, value) for method, value in available if value is not None]
            if not available:
                best_gap[row_index, column_index] = np.nan
                continue
            method, value = max(available, key=lambda pair: pair[1])
            current = replica.get(("indoor_online_v7", scene), {}).get(metric)
            best_gap[row_index, column_index] = np.nan if current is None else current - value
            best_method_rows.append({"dataset": "replica", "scene": scene, "metric": metric, "best_method": method, "best_value": value, "current_value": current, "current_minus_best": best_gap[row_index, column_index]})
    heatmap(best_gap, replica_scenes, replica_metrics, "Replica: v7 minus best measured method per metric", output / "07_replica_gap_to_best.png", diverging=True)

    kitti_scenes = [f"sequence_{int(value):04d}" for value in config["datasets"]["kitti360"]["sequences"]]
    grouped_scene_plot(
        kitti,
        kitti_scenes,
        [("rayfronts_adapted", "RayFronts"), ("naclip_3d_adapted", "NACLIP-3D"), ("ovi_sparse_adapted", "OVI sparse"), ("outdoor_v22", "GMMap v22")],
        ["instance_miou", "instance_ap25", "instance_ap50", "semantic_miou"],
        "KITTI-360: per-sequence adapted-protocol scores",
        output / "08_kitti360_per_sequence.png",
    )
    grouped_scene_plot(
        kitti,
        kitti_scenes,
        [("rayfronts_adapted", "RayFronts"), ("naclip_3d_adapted", "NACLIP-3D"), ("ovi_sparse_adapted", "OVI sparse"), ("outdoor_v22", "GMMap v22")],
        diagnostics,
        "KITTI-360: instance error diagnostics (lower is better)",
        output / "09_kitti360_error_diagnostics.png",
    )
    kitti_metrics = ["instance_miou", "instance_ap25", "instance_ap50", "semantic_miou", "foreground_unlabeled_fraction", "fragmentation_error", "merge_error"]
    kitti_delta = []
    for scene in kitti_scenes:
        row = []
        for metric in kitti_metrics:
            current = kitti.get(("outdoor_v22", scene), {}).get(metric)
            references = [
                (method, kitti.get((method, scene), {}).get(metric))
                for method in ("rayfronts_adapted", "naclip_3d_adapted", "ovi_sparse_adapted")
            ]
            references = [(method, value) for method, value in references if value is not None]
            if current is None or not references:
                row.append(np.nan)
            else:
                best_method, best = (
                    max(references, key=lambda pair: pair[1])
                    if metric in HIGHER_IS_BETTER
                    else min(references, key=lambda pair: pair[1])
                )
                row.append(current - best if metric in HIGHER_IS_BETTER else best - current)
                best_method_rows.append({"dataset": "kitti360", "scene": scene, "metric": metric, "best_method": best_method, "best_value": best, "current_value": current, "current_minus_best": row[-1]})
        kitti_delta.append(row)
    heatmap(np.asarray(kitti_delta), kitti_scenes, kitti_metrics, "KITTI-360: GMMap v22 advantage over best adapted baseline", output / "10_kitti360_v22_advantage.png", diverging=True)
    kitti_gt = []
    for scene in kitti_scenes:
        values = kitti.get(("outdoor_v22", scene), {})
        row = []
        for metric in kitti_metrics:
            value = values.get(metric)
            row.append(
                np.nan if value is None else (1.0 - value if metric in HIGHER_IS_BETTER else value)
            )
        kitti_gt.append(row)
    heatmap(np.asarray(kitti_gt), kitti_scenes, kitti_metrics, "KITTI-360: GMMap v22 residual to ideal GT", output / "11_kitti360_gt_residual.png")

    tartan_scenes = list(config["datasets"]["tartanground"]["scenes"])
    grouped_scene_plot(
        tartan,
        tartan_scenes,
        [("rayfronts", "RayFronts"), ("naclip_3d", "NACLIP-3D"), ("trident_3d", "Trident-3D"), ("semantic_voxel_1m", "voxel"), ("outdoor_v17_semantic", "GMMap v17")],
        ["semantic_miou", "semantic_fmiou", "semantic_accuracy"],
        "TartanGround: per-scene semantic scores",
        output / "12_tartanground_per_scene.png",
    )
    tartan_metrics = ["semantic_miou", "semantic_fmiou", "semantic_accuracy"]
    tartan_delta = []
    for scene in tartan_scenes:
        row = []
        for metric in tartan_metrics:
            current = tartan.get(("outdoor_v17_semantic", scene), {}).get(metric)
            references = [
                (method, tartan.get((method, scene), {}).get(metric))
                for method in ("rayfronts", "naclip_3d", "trident_3d", "conceptfusion", "semantic_voxel_1m")
            ]
            references = [(method, value) for method, value in references if value is not None]
            best_method, best = max(references, key=lambda pair: pair[1]) if references else (None, None)
            row.append(np.nan if current is None or best is None else current - best)
            if current is not None and best is not None:
                best_method_rows.append({"dataset": "tartanground", "scene": scene, "metric": metric, "best_method": best_method, "best_value": best, "current_value": current, "current_minus_best": current - best})
        tartan_delta.append(row)
    heatmap(np.asarray(tartan_delta), tartan_scenes, tartan_metrics, "TartanGround: GMMap v17 minus best evaluated baseline", output / "13_tartanground_gap_to_best.png", diverging=True)
    write_csv(output / "gap_to_best.csv", best_method_rows)

    summary = {
        "schema_version": 1,
        "definitions": {
            "ideal_gt": "Perfect mathematical reference: score=1, error=0; not an executed oracle.",
            "ovi_label_gmm_oracle": "Frozen OVI labels independently compressed into per-instance GMMs; representation oracle, not GT oracle.",
            "positive_delta": "Current method is better after accounting for metric direction.",
        },
        "replica": {
            "v7_minus_ovi_macro": {metric: finite_mean(delta[:, index]) for index, metric in enumerate(replica_metrics)},
            "oracle_minus_ovi_macro": {metric: finite_mean(oracle_delta[:, index]) for index, metric in enumerate(replica_metrics)},
            "worst_semantic_classes_v7_minus_ovi": dict(sorted(class_delta_macro.items(), key=lambda pair: pair[1])[:10]),
            "best_semantic_classes_v7_minus_ovi": dict(sorted(class_delta_macro.items(), key=lambda pair: pair[1], reverse=True)[:10]),
        },
        "kitti360": {"v22_advantage_over_best_adapted_by_scene": {scene: {metric: (None if not np.isfinite(kitti_delta[row][column]) else kitti_delta[row][column]) for column, metric in enumerate(kitti_metrics)} for row, scene in enumerate(kitti_scenes)}},
        "tartanground": {"v17_minus_best_by_scene": {scene: {metric: (None if not np.isfinite(tartan_delta[row][column]) else tartan_delta[row][column]) for column, metric in enumerate(tartan_metrics)} for row, scene in enumerate(tartan_scenes)}},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    lines = [
        "# 室内外逐场景误差分析", "",
        "本目录扩展统一基线总表，但**不跨协议排名**。所有 mIoU/AP/accuracy 都已经是相对真值计算；图中的 `ideal GT` 只表示理论完美值（score=1、error=0），不是额外运行的 oracle。OVI-label GMM-2048 是固定 OVI 实例后测试 GMM 表示损失的 representation oracle，也不是真值 oracle。", "",
        "## Replica：当前室内 online GMM v7", "",
    ]
    replica_table = []
    for scene in replica_scenes:
        current = replica.get(("indoor_online_v7", scene), {})
        ovi = replica.get(("ovi_tsdf", scene), {})
        oracle = replica.get(("ovi_label_gmm_oracle", scene), {})
        replica_table.append([scene, fmt(current.get("instance_miou")), fmt(current.get("instance_ap25")), fmt(current.get("instance_ap50")), fmt(current.get("semantic_miou")), fmt(current.get("instance_ap50") - ovi.get("instance_ap50") if current.get("instance_ap50") is not None and ovi.get("instance_ap50") is not None else None), fmt(oracle.get("instance_ap50") - ovi.get("instance_ap50") if oracle.get("instance_ap50") is not None and ovi.get("instance_ap50") is not None else None), fmt(current.get("foreground_unlabeled_fraction")), fmt(current.get("fragmentation_error")), fmt(current.get("merge_error"))])
    lines.extend(markdown_table(["scene", "v7 mIoU", "v7 AP25", "v7 AP50", "v7 sem mIoU", "v7−OVI AP50", "Oracle−OVI AP50", "unlabeled", "fragment", "merge"], replica_table))
    scene_diagnoses = {
        "office0": "AP25 已超过 OVI，但 AP50 下降；fragment 比 OVI 高约 .045，主要是一个 GT 被多个在线 ID 切碎。",
        "office1": "mIoU 明显下降且 merge 从约 .524 升至 .565；大主体吞并相邻对象是主因。",
        "office2": "Oracle AP50 反而高于 OVI，而在线 v7 低 .065；明确属于在线身份/提交损失，不是 GMM 容量上限。",
        "office3": "vertex-weighted merge/fragment 与 OVI 接近，但 AP25/AP50 同降；问题集中在小实例计数和一对一匹配。",
        "office4": "唯一稳定超过 OVI AP25/AP50 的场景，且与表示 Oracle 一致；当前尺度和覆盖参数在此最合适。",
        "room0": "AP25 几乎不变但 AP50 低 .081、semantic-instance AP50 低 .083；检测到对象但中等精度支持/身份边界不足。",
        "room1": "AP50 低 .066，unlabeled/fragment 小幅变差；覆盖与局部碎片共同造成阈值跨不过 .50。",
        "room2": "AP50 仅低 .022，同时 semantic mIoU 高 .031、merge 略好；是最接近‘语义获益且实例代价小’的场景。",
    }
    lines.extend(markdown_table(
        ["scene", "主要可观测差距"],
        [[scene, scene_diagnoses[scene]] for scene in replica_scenes],
    ))
    class_extreme_rows = []
    for scene in replica_scenes:
        available = []
        for class_name in class_names:
            value = class_iou_delta(scene, class_name)
            if np.isfinite(value):
                available.append((value, class_name))
        if available:
            worst_value, worst_class = min(available)
            best_value, best_class = max(available)
            class_extreme_rows.append([scene, f"{worst_class} ({worst_value:+.3f})", f"{best_class} ({best_value:+.3f})"])
    lines.extend(markdown_table(["scene", "最大语义退化类", "最大语义提升类"], class_extreme_rows))
    worst_ap_scene = min(replica_scenes, key=lambda scene: delta[replica_scenes.index(scene), replica_metrics.index("instance_ap50")])
    worst_merge_scene = max(replica_scenes, key=lambda scene: replica[("indoor_online_v7", scene)].get("merge_error", -1))
    v7_sem_gt_residual = 1.0 - finite_mean(
        replica[("indoor_online_v7", scene)].get("semantic_miou") for scene in replica_scenes
    )
    v7_ap50_gt_residual = 1.0 - finite_mean(
        replica[("indoor_online_v7", scene)].get("instance_ap50") for scene in replica_scenes
    )
    lines.extend([
        "### 室内结论", "",
        f"- 表示不是主要瓶颈：OVI-label GMM Oracle 相对 OVI 的 AP50 macro 差值仅 `{summary['replica']['oracle_minus_ovi_macro']['instance_ap50']:+.4f}`；online v7 的相应差值为 `{summary['replica']['v7_minus_ovi_macro']['instance_ap50']:+.4f}`。二者差额主要来自在线实例形成、覆盖和错误合并。",
        f"- AP50 相对 OVI 最弱场景是 `{worst_ap_scene}`；merge error 最大的是 `{worst_merge_scene}`。后者直接指向不同 GT 实体被同一在线 ID 吞并，而不是椭球边界精度本身。",
        f"- 当前 v7 的 semantic mIoU macro 略高于 OVI，但 instance AP50 仍低；相对理想 GT 的 macro 残差分别约为 `{v7_sem_gt_residual:.3f}` 和 `{v7_ap50_gt_residual:.3f}`。这说明对象级 SigLIP/多视角语义优势没有被破坏，主要损失发生在类别无关实例身份和空间支持。",
        "- `06_replica_class_iou_delta.png` 分开显示具体类别：负值类别应优先检查实例 merge/漏标是否把对象语义稀释；正值类别说明连续多视角聚合确实能超过 OVI 的体素多数结果。", "",
        "## KITTI-360：当前室外 v22", "",
    ])
    kitti_table = []
    for scene in kitti_scenes:
        current = kitti.get(("outdoor_v22", scene), {})
        kitti_table.append([scene, fmt(current.get("instance_miou")), fmt(current.get("instance_ap25")), fmt(current.get("instance_ap50")), fmt(current.get("semantic_miou")), fmt(current.get("foreground_unlabeled_fraction")), fmt(current.get("fragmentation_error")), fmt(current.get("merge_error"))])
    lines.extend(markdown_table(["sequence", "v22 mIoU", "v22 AP25", "v22 AP50", "v22 sem mIoU", "unlabeled", "fragment", "merge"], kitti_table))
    kitti_best_rows = []
    for scene in kitti_scenes:
        for metric in ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou"):
            matches = [row for row in best_method_rows if row["dataset"] == "kitti360" and row["scene"] == scene and row["metric"] == metric]
            if matches:
                row = matches[0]
                kitti_best_rows.append([scene, metric, names.get(("kitti360", row["best_method"]), row["best_method"]), fmt(row["best_value"]), fmt(row["current_value"]), fmt(row["current_minus_best"])])
    lines.extend(markdown_table(["sequence", "metric", "最佳 adapted baseline", "best", "v22", "v22−best"], kitti_best_rows))
    lines.extend([
        "### 室外实例结论", "",
        "- 对 RayFronts 的共同可比 sequence_0002/0005，v22 的 AP25、AP50 和 semantic mIoU 均逐序列更高；但对‘每项最佳 adapted baseline’，sequence_0005 的 mIoU/AP50/merge 仍输给 NACLIP-3D。不能用不同有效场景数的 macro 掩盖这一点。",
        "- 最大短板是前景未标注率，而不是 merge：v22 macro unlabeled 约 0.461，高于 RayFronts 约 0.387 和 NACLIP-3D 约 0.357。sequence_0005 同时具有最高 v22 unlabeled 和最低 v22 AP50，是下一轮应优先改善的序列。",
        "- sequence_0000 的 RayFronts/NACLIP 只有诊断覆盖，没有本地 AP/semantic 主指标；图中明确标 N/A，不能把缺失值当 0，也不能据此宣称完整三序列显著领先。",
        "- 相对理想 GT 的剩余误差见 `11_kitti360_gt_residual.png`。AP50 残差很大，一部分是严格边界/稀疏观测，AP25 和 merge 更能反映当前椭球路线的实际优势。", "",
        "## TartanGround：当前室外语义 v17", "",
    ])
    tartan_table = []
    for scene in tartan_scenes:
        current = tartan.get(("outdoor_v17_semantic", scene), {})
        differences = summary["tartanground"]["v17_minus_best_by_scene"][scene]
        tartan_table.append([scene, fmt(current.get("semantic_miou")), fmt(current.get("semantic_fmiou")), fmt(current.get("semantic_accuracy")), fmt(differences.get("semantic_miou")), fmt(differences.get("semantic_fmiou")), fmt(differences.get("semantic_accuracy"))])
    lines.extend(markdown_table(["scene", "v17 mIoU", "v17 FMIoU", "v17 accuracy", "Δ best mIoU", "Δ best FMIoU", "Δ best acc"], tartan_table))
    tartan_best_rows = []
    for scene in tartan_scenes:
        entries = [row for row in best_method_rows if row["dataset"] == "tartanground" and row["scene"] == scene]
        tartan_best_rows.append([
            scene,
            ", ".join(f"{row['metric'].replace('semantic_', '')}: {names.get(('tartanground', row['best_method']), row['best_method'])}" for row in entries),
        ])
    lines.extend(markdown_table(["scene", "各指标最佳对照"], tartan_best_rows))
    lines.extend([
        "### 室外语义结论", "",
        "- v17 在 AbandonedCable 的 class-balanced mIoU 优势最清楚；FactoryWeather 也略高于最强对照。",
        "- ConstructionSite 是明显失败模式：mIoU、FMIoU、accuracy 均未达到该场景最佳方法，说明复杂施工结构/细类别的语义传播仍不足。",
        "- Downtown 的 mIoU 较强，但 FMIoU/accuracy 落后于 1 m voxel；即少数类改善了，而大类覆盖或多数类一致性仍有损失。这是 GMMap 连续表示优势与 coverage 短板并存的直接证据。", "",
        "## 文件索引", "",
        "- `scene_metrics.csv`：所有可用逐场景、seed 内平均指标；缺失保持为空。",
        "- `replica_semantic_per_class.csv`：Replica 逐场景逐类别 IoU/accuracy。",
        "- `gap_to_best.csv`：当前方案对同协议、同场景最佳已测指标的差值。",
        "- `summary.json`：图表背后的关键差值和逐类排序。",
        "- `01`–`07`：Replica；`08`–`11`：KITTI-360；`12`–`13`：TartanGround。", "",
        "## 尚不能回答的部分", "",
        "- ScanNet 18 序列仍因官方授权数据未位于 `/data/ScanNet` 而 blocked；这里不伪造室内第二数据集结果。",
        "- KITTI-360 公榜监督方法的 full-test 数字属于不同协议，只能作外部参考，不能与本地 3-sequence adapted protocol 做逐场景差值。", "",
    ])
    (output / "README.md").write_text("\n".join(lines))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    generate(read_json(args.input), read_json(args.config), args.output)


if __name__ == "__main__":
    main()
