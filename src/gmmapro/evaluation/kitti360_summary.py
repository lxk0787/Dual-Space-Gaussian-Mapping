"""Summarize one frozen KITTI-360 official prediction tree.

The KITTI-360 scripts write aggregate AP/semantic JSON files, but our controlled
protocol additionally reports category-agnostic instance diagnostics per static
window.  This module keeps those two metric families separate and never drops a
window merely because its score is zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from gmmapro.evaluation.gmm_compression import fragmentation_merge_diagnostics
from gmmapro.evaluation.instance_partition import instance_iou_matrix
from gmmapro.evaluation.kitti360 import discover_windows, read_window_points


THING_LABELS = (11, 26)  # building, car in the pinned KITTI-360 protocol


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _official_static_directory(prediction_root: Path, kind: str) -> Path:
    """Accept both mapper ``kind/static`` and adapter ``kind`` layouts."""
    nested = prediction_root / kind / "static"
    flat = prediction_root / kind
    if (nested / "eval").is_dir():
        return nested
    if (flat / "eval").is_dir():
        return flat
    raise FileNotFoundError(
        f"no official {kind} evaluation directory under {prediction_root}"
    )


def retained_instance_ids(instance_dir: Path, stem: str) -> np.ndarray:
    predicted = np.load(instance_dir / f"{stem}.npy").astype(np.uint32)
    labels = [
        int(line.split()[0])
        for line in (instance_dir / f"{stem}.txt").read_text().splitlines()
        if line.strip()
    ]
    keep = np.asarray(
        [index + 1 for index, label in enumerate(labels) if label in THING_LABELS],
        dtype=np.uint32,
    )
    return np.where(np.isin(predicted, keep), predicted, 0).astype(np.uint32)


def instance_diagnostics(
    semantic_truth: np.ndarray,
    instance_truth: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float | int]:
    truth = np.where(
        np.isin(semantic_truth, THING_LABELS), instance_truth, 0
    ).astype(np.uint32)
    predicted = np.asarray(predicted, dtype=np.uint32)
    gt_ids, pred_ids, matrix = instance_iou_matrix(
        truth, predicted, minimum_region_vertices=10
    )
    matched = np.zeros(len(gt_ids), dtype=np.float64)
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        matched[rows] = matrix[rows, columns]
    return {
        "instance_miou": float(np.mean(matched)) if len(matched) else 0.0,
        "num_gt_instances": int(len(gt_ids)),
        "num_predicted_instances": int(len(pred_ids)),
        **fragmentation_merge_diagnostics(truth, predicted),
    }


def summarize_prediction_tree(
    dataset_root: Path,
    sequence: int,
    prediction_root: Path,
    *,
    required_stems: Iterable[str] | None = None,
) -> dict[str, Any]:
    semantic_dir = _official_static_directory(prediction_root, "semantic")
    instance_dir = _official_static_directory(prediction_root, "instance")
    semantic_official = _load_json(
        semantic_dir / "eval/resultPixelLevelSemanticLabeling.json"
    )
    instance_official = _load_json(
        instance_dir / "eval/resultInstanceLevelSemanticLabeling.json"
    )["averages"]
    windows = {
        window.prediction_stem: window
        for window in discover_windows(dataset_root, sequence, "train")
        if window.kind == "static"
    }
    if required_stems is None:
        stems = sorted(path.stem for path in semantic_dir.glob("*.npy"))
    else:
        stems = list(required_stems)
    if not stems:
        raise ValueError(f"no static semantic predictions in {semantic_dir}")

    rows: dict[str, Any] = {}
    for stem in stems:
        if stem not in windows:
            raise ValueError(f"prediction {stem} has no matching official static window")
        window = windows[stem]
        gt = read_window_points(window.path)
        semantic_prediction = np.load(semantic_dir / f"{stem}.npy")
        if len(semantic_prediction) != len(gt["semantic"]):
            raise ValueError(f"semantic prediction length mismatch for {stem}")
        predicted_instances = retained_instance_ids(instance_dir, stem)
        if len(predicted_instances) != len(gt["instance"]):
            raise ValueError(f"instance prediction length mismatch for {stem}")
        rows[stem] = instance_diagnostics(
            gt["semantic"], gt["instance"], predicted_instances
        )

    macro_keys = (
        "instance_miou",
        "foreground_unlabeled_fraction",
        "fragmentation_error",
        "merge_error",
    )
    macro = {
        key: float(np.mean([float(row[key]) for row in rows.values()]))
        for key in macro_keys
    }
    metrics = {
        "semantic_miou": float(semantic_official["averageScoreClasses"]),
        "semantic_category_miou": float(
            semantic_official["averageScoreCategories"]
        ),
        "instance_ap": float(instance_official["allAp"]),
        "instance_ap25": float(instance_official["allAp25%"]),
        "instance_ap50": float(instance_official["allAp50%"]),
        **macro,
    }
    return {
        "schema_version": 1,
        "dataset": "KITTI-360",
        "sequence": int(sequence),
        "prediction_root": str(prediction_root.resolve()),
        "num_static_windows": len(rows),
        "metrics": metrics,
        "per_static_window": rows,
        "official": {
            "semantic": semantic_official,
            "instance": instance_official,
        },
    }
