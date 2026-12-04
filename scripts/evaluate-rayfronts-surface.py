#!/usr/bin/env python3
"""Evaluate an external semantic surface with RayFronts' exact code path.

Run this script in the pinned Python 3.11 RayFronts-compatible environment.  It
uses RayFronts' own round-to-grid voxelization, sklearn BallTree alignment, and
metric implementation, while recording artifact hashes for auditability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch

# RayFronts eagerly imports its optional Rerun visualizer even though this
# headless evaluator never calls it.  The installed Rerun wheel requires a
# newer Python than the pinned official RayFronts environment, so keep the
# official metric modules importable without altering their source.
sys.modules.setdefault("rerun", types.ModuleType("rerun"))
import eval_utils
from rayfronts import geometry3d as g3d


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xyz-key", default="prediction_surface_xyz")
    parser.add_argument("--label-key", default="prediction_surface_labels")
    parser.add_argument("--voxel-m", type=float, default=1.0)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--class-count", type=int, required=True)
    parser.add_argument(
        "--rayfronts-root", type=Path, default=Path("/data/external/RayFronts")
    )
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, torch.Tensor):
        return json_ready(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return json_ready(value.item())
        return [json_ready(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


@torch.inference_mode()
def main():
    args = parse_args()
    if args.voxel_m <= 0.0 or args.knn_k <= 0 or args.class_count <= 1:
        raise ValueError("invalid official evaluation configuration")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ground_truth = torch.load(
        args.ground_truth, map_location="cpu", weights_only=True
    )
    with np.load(args.prediction) as archive:
        prediction_xyz = torch.from_numpy(
            np.asarray(archive[args.xyz_key], np.float32)
        ).to(device)
        prediction_label = torch.from_numpy(
            np.asarray(archive[args.label_key], np.int64)
        ).to(device)
    if prediction_xyz.ndim != 2 or prediction_xyz.shape[1] != 3:
        raise ValueError("prediction coordinates must have shape Nx3")
    if len(prediction_xyz) != len(prediction_label):
        raise ValueError("prediction coordinates and labels differ in length")
    if torch.any(prediction_label < 0) or torch.any(
        prediction_label >= args.class_count
    ):
        raise ValueError("prediction label lies outside the configured classes")

    prediction_onehot = torch.nn.functional.one_hot(
        prediction_label, args.class_count
    )
    prediction_voxel_xyz, prediction_voxel_onehot = (
        g3d.pointcloud_to_sparse_voxels(
            prediction_xyz,
            args.voxel_m,
            prediction_onehot,
            aggregation="sum",
        )
    )
    prediction_voxel_label = torch.argmax(prediction_voxel_onehot, dim=-1)
    ground_truth_xyz = ground_truth["semseg_gt_xyz"].to(device)
    ground_truth_label = ground_truth["semseg_gt_label"].to(device)
    _, aligned_prediction = eval_utils.align_labels_with_knn(
        ground_truth_xyz,
        ground_truth_label,
        prediction_voxel_xyz,
        prediction_voxel_label,
        k=args.knn_k,
    )
    tp, fp, fn, tn = eval_utils.eval_gt_pred(
        aligned_prediction, ground_truth_label, args.class_count
    )
    iou = tp / (tp + fp + fn)
    frequency = tp + fn
    iou[frequency == 0] = torch.nan
    frequency_weight = frequency / torch.sum(frequency)
    metrics = {
        "miou": torch.nanmean(iou),
        "fmiou": torch.nansum(frequency_weight * iou),
        "accuracy": torch.mean(
            (
                aligned_prediction[ground_truth_label != 0]
                == ground_truth_label[ground_truth_label != 0]
            ).float()
        ),
        "per_class_iou": iou,
        "per_class_accuracy": tp / torch.maximum(tp + fn, torch.ones_like(tp)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "official_aligned_prediction.npz",
        xyz=ground_truth_xyz.cpu().numpy(),
        ground_truth=ground_truth_label.cpu().numpy(),
        prediction=aligned_prediction.cpu().numpy(),
        prediction_voxel_xyz=prediction_voxel_xyz.cpu().numpy(),
        prediction_voxel_labels=prediction_voxel_label.cpu().numpy(),
    )
    summary = {
        "schema_version": 1,
        "condition": "RayFronts exact external semantic surface evaluation",
        "metrics": metrics,
        "ground_truth_voxels": len(ground_truth_xyz),
        "input_prediction_points": len(prediction_xyz),
        "prediction_voxels": len(prediction_voxel_xyz),
        "protocol": {"voxel_m": args.voxel_m, "knn_k": args.knn_k},
        "artifacts": {
            "ground_truth": {
                "path": str(args.ground_truth),
                "bytes": args.ground_truth.stat().st_size,
                "sha256": sha256(args.ground_truth),
            },
            "prediction": {
                "path": str(args.prediction),
                "bytes": args.prediction.stat().st_size,
                "sha256": sha256(args.prediction),
                "xyz_key": args.xyz_key,
                "label_key": args.label_key,
            },
        },
        "rayfronts_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.rayfronts_root, text=True
        ).strip(),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    summary = json_ready(summary)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
