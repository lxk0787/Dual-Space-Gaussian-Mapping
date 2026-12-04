#!/usr/bin/env python3
"""Run unchanged OVI metrics for one already-kNN-projected scene."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = PROJECT_ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(OVI_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.eval_inst_seg import assign_pred_inst_to_gt_inst  # noqa: E402
from scripts.eval_sem_seg import (  # noqa: E402
    eval_per_class_IoU,
    map_gt_mesh,
    map_pred_mesh,
)
from scripts.eval_utils import evaluate, init  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402
from gmmapro.evaluation.instance_partition import (  # noqa: E402
    instance_partition_diagnostics,
)
from gmmapro.evaluation.zero_prediction import (  # noqa: E402
    zero_instance_prediction_metrics,
)
from gmmapro.evaluation.semantic_metrics import ovi_semantic_summary  # noqa: E402


def vertex_count(path):
    return len(PlyData.read(str(path))["vertex"])


def json_finite(value):
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gt-instance", required=True)
    parser.add_argument("--gt-semantic", required=True)
    parser.add_argument("--pred-instance", required=True)
    parser.add_argument("--pred-semantic", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", default="Replica")
    args = parser.parse_args()

    paths = {
        "gt_instance": Path(args.gt_instance).resolve(),
        "gt_semantic": Path(args.gt_semantic).resolve(),
        "pred_instance": Path(args.pred_instance).resolve(),
        "pred_semantic": Path(args.pred_semantic).resolve(),
    }
    counts = {name: vertex_count(path) for name, path in paths.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(
            "official OVI evaluation requires predictions projected to the GT "
            "vertex sequence; counts differ: {}".format(counts)
        )
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    gt_instance_labels = PlyData.read(str(paths["gt_instance"]))["vertex"]["label"]
    predicted_instance_labels = PlyData.read(str(paths["pred_instance"]))["vertex"]["label"]
    if np.count_nonzero(predicted_instance_labels) == 0:
        # Released OVI code divides 0/(0+0) when a complete mapping run emits
        # no foreground instance.  Preserve the official path for every normal
        # run and define only this mathematically degenerate operating point as
        # zero precision/recall/IoU instead of dropping the scene.
        instance_metrics = zero_instance_prediction_metrics(gt_instance_labels)
    else:
        instance_metrics = assign_pred_inst_to_gt_inst(
            str(paths["gt_instance"]), str(paths["pred_instance"]), str(work_dir)
        )
    partition_diagnostics = instance_partition_diagnostics(
        gt_instance_labels, predicted_instance_labels
    )
    _, labels, _, valid_ids = init_label_colormap(args.task)
    gt_config = {
        "sem_mesh_f": str(paths["gt_semantic"]),
        "inst_mesh_f": str(paths["gt_instance"]),
        "res_folder": str(work_dir),
    }
    pred_config = {
        "sem_mesh_f": str(paths["pred_semantic"]),
        "inst_mesh_f": str(paths["pred_instance"]),
        "res_folder": str(work_dir),
    }
    semantic_metrics = eval_per_class_IoU(
        [gt_config], [pred_config], valid_ids, labels
    )
    gt_semantic_labels = PlyData.read(str(paths["gt_semantic"]))["vertex"]["label"]
    predicted_semantic_labels = PlyData.read(
        str(paths["pred_semantic"])
    )["vertex"]["label"]
    semantic_supplement = ovi_semantic_summary(
        gt_semantic_labels, predicted_semantic_labels, valid_ids
    )
    gt_file = map_gt_mesh(gt_config)
    pred_file = map_pred_mesh(pred_config)
    init(args.task)
    semantic_instance = evaluate(
        str(work_dir), [pred_file], [gt_file], str(work_dir)
    )
    metrics = dict(instance_metrics)
    metrics.update(partition_diagnostics["metrics"])
    metrics.update(
        {
            "semantic_miou": semantic_metrics["semantic_miou"],
            "semantic_macc": semantic_metrics["semantic_macc"],
            **semantic_supplement,
            "semantic_instance_ap25": float(semantic_instance["all_ap_25%"]),
            "semantic_instance_ap50": float(semantic_instance["all_ap_50%"]),
            "semantic_instance_ap_all": float(semantic_instance["all_ap"]),
        }
    )
    result = {
        "schema_version": 1,
        "scene": args.scene,
        "seed": args.seed,
        "status": "success",
        "metrics": metrics,
        "vertex_counts": counts,
        "semantic_per_class": semantic_metrics["per_class"],
        "semantic_instance_per_class": semantic_instance["classes"],
        "instance_partition_diagnostics": partition_diagnostics,
        "definitions": {
            "instance_ap_alias": (
                "released eval_inst_seg.py mean precision at one IoU threshold; "
                "paper table names this AP; it is not one-to-one matched"
            ),
            "one_to_one_instance_metrics": (
                "supplemental maximum-cardinality bipartite matching; official OVI "
                "aliases above remain unchanged"
            ),
            "semantic_instance_ap_all": "mean AP at IoU 0.50:0.05:0.95",
            "semantic_fmiou": (
                "RayFronts-style frequency-weighted IoU: per-class IoU weighted "
                "by GT frequency, including class 0/background when present"
            ),
        },
        "inputs": {name: str(path) for name, path in paths.items()},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as destination:
        json.dump(
            json_finite(result), destination, indent=2, sort_keys=True, allow_nan=False
        )


if __name__ == "__main__":
    main()
