#!/usr/bin/env python3
"""GT semantic-class conditioned GMM capacity oracle on the frozen surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "OVI-MAP"))

from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    allocations_for_budgets,
    decode_model,
    fit_per_instance_hierarchies,
    model_for_budget,
    save_model,
    surface_labels,
    surface_positions,
    write_labeled_surface,
)
from scripts.eval_sem_seg import eval_per_class_IoU  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt-semantic", required=True)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--support-sigma", type=float, default=3.0)
    parser.add_argument("--covariance-floor-m", type=float, default=0.01)
    parser.add_argument("--score-mode", default="max_mahalanobis_support")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    gt_path = Path(args.gt_semantic).resolve()
    surface = PlyData.read(str(gt_path))
    points = surface_positions(surface)
    labels = surface_labels(surface).astype(np.uint32)
    allocations = allocations_for_budgets(labels, [args.budget])
    hierarchies = fit_per_instance_hierarchies(
        points,
        labels,
        allocations,
        covariance_floor_m=args.covariance_floor_m,
    )
    model = model_for_budget(
        hierarchies,
        allocations[args.budget],
        args.budget,
        args.covariance_floor_m,
        args.support_sigma,
    )
    accounting = save_model(model, output / "semantic_class_gmm.bin")
    predicted, diagnostics = decode_model(
        model,
        points,
        candidate_components=128,
        workers=-1,
        score_mode=args.score_mode,
        source_labels_for_audit=labels,
    )
    prediction_path = output / "pred_semantic.ply"
    write_labeled_surface(
        surface,
        predicted,
        prediction_path,
        "GT semantic-class conditioned GMM capacity oracle; no instances or VLM",
    )
    _, class_names, _, valid_ids = init_label_colormap("Replica")
    work = output / "eval"
    work.mkdir(exist_ok=True)
    metrics = eval_per_class_IoU(
        [{"sem_mesh_f": str(gt_path), "res_folder": str(work)}],
        [{"sem_mesh_f": str(prediction_path), "res_folder": str(work)}],
        valid_ids,
        class_names,
    )
    result = {
        "schema_version": 1,
        "scene": args.scene,
        "status": "success",
        "oracle_name": "GT-3D semantic class -> independently fitted GMM",
        "interpretation": (
            "Semantic boundary-conditioned representation ceiling. It uses GT 3D "
            "classes for fitting and is not an online or open-vocabulary result."
        ),
        "config": vars(args),
        "metrics": metrics,
        "unlabeled_fraction_gt_foreground": float(
            np.mean(predicted[labels != 0] == 0)
        ),
        "component_allocation": {
            str(key): int(value) for key, value in allocations[args.budget].items()
        },
        "model": accounting,
        "decoder": diagnostics,
        "prediction": str(prediction_path),
    }
    with (output / "metrics.json").open("w") as destination:
        json.dump(result, destination, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
