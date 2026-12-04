#!/usr/bin/env python3
"""Run KITTI-360's official 3D instance evaluator without patching upstream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti360-scripts-root", type=Path, default=Path("/data/external/kitti360Scripts"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--ground-truth-list", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.ground_truth_list.is_file():
        raise FileNotFoundError(args.ground_truth_list)
    if not args.predictions_root.is_dir():
        raise FileNotFoundError(args.predictions_root)
    args.export_dir.mkdir(parents=True, exist_ok=True)
    import os

    os.environ["KITTI360_DATASET"] = str(args.dataset_root)
    os.environ["KITTI360_RESULTS"] = str(args.predictions_root)
    os.environ["KITTI360_EXPORT_DIR"] = str(args.export_dir)
    sys.path.insert(0, str(args.kitti360_scripts_root))
    import PIL

    if not hasattr(PIL, "PILLOW_VERSION"):
        PIL.PILLOW_VERSION = PIL.__version__
    import numpy as np

    if not hasattr(np, "float"):
        np.float = float
    if "bool" not in np.__dict__:
        np.bool = bool
    from kitti360scripts.evaluation.semantic_3d import evalInstanceLevelSemanticLabeling as official

    class Annotation3DInstanceCompat:
        def __init__(self, mesh_vert_instances, mesh_vert_conf, instance_id):
            self.instance_id = int(instance_id)
            self.labelId = int(instance_id // 1000)
            mask = mesh_vert_instances == instance_id
            self.vert_count = int(np.count_nonzero(mask))
            self.med_dist = -1
            self.dist_conf = float(np.mean(mesh_vert_conf[mask])) if np.any(mask) else 0.0

        def to_dict(self):
            return {
                "instance_id": self.instance_id,
                "labelId": self.labelId,
                "vert_count": self.vert_count,
                "med_dist": self.med_dist,
                "dist_conf": self.dist_conf,
            }

    official.Annotation3DInstance = Annotation3DInstanceCompat

    official.args.kitti360Path = str(args.dataset_root)
    official.args.groundTruthListFile = str(args.ground_truth_list)
    official.args.predictionPath = str(args.predictions_root)
    official.args.predictionWalk = None
    official.args.exportFile = str(args.export_dir / "resultInstanceLevelSemanticLabeling.json")
    official.args.gtInstancesFile = str(args.export_dir / "gtInstances.json")
    official.args.quiet = bool(args.quiet)
    official.args.JSONOutput = True
    official.args.colorized = False
    ground_truth = official.getGroundTruth(official.args.groundTruthListFile)
    predictions = [official.getPrediction(official.args, gt) for gt in ground_truth]
    official.evaluateImgLists(predictions, ground_truth, official.args)
    result = Path(official.args.exportFile)
    if not result.is_file():
        raise RuntimeError(f"official evaluator did not write {result}")
    print(json.dumps({"result": str(result), "windows": len(ground_truth)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
