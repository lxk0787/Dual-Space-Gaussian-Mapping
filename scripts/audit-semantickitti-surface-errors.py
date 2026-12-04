#!/usr/bin/env python3
"""Diagnose fixed seq08 development predictions without changing any labels."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, remap_official
from gmmapro.evaluation.surface_error_audit import SurfaceErrorAudit, CATEGORY_NAMES, class_category_counts
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels


def main(args):
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    source = args.input_run
    config = json.loads((source/"resolved_config.json").read_text())
    manifest = json.loads((source/"manifest.json").read_text())
    if (manifest.get("failures") or manifest["selected_frames"] != list(range(100))
            or config["dataset"]["sequence"] != 8):
        raise ValueError("only successful frozen sequence08 frames0..99 development input allowed")
    radius = float(config["evaluation"]["official_max_distance_m"])
    with np.load(source/"raw_predictions/gmmap.npz", allow_pickle=False) as raw:
        surface = raw["xyz"].copy()
        labels = remap_official(raw["labels"])
    audit = SurfaceErrorAudit(surface, labels, radius)
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path(config["dataset"]["root"]),
        sequence=8, start=0, end=100, max_depth_m=float(config["dataset"]["max_depth_m"]), require_images=False))
    args.output.mkdir(parents=True)
    (args.output/"codes").mkdir()
    report = {"schema":"frozen-surface-error-audit-v1", "status":"running", "failures":[],
        "sequence":8, "seed":0, "frames":[], "categories":CATEGORY_NAMES[1:],
        "diagnostic_only":True, "gt_never_used_to_modify_predictions":True,
        "scope":"final frozen full-scan map projection; not prefix-causal or official method metric",
        "source":record(source/"manifest.json"), "resolved_config":record(source/"resolved_config.json"),
        "surface":record(source/"raw_predictions/gmmap.npz"), "code":record(__file__),
        "max_distance_m":radius, "class_names":[OFFICIAL_CLASS_NAMES[i] for i in range(1,20)],
        "limitations":["no_sample does not imply absent continuous Gaussian geometry",
                        "competing support is an oracle diagnostic, not an achievable accuracy claim"]}
    all_counts, visible_counts, input_correct_loss = [np.zeros((19,4),np.int64) for _ in range(3)]
    started = time.perf_counter()
    try:
        for frame in range(100):
            scan = dataset.read_scan(frame)
            xyz = dataset.scan_world_points(frame, scan)
            pred_path = source/f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"
            frozen = remap_official(unpack_panoptic_labels(np.fromfile(pred_path,np.uint32))[0])
            # Actual evaluator uses float32 scan coordinates before nearest query.
            # Read GT only for diagnostic accounting; frozen output never changes.
            gt = remap_official(unpack_panoptic_labels(dataset.read_packed_labels(frame))[0])
            codes, predicted, _ = audit.classify(np.asarray(xyz,np.float32), gt)
            if not np.array_equal(predicted, frozen):
                raise ValueError(f"frozen projection mismatch at frame{frame}; no diagnostic accepted")
            _, indices = dataset.project_scan_depth(scan, return_indices=True)
            mask = indices >= 0
            winners = indices[mask]
            cache_path = source/f"frozen_predictions/{frame:06d}.npz"
            with np.load(cache_path, allow_pickle=False) as cache:
                input_labels = remap_official(cache["labels"][mask])
            counts = class_category_counts(gt, codes)
            visible = class_category_counts(gt[winners], codes[winners])
            correct_input = input_labels == gt[winners]
            lost = class_category_counts(gt[winners][correct_input], codes[winners][correct_input])
            all_counts += counts
            visible_counts += visible
            input_correct_loss += lost
            np.savez_compressed(args.output/f"codes/{frame:06d}.npz", codes=codes)
            report["frames"].append({"frame_id":frame, "full_scan_counts":counts.tolist(),
                "visible_counts":visible.tolist(), "input_correct_counts":lost.tolist(),
                "prediction":record(pred_path), "input_prediction":record(cache_path)})
        report.update(status="complete", full_scan_counts=all_counts.tolist(),
            visible_counts=visible_counts.tolist(), input_correct_counts=input_correct_loss.tolist())
    except Exception as error:
        report.update(status="failed", failures=[{"type":type(error).__name__,"message":str(error)}])
        raise
    finally:
        report["elapsed_s"] = time.perf_counter()-started
        (args.output/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":report["status"],"elapsed_s":report["elapsed_s"],
        "full_scan_category_counts":all_counts.sum(axis=0).tolist(),
        "input_correct_category_counts":input_correct_loss.sum(axis=0).tolist()}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run",type=Path,default=Path("/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0"))
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args())
