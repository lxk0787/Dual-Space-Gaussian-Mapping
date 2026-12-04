#!/usr/bin/env python3
"""Evaluate any global semantic/instance surface on SemanticKITTI scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-distance-m", type=float, default=0.5)
    parser.add_argument('--query-workers', type=int, default=1)
    parser.add_argument("--derive-instances", action="store_true")
    parser.add_argument("--semantic-kitti-api", type=Path, default=Path("/data/external/semantic-kitti-api"))
    parser.add_argument("--four-d-stop-root", type=Path, default=Path("/data/external/4D-StOP"))
    parser.add_argument("--skip-official-scripts", action="store_true")
    return parser.parse_args()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from gmmapro.evaluation.semantic_kitti import (
        FINDANYTHING_RAW_CLASSES, SemanticKittiProtocol, SurfaceScanProjector,
        evaluate_instance_arrays, evaluate_semantic_arrays, protocol_point_mask,
        semantic_metrics_from_confusion,
        write_scan_prediction,
    )
    from gmmapro.outdoor import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels
    from gmmapro.evaluation.kitti360 import cluster_surface_instances

    with np.load(args.surface) as payload:
        xyz = np.asarray(payload["xyz"], np.float32)
        labels = np.asarray(payload["labels"], np.uint16)
        instance = np.asarray(payload["instance_ids"], np.int64) if "instance_ids" in payload else np.zeros(len(xyz), np.int64)
    thing_ids = (10, 11, 15, 18, 20, 30, 31, 32)
    if args.derive_instances and not np.any(instance > 0):
        instance = cluster_surface_instances(
            xyz, labels, instance_label_ids=thing_ids, radius_m=1.0,
            radius_by_label={10: 1.0, 11: 0.5, 15: 0.5, 18: 1.5, 20: 1.5, 30: 0.4, 31: 0.6, 32: 0.6},
            min_points=5,
        )
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        root=args.dataset_root, sequence=args.sequence, start=args.start, end=args.end,
        step=args.step, max_depth_m=10.0, require_images=False,
    ))
    projector = SurfaceScanProjector(xyz, labels, instance)
    prediction_root = args.output / "predictions"
    prediction_dir = prediction_root / "sequences" / f"{args.sequence:02d}" / "predictions"
    official_confusion = np.zeros((20, 20), np.int64)
    paper_confusion = np.zeros((len(FINDANYTHING_RAW_CLASSES) + 1,) * 2, np.int64)
    official_instance_rows = []
    paper_instance_rows = []
    coverage = []
    for frame_id in dataset.selected_indices():
        scan = dataset.read_scan(frame_id)
        pred_sem, pred_inst, distance = projector.project(dataset.scan_world_points(frame_id, scan), max_distance_m=args.max_distance_m, query_workers=args.query_workers)
        write_scan_prediction(prediction_dir / f"{frame_id:06d}.label", pred_sem, pred_inst)
        gt_sem, gt_inst = unpack_panoptic_labels(dataset.read_packed_labels(frame_id))
        official = SemanticKittiProtocol("official")
        official_mask = protocol_point_mask(gt_sem, None, None, None, official)
        row = evaluate_semantic_arrays(pred_sem, gt_sem, official_mask, official)
        official_confusion += np.asarray(row["confusion"], np.int64)
        paper = SemanticKittiProtocol("findanything_reconstructed", max_depth_m=10.0)
        paper_mask = protocol_point_mask(gt_sem, dataset.scan_camera_points(scan), dataset.intrinsics, dataset.image_size, paper)
        row = evaluate_semantic_arrays(pred_sem, gt_sem, paper_mask, paper)
        paper_confusion += np.asarray(row["confusion"], np.int64)
        official_instance_rows.append(evaluate_instance_arrays(
            pred_sem, pred_inst, gt_sem, gt_inst, official_mask, official,
            thing_raw_ids=thing_ids, minimum_region_vertices=50,
        ))
        paper_instance_rows.append(evaluate_instance_arrays(
            pred_sem, pred_inst, gt_sem, gt_inst, paper_mask, paper,
            thing_raw_ids=thing_ids, minimum_region_vertices=50,
        ))
        coverage.append(float(np.mean(distance <= args.max_distance_m)))
    official_metrics = semantic_metrics_from_confusion(official_confusion, class_count=19)
    paper_metrics = semantic_metrics_from_confusion(paper_confusion, class_count=len(FINDANYTHING_RAW_CLASSES))
    def aggregate_instance(rows):
        keys = tuple(rows[0]["metrics"]) if rows else ()
        output = {key: float(np.mean([row["metrics"][key] for row in rows])) for key in keys}
        output.update({
            "matched_instance_miou": float(np.mean([row["matched_instance_miou"] for row in rows])) if rows else 0.0,
            "scan_macro_gt_instances": float(np.mean([row["num_gt_instances"] for row in rows])) if rows else 0.0,
            "scan_macro_predicted_instances": float(np.mean([row["num_predicted_instances"] for row in rows])) if rows else 0.0,
            "evaluated_points": int(sum(row["evaluated_points"] for row in rows)),
            "thing_points": int(sum(row["thing_points"] for row in rows)),
        })
        return output
    official_instance_macro = aggregate_instance(official_instance_rows)
    paper_instance_macro = aggregate_instance(paper_instance_rows)
    result = {
        "sequence": args.sequence,
        "query_workers": args.query_workers,
        "frames": len(dataset),
        "surface": str(args.surface.resolve()),
        "surface_points": len(xyz),
        "predicted_instances": len(projector.instance_id_map),
        "coverage_within_knn": float(np.mean(coverage)),
        "semantic_official": official_metrics,
        "semantic_findanything_reconstructed": paper_metrics,
        "instance_scan_macro": official_instance_macro,
        "instance_official_scan_macro": official_instance_macro,
        "instance_findanything_reconstructed_scan_macro": paper_instance_macro,
        "official_api": {"ran": False, "commands": []},
    }
    all_labels = sorted(dataset.label_dir.glob("*.label"))
    if not args.skip_official_scripts and len(dataset) == len(all_labels):
        import yaml
        cfg = yaml.safe_load((args.semantic_kitti_api / "config" / "semantic-kitti.yaml").read_text(encoding="utf-8"))
        cfg["split"]["valid"] = [args.sequence]
        cfg_path = args.output / "official_eval_config.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
        commands = [
            [sys.executable, str(args.semantic_kitti_api / "evaluate_semantics.py"), "-d", str(dataset.dataset_root), "-p", str(prediction_root), "-s", "valid", "-dc", str(cfg_path), "--codalab", str(args.output / "official_semantic")],
            [sys.executable, str(args.semantic_kitti_api / "evaluate_panoptic.py"), "-d", str(dataset.dataset_root), "-p", str(prediction_root), "-s", "valid", "-dc", str(cfg_path), "--output", str(args.output / "official_panoptic")],
            [sys.executable, str(args.four_d_stop_root / "utils" / "evaluate_4dpanoptic.py"), "-d", str(dataset.dataset_root), "-p", str(prediction_root), "-s", "valid", "-dc", str(cfg_path)],
        ]
        (args.output / "official_semantic").mkdir(parents=True, exist_ok=True)
        (args.output / "official_panoptic").mkdir(parents=True, exist_ok=True)
        records = []
        for command in commands:
            completed = subprocess.run(command, text=True, capture_output=True)
            records.append({"command": command, "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr})
        scores = {}
        for name in ("official_semantic", "official_panoptic"):
            score_path = args.output / name / "scores.txt"
            values = {}
            if score_path.is_file():
                for line in score_path.read_text(encoding="utf-8").splitlines():
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    try:
                        values[key.strip()] = float(value.strip())
                    except ValueError:
                        values[key.strip()] = value.strip()
            scores[name] = values or None
        patterns = {
            "lstq": r"LSTQ:\s*([0-9.eE+-]+)",
            "association_quality": r"S_assoc \(LAQ\):\s*([0-9.eE+-]+)",
            "classification_quality": r"S_cls \(LSQ\):\s*([0-9.eE+-]+)",
            "things_iou": r"things_iou:\s*([0-9.eE+-]+)",
            "stuff_iou": r"stuff_iou:\s*([0-9.eE+-]+)",
        }
        four_d = {}
        if records[-1]["returncode"] == 0:
            for key, pattern in patterns.items():
                match = re.search(pattern, records[-1]["stdout"])
                if match:
                    four_d[key] = float(match.group(1))
        scores["four_d_panoptic"] = four_d or None
        result["official_api"] = {"ran": True, "commands": records, "scores": scores}
    write_json(args.output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
