#!/usr/bin/env python3
"""Evaluate RayFronts, OVI, and GMMap on the OVI-18 NYU40 surface protocol."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
import torch


ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = ROOT / "third_party/OVI-MAP"
sys.path[:0] = [str(ROOT / "src"), str(OVI_ROOT)]
from gmmapro.semantics import classify_ovi_instances  # noqa: E402
from scripts.utils.semantic_const import NYU_40  # noqa: E402
from scripts.utils.text_embedding import TextEmbedder  # noqa: E402


SCENES = (
    "scene0011_00", "scene0011_01", "scene0050_00", "scene0050_01",
    "scene0050_02", "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02", "scene0231_00",
    "scene0231_01", "scene0231_02", "scene0378_00", "scene0378_01",
    "scene0378_02", "scene0518_00",
)
METHOD_DIRS = {
    "ovi_tsdf": "ovi_tsdf",
    "gmmap_ovi_instance_gmm": "gmmap_ovi_instance_gmm",
}
IGNORED = {
    "without_structure": {
        "wall", "floor", "ceiling", "door", "window",
        "otherstructure", "otherfurniture", "otherprop",
    },
    "with_structure": {"otherstructure", "otherfurniture", "otherprop"},
}


class CachedTextEmbedder:
    """Cache fixed label embeddings while preserving OVI's classifier math."""

    def __init__(self, base):
        self.base = base
        self.text = {}
        self.canonical = None

    def get_text_embed(self, labels):
        key = tuple(labels)
        if key not in self.text:
            self.text[key] = self.base.get_text_embed(labels)
        return self.text[key]

    def get_canonical_text_embed(self):
        if self.canonical is None:
            self.canonical = self.base.get_canonical_text_embed()
        return self.canonical


def positions(ply: PlyData) -> np.ndarray:
    return np.column_stack([ply["vertex"][axis] for axis in "xyz"]).astype(np.float32)


def unique_run(roots, method, scene, seed) -> Path:
    candidates = [root / method / scene / f"seed-{seed}" for root in roots]
    candidates = [path for path in candidates if path.is_dir()]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one {method}/{scene}/seed-{seed}, got {candidates}")
    return candidates[0]


def class_definition(condition: str):
    ids = [index + 1 for index, name in enumerate(NYU_40)
           if name not in IGNORED[condition]]
    return ids, ["background"] + [NYU_40[index - 1] for index in ids]


def semantic_metrics(gt, pred, valid_ids):
    valid_ids = list(valid_ids)
    gt = np.asarray(gt, np.int64)
    pred = np.asarray(pred, np.int64)
    mask = np.isin(gt, valid_ids)
    gt, pred = gt[mask], pred[mask]
    pred[np.logical_not(np.isin(pred, valid_ids))] = 0
    per_class = {}
    total = len(gt)
    weighted_iou = 0.0
    correct = int(np.count_nonzero(gt == pred))
    for class_id in valid_ids:
        gt_mask, pred_mask = gt == class_id, pred == class_id
        support = int(np.count_nonzero(gt_mask))
        if support == 0:
            continue
        tp = int(np.count_nonzero(gt_mask & pred_mask))
        fp = int(np.count_nonzero(~gt_mask & pred_mask))
        fn = support - tp
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        accuracy = tp / support
        weighted_iou += (support / total) * iou
        per_class[NYU_40[class_id - 1]] = {
            "iou": iou, "accuracy": accuracy, "support": support,
            "tp": tp, "fp": fp, "fn": fn,
        }
    return {
        "semantic_miou": float(np.mean([v["iou"] for v in per_class.values()])),
        "semantic_macc": float(np.mean([v["accuracy"] for v in per_class.values()])),
        "semantic_fmiou": float(weighted_iou),
        "semantic_accuracy": float(correct / total),
        "num_present_classes": len(per_class),
        "evaluated_vertices": total,
        "per_class": per_class,
    }


def classify_instance_run(run, label_names, valid_ids, embedder, device):
    instance_path = run / "postprocessed/instance_map_gt.ply"
    candidates = sorted((run / "cropformer_inst").glob("inst_sem_*.pkl"))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one object feature table: {candidates}")
    with candidates[0].open("rb") as source:
        table = pickle.load(source)
    mapping, skipped = classify_ovi_instances(
        table, label_names, [0] + list(valid_ids), embedder, device)
    instance = np.asarray(PlyData.read(str(instance_path))["vertex"]["label"], np.int64)
    prediction = np.zeros(len(instance), np.int64)
    for instance_id, semantic_id in mapping.items():
        prediction[instance == instance_id] = semantic_id
    return prediction, {
        "source_run": str(run.resolve()), "instance_surface": str(instance_path.resolve()),
        "object_feature_table": str(candidates[0].resolve()),
        "classified_instances": len(mapping), "skipped_single_view_instances": skipped,
    }


def project_rayfronts(run, gt_xyz):
    artifact = run / "semantic_prediction.pt"
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    xyz = payload["semseg_pred_xyz"].numpy()
    label = payload["semseg_pred_nyu40_id"].numpy().astype(np.int64)
    distance, index = cKDTree(xyz).query(gt_xyz, k=1, workers=-1)
    prediction = np.zeros(len(gt_xyz), np.int64)
    matched = distance < 0.05
    prediction[matched] = label[index[matched]]
    return prediction, {
        "source_run": str(run.resolve()), "prediction_artifact": str(artifact.resolve()),
        "source_points": len(xyz), "matched_vertices": int(matched.sum()),
        "matched_fraction": float(matched.mean()), "distance_threshold_m": 0.05,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ovi-root", type=Path, action="append", default=[])
    parser.add_argument("--gmmap-root", type=Path, action="append", default=[])
    parser.add_argument("--rayfronts-root", type=Path, action="append", default=[])
    parser.add_argument("--gt-root", type=Path, default=Path("/data/ovi_cache/gt/scannet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--methods", default="rayfronts_naradio,ovi_tsdf,gmmap_ovi_instance_gmm")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("set CUDA_DEVICE_ORDER=PCI_BUS_ID before launch")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("explicit CUDA_VISIBLE_DEVICES does not match --gpu")
    scenes = tuple(filter(None, args.scenes.split(",")))
    seeds = tuple(int(value) for value in args.seeds.split(","))
    methods = tuple(filter(None, args.methods.split(",")))
    device = torch.device("cuda")
    embedder = None
    if any(method in METHOD_DIRS for method in methods):
        embedder = CachedTextEmbedder(TextEmbedder("siglip-l-16-384", device=device))
    roots = {"ovi_tsdf": args.ovi_root,
             "gmmap_ovi_instance_gmm": args.gmmap_root}
    summary_path = args.output / "metrics_per_scene.json"
    records, failures = [], []
    if args.resume and summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        records = previous.get("records", [])
        failures = previous.get("failures", [])
    completed_keys = {
        (record["condition"], record["method"], record["scene"], int(record["seed"]))
        for record in records if record.get("status") == "success"
    }
    for condition in ("without_structure", "with_structure"):
        valid_ids, label_names = class_definition(condition)
        ray_method = "rayfronts_naradio_with_structure" if condition == "with_structure" else "rayfronts_naradio"
        for scene in scenes:
            gt_path = args.gt_root / scene / "gt_semantic_mesh_nyu40.ply"
            gt_ply = PlyData.read(str(gt_path))
            gt_xyz = positions(gt_ply)
            gt_label = np.asarray(gt_ply["vertex"]["label"], np.int64)
            for seed in seeds:
                for method in methods:
                    key = (condition, method, scene, seed)
                    if key in completed_keys:
                        continue
                    record = {"condition": condition, "method": method,
                              "scene": scene, "seed": seed}
                    try:
                        if method == "rayfronts_naradio":
                            run = unique_run(args.rayfronts_root, ray_method, scene, seed)
                            pred, provenance = project_rayfronts(run, gt_xyz)
                        else:
                            run = unique_run(roots[method], METHOD_DIRS[method], scene, seed)
                            pred, provenance = classify_instance_run(
                                run, label_names, valid_ids, embedder, device)
                            if len(pred) != len(gt_label):
                                raise RuntimeError("prediction/GT vertex count mismatch")
                        metrics = semantic_metrics(gt_label, pred, valid_ids)
                        record.update({"status": "success", "metrics": metrics,
                                       "provenance": provenance,
                                       "valid_nyu40_ids": valid_ids,
                                       "valid_class_names": label_names[1:]})
                        leaf = args.output / condition / method / scene / f"seed-{seed}"
                        leaf.mkdir(parents=True, exist_ok=True)
                        np.save(leaf / "semantic_labels.npy", pred.astype(np.uint16))
                    except Exception as error:
                        record.update({"status": "failed", "failure": repr(error)})
                        failures.append(record)
                    records.append(record)
                    leaf = args.output / condition / method / scene / f"seed-{seed}"
                    leaf.mkdir(parents=True, exist_ok=True)
                    (leaf / "scene_metrics.json").write_text(
                        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
                    summary_path.write_text(json.dumps({
                        "schema_version": 1, "records": records, "failures": failures,
                    }, indent=2, sort_keys=True), encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
