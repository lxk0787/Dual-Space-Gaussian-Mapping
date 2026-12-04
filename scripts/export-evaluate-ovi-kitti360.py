#!/usr/bin/env python3
"""Decode and officially evaluate an adapted OVI KITTI-360 map."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
from plyfile import PlyData
import torch


ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = ROOT / "third_party/OVI-MAP"
CLASS_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
)
LABEL_IDS = np.asarray((7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33), np.uint8)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(OVI_ROOT / "scripts"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    adapter_manifest_sequence, discover_windows, read_window_points,
    write_ground_truth_list,
    write_instance_predictions, write_semantic_predictions,
)
from utils.text_embedding import TextEmbedder  # noqa: E402
from gmmapro.outdoor.ovi_adapter import decode_ovi_colors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--vlm-name", default="siglip-l-16-384")
    parser.add_argument("--minimum-views", type=int, default=2)
    parser.add_argument("--maximum-feature-views", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def cosine_scores(query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    query = query / torch.clamp(torch.linalg.vector_norm(query), min=1e-12)
    candidates = candidates / torch.clamp(torch.linalg.vector_norm(candidates, dim=-1, keepdim=True), min=1e-12)
    return candidates @ query


def classify(feature: torch.Tensor, classes: torch.Tensor, canonical: torch.Tensor) -> int:
    class_similarity = cosine_scores(feature, classes)
    canonical_similarity = cosine_scores(feature, canonical)
    relative = torch.exp(class_similarity[None, :]) / (
        torch.exp(class_similarity[None, :]) + torch.exp(canonical_similarity[:, None])
    )
    return int(torch.argmax(torch.min(relative, dim=0).values).item())


def run_json(command: list[str]) -> dict:
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    return json.loads(completed.stdout)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must select a physical GPU")
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    sequence = adapter_manifest_sequence(source)
    crop = args.run / "cropformer_inst"
    meshes = sorted(crop.glob("instance_mesh_*.ply"))
    tables = sorted(crop.glob(f"inst_sem_{args.vlm_name}_*_incre_combine.pkl"))
    if len(meshes) != 1 or len(tables) != 1:
        raise FileNotFoundError("expected exactly one OVI mesh and object table")
    mesh_path, table_path = meshes[0], tables[0]
    with table_path.open("rb") as stream:
        object_table = pickle.load(stream)

    device = torch.device(args.device)
    embedder = TextEmbedder(args.vlm_name, device=device)
    class_features = embedder.get_text_embed(CLASS_NAMES)
    canonical = embedder.get_canonical_text_embed()
    color_predictions = {}
    objects = []
    for instance_id in sorted(object_table):
        record = object_table[instance_id]
        frame_ids = list(record.get("frame_id", ()))
        item = {"instance_id": int(instance_id), "views": len(frame_ids)}
        if len(frame_ids) < args.minimum_views:
            item["status"] = "insufficient_views"
            objects.append(item)
            continue
        features = torch.as_tensor(record["feat"], dtype=torch.float32, device=device)[-args.maximum_feature_views:]
        visibility = torch.as_tensor(record["vis_area"], dtype=torch.float32, device=device)[-args.maximum_feature_views:]
        weights = visibility / torch.clamp(visibility.sum(), min=1e-6)
        class_index = classify(torch.sum(features * weights[:, None], dim=0), class_features, canonical)
        color = tuple(int(value) for value in record["color"])
        color_predictions[color] = (int(instance_id), int(LABEL_IDS[class_index]))
        item.update({"status": "classified", "class_name": CLASS_NAMES[class_index], "label_id": int(LABEL_IDS[class_index]), "color": list(color)})
        objects.append(item)

    vertices = PlyData.read(mesh_path)["vertex"].data
    xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"])).astype(np.float32)
    colors = np.column_stack((vertices["red"], vertices["green"], vertices["blue"])).astype(np.uint8)
    labels, instance_ids = decode_ovi_colors(colors, color_predictions, label_dtype=np.uint8, instance_dtype=np.int64)

    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "raw_predictions.npz"
    np.savez_compressed(raw, xyz=xyz, labels=labels, instance_ids=instance_ids)
    source_frames = source["source_frame_ids"]
    windows = [
        window for window in discover_windows(args.dataset_root, sequence, "train")
        if window.kind == "static" and window.end_frame >= min(source_frames)
        and window.start_frame <= max(source_frames)
        and len(read_window_points(window.path)["xyz"]) > 0
    ]
    semantic_root = args.output / "official_predictions/semantic"
    instance_root = args.output / "official_predictions/instance"
    semantic_projection = write_semantic_predictions(windows, xyz, labels, semantic_root, k=5, max_distance_m=2.0)
    instance_projection = write_instance_predictions(windows, xyz, instance_ids, labels, instance_root, k=5, max_distance_m=2.0)
    semantic_gt = write_ground_truth_list(windows, semantic_root / "ground_truth_windows.txt")
    instance_gt = write_ground_truth_list(windows, instance_root / "ground_truth_windows.txt")
    semantic_eval = run_json([
        sys.executable, str(ROOT / "scripts/run-kitti360-official-semantic-eval.py"),
        "--dataset-root", str(args.dataset_root), "--predictions-root", str(semantic_root),
        "--ground-truth-list", str(semantic_gt), "--export-dir", str(semantic_root / "eval"), "--quiet",
    ])
    instance_eval = run_json([
        sys.executable, str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
        "--dataset-root", str(args.dataset_root), "--predictions-root", str(instance_root),
        "--ground-truth-list", str(instance_gt), "--export-dir", str(instance_root / "eval"), "--quiet",
    ])
    manifest = {
        "schema_version": 1,
        "sequence": sequence,
        "condition": args.condition,
        "status": "adapted; OVI publishes no KITTI-360 protocol",
        "inputs": (
            f"same {len(source_frames)} RGB/projected-LiDAR-depth/GT-pose "
            "frames; no completion"
        ),
        "identity_and_semantics": "OVI online association, view coverage and object-level SigLIP unchanged",
        "objects_total": len(object_table),
        "objects_classified": len(color_predictions),
        "surface_points": len(xyz),
        "surface_labeled": int(np.count_nonzero(labels)),
        "surface_labeled_fraction": float(np.mean(labels != 0)) if len(labels) else 0.0,
        "objects": objects,
        "commits": {"integration": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "ovi": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OVI_ROOT, text=True).strip()},
        "artifacts": {"mesh": {"path": str(mesh_path), "sha256": digest(mesh_path)}, "object_table": {"path": str(table_path), "sha256": digest(table_path)}, "raw": {"path": str(raw), "sha256": digest(raw)}},
    }
    metrics = {**{key: manifest[key] for key in ("condition", "status", "objects_total", "objects_classified", "surface_points", "surface_labeled_fraction")}, "selected_frames": source_frames, "source_manifest_sha256": digest(args.source_manifest), "semantic_projection": semantic_projection, "instance_projection": instance_projection, "semantic_eval": semantic_eval, "instance_eval": instance_eval}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (args.output / "scene_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
