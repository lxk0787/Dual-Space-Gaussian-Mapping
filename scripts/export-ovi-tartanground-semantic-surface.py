#!/usr/bin/env python3
"""Decode OVI object-level SigLIP features into a TartanGround surface.

This is an adapted OVI post-process: online instance association, view coverage,
and feature aggregation remain OVI's; only the text vocabulary and the external
RayFronts-compatible surface container are dataset-specific.
"""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = PROJECT_ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(OVI_ROOT / "scripts"))

from gmmapro.outdoor import TartanGroundDataset, TartanGroundDatasetConfig  # noqa: E402
from utils.text_embedding import TextEmbedder  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--clean-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument("--vlm-name", default="siglip-l-16-384")
    parser.add_argument("--minimum-views", type=int, default=2)
    parser.add_argument("--maximum-feature-views", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cosine_scores(query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    query = query / torch.clamp(torch.linalg.vector_norm(query), min=1.0e-12)
    candidates = candidates / torch.clamp(
        torch.linalg.vector_norm(candidates, dim=-1, keepdim=True), min=1.0e-12
    )
    return candidates @ query


def canonical_relative_match(
    feature: torch.Tensor,
    class_features: torch.Tensor,
    canonical_features: torch.Tensor,
) -> int:
    """Match OVI's canonical-phrase relative cosine decision exactly."""

    class_similarity = cosine_scores(feature, class_features)
    canonical_similarity = cosine_scores(feature, canonical_features)
    relative = torch.exp(class_similarity[None, :]) / (
        torch.exp(class_similarity[None, :])
        + torch.exp(canonical_similarity[:, None])
    )
    return int(torch.argmax(torch.min(relative, dim=0).values).item())


def main() -> None:
    args = parse_args()
    if args.minimum_views <= 0 or args.maximum_feature_views <= 0:
        raise ValueError("view thresholds must be positive")
    if args.device.startswith("cuda") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("select an explicit physical GPU with CUDA_VISIBLE_DEVICES")
    cropformer = args.run / "cropformer_inst"
    meshes = sorted(cropformer.glob("instance_mesh_*.ply"))
    feature_files = sorted(cropformer.glob(f"inst_sem_{args.vlm_name}_*_incre_combine.pkl"))
    if len(meshes) != 1 or len(feature_files) != 1:
        raise FileNotFoundError("expected exactly one OVI instance mesh and feature table")
    mesh_path, feature_path = meshes[0], feature_files[0]
    with feature_path.open("rb") as stream:
        object_table = pickle.load(stream)

    dataset = TartanGroundDataset(
        TartanGroundDatasetConfig(
            root=args.dataset_root,
            scene=args.scene,
            sequence=args.sequence,
            end=1,
            cleaned_labels=args.clean_labels,
        )
    )
    class_names = tuple(dataset.class_names[1:])
    device = torch.device(args.device)
    embedder = TextEmbedder(args.vlm_name, device=device)
    class_features = embedder.get_text_embed(class_names)
    canonical_features = embedder.get_canonical_text_embed()

    color_to_prediction = {}
    object_records = []
    for instance_id in sorted(object_table):
        record = object_table[instance_id]
        frame_ids = list(record.get("frame_id", ()))
        if len(frame_ids) < args.minimum_views:
            object_records.append(
                {"instance_id": int(instance_id), "views": len(frame_ids), "status": "insufficient_views"}
            )
            continue
        features = torch.as_tensor(record["feat"], dtype=torch.float32, device=device)
        visibility = torch.as_tensor(record["vis_area"], dtype=torch.float32, device=device)
        features = features[-args.maximum_feature_views :]
        visibility = visibility[-args.maximum_feature_views :]
        weights = visibility / torch.clamp(torch.sum(visibility), min=1.0e-6)
        feature = torch.sum(features * weights[:, None], dim=0)
        class_index = canonical_relative_match(feature, class_features, canonical_features)
        color = tuple(int(value) for value in record["color"])
        color_to_prediction[color] = (int(instance_id), class_index + 1)
        object_records.append(
            {
                "instance_id": int(instance_id),
                "views": len(frame_ids),
                "status": "classified",
                "class_id": class_index + 1,
                "class_name": class_names[class_index],
                "color": list(color),
            }
        )

    ply = PlyData.read(mesh_path)
    vertices = ply["vertex"].data
    xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"])).astype(np.float32)
    colors = np.column_stack((vertices["red"], vertices["green"], vertices["blue"])).astype(np.uint8)
    labels = np.zeros(len(vertices), dtype=np.int64)
    instance_ids = np.zeros(len(vertices), dtype=np.int64)
    for color in sorted(color_to_prediction):
        instance_id, class_id = color_to_prediction[color]
        mask = np.all(colors == np.asarray(color, dtype=np.uint8), axis=1)
        labels[mask] = class_id
        instance_ids[mask] = instance_id

    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "ovi_adapted_semantic_surface.npz"
    np.savez_compressed(
        prediction_path,
        prediction_surface_xyz=xyz,
        prediction_surface_labels=labels,
        prediction_surface_instance_ids=instance_ids,
    )
    manifest = {
        "schema_version": 1,
        "condition": "OVI-adapted outdoor object semantics; not an official OVI outdoor protocol",
        "semantic_ground_truth_used_for_mapping": False,
        "scene": args.scene,
        "sequence": args.sequence,
        "class_names": list(dataset.class_names),
        "vlm_name": args.vlm_name,
        "minimum_views": args.minimum_views,
        "maximum_feature_views": args.maximum_feature_views,
        "objects_total": len(object_table),
        "objects_classified": len(color_to_prediction),
        "surface_points": len(xyz),
        "surface_labeled": int(np.count_nonzero(labels)),
        "surface_labeled_fraction": float(np.mean(labels != 0)),
        "objects": object_records,
        "artifacts": {
            "instance_mesh": {"path": str(mesh_path), "sha256": sha256(mesh_path)},
            "object_table": {"path": str(feature_path), "sha256": sha256(feature_path)},
            "prediction": {"path": str(prediction_path), "sha256": sha256(prediction_path)},
        },
        "commits": {
            "integration": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
            "ovi_map": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OVI_ROOT, text=True).strip(),
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_device": str(device),
        "torch_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({key: manifest[key] for key in ("condition", "objects_total", "objects_classified", "surface_points", "surface_labeled_fraction")}, indent=2))


if __name__ == "__main__":
    main()
