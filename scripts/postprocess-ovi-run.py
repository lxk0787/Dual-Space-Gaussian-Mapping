#!/usr/bin/env python3
"""Apply frozen OVI semantics and 5 cm kNN-to-GT postprocessing."""

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = PROJECT_ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(OVI_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402
from scripts.utils.text_embedding import TextEmbedder  # noqa: E402
from gmmapro.semantics import (  # noqa: E402
    SEMANTIC_AGGREGATION_POLICIES,
    SEMANTIC_TEXT_PROMPT_POLICIES,
    classify_ovi_instances,
)
from gmmapro.backends.gmmap_instance import (  # noqa: E402
    AssociationConfig,
    GMMapInstanceBackend,
)


def positions(ply):
    return np.stack(
        [ply["vertex"]["x"], ply["vertex"]["y"], ply["vertex"]["z"]], axis=-1
    ).astype(np.float32)


def instance_color(instance_id):
    value = (int(instance_id) * 2654435761) & 0xFFFFFF
    return np.asarray(
        [(value >> 16) & 255, (value >> 8) & 255, value & 255], np.uint8
    )


def decode_source_instance_labels(surface, instance_semantics):
    """Decode both released OVI color meshes and explicit-label backends.

    OVI's ``instance_mesh`` stores the global instance only as a flat triangle
    color.  The released postprocessor compares the first vertex color of each
    triangle with the color persisted in ``inst_sem_*.pkl``.  GMMap surfaces
    carry a stable uint16 label directly.  In both cases objects observed in
    fewer than two selected views are removed, matching the released protocol.
    """
    eligible = {
        int(instance_id): record
        for instance_id, record in instance_semantics.items()
        if len(record["frame_id"]) >= 2
    }
    names = surface["vertex"].data.dtype.names
    if "label" in names:
        labels = np.asarray(surface["vertex"]["label"], np.uint16).copy()
        labels[np.logical_not(np.isin(labels, list(eligible)))] = 0
        return labels, "explicit_vertex_label"

    required_colors = {"red", "green", "blue"}
    if not required_colors.issubset(names) or "face" not in surface:
        raise ValueError("predicted surface has neither instance labels nor OVI colors")
    colors = np.column_stack(
        [surface["vertex"][channel] for channel in ("red", "green", "blue")]
    ).astype(np.uint8, copy=False)
    faces = surface["face"]["vertex_indices"]
    labels = np.zeros(len(colors), np.uint16)
    first_vertices = np.fromiter(
        (int(face[0]) for face in faces), dtype=np.int64, count=len(faces)
    )
    triangle_colors = colors[first_vertices]
    for instance_id, record in eligible.items():
        if instance_id > np.iinfo(np.uint16).max:
            raise ValueError("instance ID exceeds official uint16 mesh protocol")
        color = np.asarray(record["color"], dtype=np.uint8).reshape(3)
        triangle_mask = np.all(triangle_colors == color, axis=1)
        if np.any(triangle_mask):
            vertices = np.concatenate(faces[triangle_mask]).astype(np.int64, copy=False)
            labels[vertices] = instance_id
    return labels, "ovi_triangle_color"


def write_gt_surface(path, gt, labels, colors, comment):
    xyz = positions(gt)
    vertices = np.empty(
        len(xyz),
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("label", "u2"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    vertices["label"] = labels.astype(np.uint16)
    elements = [PlyElement.describe(vertices, "vertex")]
    if "face" in gt:
        source_faces = gt["face"]["vertex_indices"]
        faces = np.empty(len(source_faces), dtype=[("vertex_indices", "O")])
        faces["vertex_indices"] = [np.asarray(face, np.int32) for face in source_faces]
        elements.append(PlyElement.describe(faces, "face"))
    output = PlyData(elements, text=False)
    output.comments.append(comment)
    output.write(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", required=True)
    parser.add_argument("--instance-semantics", required=True)
    parser.add_argument("--gt-instance", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task", default="Replica")
    parser.add_argument("--vlm-name", default="siglip-l-16-384")
    parser.add_argument(
        "--semantic-aggregation-policy",
        choices=SEMANTIC_AGGREGATION_POLICIES,
        default="visibility",
        help="Object-view feature estimator; visibility exactly matches OVI.",
    )
    parser.add_argument(
        "--semantic-text-prompt-policy",
        choices=SEMANTIC_TEXT_PROMPT_POLICIES,
        default="bare",
    )
    parser.add_argument("--distance-threshold-m", type=float, default=0.05)
    parser.add_argument(
        "--sparse-semantic-map", default=None,
        help="Optional serialized GMMap whose local class modes repair semantics only",
    )
    parser.add_argument(
        "--sparse-semantic-decode-policy",
        choices=("legacy_max", "confidence_bayes"), default="legacy_max",
    )
    parser.add_argument(
        "--sparse-semantic-minimum-posterior", type=float, default=0.50,
    )
    parser.add_argument(
        "--sparse-semantic-bayes-factor", type=float, default=5.0,
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda":
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise RuntimeError("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError("select an idle physical GPU with CUDA_VISIBLE_DEVICES")
    torch_device = torch.device(args.device)

    surface = PlyData.read(args.surface)
    with Path(args.instance_semantics).open("rb") as source:
        instance_semantics = pickle.load(source)
    source_labels, source_label_encoding = decode_source_instance_labels(
        surface, instance_semantics
    )

    _, label_names, color_map, valid_ids = init_label_colormap(args.task)
    text_embedder = TextEmbedder(args.vlm_name, device=torch_device)
    instance_to_semantic, skipped_instances = classify_ovi_instances(
        instance_semantics, label_names, valid_ids, text_embedder, torch_device,
        aggregation_policy=args.semantic_aggregation_policy,
        text_prompt_policy=args.semantic_text_prompt_policy,
    )

    source_semantic = np.zeros(len(source_labels), np.uint16)
    for instance_id, semantic_id in instance_to_semantic.items():
        source_semantic[source_labels == instance_id] = semantic_id
    sparse_semantic_stats = None
    effective_sparse_semantic_decode_policy = None
    if args.sparse_semantic_map is not None:
        semantic_backend = GMMapInstanceBackend.from_saved_native_map(
            args.sparse_semantic_map,
            config=AssociationConfig(
                sparse_semantic_decode_policy=(
                    args.sparse_semantic_decode_policy
                ),
                sparse_semantic_override_minimum_posterior=(
                    args.sparse_semantic_minimum_posterior
                ),
                sparse_semantic_override_bayes_factor=(
                    args.sparse_semantic_bayes_factor
                ),
            ),
        )
        # The serialized map is authoritative for new runs.  In particular,
        # this avoids reporting the CLI default when loading a map that was
        # built with the calibrated Bayes decoder.
        effective_sparse_semantic_decode_policy = (
            semantic_backend.config.sparse_semantic_decode_policy
        )
        source_semantic = semantic_backend.decode_sparse_semantic_modes(
            positions(surface), source_labels, instance_to_semantic
        )
        sparse_semantic_stats = {
            key: value for key, value in semantic_backend.statistics().items()
            if key.startswith("semantic_mode_")
        }
    gt = PlyData.read(args.gt_instance)
    distances, indices = cKDTree(positions(surface)).query(
        positions(gt), k=1, workers=-1
    )
    matched = distances < args.distance_threshold_m
    instance_labels = np.zeros(len(distances), np.uint16)
    semantic_labels = np.zeros(len(distances), np.uint16)
    instance_labels[matched] = source_labels[indices[matched]]
    semantic_labels[matched] = source_semantic[indices[matched]]

    instance_colors = np.full((len(distances), 3), 200, np.uint8)
    for instance_id in np.unique(instance_labels):
        if instance_id:
            instance_colors[instance_labels == instance_id] = instance_color(instance_id)
    semantic_colors = np.full((len(distances), 3), 200, np.uint8)
    semantic_palette = {
        int(valid_ids[index]): np.asarray(color_map[name], np.uint8)
        for index, name in enumerate(label_names)
    }
    for semantic_id in np.unique(semantic_labels):
        if semantic_id in semantic_palette:
            semantic_colors[semantic_labels == semantic_id] = semantic_palette[semantic_id]

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    instance_output = output_dir / "instance_map_gt.ply"
    semantic_output = output_dir / "semantic_map_gt.ply"
    write_gt_surface(
        instance_output, gt, instance_labels, instance_colors,
        "OVI fixed 1-NN instance projection at {:.3f} m".format(args.distance_threshold_m),
    )
    write_gt_surface(
        semantic_output, gt, semantic_labels, semantic_colors,
        "OVI object-level SigLIP semantics on fixed 1-NN projection",
    )
    result = {
        "schema_version": 1,
        "surface": str(Path(args.surface).resolve()),
        "source_label_encoding": source_label_encoding,
        "instance_semantics": str(Path(args.instance_semantics).resolve()),
        "gt_instance": str(Path(args.gt_instance).resolve()),
        "instance_output": str(instance_output),
        "semantic_output": str(semantic_output),
        "source_vertices": len(source_labels),
        "target_vertices": len(distances),
        "matched_vertices": int(np.count_nonzero(matched)),
        "matched_fraction": float(np.mean(matched)) if len(matched) else 0.0,
        "distance_threshold_m": args.distance_threshold_m,
        "semantic_instances": len(instance_to_semantic),
        "semantic_aggregation_policy": args.semantic_aggregation_policy,
        "semantic_text_prompt_policy": args.semantic_text_prompt_policy,
        "semantic_decode": (
            "object SigLIP + sparse local RADSeg class modes ({})".format(
                effective_sparse_semantic_decode_policy
            )
            if args.sparse_semantic_map is not None else "object SigLIP"
        ),
        "sparse_semantic_map": (
            None if args.sparse_semantic_map is None
            else str(Path(args.sparse_semantic_map).resolve())
        ),
        "sparse_semantic_statistics": sparse_semantic_stats,
        "skipped_single_view_instances": skipped_instances,
        "postprocess_device": str(torch_device),
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if args.device == "cuda" else None
        ),
        "elapsed_timestamp": time.time(),
    }
    with (output_dir / "postprocess.json").open("w") as destination:
        json.dump(result, destination, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
