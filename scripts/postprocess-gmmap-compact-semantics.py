#!/usr/bin/env python3
"""Decode frozen OVI object semantics through compact occupied-GMM evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
import torch


ROOT = Path(__file__).resolve().parents[1]
OVI = ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(OVI))

from gmmapro.backends.gmmap_instance import GMMapInstanceBackend  # noqa: E402
from gmmapro.evaluation.direct_semantic import (  # noqa: E402
    compact_semantics_from_instance_evidence,
    decode_direct_semantics,
    refine_direct_semantics_graph,
)
from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    surface_labels,
    surface_positions,
    write_labeled_surface,
)
from gmmapro.semantics import classify_ovi_instances  # noqa: E402
from scripts.eval_sem_seg import eval_per_class_IoU  # noqa: E402
from scripts.utils.mesh_postprocess_utils import init_label_colormap  # noqa: E402
from scripts.utils.text_embedding import TextEmbedder  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--surface", required=True)
    parser.add_argument("--instance-semantics", required=True)
    parser.add_argument("--gt-instance", required=True)
    parser.add_argument("--gt-semantic", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task", default="Replica")
    parser.add_argument("--vlm-name", default="siglip-l-16-384")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--support-sigma", type=float, default=3.0)
    parser.add_argument("--distance-threshold-m", type=float, default=0.05)
    parser.add_argument("--graph-iterations", type=int, default=1)
    parser.add_argument("--graph-neighbors", type=int, default=8)
    parser.add_argument("--graph-radius-scale", type=float, default=2.5)
    parser.add_argument("--graph-normal-cosine", type=float, default=0.85)
    parser.add_argument("--graph-max-scale-ratio", type=float, default=4.0)
    parser.add_argument("--graph-boundary-cut", type=float, default=0.75)
    parser.add_argument("--graph-smoothness", type=float, default=0.5)
    args = parser.parse_args()
    if args.device == "cuda":
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise RuntimeError("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError("select an explicit physical GPU")
    device = torch.device(args.device)
    started = time.perf_counter()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    surface = PlyData.read(args.surface)
    surface_points = surface_positions(surface)
    source_instances = surface_labels(surface).astype(np.uint16)
    with Path(args.instance_semantics).open("rb") as source:
        instance_semantics = pickle.load(source)
    _, label_names, _, valid_ids = init_label_colormap(args.task)
    text_embedder = TextEmbedder(args.vlm_name, device=device)
    instance_to_semantic, skipped = classify_ovi_instances(
        instance_semantics, label_names, valid_ids, text_embedder, device
    )

    backend = GMMapInstanceBackend.from_saved_native_map(args.map)
    canonical_semantics = {}
    for instance_id, semantic_id in instance_to_semantic.items():
        canonical = backend._resolve_instance(int(instance_id))
        canonical_semantics.setdefault(canonical, int(semantic_id))
    lower = np.full(3, -1.0e6, dtype=np.float32)
    upper = np.full(3, 1.0e6, dtype=np.float32)
    native = backend._map.query_components(lower, upper, True)
    components = []
    for raw in native:
        component = backend._component_from_native(raw)
        copied = dict(raw)
        copied["instance_evidence"] = backend._component_evidence(component)
        components.append(copied)
    model = compact_semantics_from_instance_evidence(
        components,
        canonical_semantics,
        top_k=args.top_k,
        support_sigma=args.support_sigma,
    )
    refined, graph_audit = refine_direct_semantics_graph(
        model,
        iterations=args.graph_iterations,
        neighbors=args.graph_neighbors,
        radius_scale=args.graph_radius_scale,
        normal_cosine=args.graph_normal_cosine,
        max_scale_ratio=args.graph_max_scale_ratio,
        boundary_cut=args.graph_boundary_cut,
        smoothness=args.graph_smoothness,
    )
    np.savez_compressed(
        output / "compact_semantic_field.npz",
        component_ids=refined.component_ids,
        labels=refined.labels,
        evidence=refined.evidence,
        source_counts=refined.source_counts,
        boundary_strength=refined.boundary_strength,
    )

    baseline = np.zeros(len(source_instances), dtype=np.uint16)
    for instance_id, semantic_id in canonical_semantics.items():
        baseline[source_instances == instance_id] = semantic_id
    predictions = {"instance_baseline": baseline}
    for name, semantic_model, mode in (
        ("compact_winner", model, "winner"),
        ("compact_sum", model, "sum"),
        ("compact_graph_winner", refined, "winner"),
    ):
        predictions[name], _ = decode_direct_semantics(
            semantic_model, surface_points, mode=mode
        )

    gt_instance = PlyData.read(args.gt_instance)
    gt_points = surface_positions(gt_instance)
    distances, indices = cKDTree(surface_points).query(gt_points, k=1, workers=-1)
    matched = distances < args.distance_threshold_m
    _, class_names, _, valid_ids = init_label_colormap(args.task)
    conditions = {}
    for name, source_prediction in predictions.items():
        source_path = output / f"source_semantic_{name}.ply"
        write_labeled_surface(
            surface, source_prediction, source_path,
            f"same-SigLIP compact GMMap semantic condition: {name}",
        )
        target_prediction = np.zeros(len(gt_points), dtype=np.uint16)
        target_prediction[matched] = source_prediction[indices[matched]]
        target_path = output / f"semantic_map_gt_{name}.ply"
        write_labeled_surface(
            gt_instance, target_prediction, target_path,
            f"5cm kNN same-SigLIP compact GMMap semantic condition: {name}",
        )
        work = output / f"eval_{name}"
        work.mkdir(exist_ok=True)
        metrics = eval_per_class_IoU(
            [{"sem_mesh_f": str(Path(args.gt_semantic).resolve()),
              "res_folder": str(work)}],
            [{"sem_mesh_f": str(target_path), "res_folder": str(work)}],
            valid_ids,
            class_names,
        )
        conditions[name] = {
            "metrics": metrics,
            "unlabeled_gt_foreground": float(
                np.mean(target_prediction[
                    surface_labels(PlyData.read(args.gt_semantic)) != 0
                ] == 0)
            ),
            "source_prediction": str(source_path),
            "target_prediction": str(target_path),
        }

    result = {
        "schema_version": 1,
        "status": "success",
        "method": "same OVI object SigLIP -> compact occupied-GMMap semantic field",
        "config": vars(args),
        "conditions": conditions,
        "graph_audit": graph_audit,
        "model": {
            "occupied_components": model.component_count,
            "labeled_components": model.labeled_component_count,
            "semantic_payload_bytes": model.semantic_payload_bytes,
            "semantic_payload_bytes_per_component": (
                model.semantic_payload_bytes / max(1, model.component_count)
            ),
            "free_components_with_semantics": 0,
            "native_serialized_bytes": int(backend._map.serialized_size_bytes()),
        },
        "object_semantics": {
            "classified_instances": len(canonical_semantics),
            "skipped_single_view_instances": skipped,
            "high_dimensional_embedding_location": "object-level pickle only",
        },
        "projection": {
            "matched_vertices": int(np.count_nonzero(matched)),
            "matched_fraction": float(np.mean(matched)),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    with (output / "metrics.json").open("w") as destination:
        json.dump(result, destination, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
