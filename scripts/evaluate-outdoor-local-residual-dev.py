#!/usr/bin/env python3
"""Frozen v34 local-mode sampling diagnostic; no network, geometry or ID update."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v37_helpers", ROOT / "scripts/evaluate-outdoor-residual-surface-dev.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/runs/semantickitti-v38-residual-local-dev100"))
    args = parser.parse_args()
    source = helper.DEFAULT_SOURCE
    output = args.output_root.resolve() / "seq08/seed-0"
    helper.validate_output_destination(source, output)
    # Do not overwrite partial attempts either; retain each as its own run.
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    try:
        run(source, output)
    except Exception as error:
        helper.write_json(output / "manifest.json", {"status": "failed", "failures": [{"type": type(error).__name__, "error": str(error)}]})
        raise


def run(source, output):
    from gmmapro.outdoor.config import gaussian_semantic_config_from_mapping
    from gmmapro.outdoor.residual_local_modes import build_residual_local_mode_surface, reproduce_capped_local_mode_surface
    from gmmapro.outdoor.residual_surface import ResidualSemanticProjector
    from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels
    from gmmapro.evaluation.semantic_kitti import (SurfaceScanProjector, SemanticKittiProtocol,
        protocol_point_mask, evaluate_semantic_arrays, evaluate_instance_arrays, write_scan_prediction, FINDANYTHING_RAW_CLASSES)
    from gmmapro.evaluation.outdoor_continuous import range_bin_masks
    manifest, resolved = helper.validate_source(source)
    config = gaussian_semantic_config_from_mapping(resolved["gmmap"])
    inputs = {"primary": source / "raw_predictions/gmmap.npz",
              "geometry": source / "raw_predictions/gmmap_ellipsoids.npz",
              "table": source / "maps/gmmap/semantic_table.npz",
              "modes": source / "maps/gmmap/semantic_local_modes.npz",
              "regions": source / "maps/gmmap/semantic_regions.npz",
              "source_manifest": source / "manifest.json", "source_config": source / "resolved_config.json"}
    primary, geometry, table, modes, regions = [archive(inputs[k]) for k in ("primary", "geometry", "table", "modes", "regions")]
    capped = reproduce_capped_local_mode_surface(geometry, table, modes, config=config, regions=regions)
    distance, nearest = cKDTree(primary["xyz"]).query(capped["xyz"])
    audit = {"capped_samples": len(distance), "maximum_roundtrip_distance_m": float(distance.max(initial=0)),
             "distance_tolerance_m": .0001, "geometry_mismatches": int(np.count_nonzero(distance > .0001)),
             "label_mismatches": int(np.count_nonzero(primary["labels"][nearest] != capped["labels"]))}
    if audit["geometry_mismatches"] or audit["label_mismatches"]:
        raise ValueError(f"capped mode reproduction failed: {audit}")
    started = time.perf_counter()
    surface = build_residual_local_mode_surface(geometry, table, modes, config=config, regions=regions)
    build_s = time.perf_counter() - started
    raw = output / "raw_predictions"; raw.mkdir()
    np.savez_compressed(raw / "residual_local_modes.npz", **surface)
    projector = SurfaceScanProjector(primary["xyz"], primary["labels"], primary["instance_ids"])
    residual = ResidualSemanticProjector(surface)
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path("/data/datasets/semantic_kitti"), sequence=8,
                                start=0, end=100, step=1, max_depth_m=80., require_images=False))
    protocols = {"official": SemanticKittiProtocol("official"),
                 "findanything_reconstructed": SemanticKittiProtocol("findanything_reconstructed", max_depth_m=10.)}
    semantic_rows = {name: [] for name in protocols}
    instance_rows = {name: [] for name in protocols}
    range_rows = {name: [] for name, _ in range_bin_masks(np.empty(0))}
    counts = {"primary_mismatches": 0, "instance_mismatches": 0, "queried": 0, "recovered": 0}
    timings = []
    for frame in range(100):
        scan = dataset.read_scan(frame); xyz = dataset.scan_world_points(frame, scan)
        packed = np.fromfile(source / f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label", dtype=np.uint32)
        old_sem, old_inst = unpack_panoptic_labels(packed)
        predicted, _, distance = projector.project(xyz, max_distance_m=.5)
        if not np.array_equal(predicted, old_sem):
            raise ValueError(f"primary semantic mismatch at {frame}")
        started = time.perf_counter()
        predicted, _, stats = residual.apply(xyz, predicted, distance, max_distance_m=.5)
        timings.append(time.perf_counter() - started)
        counts["queried"] += stats["queried"]; counts["recovered"] += stats["recovered"]
        destination = output / f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"
        write_scan_prediction(destination, predicted, old_inst)
        saved_sem, saved_inst = unpack_panoptic_labels(np.fromfile(destination, dtype=np.uint32))
        if not np.array_equal(saved_sem, predicted) or not np.array_equal(saved_inst, old_inst):
            raise ValueError(f"serialization changed labels at {frame}")
        gt_sem, gt_inst = unpack_panoptic_labels(dataset.read_packed_labels(frame))
        for name, protocol in protocols.items():
            mask = protocol_point_mask(gt_sem, dataset.scan_camera_points(scan), dataset.intrinsics, dataset.image_size, protocol)
            semantic_rows[name].append(evaluate_semantic_arrays(predicted, gt_sem, mask, protocol))
            instance_rows[name].append(evaluate_instance_arrays(predicted, old_inst, gt_sem, gt_inst, mask, protocol,
                thing_raw_ids=helper.THING_RAW_IDS, minimum_region_vertices=50))
            if name == "official":
                for label, selected in range_bin_masks(np.linalg.norm(scan[:, :3], axis=1)):
                    range_rows[label].append(evaluate_semantic_arrays(predicted, gt_sem, mask & selected, protocol))
    result = {"semantic_official": helper.add_fixed_class_metrics(helper.aggregate_protocol(semantic_rows["official"], 19), 19),
              "semantic_findanything_reconstructed": helper.aggregate_protocol(semantic_rows["findanything_reconstructed"], len(FINDANYTHING_RAW_CLASSES)),
              "instance_official_scan_macro": helper.aggregate_instance_rows(instance_rows["official"]),
              "instance_findanything_reconstructed_scan_macro": helper.aggregate_instance_rows(instance_rows["findanything_reconstructed"]),
              "range_semantic": {name: helper.add_fixed_class_metrics(helper.aggregate_protocol(rows, 19), 19) for name, rows in range_rows.items()},
              "reproduction": audit, "counts": counts, "capped_local_samples": len(capped["xyz"]),
              "uncapped_local_samples": len(surface["xyz"]), "residual_build_s": build_s,
              "residual_apply_timing": helper.timing_summary(timings),
              "scope": "seq08 frames0:100 seed0 frozen final-map local-mode diagnostic; no online remap; F1 is not AP"}
    helper.write_json(output / "scene_metrics.json", {"gmmap": result})
    for name in protocols:
        helper.write_json(output / f"metrics/{name}_semantic.json", semantic_rows[name])
        helper.write_json(output / f"metrics/{name}_instance.json", instance_rows[name])
    helper.write_json(output / "resolved_config.json", {"source": str(source), "source_config_sha256": helper.sha256_file(inputs["source_config"]),
        "condition": "v38 residual-only existing local-mode sampling", "sequence": 8, "seed": 0,
        "frames": list(range(100)), "spacing_m": .5, "surface_sigma": 2., "knn_gate_m": .5,
        "primary_labels_protected": True, "packed_instance_ids_unchanged": True,
        "mode_eligibility_source": "persisted raw table + graph + active local modes + committed region membership"})
    helper.write_json(output / "manifest.json", {"status": "complete", "failures": [], "sequence": 8, "seed": 0,
        "selected_frames": list(range(100)), "reproduction": audit, "counts": counts,
        "inputs": {k: helper.artifact_record(p) for k, p in inputs.items()},
        "source_code": {k: helper.artifact_record(p) for k,p in {
            "script": Path(__file__), "local_modes": ROOT / "src/gmmapro/outdoor/residual_local_modes.py",
            "residual_projector": ROOT / "src/gmmapro/outdoor/residual_surface.py", "helpers": Path(helper.__file__),
            "semantic_evaluator": ROOT / "src/gmmapro/evaluation/semantic_kitti.py"}.items()},
        "outputs": {"metrics": helper.artifact_record(output / "scene_metrics.json"),
                    "residual": helper.artifact_record(raw / "residual_local_modes.npz"),
                    "predictions": helper.tree_record(output / "official_predictions/gmmap/sequences/08/predictions", "*.label")}})
    print(json.dumps({"output": str(output), "fixed19_miou": result["semantic_official"]["fixed_class_miou"],
                     "fmiou": result["semantic_official"]["frequency_weighted_iou"], "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
