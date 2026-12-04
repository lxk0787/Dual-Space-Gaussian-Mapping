#!/usr/bin/env python3
"""Frozen 100-frame seq08 surface-only v40 development experiment, no GPU."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from gmmapro.evaluation.semantic_kitti import (
    SurfaceScanProjector, SemanticKittiProtocol, evaluate_semantic_arrays,
    remap_official, semantic_metrics_from_confusion, write_scan_prediction,
)
from gmmapro.outdoor.semantic_density_field import SemanticDensityConfig, SemanticDensityField
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig, unpack_panoptic_labels


def archive(path):
    with np.load(path,allow_pickle=False) as values:
        return {key:values[key].copy() for key in values.files}


def main(args):
    source = args.input_run.resolve()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    config = json.loads((source/"resolved_config.json").read_text())
    original_manifest = json.loads((source/"manifest.json").read_text())
    old_metrics = json.loads((source/"scene_metrics.json").read_text())["gmmap"]
    if (original_manifest.get("failures") or original_manifest["selected_frames"] != list(range(100))
            or config["dataset"]["sequence"] != 8 or old_metrics.get("track_identity_surface_points",0)
            or config["evaluation"].get("residual_semantic_surface",{}).get("enabled",False)):
        raise ValueError("expected frozen seq08 100-frame single-surface development condition")
    paths = [source/p for p in ("manifest.json","resolved_config.json","raw_predictions/gmmap.npz",
        "raw_predictions/gmmap_ellipsoids.npz","maps/gmmap/semantic_table.npz","maps/gmmap/semantic_local_modes.npz")]
    inputs = [record(path) for path in paths]
    raw = archive(source/"raw_predictions/gmmap.npz")
    ellipsoids = archive(source/"raw_predictions/gmmap_ellipsoids.npz")
    occupied_ids = ellipsoids["component_ids"][~ellipsoids["is_free"]]
    gm = config["gmmap"]
    density_config = SemanticDensityConfig(covariance_floor_m=gm["mode_covariance_floor_m"],
        support_sigma=gm["mode_support_sigma"], posterior_margin=gm["region_surface_override_margin"],
        mode_observation_power=gm["mode_prior_observation_power"] if args.temporal_tempering else 1.,
        kernel_family="compact_taper" if args.compact_taper else "truncated_gaussian")
    args.output.mkdir(parents=True)
    report = {"schema":"frozen-semantic-density-redecode-v1","status":"running","failures":[],
        "sequence":8,"seed":0,"selected_frames":list(range(100)),"frames":[],
        "condition":("v44 compact-support taper" if args.compact_taper else
                     "v43 temporal-tempered density" if args.temporal_tempering else
                     "v42 support-distribution density" if args.partition_distribution else
                     "v41 frozen-partition conditioned density" if args.partition_conditioned else "v40 density")
                    + " redecodes fixed surface labels only; not online geometry/tracking change",
        "raw_geometry_unchanged":True,"raw_instance_ids_unchanged":True,
        "new_frontend_inference":False,"gt_used_for_decoding":False,
        "inputs":inputs,"config":asdict(density_config),"script":record(__file__),
        "partition_conditioned":args.partition_conditioned,
        "partition_distribution":args.partition_distribution,
        "temporal_tempering":args.temporal_tempering,
        "temporal_tempering_scope":"active mode update counts only; unknown-count parent fallback unchanged",
        "module":record(Path(__file__).resolve().parents[1]/"src/gmmapro/outdoor/semantic_density_field.py")}
    def save():
        (args.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    started = time.perf_counter()
    try:
        field = SemanticDensityField.from_archives(archive(source/"maps/gmmap/semantic_table.npz"),
            archive(source/"maps/gmmap/semantic_local_modes.npz"),occupied_ids,config=density_config)
        build_s = time.perf_counter()-started
        decode_start = time.perf_counter()
        labels,diagnostics = field.decode(raw["xyz"],raw["labels"],
            partition_ids=raw["instance_ids"] if (args.partition_conditioned or args.partition_distribution) else None,
            partition_distribution=args.partition_distribution)
        decode_s = time.perf_counter()-decode_start
        (args.output/"raw_predictions").mkdir()
        np.savez_compressed(args.output/"raw_predictions/gmmap.npz",xyz=raw["xyz"],labels=labels,
            instance_ids=raw["instance_ids"],confidence=raw["confidence"],
            base_labels=raw["labels"],confidence_meaning="frozen source confidence, not density posterior")
        candidate = SurfaceScanProjector(raw["xyz"],labels,raw["instance_ids"])
        control = SurfaceScanProjector(raw["xyz"],raw["labels"],raw["instance_ids"])
        dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path(config["dataset"]["root"]),
            sequence=8,start=0,end=100,max_depth_m=float(config["dataset"]["max_depth_m"]),require_images=False))
        confusion = np.zeros((20,20),np.int64)
        protocol = SemanticKittiProtocol("official")
        for frame in range(100):
            scan = dataset.read_scan(frame)
            xyz = dataset.scan_world_points(frame,scan)
            pred_path = source/f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"
            frozen_sem,frozen_ids = unpack_panoptic_labels(np.fromfile(pred_path,np.uint32))
            sem,ids,distance = candidate.project(xyz,max_distance_m=config["evaluation"]["official_max_distance_m"])
            base_sem,base_ids,base_distance = control.project(xyz,max_distance_m=config["evaluation"]["official_max_distance_m"])
            if (not np.array_equal(frozen_sem,base_sem) or not np.array_equal(frozen_ids,base_ids)
                    or not np.array_equal(ids,frozen_ids) or not np.array_equal(distance,base_distance)):
                raise ValueError(f"frame{frame}: source reproduction/identity/geometry invariant failed")
            output = args.output/f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"
            write_scan_prediction(output,sem,ids)
            gt = unpack_panoptic_labels(dataset.read_packed_labels(frame))[0]
            metrics = evaluate_semantic_arrays(sem,gt,remap_official(gt)>0,protocol)
            confusion += np.asarray(metrics["confusion"],np.int64)
            report["frames"].append({"frame_id":frame,"semantic":metrics,
                "changed_scan_semantics":int(np.count_nonzero(sem!=frozen_sem)),
                "instance_ids_identical":True,"prediction":record(output),"source_prediction":record(pred_path)})
        metrics = semantic_metrics_from_confusion(confusion,class_count=19)
        metrics["fixed_19_class_miou"] = float(np.mean(metrics["class_iou"]))
        (args.output/"scene_metrics.json").write_text(json.dumps({"gmmap":{"semantic_official":metrics,
            "class_agnostic_instance_ids":"identical to source; use original geometry instance metrics",
            "density_field":diagnostics}},indent=2,allow_nan=False)+"\n")
        (args.output/"resolved_config.json").write_text(json.dumps({"source_config":config,
            "surface_only_decoder":asdict(density_config),"partition_conditioned":args.partition_conditioned,
            "partition_distribution":args.partition_distribution,
            "temporal_tempering":args.temporal_tempering,
            "condition":report["condition"]},indent=2)+"\n")
        if any(record(path) != row for path,row in zip(paths,inputs)):
            raise RuntimeError("source changed during frozen replay")
        report.update(status="complete",field_build_s=build_s,field_decode_s=decode_s,
            density_diagnostics=diagnostics,semantic_official=metrics)
    except Exception as error:
        report.update(status="failed",failures=[{"type":type(error).__name__,"message":str(error)}])
        raise
    finally:
        report["elapsed_s"] = time.perf_counter()-started
        save()
    print(json.dumps({"status":report["status"],"field_decode_s":decode_s,
        "metrics":{k:metrics[k] for k in ("fixed_19_class_miou","frequency_weighted_iou","accuracy")},
        "density_diagnostics":diagnostics}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run",type=Path,default=Path("/runs/semantickitti-v34-mask-crop-language-dev100/seq08/seed-0"))
    parser.add_argument("--output",type=Path,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--partition-conditioned",action="store_true",
        help="v41: restrict each kernel to the frozen surface identity at its supported center")
    group.add_argument("--partition-distribution",action="store_true",
        help="v42: condition kernel evidence on its multi-instance support distribution")
    group.add_argument("--temporal-tempering",action="store_true",
        help="v43: reuse frozen mode_prior_observation_power for mode decode mass only")
    group.add_argument("--compact-taper",action="store_true",
        help="v44: compact semantic-support taper; frozen geometry, sigma, mass and margin")
    main(parser.parse_args())
