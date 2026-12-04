#!/usr/bin/env python3
"""Evaluate cached instance surfaces at disclosed projection radii, without inference.

This development sensitivity audit does not select or modify the main protocol.
RayFronts/NACLIP instance IDs here are adapter connected components, not native
persistent instance outputs. Keep their provenance attached to every row.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/data/external/kitti360Scripts"]
from gmmapro.evaluation.kitti360 import discover_windows, write_ground_truth_list, write_instance_predictions
from gmmapro.outdoor.surface_identity import transfer_surface_identity

spec = importlib.util.spec_from_file_location("historical_audit", ROOT / "scripts/audit-kitti360-historical-reproduction.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    original = Path("/runs/kitti360-v22-instance-dev/appearance-selected-clean/seq0000/seed-0")
    baseline_root = Path("/runs/kitti360-baselines-seq0000-v1")
    methods = {"gmmap_raw": original / "raw_predictions/gmmap.npz",
               **{name: baseline_root / name / "raw_predictions.npz"
                  for name in ("rayfronts", "naclip_3d", "ovi_sparse_adapter_eval")}}
    manifest = audit.load(original / "manifest.json")
    windows = [w for w in discover_windows(args.dataset_root) if w.kind == "static"
               and w.relative_path in manifest["official_eval_windows"]]
    if len(windows) != 4:
        raise ValueError("all four frozen static windows required")
    args.output.mkdir(parents=True)
    result = {"schema": "kitti360-cached-instance-sensitivity-v1", "status": "running", "failures": [],
              "scope": "sequence0000 development, 87 posed frames, four static windows, seed0",
              "source_code": audit.record(__file__), "main_protocol_changed": False,
              "k": manifest["eval_k"], "window_manifest": audit.record(original / "manifest.json"),
              "methods": {}}
    try:
        if args.identity_transfer_only:
            config = audit.load(original / "resolved_config.json")
            with np.load(original / "raw_predictions/gmmap.npz", allow_pickle=False) as raw, np.load(
                original / "raw_predictions/gmmap_official_surface.npz", allow_pickle=False
            ) as protocol:
                gm = config["gmmap"]
                if gm["official_surface_projection"] != "protocol_voxel_centers" or gm["official_surface_weighting"] != "confidence":
                    raise ValueError("frozen transfer experiment expects confidence-weighted round-to-grid export")
                weights = np.maximum(raw["confidence"].astype(np.float64), 1.e-6) ** gm["official_surface_confidence_power"]
                start = time.perf_counter()
                ids = transfer_surface_identity(raw["xyz"], raw["labels"], raw["instance_ids"], weights,
                                                protocol["xyz"], protocol["labels"], config["evaluation"]["voxel_m"])
                result["identity_transfer_s"] = time.perf_counter() - start
                path = args.output / "frozen_identity_transfer.npz"
                np.savez_compressed(path, xyz=protocol["xyz"], labels=protocol["labels"], instance_ids=ids)
                result["transfer_sources"] = [audit.record(original / f"raw_predictions/{p}")
                                               for p in ("gmmap.npz", "gmmap_official_surface.npz")]
                result["geometry_and_semantics_exact"] = True
                result["new_instance_ids_created"] = len(set(ids[ids > 0]) - set(raw["instance_ids"]))
            methods = {"gmmap_identity_transfer": path}
        for name, path in methods.items():
            with np.load(path, allow_pickle=False) as source:
                xyz, labels, ids = (source[k].copy() for k in ("xyz", "labels", "instance_ids"))
            row = {"source": audit.record(path), "radii": {},
                   "instance_ids_from_method_specific_decoder": name not in ("rayfronts", "naclip_3d"),
                   "identity_source": "geometry-only connected components adapter" if name in ("rayfronts", "naclip_3d")
                       else "frozen raw-surface IDs; GMMap and OVI use their own recorded decoder"}
            result["methods"][name] = row
            for radius in (.5, 2.):
                directory = args.output / name / f"radius-{radius:g}"
                projection = write_instance_predictions(windows, xyz, ids, labels, directory,
                    k=manifest["eval_k"], max_distance_m=radius)
                gt_list = write_ground_truth_list(windows, directory / "ground_truth_windows.txt")
                command = [sys.executable, str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
                    "--dataset-root", str(args.dataset_root), "--predictions-root", str(directory),
                    "--ground-truth-list", str(gt_list), "--export-dir", str(directory / "eval"), "--quiet"]
                with (directory / "evaluation.log").open("w") as stream:
                    subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
                output = directory / "eval/resultInstanceLevelSemanticLabeling.json"
                score = audit.load(output)["averages"]
                row["radii"][str(radius)] = {"AP25": score["allAp25%"], "AP50": score["allAp50%"],
                    "AP50_to_95": score["allAp"], "per_class": score["classes"],
                    "projection": projection, "evaluator_output": audit.record(output)}
                print(name, radius, score["allAp25%"], score["allAp50%"], flush=True)
        result["status"] = "complete"
    except Exception as error:
        result.update(status="failed", failures=[{"type": type(error).__name__, "message": str(error)}])
        raise
    finally:
        (args.output / "summary.json").write_text(json.dumps(audit.finite_json(result), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity-transfer-only", action="store_true")
    main(parser.parse_args())
