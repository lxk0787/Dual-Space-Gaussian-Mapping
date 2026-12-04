#!/usr/bin/env python3
"""Evaluate OVI-frontend ScanNet surfaces with the exact RayFronts protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)
METHODS = ("ovi_tsdf", "gmmap_ovi_instance_gmm")
DEFAULT_RAYFRONTS_PYTHON = Path("/opt/conda/envs/ovo/bin/python")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_source_run(roots, method: str, scene: str, seed: int) -> Path:
    candidates = [
        root / method / scene / ("seed-{}".format(seed))
        for root in roots
        if (root / method / scene / ("seed-{}".format(seed))).is_dir()
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "expected one source run for {}/{}/seed-{}, found {}: {}".format(
                method, scene, seed, len(candidates), candidates
            )
        )
    return candidates[0]


def source_roots_by_method(
    legacy_roots, ovi_roots, gmmap_roots
) -> dict[str, tuple[Path, ...]]:
    """Resolve either a legacy shared root list or explicit method roots."""
    legacy = tuple(legacy_roots or ())
    ovi = tuple(ovi_roots or ())
    gmmap = tuple(gmmap_roots or ())
    if legacy:
        if ovi or gmmap:
            raise ValueError(
                "--source-runs-root cannot be mixed with split source roots"
            )
        return {method: legacy for method in METHODS}
    if not ovi or not gmmap:
        raise ValueError(
            "provide --source-runs-root, or both --ovi-source-runs-root and "
            "--gmmap-source-runs-root"
        )
    return {"ovi_tsdf": ovi, "gmmap_ovi_instance_gmm": gmmap}


def unique_ground_truth(
    roots, scene: str, method_name: str = "rayfronts_naradio"
) -> tuple[Path, str]:
    candidates = sorted(
        {
            path.resolve()
            for root in roots
            for path in (root / method_name / scene).glob(
                "seed-*/ScanNetDataset/{}/semseg_gt.pt".format(scene)
            )
        }
    )
    if not candidates:
        raise FileNotFoundError("no RayFronts ground truth for {}".format(scene))
    hashes = {sha256(path) for path in candidates}
    if len(hashes) != 1:
        raise RuntimeError(
            "RayFronts ground truth differs across seeds for {}: {}".format(
                scene, candidates
            )
        )
    return candidates[0], next(iter(hashes))


def gpu_state(index: int) -> dict:
    output = subprocess.check_output(
        [
            "nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if int(fields[0]) == index:
            return {
                "index": index, "name": fields[1],
                "memory_total_mib": int(fields[2]),
                "memory_used_mib": int(fields[3]),
                "utilization_percent": int(fields[4]),
            }
    raise ValueError("GPU {} is not visible".format(index))


def run_logged(command, path: Path, environment: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        result = subprocess.run(
            command, cwd=ROOT, env=environment,
            stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    if result.returncode:
        raise RuntimeError("command returned {}: {}".format(result.returncode, command))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-runs-root", type=Path, action="append")
    parser.add_argument("--ovi-source-runs-root", type=Path, action="append")
    parser.add_argument("--gmmap-source-runs-root", type=Path, action="append")
    parser.add_argument("--rayfronts-runs-root", type=Path, action="append", required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--rayfronts-root", type=Path, default=Path("/data/external/RayFronts"))
    parser.add_argument("--rayfronts-python", type=Path, default=DEFAULT_RAYFRONTS_PYTHON)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--include-structure", action="store_true")
    args = parser.parse_args()
    source_roots = source_roots_by_method(
        args.source_runs_root,
        args.ovi_source_runs_root,
        args.gmmap_source_runs_root,
    )
    scenes = tuple(filter(None, args.scenes.split(",")))
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    methods = tuple(filter(None, args.methods.split(",")))
    if set(scenes) - set(SCENES):
        raise ValueError("scene outside RayFronts ScanNet-12")
    if set(methods) - set(METHODS):
        raise ValueError("unsupported adapted method")
    python = args.rayfronts_python.resolve()
    if not python.is_file():
        raise FileNotFoundError(python)
    state = gpu_state(args.gpu)
    free_mib = state["memory_total_mib"] - state["memory_used_mib"]
    if free_mib < 4096:
        raise RuntimeError("selected GPU lacks evaluation memory: {}".format(state))
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "PYTHONPATH": os.pathsep.join(
                [
                    str(args.rayfronts_root.resolve()),
                    str((args.rayfronts_root / "scripts").resolve()),
                    "/runs/rayfronts-py311-deps",
                    environment.get("PYTHONPATH", ""),
                ]
            ),
        }
    )
    records = []
    failures = []
    ground_truth_method = (
        "rayfronts_naradio_with_structure"
        if args.include_structure else "rayfronts_naradio"
    )
    for scene in scenes:
        try:
            ground_truth, ground_truth_hash = unique_ground_truth(
                args.rayfronts_runs_root, scene, ground_truth_method
            )
        except Exception as error:
            ground_truth = None
            ground_truth_hash = None
            ground_truth_error = error
        else:
            ground_truth_error = None
        for method in methods:
            for seed in seeds:
                output = (
                    args.runs_root / (method + "_rayfronts_adapted")
                    / scene / ("seed-{}".format(seed))
                )
                summary_path = output / "evaluation" / "summary.json"
                record = {"scene": scene, "seed": seed, "method": method + "_rayfronts_adapted"}
                try:
                    if ground_truth_error is not None:
                        raise ground_truth_error
                    source_run = unique_source_run(
                        source_roots[method], method, scene, seed
                    )
                    semantic_mesh = source_run / "postprocessed/semantic_map_gt.ply"
                    if not semantic_mesh.is_file():
                        raise FileNotFoundError(semantic_mesh)
                    export = output / "export"
                    export_command = [
                        sys.executable,
                        str(ROOT / "scripts/export-scannet-ovi-to-rayfronts.py"),
                        "--semantic-mesh", str(semantic_mesh),
                        "--output", str(export), "--scene", scene,
                    ]
                    if args.include_structure:
                        export_command.append("--include-structure")
                    if args.rerun or not (export / "manifest.json").is_file():
                        run_logged(export_command, output / "export.log", environment)
                    export_manifest = json.loads(
                        (export / "manifest.json").read_text(encoding="utf-8")
                    )
                    evaluate_command = [
                        str(python), str(ROOT / "scripts/evaluate-rayfronts-surface.py"),
                        "--ground-truth", str(ground_truth),
                        "--prediction", str(export / "prediction_surface.npz"),
                        "--output", str(output / "evaluation"),
                        "--voxel-m", "0.05", "--knn-k", "5",
                        "--class-count", str(export_manifest["class_count"]),
                        "--rayfronts-root", str(args.rayfronts_root),
                    ]
                    output.mkdir(parents=True, exist_ok=True)
                    launcher = {
                        "schema_version": 1,
                        "condition": "OVI frontend surface under exact RayFronts evaluator",
                        "includes_structure_classes": bool(args.include_structure),
                        "gpu_preflight": state,
                        "ground_truth_sha256": ground_truth_hash,
                        "source_run": str(source_run),
                        "commands": {"export": export_command, "evaluate": evaluate_command},
                    }
                    (output / "launcher.resolved.json").write_text(
                        json.dumps(launcher, indent=2, sort_keys=True), encoding="utf-8"
                    )
                    if args.rerun or not summary_path.is_file():
                        run_logged(evaluate_command, output / "evaluation.log", environment)
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    raw = summary["metrics"]
                    record.update(
                        {
                            "status": "success",
                            "metrics": {
                                "semantic_miou": raw["miou"],
                                "semantic_fmiou": raw["fmiou"],
                                "semantic_accuracy": raw["accuracy"],
                                "per_class_iou": raw["per_class_iou"],
                            },
                            "run_dir": str(output),
                        }
                    )
                except Exception as error:
                    record.update(
                        {
                            "status": "failed",
                            "failure": {"reason": repr(error), "traceback": traceback.format_exc()},
                        }
                    )
                    failures.append(record)
                records.append(record)
                output.mkdir(parents=True, exist_ok=True)
                (output / "scene_metrics.json").write_text(
                    json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
                )
                args.runs_root.mkdir(parents=True, exist_ok=True)
                (args.runs_root / "metrics_per_scene.json").write_text(
                    json.dumps(
                        {"schema_version": 1, "records": records, "failures": failures},
                        indent=2, sort_keys=True,
                    ),
                    encoding="utf-8",
                )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
