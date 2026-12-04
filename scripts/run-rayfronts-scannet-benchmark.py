#!/usr/bin/env python3
"""Resumable runner for the released RayFronts ScanNet-12 protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAYFRONTS_PYTHON = Path("/opt/conda/envs/ovo/bin/python")
SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)
OVI18_SCENES = SCENES[:5] + (
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
) + SCENES[5:]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_state(index: int) -> dict:
    query = subprocess.check_output(
        [
            "nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for row in query.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if int(fields[0]) == index:
            return {
                "index": index, "name": fields[1],
                "memory_total_mib": int(fields[2]),
                "memory_used_mib": int(fields[3]),
                "utilization_percent": int(fields[4]),
            }
    raise ValueError("GPU {} is not visible".format(index))


def unique_reuse_run(roots, scene: str, seed: int) -> Path:
    candidates = [
        root / "rayfronts_naradio" / scene / ("seed-{}".format(seed))
        for root in roots
        if (root / "rayfronts_naradio" / scene / ("seed-{}".format(seed))).is_dir()
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "expected one reusable RayFronts run for {}/seed-{}, found {}: {}".format(
                scene, seed, len(candidates), candidates
            )
        )
    return candidates[0]


def reuse_map_cache(source_run: Path, run_dir: Path, scene: str) -> dict:
    source_cache = source_run / "ScanNetDataset" / scene
    target_cache = run_dir / "ScanNetDataset" / scene
    source_map = source_cache / "map.pt"
    source_cfg = source_cache / "cfg.yaml"
    if not source_map.is_file() or not source_cfg.is_file():
        raise FileNotFoundError("reusable RayFronts map/cfg is incomplete: {}".format(source_cache))
    target_cache.mkdir(parents=True, exist_ok=True)
    target_map = target_cache / "map.pt"
    target_cfg = target_cache / "cfg.yaml"
    if not target_map.exists():
        try:
            os.link(source_map, target_map)
        except OSError:
            shutil.copy2(source_map, target_map)
    if not target_cfg.exists():
        shutil.copy2(source_cfg, target_cfg)
    return {
        "source_run": str(source_run.resolve()),
        "source_map": str(source_map.resolve()),
        "target_map": str(target_map.resolve()),
        "map_reused_by_hardlink": source_map.stat().st_ino == target_map.stat().st_ino,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/ScanNet/processed"))
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--rayfronts-root", type=Path, default=Path("/data/external/RayFronts"))
    parser.add_argument(
        "--rayfronts-python",
        type=Path,
        default=DEFAULT_RAYFRONTS_PYTHON,
        help="Python 3.11 interpreter used for the pinned RayFronts dependency set",
    )
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--frame-skip", type=int, default=10)
    parser.add_argument("--protocol", choices=("rayfronts12", "ovi18"), default="rayfronts12")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--minimum-free-gpu-mib", type=int, default=8192)
    parser.add_argument("--include-structure", action="store_true")
    parser.add_argument(
        "--reuse-map-runs-root",
        type=Path,
        action="append",
        help="Reuse an existing no-structure map.pt; only GT/text decode/evaluation reruns.",
    )
    args = parser.parse_args()
    scenes = tuple(filter(None, args.scenes.split(",")))
    seeds = tuple(int(item) for item in args.seeds.split(",") if item)
    allowed_scenes = OVI18_SCENES if args.protocol == "ovi18" else SCENES
    unknown = set(scenes) - set(allowed_scenes)
    if unknown:
        raise ValueError("unknown RayFronts ScanNet scenes: {}".format(sorted(unknown)))
    if args.frame_skip < 0:
        raise ValueError("frame skip must be non-negative")
    rayfronts_python = args.rayfronts_python.resolve()
    if not rayfronts_python.is_file():
        raise FileNotFoundError(rayfronts_python)
    python_version = subprocess.check_output(
        [str(rayfronts_python), "-c", "import platform; print(platform.python_version())"],
        text=True,
    ).strip()
    if tuple(int(value) for value in python_version.split(".")[:2]) < (3, 9):
        raise RuntimeError(
            "RayFronts pinned dependencies require Python >=3.9; got {} from {}".format(
                python_version, rayfronts_python
            )
        )
    state = gpu_state(args.gpu)
    free_mib = state["memory_total_mib"] - state["memory_used_mib"]
    if args.allow_shared_gpu:
        if free_mib < args.minimum_free_gpu_mib:
            raise RuntimeError("selected GPU lacks free memory: {}".format(state))
    elif state["memory_used_mib"] > 2048 or state["utilization_percent"] > 10:
        raise RuntimeError("selected GPU is not idle: {}".format(state))

    config = args.rayfronts_root / "experiments/semseg_configs/scannet_naradio.yaml"
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "TORCH_HOME": "/checkpoints/torch-hub",
            "HF_HOME": "/checkpoints/huggingface",
        }
    )
    paths = [
        str(args.rayfronts_root),
        str(args.rayfronts_root / "scripts"),
        "/runs/rayfronts-py311-deps",
    ]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    commit = subprocess.check_output(
        ["git", "-C", str(args.rayfronts_root), "rev-parse", "HEAD"], text=True
    ).strip()
    records = []
    failures = []
    method_name = (
        "rayfronts_naradio_with_structure"
        if args.include_structure else "rayfronts_naradio"
    )
    for scene in scenes:
        required = [
            args.data_root / scene / "color",
            args.data_root / scene / "depth",
            args.data_root / scene / "pose",
            args.data_root / scene / "intrinsic/intrinsic_depth.txt",
            args.data_root / scene / (scene + "_2d-label-filt/label-filt"),
            args.data_root / "scannetv2-labels.combined.tsv",
        ]
        for seed in seeds:
            run_dir = args.runs_root / method_name / scene / ("seed-{}".format(seed))
            run_dir.mkdir(parents=True, exist_ok=True)
            summary_csv = run_dir / "ScanNetDataset" / scene / "semseg_final_summary_results.csv"
            record = {"scene": scene, "seed": seed, "method": method_name}
            missing = [str(path) for path in required if not path.exists()]
            try:
                if missing:
                    raise FileNotFoundError("missing inputs: {}".format(missing))
                reused_map = None
                if args.reuse_map_runs_root:
                    source_run = unique_reuse_run(
                        tuple(args.reuse_map_runs_root), scene, seed
                    )
                    reused_map = reuse_map_cache(source_run, run_dir, scene)
                command = [
                    str(rayfronts_python),
                    str(ROOT / "scripts/run-rayfronts-official-semseg.py"),
                    "--rayfronts-root", str(args.rayfronts_root),
                    "--config-dir", str(args.rayfronts_root / "experiments/semseg_configs"),
                    "--config-name", "scannet_naradio",
                    # The released config comments mention a null visualizer,
                    # but the checkout has no vis/null.yaml config-group
                    # member.  Hydra therefore interprets ``vis=null`` as a
                    # None group override and aborts.  Removing the optional
                    # visualizer group is the official Hydra headless form.
                    "~vis",
                    "dataset.path={}".format(args.data_root.resolve()),
                    "dataset.scene_name={}".format(scene),
                    "dataset.frame_skip={}".format(args.frame_skip),
                    "eval_out={}".format(run_dir.resolve()),
                    "seed={}".format(seed),
                ]
                prediction_output = run_dir / "semantic_prediction.pt"
                if args.save_predictions:
                    command[2:2] = ["--prediction-output", str(prediction_output)]
                if args.include_structure:
                    command.append(
                        "classes_to_ignore=[otherprop,otherstructure,otherfurniture]"
                    )
                launcher = {
                    "schema_version": 1,
                    "command": command,
                    "rayfronts_commit": commit,
                    "python": {
                        "executable": str(rayfronts_python),
                        "version": python_version,
                    },
                    "config": {"path": str(config), "sha256": sha256(config)},
                    "gpu_preflight": state,
                    "includes_structure_classes": bool(args.include_structure),
                    "protocol": args.protocol,
                    "frame_skip": args.frame_skip,
                    "prediction_output": (
                        str(prediction_output) if args.save_predictions else None
                    ),
                    "reused_map": reused_map,
                    "environment": {
                        key: environment[key]
                        for key in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "TORCH_HOME", "HF_HOME")
                    },
                }
                (run_dir / "launcher.resolved.json").write_text(
                    json.dumps(launcher, indent=2, sort_keys=True), encoding="utf-8"
                )
                if args.rerun or not summary_csv.is_file():
                    with (run_dir / "run.log").open("a", encoding="utf-8") as log:
                        completed = subprocess.run(
                            command,
                            cwd=args.rayfronts_root,
                            env=environment,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                    if completed.returncode:
                        raise RuntimeError("RayFronts returned {}".format(completed.returncode))
                with summary_csv.open(newline="", encoding="utf-8") as source:
                    rows = list(csv.DictReader(source))
                if len(rows) != 1:
                    raise RuntimeError("unexpected RayFronts summary rows")
                row = rows[0]
                record.update(
                    {
                        "status": "success",
                        "metrics": {
                            "semantic_miou": float(row["miou"]),
                            "semantic_fmiou": float(row["fmiou"]),
                            "semantic_accuracy": float(row["acc"]),
                        },
                        "run_dir": str(run_dir),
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
            (run_dir / "scene_metrics.json").write_text(
                json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
            )
            args.runs_root.mkdir(parents=True, exist_ok=True)
            (args.runs_root / "metrics_per_scene.json").write_text(
                json.dumps(
                    {"schema_version": 1, "records": records, "failures": failures},
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
