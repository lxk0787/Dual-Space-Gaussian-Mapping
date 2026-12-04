#!/usr/bin/env python3
"""Run pinned OVO-SLAM and score it on the shared Replica evaluation mesh.

The internal stage is executed with OVO's own conda environment.  Conversion
and metrics run with gmmappro's environment.  The OVO frontend and its official
frame scheduling remain unchanged except for the explicitly recorded seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVO_ROOT = Path("/data/external/OVO")
OVO_PYTHON = Path("/opt/conda/envs/ovo/bin/python")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(OVO_ROOT), *args], text=True
    ).strip()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_ovo_config(scene: str, seed: int):
    sys.path.insert(0, str(OVO_ROOT))
    from ovo.utils import io_utils

    config = io_utils.load_config("data/working/configs/ovo.yaml")
    map_module = config["slam"]["slam_module"]
    if map_module.startswith("orbslam"):
        map_module = "vanilla"
    slam_path = Path(config["slam"]["config_path"]) / map_module / "replica.yaml"
    io_utils.update_recursive(config, io_utils.load_config(str(slam_path)))
    io_utils.update_recursive(
        config, io_utils.load_config("data/working/configs/Replica/replica.yaml")
    )
    scene_config = Path(f"data/working/configs/Replica/{scene}.yaml")
    if scene_config.exists():
        io_utils.update_recursive(config, io_utils.load_config(str(scene_config)))
    config.setdefault("data", {})
    config["data"]["scene_name"] = scene
    config["data"]["input_path"] = f"data/input/Datasets/Replica/{scene}"
    config["seed"] = int(seed)
    config["use_wandb"] = False
    return config


def internal_run(args) -> None:
    os.chdir(OVO_ROOT)
    config = load_ovo_config(args.scene, args.seed)
    sys.path.insert(0, str(OVO_ROOT))
    from ovo.entities.ovomapping import OVOSemMap
    from ovo.utils import gen_utils
    from run_eval import compute_scene_labels

    run_dir = Path(args.run_dir)
    map_dir = run_dir / "map"
    timings = {}
    if not (map_dir / "ovo_map.ckpt").is_file():
        gen_utils.setup_seed(config["seed"])
        started = time.perf_counter()
        mapper = OVOSemMap(config, output_path=map_dir)
        mapper.run()
        timings["mapping_s"] = time.perf_counter() - started
        del mapper
    else:
        timings["mapping_s"] = 0.0
        timings["mapping_reused"] = True
    semantic_path = run_dir / "replica" / f"{args.scene}.txt"
    instance_path = run_dir / "instance_pred" / f"{args.scene}.txt"
    if not semantic_path.is_file() or not instance_path.is_file():
        started = time.perf_counter()
        dataset_info_path = Path("data/working/configs/Replica/eval_info.yaml")
        import yaml
        dataset_info = yaml.full_load(dataset_info_path.read_text())
        compute_scene_labels(
            map_dir,
            "Replica",
            args.scene,
            "data/input/Datasets/",
            dataset_info,
        )
        timings["segmentation_export_s"] = time.perf_counter() - started
    else:
        timings["segmentation_export_s"] = 0.0
        timings["segmentation_export_reused"] = True
    write_json(run_dir / "ovo_timing.json", timings)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--internal-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.internal_run:
        internal_run(args)
        return

    allowed_scenes = {
        "office0", "office1", "office2", "office3", "office4",
        "room0", "room1", "room2",
    }
    if args.scene not in allowed_scenes:
        raise ValueError(f"unknown Replica scene: {args.scene}")
    run_dir = Path(args.runs_root).resolve() / "ovo_slam" / args.scene / f"seed-{args.seed}"
    metrics_path = run_dir / "scene_metrics.json"
    if args.resume and metrics_path.is_file():
        print(f"[resume] {metrics_path}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "status": "running",
        "method": "ovo_slam_official_frontend",
        "protocol": "OVO official Replica frontend and frame schedule; common OVI evaluation surface",
        "scene": args.scene,
        "seed": args.seed,
        "gpu_physical_index": args.gpu,
        "gpu_preflight": subprocess.check_output(
            [
                "nvidia-smi", "-i", str(args.gpu),
                "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip(),
        "ovo_repository": str(OVO_ROOT),
        "ovo_commit": git_value("rev-parse", "HEAD"),
        "ovo_git_status": git_value("status", "--short"),
        "important_note": (
            "This external baseline does not share CropFormer masks with the controlled "
            "OVI/GMMap representation ablation."
        ),
    }
    write_json(run_dir / "manifest.json", manifest)
    try:
        environment = os.environ.copy()
        # Physical nvidia-smi indices follow PCI ordering on this server.  The
        # explicit order is essential: without it CUDA index 6 resolved to the
        # busy Blackwell device 4 during the preflight smoke test.
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        environment["DISABLE_WANDB"] = "true"
        environment["PYTHONPATH"] = str(OVO_ROOT)
        environment["HF_HOME"] = "/checkpoints/huggingface"
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        command = [
            str(OVO_PYTHON), str(Path(__file__).resolve()),
            "--internal-run", "--scene", args.scene, "--seed", str(args.seed),
            "--gpu", str(args.gpu), "--runs-root", str(args.runs_root),
            "--run-dir", str(run_dir),
        ]
        started = time.perf_counter()
        subprocess.run(command, cwd=OVO_ROOT, env=environment, check=True)
        external_s = time.perf_counter() - started

        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from gmmapro.evaluation.ovo_replica import convert_predictions

        prediction_dir = run_dir / "predictions"
        diagnostics = convert_predictions(
            OVO_ROOT / f"data/input/Datasets/Replica/{args.scene}_mesh.ply",
            run_dir / "replica" / f"{args.scene}.txt",
            run_dir / "instance_pred" / f"{args.scene}.txt",
            prediction_dir / "instance_map_gt.ply",
            prediction_dir / "semantic_map_gt.ply",
        )
        write_json(run_dir / "conversion.json", diagnostics)
        evaluation = [
            sys.executable, str(PROJECT_ROOT / "scripts/evaluate-ovi-scene.py"),
            "--scene", args.scene, "--seed", str(args.seed),
            "--gt-instance", str(Path(f"/data/ovi_cache/gt/replica/{args.scene}/gt_instance_mesh.ply")),
            "--gt-semantic", str(Path(f"/data/ovi_cache/gt/replica/{args.scene}/gt_semantic_mesh.ply")),
            "--pred-instance", str(prediction_dir / "instance_map_gt.ply"),
            "--pred-semantic", str(prediction_dir / "semantic_map_gt.ply"),
            "--work-dir", str(run_dir / "evaluation"),
            "--output", str(metrics_path), "--task", "Replica",
        ]
        subprocess.run(evaluation, cwd=PROJECT_ROOT, check=True)
        manifest.update(
            {
                "status": "success",
                "wall_external_and_export_s": external_s,
                "resolved_config": str(run_dir / "map/config.yaml"),
                "resolved_config_sha256": sha256(run_dir / "map/config.yaml"),
                "prediction_conversion": diagnostics,
            }
        )
    except Exception as error:
        manifest.update(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        write_json(run_dir / "failure.json", manifest)
        raise
    finally:
        write_json(run_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
