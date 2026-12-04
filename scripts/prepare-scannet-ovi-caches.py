#!/usr/bin/env python3
"""Prepare frozen CropFormer and depth-region caches for OVI ScanNet scenes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
OVI = ROOT / "third_party/OVI-MAP"
SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)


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
                "memory_total_mib": int(fields[2]), "memory_used_mib": int(fields[3]),
                "utilization_percent": int(fields[4]),
            }
    raise ValueError("GPU {} is not visible".format(index))


def run_logged(command, log_path: Path, environment: dict) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, env=environment,
            stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    return completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, default=Path("/data/ScanNet/processed"))
    parser.add_argument("--cache-root", type=Path, default=Path("/data/ovi_cache"))
    parser.add_argument("--runs-root", type=Path, default=Path("/runs/scannet-cache-prep-v1"))
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--minimum-free-gpu-mib", type=int, default=8192)
    args = parser.parse_args()
    scenes = tuple(filter(None, args.scenes.split(",")))
    unknown = set(scenes) - set(SCENES)
    if unknown:
        raise ValueError("unknown OVI ScanNet scenes: {}".format(sorted(unknown)))
    state = gpu_state(args.gpu)
    free_mib = state["memory_total_mib"] - state["memory_used_mib"]
    if args.allow_shared_gpu:
        if free_mib < args.minimum_free_gpu_mib:
            raise RuntimeError("selected GPU lacks free memory: {}".format(state))
    elif state["memory_used_mib"] > 2048 or state["utilization_percent"] > 10:
        raise RuntimeError("selected GPU is not idle: {}".format(state))

    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "LD_LIBRARY_PATH": str(OVI / "mapping_ros_ws/devel/lib")
            + os.pathsep + "/opt/ros/noetic/lib"
            + os.pathsep + environment.get("LD_LIBRARY_PATH", ""),
        }
    )
    python_paths = [
        str(ROOT / "src"), str(OVI / "scripts"),
        str(OVI / "mapping_ros_ws/devel/lib"),
    ]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    records = []
    failures = []
    for scene in scenes:
        record = {"scene": scene, "gpu": state}
        try:
            scene_manifest_path = args.processed_root / scene / "manifest.json"
            scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
            start = 0
            end = int(scene_manifest["source_frame_count"])
            step = max(1, end // 200)
            selected = list(range(start, end, step))
            crop_output = args.cache_root / "cropformer/scannet" / scene
            depth_output = args.cache_root / "depth_segments/scannet" / scene
            crop_command = [
                sys.executable, str(ROOT / "scripts/generate-cropformer-masks.py"),
                "--input", str(args.processed_root / scene / "color/*.jpg"),
                "--output", str(crop_output), "--confidence-threshold", "0.5",
                "--start", str(start), "--end", str(end), "--step", str(step), "--resume",
            ]
            depth_command = [
                sys.executable, str(ROOT / "scripts/generate-depth-segments.py"),
                "--dataset", "scannet_nyu", "--data-root", str(args.processed_root),
                "--scene", scene, "--output", str(depth_output),
                "--start", str(start), "--end", str(end), "--step", str(step), "--resume",
            ]
            crop_code = run_logged(
                crop_command, args.runs_root / scene / "cropformer.log", environment
            )
            depth_code = run_logged(
                depth_command, args.runs_root / scene / "depth.log", environment
            )
            record.update(
                {
                    "start": start, "end": end, "step": step,
                    "selected_frame_ids": selected,
                    "selected_frame_count": len(selected),
                    "commands": {"cropformer": crop_command, "depth": depth_command},
                    "returncodes": {"cropformer": crop_code, "depth": depth_code},
                    "outputs": {"cropformer": str(crop_output), "depth": str(depth_output)},
                }
            )
            if crop_code or depth_code:
                raise RuntimeError("cache generator failed: {}".format(record["returncodes"]))
            record["status"] = "success"
        except Exception as error:
            record.update(
                {
                    "status": "failed",
                    "failure": {"reason": repr(error), "traceback": traceback.format_exc()},
                }
            )
            failures.append(record)
        records.append(record)
        args.runs_root.mkdir(parents=True, exist_ok=True)
        (args.runs_root / "manifest.json").write_text(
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
