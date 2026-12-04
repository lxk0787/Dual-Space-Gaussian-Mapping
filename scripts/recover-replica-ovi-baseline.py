#!/usr/bin/env python3
"""Recover one Replica OVI baseline cell from a validated launcher template.

The historical OVI matrix predates the current, much larger integration CLI.
This helper replays the exact mapping command recorded by a valid same-scene
leaf and permits only the run directory, seed, Python executable, OVI script,
and selected CUDA device to change.  It is intentionally a recovery tool, not
a second benchmark implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

from plyfile import PlyData


EXPECTED_OVI_COMMIT = "c40faa7374a4f2a4be6dd8bccec07b29e7a55cd8"
EXPECTED_GMMAP_COMMIT = "fb6e2163f80ede123f665cea8417ead530ba3c28"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def flag_value(command: Sequence[str], name: str) -> str:
    try:
        index = command.index(name)
    except ValueError as error:
        raise ValueError(f"template command is missing {name}") from error
    if index + 1 >= len(command):
        raise ValueError(f"template command has no value for {name}")
    return str(command[index + 1])


def replace_flag(command: list[str], name: str, value: object) -> None:
    index = command.index(name)
    command[index + 1] = str(value)


def gpu_state(index: int) -> dict[str, Any]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if int(fields[0]) == index:
            return {
                "index": index,
                "name": fields[1],
                "memory_used_mib": int(fields[2]),
                "memory_total_mib": int(fields[3]),
                "utilization_percent": int(fields[4]),
            }
    raise ValueError(f"GPU {index} is not visible")


def run_logged(command: Sequence[str], log: Path, environment: dict[str, str]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as destination:
        completed = subprocess.run(
            list(command), env=environment, stdout=destination,
            stderr=subprocess.STDOUT,
        )
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, list(command))


def locate_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one {pattern} under {directory}, found {matches}"
        )
    return matches[0]


def validate_template(command: Sequence[str], scene: str) -> None:
    expected = {
        "--dataset": "replica",
        "--task": "Nyu40",
        "--scene_num": scene,
        "--start": "0",
        "--end": "2000",
        "--step": "10",
        "--map_backend": "ovi_tsdf",
        "--data_association": "2",
        "--inst_association": "4",
        "--seg_graph_confidence": "3",
        "--vlm_name": "siglip-l-16-384",
    }
    mismatches = {
        key: {"expected": value, "actual": flag_value(command, key)}
        for key, value in expected.items()
        if flag_value(command, key) != value
    }
    for required_switch in ("--deterministic", "--use_temp_geometrics"):
        if required_switch not in command:
            mismatches[required_switch] = {"expected": True, "actual": False}
    if mismatches:
        raise ValueError(f"launcher template violates frozen protocol: {mismatches}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--integration-root", required=True, type=Path)
    parser.add_argument("--template-launcher", required=True, type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--minimum-free-gpu-mib", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    integration_root = args.integration_root.resolve()
    ovi_root = integration_root / "third_party/OVI-MAP"
    gmmap_root = integration_root / "third_party/GMMap"
    identities = {"ovi_commit": git_head(ovi_root), "gmmap_commit": git_head(gmmap_root)}
    expected_identities = {
        "ovi_commit": EXPECTED_OVI_COMMIT,
        "gmmap_commit": EXPECTED_GMMAP_COMMIT,
    }
    if identities != expected_identities:
        raise RuntimeError(
            f"recovery source identity mismatch: {identities} != {expected_identities}"
        )

    template = json.loads(args.template_launcher.read_text(encoding="utf-8"))
    command = [str(value) for value in template["mapping"]]
    validate_template(command, args.scene)
    output = args.output_dir.resolve()
    command[0] = sys.executable
    command[1] = str(ovi_root / "scripts/panoptic_mapping_.py")
    replace_flag(command, "--result_folder", output)
    replace_flag(command, "--seed", args.seed)

    required_inputs = [
        Path(flag_value(command, "--data_folder")) / args.scene,
        Path(flag_value(command, "--temp_panoptics_folder")),
        Path(flag_value(command, "--temp_geometrics_folder")),
        Path(f"/data/ovi_cache/gt/replica/{args.scene}/gt_instance_mesh.ply"),
        Path(f"/data/ovi_cache/gt/replica/{args.scene}/gt_semantic_mesh.ply"),
    ]
    missing = [str(path) for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing frozen recovery inputs: {missing}")

    state = gpu_state(args.gpu)
    free_mib = state["memory_total_mib"] - state["memory_used_mib"]
    if args.allow_shared_gpu:
        if free_mib < args.minimum_free_gpu_mib:
            raise RuntimeError(f"selected shared GPU has insufficient memory: {state}")
    elif state["memory_used_mib"] > 2048 or state["utilization_percent"] > 10:
        raise RuntimeError(f"selected GPU is not idle: {state}")

    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "OVI_CHECKPOINT_ROOT": "/checkpoints/huggingface",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    python_paths = [
        integration_root / "src",
        ovi_root / "scripts",
        ovi_root / "mapping_ros_ws/devel/lib",
        gmmap_root / "build-cpu/python",
    ]
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(path) for path in python_paths]
        + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
    )
    devel_lib = str(ovi_root / "mapping_ros_ws/devel/lib")
    environment["LD_LIBRARY_PATH"] = devel_lib + os.pathsep + environment.get(
        "LD_LIBRARY_PATH", ""
    )

    resolved = {
        "schema_version": 1,
        "recovery_kind": "same-scene-frozen-launcher-replay",
        "scene": args.scene,
        "seed": args.seed,
        "mapping": command,
        "template_launcher": str(args.template_launcher.resolve()),
        "template_launcher_sha256": sha256(args.template_launcher),
        "source_identities": identities,
        "gpu_preflight": state,
        "gpu_policy": {
            "allow_shared": args.allow_shared_gpu,
            "minimum_free_mib": args.minimum_free_gpu_mib,
            "observed_free_mib": free_mib,
        },
        "environment": {
            key: environment[key]
            for key in (
                "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "OVI_CHECKPOINT_ROOT",
                "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE",
            )
        },
    }
    print(json.dumps(resolved, indent=2, sort_keys=True))
    if args.dry_run:
        return 0

    output.mkdir(parents=True, exist_ok=True)
    (output / "launcher.resolved.json").write_text(
        json.dumps(resolved, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    subprocess.run(
        [str(integration_root / "scripts/capture-run-manifest.sh"), str(output / "manifest")],
        check=True, env=environment,
    )
    summary_path = output / "recovery_summary.json"
    try:
        run_logged(command, output / "logs/mapping.log", environment)
        surface = locate_one(output / "cropformer_inst", "instance_mesh_*.ply")
        semantics = locate_one(
            output / "cropformer_inst", "inst_sem_siglip-l-16-384_*.pkl"
        )
        gt_instance = Path(f"/data/ovi_cache/gt/replica/{args.scene}/gt_instance_mesh.ply")
        gt_semantic = Path(f"/data/ovi_cache/gt/replica/{args.scene}/gt_semantic_mesh.ply")
        postprocess = [
            sys.executable, str(integration_root / "scripts/postprocess-ovi-run.py"),
            "--surface", str(surface), "--instance-semantics", str(semantics),
            "--gt-instance", str(gt_instance), "--output-dir", str(output / "postprocessed"),
            "--device", "cpu",
        ]
        run_logged(postprocess, output / "logs/postprocess.log", environment)
        evaluate = [
            sys.executable, str(integration_root / "scripts/evaluate-ovi-scene.py"),
            "--scene", args.scene, "--seed", str(args.seed),
            "--gt-instance", str(gt_instance), "--gt-semantic", str(gt_semantic),
            "--pred-instance", str(output / "postprocessed/instance_map_gt.ply"),
            "--pred-semantic", str(output / "postprocessed/semantic_map_gt.ply"),
            "--work-dir", str(output / "evaluation/work"),
            "--output", str(output / "scene_metrics.json"),
        ]
        run_logged(evaluate, output / "logs/evaluate.log", environment)
        metrics = json.loads((output / "scene_metrics.json").read_text(encoding="utf-8"))
        predicted = int(metrics.get("metrics", {}).get("num_pred_instances") or 0)
        labels = PlyData.read(str(output / "postprocessed/instance_map_gt.ply"))["vertex"]["label"]
        if predicted <= 0 or not labels.any():
            raise RuntimeError("recovered OVI cell has no projected foreground instances")
        summary = {
            "status": "success", "scene": args.scene, "seed": args.seed,
            "num_pred_instances": predicted, "source_identities": identities,
        }
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return 0
    except Exception as error:
        summary_path.write_text(
            json.dumps(
                {
                    "status": "failed", "scene": args.scene, "seed": args.seed,
                    "error": f"{type(error).__name__}: {error}",
                    "source_identities": identities,
                },
                indent=2, sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
