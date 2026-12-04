#!/usr/bin/env python3
"""Complete the frozen Replica OVI-label per-instance GMM-2048 matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENES = (
    "office0", "office1", "office2", "office3", "office4",
    "room0", "room1", "room2",
)


def split_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def ovi_leaf(runs_root: Path, scene: str, seed: int) -> Path:
    candidates = (
        runs_root / scene / "ovi_tsdf" / scene / f"seed-{seed}",
        runs_root / "ovi_tsdf" / scene / f"seed-{seed}",
    )
    for candidate in candidates:
        if (candidate / "scene_metrics.json").is_file():
            return candidate
    raise FileNotFoundError(f"missing frozen OVI leaf for {scene} seed {seed}")


def oracle_command(
    *, scene: str, seed: int, source: Path, leaf: Path, output: Path,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts/run-gmm-compression-oracle.py"),
        "--scene", scene,
        "--seed", str(seed),
        "--gt-instance", f"/data/ovi_cache/gt/replica/{scene}/gt_instance_mesh.ply",
        "--gt-semantic", f"/data/ovi_cache/gt/replica/{scene}/gt_semantic_mesh.ply",
        "--fitting-surface", str(leaf / "cropformer_inst/instance_mesh_200.ply"),
        "--source", "ovi_label_oracle", str(source),
        str(leaf / "postprocessed/semantic_map_gt.ply"),
        str(leaf / "serialized_map/object_table.npz"),
        "--allow-source-subset",
        "--budgets", "2048",
        "--output-root", str(output),
        "--reference-ovi-map", str(leaf / "serialized_map/map.ovi_tsdf"),
        "--reference-ovi-object-table",
        str(leaf / "serialized_map/object_table.npz"),
        "--covariance-floor-m", "0.01",
        "--support-sigma", "3.0",
        "--minimum-points-per-component", "8",
        "--split-refinement-steps", "3",
        "--budget-size-exponent", "0.5",
        "--candidate-components", "4096",
        "--score-mode", "mahalanobis_support",
        "--chunk-size", "32768",
        "--workers", "10",
        "--device", "cuda:0",
    ]


def oracle_environment(gpu: int) -> dict[str, str]:
    """Return the deterministic CUDA environment required by the oracle.

    ``run-gmm-compression-oracle.py`` enables PyTorch deterministic algorithms.
    CuBLAS therefore requires its workspace configuration to be present before
    the child Python interpreter imports torch; setting it inside the child is
    too late for CUDA >= 10.2.
    """
    environment = os.environ.copy()
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    environment["PYTHONPATH"] = str(ROOT / "src")
    return environment


def invocation_summary_path(output_root: Path, gpu: int, *, pid: int) -> Path:
    """Allocate a collision-free summary path for concurrent GPU workers."""
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return output_root / "job_summaries" / (
        f"{timestamp}-gpu-{gpu}-pid-{pid}.json"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", default=",".join(DEFAULT_SCENES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument(
        "--ovi-runs-root", default="/runs/replica-formal-accuracy", type=Path
    )
    parser.add_argument(
        "--prepared-root",
        default="/runs/gmm-compression-oracle/prepared-unified-v1",
        type=Path,
    )
    parser.add_argument(
        "--output-root",
        default="/runs/unified-baselines-v1/replica-ovi-label-gmm",
        type=Path,
    )
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    scenes = split_csv(args.scenes)
    seeds = tuple(int(value) for value in split_csv(args.seeds))
    unknown = sorted(set(scenes) - set(DEFAULT_SCENES))
    if unknown:
        parser.error(f"unknown Replica scenes: {unknown}")

    environment = oracle_environment(args.gpu)
    records: list[dict[str, object]] = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = invocation_summary_path(
        args.output_root, args.gpu, pid=os.getpid()
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for scene in scenes:
            output = args.output_root / scene / f"seed-{seed}"
            metrics = output / "ovi_label_oracle/budget-002048/metrics.json"
            if metrics.is_file() and not args.rerun:
                records.append({"scene": scene, "seed": seed, "status": "skipped"})
                continue
            started = time.perf_counter()
            try:
                leaf = ovi_leaf(args.ovi_runs_root, scene, seed)
                source = (
                    args.prepared_root / scene / f"seed-{seed}"
                    / "ovi_label_oracle.common.ply"
                )
                if not source.is_file():
                    raise FileNotFoundError(f"missing prepared source: {source}")
                command = oracle_command(
                    scene=scene, seed=seed, source=source, leaf=leaf, output=output
                )
                completed = subprocess.run(command, env=environment)
                status = "success" if completed.returncode == 0 else "failed"
                record = {
                    "scene": scene,
                    "seed": seed,
                    "status": status,
                    "returncode": completed.returncode,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            except Exception as error:  # retain every failed cell
                record = {
                    "scene": scene,
                    "seed": seed,
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "elapsed_seconds": time.perf_counter() - started,
                }
            records.append(record)
            summary_path.write_text(
                json.dumps({"gpu": args.gpu, "records": records}, indent=2) + "\n",
                encoding="utf-8",
            )
    return int(any(row["status"] == "failed" for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
