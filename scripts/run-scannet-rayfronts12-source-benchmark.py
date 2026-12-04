#!/usr/bin/env python3
"""Build OVI/GMMap source maps on the exact RayFronts ScanNet-12 frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAYFRONTS12 = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02", "scene0518_00",
)
RAYFRONTS_FRAME_SKIP = 10
RAYFRONTS_STEP = RAYFRONTS_FRAME_SKIP + 1


def common_frame_ids(scene_dir: Path) -> list[int]:
    sets = []
    for name, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        directory = scene_dir / name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        sets.append({int(path.stem) for path in directory.glob("*" + suffix)})
    common = sorted(set.intersection(*sets))
    if not common:
        raise RuntimeError("no common RGB-D-pose frames in {}".format(scene_dir))
    return common


def collect_leaf_records(root: Path, methods, scene: str, seeds):
    records, failures = [], []
    for method in methods:
        for seed in seeds:
            path = root / method / scene / "seed-{}".format(seed) / "metrics_per_scene.json"
            if not path.is_file():
                failures.append({
                    "scene": scene, "method": method, "seed": seed,
                    "stage": "collect", "reason": "missing {}".format(path),
                })
                continue
            packet = json.loads(path.read_text(encoding="utf-8"))
            leaf = packet.get("records", ())
            if len(leaf) != 1:
                failures.append({
                    "scene": scene, "method": method, "seed": seed,
                    "stage": "collect", "reason": "invalid leaf record count",
                })
                continue
            records.extend(leaf)
            if leaf[0].get("status") != "success":
                failures.append(leaf[0])
    return records, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/ScanNet/processed"))
    parser.add_argument("--cache-root", type=Path, default=Path("/data/ovi_cache"))
    parser.add_argument("--gt-root", type=Path, default=Path("/data/ovi_cache/gt/scannet"))
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(RAYFRONTS12))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--methods", default="ovi_tsdf,gmmap_ovi_instance_gmm")
    parser.add_argument("--gpu", type=int, required=True)
    args, forwarded = parser.parse_known_args()
    forbidden = {"--dataset", "--start", "--end", "--step"}
    conflicts = forbidden.intersection(forwarded)
    if conflicts:
        raise ValueError("wrapper owns arguments: {}".format(sorted(conflicts)))
    scenes = tuple(filter(None, args.scenes.split(",")))
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    methods = tuple(filter(None, args.methods.split(",")))
    unknown = set(scenes) - set(RAYFRONTS12)
    if unknown:
        raise ValueError("scene outside RayFronts ScanNet-12: {}".format(sorted(unknown)))

    args.runs_root.mkdir(parents=True, exist_ok=True)
    protocol_records, all_records, failures = [], [], []
    for scene in scenes:
        available = common_frame_ids(args.data_root / scene)
        start, end = available[0], available[-1] + 1
        selected = list(range(start, end, RAYFRONTS_STEP))
        missing_selected = sorted(set(selected) - set(available))
        if missing_selected:
            raise RuntimeError(
                "RayFronts selection includes unavailable frames in {}: {}".format(
                    scene, missing_selected[:8]
                )
            )
        command = [
            sys.executable, str(PROJECT_ROOT / "scripts/run-replica-benchmark.py"),
            "--dataset", "scannet_nyu",
            "--data-root", str(args.data_root),
            "--cache-root", str(args.cache_root),
            "--gt-root", str(args.gt_root),
            "--runs-root", str(args.runs_root),
            "--scenes", scene, "--seeds", args.seeds,
            "--methods", args.methods,
            "--start", str(start), "--end", str(end),
            "--step", str(RAYFRONTS_STEP), "--gpu", str(args.gpu),
            *forwarded,
        ]
        completed = subprocess.run(command, check=False)
        records, scene_failures = collect_leaf_records(
            args.runs_root, methods, scene, seeds
        )
        all_records.extend(records)
        failures.extend(scene_failures)
        if completed.returncode:
            failures.append({"scene": scene, "returncode": completed.returncode})
        protocol_records.append({
            "scene": scene, "start": start, "end": end,
            "frame_skip": RAYFRONTS_FRAME_SKIP, "step": RAYFRONTS_STEP,
            "selected_frame_count": len(selected),
            "selected_frame_ids": selected, "command": command,
            "returncode": completed.returncode,
        })
        (args.runs_root / "rayfronts12_source_protocol.json").write_text(
            json.dumps({
                "schema_version": 1, "records": protocol_records,
                "failures": failures,
            }, indent=2, sort_keys=True), encoding="utf-8",
        )
        (args.runs_root / "metrics_per_scene.json").write_text(
            json.dumps({
                "schema_version": 1, "records": all_records,
                "failures": failures,
            }, indent=2, sort_keys=True), encoding="utf-8",
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
