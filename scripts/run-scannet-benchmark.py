#!/usr/bin/env python3
"""Run the OVI ScanNet-18 protocol through the controlled indoor runner.

The upstream OVI script selects approximately 200 frames per ScanNet scan by
setting ``end=index_max+1`` and ``step=(end-start)//200``.  ScanNet scans have
different lengths, so this wrapper resolves and records that range per scene
before delegating to the shared backend runner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI18 = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)


def available_frame_ids(scene_dir: Path) -> list[int]:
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


def official_range(scene_dir: Path) -> tuple[int, int, int, list[int]]:
    available = available_frame_ids(scene_dir)
    start = available[0]
    end = available[-1] + 1
    step = max(1, (end - start) // 200)
    selected = list(range(start, end, step))
    return start, end, step, selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/ScanNet/processed"))
    parser.add_argument("--cache-root", type=Path, default=Path("/data/ovi_cache"))
    parser.add_argument("--gt-root", type=Path, default=Path("/data/ovi_cache/gt/scannet"))
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(OVI18))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--methods", default="ovi_tsdf,gmmap_ovi_instance_gmm")
    parser.add_argument("--gpu", type=int, required=True)
    args, forwarded = parser.parse_known_args()
    forbidden = {"--dataset", "--start", "--end", "--step"}
    conflicts = forbidden.intersection(forwarded)
    if conflicts:
        raise ValueError("wrapper owns arguments: {}".format(sorted(conflicts)))
    scenes = tuple(filter(None, args.scenes.split(",")))
    unknown = set(scenes) - set(OVI18)
    if unknown:
        raise ValueError("unknown OVI ScanNet-18 scenes: {}".format(sorted(unknown)))

    args.runs_root.mkdir(parents=True, exist_ok=True)
    protocol_records = []
    failures = []
    metric_records = []
    for scene in scenes:
        start, end, step, selected = official_range(args.data_root / scene)
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run-replica-benchmark.py"),
            "--dataset", "scannet_nyu",
            "--data-root", str(args.data_root),
            "--cache-root", str(args.cache_root),
            "--gt-root", str(args.gt_root),
            "--runs-root", str(args.runs_root),
            "--scenes", scene,
            "--seeds", args.seeds,
            "--methods", args.methods,
            "--start", str(start), "--end", str(end), "--step", str(step),
            "--gpu", str(args.gpu),
            *forwarded,
        ]
        record = {
            "scene": scene,
            "start": start,
            "end": end,
            "step": step,
            "selected_frame_count": len(selected),
            "selected_frame_ids": selected,
            "command": command,
        }
        completed = subprocess.run(command, check=False)
        record["returncode"] = completed.returncode
        protocol_records.append(record)
        scene_summary = args.runs_root / "metrics_per_scene.json"
        if scene_summary.is_file():
            try:
                metric_records.extend(
                    json.loads(scene_summary.read_text(encoding="utf-8"))["records"]
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                failures.append(
                    {"scene": scene, "stage": "collect", "reason": repr(error)}
                )
        if completed.returncode:
            failures.append({"scene": scene, "returncode": completed.returncode})
        (args.runs_root / "scannet_ovi18_protocol.json").write_text(
            json.dumps(
                {"schema_version": 1, "records": protocol_records, "failures": failures},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (args.runs_root / "metrics_per_scene.json").write_text(
            json.dumps(
                {"schema_version": 1, "records": metric_records, "failures": failures},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
