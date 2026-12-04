#!/usr/bin/env python3
"""Run RayFronts on OVI's 18 ScanNet scenes and ~200-frame selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OVI18 = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02", "scene0518_00",
)


def available_frame_ids(scene_dir: Path) -> list[int]:
    sets = []
    for name, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        sets.append({int(path.stem) for path in (scene_dir / name).glob("*" + suffix)})
    common = sorted(set.intersection(*sets))
    if not common:
        raise RuntimeError("no common frames: {}".format(scene_dir))
    return common


def ovi_selection(scene_dir: Path) -> dict:
    frames = available_frame_ids(scene_dir)
    start, end = frames[0], frames[-1] + 1
    step = max(1, (end - start) // 200)
    return {
        "start": start, "end": end, "step": step,
        "rayfronts_frame_skip": step - 1,
        "selected_frame_ids": list(range(start, end, step)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/ScanNet/processed"))
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(OVI18))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--include-structure", action="store_true")
    parser.add_argument("--reuse-step11-root", type=Path)
    parser.add_argument("--reuse-all-root", type=Path)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--minimum-free-gpu-mib", type=int, default=8192)
    args = parser.parse_args()
    scenes = tuple(filter(None, args.scenes.split(",")))
    unknown = set(scenes) - set(OVI18)
    if unknown:
        raise ValueError("unknown OVI-18 scenes: {}".format(sorted(unknown)))
    protocol = []
    failures = []
    for scene in scenes:
        selection = ovi_selection(args.data_root / scene)
        command = [
            sys.executable, str(ROOT / "scripts/run-rayfronts-scannet-benchmark.py"),
            "--data-root", str(args.data_root), "--runs-root", str(args.runs_root),
            "--scenes", scene, "--seeds", args.seeds, "--gpu", str(args.gpu),
            "--protocol", "ovi18", "--frame-skip",
            str(selection["rayfronts_frame_skip"]), "--save-predictions",
            "--minimum-free-gpu-mib", str(args.minimum_free_gpu_mib),
        ]
        if args.include_structure:
            command.append("--include-structure")
        if args.allow_shared_gpu:
            command.append("--allow-shared-gpu")
        reuse = args.reuse_all_root
        if reuse is None and selection["step"] == 11:
            reuse = args.reuse_step11_root
        if reuse is not None:
            command += ["--reuse-map-runs-root", str(reuse)]
        completed = subprocess.run(command, check=False)
        protocol.append({"scene": scene, **selection, "command": command,
                         "returncode": completed.returncode,
                         "reused_map_root": str(reuse) if reuse else None})
        if completed.returncode:
            failures.append({"scene": scene, "returncode": completed.returncode})
        args.runs_root.mkdir(parents=True, exist_ok=True)
        (args.runs_root / "ovi18_protocol.json").write_text(json.dumps({
            "schema_version": 1, "scenes": protocol, "failures": failures,
        }, indent=2, sort_keys=True), encoding="utf-8")
    records = []
    for path in sorted(args.runs_root.glob("rayfronts_naradio*/scene*/seed-*/scene_metrics.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    failures.extend(record for record in records if record.get("status") != "success")
    (args.runs_root / "metrics_per_scene.json").write_text(json.dumps({
        "schema_version": 1, "records": records, "failures": failures,
    }, indent=2, sort_keys=True), encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
