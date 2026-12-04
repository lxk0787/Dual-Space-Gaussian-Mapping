#!/usr/bin/env python3
"""Emit explicit M6 failure cells when authorized ScanNet data is unavailable."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


SCENES = [
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/data/ScanNet")
    parser.add_argument("--output", default="/runs/m6-scannet-blocked/metrics_per_scene.json")
    parser.add_argument(
        "--methods", default="ovi_tsdf,gmmap_common,gmmap_full,ovo_slam"
    )
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    data_root = Path(args.data_root).resolve()
    if data_root.exists():
        raise RuntimeError(
            "{} now exists; run input validation instead of recording a missing-data blocker".format(
                data_root
            )
        )
    methods = [item for item in args.methods.split(",") if item]
    seeds = [int(item) for item in args.seeds.split(",") if item]
    records = []
    for method in methods:
        for scene in SCENES:
            for seed in seeds:
                records.append({
                    "method": method,
                    "scene": scene,
                    "seed": seed,
                    "status": "failed",
                    "failure": {
                        "stage": "m6_preflight",
                        "reason": "official authorized ScanNet data unavailable",
                        "required_scene_path": str(data_root / "scans" / scene),
                        "authorization_required": True,
                    },
                })
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        json.dump({
            "schema_version": 1,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "official_ovi_scene_list": SCENES,
            "records": records,
        }, stream, indent=2, sort_keys=True)
    print(json.dumps({"output": str(output), "failed_cells": len(records)}))


if __name__ == "__main__":
    main()
