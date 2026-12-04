#!/usr/bin/env python3
"""Prepare OVI's NYU40 instance/semantic GT meshes for ScanNet-18."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = ROOT / "third_party" / "OVI-MAP"
sys.path.insert(0, str(OVI_ROOT))

from scripts.datasets.preprocess_gt_mesh import convert_scannet_mesh  # noqa: E402


SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("/data/ScanNet"))
    parser.add_argument("--output", type=Path, default=Path("/data/ovi_cache/gt/scannet"))
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    scenes = tuple(filter(None, args.scenes.split(",")))
    unknown = set(scenes) - set(SCENES)
    if unknown:
        raise ValueError("unknown OVI ScanNet scenes: {}".format(sorted(unknown)))
    scans = args.raw_root / "scans"
    source_table = args.raw_root / "scannetv2-labels.combined.tsv"
    compatibility_table = scans / source_table.name
    if not source_table.is_file():
        raise FileNotFoundError(source_table)
    if not compatibility_table.exists():
        compatibility_table.symlink_to(source_table)
    elif compatibility_table.resolve() != source_table.resolve():
        raise RuntimeError("unexpected ScanNet label table: {}".format(compatibility_table))

    records = []
    failures = []
    for scene in scenes:
        source = scans / scene
        destination = args.output / scene
        destination.mkdir(parents=True, exist_ok=True)
        expected = {
            "instance": destination / "gt_instance_mesh.ply",
            "semantic": destination / "gt_semantic_mesh_nyu40.ply",
        }
        missing_inputs = [
            str(source / (scene + suffix))
            for suffix in (
                "_vh_clean_2.labels.ply",
                "_vh_clean_2.0.010000.segs.json",
                ".aggregation.json",
            )
            if not (source / (scene + suffix)).is_file()
        ]
        try:
            if missing_inputs:
                raise FileNotFoundError(", ".join(missing_inputs))
            if not args.verify_only and not all(path.is_file() for path in expected.values()):
                convert_scannet_mesh(str(source), scene, str(destination), map_scannet200=False)
            if not all(path.is_file() and path.stat().st_size > 0 for path in expected.values()):
                raise RuntimeError("missing generated GT mesh")
            records.append(
                {
                    "scene": scene,
                    "status": "success",
                    "artifacts": {
                        name: {
                            "path": str(path),
                            "bytes": path.stat().st_size,
                            "sha256": sha256(path),
                        }
                        for name, path in expected.items()
                    },
                }
            )
        except Exception as error:
            failure = {"scene": scene, "status": "failed", "reason": repr(error)}
            records.append(failure)
            failures.append(failure)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "label_space": "NYU40",
                    "records": records,
                    "failures": failures,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
