#!/usr/bin/env python3
"""Prepare the shared OVI18/RayFronts12 ScanNet directory, resumably."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from gmmapro.datasets.scannet_sens import (
    PROTOCOL_SCENES,
    ensure_label_map,
    prepare_scene,
    resolve_scenes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/ScanNet"))
    parser.add_argument(
        "--output-root",
        type=Path,
        help="default: <data-root>/processed",
    )
    parser.add_argument("--protocol", choices=sorted(PROTOCOL_SCENES), required=True)
    parser.add_argument(
        "--scenes",
        help="optional comma-separated subset; must belong to the selected protocol",
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--extract-labels",
        action="store_true",
        help="extract each downloaded <scene>_2d-label-filt.zip for RayFronts semantic GT",
    )
    parser.add_argument(
        "--hash-source",
        action="store_true",
        help="record SHA-256 of each SENS (adds one complete source read)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="default: /runs/scannet-preprocess/<protocol>.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_root = (args.output_root or data_root / "processed").resolve()
    requested = args.scenes.split(",") if args.scenes else None
    scenes = resolve_scenes(args.protocol, requested)
    if args.protocol == "rayfronts12" and args.frame_stride != 1:
        raise SystemExit(
            "official RayFronts ScanNet loader assumes contiguous source frame IDs; "
            "prepare rayfronts12 with --frame-stride 1 and use its runtime frame_skip"
        )
    ensure_label_map(data_root, output_root, args.verify_only)
    records = []
    failures = []
    for scene in scenes:
        sens = data_root / "scans" / scene / f"{scene}.sens"
        label_zip = (
            data_root / "scans" / scene / f"{scene}_2d-label-filt.zip"
            if args.extract_labels
            else None
        )
        try:
            record = prepare_scene(
                sens,
                output_root / scene,
                frame_stride=args.frame_stride,
                verify_only=args.verify_only,
                source_sha256=args.hash_source,
                label_zip=label_zip,
            )
            records.append(
                {
                    "scene": scene,
                    "frames": record["selected_frame_count"],
                    "outputs": record["outputs"],
                    "labels": record["labels"],
                }
            )
            print(f"[OK] {scene}: {record['selected_frame_count']} selected frames", flush=True)
        except Exception as error:  # every scene failure remains visible
            failures.append(
                {"scene": scene, "error_type": type(error).__name__, "error": str(error)}
            )
            print(f"[FAILED] {scene}: {type(error).__name__}: {error}", flush=True)
    result = {
        "schema_version": 1,
        "protocol": args.protocol,
        "verify_only": args.verify_only,
        "frame_stride": args.frame_stride,
        "output_root": str(output_root),
        "requested_scenes": list(scenes),
        "success_count": len(records),
        "failure_count": len(failures),
        "records": records,
        "failures": failures,
        "complete": not failures and len(records) == len(scenes),
    }
    manifest = (
        args.manifest
        if args.manifest is not None
        else Path("/runs/scannet-preprocess") / (args.protocol + ".json")
    ).resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="." + manifest.name + ".", dir=manifest.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            json.dump(result, destination, indent=2, sort_keys=True)
            destination.write("\n")
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_name, manifest)
    finally:
        temporary = Path(temporary_name)
        if temporary.exists():
            temporary.unlink()
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
