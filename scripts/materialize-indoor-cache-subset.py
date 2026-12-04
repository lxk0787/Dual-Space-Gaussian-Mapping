#!/usr/bin/env python3
"""Create a manifest-correct indoor cache view using read-only symlinks.

CropFormer and depth segmentation are expensive frozen inputs.  Development
runs may use a strict prefix without recomputing either frontend, but the
benchmark contract requires its manifest to describe exactly that prefix.
This utility creates a small `/runs` cache view and never modifies the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset", default="replica")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--step", type=int, default=10)
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def link(source: Path, destination: Path) -> None:
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("cache subset target already differs: {}".format(destination))
    destination.symlink_to(source.resolve())


def main() -> None:
    args = parse_args()
    expected = list(range(args.start, args.end, args.step))
    source_crop = args.source_root / "cropformer" / args.dataset / args.scene
    source_depth = args.source_root / "depth_segments" / args.dataset / args.scene
    output_crop = args.output_root / "cropformer" / args.dataset / args.scene
    output_depth = args.output_root / "depth_segments" / args.dataset / args.scene
    output_crop.mkdir(parents=True, exist_ok=True)
    output_depth.mkdir(parents=True, exist_ok=True)

    crop = json.loads((source_crop / "cropformer_manifest.json").read_text())
    crop_by_frame = {}
    for record in crop["records"]:
        stem = Path(record["output"]).stem
        frame = int("".join(character for character in stem if character.isdigit()))
        crop_by_frame[frame] = record
    depth = json.loads((source_depth / "depth_segments_manifest.json").read_text())
    depth_by_frame = {int(record["frame_id"]): record for record in depth["records"]}
    missing = [value for value in expected if value not in crop_by_frame or value not in depth_by_frame]
    if missing:
        raise ValueError("source cache misses selected frames: {}".format(missing))

    crop_records = []
    depth_records = []
    for frame in expected:
        crop_record = dict(crop_by_frame[frame])
        crop_source = Path(crop_record["output"])
        crop_target = output_crop / crop_source.name
        link(crop_source, crop_target)
        crop_record["output"] = str(crop_target.absolute())
        crop_records.append(crop_record)

        depth_record = dict(depth_by_frame[frame])
        if depth_record.get("status") == "success":
            depth_source = Path(depth_record["file"])
            depth_target = output_depth / depth_source.name
            link(depth_source, depth_target)
            depth_record["file"] = str(depth_target.absolute())
        depth_records.append(depth_record)

    crop.update(start=args.start, end=args.end, step=args.step, records=crop_records)
    crop["source_manifest"] = str((source_crop / "cropformer_manifest.json").resolve())
    crop["cache_sha256"] = hashlib.sha256(
        "".join(record["sha256"] for record in crop_records).encode()
    ).hexdigest()
    depth.update(start=args.start, end=args.end, step=args.step, records=depth_records)
    depth["source_manifest"] = str((source_depth / "depth_segments_manifest.json").resolve())
    atomic_json(output_crop / "cropformer_manifest.json", crop)
    atomic_json(output_depth / "depth_segments_manifest.json", depth)
    print(json.dumps({
        "frames": len(expected),
        "cropformer": str(output_crop),
        "depth_segments": str(output_depth),
    }, indent=2))


if __name__ == "__main__":
    main()
