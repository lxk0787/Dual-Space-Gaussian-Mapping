#!/usr/bin/env python3
"""Merge leaf benchmark records without silently dropping missing cells."""

import argparse
import json
from pathlib import Path


def split_csv(value, cast=str):
    return [cast(item) for item in value.split(",") if item]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", required=True)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--seeds", required=True)
    args = parser.parse_args()

    root = Path(args.input_root).resolve()
    methods = split_csv(args.methods)
    scenes = split_csv(args.scenes)
    seeds = split_csv(args.seeds, int)
    expected = {
        (method, scene, seed)
        for method in methods for scene in scenes for seed in seeds
    }
    records = {}
    sources = {}
    for path in sorted(root.rglob("seed-*/metrics_per_scene.json")):
        with path.open() as stream:
            payload = json.load(stream)
        for record in payload.get("records", []):
            key = (record.get("method"), record.get("scene"), record.get("seed"))
            if key not in expected:
                continue
            if key in records and records[key] != record:
                raise RuntimeError(
                    "conflicting records for {}: {} and {}".format(
                        key, sources[key], path
                    )
                )
            records[key] = record
            sources[key] = str(path)

    for key in sorted(expected - set(records)):
        method, scene, seed = key
        records[key] = {
            "method": method,
            "scene": scene,
            "seed": seed,
            "status": "failed",
            "failure": {
                "stage": "merge",
                "reason": "missing leaf metrics_per_scene.json",
            },
        }

    ordered = [records[key] for key in sorted(expected)]
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        json.dump(
            {
                "records": ordered,
                "expected_cells": len(expected),
                "found_leaf_records": len(sources),
                "source_files": sorted(set(sources.values())),
            },
            stream,
            indent=2,
            sort_keys=True,
        )
    print(json.dumps({"output": str(output), "records": len(ordered)}))


if __name__ == "__main__":
    main()
