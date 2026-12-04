#!/usr/bin/env python3
"""Collect per-run performance JSON into strict scene/seed metric records."""

import argparse
import json
import math
from pathlib import Path


def split_csv(value, cast=str):
    return [cast(item) for item in value.split(",") if item]


def flatten_numeric(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in sorted(value.items()):
            name = "{}.{}".format(prefix, key) if prefix else str(key)
            result.update(flatten_numeric(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            result[prefix] = number
    return result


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
    sources = {}
    for source in sorted(root.rglob("seed-*/performance.json")):
        leaf = source.parent
        try:
            seed = int(leaf.name[len("seed-"):])
        except ValueError:
            continue
        key = (leaf.parent.parent.name, leaf.parent.name, seed)
        if key not in expected:
            continue
        if key in sources:
            raise RuntimeError(
                "duplicate performance records for {}: {} and {}".format(
                    key, sources[key], source
                )
            )
        sources[key] = source
    records = []
    for method in methods:
        for scene in scenes:
            for seed in seeds:
                source = sources.get((method, scene, seed))
                record = {"method": method, "scene": scene, "seed": seed}
                if source is None:
                    record.update({
                        "status": "failed",
                        "failure": {
                            "stage": "performance_collection",
                            "reason": "missing performance.json",
                            "input_root": str(root),
                        },
                    })
                else:
                    with source.open() as stream:
                        performance = json.load(stream)
                    record.update({
                        "status": "success",
                        "metrics": flatten_numeric(performance),
                        "source": str(source),
                    })
                records.append(record)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        json.dump({"records": records}, stream, indent=2, sort_keys=True)
    print(json.dumps({"output": str(output), "records": len(records)}))


if __name__ == "__main__":
    main()
