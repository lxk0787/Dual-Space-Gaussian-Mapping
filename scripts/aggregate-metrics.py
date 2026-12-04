#!/usr/bin/env python3
"""Generate strict aggregate JSON from scene/seed metric records."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.evaluation import aggregate_scene_metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="metrics_per_scene.json")
    parser.add_argument("output", help="metrics_aggregate.json")
    parser.add_argument(
        "--scenes",
        default="office0,office1,office2,office3,office4,room0,room1,room2",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260727)
    parser.add_argument("--method", help="aggregate only one method")
    args = parser.parse_args()

    with Path(args.input).open() as source:
        payload = json.load(source)
    records = payload["records"] if isinstance(payload, dict) else payload
    scenes = [scene for scene in args.scenes.split(",") if scene]
    seeds = [int(seed) for seed in args.seeds.split(",") if seed]
    methods = sorted(
        set(str(record.get("method", "unspecified")) for record in records)
    )
    if args.method:
        methods = [args.method]
    by_method = {}
    for method in methods:
        method_records = [
            record
            for record in records
            if str(record.get("method", "unspecified")) == method
        ]
        by_method[method] = aggregate_scene_metrics(
            method_records,
            scenes,
            seeds,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
    if len(by_method) == 1:
        method, result = next(iter(by_method.items()))
        result["method"] = method
    else:
        result = {"schema_version": 1, "by_method": by_method}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as destination:
        json.dump(result, destination, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
