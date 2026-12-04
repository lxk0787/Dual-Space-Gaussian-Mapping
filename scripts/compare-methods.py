#!/usr/bin/env python3
"""Generate strict paired scene-level comparisons from aggregate JSON."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.evaluation import paired_scene_comparison  # noqa: E402


DEFAULT_METRICS = (
    "instance_miou,instance_ap25,instance_ap50,instance_ap75,"
    "semantic_miou,semantic_macc,semantic_instance_ap25,"
    "semantic_instance_ap50,semantic_instance_ap_all"
)


def select_method(payload, method):
    if "by_method" in payload:
        if method not in payload["by_method"]:
            raise ValueError("method {!r} is absent from aggregate JSON".format(method))
        return payload["by_method"][method]
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="multi-method metrics_aggregate.json")
    parser.add_argument("output", help="paired comparison JSON")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260727)
    args = parser.parse_args()

    with Path(args.input).open() as source:
        payload = json.load(source)
    candidate = select_method(payload, args.candidate)
    baseline = select_method(payload, args.baseline)
    metrics = [metric for metric in args.metrics.split(",") if metric]
    comparisons = {}
    for offset, metric in enumerate(metrics):
        comparisons[metric] = paired_scene_comparison(
            candidate,
            baseline,
            metric,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed + offset,
        )

    result = {
        "schema_version": 1,
        "candidate": args.candidate,
        "baseline": args.baseline,
        "definition": "candidate minus baseline after seed-mean within each scene",
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "base_seed": args.bootstrap_seed,
        },
        "comparisons": comparisons,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as destination:
        json.dump(result, destination, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
