#!/usr/bin/env python3
"""Add strict one-to-one instance diagnostics to an existing scene result."""

import argparse
import json
from pathlib import Path
import sys

from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.instance_partition import instance_partition_diagnostics  # noqa: E402


def labels(path):
    return PlyData.read(str(path))["vertex"]["label"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input).resolve()
    result = json.loads(source.read_text())
    inputs = result.get("inputs", {})
    if "gt_instance" not in inputs or "pred_instance" not in inputs:
        raise ValueError("scene result lacks gt_instance/pred_instance inputs")
    gt = labels(inputs["gt_instance"])
    predicted = labels(inputs["pred_instance"])
    if len(gt) != len(predicted):
        raise ValueError("instance meshes do not share the evaluation vertex sequence")
    diagnostics = instance_partition_diagnostics(gt, predicted)
    result["metrics"].update(diagnostics["metrics"])
    result["instance_partition_diagnostics"] = diagnostics
    result.setdefault("definitions", {})["one_to_one_instance_metrics"] = (
        "supplemental maximum-cardinality bipartite matching; one prediction "
        "and one GT instance can each be used at most once"
    )
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
