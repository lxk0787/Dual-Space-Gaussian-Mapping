#!/usr/bin/env python3
import argparse
import json

from gmmapro.evaluation import project_instance_points_to_target


parser = argparse.ArgumentParser()
parser.add_argument("--source-points", required=True)
parser.add_argument("--target-mesh", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--distance-threshold-m", type=float, default=0.05)
args = parser.parse_args()

statistics = project_instance_points_to_target(
    args.source_points,
    args.target_mesh,
    args.output,
    args.distance_threshold_m,
)
print(json.dumps(statistics, indent=2, sort_keys=True))
