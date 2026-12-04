#!/usr/bin/env python3
"""Deterministic reversible-partition decoder microbenchmark.

This isolates the Python child decoder from RGB-D, VLM and native GMMap timing.
It uses 300k view points and reports 500/1100 active children, the same scale
seen in the first development runs.  It writes only a small JSON result when an
explicit output path is supplied.
"""

import argparse
import json
import time

import numpy as np

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend
from gmmapro.contracts import EvidencePartitionChild


class _Native:
    def query_components(self, *_args, **_kwargs):
        return []


def child(child_id: int, mean: np.ndarray) -> EvidencePartitionChild:
    return EvidencePartitionChild(
        child_id=child_id,
        parent_component_id=child_id,
        instance_id=(child_id % 128) + 1,
        mean_xyz=mean.astype(np.float64),
        covariance_xyz=np.eye(3, dtype=np.float64) * 0.0025,
        evidence_weight=10.0,
        positive_observations=3,
        contradiction_observations=0,
        consecutive_positive=3,
        consecutive_contradictions=0,
        revision=1,
        state="active",
        last_observed_frame=0,
    )


def run(children_count: int, points_count: int) -> dict:
    backend = GMMapInstanceBackend(
        _Native(),
        AssociationConfig(
            reversible_partitions_enabled=True,
            partition_decode_min_likelihood=0.0,
            partition_override_margin=0.0,
        ),
    )
    side = int(np.ceil(np.sqrt(children_count)))
    for index in range(children_count):
        backend._evidence_partition_children[index + 1] = child(
            index + 1,
            np.array([(index % side) * 0.08, (index // side) * 0.08, 2.0]),
        )
    backend._invalidate_partition_index()
    grid_side = int(np.ceil(np.sqrt(points_count)))
    x, y = np.meshgrid(
        np.linspace(-0.1, side * 0.08 + 0.1, grid_side),
        np.linspace(-0.1, side * 0.08 + 0.1, grid_side),
        indexing="xy",
    )
    points = np.stack((x.ravel(), y.ravel(), np.full(x.size, 2.0)), axis=-1)
    points = points[:points_count]
    start = time.perf_counter()
    labels = backend._label_with_evidence_partitions(
        points, np.zeros(len(points), dtype=np.uint32)
    )
    elapsed = time.perf_counter() - start
    return {
        "active_children": children_count,
        "points": len(points),
        "label_seconds": elapsed,
        "labeled_points": int(np.count_nonzero(labels)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=300_000)
    parser.add_argument("--children", type=int, nargs="+", default=[500, 1100])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    results = [run(count, args.points) for count in args.children]
    payload = {"benchmark": "partition_label_index_v1", "results": results}
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
