#!/usr/bin/env python3
"""Deterministic CPU microbenchmark for the v14 merge-audit path."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from gmmapro.tracking import (
    GaussianInstanceTrace,
    GaussianInstanceTraceConfig,
    LineageAuditObservation,
    LineageMergeAuditConfig,
    ReversibleLineageMergeAuditor,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--entities", type=int, default=64)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--maximum-seconds-per-frame", type=float, default=0.5)
    args = parser.parse_args()
    if args.entities < 2 or args.frames <= 0:
        raise ValueError("benchmark requires positive frames and at least two entities")

    rng = np.random.default_rng(0)
    trace = GaussianInstanceTrace(GaussianInstanceTraceConfig(
        enabled=True, window=5, maximum_instances=4,
    ))
    supports = []
    for entity in range(args.entities):
        shared = entity // 2
        supports.append(((shared + 1, 1.0), (1000 + entity, 0.5)))
    trace_start = time.perf_counter()
    for frame in range(args.frames):
        trace.observe_frame(frame, supports, tuple(range(1, args.entities + 1)))
    trace_seconds = time.perf_counter() - trace_start

    rgb = np.zeros((args.height, args.width, 3), np.uint8)
    depth = np.ones((args.height, args.width), np.float32)
    masks = []
    stripe = max(1, args.width // args.entities)
    for entity in range(args.entities):
        mask = np.zeros((args.height, args.width), bool)
        lower = min(args.width - 1, entity * stripe)
        upper = min(args.width, max(lower + 1, (entity + 1) * stripe))
        mask[:, lower:upper] = True
        masks.append(mask)
        if entity % 2:
            rgb[:, lower:upper] = 255
    point_clouds = []
    for entity in range(args.entities):
        center = np.asarray([0.04 * entity, 0.0, 2.0])
        point_clouds.append(
            (center + rng.normal(0.0, 0.01, size=(2048, 3))).astype(np.float32)
        )

    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(
        enabled=True,
        minimum_confirmations=3,
        minimum_points=16,
        maximum_points_per_observation=512,
    ))
    observations = tuple(
        LineageAuditObservation(
            lineage_id=entity + 1,
            proposed_instance_id=entity // 8 + 1,
            source_group_id=entity + 1,
            points_world=point_clouds[entity],
            mask=masks[entity],
            component_signature=trace.instance_signature(entity + 1),
        )
        for entity in range(args.entities)
    )
    audit_start = time.perf_counter()
    for frame in range(args.frames):
        auditor.observe(frame, observations, rgb, depth)
    audit_seconds = time.perf_counter() - audit_start
    seconds_per_frame = (trace_seconds + audit_seconds) / args.frames
    result = {
        "frames": args.frames,
        "entities": args.entities,
        "trace_seconds_per_frame": trace_seconds / args.frames,
        "audit_seconds_per_frame": audit_seconds / args.frames,
        "combined_seconds_per_frame": seconds_per_frame,
        "audit_statistics": auditor.statistics(),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if seconds_per_frame >= args.maximum_seconds_per_frame:
        raise SystemExit(
            "merge-audit microbenchmark exceeded {:.3f} s/frame".format(
                args.maximum_seconds_per_frame
            )
        )


if __name__ == "__main__":
    main()
