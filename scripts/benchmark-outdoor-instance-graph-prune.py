#!/usr/bin/env python3
"""Microbenchmark full-table versus touched-row instance-graph pruning.

This isolates the exact top-K maintenance kernel.  It is not an end-to-end
frame-rate measurement and does not load a dataset, model, map, or ground truth.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.outdoor import ellipsoid_instances
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--components", type=int, default=42154)
    parser.add_argument("--touched", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=30)
    return parser.parse_args()


def _graph(component_count: int) -> OnlineEllipsoidInstanceGraph:
    graph = OnlineEllipsoidInstanceGraph()
    graph._positive = {
        component: {
            component % 9000 + 1: 0.8,
            (component + 1) % 9000 + 1: 0.4,
        }
        for component in range(1, component_count + 1)
    }
    graph._negative = {
        component: {component % 9000 + 1: 0.2}
        for component in range(2, component_count + 1, 2)
    }
    return graph


def _measure(graph: OnlineEllipsoidInstanceGraph, components, repeats: int) -> dict:
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        graph._prune(components)
        durations.append(float(time.perf_counter() - started))
    return {
        "durations_seconds": durations,
        "median_seconds": statistics.median(durations),
        "mean_seconds": statistics.mean(durations),
        "minimum_seconds": min(durations),
        "maximum_seconds": max(durations),
    }


def main() -> None:
    options = _arguments()
    if options.components <= 0 or options.touched <= 0:
        raise ValueError("component and touched counts must be positive")
    if options.touched > options.components or options.repeats <= 0:
        raise ValueError("invalid touched count or repeat count")
    graph = _graph(options.components)
    touched = tuple(range(1, options.touched + 1))
    graph._prune(None)
    full = _measure(graph, None, options.repeats)
    localized = _measure(graph, touched, options.repeats)
    payload = {
        "schema": "outdoor_instance_graph_prune_microbenchmark_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "top-K prune microkernel only; not end-to-end frame latency",
        "component_rows": options.components,
        "touched_rows": options.touched,
        "repeats": options.repeats,
        "full_table": full,
        "touched_rows_only": localized,
        "median_speedup": full["median_seconds"] / localized["median_seconds"],
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source": {
            "benchmark": str(Path(__file__).resolve()),
            "benchmark_sha256": _sha256(Path(__file__).resolve()),
            "implementation": str(Path(ellipsoid_instances.__file__).resolve()),
            "implementation_sha256": _sha256(
                Path(ellipsoid_instances.__file__).resolve()
            ),
        },
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "full_table_median_seconds": full["median_seconds"],
        "touched_rows_median_seconds": localized["median_seconds"],
        "median_speedup": payload["median_speedup"],
    }, indent=2))


if __name__ == "__main__":
    main()
