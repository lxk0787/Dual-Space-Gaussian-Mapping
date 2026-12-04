#!/usr/bin/env python3
"""Time native-map method boundaries during an unmodified outdoor runner.

The reported wall time includes instrumentation overhead and must not be used as
normal FPS/latency.  This script changes neither mapping configuration nor
algorithm thresholds; it only wraps the native map passed to
``GaussianSemanticMap`` and forwards every method call unchanged.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import time
from typing import Callable, Dict, Iterable, Optional

from gmmapro.outdoor.semantic_map import GaussianSemanticMap


ROOT = Path(__file__).resolve().parents[1]


def _percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * float(fraction)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    blend = position - lower
    return ordered[lower] * (1.0 - blend) + ordered[upper] * blend


class TimedNativeMapProxy:
    """Transparent attribute proxy recording callable wall-clock boundaries."""

    def __init__(self, target, clock: Callable[[], float] = time.perf_counter):
        object.__setattr__(self, "_timed_target", target)
        object.__setattr__(self, "_timed_clock", clock)
        object.__setattr__(self, "_timed_wrappers", {})
        object.__setattr__(self, "_timed_records", {})

    @property
    def timed_target(self):
        return object.__getattribute__(self, "_timed_target")

    def __getattr__(self, name):
        target = object.__getattribute__(self, "_timed_target")
        attribute = getattr(target, name)
        if not callable(attribute):
            return attribute
        wrappers = object.__getattribute__(self, "_timed_wrappers")
        wrapper = wrappers.get(name)
        if wrapper is not None:
            return wrapper
        clock = object.__getattribute__(self, "_timed_clock")
        records = object.__getattribute__(self, "_timed_records")

        def timed_call(*args, **kwargs):
            start = clock()
            failed = False
            try:
                return attribute(*args, **kwargs)
            except BaseException:
                failed = True
                raise
            finally:
                elapsed = float(clock() - start)
                record = records.setdefault(
                    name, {"durations_seconds": [], "exception_count": 0}
                )
                record["durations_seconds"].append(elapsed)
                if failed:
                    record["exception_count"] += 1

        timed_call.__name__ = getattr(attribute, "__name__", name)
        timed_call.__doc__ = getattr(attribute, "__doc__", None)
        wrappers[name] = timed_call
        return timed_call

    def __setattr__(self, name, value):
        if name.startswith("_timed_"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_timed_target"), name, value)

    def __dir__(self):
        return sorted(set(object.__dir__(self)) | set(dir(self.timed_target)))

    def __repr__(self):
        return f"TimedNativeMapProxy({self.timed_target!r})"

    def summary(self) -> Dict[str, object]:
        methods = {}
        records = object.__getattribute__(self, "_timed_records")
        for name in sorted(records):
            durations = list(records[name]["durations_seconds"])
            total = float(sum(durations))
            methods[name] = {
                "calls": len(durations),
                "exception_count": int(records[name]["exception_count"]),
                "total_seconds": total,
                "mean_seconds": total / len(durations),
                "minimum_seconds": min(durations),
                "p50_seconds": _percentile(durations, 0.50),
                "p95_seconds": _percentile(durations, 0.95),
                "maximum_seconds": max(durations),
                "durations_seconds": durations,
            }
        target = self.timed_target
        return {
            "target_type": f"{type(target).__module__}.{type(target).__qualname__}",
            "methods": methods,
        }


@contextmanager
def time_gaussian_native_maps(
    clock: Callable[[], float] = time.perf_counter,
):
    """Temporarily proxy every native map passed to GaussianSemanticMap."""

    original_init = GaussianSemanticMap.__init__
    proxies = []

    def timed_init(instance, native_map, *args, **kwargs):
        proxy = (
            native_map
            if isinstance(native_map, TimedNativeMapProxy)
            else TimedNativeMapProxy(native_map, clock)
        )
        proxies.append(proxy)
        return original_init(instance, proxy, *args, **kwargs)

    GaussianSemanticMap.__init__ = timed_init
    try:
        yield proxies
    finally:
        GaussianSemanticMap.__init__ = original_init


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _aggregate(proxies):
    aggregate = {}
    for proxy in proxies:
        records = object.__getattribute__(proxy, "_timed_records")
        for name, record in records.items():
            target = aggregate.setdefault(
                name, {"durations_seconds": [], "exception_count": 0}
            )
            target["durations_seconds"].extend(record["durations_seconds"])
            target["exception_count"] += record["exception_count"]
    synthetic = TimedNativeMapProxy(object())
    object.__setattr__(synthetic, "_timed_records", aggregate)
    return synthetic.summary()["methods"]


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--runner",
        type=Path,
        default=ROOT / "scripts/run-semantickitti-outdoor-benchmark.py",
    )
    parser.add_argument(
        "runner_arguments",
        nargs=argparse.REMAINDER,
        help="Arguments passed unchanged to the runner, conventionally after --.",
    )
    return parser.parse_args()


def main() -> None:
    options = _arguments()
    runner_arguments = list(options.runner_arguments)
    if runner_arguments[:1] == ["--"]:
        runner_arguments = runner_arguments[1:]
    runner = options.runner.resolve()
    if not runner.is_file():
        raise FileNotFoundError(runner)
    original_argv = list(sys.argv)
    proxies = []
    caught: Optional[BaseException] = None
    status = "success"
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        with time_gaussian_native_maps() as proxies:
            sys.argv = [str(runner), *runner_arguments]
            runpy.run_path(str(runner), run_name="__main__")
    except BaseException as error:
        caught = error
        status = "failure"
    finally:
        sys.argv = original_argv
        wall_seconds = float(time.perf_counter() - start)
        proxy_summaries = [proxy.summary() for proxy in proxies]
        aggregate = _aggregate(proxies)
        native_boundary_seconds = float(
            sum(item["total_seconds"] for item in aggregate.values())
        )
        source = ROOT / "src/gmmapro/outdoor/semantic_map.py"
        payload = {
            "schema": "outdoor_native_method_timing_v1",
            "status": status,
            "warning": (
                "instrumented wall time includes Python proxy/timer overhead and "
                "must not be reported as normal FPS or frame latency"
            ),
            "started_at_utc": started_at,
            "instrumented_wall_seconds": wall_seconds,
            "native_boundary_seconds_sum": native_boundary_seconds,
            "outside_native_boundaries_seconds": wall_seconds
            - native_boundary_seconds,
            "git_head": _git_head(),
            "semantic_map_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "runner": str(runner),
            "runner_arguments": runner_arguments,
            "python": platform.python_version(),
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES",
                )
            },
            "proxy_count": len(proxies),
            "aggregate_methods": aggregate,
            "proxies": proxy_summaries,
            "error": (
                None
                if caught is None
                else {"type": type(caught).__name__, "message": str(caught)}
            ),
        }
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"native stage timing written to {options.output}", file=sys.stderr)
    if caught is not None:
        raise caught


if __name__ == "__main__":
    main()
