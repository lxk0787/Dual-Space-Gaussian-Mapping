#!/usr/bin/env python3
"""Export reproducible JSON hot-path data from an outdoor cProfile run."""

import argparse
import hashlib
import json
import pstats
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    if args.limit <= 0:
        raise ValueError("limit must be positive")
    profile = pstats.Stats(str(args.profile))
    rows = []
    for (filename, line, function), values in profile.stats.items():
        primitive_calls, total_calls, own_seconds, cumulative_seconds, _ = values
        if filename.endswith("/gmmapro/outdoor/semantic_map.py"):
            rows.append(
                {
                    "function": function,
                    "line": line,
                    "primitive_calls": primitive_calls,
                    "total_calls": total_calls,
                    "own_seconds": own_seconds,
                    "cumulative_seconds": cumulative_seconds,
                }
            )
    rows.sort(
        key=lambda row: (-row["cumulative_seconds"], -row["own_seconds"], row["line"])
    )
    payload = {
        "schema": "outdoor_semantic_cprofile_summary_v1",
        "profile": str(args.profile.resolve()),
        "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        "total_calls": profile.total_calls,
        "primitive_calls": profile.prim_calls,
        "total_seconds": profile.total_tt,
        "semantic_map_hot_paths": rows[: args.limit],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
