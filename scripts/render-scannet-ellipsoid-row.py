#!/usr/bin/env python3
"""Render one ScanNet GMMap ellipsoid row in an isolated process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    helper = runpy.run_path(
        str(Path(__file__).with_name(
            "generate-incremental-instance-gmm-v2-report.py"
        )),
        run_name="ellipsoid_helper",
    )
    summary = helper["ellipsoid_rows"](args.scene, args.run, args.output)
    summary["status"] = "success"
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
