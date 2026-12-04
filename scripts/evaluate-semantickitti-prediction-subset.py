#!/usr/bin/env python3
"""Run pinned SemanticKITTI APIs on an existing exact-frame prediction tree.

The mapping job is never rerun.  Source labels are exposed through read-only
symlinks and the existing frozen-subset runner validates frame names, byte
alignment and source hashes before calling the APIs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", type=Path, required=True)
    p.add_argument("--prediction-root", type=Path, required=True,
                   help="tree with sequences/08/predictions/*.label")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sequence", type=int, default=8)
    p.add_argument("--frames", type=int, default=100)
    args = p.parse_args()
    if args.output.exists() or args.frames <= 0:
        raise ValueError("new output and positive frame count required")
    source = json.loads((args.source_run / "manifest.json").read_text())
    selected = source.get("selected_frames")
    expected = list(range(args.frames))
    if selected != expected:
        raise ValueError("source manifest must exactly cover contiguous requested frames")
    pred = args.prediction_root / "sequences" / f"{args.sequence:02d}" / "predictions"
    names = [f"{frame:06d}.label" for frame in expected]
    if not pred.is_dir() or sorted(path.name for path in pred.glob("*.label")) != names:
        raise ValueError("prediction filenames do not exactly match source manifest")
    maprun = args.output / "maprun"
    maprun.mkdir(parents=True)
    target = maprun / "official_predictions/gmmap"
    target.parent.mkdir(parents=True)
    target.symlink_to(args.prediction_root.resolve())
    write(maprun / "manifest.json", {"status": "complete", "failures": [], "sequence": args.sequence,
        "selected_frames": expected, "source_run": str(args.source_run.resolve()),
        "prediction_root": str(args.prediction_root.resolve()), "adapter": "existing-prediction-read-only-subset"})
    write(maprun / "scene_metrics.json", {"status": "complete", "source_run": str(args.source_run.resolve())})
    command = [sys.executable, str(ROOT / "scripts/evaluate-semantickitti-frozen-subset.py"),
               "--run", str(maprun), "--output", str(args.output / "official_api_subset")]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
