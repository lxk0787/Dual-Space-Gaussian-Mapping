#!/usr/bin/env python3
"""Reproduce the bounded public-GT audit of a canonical FindAnything surface.

This is a reporting adapter: it never reruns FindAnything mapping and rejects
anything except a complete canonical-640x480 100-frame native artifact.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", type=Path,
                   default=Path("/runs/findanything-foundation-dev100/runtime-canonical-80m-r1"))
    p.add_argument("--surface", type=Path,
                   default=Path("/runs/outdoor-common-canonical-dev100-r2/findanything_surface.npz"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads((args.source_run / "manifest.json").read_text())
    if (source.get("status") != "complete" or source.get("network_input") != "canonical-640x480"
            or source.get("completion", {}).get("selected_frames") != 100
            or source["completion"].get("async_frame_drops")):
        raise ValueError("complete no-drop canonical FindAnything source required")
    args.output.mkdir(parents=True)
    maprun = args.output / "maprun"
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate-semantickitti-surface.py"),
                    "--surface", str(args.surface), "--sequence", "8", "--start", "0", "--end", "100",
                    "--output", str(maprun), "--skip-official-scripts"], cwd=ROOT, check=True)
    (maprun / "official_predictions").mkdir()
    (maprun / "official_predictions/gmmap").symlink_to(maprun / "predictions")
    (maprun / "manifest.json").write_text(json.dumps({"status": "complete", "failures": [], "sequence": 8,
        "selected_frames": list(range(100)), "source_run": str(args.source_run.resolve()),
        "source_surface": str(args.surface.resolve()), "adapter": "fixed-findanything-surface-projection"}, indent=2) + "\n")
    (maprun / "scene_metrics.json").write_text("{\n  \"status\": \"complete\"\n}\n")
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate-semantickitti-frozen-subset.py"),
                    "--run", str(maprun), "--output", str(args.output / "official_api_subset")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
