#!/usr/bin/env python3
"""Export ordered ScanNet NYU40 labels for an unchanged OVO-SLAM run."""

from __future__ import annotations

import argparse
from pathlib import Path

from plyfile import PlyData


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-ply", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    labels = PlyData.read(str(args.label_ply))["vertex"]["label"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(str(int(value)) for value in labels) + "\n")


if __name__ == "__main__":
    main()
