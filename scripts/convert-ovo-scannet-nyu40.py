#!/usr/bin/env python3
"""Convert an official OVO ScanNet20 prediction to the OVI NYU40 mesh order.

This is a representation/evaluator adapter only.  It maps OVO's documented
reduced ScanNet20 IDs back to their NYU40 IDs and preserves OVO RLE instances.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gmmapro.evaluation.ovo_replica import (  # noqa: E402
    decode_instances, read_instance_list, write_labeled_mesh,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--semantic", required=True, type=Path)
    parser.add_argument("--instances", required=True, type=Path)
    parser.add_argument("--scannet-config", required=True, type=Path)
    parser.add_argument("--instance-output", required=True, type=Path)
    parser.add_argument("--semantic-output", required=True, type=Path)
    parser.add_argument("--diagnostics", required=True, type=Path)
    args = parser.parse_args()
    mesh = PlyData.read(str(args.mesh))
    vertices = len(mesh["vertex"])
    reduced = np.loadtxt(args.semantic, dtype=np.int64, ndmin=1)
    if len(reduced) != vertices:
        raise ValueError(f"semantic labels {len(reduced)} != mesh vertices {vertices}")
    mapping = yaml.safe_load(args.scannet_config.read_text())["map_to_reduced"]
    inverse = {int(reduced_id): int(nyu40_id) for nyu40_id, reduced_id in mapping.items()}
    semantic = np.zeros(vertices, dtype=np.uint16)
    for reduced_id, nyu40_id in inverse.items():
        semantic[reduced == reduced_id] = nyu40_id
    # OVO's final reduced class is its explicit background/unknown bucket.
    semantic[reduced == max(inverse) + 1] = 0
    instances, instance_info = decode_instances(read_instance_list(args.instances), vertices)
    write_labeled_mesh(mesh, instances, args.instance_output)
    write_labeled_mesh(mesh, semantic, args.semantic_output)
    diagnostics = {
        "vertices": vertices,
        "semantic_id_mapping": "OVO ScanNet20 reduced -> NYU40; OVO background -> 0",
        "semantic_unmapped_or_background": int(np.count_nonzero(semantic == 0)),
        "semantic_classes_predicted_nyu40": [int(value) for value in np.unique(semantic) if value],
        **instance_info,
    }
    args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
