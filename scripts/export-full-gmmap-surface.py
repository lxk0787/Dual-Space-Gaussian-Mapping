#!/usr/bin/env python3
"""Re-export a fixed full-GMMap surface from a serialized native map."""

import argparse
import json
from pathlib import Path

from plyfile import PlyData

from gmmapro.backends.gmmap_instance import GMMapInstanceBackend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples-per-component", type=int, default=4096)
    parser.add_argument("--sigma-scale", type=float, default=3.0)
    args = parser.parse_args()
    if args.samples_per_component <= 0 or args.sigma_scale <= 0.0:
        raise ValueError("invalid full-GMMap surface protocol")

    backend = GMMapInstanceBackend.from_saved_native_map(args.map)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    backend.export_occupied_surface(
        str(output),
        samples_per_component=args.samples_per_component,
        sigma_scale=args.sigma_scale,
    )
    ply = PlyData.read(str(output), mmap=True)
    result = {
        "schema_version": 1,
        "native_map": str(Path(args.map).resolve()),
        "output": str(output),
        "samples_per_component": args.samples_per_component,
        "sigma_scale": args.sigma_scale,
        "vertices": len(ply["vertex"]),
        "serialized_surface_bytes": output.stat().st_size,
        "map_statistics": backend.statistics(),
    }
    with output.with_suffix(".json").open("w") as destination:
        json.dump(result, destination, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
