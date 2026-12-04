#!/usr/bin/env python3
"""Re-decode a frozen common surface with a saved lineage GMM.

This is a representation-decoder ablation: geometry, online identities,
object-level semantics and the fitted model remain byte-identical.  The output
manifest records source hashes so it cannot be confused with a mapping run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from plyfile import PlyData

from gmmapro.evaluation.gmm_compression import decode_model, load_model


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--score-mode",
        choices=("normalized_likelihood", "occupancy_support",
                 "max_occupancy_support",
                 "mahalanobis_support", "max_mahalanobis_support"),
        required=True,
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--candidate-components", type=int, default=2048)
    args = parser.parse_args()

    model = load_model(args.model)
    surface = PlyData.read(str(args.surface))
    vertex = surface["vertex"].data
    points = np.column_stack((vertex["x"], vertex["y"], vertex["z"]))
    started = time.perf_counter()
    labels, diagnostics = decode_model(
        model,
        points,
        candidate_components=args.candidate_components,
        chunk_size=args.chunk_size,
        workers=-1,
        device=args.device,
        score_mode=args.score_mode,
    )
    elapsed = time.perf_counter() - started
    vertex["label"] = labels.astype(vertex["label"].dtype, copy=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    surface.write(str(args.output))
    manifest = {
        "schema_version": 1,
        "condition": "frozen-model representation decoder ablation",
        "model": str(args.model.resolve()),
        "model_sha256": digest(args.model),
        "surface": str(args.surface.resolve()),
        "surface_sha256": digest(args.surface),
        "output": str(args.output.resolve()),
        "score_mode": args.score_mode,
        "device": args.device,
        "elapsed_s": elapsed,
        "diagnostics": diagnostics,
    }
    manifest_path = args.output.with_suffix(args.output.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
