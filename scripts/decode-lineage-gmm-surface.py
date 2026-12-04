#!/usr/bin/env python3
"""Decode a compact lineage GMM onto an existing evaluation surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData

from gmmapro.evaluation.gmm_compression import decode_model, load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--score-mode",
        choices=(
            "normalized_likelihood",
            "occupancy_support",
            "max_occupancy_support",
            "mahalanobis_support",
            "max_mahalanobis_support",
        ),
        required=True,
    )
    parser.add_argument("--candidate-components", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    surface = PlyData.read(str(args.surface))
    vertices = surface["vertex"].data
    if "label" not in vertices.dtype.names:
        raise ValueError("surface must expose a writable label property")
    points = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    model = load_model(args.model)
    labels, diagnostics = decode_model(
        model,
        points,
        candidate_components=args.candidate_components,
        chunk_size=args.chunk_size,
        workers=args.workers,
        device=args.device,
        score_mode=args.score_mode,
    )
    if labels.max(initial=0) > np.iinfo(vertices["label"].dtype).max:
        raise ValueError("decoded label does not fit output surface dtype")
    vertices["label"] = labels.astype(vertices["label"].dtype, copy=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    surface.write(str(args.output))
    summary = {
        "schema_version": 1,
        "model": str(args.model),
        "surface": str(args.surface),
        "output": str(args.output),
        "score_mode": args.score_mode,
        "vertices": int(len(labels)),
        "labeled_vertices": int(np.count_nonzero(labels)),
        "predicted_instances": int(np.unique(labels[labels > 0]).size),
        "diagnostics": diagnostics,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
