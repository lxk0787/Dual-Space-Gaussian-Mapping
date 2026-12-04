#!/usr/bin/env python3
"""Export native FindAnything CSV+PLY IDs onto an explicit query point set."""

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.evaluation.findanything_native import (  # noqa: E402
    assign_findanything_native_surface,
    load_findanything_native_surface,
    load_findanything_text_queries,
    save_findanything_native_export,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-directory", type=Path, required=True)
    parser.add_argument("--query-npz", type=Path, required=True)
    parser.add_argument("--query-key", default="xyz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh-coordinate-frame", required=True)
    parser.add_argument("--query-coordinate-frame", required=True)
    transform = parser.add_mutually_exclusive_group(required=True)
    transform.add_argument("--query-from-mesh", type=Path)
    transform.add_argument("--identity-query-from-mesh", action="store_true")
    parser.add_argument("--max-distance-m", type=float, default=0.5)
    parser.add_argument("--feature-model-sha256", required=True)
    parser.add_argument("--text-query-npz", type=Path)
    return parser.parse_args()


def load_np_array(path, key):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise KeyError(f"{key!r} is absent from {path}")
            return np.asarray(archive[key])
    return np.loadtxt(path)


def main():
    args = arguments()
    query_xyz = load_np_array(args.query_npz, args.query_key)
    query_from_mesh = (
        np.eye(4, dtype=np.float64)
        if args.identity_query_from_mesh
        else load_np_array(args.query_from_mesh, "query_from_mesh")
    )
    surface = load_findanything_native_surface(
        args.results_directory,
        query_from_mesh=query_from_mesh,
        mesh_coordinate_frame=args.mesh_coordinate_frame,
        query_coordinate_frame=args.query_coordinate_frame,
    )
    assignments = assign_findanything_native_surface(
        surface, query_xyz, max_distance_m=args.max_distance_m
    )
    text_queries = (
        None
        if args.text_query_npz is None
        else load_findanything_text_queries(
            args.text_query_npz,
            feature_model_sha256=args.feature_model_sha256,
        )
    )
    manifest = save_findanything_native_export(
        args.output,
        query_xyz=query_xyz,
        surface=surface,
        assignments=assignments,
        feature_model_sha256=args.feature_model_sha256,
        mesh_coordinate_frame=args.mesh_coordinate_frame,
        query_coordinate_frame=args.query_coordinate_frame,
        query_from_mesh=query_from_mesh,
        max_distance_m=args.max_distance_m,
        query_source_path=args.query_npz,
        text_queries=text_queries,
        unresolved_prerequisites=(
            "caller-provided FindAnything runtime and model provenance were not "
            "verified by this offline export",
            "official SemanticKITTI GT-pose input wiring is not implemented upstream",
            "no official SemanticKITTI FindAnything sequence manifest was released",
        ),
    )
    print(manifest)


if __name__ == "__main__":
    main()
