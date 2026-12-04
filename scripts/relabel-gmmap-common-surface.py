#!/usr/bin/env python3
"""Relabel a frozen OVI common surface from a serialized GMMap snapshot."""

import argparse
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData, PlyElement


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend  # noqa: E402


def instance_color(instance_id):
    value = (int(instance_id) * 2654435761) & 0xFFFFFF
    return np.array(
        [(value >> 16) & 255, (value >> 8) & 255, value & 255], dtype=np.uint8
    )


def write_surface(path, positions, labels, faces):
    vertices = np.empty(
        len(positions),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "u2"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = positions.T
    colors = np.full((len(labels), 3), 200, dtype=np.uint8)
    for instance_id in np.unique(labels):
        if int(instance_id) != 0:
            colors[labels == instance_id] = instance_color(instance_id)
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    vertices["label"] = labels.astype(np.uint16)
    face_records = np.empty(len(faces), dtype=[("vertex_indices", "O")])
    face_records["vertex_indices"] = [
        np.asarray(face, dtype=np.int32) for face in faces
    ]
    result = PlyData(
        [
            PlyElement.describe(vertices, "vertex"),
            PlyElement.describe(face_records, "face"),
        ],
        text=False,
    )
    result.comments.append("GMMap offline surface-support ablation")
    result.write(str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-map", required=True)
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-mahalanobis-squared", type=float, default=4.0)
    parser.add_argument("--boundary-large-sigma-m", type=float, default=0.12)
    parser.add_argument("--association-boundary-scale", type=float, default=0.75)
    parser.add_argument("--surface-boundary-scale", type=float, required=True)
    args = parser.parse_args()

    geometry = PlyData.read(args.geometry)
    vertices = geometry["vertex"].data
    positions = np.stack(
        (vertices["x"], vertices["y"], vertices["z"]), axis=-1
    ).astype(np.float32)
    faces = geometry["face"]["vertex_indices"]
    backend = GMMapInstanceBackend.from_saved_native_map(
        args.native_map,
        config=AssociationConfig(
            max_mahalanobis_squared=args.max_mahalanobis_squared,
            boundary_large_sigma_m=args.boundary_large_sigma_m,
            boundary_support_sigma_scale=args.association_boundary_scale,
            surface_label_boundary_support_sigma_scale=args.surface_boundary_scale,
        ),
    )
    labels = backend.label_points(positions)
    if np.any(labels > np.iinfo(np.uint16).max):
        raise RuntimeError("instance ID exceeds official uint16 surface protocol")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_surface(output, positions, labels, faces)
    print(
        "vertices={} labeled={} coverage={:.6f} instances={} output={}".format(
            len(labels),
            int(np.count_nonzero(labels)),
            float(np.mean(labels != 0)),
            len(np.unique(labels[labels != 0])),
            output,
        )
    )


if __name__ == "__main__":
    main()
