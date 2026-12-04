from pathlib import Path
from typing import Dict

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def _positions(ply: PlyData) -> np.ndarray:
    return np.stack(
        [ply["vertex"]["x"], ply["vertex"]["y"], ply["vertex"]["z"]],
        axis=-1,
    ).astype(np.float32)


def _instance_color(instance_id: int) -> np.ndarray:
    value = (int(instance_id) * 2654435761) & 0xFFFFFF
    return np.array(
        [(value >> 16) & 255, (value >> 8) & 255, value & 255],
        dtype=np.uint8,
    )


def project_instance_points_to_target(
    source_points_path: str,
    target_mesh_path: str,
    output_path: str,
    distance_threshold_m: float = 0.05,
) -> Dict[str, float]:
    """Apply the official one-nearest-neighbor surface postprocessing rule."""
    if distance_threshold_m <= 0.0:
        raise ValueError("distance threshold must be positive")
    source = PlyData.read(source_points_path)
    target = PlyData.read(target_mesh_path)
    source_points = _positions(source)
    target_points = _positions(target)
    if "label" not in source["vertex"].data.dtype.names:
        raise ValueError("full-GMMap point cloud has no instance label field")
    if len(source_points) == 0:
        raise ValueError("full-GMMap point cloud is empty")
    source_labels = np.asarray(source["vertex"]["label"], dtype=np.uint16)

    distances, indices = cKDTree(source_points).query(target_points, k=1, workers=-1)
    matched = distances < distance_threshold_m
    output_labels = np.zeros(len(target_points), dtype=np.uint16)
    output_labels[matched] = source_labels[indices[matched]]
    output_colors = np.full((len(target_points), 3), 200, dtype=np.uint8)
    for instance_id in np.unique(output_labels):
        if int(instance_id) != 0:
            output_colors[output_labels == instance_id] = _instance_color(int(instance_id))

    vertices = np.empty(
        len(target_points),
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
    vertices["x"], vertices["y"], vertices["z"] = target_points.T
    vertices["red"], vertices["green"], vertices["blue"] = output_colors.T
    vertices["label"] = output_labels
    elements = [PlyElement.describe(vertices, "vertex")]
    if "face" in target:
        target_faces = target["face"]["vertex_indices"]
        faces = np.empty(len(target_faces), dtype=[("vertex_indices", "O")])
        faces["vertex_indices"] = [
            np.asarray(face, dtype=np.int32) for face in target_faces
        ]
        elements.append(PlyElement.describe(faces, "face"))
    output = PlyData(elements, text=False)
    output.comments.append(
        "full-GMMap labels projected by 1-NN with {:.3f} m threshold".format(
            distance_threshold_m
        )
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.write(str(output_path))
    return {
        "source_points": int(len(source_points)),
        "target_vertices": int(len(target_points)),
        "matched_vertices": int(np.count_nonzero(matched)),
        "matched_fraction": float(np.mean(matched)) if len(matched) else 0.0,
        "distance_threshold_m": float(distance_threshold_m),
    }
