"""Convert pinned OVO-SLAM Replica predictions to the OVI evaluation surface.

OVO writes reduced Replica semantic IDs in ``[0, 50]`` and one RLE mask per
object.  OVI-MAP evaluates the same ordered Replica mesh with background ID 0
and Replica semantic IDs in ``[1, 51]``.  This module performs only that
deterministic representation conversion; it does not alter OVO predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from plyfile import PlyData, PlyElement


@dataclass(frozen=True)
class OVOInstancePrediction:
    mask_path: Path
    reduced_semantic_id: int
    confidence: float


def decode_rle(payload: dict) -> np.ndarray:
    """Decode the one-indexed RLE format used by the pinned OVO repository."""
    length = int(payload["length"])
    counts = str(payload["counts"]).split()
    if len(counts) % 2:
        raise ValueError("OVO RLE counts must contain start/length pairs")
    mask = np.zeros(length, dtype=bool)
    for start, run_length in zip(counts[0::2], counts[1::2]):
        begin = int(start) - 1
        end = begin + int(run_length)
        if begin < 0 or end > length or end < begin:
            raise ValueError("OVO RLE run is outside the declared mask length")
        mask[begin:end] = True
    return mask


def read_instance_list(path: Path) -> list[OVOInstancePrediction]:
    predictions: list[OVOInstancePrediction] = []
    root = path.parent
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"invalid OVO instance line {line_number}: {raw_line!r}")
        mask_path, semantic_id, confidence = fields
        predictions.append(
            OVOInstancePrediction(
                mask_path=(root / mask_path).resolve(),
                reduced_semantic_id=int(semantic_id),
                confidence=float(confidence),
            )
        )
    return predictions


def reduced_to_ovi_semantic(labels: np.ndarray) -> np.ndarray:
    """Map OVO Replica reduced classes to OVI's background-prefixed IDs."""
    labels = np.asarray(labels, dtype=np.int64)
    output = np.zeros(labels.shape, dtype=np.uint16)
    valid = (labels >= 0) & (labels <= 50)
    output[valid] = (labels[valid] + 1).astype(np.uint16)
    return output


def decode_instances(
    predictions: Iterable[OVOInstancePrediction], vertex_count: int
) -> tuple[np.ndarray, dict]:
    """Decode masks, resolving unexpected overlap by confidence then file order."""
    instance_labels = np.zeros(vertex_count, dtype=np.uint16)
    winning_confidence = np.full(vertex_count, -np.inf, dtype=np.float64)
    overlap_vertices = np.zeros(vertex_count, dtype=bool)
    covered = np.zeros(vertex_count, dtype=bool)
    prediction_count = 0
    for prediction_count, prediction in enumerate(predictions, start=1):
        payload = json.loads(prediction.mask_path.read_text())
        mask = decode_rle(payload)
        if len(mask) != vertex_count:
            raise ValueError(
                f"OVO mask {prediction.mask_path} has {len(mask)} vertices; "
                f"expected {vertex_count}"
            )
        overlap_vertices |= covered & mask
        covered |= mask
        replace = mask & (prediction.confidence > winning_confidence)
        instance_labels[replace] = prediction_count
        winning_confidence[replace] = prediction.confidence
    return instance_labels, {
        "instances": int(prediction_count),
        "labeled_vertices": int(np.count_nonzero(instance_labels)),
        "labeled_fraction": float(np.mean(instance_labels != 0)),
        "overlap_vertices": int(np.count_nonzero(overlap_vertices)),
    }


def _colors_for_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.uint32)
    value = labels * np.uint32(2654435761)
    return np.stack(
        [(value >> 16) & 255, (value >> 8) & 255, value & 255], axis=-1
    ).astype(np.uint8)


def write_labeled_mesh(template: PlyData, labels: np.ndarray, path: Path) -> None:
    vertices_in = template["vertex"]
    labels = np.asarray(labels, dtype=np.uint16)
    if len(labels) != len(vertices_in):
        raise ValueError("label count differs from template vertex count")
    colors = _colors_for_labels(labels)
    vertices = np.empty(
        len(vertices_in),
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ("label", "u2"),
        ],
    )
    for coordinate in ("x", "y", "z"):
        vertices[coordinate] = vertices_in[coordinate]
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    vertices["label"] = labels
    # Released OVI metrics consume only the ordered vertex labels.  Omitting the
    # million-face Replica topology makes each baseline artifact much smaller
    # while preserving the exact evaluation surface and vertex sequence.
    output = PlyData([PlyElement.describe(vertices, "vertex")], text=False)
    output.comments.append("OVO prediction converted without geometric reprojection")
    path.parent.mkdir(parents=True, exist_ok=True)
    output.write(str(path))


def convert_predictions(
    mesh_path: Path,
    semantic_path: Path,
    instance_list_path: Path,
    instance_output_path: Path,
    semantic_output_path: Path,
) -> dict:
    template = PlyData.read(str(mesh_path))
    vertex_count = len(template["vertex"])
    reduced_semantic = np.loadtxt(semantic_path, dtype=np.int64, ndmin=1)
    if len(reduced_semantic) != vertex_count:
        raise ValueError(
            f"OVO semantic output has {len(reduced_semantic)} vertices; "
            f"expected {vertex_count}"
        )
    semantic_labels = reduced_to_ovi_semantic(reduced_semantic)
    predictions = read_instance_list(instance_list_path)
    instance_labels, diagnostics = decode_instances(predictions, vertex_count)
    write_labeled_mesh(template, instance_labels, instance_output_path)
    write_labeled_mesh(template, semantic_labels, semantic_output_path)
    diagnostics.update(
        {
            "vertices": int(vertex_count),
            "semantic_unlabeled_vertices": int(np.count_nonzero(semantic_labels == 0)),
            "semantic_classes_predicted": int(np.unique(semantic_labels[semantic_labels > 0]).size),
            "semantic_id_mapping": "OVO reduced 0..50 -> OVI Replica 1..51; invalid -> 0",
        }
    )
    return diagnostics
