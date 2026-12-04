"""SemanticKITTI semantic and panoptic protocol helpers.

Two policies are intentionally separate:

``official`` uses the 19-class learning map and all LiDAR returns, matching the
public SemanticKITTI scripts. ``findanything_reconstructed`` follows the paper
description (front camera, 10 m, raw class names containing neither ``moving``
nor ``other``). The latter is marked reconstructed because the authors did not
release their SemanticKITTI adapter or sequence manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from gmmapro.outdoor.semantic_kitti import (
    SEMANTICKITTI_MOVING_RAW_IDS,
    SEMANTICKITTI_OTHER_RAW_IDS,
    pack_panoptic_labels,
    unpack_panoptic_labels,
)


OFFICIAL_LEARNING_MAP = {
    0: 0, 1: 0, 10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4,
    20: 5, 30: 6, 31: 7, 32: 8, 40: 9, 44: 10, 48: 11,
    49: 12, 50: 13, 51: 14, 52: 0, 60: 9, 70: 15, 71: 16,
    72: 17, 80: 18, 81: 19, 99: 0, 252: 1, 253: 7, 254: 6,
    255: 8, 256: 5, 257: 5, 258: 4, 259: 5,
}
OFFICIAL_LEARNING_INV = {
    0: 0, 1: 10, 2: 11, 3: 15, 4: 18, 5: 20, 6: 30, 7: 31,
    8: 32, 9: 40, 10: 44, 11: 48, 12: 49, 13: 50, 14: 51,
    15: 70, 16: 71, 17: 72, 18: 80, 19: 81,
}
OFFICIAL_CLASS_NAMES = (
    "unlabeled", "car", "bicycle", "motorcycle", "truck", "other-vehicle",
    "person", "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
    "pole", "traffic-sign",
)
RAW_CLASS_NAMES = {
    0: "unlabeled", 1: "outlier", 10: "car", 11: "bicycle", 13: "bus",
    15: "motorcycle", 16: "on-rails", 18: "truck", 20: "other-vehicle",
    30: "person", 31: "bicyclist", 32: "motorcyclist", 40: "road",
    44: "parking", 48: "sidewalk", 49: "other-ground", 50: "building",
    51: "fence", 52: "other-structure", 60: "lane-marking",
    70: "vegetation", 71: "trunk", 72: "terrain", 80: "pole",
    81: "traffic-sign", 99: "other-object", 252: "moving-car",
    253: "moving-bicyclist", 254: "moving-person", 255: "moving-motorcyclist",
    256: "moving-on-rails", 257: "moving-bus", 258: "moving-truck",
    259: "moving-other-vehicle",
}
FINDANYTHING_RAW_CLASSES = tuple(
    class_id for class_id, name in RAW_CLASS_NAMES.items()
    if class_id not in (0, 1) and "moving" not in name and "other" not in name
)


@dataclass(frozen=True)
class SemanticKittiProtocol:
    name: str = "official"
    max_depth_m: Optional[float] = None
    front_camera_only: bool = False
    max_knn_distance_m: float = 0.5

    def __post_init__(self) -> None:
        if self.name not in ("official", "findanything_reconstructed"):
            raise ValueError("unknown SemanticKITTI protocol")
        if self.max_depth_m is not None and self.max_depth_m <= 0.0:
            raise ValueError("max_depth_m must be positive")
        if self.max_knn_distance_m <= 0.0:
            raise ValueError("max_knn_distance_m must be positive")


def remap_official(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.int64)
    lut = np.zeros(max(OFFICIAL_LEARNING_MAP) + 1, dtype=np.uint8)
    for key, value in OFFICIAL_LEARNING_MAP.items():
        lut[key] = value
    result = np.zeros(raw.shape, dtype=np.uint8)
    valid = (raw >= 0) & (raw < len(lut))
    result[valid] = lut[raw[valid]]
    return result


def protocol_point_mask(
    raw_ground_truth: np.ndarray,
    camera_points: Optional[np.ndarray],
    intrinsics: Optional[np.ndarray],
    image_size: Optional[Tuple[int, int]],
    protocol: SemanticKittiProtocol,
) -> np.ndarray:
    raw = np.asarray(raw_ground_truth, dtype=np.int64).reshape(-1)
    if protocol.name == "official":
        return remap_official(raw) > 0
    mask = np.isin(raw, np.asarray(FINDANYTHING_RAW_CLASSES, dtype=np.int64))
    if camera_points is None or intrinsics is None or image_size is None:
        raise ValueError("FindAnything-reconstructed policy needs camera geometry")
    points = np.asarray(camera_points, dtype=np.float64).reshape(-1, 3)
    if len(points) != len(raw):
        raise ValueError("camera points and labels must align")
    z = points[:, 2]
    mask &= z > 0.0
    maximum = 10.0 if protocol.max_depth_m is None else protocol.max_depth_m
    mask &= z <= maximum
    height, width = image_size
    safe_z = np.maximum(z, 1.0e-12)
    u = intrinsics[0, 0] * points[:, 0] / safe_z + intrinsics[0, 2]
    v = intrinsics[1, 1] * points[:, 1] / safe_z + intrinsics[1, 2]
    mask &= (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    return mask


def align_surface_to_scan(
    surface_xyz: np.ndarray,
    surface_semantic: np.ndarray,
    surface_instance: np.ndarray,
    scan_world_xyz: np.ndarray,
    *,
    max_distance_m: float,
    instance_id_map: Optional[Mapping[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    surface_xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    semantic = np.asarray(surface_semantic, np.uint16).reshape(-1)
    instance = np.asarray(surface_instance, np.uint32).reshape(-1)
    query = np.asarray(scan_world_xyz, np.float32).reshape(-1, 3)
    if len(surface_xyz) != len(semantic) or len(surface_xyz) != len(instance):
        raise ValueError("surface prediction arrays must align")
    out_semantic = np.zeros(len(query), np.uint16)
    out_instance = np.zeros(len(query), np.uint16)
    distances = np.full(len(query), np.inf, np.float32)
    if len(surface_xyz) and len(query):
        distances, indices = cKDTree(surface_xyz).query(query, k=1)
        valid = distances <= max_distance_m
        out_semantic[valid] = semantic[indices[valid]]
        # IDs are deterministically compacted into the official 16-bit field.
        raw_ids = instance[indices[valid]]
        unique = sorted(int(value) for value in np.unique(instance) if value > 0)
        compact = (
            {int(key): int(value) for key, value in instance_id_map.items()}
            if instance_id_map is not None
            else {value: offset for offset, value in enumerate(unique, start=1)}
        )
        if compact and max(compact.values()) > 0xFFFF:
            raise ValueError("too many global instances for SemanticKITTI encoding")
        if compact:
            compact_keys = np.asarray(sorted(compact), np.uint32)
            compact_values = np.asarray(
                [compact[int(key)] for key in compact_keys], np.uint16
            )
            positions = np.searchsorted(compact_keys, raw_ids)
            matched = positions < len(compact_keys)
            matched &= raw_ids > 0
            clipped = np.minimum(positions, len(compact_keys) - 1)
            matched &= compact_keys[clipped] == raw_ids
            out_instance_indices = np.flatnonzero(valid)[matched]
            out_instance[out_instance_indices] = compact_values[clipped[matched]]
    return out_semantic, out_instance, np.asarray(distances, np.float32)


class SurfaceScanProjector:
    """Reuse one surface index for every scan in a sequence."""

    def __init__(
        self,
        surface_xyz: np.ndarray,
        surface_semantic: np.ndarray,
        surface_instance: np.ndarray,
    ) -> None:
        self.xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
        self.semantic = np.asarray(surface_semantic, np.uint16).reshape(-1)
        self.instance = np.asarray(surface_instance, np.uint32).reshape(-1)
        if len(self.xyz) != len(self.semantic) or len(self.xyz) != len(self.instance):
            raise ValueError("surface prediction arrays must align")
        self.tree = cKDTree(self.xyz) if len(self.xyz) else None
        unique = sorted(int(value) for value in np.unique(self.instance) if value > 0)
        if len(unique) > 0xFFFF:
            raise ValueError("too many global instances for SemanticKITTI encoding")
        self.instance_id_map = {
            value: offset for offset, value in enumerate(unique, start=1)
        }
        self._instance_keys = np.asarray(unique, np.uint32)

    def project(
        self, scan_world_xyz: np.ndarray, *, max_distance_m: float,
        return_full_precision_distance: bool = False,
        query_workers: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = np.asarray(scan_world_xyz, np.float32).reshape(-1, 3)
        semantic = np.zeros(len(query), np.uint16)
        instance = np.zeros(len(query), np.uint16)
        distance = np.full(len(query), np.inf, np.float32)
        if self.tree is None or not len(query):
            return semantic, instance, distance
        if query_workers < 1:
            raise ValueError('positive number of query workers required')
        distance, indices = self.tree.query(query, k=1, workers=query_workers)
        valid = distance <= max_distance_m
        semantic[valid] = self.semantic[indices[valid]]
        raw_instance = self.instance[indices[valid]]
        if len(self._instance_keys):
            positions = np.searchsorted(self._instance_keys, raw_instance)
            matched = positions < len(self._instance_keys)
            matched &= raw_instance > 0
            clipped = np.minimum(positions, len(self._instance_keys) - 1)
            matched &= self._instance_keys[clipped] == raw_instance
            valid_rows = np.flatnonzero(valid)[matched]
            instance[valid_rows] = (clipped[matched] + 1).astype(np.uint16)
        # Cached radius sensitivity must compare the original KD-tree distance,
        # not its rounded float32 serialization (which can cross a threshold).
        return semantic, instance, np.asarray(distance, np.float64 if return_full_precision_distance else np.float32)


def write_scan_prediction(
    path: Path, semantic: np.ndarray, instance: np.ndarray
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pack_panoptic_labels(semantic, instance).astype(np.uint32).tofile(path)


def _confusion(prediction: np.ndarray, target: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    class_ids = tuple(int(value) for value in classes)
    pred = np.asarray(prediction, np.int64).reshape(-1)
    gt = np.asarray(target, np.int64).reshape(-1)
    if len(pred) != len(gt):
        raise ValueError("prediction and target must align")
    # The final row/column are an explicit invalid/unlabelled prediction bin.
    # Without it, a prediction outside the evaluated vocabulary silently
    # disappears instead of contributing a false negative to the GT class.
    count = len(class_ids)
    pred_index = np.full(len(pred), count, np.int64)
    gt_index = np.full(len(gt), count, np.int64)
    # The vocabulary is tiny (19 classes), while a scan may contain hundreds
    # of thousands of points.  K vector comparisons are substantially faster
    # than the former Python loop over every evaluated point and preserve the
    # exact invalid-bin semantics for unknown predictions.
    for offset, class_id in enumerate(class_ids):
        pred_index[pred == class_id] = offset
        gt_index[gt == class_id] = offset
    valid = gt_index < count
    flat = pred_index[valid] * (count + 1) + gt_index[valid]
    return np.bincount(
        flat, minlength=(count + 1) * (count + 1)
    ).reshape(count + 1, count + 1)


def semantic_metrics_from_confusion(
    confusion: np.ndarray, *, class_count: Optional[int] = None
) -> Dict[str, object]:
    confusion = np.asarray(confusion, np.float64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion must be square")
    count = confusion.shape[0] if class_count is None else int(class_count)
    if count <= 0 or count > confusion.shape[0]:
        raise ValueError("invalid class_count")
    true_positive = np.diag(confusion)[:count]
    prediction_count = confusion[:count, :].sum(axis=1)
    target_count = confusion[:, :count].sum(axis=0)
    union = prediction_count + target_count - true_positive
    iou = np.divide(true_positive, union, out=np.zeros_like(union), where=union > 0)
    recall = np.divide(
        true_positive, target_count, out=np.zeros_like(target_count), where=target_count > 0
    )
    present = target_count > 0
    frequency = target_count / max(float(target_count.sum()), 1.0)
    return {
        "miou": float(iou[present].mean()) if np.any(present) else 0.0,
        "mean_accuracy": float(recall[present].mean()) if np.any(present) else 0.0,
        "frequency_weighted_iou": float(np.sum(frequency * iou)),
        "accuracy": float(true_positive.sum() / max(float(target_count.sum()), 1.0)),
        "class_iou": iou.tolist(),
        "class_recall": recall.tolist(),
        "target_points": target_count.astype(np.int64).tolist(),
        "confusion": confusion.astype(np.int64).tolist(),
    }


def evaluate_semantic_arrays(
    prediction_raw: np.ndarray,
    target_raw: np.ndarray,
    mask: np.ndarray,
    protocol: SemanticKittiProtocol,
) -> Dict[str, object]:
    prediction_raw = np.asarray(prediction_raw, np.int64).reshape(-1)
    target_raw = np.asarray(target_raw, np.int64).reshape(-1)
    mask = np.asarray(mask, bool).reshape(-1)
    if not (len(prediction_raw) == len(target_raw) == len(mask)):
        raise ValueError("prediction, target, and mask must align")
    if protocol.name == "official":
        classes = tuple(range(1, 20))
        prediction = remap_official(prediction_raw)
        target = remap_official(target_raw)
        class_names = OFFICIAL_CLASS_NAMES[1:]
    else:
        classes = FINDANYTHING_RAW_CLASSES
        prediction, target = prediction_raw, target_raw
        class_names = tuple(RAW_CLASS_NAMES[value] for value in classes)
    confusion = _confusion(prediction[mask], target[mask], classes)
    result = semantic_metrics_from_confusion(confusion, class_count=len(classes))
    result.update(
        {
            "protocol": protocol.name,
            "class_ids": list(classes),
            "class_names": list(class_names),
            "evaluated_points": int(np.count_nonzero(mask)),
        }
    )
    return result


def evaluate_instance_arrays(
    prediction_semantic_raw: np.ndarray,
    prediction_instance: np.ndarray,
    target_semantic_raw: np.ndarray,
    target_instance: np.ndarray,
    mask: np.ndarray,
    protocol: SemanticKittiProtocol,
    *,
    thing_raw_ids: Sequence[int],
    minimum_region_vertices: int = 50,
    gate_prediction_by_semantic: bool = True,
) -> Dict[str, object]:
    """Evaluate category-agnostic instances on an explicit protocol support.

    The public SemanticKITTI condition uses the official learning map, including
    moving variants of thing classes. The reconstructed FindAnything condition
    retains raw static IDs and its front-camera/range mask. Keeping the supports
    separate avoids reporting a front-only map as a full-360-degree result.
    """
    from gmmapro.evaluation.instance_partition import (
        instance_iou_matrix,
        instance_partition_diagnostics,
    )
    from scipy.optimize import linear_sum_assignment

    pred_semantic = np.asarray(prediction_semantic_raw, np.int64).reshape(-1)
    pred_instance = np.asarray(prediction_instance, np.uint32).reshape(-1)
    gt_semantic = np.asarray(target_semantic_raw, np.int64).reshape(-1)
    gt_instance = np.asarray(target_instance, np.uint32).reshape(-1)
    support = np.asarray(mask, bool).reshape(-1)
    if not (
        len(pred_semantic)
        == len(pred_instance)
        == len(gt_semantic)
        == len(gt_instance)
        == len(support)
    ):
        raise ValueError("semantic, instance, and protocol mask arrays must align")

    raw_things = tuple(int(value) for value in thing_raw_ids)
    if protocol.name == "official":
        pred_classes = remap_official(pred_semantic)
        gt_classes = remap_official(gt_semantic)
        thing_classes = tuple(sorted({OFFICIAL_LEARNING_MAP[value] for value in raw_things}))
    else:
        pred_classes = pred_semantic
        gt_classes = gt_semantic
        thing_classes = tuple(value for value in raw_things if value in FINDANYTHING_RAW_CLASSES)

    gt_partition = np.where(
        support & np.isin(gt_classes, thing_classes), gt_instance, 0
    ).astype(np.uint32)
    predicted_support = support.copy()
    if gate_prediction_by_semantic:
        predicted_support &= np.isin(pred_classes, thing_classes)
    predicted_partition = np.where(
        predicted_support, pred_instance, 0
    ).astype(np.uint32)
    result = instance_partition_diagnostics(
        gt_partition, predicted_partition,
        minimum_region_vertices=minimum_region_vertices,
    )
    gt_ids, _, iou = instance_iou_matrix(
        gt_partition, predicted_partition,
        minimum_region_vertices=minimum_region_vertices,
    )
    matched_sum = 0.0
    if iou.size:
        rows, columns = linear_sum_assignment(-iou)
        matched_sum = float(iou[rows, columns].sum())
    result["matched_instance_miou"] = matched_sum / max(len(gt_ids), 1)
    result["protocol"] = protocol.name
    result["prediction_semantic_gate"] = bool(gate_prediction_by_semantic)
    result["evaluated_points"] = int(np.count_nonzero(support))
    result["thing_points"] = int(np.count_nonzero(gt_partition))
    return result


def evaluate_prediction_file(
    prediction_path: Path,
    target_path: Path,
    mask: np.ndarray,
    protocol: SemanticKittiProtocol,
) -> Dict[str, object]:
    prediction_semantic, _ = unpack_panoptic_labels(
        np.fromfile(prediction_path, dtype=np.uint32)
    )
    target_semantic, _ = unpack_panoptic_labels(np.fromfile(target_path, dtype=np.uint32))
    return evaluate_semantic_arrays(prediction_semantic, target_semantic, mask, protocol)
