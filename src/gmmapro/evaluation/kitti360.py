"""KITTI-360 3D semantic/instance evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


WINDOW_RE = re.compile(r"(?P<start>\d{10})_(?P<end>\d{10})\.ply$")
KITTI360_INSTANCE_LABEL_IDS = (11, 26)


def adapter_manifest_sequence(manifest: Mapping[str, object]) -> int:
    """Return the KITTI-360 drive encoded by an OVI adapter manifest.

    Held-out drives do not share the sequence-0000 official window names.  Keep
    this parsing in the protocol module so every adapter uses the recorded
    source drive instead of silently falling back to sequence 0.
    """
    source = manifest.get("source")
    if not isinstance(source, Mapping) or "sequence" not in source:
        raise ValueError("OVI adapter manifest is missing source.sequence")
    value = source["sequence"]
    if isinstance(value, bool):
        raise ValueError("OVI adapter source.sequence must be a non-negative integer")
    try:
        sequence = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "OVI adapter source.sequence must be a non-negative integer"
        ) from error
    if sequence < 0 or str(value).strip() not in {str(sequence), f"{sequence:04d}"}:
        raise ValueError("OVI adapter source.sequence must be a non-negative integer")
    return sequence


def _row_majority(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    default: int = 0,
    positive_only: bool = False,
    chunk_size: int = 500_000,
) -> np.ndarray:
    """Return a deterministic row-wise majority without a Python row loop.

    KITTI-360 windows contain several million points.  The previous evaluator
    iterated over every GT point in Python after the cKDTree query, making a
    protocol-only projection take minutes.  ``k`` is small (five officially),
    so comparing each candidate column against the other columns is both
    bounded and substantially faster.  Ties retain the smallest label/ID,
    exactly matching the original implementation.
    """
    values = np.asarray(values)
    valid = np.asarray(valid, dtype=bool)
    if values.ndim != 2 or valid.shape != values.shape:
        raise ValueError("values and valid must have equal NxK shapes")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    output = np.full(values.shape[0], default, dtype=values.dtype)
    for start in range(0, values.shape[0], chunk_size):
        stop = min(start + chunk_size, values.shape[0])
        chunk_values = values[start:stop]
        chunk_valid = valid[start:stop]
        if positive_only:
            chunk_valid = chunk_valid & (chunk_values > 0)
        best_count = np.zeros(stop - start, dtype=np.int16)
        best_value = np.full(stop - start, default, dtype=values.dtype)
        for column in range(chunk_values.shape[1]):
            candidate = chunk_values[:, column]
            candidate_valid = chunk_valid[:, column]
            count = np.sum(
                chunk_valid & (chunk_values == candidate[:, None]),
                axis=1,
                dtype=np.int16,
            )
            better = candidate_valid & (
                (count > best_count)
                | ((count == best_count) & (candidate < best_value))
                | ((count == best_count) & (best_count == 0))
            )
            best_count[better] = count[better]
            best_value[better] = candidate[better]
        output[start:stop] = best_value
    return output


@dataclass(frozen=True)
class Kitti360Window:
    sequence: int
    split: str
    kind: str
    start_frame: int
    end_frame: int
    path: Path

    @property
    def prediction_stem(self) -> str:
        return f"{self.sequence:04d}_{self.start_frame:010d}_{self.end_frame:010d}"

    @property
    def relative_path(self) -> str:
        parts = self.path.parts
        try:
            index = parts.index("data_3d_semantics")
        except ValueError:
            return str(self.path)
        return str(Path(*parts[index:]))


def discover_windows(
    root: Path, sequence: int = 0, split: str = "train"
) -> Tuple[Kitti360Window, ...]:
    root = Path(root)
    sequence_name = f"2013_05_28_drive_{sequence:04d}_sync"
    base = root / "data_3d_semantics" / split / sequence_name
    windows: List[Kitti360Window] = []
    for kind in ("static", "dynamic"):
        directory = base / kind
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.ply")):
            match = WINDOW_RE.match(path.name)
            if match is None:
                continue
            windows.append(
                Kitti360Window(
                    sequence=sequence,
                    split=split,
                    kind=kind,
                    start_frame=int(match.group("start")),
                    end_frame=int(match.group("end")),
                    path=path,
                )
            )
    return tuple(
        sorted(windows, key=lambda item: (item.start_frame, item.end_frame, item.kind))
    )


def read_window_points(path: Path) -> Dict[str, np.ndarray]:
    try:
        from kitti360scripts.helpers.ply import read_ply
    except Exception as error:
        raise RuntimeError(
            "kitti360scripts must be importable; prepend /data/external/kitti360Scripts to PYTHONPATH"
        ) from error
    data = read_ply(str(path))
    required = ("x", "y", "z", "semantic", "instance", "confidence")
    missing = [name for name in required if name not in data.dtype.names]
    if missing:
        raise ValueError(f"{path} is missing PLY fields: {missing}")
    xyz = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float32)
    return {
        "xyz": xyz,
        "semantic": data["semantic"].astype(np.uint8),
        "instance": data["instance"].astype(np.int32),
        "confidence": data["confidence"].astype(np.float32),
    }


def align_surface_to_window(
    prediction_xyz: np.ndarray,
    prediction_labels: np.ndarray,
    gt_xyz: np.ndarray,
    *,
    k: int = 5,
    max_distance_m: float = 2.0,
    default_label: int = 0,
) -> np.ndarray:
    prediction_xyz = np.asarray(prediction_xyz, dtype=np.float32)
    prediction_labels = np.asarray(prediction_labels, dtype=np.uint8).reshape(-1)
    gt_xyz = np.asarray(gt_xyz, dtype=np.float32)
    if prediction_xyz.ndim != 2 or prediction_xyz.shape[1] != 3:
        raise ValueError("prediction_xyz must have shape Nx3")
    if gt_xyz.ndim != 2 or gt_xyz.shape[1] != 3:
        raise ValueError("gt_xyz must have shape Nx3")
    if len(prediction_xyz) != len(prediction_labels):
        raise ValueError("prediction_xyz and prediction_labels length mismatch")
    if len(gt_xyz) == 0:
        return np.zeros(0, dtype=np.uint8)
    if len(prediction_xyz) == 0:
        return np.full(len(gt_xyz), default_label, dtype=np.uint8)
    neighbors = min(k, len(prediction_xyz))
    distances, indices = cKDTree(prediction_xyz).query(gt_xyz, k=neighbors)
    if neighbors == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    valid = distances <= max_distance_m
    labels = prediction_labels[indices]
    return _row_majority(labels, valid, default=default_label).astype(
        np.uint8, copy=False
    )


def write_semantic_predictions(
    windows: Sequence[Kitti360Window],
    surface_xyz: np.ndarray,
    surface_labels: np.ndarray,
    output_dir: Path,
    *,
    k: int = 5,
    max_distance_m: float = 2.0,
) -> Dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for window in windows:
        gt = read_window_points(window.path)
        labels = align_surface_to_window(
            surface_xyz,
            surface_labels,
            gt["xyz"],
            k=k,
            max_distance_m=max_distance_m,
        )
        path = output_dir / f"{window.prediction_stem}.npy"
        np.save(path, labels.astype(np.uint8))
        records.append(
            {
                "window": window.relative_path,
                "prediction": str(path),
                "points": int(len(labels)),
                "unlabeled": int(np.count_nonzero(labels == 0)),
            }
        )
    return {"windows": len(records), "records": records}


def align_surface_instances_to_window(
    prediction_xyz: np.ndarray,
    prediction_instance_ids: np.ndarray,
    prediction_semantic_labels: np.ndarray,
    gt_xyz: np.ndarray,
    *,
    k: int = 5,
    max_distance_m: float = 2.0,
    instance_confidences: Optional[Mapping[int, float]] = None,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    prediction_xyz = np.asarray(prediction_xyz, dtype=np.float32)
    prediction_instance_ids = np.asarray(
        prediction_instance_ids, dtype=np.int64
    ).reshape(-1)
    prediction_semantic_labels = np.asarray(
        prediction_semantic_labels, dtype=np.uint8
    ).reshape(-1)
    gt_xyz = np.asarray(gt_xyz, dtype=np.float32)
    if prediction_xyz.ndim != 2 or prediction_xyz.shape[1] != 3:
        raise ValueError("prediction_xyz must have shape Nx3")
    if len(prediction_xyz) != len(prediction_instance_ids) or len(
        prediction_xyz
    ) != len(prediction_semantic_labels):
        raise ValueError("prediction surface arrays must have equal length")
    if gt_xyz.ndim != 2 or gt_xyz.shape[1] != 3:
        raise ValueError("gt_xyz must have shape Nx3")
    raw_ids = np.zeros(len(gt_xyz), dtype=np.int64)
    raw_labels = np.zeros(len(gt_xyz), dtype=np.uint8)
    if len(gt_xyz) and len(prediction_xyz):
        neighbors = min(k, len(prediction_xyz))
        distances, indices = cKDTree(prediction_xyz).query(gt_xyz, k=neighbors)
        if neighbors == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        valid = distances <= max_distance_m
        neighbor_ids = prediction_instance_ids[indices]
        raw_ids = _row_majority(
            neighbor_ids, valid, default=0, positive_only=True
        ).astype(np.int64, copy=False)
        neighbor_labels = prediction_semantic_labels[indices]
        winning_support = (
            valid & (neighbor_ids == raw_ids[:, None]) & (raw_ids[:, None] > 0)
        )
        raw_labels = _row_majority(neighbor_labels, winning_support, default=0).astype(
            np.uint8, copy=False
        )
    mask_ids = np.zeros(len(gt_xyz), dtype=np.uint16)
    records: List[Dict[str, object]] = []
    for raw_id in sorted(int(value) for value in np.unique(raw_ids) if value > 0):
        mask = raw_ids == raw_id
        labels = raw_labels[mask]
        labels = labels[labels > 0]
        if labels.size == 0:
            continue
        # The official format indexes text records by contiguous 1-based mask
        # ID. A track may have valid geometry but no language observation yet.
        # Skipping it must not leave holes in IDs assigned to retained tracks.
        output_id = len(records) + 1
        values, counts = np.unique(labels, return_counts=True)
        order = np.lexsort((values, -counts))
        label_id = int(values[order[0]])
        mask_ids[mask] = output_id
        records.append(
            {
                "raw_instance_id": raw_id,
                "mask_id": output_id,
                "label_id": label_id,
                "confidence": float((instance_confidences or {}).get(raw_id, 1.0)),
                "points": int(np.count_nonzero(mask)),
            }
        )
    return mask_ids, records


def cluster_surface_instances(
    surface_xyz: np.ndarray,
    surface_semantic_labels: np.ndarray,
    *,
    instance_label_ids: Sequence[int] = KITTI360_INSTANCE_LABEL_IDS,
    radius_m: float = 2.0,
    min_points: int = 20,
    radius_by_label: Optional[Mapping[int, float]] = None,
) -> np.ndarray:
    """Deterministically decode semantic surface points into coarse instances.

    KITTI-360's public 3D instance evaluator currently scores building and car.
    This helper provides a geometry-only connected-component control shared by
    GMMap and voxel surfaces; it does not use GT instances, language features,
    or evaluator feedback.
    """
    xyz = np.asarray(surface_xyz, dtype=np.float32).reshape(-1, 3)
    labels = np.asarray(surface_semantic_labels, dtype=np.int64).reshape(-1)
    if len(xyz) != len(labels):
        raise ValueError("surface xyz and semantic labels must align")
    class_radii = {
        int(label): float(radius) for label, radius in (radius_by_label or {}).items()
    }
    if (
        radius_m <= 0.0
        or min_points <= 0
        or any(radius <= 0.0 for radius in class_radii.values())
    ):
        raise ValueError("invalid instance clustering configuration")
    instance_ids = np.zeros(len(xyz), dtype=np.int64)
    next_instance_id = 1
    for class_id in sorted(int(value) for value in instance_label_ids):
        class_radius_m = class_radii.get(class_id, radius_m)
        indices = np.flatnonzero(labels == class_id)
        if indices.size == 0:
            continue
        points = xyz[indices]
        tree = cKDTree(points)
        visited = np.zeros(indices.size, dtype=bool)
        for local_seed in range(indices.size):
            if visited[local_seed]:
                continue
            queue = [local_seed]
            visited[local_seed] = True
            component = []
            while queue:
                current = queue.pop()
                component.append(current)
                neighbors = tree.query_ball_point(points[current], r=class_radius_m)
                for neighbor in sorted(int(item) for item in neighbors):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            if len(component) < min_points:
                continue
            raw_id = class_id * 100000 + next_instance_id
            instance_ids[indices[np.asarray(component, dtype=np.int64)]] = raw_id
            next_instance_id += 1
    return instance_ids


def cluster_surface_instances_adaptive(
    surface_xyz: np.ndarray,
    surface_semantic_labels: np.ndarray,
    support_means: np.ndarray,
    support_covariances: np.ndarray,
    support_semantic_labels: np.ndarray,
    *,
    instance_label_ids: Sequence[int] = KITTI360_INSTANCE_LABEL_IDS,
    base_radius_m: float = 0.75,
    covariance_gain: float = 4.0,
    minimum_radius_m: float = 0.75,
    maximum_radius_m: float = 2.0,
    min_points: int = 20,
) -> np.ndarray:
    """Decode instances with mutual covariance-conditioned connectivity.

    Each published surface point inherits a local scale from the nearest
    occupied Gaussian carrying the same query label.  Two points connect only
    when each lies within the other's scale-derived radius.  The mutual gate
    prevents one broad Gaussian from swallowing a compact neighbour, while
    allowing extended planar support to bridge the larger gaps produced by
    sparse automotive LiDAR.  No GT instance, embedding, or per-Gaussian
    language vector is consumed.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    labels = np.asarray(surface_semantic_labels, np.int64).reshape(-1)
    means = np.asarray(support_means, np.float32).reshape(-1, 3)
    covariances = np.asarray(support_covariances, np.float32).reshape(-1, 3, 3)
    support_labels = np.asarray(support_semantic_labels, np.int64).reshape(-1)
    if len(xyz) != len(labels):
        raise ValueError("surface xyz and semantic labels must align")
    if len(means) != len(covariances) or len(means) != len(support_labels):
        raise ValueError("Gaussian support arrays must align")
    if (
        base_radius_m < 0.0
        or covariance_gain < 0.0
        or minimum_radius_m <= 0.0
        or maximum_radius_m < minimum_radius_m
        or min_points <= 0
    ):
        raise ValueError("invalid adaptive instance clustering configuration")

    instance_ids = np.zeros(len(xyz), np.int64)
    next_instance_id = 1
    for class_id in sorted(int(value) for value in instance_label_ids):
        indices = np.flatnonzero(labels == class_id)
        support_indices = np.flatnonzero(support_labels == class_id)
        if indices.size == 0 or support_indices.size == 0:
            continue
        points = xyz[indices]
        class_means = means[support_indices]
        nearest = cKDTree(class_means).query(points, k=1)[1]
        local_covariance = covariances[support_indices[nearest]]
        major_sigma = np.sqrt(
            np.maximum(np.linalg.eigvalsh(local_covariance)[:, -1], 0.0)
        )
        radii = np.clip(
            base_radius_m + covariance_gain * major_sigma,
            minimum_radius_m,
            maximum_radius_m,
        )
        tree = cKDTree(points)
        visited = np.zeros(indices.size, bool)
        for local_seed in range(indices.size):
            if visited[local_seed]:
                continue
            queue = [local_seed]
            visited[local_seed] = True
            component = []
            while queue:
                current = queue.pop()
                component.append(current)
                candidates = tree.query_ball_point(
                    points[current], r=float(radii[current])
                )
                for neighbor in sorted(int(item) for item in candidates):
                    if visited[neighbor]:
                        continue
                    distance = float(np.linalg.norm(points[current] - points[neighbor]))
                    if distance > min(radii[current], radii[neighbor]):
                        continue
                    visited[neighbor] = True
                    queue.append(neighbor)
            if len(component) < min_points:
                continue
            raw_id = class_id * 100000 + next_instance_id
            instance_ids[indices[np.asarray(component, np.int64)]] = raw_id
            next_instance_id += 1
    return instance_ids


def cluster_surface_instances_plane_aware(
    surface_xyz: np.ndarray,
    surface_semantic_labels: np.ndarray,
    support_means: np.ndarray,
    support_covariances: np.ndarray,
    support_semantic_labels: np.ndarray,
    *,
    instance_label_ids: Sequence[int] = KITTI360_INSTANCE_LABEL_IDS,
    base_tangent_radius_m: float = 0.5,
    tangent_sigma_gain: float = 4.0,
    minimum_tangent_radius_m: float = 0.75,
    maximum_tangent_radius_m: float = 2.5,
    normal_sigma_gain: float = 2.0,
    maximum_plane_gap_m: float = 0.35,
    minimum_normal_cosine: float = 0.8,
    isotropic_labels: Sequence[int] = (26,),
    isotropic_radius_by_label: Optional[Mapping[int, float]] = None,
    min_points: int = 20,
) -> np.ndarray:
    """Decode instances with covariance and tangent-plane conditioned edges.

    The old adaptive decoder converted only the largest covariance eigenvalue
    into a Euclidean ball.  That discards the main geometric information in a
    GMMap component: a facade Gaussian is broad *along* its tangent plane and
    narrow across it.  Consequently a large component could bridge two nearby
    surfaces, while a compact endpoint could also break a valid sparse chain.

    This decoder assigns every published point to its nearest occupied
    same-class Gaussian and tests candidate edges in the two local tangent
    frames.  Both tangent supports must accept an edge, normals must agree, and
    the displacement across either plane is bounded by the Gaussian normal
    uncertainty.  Compact/curved thing labels may opt into an isotropic radius;
    this keeps facade assumptions from fragmenting cars.  No GT instance,
    camera-time future observation, or language embedding is consumed.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    labels = np.asarray(surface_semantic_labels, np.int64).reshape(-1)
    means = np.asarray(support_means, np.float32).reshape(-1, 3)
    covariances = np.asarray(support_covariances, np.float32).reshape(-1, 3, 3)
    support_labels = np.asarray(support_semantic_labels, np.int64).reshape(-1)
    if len(xyz) != len(labels):
        raise ValueError("surface xyz and semantic labels must align")
    if len(means) != len(covariances) or len(means) != len(support_labels):
        raise ValueError("Gaussian support arrays must align")
    if (
        base_tangent_radius_m < 0.0
        or tangent_sigma_gain < 0.0
        or minimum_tangent_radius_m <= 0.0
        or maximum_tangent_radius_m < minimum_tangent_radius_m
        or normal_sigma_gain < 0.0
        or maximum_plane_gap_m < 0.0
        or not 0.0 <= minimum_normal_cosine <= 1.0
        or min_points <= 0
    ):
        raise ValueError("invalid plane-aware instance clustering configuration")
    isotropic = {int(value) for value in isotropic_labels}
    isotropic_radii = {
        int(label): float(radius)
        for label, radius in (isotropic_radius_by_label or {}).items()
    }
    if any(radius <= 0.0 for radius in isotropic_radii.values()):
        raise ValueError("isotropic radii must be positive")

    instance_ids = np.zeros(len(xyz), np.int64)
    next_instance_id = 1
    for class_id in sorted(int(value) for value in instance_label_ids):
        indices = np.flatnonzero(labels == class_id)
        support_indices = np.flatnonzero(support_labels == class_id)
        if indices.size == 0 or support_indices.size == 0:
            continue
        points = xyz[indices]
        if class_id in isotropic:
            radius = isotropic_radii.get(class_id, minimum_tangent_radius_m)
            radii = np.full(len(points), radius, np.float64)
            normals = None
            normal_sigmas = None
        else:
            class_means = means[support_indices]
            nearest = cKDTree(class_means).query(points, k=1)[1]
            local_covariance = covariances[support_indices[nearest]].astype(
                np.float64, copy=True
            )
            # Native covariances should be positive semidefinite, but a tiny
            # symmetric projection makes the eigensystem deterministic in the
            # presence of float32 serialization noise.
            local_covariance = 0.5 * (
                local_covariance + np.swapaxes(local_covariance, 1, 2)
            )
            eigenvalues, eigenvectors = np.linalg.eigh(local_covariance)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            normals = eigenvectors[:, :, 0]
            normal_sigmas = np.sqrt(eigenvalues[:, 0])
            major_sigmas = np.sqrt(eigenvalues[:, -1])
            radii = np.clip(
                base_tangent_radius_m + tangent_sigma_gain * major_sigmas,
                minimum_tangent_radius_m,
                maximum_tangent_radius_m,
            )

        tree = cKDTree(points)
        adjacency = [[] for _ in range(len(points))]
        pairs = tree.query_pairs(float(np.max(radii)), output_type="ndarray")
        # query_pairs is lexicographically ordered in current SciPy, but sort
        # explicitly because connected-component IDs are part of a reproducible
        # evaluation artifact.
        if len(pairs):
            pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        for first, second in pairs:
            first = int(first)
            second = int(second)
            delta = points[second].astype(np.float64) - points[first]
            distance = float(np.linalg.norm(delta))
            if distance > min(float(radii[first]), float(radii[second])):
                continue
            if normals is not None:
                normal_first = normals[first]
                normal_second = normals[second]
                if (
                    abs(float(np.dot(normal_first, normal_second)))
                    < minimum_normal_cosine
                ):
                    continue
                first_gap = abs(float(np.dot(delta, normal_first)))
                second_gap = abs(float(np.dot(delta, normal_second)))
                allowed_gap = maximum_plane_gap_m + normal_sigma_gain * float(
                    normal_sigmas[first] + normal_sigmas[second]
                )
                if max(first_gap, second_gap) > allowed_gap:
                    continue
            adjacency[first].append(second)
            adjacency[second].append(first)

        visited = np.zeros(len(points), bool)
        for local_seed in range(len(points)):
            if visited[local_seed]:
                continue
            queue = [local_seed]
            visited[local_seed] = True
            component = []
            while queue:
                current = queue.pop()
                component.append(current)
                for neighbor in adjacency[current]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            if len(component) < min_points:
                continue
            raw_id = class_id * 100000 + next_instance_id
            instance_ids[indices[np.asarray(component, np.int64)]] = raw_id
            next_instance_id += 1
    return instance_ids


def write_instance_predictions(
    windows: Sequence[Kitti360Window],
    surface_xyz: np.ndarray,
    surface_instance_ids: np.ndarray,
    surface_semantic_labels: np.ndarray,
    output_dir: Path,
    *,
    k: int = 5,
    max_distance_m: float = 2.0,
    instance_confidences: Optional[Mapping[int, float]] = None,
) -> Dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for window in windows:
        gt = read_window_points(window.path)
        mask_ids, instances = align_surface_instances_to_window(
            surface_xyz,
            surface_instance_ids,
            surface_semantic_labels,
            gt["xyz"],
            k=k,
            max_distance_m=max_distance_m,
            instance_confidences=instance_confidences,
        )
        npy_path = output_dir / f"{window.prediction_stem}.npy"
        txt_path = output_dir / f"{window.prediction_stem}.txt"
        np.save(npy_path, mask_ids.astype(np.uint16))
        txt_path.write_text(
            "".join(
                f"{item['label_id']} {item['confidence']:.6f}\n" for item in instances
            ),
            encoding="utf-8",
        )
        records.append(
            {
                "window": window.relative_path,
                "prediction_npy": str(npy_path),
                "prediction_txt": str(txt_path),
                "points": int(len(mask_ids)),
                "instances": len(instances),
                "unassigned": int(np.count_nonzero(mask_ids == 0)),
            }
        )
    return {"windows": len(records), "records": records}


def write_ground_truth_list(windows: Iterable[Kitti360Window], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [window.relative_path for window in windows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def merge_projected_instance_predictions(
    primary_mask_ids: np.ndarray,
    primary_labels: Sequence[int],
    secondary_mask_ids: np.ndarray,
    secondary_labels: Sequence[int],
    *,
    secondary_override_labels: Sequence[int],
) -> Tuple[np.ndarray, List[int]]:
    """Merge already projected instance controls without consulting GT.

    Instances from ``primary`` are retained except for query classes delegated
    to ``secondary``.  IDs are compactly and deterministically reindexed in
    source order.  This is intended for disclosed architecture controls (for
    example GMMap structure plus OVI thing tracks), not for hiding a mixed
    backend as an end-to-end method.
    """

    primary = np.asarray(primary_mask_ids, np.int64).reshape(-1)
    secondary = np.asarray(secondary_mask_ids, np.int64).reshape(-1)
    if len(primary) != len(secondary):
        raise ValueError("projected instance arrays must align")
    override = {int(label) for label in secondary_override_labels}
    output = np.zeros(len(primary), np.uint32)
    output_labels: List[int] = []

    def append_source(mask_ids, labels, include):
        for old_id, label in enumerate(labels, start=1):
            label = int(label)
            if not include(label):
                continue
            mask = mask_ids == old_id
            if not np.any(mask):
                continue
            output_labels.append(label)
            output[mask] = len(output_labels)

    append_source(primary, primary_labels, lambda label: label not in override)
    append_source(secondary, secondary_labels, lambda label: label in override)
    return output, output_labels


def propagate_track_cores_to_surface_instances(
    surface_xyz: np.ndarray,
    fallback_instance_ids: np.ndarray,
    track_xyz: np.ndarray,
    track_ids: np.ndarray,
    *,
    support_radius_m: float,
    minimum_component_fraction: float,
    minimum_component_votes: int,
) -> np.ndarray:
    """Expand sparse category-agnostic track cores over fallback support.

    Track observations vote locally, then a fallback component adopts a track
    identity only with a deterministic dominant consensus.  This preserves
    GMMap coverage around a stable core and avoids leaving a duplicate fallback
    fragment.  Track IDs and geometry are inputs; semantic labels are not used.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    fallback = np.asarray(fallback_instance_ids, np.int64).reshape(-1)
    cores = np.asarray(track_xyz, np.float32).reshape(-1, 3)
    core_ids = np.asarray(track_ids, np.int64).reshape(-1)
    if len(xyz) != len(fallback) or len(cores) != len(core_ids):
        raise ValueError("surface/track arrays must align")
    if (
        support_radius_m <= 0.0
        or not 0.0 <= minimum_component_fraction <= 1.0
        or minimum_component_votes <= 0
    ):
        raise ValueError("invalid track-core propagation configuration")
    output = fallback.copy()
    if not len(cores):
        return output
    distance, nearest = cKDTree(cores).query(xyz, k=1)
    supported = distance <= support_radius_m
    local_track = np.where(supported, core_ids[nearest], 0).astype(np.int64)
    # Keep the supporting core index as well as its track ID.  Counting only
    # surface assignments would let one core sample vote hundreds of times on
    # a dense surface and defeat ``minimum_component_votes``.
    local_core = np.where(supported, nearest, -1).astype(np.int64)
    next_offset = int(np.max(fallback, initial=0)) + 1
    for fallback_id in sorted(int(value) for value in np.unique(fallback) if value > 0):
        mask = fallback == fallback_id
        votes = local_track[mask]
        votes = votes[votes > 0]
        if len(votes) < minimum_component_votes:
            continue
        ids, counts = np.unique(votes, return_counts=True)
        order = np.lexsort((ids, -counts))
        winner, count = int(ids[order[0]]), int(counts[order[0]])
        independent_cores = np.unique(local_core[mask][local_track[mask] == winner])
        independent_cores = independent_cores[independent_cores >= 0]
        if len(independent_cores) < minimum_component_votes:
            continue
        if count / max(int(np.count_nonzero(mask)), 1) < minimum_component_fraction:
            continue
        output[mask] = next_offset + winner
    return output


def merge_surface_fragments_with_track_consensus(
    surface_xyz: np.ndarray,
    fallback_instance_ids: np.ndarray,
    track_xyz: np.ndarray,
    track_ids: np.ndarray,
    *,
    support_radius_m: float,
    minimum_component_fraction: float,
    minimum_independent_cores: int,
    eligible_track_ids: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Conservatively merge fallback fragments sharing one stable track.

    Unlike track-core propagation and partitioning, this decoder never splits
    a fallback component and never replaces an isolated component.  A track
    may merge two or more components only when it independently supports each
    component.  It is consequently a safe local-to-global correction layer for
    an already useful geometry decoder: missing or ambiguous track evidence
    leaves the native GMMap result byte-for-byte unchanged.

    Identity cores are category agnostic.  Callers may select a semantic
    surface *after* identities are frozen, but this function itself consumes
    neither semantic labels nor language features.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    fallback = np.asarray(fallback_instance_ids, np.int64).reshape(-1)
    cores = np.asarray(track_xyz, np.float32).reshape(-1, 3)
    core_ids = np.asarray(track_ids, np.int64).reshape(-1)
    if len(xyz) != len(fallback) or len(cores) != len(core_ids):
        raise ValueError("surface/track arrays must align")
    if (
        support_radius_m <= 0.0
        or not 0.0 <= minimum_component_fraction <= 1.0
        or minimum_independent_cores <= 0
    ):
        raise ValueError("invalid track-fragment merge configuration")
    output = fallback.copy()
    if not len(cores):
        return output

    eligible = None
    if eligible_track_ids is not None:
        eligible = {int(value) for value in eligible_track_ids}
        keep = np.asarray([int(value) in eligible for value in core_ids], bool)
        cores, core_ids = cores[keep], core_ids[keep]
        if not len(cores):
            return output

    distance, nearest = cKDTree(cores).query(xyz, k=1)
    supported = distance <= support_radius_m
    local_track = np.where(supported, core_ids[nearest], 0).astype(np.int64)
    local_core = np.where(supported, nearest, -1).astype(np.int64)
    track_components: Dict[int, List[int]] = {}
    for fallback_id in sorted(int(value) for value in np.unique(fallback) if value > 0):
        indices = np.flatnonzero(fallback == fallback_id)
        votes = local_track[indices]
        votes = votes[votes > 0]
        if len(votes) < minimum_independent_cores:
            continue
        ids, counts = np.unique(votes, return_counts=True)
        order = np.lexsort((ids, -counts))
        winner, count = int(ids[order[0]]), int(counts[order[0]])
        if eligible is not None and winner not in eligible:
            continue
        winner_cores = np.unique(local_core[indices][local_track[indices] == winner])
        winner_cores = winner_cores[winner_cores >= 0]
        if len(winner_cores) < minimum_independent_cores:
            continue
        if count / max(len(indices), 1) < minimum_component_fraction:
            continue
        track_components.setdefault(winner, []).append(fallback_id)

    next_offset = int(np.max(fallback, initial=0)) + 1
    for track_id in sorted(track_components):
        component_ids = sorted(set(track_components[track_id]))
        if len(component_ids) < 2:
            continue
        output[np.isin(fallback, component_ids)] = next_offset + track_id
    return output


def decode_track_cores_locally(
    surface_xyz: np.ndarray,
    fallback_instance_ids: np.ndarray,
    track_xyz: np.ndarray,
    track_ids: np.ndarray,
    *,
    support_radius_m: float,
) -> np.ndarray:
    """Decode local stable identities without relabeling an entire component.

    A fallback component is deliberately retained outside the supported band.
    This is the conservative counterpart to component-level propagation: it
    prevents one sparse but incorrect core from swallowing a complete car or
    building, and it permits several cores to partition a coarse GMMap support.
    Semantics are not consumed by this operation.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    fallback = np.asarray(fallback_instance_ids, np.int64).reshape(-1)
    cores = np.asarray(track_xyz, np.float32).reshape(-1, 3)
    core_ids = np.asarray(track_ids, np.int64).reshape(-1)
    if len(xyz) != len(fallback) or len(cores) != len(core_ids):
        raise ValueError("surface/track arrays must align")
    if support_radius_m <= 0.0:
        raise ValueError("support radius must be positive")
    output = fallback.copy()
    if not len(cores):
        return output
    distance, nearest = cKDTree(cores).query(xyz, k=1)
    supported = distance <= support_radius_m
    offset = int(np.max(fallback, initial=0)) + 1
    output[supported] = offset + core_ids[nearest[supported]]
    return output


def partition_surface_components_with_track_cores(
    surface_xyz: np.ndarray,
    fallback_instance_ids: np.ndarray,
    track_xyz: np.ndarray,
    track_ids: np.ndarray,
    *,
    support_radius_m: float,
    minimum_component_fraction: float,
    minimum_independent_cores: int,
    surface_semantic: Optional[np.ndarray] = None,
    track_semantic: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Split a coarse component only when stable identity modes support it.

    Each fallback component first selects locally supported track modes.  One
    mode inherits the whole component; multiple modes partition it by nearest
    coreset support.  This avoids both failure extremes: blindly assigning a
    whole component to one sparse core and leaving a duplicate residual shell
    around a locally decoded core.
    """

    xyz = np.asarray(surface_xyz, np.float32).reshape(-1, 3)
    fallback = np.asarray(fallback_instance_ids, np.int64).reshape(-1)
    cores = np.asarray(track_xyz, np.float32).reshape(-1, 3)
    core_ids = np.asarray(track_ids, np.int64).reshape(-1)
    if len(xyz) != len(fallback) or len(cores) != len(core_ids):
        raise ValueError("surface/track arrays must align")
    semantic = None
    core_semantic = None
    if surface_semantic is not None or track_semantic is not None:
        if surface_semantic is None or track_semantic is None:
            raise ValueError("surface and track semantics must be supplied together")
        semantic = np.asarray(surface_semantic, np.int64).reshape(-1)
        core_semantic = np.asarray(track_semantic, np.int64).reshape(-1)
        if len(semantic) != len(xyz) or len(core_semantic) != len(cores):
            raise ValueError("semantic arrays must align with surface and track cores")
    if (
        support_radius_m <= 0.0
        or not 0.0 <= minimum_component_fraction <= 1.0
        or minimum_independent_cores <= 0
    ):
        raise ValueError("invalid track partition configuration")
    output = fallback.copy()
    if not len(cores):
        return output
    distance, nearest = cKDTree(cores).query(xyz, k=1)
    local_track = np.where(distance <= support_radius_m, core_ids[nearest], 0)
    next_partition_id = int(np.max(fallback, initial=0)) + 1
    for fallback_id in sorted(int(value) for value in np.unique(fallback) if value > 0):
        indices = np.flatnonzero(fallback == fallback_id)
        votes = local_track[indices]
        candidate_tracks = []
        component_label = 0
        if semantic is not None:
            values, counts = np.unique(semantic[indices], return_counts=True)
            positive = values > 0
            values, counts = values[positive], counts[positive]
            if not len(values):
                continue
            component_label = int(values[np.lexsort((values, -counts))[0]])
        for track_id in sorted(int(value) for value in np.unique(votes) if value > 0):
            selected_votes = votes == track_id
            supporting_cores = np.unique(nearest[indices[selected_votes]])
            if core_semantic is not None:
                supporting_cores = supporting_cores[
                    core_semantic[supporting_cores] == component_label
                ]
                if not len(supporting_cores):
                    continue
                selected_votes &= np.isin(nearest[indices], supporting_cores)
            supported_points = int(np.count_nonzero(selected_votes))
            if len(supporting_cores) < minimum_independent_cores:
                continue
            if supported_points / max(len(indices), 1) < minimum_component_fraction:
                continue
            candidate_tracks.append(track_id)
        if not candidate_tracks:
            continue
        if len(candidate_tracks) == 1:
            # A single track provides no evidence that the geometric component
            # needs splitting. Preserve its fallback identity. In particular,
            # never let one noisy long-lived track merge two independent
            # geometric components through a shared global output ID.
            continue
        selected_core_indices = np.flatnonzero(np.isin(core_ids, candidate_tracks))
        if core_semantic is not None:
            selected_core_indices = selected_core_indices[
                core_semantic[selected_core_indices] == component_label
            ]
        selected_cores = cores[selected_core_indices]
        selected_ids = core_ids[selected_core_indices]
        partition_nearest = cKDTree(selected_cores).query(xyz[indices], k=1)[1]
        local_ids = {}
        for track_id in candidate_tracks:
            local_ids[track_id] = next_partition_id
            next_partition_id += 1
        output[indices] = np.asarray(
            [local_ids[int(track_id)] for track_id in selected_ids[partition_nearest]],
            np.int64,
        )
    return output
