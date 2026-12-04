"""Deterministic per-instance GMM compression on a frozen evaluation surface.

This module intentionally does not depend on the online GMMap backend.  Every
source instance is fitted independently, making cross-instance component
fusion structurally impossible.  It is an offline representation oracle, not
an online mapping method.
"""

from dataclasses import dataclass
import hashlib
import heapq
import math
from pathlib import Path
import struct
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


MODEL_MAGIC = b"GMMORCL\0"
MODEL_VERSION = 1
MODEL_HEADER = struct.Struct("<8sIIffII")
MODEL_RECORD_DTYPE = np.dtype(
    [
        ("label", "<u4"),
        ("count", "<u4"),
        ("weight", "<f4"),
        ("mean", "<f4", (3,)),
        ("covariance_upper", "<f4", (6,)),
    ],
    align=False,
)


@dataclass
class GaussianNode:
    node_id: int
    count: int
    mean: np.ndarray
    covariance: np.ndarray
    distortion: float
    indices: Optional[np.ndarray]


@dataclass
class InstanceHierarchy:
    label: int
    source_count: int
    nodes: Dict[int, GaussianNode]
    cuts: Dict[int, Tuple[int, ...]]


@dataclass
class GaussianModel:
    records: np.ndarray
    requested_budget: int
    source_instance_count: int
    covariance_floor_m: float
    support_sigma: float

    @property
    def component_count(self) -> int:
        return int(len(self.records))


def surface_positions(ply: PlyData) -> np.ndarray:
    """Return an ``N x 3`` float32 point matrix from a PLY surface."""
    return np.column_stack(
        (
            ply["vertex"]["x"],
            ply["vertex"]["y"],
            ply["vertex"]["z"],
        )
    ).astype(np.float32, copy=False)


def surface_labels(ply: PlyData) -> np.ndarray:
    names = ply["vertex"].data.dtype.names
    if "label" not in names:
        raise ValueError("surface has no explicit vertex label")
    return np.asarray(ply["vertex"]["label"], dtype=np.uint32)


def assert_same_surface(reference: PlyData, candidate: PlyData) -> None:
    """Require the exact frozen vertex sequence used by official evaluation."""
    reference_points = surface_positions(reference)
    candidate_points = surface_positions(candidate)
    if reference_points.shape != candidate_points.shape:
        raise ValueError(
            "surface vertex counts differ: {} versus {}".format(
                len(reference_points), len(candidate_points)
            )
        )
    if not np.array_equal(reference_points, candidate_points):
        maximum_error = float(
            np.max(np.abs(reference_points.astype(np.float64) - candidate_points))
        )
        raise ValueError(
            "surface vertex sequence differs (maximum coordinate error {:.9g} m)".format(
                maximum_error
            )
        )


def _component_capacity(count: int, minimum_points: int) -> int:
    if count <= 0:
        return 0
    return max(1, count // minimum_points)


def allocate_component_budget(
    label_counts: Mapping[int, int],
    requested_budget: int,
    minimum_points_per_component: int = 8,
    size_exponent: float = 0.5,
) -> Dict[int, int]:
    """Allocate one component per instance, then use divisor apportionment.

    ``size_exponent=0.5`` is a deliberate compromise between vertex-weighted
    reconstruction and equal-instance AP: large surfaces receive more
    components without starving small objects.
    """
    if minimum_points_per_component < 2:
        raise ValueError("minimum_points_per_component must be at least two")
    if not 0.0 <= size_exponent <= 1.0:
        raise ValueError("size_exponent must be in [0, 1]")
    counts = {
        int(label): int(count)
        for label, count in label_counts.items()
        if int(label) != 0 and int(count) > 0
    }
    if not counts:
        raise ValueError("no nonzero source instances")
    if requested_budget < len(counts):
        raise ValueError(
            "budget {} is smaller than {} source instances".format(
                requested_budget, len(counts)
            )
        )
    capacities = {
        label: _component_capacity(count, minimum_points_per_component)
        for label, count in counts.items()
    }
    achievable = min(int(requested_budget), sum(capacities.values()))
    allocation = {label: 1 for label in counts}
    heap = []
    for label in sorted(counts):
        if capacities[label] > 1:
            weight = float(counts[label]) ** float(size_exponent)
            heapq.heappush(heap, (-(weight / 1.5), label, weight))
    remaining = achievable - len(allocation)
    while remaining and heap:
        _, label, weight = heapq.heappop(heap)
        allocation[label] += 1
        remaining -= 1
        if allocation[label] < capacities[label]:
            divisor = float(allocation[label]) + 0.5
            heapq.heappush(heap, (-(weight / divisor), label, weight))
    if sum(allocation.values()) != achievable:
        raise RuntimeError("component allocation failed to reach achievable budget")
    return allocation


def allocations_for_budgets(
    labels: np.ndarray,
    budgets: Sequence[int],
    minimum_points_per_component: int = 8,
    size_exponent: float = 0.5,
) -> Dict[int, Dict[int, int]]:
    nonzero = np.asarray(labels, dtype=np.uint32)
    unique, counts = np.unique(nonzero[nonzero != 0], return_counts=True)
    label_counts = {
        int(label): int(count) for label, count in zip(unique.tolist(), counts.tolist())
    }
    result = {}
    for budget in sorted(set(int(value) for value in budgets)):
        result[budget] = allocate_component_budget(
            label_counts,
            budget,
            minimum_points_per_component=minimum_points_per_component,
            size_exponent=size_exponent,
        )
    return result


def _node_statistics(
    points: np.ndarray,
    indices: np.ndarray,
    covariance_floor_m: float,
    node_id: int,
) -> GaussianNode:
    selected = np.asarray(points[indices], dtype=np.float64)
    mean = np.mean(selected, axis=0)
    centered = selected - mean
    raw_covariance = (centered.T @ centered) / max(1, len(selected))
    raw_covariance = 0.5 * (raw_covariance + raw_covariance.T)
    covariance = raw_covariance + np.eye(3) * float(covariance_floor_m) ** 2
    distortion = float(len(selected) * max(0.0, np.trace(raw_covariance)))
    return GaussianNode(
        node_id=int(node_id),
        count=int(len(selected)),
        mean=mean,
        covariance=covariance,
        distortion=distortion,
        indices=indices,
    )


def fit_instance_hierarchy(
    points: np.ndarray,
    instance_indices: np.ndarray,
    label: int,
    requested_cuts: Iterable[int],
    covariance_floor_m: float = 0.01,
    minimum_points_per_component: int = 8,
    split_refinement_steps: int = 3,
) -> InstanceHierarchy:
    """Fit nested moment GMM cuts with deterministic balanced two-means splits."""
    targets = sorted(set(int(value) for value in requested_cuts))
    if not targets or targets[0] < 1:
        raise ValueError("requested cuts must be positive")
    indices = np.asarray(instance_indices, dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("cannot fit an empty instance")
    if split_refinement_steps < 0:
        raise ValueError("split_refinement_steps cannot be negative")
    capacity = _component_capacity(len(indices), minimum_points_per_component)
    if targets[-1] > capacity:
        raise ValueError(
            "requested {} components for {} points with minimum cluster size {}".format(
                targets[-1], len(indices), minimum_points_per_component
            )
        )
    nodes = {}
    root = _node_statistics(points, indices, covariance_floor_m, node_id=0)
    nodes[0] = root
    active = {0}
    cuts = {}
    if 1 in targets:
        cuts[1] = (0,)
    heap = [(-root.distortion, root.node_id)]
    next_node_id = 1
    while len(active) < targets[-1]:
        if not heap:
            raise RuntimeError("hierarchy exhausted before requested component cut")
        _, node_id = heapq.heappop(heap)
        if node_id not in active:
            continue
        node = nodes[node_id]
        if node.indices is None or node.count < 2 * minimum_points_per_component:
            continue
        eigenvalues, eigenvectors = np.linalg.eigh(node.covariance)
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        dominant_axis = int(np.argmax(np.abs(axis)))
        if axis[dominant_axis] < 0.0:
            axis = -axis
        projections = np.asarray(points[node.indices], dtype=np.float64) @ axis
        # Preserve the exact floor(N / minimum_points) capacity under recursive
        # splits.  A naive median can strand remainders in both children and
        # make valid non-power-of-two budgets unreachable.
        node_capacity = node.count // minimum_points_per_component
        left_capacity = node_capacity // 2
        middle = left_capacity * minimum_points_per_component

        def stable_balanced_partition(scores):
            threshold = np.partition(scores, middle - 1)[middle - 1]
            left_positions = np.flatnonzero(scores < threshold)
            equal_positions = np.flatnonzero(scores == threshold)
            needed = middle - len(left_positions)
            if needed:
                equal_order = np.argsort(
                    node.indices[equal_positions], kind="stable"
                )
                left_positions = np.concatenate(
                    [left_positions, equal_positions[equal_order[:needed]]]
                )
            selected = np.zeros(len(scores), dtype=bool)
            selected[left_positions] = True
            return node.indices[selected], node.indices[np.logical_not(selected)]

        left_indices, right_indices = stable_balanced_partition(projections)
        for _ in range(split_refinement_steps):
            left_center = np.mean(
                np.asarray(points[left_indices], dtype=np.float64), axis=0
            )
            right_center = np.mean(
                np.asarray(points[right_indices], dtype=np.float64), axis=0
            )
            selected_points = np.asarray(points[node.indices], dtype=np.float64)
            balance_scores = np.sum(
                (selected_points - left_center) ** 2, axis=1
            ) - np.sum((selected_points - right_center) ** 2, axis=1)
            new_left, new_right = stable_balanced_partition(balance_scores)
            if np.array_equal(new_left, left_indices):
                break
            left_indices, right_indices = new_left, new_right
        if (
            len(left_indices) < minimum_points_per_component
            or len(right_indices) < minimum_points_per_component
        ):
            continue
        left = _node_statistics(
            points, left_indices, covariance_floor_m, node_id=next_node_id
        )
        next_node_id += 1
        right = _node_statistics(
            points, right_indices, covariance_floor_m, node_id=next_node_id
        )
        next_node_id += 1
        nodes[left.node_id] = left
        nodes[right.node_id] = right
        node.indices = None
        active.remove(node_id)
        active.add(left.node_id)
        active.add(right.node_id)
        for child in (left, right):
            if child.count >= 2 * minimum_points_per_component:
                heapq.heappush(heap, (-child.distortion, child.node_id))
        if len(active) in targets:
            cuts[len(active)] = tuple(sorted(active))
    missing = sorted(set(targets).difference(cuts))
    if missing:
        raise RuntimeError("failed to construct requested hierarchy cuts {}".format(missing))
    return InstanceHierarchy(
        label=int(label),
        source_count=int(len(indices)),
        nodes=nodes,
        cuts=cuts,
    )


def fit_per_instance_hierarchies(
    points: np.ndarray,
    labels: np.ndarray,
    allocations: Mapping[int, Mapping[int, int]],
    covariance_floor_m: float = 0.01,
    minimum_points_per_component: int = 8,
    split_refinement_steps: int = 3,
) -> Dict[int, InstanceHierarchy]:
    """Fit every source label separately; no function accepts mixed-label nodes."""
    labels = np.asarray(labels, dtype=np.uint32)
    required = {}
    for allocation in allocations.values():
        for label, count in allocation.items():
            required.setdefault(int(label), set()).add(int(count))
    hierarchies = {}
    for label in sorted(required):
        indices = np.flatnonzero(labels == label)
        hierarchies[label] = fit_instance_hierarchy(
            points,
            indices,
            label,
            required[label],
            covariance_floor_m=covariance_floor_m,
            minimum_points_per_component=minimum_points_per_component,
            split_refinement_steps=split_refinement_steps,
        )
    return hierarchies


def model_for_budget(
    hierarchies: Mapping[int, InstanceHierarchy],
    allocation: Mapping[int, int],
    requested_budget: int,
    covariance_floor_m: float,
    support_sigma: float,
) -> GaussianModel:
    rows = []
    for label in sorted(allocation):
        hierarchy = hierarchies[int(label)]
        if int(hierarchy.label) != int(label):
            raise ValueError("allocation label and hierarchy label differ")
        node_ids = hierarchy.cuts[int(allocation[label])]
        for node_id in node_ids:
            node = hierarchy.nodes[node_id]
            covariance = node.covariance
            rows.append(
                (
                    int(label),
                    int(node.count),
                    float(node.count) / float(hierarchy.source_count),
                    node.mean,
                    np.asarray(
                        [
                            covariance[0, 0],
                            covariance[0, 1],
                            covariance[0, 2],
                            covariance[1, 1],
                            covariance[1, 2],
                            covariance[2, 2],
                        ]
                    ),
                )
            )
    records = np.empty(len(rows), dtype=MODEL_RECORD_DTYPE)
    for index, row in enumerate(rows):
        records[index]["label"] = row[0]
        records[index]["count"] = row[1]
        records[index]["weight"] = row[2]
        records[index]["mean"] = row[3]
        records[index]["covariance_upper"] = row[4]
    return GaussianModel(
        records=records,
        requested_budget=int(requested_budget),
        source_instance_count=int(len(allocation)),
        covariance_floor_m=float(covariance_floor_m),
        support_sigma=float(support_sigma),
    )


def _covariances_from_records(records: np.ndarray) -> np.ndarray:
    upper = np.asarray(records["covariance_upper"], dtype=np.float64)
    covariance = np.empty((len(records), 3, 3), dtype=np.float64)
    covariance[:, 0, 0] = upper[:, 0]
    covariance[:, 0, 1] = covariance[:, 1, 0] = upper[:, 1]
    covariance[:, 0, 2] = covariance[:, 2, 0] = upper[:, 2]
    covariance[:, 1, 1] = upper[:, 3]
    covariance[:, 1, 2] = covariance[:, 2, 1] = upper[:, 4]
    covariance[:, 2, 2] = upper[:, 5]
    return covariance


def save_model(model: GaussianModel, path: Path) -> Dict[str, object]:
    """Write a fixed-width, uncompressed model and return actual byte accounting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = MODEL_HEADER.pack(
        MODEL_MAGIC,
        MODEL_VERSION,
        int(model.requested_budget),
        float(model.covariance_floor_m),
        float(model.support_sigma),
        int(model.component_count),
        int(model.source_instance_count),
    )
    with path.open("wb") as destination:
        destination.write(header)
        destination.write(model.records.tobytes(order="C"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path.resolve()),
        "actual_serialized_bytes": int(path.stat().st_size),
        "header_bytes": int(MODEL_HEADER.size),
        "record_bytes": int(model.records.nbytes),
        "bytes_per_component": int(MODEL_RECORD_DTYPE.itemsize),
        "component_count": int(model.component_count),
        "sha256": digest,
        "runtime_rtree_estimate_bytes": int(model.component_count * (6 * 4 + 4)),
    }


def load_model(path: Path) -> GaussianModel:
    path = Path(path)
    with path.open("rb") as source:
        raw_header = source.read(MODEL_HEADER.size)
        if len(raw_header) != MODEL_HEADER.size:
            raise ValueError("truncated GMM oracle header")
        (
            magic,
            version,
            requested_budget,
            covariance_floor_m,
            support_sigma,
            component_count,
            source_instance_count,
        ) = MODEL_HEADER.unpack(raw_header)
        if magic != MODEL_MAGIC or version != MODEL_VERSION:
            raise ValueError("unsupported GMM oracle model")
        raw_records = source.read()
    expected = int(component_count) * MODEL_RECORD_DTYPE.itemsize
    if len(raw_records) != expected:
        raise ValueError(
            "model record bytes differ: expected {}, found {}".format(
                expected, len(raw_records)
            )
        )
    records = np.frombuffer(raw_records, dtype=MODEL_RECORD_DTYPE).copy()
    return GaussianModel(
        records=records,
        requested_budget=int(requested_budget),
        source_instance_count=int(source_instance_count),
        covariance_floor_m=float(covariance_floor_m),
        support_sigma=float(support_sigma),
    )


def _numpy_log_likelihood_decode(
    points: np.ndarray,
    candidate_indices: np.ndarray,
    means: np.ndarray,
    inverse_covariances: np.ndarray,
    log_normalizers: np.ndarray,
    component_label_indices: np.ndarray,
    instance_labels: np.ndarray,
    support_squared: float,
    aggregate_with_max: bool = False,
) -> np.ndarray:
    delta = points[:, None, :] - means[candidate_indices]
    mahalanobis_squared = np.einsum(
        "nki,nkij,nkj->nk",
        delta,
        inverse_covariances[candidate_indices],
        delta,
        optimize=True,
    )
    scores = log_normalizers[candidate_indices] - 0.5 * mahalanobis_squared
    scores[mahalanobis_squared > support_squared] = -np.inf
    candidate_label_indices = component_label_indices[candidate_indices]
    likelihood = np.full(
        (len(points), len(instance_labels)), -np.inf, dtype=np.float64
    )
    rows = np.arange(len(points))
    for candidate_column in range(candidate_indices.shape[1]):
        columns = candidate_label_indices[:, candidate_column]
        if aggregate_with_max:
            likelihood[rows, columns] = np.maximum(
                likelihood[rows, columns], scores[:, candidate_column]
            )
        else:
            likelihood[rows, columns] = np.logaddexp(
                likelihood[rows, columns], scores[:, candidate_column]
            )
    best = np.argmax(likelihood, axis=1)
    best_score = likelihood[rows, best]
    decoded = instance_labels[best].copy()
    decoded[np.logical_not(np.isfinite(best_score))] = 0
    return decoded.astype(np.uint32, copy=False)


def _torch_log_likelihood_decode(
    points: np.ndarray,
    candidate_indices: np.ndarray,
    means,
    inverse_covariances,
    log_normalizers,
    component_label_indices,
    instance_labels,
    support_squared: float,
    device: str,
    aggregate_with_max: bool = False,
) -> np.ndarray:
    import torch

    with torch.no_grad():
        point_tensor = torch.as_tensor(points, dtype=torch.float32, device=device)
        if candidate_indices.strides[0] == 0:
            candidate_tensor = torch.arange(
                candidate_indices.shape[1], dtype=torch.long, device=device
            ).unsqueeze(0).expand(candidate_indices.shape[0], -1)
        else:
            candidate_tensor = torch.as_tensor(
                candidate_indices, dtype=torch.long, device=device
            )
        delta = point_tensor[:, None, :] - means[candidate_tensor]
        mahalanobis_squared = torch.einsum(
            "nki,nkij,nkj->nk",
            delta,
            inverse_covariances[candidate_tensor],
            delta,
        )
        scores = log_normalizers[candidate_tensor] - 0.5 * mahalanobis_squared
        scores = scores.masked_fill(mahalanobis_squared > support_squared, -torch.inf)
        label_indices = component_label_indices[candidate_tensor]
        shape = (len(points), len(instance_labels))
        maximum = torch.full(shape, -torch.inf, dtype=torch.float32, device=device)
        maximum.scatter_reduce_(
            1, label_indices, scores, reduce="amax", include_self=True
        )
        if aggregate_with_max:
            likelihood = maximum
        else:
            candidate_maximum = torch.gather(maximum, 1, label_indices)
            finite = torch.isfinite(scores)
            exponentials = torch.where(
                finite, torch.exp(scores - candidate_maximum), torch.zeros_like(scores)
            )
            sums = torch.zeros(shape, dtype=torch.float32, device=device)
            sums.scatter_add_(1, label_indices, exponentials)
            likelihood = maximum + torch.log(torch.clamp(sums, min=1.0e-30))
        best_score, best = torch.max(likelihood, dim=1)
        decoded = instance_labels[best]
        decoded = torch.where(
            torch.isfinite(best_score), decoded, torch.zeros_like(decoded)
        )
        return decoded.cpu().numpy().astype(np.uint32, copy=False)


def decode_model(
    model: GaussianModel,
    points: np.ndarray,
    candidate_components: int = 128,
    chunk_size: int = 32768,
    workers: int = -1,
    device: str = "cpu",
    source_labels_for_audit: Optional[np.ndarray] = None,
    score_mode: str = "normalized_likelihood",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Decode labels with truncated exact per-instance GMM log likelihood.

    The truncation is only over spatial candidate components.  Legacy score
    modes combine candidates with a per-instance log-sum-exp.  The explicit
    ``max_*`` modes instead retain the strongest component score for each
    instance.  ``same_instance_candidate_recall`` audits the truncation without
    influencing the prediction.
    """
    if model.component_count == 0:
        raise ValueError("cannot decode an empty model")
    if candidate_components <= 0 or chunk_size <= 0:
        raise ValueError("candidate_components and chunk_size must be positive")
    valid_score_modes = {
        "normalized_likelihood",
        "occupancy_support",
        "max_occupancy_support",
        "mahalanobis_support",
        "max_mahalanobis_support",
    }
    if score_mode not in valid_score_modes:
        raise ValueError("unknown score_mode {}".format(score_mode))
    records = model.records
    means = np.asarray(records["mean"], dtype=np.float64)
    covariance = _covariances_from_records(records)
    sign, log_determinants = np.linalg.slogdet(covariance)
    if np.any(sign <= 0):
        raise ValueError("model contains a non-positive-definite covariance")
    inverse_covariances = np.linalg.inv(covariance)
    weights = np.maximum(np.asarray(records["weight"], dtype=np.float64), 1.0e-30)
    if score_mode == "normalized_likelihood":
        log_normalizers = (
            np.log(weights)
            - 0.5 * log_determinants
            - 1.5 * math.log(2.0 * math.pi)
        )
    elif score_mode in {"occupancy_support", "max_occupancy_support"}:
        log_normalizers = np.log(weights)
    else:
        log_normalizers = np.zeros_like(weights)
    aggregate_with_max = score_mode in {
        "max_occupancy_support", "max_mahalanobis_support"
    }
    instance_labels = np.unique(np.asarray(records["label"], dtype=np.uint32))
    component_label_indices = np.searchsorted(
        instance_labels, np.asarray(records["label"], dtype=np.uint32)
    ).astype(np.int64)
    candidate_count = min(int(candidate_components), model.component_count)
    tree = cKDTree(means) if candidate_count < model.component_count else None
    points = np.asarray(points, dtype=np.float32)
    decoded = np.zeros(len(points), dtype=np.uint32)
    audited = (
        np.asarray(source_labels_for_audit, dtype=np.uint32)
        if source_labels_for_audit is not None
        else None
    )
    if audited is not None and len(audited) != len(points):
        raise ValueError("audit labels and points differ in length")
    audited_foreground = 0
    audited_candidate_hits = 0

    torch_constants = None
    if device != "cpu":
        import torch

        torch_constants = (
            torch.as_tensor(means, dtype=torch.float32, device=device),
            torch.as_tensor(
                inverse_covariances, dtype=torch.float32, device=device
            ),
            torch.as_tensor(log_normalizers, dtype=torch.float32, device=device),
            torch.as_tensor(
                component_label_indices, dtype=torch.long, device=device
            ),
            torch.as_tensor(
                instance_labels.astype(np.int64, copy=False),
                dtype=torch.long,
                device=device,
            ),
        )

    for begin in range(0, len(points), int(chunk_size)):
        end = min(len(points), begin + int(chunk_size))
        if tree is None:
            candidates = np.broadcast_to(
                np.arange(model.component_count, dtype=np.int64),
                (end - begin, model.component_count),
            )
        else:
            _, candidates = tree.query(
                points[begin:end], k=candidate_count, workers=int(workers)
            )
            candidates = np.asarray(candidates, dtype=np.int64)
            if candidates.ndim == 1:
                candidates = candidates[:, None]
        if audited is not None:
            chunk_source = audited[begin:end]
            foreground = chunk_source != 0
            audited_foreground += int(np.count_nonzero(foreground))
            if np.any(foreground):
                candidate_labels = np.asarray(records["label"])[candidates]
                audited_candidate_hits += int(
                    np.count_nonzero(
                        np.any(
                            candidate_labels[foreground]
                            == chunk_source[foreground, None],
                            axis=1,
                        )
                    )
                )
        if device == "cpu":
            decoded[begin:end] = _numpy_log_likelihood_decode(
                points[begin:end].astype(np.float64),
                candidates,
                means,
                inverse_covariances,
                log_normalizers,
                component_label_indices,
                instance_labels,
                float(model.support_sigma) ** 2,
                aggregate_with_max,
            )
        else:
            decoded[begin:end] = _torch_log_likelihood_decode(
                points[begin:end],
                candidates,
                *torch_constants,
                float(model.support_sigma) ** 2,
                device,
                aggregate_with_max,
            )
    diagnostics = {
        "candidate_components": int(candidate_count),
        "score_mode": score_mode,
        "likelihood_truncated": bool(candidate_count < model.component_count),
        "decoded_vertices": int(len(points)),
        "same_instance_candidate_recall": (
            float(audited_candidate_hits / audited_foreground)
            if audited_foreground
            else None
        ),
    }
    return decoded, diagnostics


def representation_fidelity(
    source_labels: np.ndarray, decoded_labels: np.ndarray
) -> Dict[str, float]:
    source = np.asarray(source_labels, dtype=np.uint32)
    decoded = np.asarray(decoded_labels, dtype=np.uint32)
    if source.shape != decoded.shape:
        raise ValueError("source and decoded labels differ in shape")
    source_foreground = source != 0
    source_background = np.logical_not(source_foreground)
    return {
        "unlabeled_fraction": float(np.mean(decoded == 0)),
        "source_unlabeled_fraction": float(np.mean(source_background)),
        "source_foreground_drop_fraction": (
            float(np.mean(decoded[source_foreground] == 0))
            if np.any(source_foreground)
            else 0.0
        ),
        "source_foreground_id_accuracy": (
            float(np.mean(decoded[source_foreground] == source[source_foreground]))
            if np.any(source_foreground)
            else 1.0
        ),
        "background_false_label_fraction": (
            float(np.mean(decoded[source_background] != 0))
            if np.any(source_background)
            else 0.0
        ),
        "all_vertex_id_accuracy": float(np.mean(decoded == source)),
    }


def fragmentation_merge_diagnostics(
    gt_labels: np.ndarray,
    predicted_labels: np.ndarray,
    minimum_overlap_vertices: int = 10,
    minimum_overlap_fraction: float = 0.01,
) -> Dict[str, float]:
    """Compute surface contingency diagnostics independently of semantic class."""
    if minimum_overlap_vertices < 0:
        raise ValueError("minimum_overlap_vertices cannot be negative")
    if not 0.0 <= minimum_overlap_fraction <= 1.0:
        raise ValueError("minimum_overlap_fraction must be in [0, 1]")
    gt = np.asarray(gt_labels, dtype=np.uint32)
    predicted = np.asarray(predicted_labels, dtype=np.uint32)
    if gt.shape != predicted.shape:
        raise ValueError("GT and predicted labels differ in shape")
    foreground = np.logical_and(gt != 0, predicted != 0)
    gt_values = np.unique(gt[gt != 0])
    predicted_values = np.unique(predicted[predicted != 0])

    fragment_total = 0
    fragment_dominant = 0
    fragment_excess = 0
    fragmented_gt = 0
    for gt_label in gt_values:
        mask = np.logical_and(gt == gt_label, predicted != 0)
        values, counts = np.unique(predicted[mask], return_counts=True)
        if not len(counts):
            continue
        fragment_total += int(np.sum(counts))
        fragment_dominant += int(np.max(counts))
        threshold = max(
            int(minimum_overlap_vertices),
            int(math.ceil(minimum_overlap_fraction * np.count_nonzero(gt == gt_label))),
        )
        significant = int(np.count_nonzero(counts >= threshold))
        if significant > 1:
            fragmented_gt += 1
            fragment_excess += significant - 1

    merge_total = 0
    merge_dominant = 0
    merge_excess = 0
    merged_predictions = 0
    for predicted_label in predicted_values:
        mask = np.logical_and(predicted == predicted_label, gt != 0)
        values, counts = np.unique(gt[mask], return_counts=True)
        if not len(counts):
            continue
        merge_total += int(np.sum(counts))
        merge_dominant += int(np.max(counts))
        threshold = max(
            int(minimum_overlap_vertices),
            int(
                math.ceil(
                    minimum_overlap_fraction
                    * np.count_nonzero(predicted == predicted_label)
                )
            ),
        )
        significant = int(np.count_nonzero(counts >= threshold))
        if significant > 1:
            merged_predictions += 1
            merge_excess += significant - 1

    return {
        "foreground_unlabeled_fraction": (
            float(np.mean(predicted[gt != 0] == 0)) if np.any(gt != 0) else 0.0
        ),
        "fragmentation_error": (
            float(1.0 - fragment_dominant / fragment_total)
            if fragment_total
            else 0.0
        ),
        "merge_error": (
            float(1.0 - merge_dominant / merge_total) if merge_total else 0.0
        ),
        "fragment_excess_parts": int(fragment_excess),
        "merge_excess_targets": int(merge_excess),
        "fragmented_gt_instances": int(fragmented_gt),
        "merged_pred_instances": int(merged_predictions),
        "num_gt_instances_geometric": int(len(gt_values)),
        "num_pred_instances_geometric": int(len(predicted_values)),
        "labeled_gt_pred_intersection_vertices": int(np.count_nonzero(foreground)),
        "definitions": {
            "fragmentation_error": (
                "Among labeled GT foreground, fraction outside each GT "
                "instance's dominant predicted ID; unlabeled vertices are excluded."
            ),
            "merge_error": (
                "Among labeled predicted foreground, fraction outside each "
                "predicted ID's dominant GT instance; unlabeled vertices are excluded."
            ),
        },
    }


def instance_to_semantic_mapping(
    instance_labels: np.ndarray, semantic_labels: np.ndarray
) -> Dict[int, int]:
    instances = np.asarray(instance_labels, dtype=np.uint32)
    semantics = np.asarray(semantic_labels, dtype=np.uint32)
    if instances.shape != semantics.shape:
        raise ValueError("instance and semantic labels differ in shape")
    mapping = {}
    for instance_id in np.unique(instances[instances != 0]):
        values, counts = np.unique(
            semantics[np.logical_and(instances == instance_id, semantics != 0)],
            return_counts=True,
        )
        if len(values):
            mapping[int(instance_id)] = int(values[int(np.argmax(counts))])
    return mapping


def semantic_labels_from_instances(
    instance_labels: np.ndarray, mapping: Mapping[int, int]
) -> np.ndarray:
    instances = np.asarray(instance_labels, dtype=np.uint32)
    result = np.zeros(instances.shape, dtype=np.uint16)
    for instance_id, semantic_id in mapping.items():
        result[instances == int(instance_id)] = int(semantic_id)
    return result


def _instance_color(instance_id: int) -> np.ndarray:
    value = (int(instance_id) * 2654435761) & 0xFFFFFF
    return np.asarray(
        [(value >> 16) & 255, (value >> 8) & 255, value & 255], dtype=np.uint8
    )


def write_labeled_surface(
    template: PlyData,
    labels: np.ndarray,
    path: Path,
    comment: str,
    color_by_label: bool = True,
) -> None:
    """Write labels on the exact template vertex/face sequence."""
    points = surface_positions(template)
    labels = np.asarray(labels)
    if len(labels) != len(points):
        raise ValueError("label count differs from template vertices")
    if np.max(labels, initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("label exceeds frozen uint16 evaluation protocol")
    colors = np.full((len(points), 3), 200, dtype=np.uint8)
    if color_by_label:
        for label in np.unique(labels):
            if int(label):
                colors[labels == label] = _instance_color(int(label))
    vertices = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "<u2"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    vertices["label"] = labels.astype(np.uint16)
    elements = [PlyElement.describe(vertices, "vertex")]
    if "face" in template:
        source_faces = template["face"]["vertex_indices"]
        faces = np.empty(len(source_faces), dtype=[("vertex_indices", "O")])
        faces["vertex_indices"] = [
            np.asarray(face, dtype=np.int32) for face in source_faces
        ]
        elements.append(PlyElement.describe(faces, "face"))
    output = PlyData(elements, text=False)
    output.comments.append(comment)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.write(str(path))
