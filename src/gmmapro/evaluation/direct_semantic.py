"""Direct low-dimensional semantic evidence on occupied GMMap components.

This module deliberately has no instance IDs and no language embeddings.  It
measures whether the spatial support already present in an occupied GMMap can
carry compact class evidence.  Free-space components are rejected at the API
boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class DirectSemanticModel:
    component_ids: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    occupancy: np.ndarray
    labels: np.ndarray
    evidence: np.ndarray
    source_counts: np.ndarray
    support_sigma: float
    boundary_strength: np.ndarray = None

    @property
    def component_count(self) -> int:
        return int(len(self.component_ids))

    @property
    def labeled_component_count(self) -> int:
        return int(np.count_nonzero(np.any(self.labels != 0, axis=1)))

    @property
    def semantic_payload_bytes(self) -> int:
        """Fixed-width payload: top-K uint16 labels and float32 evidence."""
        return int(self.labels.nbytes + self.evidence.nbytes)


def _regularized_covariance(value: np.ndarray, floor_m: float) -> np.ndarray:
    covariance = np.asarray(value, dtype=np.float64).reshape(3, 3)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, float(floor_m) ** 2)
    return (eigenvectors * eigenvalues) @ eigenvectors.T


def native_occupied_components(records: Sequence[Mapping]) -> list[dict]:
    """Copy the geometry fields required by the semantic oracle.

    A hard check prevents accidental semantic writes to free-space Gaussians.
    """
    result = []
    for record in records:
        if bool(record["is_free"]):
            raise ValueError("free-space Gaussian supplied to semantic model")
        result.append(
            {
                "component_id": int(record["component_id"]),
                "mean": np.asarray(record["mean"], dtype=np.float64),
                "covariance": np.asarray(record["covariance"], dtype=np.float64),
                "occupancy_mean": float(record["occupancy_mean"]),
            }
        )
    return result


def fit_direct_semantics(
    components: Sequence[Mapping],
    source_points: np.ndarray,
    source_labels: np.ndarray,
    *,
    top_k: int = 4,
    support_sigma: float = 3.0,
    covariance_floor_m: float = 0.005,
    minimum_source_points: int = 1,
) -> DirectSemanticModel:
    """Accumulate likelihood-weighted class evidence without forming instances."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if support_sigma <= 0:
        raise ValueError("support_sigma must be positive")
    points = np.asarray(source_points, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(source_labels, dtype=np.uint16).reshape(-1)
    if len(points) != len(labels):
        raise ValueError("source points and labels differ in length")
    valid = np.isfinite(points).all(axis=1) & (labels != 0)
    points, labels = points[valid], labels[valid]
    if not len(points):
        raise ValueError("no labeled source points")
    tree = cKDTree(points)

    count = len(components)
    component_ids = np.empty(count, dtype=np.uint64)
    means = np.empty((count, 3), dtype=np.float32)
    covariances = np.empty((count, 3, 3), dtype=np.float32)
    occupancy = np.empty(count, dtype=np.float32)
    semantic_labels = np.zeros((count, top_k), dtype=np.uint16)
    semantic_evidence = np.zeros((count, top_k), dtype=np.float32)
    source_counts = np.zeros(count, dtype=np.uint32)

    for index, component in enumerate(components):
        if bool(component.get("is_free", False)):
            raise ValueError("free-space Gaussian supplied to semantic model")
        mean = np.asarray(component["mean"], dtype=np.float64).reshape(3)
        covariance = _regularized_covariance(
            component["covariance"], covariance_floor_m
        )
        inverse = np.linalg.inv(covariance)
        radius = float(support_sigma) * np.sqrt(np.linalg.eigvalsh(covariance)[-1])
        candidates = np.asarray(tree.query_ball_point(mean, radius), dtype=np.int64)

        component_ids[index] = int(component["component_id"])
        means[index] = mean
        covariances[index] = covariance
        occupancy[index] = float(component.get("occupancy_mean", 1.0))
        if not len(candidates):
            continue
        delta = points[candidates] - mean
        mahalanobis2 = np.einsum("ni,ij,nj->n", delta, inverse, delta)
        inside = mahalanobis2 <= float(support_sigma) ** 2
        candidates = candidates[inside]
        mahalanobis2 = mahalanobis2[inside]
        source_counts[index] = len(candidates)
        if len(candidates) < minimum_source_points:
            continue
        candidate_labels = labels[candidates]
        unique_labels, inverse_labels = np.unique(candidate_labels, return_inverse=True)
        weights = np.exp(-0.5 * mahalanobis2)
        totals = np.bincount(
            inverse_labels, weights=weights, minlength=len(unique_labels)
        )
        order = np.lexsort((unique_labels, -totals))[:top_k]
        selected_total = float(np.sum(totals[order]))
        semantic_labels[index, : len(order)] = unique_labels[order]
        if selected_total > 0:
            semantic_evidence[index, : len(order)] = (
                totals[order] / selected_total
            ).astype(np.float32)

    return DirectSemanticModel(
        component_ids=component_ids,
        means=means,
        covariances=covariances,
        occupancy=occupancy,
        labels=semantic_labels,
        evidence=semantic_evidence,
        source_counts=source_counts,
        support_sigma=float(support_sigma),
        boundary_strength=np.zeros(count, dtype=np.float32),
    )


def compact_semantics_from_instance_evidence(
    components: Sequence[Mapping],
    instance_to_semantic: Mapping[int, int],
    *,
    top_k: int = 4,
    support_sigma: float = 3.0,
    covariance_floor_m: float = 0.005,
) -> DirectSemanticModel:
    """Collapse sparse instance evidence into compact per-Gaussian classes.

    The input instance map is used only as an online evidence transport.  No
    object embedding is copied to a Gaussian, and instances that have no
    frozen object-level semantic decision contribute no class evidence.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    count = len(components)
    component_ids = np.empty(count, dtype=np.uint64)
    means = np.empty((count, 3), dtype=np.float32)
    covariances = np.empty((count, 3, 3), dtype=np.float32)
    occupancy = np.empty(count, dtype=np.float32)
    labels = np.zeros((count, top_k), dtype=np.uint16)
    evidence = np.zeros((count, top_k), dtype=np.float32)
    source_counts = np.zeros(count, dtype=np.uint32)
    boundary_strength = np.zeros(count, dtype=np.float32)
    for index, component in enumerate(components):
        if bool(component.get("is_free", False)):
            raise ValueError("free-space Gaussian supplied to semantic model")
        component_ids[index] = int(component["component_id"])
        means[index] = np.asarray(component["mean"], dtype=np.float32)
        covariances[index] = _regularized_covariance(
            component["covariance"], covariance_floor_m
        )
        occupancy[index] = float(component.get("occupancy_mean", 1.0))
        boundary_strength[index] = float(component.get("boundary_strength", 0.0))
        class_scores = {}
        observations = 0
        for instance_id, raw in component.get("instance_evidence", {}).items():
            semantic_id = int(instance_to_semantic.get(int(instance_id), 0))
            if not semantic_id:
                continue
            if isinstance(raw, (tuple, list, np.ndarray)):
                weight = float(raw[0])
                observation_count = int(raw[1]) if len(raw) > 1 else 1
            else:
                weight, observation_count = float(raw), 1
            if weight <= 0.0:
                continue
            class_scores[semantic_id] = class_scores.get(semantic_id, 0.0) + weight
            observations += max(0, observation_count)
        source_counts[index] = observations
        ordered = sorted(class_scores.items(), key=lambda item: (-item[1], item[0]))[
            :top_k
        ]
        total = sum(value for _, value in ordered)
        for column, (semantic_id, value) in enumerate(ordered):
            labels[index, column] = semantic_id
            evidence[index, column] = value / total if total > 0 else 0.0
    return DirectSemanticModel(
        component_ids=component_ids,
        means=means,
        covariances=covariances,
        occupancy=occupancy,
        labels=labels,
        evidence=evidence,
        source_counts=source_counts,
        support_sigma=float(support_sigma),
        boundary_strength=boundary_strength,
    )


def refine_direct_semantics_graph(
    model: DirectSemanticModel,
    *,
    iterations: int = 1,
    neighbors: int = 8,
    radius_scale: float = 2.5,
    normal_cosine: float = 0.85,
    max_scale_ratio: float = 4.0,
    boundary_cut: float = 0.75,
    smoothness: float = 0.5,
) -> tuple[DirectSemanticModel, dict]:
    """Fill uncertain evidence across same-surface, non-boundary neighbors."""
    if iterations < 0 or neighbors <= 0 or radius_scale <= 0:
        raise ValueError("invalid graph geometry configuration")
    if not 0.0 <= smoothness <= 1.0 or not 0.0 <= boundary_cut <= 1.0:
        raise ValueError("invalid graph semantic configuration")
    classes = np.unique(model.labels[model.labels != 0])
    if iterations == 0 or not len(classes) or model.component_count < 2:
        return model, {"edges": 0, "filled": 0, "changed_top1": 0}
    class_to_column = {int(label): index for index, label in enumerate(classes)}
    distribution = np.zeros(
        (model.component_count, len(classes)), dtype=np.float64
    )
    for row in range(model.component_count):
        for label, value in zip(model.labels[row], model.evidence[row]):
            if int(label) and value > 0:
                distribution[row, class_to_column[int(label)]] += float(value)
    eigenvalues, eigenvectors = np.linalg.eigh(
        model.covariances.astype(np.float64)
    )
    scales = np.sqrt(np.maximum(eigenvalues[:, -1], 1.0e-12))
    normals = eigenvectors[:, :, 0]
    boundary = (
        np.zeros(model.component_count, dtype=np.float32)
        if model.boundary_strength is None
        else np.asarray(model.boundary_strength, dtype=np.float32)
    )
    tree = cKDTree(model.means)
    _, candidates = tree.query(
        model.means, k=min(neighbors + 1, model.component_count)
    )
    if candidates.ndim == 1:
        candidates = candidates[:, None]
    adjacency = [[] for _ in range(model.component_count)]
    edges = 0
    for source in range(model.component_count):
        for target in np.asarray(candidates[source]).reshape(-1):
            target = int(target)
            if target == source or target < source:
                continue
            if max(boundary[source], boundary[target]) >= boundary_cut:
                continue
            scale_ratio = max(scales[source], scales[target]) / max(
                min(scales[source], scales[target]), 1.0e-12
            )
            if scale_ratio > max_scale_ratio:
                continue
            if abs(float(np.dot(normals[source], normals[target]))) < normal_cosine:
                continue
            distance = float(np.linalg.norm(model.means[source] - model.means[target]))
            radius = radius_scale * (scales[source] + scales[target])
            if distance > radius:
                continue
            weight = float(np.exp(-0.5 * (distance / max(radius, 1.0e-12)) ** 2))
            adjacency[source].append((target, weight))
            adjacency[target].append((source, weight))
            edges += 1
    original_top = np.argmax(distribution, axis=1)
    original_nonzero = np.sum(distribution, axis=1) > 0
    for _ in range(iterations):
        updated = distribution.copy()
        for source, neighbors_for_source in enumerate(adjacency):
            if not neighbors_for_source:
                continue
            total = sum(weight for _, weight in neighbors_for_source)
            neighbor = sum(
                distribution[target] * weight
                for target, weight in neighbors_for_source
            ) / max(total, 1.0e-12)
            own_total = float(np.sum(distribution[source]))
            if own_total <= 0.0:
                updated[source] = neighbor
                continue
            own = distribution[source] / own_total
            confidence = float(np.max(own))
            blend = smoothness * (1.0 - confidence)
            updated[source] = (1.0 - blend) * own + blend * neighbor
        distribution = updated
    labels = np.zeros_like(model.labels)
    evidence = np.zeros_like(model.evidence)
    for row in range(model.component_count):
        order = np.lexsort((classes, -distribution[row]))[: model.labels.shape[1]]
        selected = distribution[row, order]
        positive = selected > 0
        order, selected = order[positive], selected[positive]
        total = float(np.sum(selected))
        labels[row, : len(order)] = classes[order]
        if total > 0:
            evidence[row, : len(order)] = (selected / total).astype(np.float32)
    refined_top = np.argmax(distribution, axis=1)
    refined_nonzero = np.sum(distribution, axis=1) > 0
    diagnostics = {
        "edges": int(edges),
        "filled": int(np.count_nonzero(refined_nonzero & ~original_nonzero)),
        "changed_top1": int(
            np.count_nonzero(
                refined_nonzero & original_nonzero & (refined_top != original_top)
            )
        ),
    }
    return replace(model, labels=labels, evidence=evidence), diagnostics


def decode_direct_semantics(
    model: DirectSemanticModel,
    query_points: np.ndarray,
    *,
    mode: str = "sum",
    minimum_score: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode semantic labels on a frozen surface using only Gaussian support.

    ``sum`` aggregates the top-K posterior of all supporting components.
    ``winner`` exposes the stricter one-component/top-1 capacity ablation.
    """
    if mode not in {"sum", "winner"}:
        raise ValueError("mode must be 'sum' or 'winner'")
    points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    tree = cKDTree(points)
    output = np.zeros(len(points), dtype=np.uint16)
    confidence = np.zeros(len(points), dtype=np.float32)

    if mode == "winner":
        for index in range(model.component_count):
            label = int(model.labels[index, 0])
            if not label:
                continue
            covariance = model.covariances[index].astype(np.float64)
            inverse = np.linalg.inv(covariance)
            radius = model.support_sigma * np.sqrt(np.linalg.eigvalsh(covariance)[-1])
            candidates = np.asarray(
                tree.query_ball_point(model.means[index], radius), dtype=np.int64
            )
            if not len(candidates):
                continue
            delta = points[candidates] - model.means[index]
            mahalanobis2 = np.einsum("ni,ij,nj->n", delta, inverse, delta)
            inside = mahalanobis2 <= model.support_sigma ** 2
            candidates, mahalanobis2 = candidates[inside], mahalanobis2[inside]
            scores = (
                np.exp(-0.5 * mahalanobis2)
                * float(model.evidence[index, 0])
                * max(0.0, float(model.occupancy[index]))
            )
            update = scores > confidence[candidates]
            output[candidates[update]] = label
            confidence[candidates[update]] = scores[update]
        output[confidence < minimum_score] = 0
        return output, confidence

    classes = np.unique(model.labels[model.labels != 0])
    if not len(classes):
        return output, confidence
    class_to_column = {int(label): i for i, label in enumerate(classes)}
    scores = np.zeros((len(points), len(classes)), dtype=np.float32)
    for index in range(model.component_count):
        if not np.any(model.labels[index]):
            continue
        covariance = model.covariances[index].astype(np.float64)
        inverse = np.linalg.inv(covariance)
        radius = model.support_sigma * np.sqrt(np.linalg.eigvalsh(covariance)[-1])
        candidates = np.asarray(
            tree.query_ball_point(model.means[index], radius), dtype=np.int64
        )
        if not len(candidates):
            continue
        delta = points[candidates] - model.means[index]
        mahalanobis2 = np.einsum("ni,ij,nj->n", delta, inverse, delta)
        inside = mahalanobis2 <= model.support_sigma ** 2
        candidates, mahalanobis2 = candidates[inside], mahalanobis2[inside]
        spatial = (
            np.exp(-0.5 * mahalanobis2)
            * max(0.0, float(model.occupancy[index]))
        ).astype(np.float32)
        for label, evidence in zip(model.labels[index], model.evidence[index]):
            if not int(label) or evidence <= 0:
                continue
            np.add.at(
                scores[:, class_to_column[int(label)]],
                candidates,
                spatial * float(evidence),
            )
    columns = np.argmax(scores, axis=1)
    confidence = scores[np.arange(len(points)), columns]
    output = classes[columns].astype(np.uint16)
    output[confidence < minimum_score] = 0
    return output, confidence
