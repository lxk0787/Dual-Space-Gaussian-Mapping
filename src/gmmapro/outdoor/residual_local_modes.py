"""Residual-only metric sampling of persisted outdoor local semantic modes.

The persisted native ellipsoids, sparse semantic table and local-mode moments
are sufficient to reconstruct the v34 local-mode eligibility path.  This
module deliberately leaves all evidence weights, graph refinement, mode
activation gates, class competition and 2-sigma support unchanged.  The v38
surface changes only the historical per-axis sampling cap.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from scipy.spatial import cKDTree

from .semantic_map import GaussianSemanticConfig


def _arrays(payload: Mapping[str, np.ndarray], names: tuple[str, ...]) -> dict:
    missing = [name for name in names if name not in payload]
    if missing:
        raise ValueError("missing persisted arrays: " + ", ".join(missing))
    return {name: np.asarray(payload[name]) for name in names}


def _covariances(upper: np.ndarray) -> np.ndarray:
    upper = np.asarray(upper, np.float64)
    if upper.ndim != 2 or upper.shape[1] != 6 or not np.all(np.isfinite(upper)):
        raise ValueError("covariance_upper must be finite Nx6")
    result = np.zeros((len(upper), 3, 3), np.float64)
    result[:, 0, 0] = upper[:, 0]
    result[:, 0, 1] = result[:, 1, 0] = upper[:, 1]
    result[:, 0, 2] = result[:, 2, 0] = upper[:, 2]
    result[:, 1, 1] = upper[:, 3]
    result[:, 1, 2] = result[:, 2, 1] = upper[:, 4]
    result[:, 2, 2] = upper[:, 5]
    return result


def _semantic_tables(table: Mapping[str, np.ndarray]) -> dict[int, dict[int, float]]:
    arrays = _arrays(table, ("component_ids", "class_ids", "weights"))
    component_ids = arrays["component_ids"]
    class_ids = arrays["class_ids"]
    weights = arrays["weights"]
    if component_ids.ndim != 1 or not (component_ids.shape == class_ids.shape == weights.shape):
        raise ValueError("semantic table arrays must align")
    if (
        component_ids.dtype.kind not in "iu"
        or class_ids.dtype.kind not in "iu"
        or np.any(component_ids <= 0)
        or np.any(class_ids <= 0)
        or np.any(class_ids > 65535)
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0)
    ):
        raise ValueError("invalid semantic table")
    result: dict[int, dict[int, float]] = {}
    seen = set()
    for component_id, class_id, weight in zip(component_ids, class_ids, weights):
        key = (int(component_id), int(class_id))
        if key in seen:
            raise ValueError("duplicate component/class semantic entry")
        seen.add(key)
        result.setdefault(key[0], {})[key[1]] = float(weight)
    return result


def _committed_mode_ids(regions: Mapping[str, np.ndarray] | None, config) -> set[int]:
    if not config.semantic_region_prototypes:
        return set()
    if regions is None:
        raise ValueError("persisted semantic_regions are required for region-aware eligibility")
    data = _arrays(regions, ("committed", "mode_offsets", "mode_ids"))
    committed, offsets, ids = data["committed"], data["mode_offsets"], data["mode_ids"]
    if (committed.ndim != 1 or committed.dtype.kind != "b" or ids.ndim != 1
            or ids.dtype.kind not in "iu" or offsets.dtype.kind not in "iu"
            or offsets.shape != (len(committed) + 1,) or offsets[0] != 0
            or offsets[-1] != len(ids) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("invalid persisted region membership")
    return {int(mode_id) for i in np.flatnonzero(committed)
            for mode_id in ids[int(offsets[i]):int(offsets[i + 1])]}


def _occupied_geometry(ellipsoids: Mapping[str, np.ndarray]) -> dict:
    arrays = _arrays(
        ellipsoids,
        ("component_ids", "means", "covariances", "is_free", "semantic_labels"),
    )
    ids = arrays["component_ids"]
    means = np.asarray(arrays["means"], np.float64)
    covariances = np.asarray(arrays["covariances"], np.float64)
    free = arrays["is_free"]
    labels = arrays["semantic_labels"]
    n = len(ids)
    if (
        ids.shape != (n,)
        or means.shape != (n, 3)
        or covariances.shape != (n, 3, 3)
        or free.shape != (n,)
        or labels.shape != (n,)
        or ids.dtype.kind not in "iu"
        or np.any(ids <= 0)
        or len(np.unique(ids)) != n
        or free.dtype.kind != "b"
        or labels.dtype.kind not in "iu"
        or np.any(labels[free] != 0)
        or not np.all(np.isfinite(means))
        or not np.all(np.isfinite(covariances))
    ):
        raise ValueError("invalid frozen native ellipsoids")
    occupied = np.flatnonzero(~free)
    return {
        "ids": ids[occupied].astype(np.uint64, copy=False),
        "means": means[occupied],
        "covariances": covariances[occupied],
    }


def _globally_balanced(
    evidence: Mapping[int, Mapping[int, float]], config: GaussianSemanticConfig
) -> dict[int, dict[int, float]]:
    if config.semantic_global_balance_power <= 0.0 or not evidence:
        return {key: dict(value) for key, value in evidence.items()}
    class_mass: dict[int, float] = {}
    for table in evidence.values():
        for class_id, value in table.items():
            if class_id > 0 and value > 0.0:
                class_mass[class_id] = class_mass.get(class_id, 0.0) + value
    if not class_mass:
        return {key: dict(value) for key, value in evidence.items()}
    reference = float(np.median(np.asarray(list(class_mass.values()), np.float64)))
    gains = {
        class_id: float(
            np.clip(
                (reference / max(value, 1.0e-12))
                ** config.semantic_global_balance_power,
                1.0 / config.semantic_global_balance_max_gain,
                config.semantic_global_balance_max_gain,
            )
        )
        for class_id, value in class_mass.items()
    }
    return {
        component_id: {
            class_id: float(value * gains.get(class_id, 1.0))
            for class_id, value in table.items()
        }
        for component_id, table in evidence.items()
    }


def _view_adjusted(
    evidence: Mapping[int, Mapping[int, float]],
    parent_ids: np.ndarray,
    class_ids: np.ndarray,
    states: np.ndarray,
    view_masks: np.ndarray,
    config: GaussianSemanticConfig,
) -> dict[int, dict[int, float]]:
    power = config.semantic_view_consensus_power
    if power <= 0.0 or not evidence:
        return {key: dict(value) for key, value in evidence.items()}
    masks: dict[int, dict[int, int]] = {}
    for parent_id, class_id, state, view_mask in zip(
        parent_ids, class_ids, states, view_masks
    ):
        if int(state) != 1:
            continue
        table = masks.setdefault(int(parent_id), {})
        table[int(class_id)] = table.get(int(class_id), 0) | int(view_mask)
    adjusted = {}
    for component_id, table in evidence.items():
        counts = {
            class_id: max(
                bin(masks.get(component_id, {}).get(class_id, 0)).count("1"), 1
            )
            for class_id in table
        }
        maximum = max(counts.values(), default=1)
        adjusted[component_id] = {
            class_id: float(value * (counts[class_id] / maximum) ** power)
            for class_id, value in table.items()
        }
    return adjusted


def _context_evidence(
    geometry: Mapping[str, np.ndarray],
    evidence: Mapping[int, Mapping[int, float]],
    config: GaussianSemanticConfig,
) -> dict[int, dict[int, float]]:
    if not config.semantic_graph_refinement or len(geometry["ids"]) < 2:
        return {key: dict(value) for key, value in evidence.items()}
    order = np.argsort(geometry["ids"], kind="stable")
    component_ids = geometry["ids"][order]
    means = geometry["means"][order]
    covariance = geometry["covariances"][order]
    class_count = 1 + max(
        (
            class_id
            for component_id in component_ids
            for class_id in evidence.get(int(component_id), {})
        ),
        default=0,
    )
    if class_count <= 1:
        return {key: dict(value) for key, value in evidence.items()}
    probabilities = np.zeros((len(order), class_count), np.float64)
    totals = np.zeros(len(order), np.float64)
    for index, component_id in enumerate(component_ids):
        table = evidence.get(int(component_id), {})
        totals[index] = sum(table.values())
        if totals[index] > 0.0:
            for class_id, value in table.items():
                probabilities[index, class_id] = value / totals[index]
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, config.covariance_regularizer)
    normals = vectors[:, :, 0]
    k = min(config.graph_neighbors + 1, len(order))
    neighbors = cKDTree(means).query(means, k=k)[1]
    if k == 1:
        neighbors = neighbors[:, None]
    candidates = set()
    for first in range(len(order)):
        for second in np.atleast_1d(neighbors[first]):
            second = int(second)
            if first != second:
                candidates.add((min(first, second), max(first, second)))
    adjacency: list[list[tuple[int, float]]] = [[] for _ in order]
    for first, second in sorted(candidates):
        if totals[first] <= 0.0 or totals[second] <= 0.0:
            continue
        delta = means[second] - means[first]
        distance = float(np.linalg.norm(delta))
        direction = (
            np.zeros(3, np.float64) if distance <= 1.0e-12 else delta / distance
        )
        first_radius = float(
            np.sqrt(max(direction @ covariance[first] @ direction, 0.0))
        )
        second_radius = float(
            np.sqrt(max(direction @ covariance[second] @ direction, 0.0))
        )
        if distance > (
            config.graph_support_scale * (first_radius + second_radius)
            + config.graph_max_plane_gap_m
        ):
            continue
        alignment = abs(float(normals[first] @ normals[second]))
        if alignment < config.graph_normal_cosine:
            continue
        plane_gap = max(
            abs(float(delta @ normals[first])), abs(float(delta @ normals[second]))
        )
        thickness = np.sqrt(values[first, 0]) + np.sqrt(values[second, 0])
        if plane_gap > (
            config.graph_max_plane_gap_m + config.graph_support_scale * thickness
        ):
            continue
        normalized = distance / max(first_radius + second_radius, 1.0e-6)
        weight = float(np.exp(-0.5 * normalized * normalized) * alignment)
        adjacency[first].append((second, weight))
        adjacency[second].append((first, weight))
    for _ in range(config.graph_iterations):
        updated = probabilities.copy()
        sorted_probability = np.sort(probabilities, axis=1)
        margin = sorted_probability[:, -1] - (
            sorted_probability[:, -2] if class_count > 1 else 0.0
        )
        confidence = np.maximum(margin, 0.0) ** config.graph_confidence_power
        for index, items in enumerate(adjacency):
            if not items or totals[index] <= 0.0:
                continue
            indices = np.asarray([item[0] for item in items], np.int64)
            weights = np.asarray([item[1] for item in items], np.float64)
            weights *= np.maximum(confidence[indices], 0.05)
            denominator = float(weights.sum())
            if denominator <= 0.0:
                continue
            message = np.sum(probabilities[indices] * weights[:, None], axis=0)
            message /= denominator
            alpha = config.graph_alpha * (1.0 - confidence[index])
            updated[index] = (1.0 - alpha) * probabilities[index] + alpha * message
            updated[index] /= max(updated[index].sum(), 1.0e-12)
        probabilities = updated
    result = {}
    for index, component_id in enumerate(component_ids):
        if totals[index] <= 0.0:
            continue
        classes = sorted(
            (
                class_id
                for class_id in range(1, class_count)
                if probabilities[index, class_id] > 0.0
            ),
            key=lambda class_id: (-probabilities[index, class_id], class_id),
        )[: config.top_k_classes]
        result[int(component_id)] = {
            class_id: float(probabilities[index, class_id]) for class_id in classes
        }
    return result


def _mode_eligible(
    row: int,
    dominant_class: int,
    class_ids: np.ndarray,
    weights: np.ndarray,
    observations: np.ndarray,
    covariance: np.ndarray,
    config: GaussianSemanticConfig,
) -> bool:
    if int(class_ids[row]) == dominant_class:
        return int(observations[row]) >= config.mode_surface_min_observations
    if int(observations[row]) >= config.mode_surface_minority_min_observations:
        return True
    if not config.mode_surface_adaptive_minority or int(observations[row]) <= 0:
        return False
    if float(weights[row]) / int(observations[row]) < (
        config.mode_surface_minority_min_mean_weight
    ):
        return False
    values = np.maximum(np.linalg.eigvalsh(covariance[row])[-2:], 0.0)
    area = (
        np.pi
        * config.surface_extent_sigma**2
        * float(np.sqrt(values[0] * values[1]))
    )
    return area <= config.mode_surface_minority_max_area_m2


def _hellinger_squared(
    first: int,
    second: int,
    centers: np.ndarray,
    covariance: np.ndarray,
    config: GaussianSemanticConfig,
) -> float:
    floor = config.mode_covariance_floor_m**2
    first_covariance = covariance[first] + np.eye(3) * floor
    second_covariance = covariance[second] + np.eye(3) * floor
    mean_covariance = 0.5 * (first_covariance + second_covariance)
    delta = centers[first] - centers[second]
    first_sign, first_logdet = np.linalg.slogdet(first_covariance)
    second_sign, second_logdet = np.linalg.slogdet(second_covariance)
    mean_sign, mean_logdet = np.linalg.slogdet(mean_covariance)
    if min(first_sign, second_sign, mean_sign) <= 0:
        return 1.0
    distance = 0.125 * float(
        delta @ np.linalg.solve(mean_covariance, delta)
    ) + 0.5 * float(mean_logdet - 0.5 * (first_logdet + second_logdet))
    return float(np.clip(1.0 - np.exp(-max(distance, 0.0)), 0.0, 1.0))


def _consensus_classes(
    rows: list[int],
    mode_ids: np.ndarray,
    parent_ids: np.ndarray,
    class_ids: np.ndarray,
    weights: np.ndarray,
    observations: np.ndarray,
    view_masks: np.ndarray,
    centers: np.ndarray,
    covariance: np.ndarray,
    config: GaussianSemanticConfig,
) -> dict[int, int]:
    result = {row: int(class_ids[row]) for row in rows}
    if not config.mode_conflict_consensus_enabled or len(rows) < 2:
        return result
    by_parent: dict[int, list[int]] = {}
    for row in rows:
        by_parent.setdefault(int(parent_ids[row]), []).append(row)
    for parent_id in sorted(by_parent):
        parent_rows = sorted(by_parent[parent_id], key=lambda row: int(mode_ids[row]))
        if len(parent_rows) < 2:
            continue
        tree = cKDTree(centers[parent_rows])
        for local_index, row in enumerate(parent_rows):
            candidate_rows = []
            for candidate_index in sorted(
                tree.query_ball_point(
                    centers[row], config.mode_conflict_consensus_radius_m
                )
            ):
                candidate = parent_rows[int(candidate_index)]
                if _hellinger_squared(
                    row, candidate, centers, covariance, config
                ) <= config.mode_conflict_consensus_hellinger_max:
                    candidate_rows.append(candidate)
            scores: dict[int, float] = {}
            masks: dict[int, int] = {}
            for candidate in candidate_rows:
                class_id = int(class_ids[candidate])
                observation_count = max(int(observations[candidate]), 1)
                effective_weight = float(
                    weights[candidate]
                    * observation_count ** (config.mode_prior_observation_power - 1.0)
                )
                scores[class_id] = scores.get(class_id, 0.0) + effective_weight
                masks[class_id] = masks.get(class_id, 0) | int(view_masks[candidate])
            if not scores:
                continue
            winner = min(scores, key=lambda key: (-scores[key], key))
            if winner == int(class_ids[row]):
                continue
            if bin(masks[winner]).count("1") < (
                config.mode_conflict_consensus_min_view_bins
            ):
                continue
            own_score = scores.get(int(class_ids[row]), 0.0)
            if scores[winner] < (
                config.mode_conflict_consensus_min_ratio * max(own_score, 1.0e-12)
            ):
                continue
            result[row] = winner
    return result


def _sample_mode(
    center: np.ndarray,
    mode_covariance: np.ndarray,
    parent_covariance: np.ndarray,
    config: GaussianSemanticConfig,
    max_samples_per_mode: int,
    axis_cap: int | None,
) -> np.ndarray:
    parent_values, parent_vectors = np.linalg.eigh(parent_covariance)
    parent_order = np.argsort(parent_values)[::-1]
    if config.surface_orientation_source in {"local_mode", "semantic_mode"}:
        values, vectors = np.linalg.eigh(mode_covariance)
        order = np.argsort(values)[::-1]
        axes = vectors[:, order[:2]]
        projected = np.maximum(values[order[:2]], 0.0)
    else:
        axes = parent_vectors[:, parent_order[:2]]
        maximum = np.maximum(parent_values[parent_order[:2]], 0.0)
        projected = np.asarray(
            [axes[:, axis] @ mode_covariance @ axes[:, axis] for axis in range(2)]
        )
        projected = np.minimum(np.maximum(projected, 0.0), maximum)
    radii = config.surface_extent_sigma * np.sqrt(projected)
    counts = [
        max(1, int(math.ceil(2.0 * radius / config.surface_sample_spacing_m)) + 1)
        for radius in radii
    ]
    if axis_cap is not None:
        counts = [min(axis_cap, count) for count in counts]
    if counts[0] * counts[1] + 1 > max_samples_per_mode:
        raise ValueError("residual local-mode sample guard exceeded")
    coordinates = [
        np.asarray([0.0]) if count == 1 else np.linspace(-radius, radius, count)
        for count, radius in zip(counts, radii)
    ]
    grid_u, grid_v = np.meshgrid(*coordinates, indexing="ij")
    offsets = np.stack((grid_u.reshape(-1), grid_v.reshape(-1)), axis=1)
    normalized = np.zeros_like(offsets)
    for axis, radius in enumerate(radii):
        if radius > 1.0e-12:
            normalized[:, axis] = offsets[:, axis] / radius
    offsets = offsets[
        np.sum(normalized * normalized, axis=1) <= 1.0 + 1.0e-12
    ]
    if not np.any(np.all(np.isclose(offsets, 0.0), axis=1)):
        offsets = np.concatenate((np.zeros((1, 2)), offsets), axis=0)
    return center[None] + offsets @ axes.T


def _build(
    ellipsoids: Mapping[str, np.ndarray],
    semantic_table: Mapping[str, np.ndarray],
    local_modes: Mapping[str, np.ndarray],
    *,
    config: GaussianSemanticConfig,
    max_samples_per_mode: int,
    axis_cap: int | None,
    regions: Mapping[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    if not isinstance(config, GaussianSemanticConfig):
        raise TypeError("config must be GaussianSemanticConfig")
    if not config.adaptive_spatial_modes:
        raise ValueError("residual local-mode export requires adaptive_spatial_modes")
    if config.surface_decode_strategy != "class_modes":
        raise ValueError("v38 requires the frozen class_modes decode strategy")
    if config.semantic_cosine_prototype_blend != 0.0:
        raise ValueError("persisted cosine prototypes are required for nonzero blend")
    if max_samples_per_mode < 1:
        raise ValueError("max_samples_per_mode must be positive")
    geometry = _occupied_geometry(ellipsoids)
    raw_evidence = _semantic_tables(semantic_table)
    committed_modes = _committed_mode_ids(regions, config)
    mode = _arrays(
        local_modes,
        (
            "mode_ids", "parent_component_ids", "class_ids", "weights",
            "spatial_mode_means", "spatial_mode_covariance_upper",
            "observations", "view_masks", "states",
        ),
    )
    n = len(mode["mode_ids"])
    if mode["mode_ids"].shape != (n,) or any(
        mode[name].shape != (n,)
        for name in (
            "parent_component_ids", "class_ids", "weights", "observations",
            "view_masks", "states",
        )
    ) or mode["spatial_mode_means"].shape != (n, 3):
        raise ValueError("persisted local-mode arrays must align")
    if (
        mode["mode_ids"].dtype.kind not in "iu"
        or mode["parent_component_ids"].dtype.kind not in "iu"
        or mode["class_ids"].dtype.kind not in "iu"
        or len(np.unique(mode["mode_ids"])) != n
        or np.any(mode["mode_ids"] <= 0)
        or np.any(mode["parent_component_ids"] <= 0)
        or np.any(mode["class_ids"] <= 0)
        or np.any(mode["class_ids"] > 65535)
        or mode["observations"].dtype.kind not in "iu"
        or mode["view_masks"].dtype.kind not in "iu"
        or mode["states"].dtype.kind not in "iu"
        or np.any(mode["observations"] < 0)
        or np.any(mode["view_masks"] < 0)
        or np.any(mode["states"] < 0)
        or not np.all(np.isfinite(mode["weights"]))
        or np.any(mode["weights"] <= 0)
        or not np.all(np.isfinite(mode["spatial_mode_means"]))
        or np.any(mode["states"] > 2)
    ):
        raise ValueError("invalid persisted local modes")
    covariance = _covariances(mode["spatial_mode_covariance_upper"])
    evidence = _view_adjusted(
        raw_evidence,
        mode["parent_component_ids"], mode["class_ids"], mode["states"],
        mode["view_masks"], config,
    )
    evidence = _globally_balanced(evidence, config)
    evidence = _context_evidence(geometry, evidence, config)
    geometry_by_id = {
        int(component_id): row for row, component_id in enumerate(geometry["ids"])
    }
    eligible_groups = {}
    for row in np.argsort(mode["mode_ids"], kind="stable"):
        if int(mode["states"][row]) != 1:
            continue
        parent_id = int(mode["parent_component_ids"][row])
        parent_row = geometry_by_id.get(parent_id)
        table = evidence.get(parent_id, {})
        if parent_row is None or not table:
            continue
        dominant = min(table, key=lambda key: (-table[key], key))
        if not _mode_eligible(
            int(row), dominant, mode["class_ids"], mode["weights"],
            mode["observations"], covariance, config,
        ):
            continue
        eligible_groups.setdefault((parent_id, int(mode["class_ids"][row])), []).append(int(row))
    # Native surface() computes conflict consensus before the parent-ratio
    # export gate. A committed region can preserve a whole eligible class
    # group; filtering before consensus or ignoring region membership differs.
    consensus_rows = sorted((row for rows in eligible_groups.values() for row in rows),
                            key=lambda row: int(mode["mode_ids"][row]))
    decoded = _consensus_classes(
        consensus_rows,
        mode["mode_ids"], mode["parent_component_ids"], mode["class_ids"],
        mode["weights"], mode["observations"], mode["view_masks"],
        np.asarray(mode["spatial_mode_means"], np.float64), covariance, config,
    )
    eligible_rows = []
    for (parent_id, class_id), rows in sorted(eligible_groups.items()):
        table = evidence[parent_id]
        total = max(sum(table.values()), 1.0e-12)
        dominant = min(table, key=lambda key: (-table[key], key))
        if (class_id == dominant or table.get(class_id, 0.) / total >= config.mode_surface_min_parent_evidence
                or any(int(mode["mode_ids"][row]) in committed_modes for row in rows)):
            eligible_rows.extend(row for row in rows if class_id in table
                                 or int(mode["mode_ids"][row]) in committed_modes)
    eligible_rows.sort(key=lambda row: int(mode["mode_ids"][row]))
    points, labels, parents, mode_ids = [], [], [], []
    for row in eligible_rows:
        parent_id = int(mode["parent_component_ids"][row])
        parent_row = geometry_by_id[parent_id]
        xyz = _sample_mode(
            np.asarray(mode["spatial_mode_means"][row], np.float64),
            covariance[row], geometry["covariances"][parent_row], config,
            max_samples_per_mode, axis_cap,
        )
        points.append(xyz.astype(np.float32))
        labels.append(np.full(len(xyz), decoded[row], np.uint16))
        parents.append(np.full(len(xyz), parent_id, np.uint64))
        mode_ids.append(np.full(len(xyz), mode["mode_ids"][row], np.uint64))
    return {
        "xyz": np.concatenate(points) if points else np.empty((0, 3), np.float32),
        "labels": np.concatenate(labels) if labels else np.empty(0, np.uint16),
        "component_ids": (
            np.concatenate(parents) if parents else np.empty(0, np.uint64)
        ),
        "mode_ids": np.concatenate(mode_ids) if mode_ids else np.empty(0, np.uint64),
    }


def reproduce_capped_local_mode_surface(
    ellipsoids: Mapping[str, np.ndarray],
    semantic_table: Mapping[str, np.ndarray],
    local_modes: Mapping[str, np.ndarray],
    *,
    config: GaussianSemanticConfig,
    max_samples_per_mode: int = 1_000_000,
    regions: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Audit helper reproducing the frozen per-axis cap exactly."""
    return _build(
        ellipsoids, semantic_table, local_modes, config=config,
        max_samples_per_mode=max_samples_per_mode,
        axis_cap=max(1, int(np.sqrt(config.surface_max_samples_per_mode))),
        regions=regions,
    )


def build_residual_local_mode_surface(
    ellipsoids: Mapping[str, np.ndarray],
    semantic_table: Mapping[str, np.ndarray],
    local_modes: Mapping[str, np.ndarray],
    *,
    config: GaussianSemanticConfig,
    max_samples_per_mode: int = 1_000_000,
    regions: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Build the uncapped v38 surface without creating semantic evidence."""
    return _build(
        ellipsoids, semantic_table, local_modes, config=config,
        max_samples_per_mode=max_samples_per_mode, axis_cap=None, regions=regions,
    )
