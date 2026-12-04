"""Low-dimensional, spatially varying instance responsibility in a Gaussian.

Geometry remains owned by the native occupied GMMap component.  This module
stores only small sufficient statistics and a linear discriminator in the
component's whitened Mahalanobis coordinates.  It deliberately has no semantic
or language-feature API, and rejects free-space components at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np


class ResponsibilityState(IntEnum):
    CONSTANT = 0
    TENTATIVE = 1
    ACTIVE = 2
    SPLIT_RECOMMENDED = 3
    ROLLED_BACK = 4


@dataclass(frozen=True)
class ResponsibilityConfig:
    enabled: bool = False
    maximum_instances: int = 4
    minimum_points_per_instance: int = 16
    minimum_independent_views: int = 3
    minimum_depth_consistency: float = 0.70
    entropy_gate: float = 0.45
    minimum_mode_separation: float = 1.0
    activation_log_bayes_factor: float = 6.0
    split_log_bayes_factor: float = 14.0
    split_mode_separation: float = 2.5
    rollback_contradictions: int = 3
    ridge: float = 1.0e-3
    maximum_linear_norm: float = 6.0
    decode_temperature: float = 1.0
    tentative_minimum_modes: int = 2
    tentative_minimum_independent_views: int = 2

    def __post_init__(self) -> None:
        if self.maximum_instances < 2:
            raise ValueError("responsibility field needs at least two modes")
        if self.minimum_points_per_instance <= 0 or self.minimum_independent_views <= 0:
            raise ValueError("responsibility evidence minima must be positive")
        if not 0.0 <= self.minimum_depth_consistency <= 1.0:
            raise ValueError("depth consistency must be in [0, 1]")
        if not 0.0 <= self.entropy_gate <= 1.0:
            raise ValueError("entropy gate must be in [0, 1]")
        if self.minimum_mode_separation < 0.0 or self.split_mode_separation < 0.0:
            raise ValueError("mode separation must be non-negative")
        if self.activation_log_bayes_factor < 0.0:
            raise ValueError("activation Bayes factor must be non-negative")
        if self.split_log_bayes_factor < self.activation_log_bayes_factor:
            raise ValueError("split evidence cannot be weaker than gate activation")
        if self.rollback_contradictions <= 0 or self.ridge <= 0.0:
            raise ValueError("invalid rollback or ridge configuration")
        if self.maximum_linear_norm <= 0.0 or self.decode_temperature <= 0.0:
            raise ValueError("invalid responsibility decoder scale")
        if not 2 <= self.tentative_minimum_modes <= self.maximum_instances:
            raise ValueError("tentative decode requires two or more local modes")
        if self.tentative_minimum_independent_views <= 0:
            raise ValueError("tentative decode view minimum must be positive")


@dataclass
class _ModeMoments:
    weight: float = 0.0
    count: int = 0
    sum_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float64))
    sum_outer_xyz: np.ndarray = field(
        default_factory=lambda: np.zeros((3, 3), np.float64)
    )
    view_keys: set[int] = field(default_factory=set)
    depth_consistency_sum: float = 0.0

    def add(
        self, points: np.ndarray, weight: float, view_key: int,
        depth_consistency: float,
    ) -> None:
        if len(points) == 0 or weight <= 0.0:
            return
        scaled_weight = float(weight) / len(points)
        self.weight += float(weight)
        self.count += int(len(points))
        self.sum_xyz += np.sum(points, axis=0) * scaled_weight
        self.sum_outer_xyz += points.T @ points * scaled_weight
        self.view_keys.add(int(view_key))
        self.depth_consistency_sum += float(weight) * float(depth_consistency)

    def merge(self, other: "_ModeMoments") -> None:
        self.weight += other.weight
        self.count += other.count
        self.sum_xyz += other.sum_xyz
        self.sum_outer_xyz += other.sum_outer_xyz
        self.view_keys.update(other.view_keys)
        self.depth_consistency_sum += other.depth_consistency_sum


@dataclass
class ComponentResponsibility:
    component_id: int
    mean_xyz: np.ndarray
    covariance_xyz: np.ndarray
    state: ResponsibilityState = ResponsibilityState.CONSTANT
    modes: Dict[int, _ModeMoments] = field(default_factory=dict)
    instance_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    bias: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))
    linear: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float64))
    log_bayes_factor: float = 0.0
    minimum_separation: float = 0.0
    contradictions: int = 0
    revision: int = 0

    def __post_init__(self) -> None:
        self.mean_xyz = np.asarray(self.mean_xyz, dtype=np.float64).reshape(3)
        covariance = np.asarray(self.covariance_xyz, dtype=np.float64).reshape(3, 3)
        self.covariance_xyz = 0.5 * (covariance + covariance.T)

    def whitening(self, ridge: float) -> np.ndarray:
        covariance = self.covariance_xyz + np.eye(3) * float(ridge)
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, float(ridge))
        return (vectors / np.sqrt(values)[None, :]) @ vectors.T

    def decode(
        self, points_xyz: np.ndarray, temperature: float = 1.0,
        ridge: float = 1.0e-3, allow_tentative_linear: bool = False,
    ) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if len(self.instance_ids) == 0:
            return np.empty((len(points), 0), np.float64)
        if (
            not allow_tentative_linear
            and self.state not in (
                ResponsibilityState.ACTIVE,
                ResponsibilityState.SPLIT_RECOMMENDED,
            )
        ):
            logits = np.broadcast_to(self.bias, (len(points), len(self.bias))).copy()
        else:
            whitened = (points - self.mean_xyz) @ self.whitening(ridge).T
            logits = self.bias[None, :] + whitened @ self.linear.T
        logits /= float(temperature)
        logits -= np.max(logits, axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / np.maximum(
            np.sum(probabilities, axis=1, keepdims=True), 1.0e-12
        )


class ResponsibilityField:
    """Deterministic collection of component-local responsibility gates."""

    def __init__(self, config: ResponsibilityConfig = ResponsibilityConfig()) -> None:
        self.config = config
        self._components: Dict[int, ComponentResponsibility] = {}
        self.observations = 0
        self.activations = 0
        self.split_recommendations = 0
        self.rollbacks = 0
        self.lineage_migrations = 0

    @property
    def components(self) -> Mapping[int, ComponentResponsibility]:
        return self._components

    @staticmethod
    def _clean_points(points_xyz: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        return points[np.all(np.isfinite(points), axis=1)]

    def observe(
        self, *, component_id: int, mean_xyz: np.ndarray,
        covariance_xyz: np.ndarray, instance_id: int, points_xyz: np.ndarray,
        view_key: int, depth_consistency: float = 1.0, weight: float = 1.0,
        is_free: bool = False,
    ) -> ResponsibilityState:
        if is_free:
            raise ValueError("free Gaussian cannot carry instance responsibility")
        if not self.config.enabled:
            return ResponsibilityState.CONSTANT
        points = self._clean_points(points_xyz)
        if len(points) == 0 or instance_id <= 0 or weight <= 0.0:
            return ResponsibilityState.CONSTANT
        component_id, instance_id = int(component_id), int(instance_id)
        component = self._components.get(component_id)
        if component is None:
            component = ComponentResponsibility(
                component_id, mean_xyz, covariance_xyz,
                state=ResponsibilityState.TENTATIVE,
            )
            self._components[component_id] = component
        else:
            component.mean_xyz = np.asarray(mean_xyz, np.float64).reshape(3)
            covariance = np.asarray(covariance_xyz, np.float64).reshape(3, 3)
            component.covariance_xyz = 0.5 * (covariance + covariance.T)
        if instance_id not in component.modes:
            if len(component.modes) >= self.config.maximum_instances:
                weakest = min(
                    component.modes,
                    key=lambda key: (component.modes[key].weight, -key),
                )
                if component.modes[weakest].weight >= weight:
                    return component.state
                del component.modes[weakest]
            component.modes[instance_id] = _ModeMoments()
        component.modes[instance_id].add(
            points, float(weight), int(view_key), float(depth_consistency)
        )
        component.revision += 1
        self.observations += 1
        self._fit(component)
        return component.state

    def contradict(self, component_id: int) -> ResponsibilityState:
        component = self._components.get(int(component_id))
        if component is None:
            return ResponsibilityState.CONSTANT
        component.contradictions += 1
        if component.contradictions >= self.config.rollback_contradictions:
            if component.state in (
                ResponsibilityState.ACTIVE, ResponsibilityState.SPLIT_RECOMMENDED
            ):
                self.rollbacks += 1
            component.state = ResponsibilityState.ROLLED_BACK
        return component.state

    @staticmethod
    def _weighted_log_likelihood(
        features: np.ndarray, labels: np.ndarray, weights: np.ndarray,
        bias: np.ndarray, linear: np.ndarray,
    ) -> float:
        logits = bias[None, :] + features @ linear.T
        logits -= np.max(logits, axis=1, keepdims=True)
        log_norm = np.log(np.maximum(np.sum(np.exp(logits), axis=1), 1.0e-300))
        return float(np.sum(weights * (logits[np.arange(len(labels)), labels] - log_norm)))

    def _fit(self, component: ComponentResponsibility) -> None:
        eligible = [
            (instance_id, mode) for instance_id, mode in sorted(component.modes.items())
            if mode.count >= self.config.minimum_points_per_instance and mode.weight > 0.0
        ]
        if not eligible:
            component.instance_ids = np.empty(0, np.uint32)
            component.bias = np.empty(0, np.float64)
            component.linear = np.empty((0, 3), np.float64)
            component.state = ResponsibilityState.TENTATIVE
            return
        instance_ids = np.asarray([item[0] for item in eligible], dtype=np.uint32)
        weights = np.asarray([item[1].weight for item in eligible], dtype=np.float64)
        priors = weights / np.sum(weights)
        component.instance_ids = instance_ids
        component.bias = np.log(np.maximum(priors, 1.0e-12))
        component.linear = np.zeros((len(eligible), 3), np.float64)
        if len(eligible) < 2:
            component.state = ResponsibilityState.TENTATIVE
            return
        entropy = -float(np.sum(priors * np.log(np.maximum(priors, 1.0e-12))))
        entropy /= np.log(len(priors))
        whitening = component.whitening(self.config.ridge)
        means_xyz = np.stack([mode.sum_xyz / mode.weight for _, mode in eligible])
        means_u = (means_xyz - component.mean_xyz) @ whitening.T
        separations = [
            float(np.linalg.norm(means_u[left] - means_u[right]))
            for left in range(len(means_u)) for right in range(left + 1, len(means_u))
        ]
        component.minimum_separation = min(separations, default=0.0)
        linear = means_u.copy()
        norms = np.linalg.norm(linear, axis=1)
        scale = np.minimum(1.0, self.config.maximum_linear_norm / np.maximum(norms, 1.0e-12))
        linear *= scale[:, None]
        bias = np.log(np.maximum(priors, 1.0e-12)) - 0.5 * np.sum(linear * linear, axis=1)

        # Weighted mode centroids are exact sufficient-statistic pseudo samples.
        # This conservative evidence score intentionally penalizes every added
        # linear coefficient (BIC); it cannot activate just because two labels
        # happened to touch one component once.
        labels = np.arange(len(eligible), dtype=np.int64)
        constant_ll = self._weighted_log_likelihood(
            means_u, labels, weights, np.log(np.maximum(priors, 1.0e-12)),
            np.zeros_like(linear),
        )
        linear_ll = self._weighted_log_likelihood(
            means_u, labels, weights, bias, linear,
        )
        effective_samples = max(float(np.sum(weights)), 2.0)
        parameter_penalty = 0.5 * 3 * (len(eligible) - 1) * np.log(effective_samples)
        component.log_bayes_factor = float(linear_ll - constant_ll - parameter_penalty)
        component.bias = bias
        component.linear = linear
        enough_views = all(
            len(mode.view_keys) >= self.config.minimum_independent_views
            and mode.depth_consistency_sum / mode.weight >= self.config.minimum_depth_consistency
            for _, mode in eligible
        )
        old_state = component.state
        if (
            enough_views and entropy >= self.config.entropy_gate
            and component.minimum_separation >= self.config.minimum_mode_separation
            and component.log_bayes_factor >= self.config.activation_log_bayes_factor
        ):
            if (
                component.log_bayes_factor >= self.config.split_log_bayes_factor
                and component.minimum_separation >= self.config.split_mode_separation
            ):
                component.state = ResponsibilityState.SPLIT_RECOMMENDED
            else:
                component.state = ResponsibilityState.ACTIVE
            component.contradictions = 0
        else:
            component.state = ResponsibilityState.TENTATIVE
        if old_state not in (
            ResponsibilityState.ACTIVE, ResponsibilityState.SPLIT_RECOMMENDED
        ) and component.state in (
            ResponsibilityState.ACTIVE, ResponsibilityState.SPLIT_RECOMMENDED
        ):
            self.activations += 1
            self.split_recommendations += int(
                component.state == ResponsibilityState.SPLIT_RECOMMENDED
            )

    def decode(
        self, component_id: int, points_xyz: np.ndarray,
        native_scores: Mapping[int, float], *, active_only: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return labels/scores; constant path is exactly native top-1.

        Ties use the smallest instance ID, matching the backend's deterministic
        ``min((-score, id))`` convention.
        """
        points = self._clean_points(points_xyz)
        if not native_scores:
            return np.zeros(len(points), np.uint32), np.zeros(len(points), np.float32)
        ordered_native = sorted(
            ((int(key), float(value)) for key, value in native_scores.items()),
            key=lambda item: (-item[1], item[0]),
        )
        native_total = sum(max(0.0, value) for _, value in ordered_native)
        native_id, native_weight = ordered_native[0]
        labels = np.full(len(points), native_id, np.uint32)
        scores = np.full(
            len(points), native_weight / max(native_total, 1.0e-12), np.float32
        )
        component = self._components.get(int(component_id))
        if component is None or (
            active_only and component.state not in (
                ResponsibilityState.ACTIVE, ResponsibilityState.SPLIT_RECOMMENDED
            )
        ):
            return labels, scores
        tentative_indices = None
        if not active_only and component.state == ResponsibilityState.TENTATIVE:
            tentative_indices = [
                index
                for index, instance_id in enumerate(component.instance_ids)
                if (
                    len(component.modes[int(instance_id)].view_keys)
                    >= self.config.tentative_minimum_independent_views
                    and component.modes[int(instance_id)].depth_consistency_sum
                    / max(component.modes[int(instance_id)].weight, 1.0e-12)
                    >= self.config.minimum_depth_consistency
                )
            ]
            if len(tentative_indices) < self.config.tentative_minimum_modes:
                return labels, scores
        probabilities = component.decode(
            points, self.config.decode_temperature, self.config.ridge,
            allow_tentative_linear=not active_only,
        )
        if probabilities.shape[1] == 0:
            return labels, scores
        instance_ids = component.instance_ids
        if tentative_indices is not None:
            probabilities = probabilities[:, tentative_indices]
            probabilities /= np.maximum(
                np.sum(probabilities, axis=1, keepdims=True), 1.0e-12
            )
            instance_ids = instance_ids[tentative_indices]
        winners = np.argmax(probabilities, axis=1)
        labels = instance_ids[winners].astype(np.uint32, copy=False)
        scores = probabilities[np.arange(len(points)), winners].astype(np.float32)
        return labels, scores

    def migrate_lineage(
        self, result_id: int, source_ids: Sequence[int], *, mean_xyz=None,
        covariance_xyz=None, removed: bool = False,
    ) -> None:
        sources = sorted({int(value) for value in source_ids if int(value)})
        retained = [self._components.pop(value) for value in sources if value in self._components]
        if not retained:
            return
        self.lineage_migrations += 1
        if removed or not int(result_id):
            return
        result_id = int(result_id)
        target = self._components.pop(result_id, None)
        if target is not None:
            retained.append(target)
        reference = retained[0]
        merged = ComponentResponsibility(
            result_id,
            reference.mean_xyz if mean_xyz is None else mean_xyz,
            reference.covariance_xyz if covariance_xyz is None else covariance_xyz,
            state=ResponsibilityState.TENTATIVE,
        )
        for component in retained:
            for instance_id, mode in component.modes.items():
                merged.modes.setdefault(instance_id, _ModeMoments()).merge(mode)
        merged.revision = max(item.revision for item in retained) + 1
        self._components[result_id] = merged
        self._fit(merged)

    def merge_instances(self, source_id: int, target_id: int) -> None:
        source_id, target_id = int(source_id), int(target_id)
        if source_id == target_id:
            return
        for component in self._components.values():
            source = component.modes.pop(source_id, None)
            if source is not None:
                component.modes.setdefault(target_id, _ModeMoments()).merge(source)
                component.revision += 1
                self._fit(component)

    def split_modes(
        self, component_id: int, covariance_floor: float,
        maximum_sigma: float,
    ) -> Tuple[Tuple[int, np.ndarray, np.ndarray, int, float], ...]:
        """Return auditable native-child proposals for a decisive local field."""
        component = self._components.get(int(component_id))
        if component is None or component.state != ResponsibilityState.SPLIT_RECOMMENDED:
            return ()
        records = []
        for instance_id, mode in sorted(component.modes.items()):
            if mode.count < self.config.minimum_points_per_instance or mode.weight <= 0.0:
                continue
            mean = mode.sum_xyz / mode.weight
            covariance = mode.sum_outer_xyz / mode.weight - np.outer(mean, mean)
            covariance = 0.5 * (covariance + covariance.T)
            values, vectors = np.linalg.eigh(covariance)
            values = np.clip(
                values, float(covariance_floor), float(maximum_sigma) ** 2
            )
            covariance = (vectors * values) @ vectors.T
            records.append((
                int(instance_id), mean, covariance, int(mode.count),
                float(np.log1p(mode.weight)),
            ))
        return tuple(records)

    def statistics(self) -> Dict[str, int]:
        states = {state: 0 for state in ResponsibilityState}
        for component in self._components.values():
            states[component.state] += 1
        return {
            "responsibility_components": len(self._components),
            "responsibility_active": states[ResponsibilityState.ACTIVE],
            "responsibility_split_recommended": states[ResponsibilityState.SPLIT_RECOMMENDED],
            "responsibility_tentative": states[ResponsibilityState.TENTATIVE],
            "responsibility_rolled_back": states[ResponsibilityState.ROLLED_BACK],
            "responsibility_observations": self.observations,
            "responsibility_activations": self.activations,
            "responsibility_rollbacks": self.rollbacks,
            "responsibility_lineage_migrations": self.lineage_migrations,
        }

    def byte_accounting(self) -> int:
        total = 0
        for component in self._components.values():
            total += 8 + 3 * 8 + 9 * 8 + 4 * 8
            total += component.instance_ids.nbytes + component.bias.nbytes + component.linear.nbytes
            for mode in component.modes.values():
                total += 4 * 8 + 3 * 8 + 9 * 8 + len(mode.view_keys) * 8
        return int(total)

    def to_arrays(self) -> Dict[str, np.ndarray]:
        components = [self._components[key] for key in sorted(self._components)]
        mode_offsets = [0]
        mode_ids = []
        mode_weights = []
        mode_counts = []
        mode_sums = []
        mode_outers = []
        mode_depth_sums = []
        view_offsets = [0]
        view_keys = []
        for component in components:
            for instance_id, mode in sorted(component.modes.items()):
                mode_ids.append(instance_id)
                mode_weights.append(mode.weight)
                mode_counts.append(mode.count)
                mode_sums.append(mode.sum_xyz)
                mode_outers.append(mode.sum_outer_xyz)
                mode_depth_sums.append(mode.depth_consistency_sum)
                keys = sorted(mode.view_keys)
                view_keys.extend(keys)
                view_offsets.append(len(view_keys))
            mode_offsets.append(len(mode_ids))
        return {
            "responsibility_component_ids": np.asarray(
                [item.component_id for item in components], np.uint64
            ),
            "responsibility_means": np.asarray(
                [item.mean_xyz for item in components], np.float64
            ).reshape(-1, 3),
            "responsibility_covariances": np.asarray(
                [item.covariance_xyz for item in components], np.float64
            ).reshape(-1, 3, 3),
            "responsibility_states": np.asarray(
                [int(item.state) for item in components], np.uint8
            ),
            "responsibility_revisions": np.asarray(
                [item.revision for item in components], np.uint32
            ),
            "responsibility_contradictions": np.asarray(
                [item.contradictions for item in components], np.uint32
            ),
            "responsibility_mode_offsets": np.asarray(mode_offsets, np.uint64),
            "responsibility_mode_instance_ids": np.asarray(mode_ids, np.uint32),
            "responsibility_mode_weights": np.asarray(mode_weights, np.float64),
            "responsibility_mode_counts": np.asarray(mode_counts, np.uint64),
            "responsibility_mode_sums": np.asarray(mode_sums, np.float64).reshape(-1, 3),
            "responsibility_mode_outers": np.asarray(
                mode_outers, np.float64
            ).reshape(-1, 3, 3),
            "responsibility_mode_depth_sums": np.asarray(
                mode_depth_sums, np.float64
            ),
            "responsibility_view_offsets": np.asarray(view_offsets, np.uint64),
            "responsibility_view_keys": np.asarray(view_keys, np.int64),
        }

    def load_arrays(self, table: Mapping[str, np.ndarray]) -> None:
        required = (
            "responsibility_component_ids", "responsibility_means",
            "responsibility_covariances", "responsibility_states",
            "responsibility_revisions", "responsibility_contradictions",
            "responsibility_mode_offsets", "responsibility_mode_instance_ids",
            "responsibility_mode_weights", "responsibility_mode_counts",
            "responsibility_mode_sums", "responsibility_mode_outers",
            "responsibility_mode_depth_sums", "responsibility_view_offsets",
            "responsibility_view_keys",
        )
        if not all(key in table for key in required):
            return
        component_ids = np.asarray(table[required[0]], np.uint64)
        means = np.asarray(table[required[1]], np.float64).reshape(-1, 3)
        covariances = np.asarray(table[required[2]], np.float64).reshape(-1, 3, 3)
        states = np.asarray(table[required[3]], np.uint8)
        revisions = np.asarray(table[required[4]], np.uint32)
        contradictions = np.asarray(table[required[5]], np.uint32)
        mode_offsets = np.asarray(table[required[6]], np.uint64)
        instance_ids = np.asarray(table[required[7]], np.uint32)
        weights = np.asarray(table[required[8]], np.float64)
        counts = np.asarray(table[required[9]], np.uint64)
        sums = np.asarray(table[required[10]], np.float64).reshape(-1, 3)
        outers = np.asarray(table[required[11]], np.float64).reshape(-1, 3, 3)
        depth_sums = np.asarray(table[required[12]], np.float64)
        view_offsets = np.asarray(table[required[13]], np.uint64)
        view_keys = np.asarray(table[required[14]], np.int64)
        if not (
            len(component_ids) == len(means) == len(covariances) == len(states)
            == len(revisions) == len(contradictions)
            and len(mode_offsets) == len(component_ids) + 1
            and len(view_offsets) == len(instance_ids) + 1
            and len(instance_ids) == len(weights) == len(counts) == len(sums)
            == len(outers) == len(depth_sums)
        ):
            raise ValueError("serialized responsibility arrays differ in length")
        self._components.clear()
        for index, component_id in enumerate(component_ids):
            state_value = int(states[index])
            if state_value not in {int(item) for item in ResponsibilityState}:
                raise ValueError("invalid serialized responsibility state")
            component = ComponentResponsibility(
                int(component_id), means[index], covariances[index],
                state=ResponsibilityState(state_value),
                revision=int(revisions[index]),
                contradictions=int(contradictions[index]),
            )
            for mode_index in range(
                int(mode_offsets[index]), int(mode_offsets[index + 1])
            ):
                mode = _ModeMoments(
                    weight=float(weights[mode_index]),
                    count=int(counts[mode_index]),
                    sum_xyz=sums[mode_index].copy(),
                    sum_outer_xyz=outers[mode_index].copy(),
                    view_keys=set(
                        int(value) for value in view_keys[
                            int(view_offsets[mode_index]):int(view_offsets[mode_index + 1])
                        ]
                    ),
                    depth_consistency_sum=float(depth_sums[mode_index]),
                )
                component.modes[int(instance_ids[mode_index])] = mode
            serialized_state = component.state
            self._fit(component)
            component.state = serialized_state
            self._components[int(component_id)] = component
