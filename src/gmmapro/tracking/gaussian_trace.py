"""Bounded cross-view instance distributions for occupied Gaussians.

The trace is an identity cue, not an instance-label store.  It accumulates the
fractional contribution of an occupied component to category-agnostic entities
over a short causal window.  Components claimed by multiple entities/tracks are
down-weighted when forming TrackFirst component histograms, so one large
anisotropic Gaussian cannot manufacture strong positive merge evidence.

No appearance or language feature is stored here.  Callers must only provide
occupied component IDs; free-space components are deliberately outside the API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class GaussianInstanceTraceConfig:
    enabled: bool = False
    window: int = 5
    purity_exponent: float = 1.0
    maximum_instances: int = 4

    def __post_init__(self) -> None:
        if self.window <= 0:
            raise ValueError("Gaussian instance trace window must be positive")
        if self.purity_exponent <= 0.0:
            raise ValueError("Gaussian instance trace purity exponent must be positive")
        if self.maximum_instances <= 0:
            raise ValueError("Gaussian instance trace top-k must be positive")


class GaussianInstanceTrace:
    """Causal per-component, per-view sparse instance distributions."""

    def __init__(self, config: GaussianInstanceTraceConfig | None = None) -> None:
        self.config = config or GaussianInstanceTraceConfig()
        # component_id -> [(frame_id, {instance_id: fractional responsibility})]
        self._history: Dict[int, list[Tuple[int, Dict[int, float]]]] = {}
        self.frames = 0
        self.component_observations = 0
        self.conditioned_components = 0
        self.ambiguous_components = 0
        self.zeroed_components = 0
        self.lineage_migrations = 0
        self.lineage_removals = 0
        self.instance_merges = 0
        self.instance_withdrawals = 0
        self.last_current_purity: Dict[int, float] = {}
        self.last_historical_purity: Dict[int, float] = {}

    def _normalized(self, values: Mapping[int, float]) -> Dict[int, float]:
        positive = {
            int(key): max(0.0, float(value))
            for key, value in values.items()
            if int(key) > 0 and float(value) > 0.0
        }
        ordered = sorted(
            positive.items(), key=lambda item: (-item[1], item[0])
        )[: self.config.maximum_instances]
        positive = dict(ordered)
        total = float(sum(positive.values()))
        if total <= 0.0:
            return {}
        return {key: value / total for key, value in sorted(positive.items())}

    def instance_signature(self, instance_id: int) -> Dict[int, float]:
        """Return sparse component support for one category-agnostic lineage.

        Values are the mean bounded-window responsibility of ``instance_id``
        inside each occupied Gaussian.  This is deliberately low-dimensional:
        it contains integer lineage IDs and scalar mass, never appearance or
        language features.
        """
        instance_id = int(instance_id)
        signature = {}
        for component_id in sorted(self._history):
            # Native GMMap lineage callbacks may retire a component after the
            # deterministic key snapshot above but before its history is read.
            # A retired component contributes no identity evidence; treating
            # it as an empty history is both causal and equivalent to applying
            # the pending remove/migrate event before this query.
            history = tuple(self._history.get(component_id, ()))
            values = [claims.get(instance_id, 0.0) for _, claims in history]
            if values and any(value > 0.0 for value in values):
                signature[int(component_id)] = float(np.mean(values))
        return signature

    def pair_overlap(self, first: int, second: int) -> float:
        """Weighted Jaccard overlap of two lineage/component signatures."""
        left = self.instance_signature(first)
        right = self.instance_signature(second)
        keys = sorted(set(left).union(right))
        if not keys:
            return 0.0
        intersection = sum(min(left.get(key, 0.0), right.get(key, 0.0)) for key in keys)
        union = sum(max(left.get(key, 0.0), right.get(key, 0.0)) for key in keys)
        return float(intersection / max(union, 1.0e-12))

    @staticmethod
    def _purity(values: Iterable[float]) -> float:
        probabilities = np.asarray(
            [float(value) for value in values if float(value) > 0.0],
            dtype=np.float64,
        )
        if len(probabilities) <= 1:
            return 1.0
        probabilities /= float(np.sum(probabilities))
        entropy = -float(np.sum(probabilities * np.log(probabilities)))
        normalized_entropy = entropy / float(np.log(len(probabilities)))
        return float(np.clip(1.0 - normalized_entropy, 0.0, 1.0))

    def historical_distribution(self, component_id: int) -> Dict[int, float]:
        totals: Dict[int, float] = {}
        for _, claims in self._history.get(int(component_id), ()):
            for instance_id, weight in claims.items():
                totals[int(instance_id)] = totals.get(int(instance_id), 0.0) + float(weight)
        return self._normalized(totals)

    def historical_purity(self, component_id: int) -> float:
        distribution = self.historical_distribution(component_id)
        return self._purity(distribution.values()) if distribution else 1.0

    @staticmethod
    def _frame_component_weights(entity_supports):
        by_component: Dict[int, list[Tuple[int, float]]] = {}
        normalized_entities = []
        for entity_index, support in enumerate(entity_supports):
            values: Dict[int, float] = {}
            for component_id, weight in support:
                component_id = int(component_id)
                weight = max(0.0, float(weight))
                if component_id <= 0 or weight <= 0.0:
                    continue
                values[component_id] = values.get(component_id, 0.0) + weight
            ordered = tuple(sorted(values.items()))
            normalized_entities.append(ordered)
            for component_id, weight in ordered:
                by_component.setdefault(component_id, []).append((entity_index, weight))
        return tuple(normalized_entities), by_component

    def condition_frame(
        self, entity_supports: Sequence[Iterable[Tuple[int, float]]]
    ) -> Tuple[Tuple[Tuple[int, float], ...], ...]:
        """Entropy-condition component evidence without assigning an identity.

        Current-view purity prevents a shared Gaussian from being positive
        evidence for two distinct entities. Historical purity prevents a
        repeatedly contested Gaussian from regaining full influence later.
        """
        entities, by_component = self._frame_component_weights(entity_supports)
        current_purity: Dict[int, float] = {}
        historical_purity: Dict[int, float] = {}
        reliability: Dict[int, float] = {}
        for component_id in sorted(by_component):
            current = self._purity(weight for _, weight in by_component[component_id])
            historical = self.historical_purity(component_id)
            combined = min(current, historical) ** self.config.purity_exponent
            current_purity[component_id] = current
            historical_purity[component_id] = historical
            reliability[component_id] = combined
            self.conditioned_components += 1
            if current < 1.0 or historical < 1.0:
                self.ambiguous_components += 1
            if combined <= 0.0:
                self.zeroed_components += 1
        self.last_current_purity = current_purity
        self.last_historical_purity = historical_purity
        return tuple(
            tuple(
                (component_id, weight * reliability[component_id])
                for component_id, weight in entity
                if weight * reliability[component_id] > 0.0
            )
            for entity in entities
        )

    def observe_frame(
        self,
        frame_id: int,
        entity_supports: Sequence[Iterable[Tuple[int, float]]],
        instance_ids: Sequence[int],
    ) -> None:
        """Commit one selected-view responsibility observation.

        Each component contributes unit mass per frame, divided between the
        current entities according to its continuous likelihood support.
        """
        if len(entity_supports) != len(instance_ids):
            raise ValueError("entity supports and selected instances differ in length")
        entities, by_component = self._frame_component_weights(entity_supports)
        del entities
        for component_id in sorted(by_component):
            total = float(sum(weight for _, weight in by_component[component_id]))
            claims: Dict[int, float] = {}
            for entity_index, weight in by_component[component_id]:
                instance_id = int(instance_ids[entity_index])
                if instance_id <= 0:
                    continue
                claims[instance_id] = claims.get(instance_id, 0.0) + weight / max(total, 1.0e-12)
            claims = self._normalized(claims)
            if not claims:
                continue
            history = [
                (old_frame, old_claims)
                for old_frame, old_claims in self._history.get(component_id, ())
                if old_frame != int(frame_id)
            ]
            history.append((int(frame_id), claims))
            history.sort(key=lambda item: item[0])
            self._history[component_id] = history[-self.config.window:]
            self.component_observations += 1
        self.frames += 1

    def migrate_component_events(
        self, events: Iterable[Tuple[int, Iterable[int]]]
    ) -> None:
        """Migrate bounded distributions through deterministic native lineage."""
        for result_id, source_ids in events:
            result_id = int(result_id)
            sources = sorted({int(value) for value in source_ids if int(value) > 0})
            if not sources:
                continue
            records = []
            if result_id > 0 and result_id not in sources:
                records.extend(self._history.pop(result_id, ()))
            for source_id in sources:
                records.extend(self._history.pop(source_id, ()))
            if result_id <= 0:
                self.lineage_removals += len(sources)
                continue
            by_frame: Dict[int, Dict[int, float]] = {}
            for frame_id, claims in records:
                target = by_frame.setdefault(int(frame_id), {})
                for instance_id, weight in claims.items():
                    target[int(instance_id)] = target.get(int(instance_id), 0.0) + float(weight)
            merged = [
                (frame_id, self._normalized(claims))
                for frame_id, claims in sorted(by_frame.items())
                if claims
            ]
            if merged:
                self._history[result_id] = merged[-self.config.window:]
            self.lineage_migrations += len(sources)

    def merge_instances(self, absorbed: int, canonical: int) -> None:
        absorbed, canonical = int(absorbed), int(canonical)
        if absorbed <= 0 or canonical <= 0 or absorbed == canonical:
            return
        for component_id in sorted(tuple(self._history)):
            updated = []
            for frame_id, claims in self._history[component_id]:
                values = dict(claims)
                moved = values.pop(absorbed, 0.0)
                if moved:
                    values[canonical] = values.get(canonical, 0.0) + moved
                normalized = self._normalized(values)
                if normalized:
                    updated.append((frame_id, normalized))
            if updated:
                self._history[component_id] = updated
            else:
                self._history.pop(component_id, None)
        self.instance_merges += 1

    def withdraw_instance(self, instance_id: int) -> None:
        instance_id = int(instance_id)
        for component_id in sorted(tuple(self._history)):
            updated = []
            for frame_id, claims in self._history[component_id]:
                values = dict(claims)
                values.pop(instance_id, None)
                normalized = self._normalized(values)
                if normalized:
                    updated.append((frame_id, normalized))
            if updated:
                self._history[component_id] = updated
            else:
                self._history.pop(component_id, None)
        self.instance_withdrawals += 1

    def byte_accounting(self) -> int:
        records = sum(len(history) for history in self._history.values())
        claims = sum(
            len(values) for history in self._history.values() for _, values in history
        )
        return int(
            len(self._history) * np.dtype(np.uint64).itemsize
            + records * (np.dtype(np.int64).itemsize + np.dtype(np.uint64).itemsize)
            + claims * (np.dtype(np.uint32).itemsize + np.dtype(np.float32).itemsize)
        )

    def to_arrays(self) -> Dict[str, np.ndarray]:
        component_ids = np.asarray(sorted(self._history), dtype=np.uint64)
        record_offsets = [0]
        frame_ids = []
        claim_offsets = [0]
        instance_ids = []
        weights = []
        for component_id in component_ids:
            for frame_id, claims in self._history[int(component_id)]:
                frame_ids.append(frame_id)
                for instance_id, weight in sorted(claims.items()):
                    instance_ids.append(instance_id)
                    weights.append(weight)
                claim_offsets.append(len(instance_ids))
            record_offsets.append(len(frame_ids))
        return {
            "trace_component_ids": component_ids,
            "trace_record_offsets": np.asarray(record_offsets, dtype=np.uint64),
            "trace_frame_ids": np.asarray(frame_ids, dtype=np.int64),
            "trace_claim_offsets": np.asarray(claim_offsets, dtype=np.uint64),
            "trace_instance_ids": np.asarray(instance_ids, dtype=np.uint32),
            "trace_weights": np.asarray(weights, dtype=np.float32),
        }

    def load_arrays(self, arrays: Mapping[str, np.ndarray]) -> None:
        required = (
            "trace_component_ids", "trace_record_offsets", "trace_frame_ids",
            "trace_claim_offsets", "trace_instance_ids", "trace_weights",
        )
        if not all(key in arrays for key in required):
            return
        component_ids = np.asarray(arrays["trace_component_ids"], dtype=np.uint64)
        record_offsets = np.asarray(arrays["trace_record_offsets"], dtype=np.uint64)
        frame_ids = np.asarray(arrays["trace_frame_ids"], dtype=np.int64)
        claim_offsets = np.asarray(arrays["trace_claim_offsets"], dtype=np.uint64)
        instance_ids = np.asarray(arrays["trace_instance_ids"], dtype=np.uint32)
        weights = np.asarray(arrays["trace_weights"], dtype=np.float64)
        if len(record_offsets) != len(component_ids) + 1:
            raise ValueError("invalid trace component offsets")
        if len(claim_offsets) != len(frame_ids) + 1 or len(instance_ids) != len(weights):
            raise ValueError("invalid trace claim offsets")
        history: Dict[int, list[Tuple[int, Dict[int, float]]]] = {}
        for component_index, component_id in enumerate(component_ids):
            records = []
            for record_index in range(
                int(record_offsets[component_index]), int(record_offsets[component_index + 1])
            ):
                lower, upper = int(claim_offsets[record_index]), int(claim_offsets[record_index + 1])
                claims = self._normalized({
                    int(instance_ids[index]): float(weights[index])
                    for index in range(lower, upper)
                })
                if claims:
                    records.append((int(frame_ids[record_index]), claims))
            if records:
                history[int(component_id)] = records[-self.config.window:]
        self._history = history

    def statistics(self) -> Dict[str, int]:
        ambiguous = sum(
            self.historical_purity(component_id) < 1.0
            for component_id in self._history
        )
        return {
            "components": len(self._history),
            "ambiguous_components": int(ambiguous),
            "frames": self.frames,
            "component_observations": self.component_observations,
            "conditioned_components": self.conditioned_components,
            "zeroed_components": self.zeroed_components,
            "lineage_migrations": self.lineage_migrations,
            "lineage_removals": self.lineage_removals,
            "instance_merges": self.instance_merges,
            "instance_withdrawals": self.instance_withdrawals,
        }
