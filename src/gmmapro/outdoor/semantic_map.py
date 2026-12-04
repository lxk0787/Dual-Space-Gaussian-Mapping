"""Controlled outdoor semantic mapping backends.

Both maps consume identical low-dimensional per-pixel class probabilities.
The GMMap backend keeps those probabilities in a sparse external table keyed
by stable occupied component IDs; neither occupied nor free native Gaussians
store language vectors, and free components never receive semantic evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .support_query import query_occupied_ellipsoid_support


def _unique_sorted_rows(records: np.ndarray):
    """Group already lexicographically sorted integer rows in linear time.

    The caller must preserve its prior stable point order: bincount therefore
    accumulates exactly the same floating-point sequence as np.unique(axis=0).
    No ID packing, signed conversion or loss of 64-bit identity is performed.
    """
    if records.ndim != 2:
        raise ValueError("expected sorted rows")
    if not len(records):
        return records.copy(), np.empty(0, np.intp)
    starts = np.empty(len(records), bool)
    starts[0] = True
    starts[1:] = np.any(records[1:] != records[:-1], axis=1)
    return records[starts], np.cumsum(starts, dtype=np.intp) - 1


@dataclass(frozen=True)
class GeometryView:
    """One organized pinhole depth view used only by the geometry backend.

    Outdoor LiDAR geometry need not share the perspective RGB camera.  Keeping
    the views on the frame makes that distinction explicit while preserving a
    single backend interface.  Semantic evidence is still lifted exclusively
    from :class:`SemanticFrame.depth_m` and can therefore never be fabricated
    for LiDAR returns outside the RGB field of view.
    """

    depth_m: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray


@dataclass(frozen=True)
class SemanticFrame:
    frame_id: int
    rgb: np.ndarray
    depth_m: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray
    ground_truth_labels: Optional[np.ndarray] = None
    geometry_views: Tuple[GeometryView, ...] = ()


@dataclass(frozen=True)
class SemanticPrediction:
    labels: np.ndarray
    confidence: np.ndarray
    topk_labels: Optional[np.ndarray] = None
    topk_confidence: Optional[np.ndarray] = None
    semantic_abstain: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        shape = np.asarray(self.labels).shape
        if self.semantic_abstain is not None:
            mask = np.asarray(self.semantic_abstain)
            if mask.shape != shape or mask.dtype != np.bool_:
                raise ValueError("semantic abstention must be an aligned boolean mask")
        if shape != np.asarray(self.confidence).shape:
            raise ValueError("semantic labels and confidence must align")
        if np.any(np.asarray(self.confidence) < 0.0):
            raise ValueError("semantic confidence must be non-negative")
        if (self.topk_labels is None) != (self.topk_confidence is None):
            raise ValueError("top-k semantic labels and confidence must coexist")
        if self.topk_labels is not None:
            topk_shape = np.asarray(self.topk_labels).shape
            if len(topk_shape) != len(shape) + 1 or topk_shape[:-1] != shape:
                raise ValueError("top-k semantic evidence has an invalid shape")
            if topk_shape != np.asarray(self.topk_confidence).shape:
                raise ValueError("top-k semantic labels and confidence must align")
            if np.any(np.asarray(self.topk_confidence) < 0.0):
                raise ValueError("top-k semantic confidence must be non-negative")

    def evidence(self, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return NxK low-dimensional class evidence for selected pixels."""
        if self.topk_labels is None:
            labels = np.asarray(self.labels)[valid][:, None]
            confidence = np.asarray(self.confidence, np.float64)[valid][:, None]
        else:
            labels = np.asarray(self.topk_labels)[valid]
            confidence = np.asarray(self.topk_confidence, np.float64)[valid]
        if self.semantic_abstain is not None:
            confidence = confidence * (~self.semantic_abstain[valid])[:, None]
        return labels, confidence

    def cache_arrays(self) -> dict:
        """Lossless observation cache, backward compatible with two-array caches."""
        result = {"labels": self.labels, "confidence": self.confidence}
        if self.topk_labels is not None:
            result.update(topk_labels=self.topk_labels, topk_confidence=self.topk_confidence)
        if self.semantic_abstain is not None:
            result["semantic_abstain"] = self.semantic_abstain
        return result


def depth_to_world(frame: SemanticFrame) -> np.ndarray:
    depth = np.asarray(frame.depth_m, dtype=np.float32)
    yy, xx = np.indices(depth.shape, dtype=np.float32)
    camera = np.stack(
        (
            (xx - frame.intrinsics[0, 2]) * depth / frame.intrinsics[0, 0],
            (yy - frame.intrinsics[1, 2]) * depth / frame.intrinsics[1, 1],
            depth,
        ),
        axis=-1,
    )
    return camera @ np.asarray(frame.world_from_camera[:3, :3]).T + np.asarray(
        frame.world_from_camera[:3, 3]
    )


def _voxel_keys(points: np.ndarray, voxel_m: float) -> np.ndarray:
    return np.floor(np.asarray(points, np.float64) / float(voxel_m)).astype(np.int64)


def aggregate_voxel_labels(
    points: np.ndarray,
    labels: np.ndarray,
    confidence: np.ndarray,
    voxel_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = _voxel_keys(points, voxel_m)
    if len(keys) == 0:
        return (
            np.empty((0, 3), np.float32),
            np.empty(0, np.uint16),
            np.empty(0, np.float32),
        )
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    pairs = np.stack((inverse, np.asarray(labels, np.int64)), axis=1)
    pair_unique, pair_inverse = np.unique(pairs, axis=0, return_inverse=True)
    scores = np.bincount(
        pair_inverse,
        weights=np.asarray(confidence, np.float64),
        minlength=len(pair_unique),
    )
    order = np.lexsort((pair_unique[:, 1], -scores, pair_unique[:, 0]))
    sorted_pairs = pair_unique[order]
    first = np.r_[True, sorted_pairs[1:, 0] != sorted_pairs[:-1, 0]]
    winners = order[first]
    winning_pairs = pair_unique[winners]
    out_labels = np.zeros(len(unique), np.uint16)
    out_scores = np.zeros(len(unique), np.float32)
    out_labels[winning_pairs[:, 0]] = winning_pairs[:, 1].astype(np.uint16)
    out_scores[winning_pairs[:, 0]] = scores[winners].astype(np.float32)
    centers = (unique.astype(np.float64) + 0.5) * float(voxel_m)
    return centers.astype(np.float32), out_labels, out_scores


def _rayfronts_pair_scores(
    points: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    voxel_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate weighted class scores using RayFronts' round-to-grid rule."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    labels = np.asarray(labels, np.int64).reshape(-1)
    weights = np.asarray(weights, np.float64).reshape(-1)
    if len(points) != len(labels) or len(points) != len(weights):
        raise ValueError("protocol surface points, labels, and weights must align")
    valid = (
        np.all(np.isfinite(points), axis=1)
        & (labels > 0)
        & np.isfinite(weights)
        & (weights > 0.0)
    )
    if not np.any(valid):
        return (
            np.empty((0, 3), np.int64),
            np.empty(0, np.uint16),
            np.empty(0, np.float64),
        )
    keys = np.rint(points[valid] / float(voxel_m)).astype(np.int64)
    pairs = np.column_stack((keys, labels[valid]))
    unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    scores = np.bincount(inverse, weights=weights[valid], minlength=len(unique_pairs))
    return (
        unique_pairs[:, :3],
        unique_pairs[:, 3].astype(np.uint16),
        scores,
    )


def aggregate_rayfronts_voxel_labels(
    points: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    voxel_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Publish one weighted semantic vote per official RayFronts voxel.

    RayFronts rounds coordinates to the nearest grid center, sums one-hot
    evidence, and resolves ties toward the smallest class ID.  Keeping this
    adapter explicit prevents dense GMM visualization samples from silently
    changing their semantic weight in the official evaluator.
    """
    if voxel_m <= 0.0:
        raise ValueError("protocol voxel size must be positive")
    keys, pair_labels, pair_scores = _rayfronts_pair_scores(
        points, labels, weights, voxel_m
    )
    if not len(keys):
        return (
            np.empty((0, 3), np.float32),
            np.empty(0, np.uint16),
            np.empty(0, np.float32),
        )
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    total_scores = np.bincount(inverse, weights=pair_scores, minlength=len(unique_keys))
    order = np.lexsort((pair_labels, -pair_scores, inverse))
    sorted_cells = inverse[order]
    first = np.r_[True, sorted_cells[1:] != sorted_cells[:-1]]
    winners = order[first]
    out_labels = pair_labels[winners].astype(np.uint16, copy=False)
    out_scores = (pair_scores[winners] / np.maximum(total_scores, 1.0e-12)).astype(
        np.float32
    )
    return (
        (unique_keys.astype(np.float64) * float(voxel_m)).astype(np.float32),
        out_labels,
        out_scores,
    )


class SparseVoxelSemanticMap:
    """Deterministic low-dimensional RayFronts-style semantic voxel control."""

    def __init__(self, voxel_m: float = 1.0, semantic_stride: int = 1) -> None:
        if voxel_m <= 0.0 or semantic_stride <= 0:
            raise ValueError("invalid voxel map configuration")
        self.voxel_m = float(voxel_m)
        self.semantic_stride = int(semantic_stride)
        self._evidence: Dict[Tuple[int, int, int], Dict[int, float]] = {}

    def integrate(self, frame: SemanticFrame, prediction: SemanticPrediction) -> None:
        stride = self.semantic_stride
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
        valid &= np.asarray(prediction.labels) > 0
        selected = np.zeros(valid.shape, bool)
        selected[::stride, ::stride] = True
        valid &= selected
        points = depth_to_world(frame)[valid]
        labels, confidence = prediction.evidence(valid)
        for key, pixel_labels, pixel_weights in zip(
            _voxel_keys(points, self.voxel_m), labels, confidence
        ):
            positive = [
                (int(label), float(weight))
                for label, weight in zip(pixel_labels, pixel_weights)
                if int(label) > 0 and float(weight) > 0.0
            ]
            if not positive:
                continue
            table = self._evidence.setdefault(tuple(int(v) for v in key), {})
            for class_id, weight in positive:
                table[class_id] = table.get(class_id, 0.0) + weight

    def surface(self) -> Tuple[np.ndarray, np.ndarray]:
        keys = sorted(self._evidence)
        xyz = (np.asarray(keys, np.float64).reshape(-1, 3) + 0.5) * self.voxel_m
        labels = np.asarray(
            [
                min(table, key=lambda item: (-table[item], item))
                for table in (self._evidence[key] for key in keys)
            ],
            dtype=np.uint16,
        )
        return xyz.astype(np.float32), labels

    def predict(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        keys = _voxel_keys(np.asarray(points).reshape(-1, 3), self.voxel_m)
        labels = np.zeros(len(keys), np.uint16)
        confidence = np.zeros(len(keys), np.float32)
        for index, key_array in enumerate(keys):
            table = self._evidence.get(tuple(int(value) for value in key_array), {})
            if not table:
                continue
            class_id = min(table, key=lambda item: (-table[item], item))
            labels[index] = class_id
            confidence[index] = table[class_id] / max(sum(table.values()), 1.0e-12)
        return labels, confidence

    def memory_bytes(self) -> int:
        return int(
            len(self._evidence) * 24
            + sum(len(table) * 12 for table in self._evidence.values())
        )


@dataclass(frozen=True)
class GaussianSemanticConfig:
    semantic_stride: int = 2
    entity_evidence_cache_policy: str = "legacy_semantic_subset"
    geometry_view_batch_fusion: bool = False
    geometry_bounds_from_depth: bool = False
    candidate_components: int = 8
    semantic_candidate_strategy: str = "mean_knn"
    semantic_candidate_cell_m: float = 1.0
    semantic_candidate_max_cells_per_component: int = 512
    support_sigma: float = 3.0
    covariance_regularizer: float = 1.0e-5
    minimum_likelihood: float = 1.0e-4
    top_k_classes: int = 4
    instance_appearance_evidence: bool = False
    instance_appearance_label_ids: tuple[int, ...] = ()
    semantic_frame_evidence_power: float = 1.0
    semantic_component_competition_power: float = 0.0
    semantic_component_competition_scope: str = "all"
    semantic_assignment_components: int = 1
    semantic_assignment_temperature: float = 1.0
    semantic_assignment_min_responsibility: float = 0.05
    semantic_cosine_prototype_blend: float = 0.0
    semantic_cosine_prototype_view_power: float = 0.0
    semantic_cosine_prototype_min_views: int = 2
    semantic_view_consensus_power: float = 0.0
    semantic_secondary_evidence_scale: float = 1.0
    semantic_mode_min_relative_evidence: float = 0.20
    surface_sample_spacing_m: float = 0.50
    surface_extent_sigma: float = 2.0
    surface_max_samples_per_mode: int = 49
    surface_sampling_lattice: str = "legacy_capped_grid"
    surface_decode_strategy: str = "class_modes"
    surface_dominant_support: str = "class_moment"
    local_surface_publication: str = "legacy_persistence"
    surface_protocol_projection: str = "raw_samples"
    surface_orientation_source: str = "parent_tangent"
    native_partition_export_local_modes: bool = False
    native_partition_compete_with_parent: bool = False
    native_partition_override_margin: float = 0.0
    adaptive_spatial_modes: bool = False
    mode_batch_cell_m: float = 0.50
    mode_frame_evidence_power: float = 1.0
    mode_prior_observation_power: float = 1.0
    mode_secondary_update_scale: float = 0.0
    mode_match_sigma: float = 2.5
    mode_match_max_distance_m: float = 1.25
    mode_covariance_floor_m: float = 0.20
    mode_support_sigma: float = 2.5
    mode_min_likelihood: float = 1.0e-4
    mode_prior_power: float = 0.25
    mode_activation_observations: int = 2
    mode_activation_view_bins: int = 2
    mode_activation_use_baseline: bool = False
    mode_activation_baseline_m: float = 0.75
    mode_azimuth_bins: int = 16
    mode_index_cell_m: float = 1.25
    mode_min_per_component_class: int = 16
    mode_max_per_component_class: int = 16
    mode_budget_area_m2: float = 1.0
    mode_merge_max_distance_m: float = 1.25
    mode_merge_max_hellinger: float = 0.65
    mode_surface_min_parent_evidence: float = 0.02
    mode_surface_parent_prior_power: float = 0.10
    mode_surface_min_observations: int = 2
    mode_surface_minority_min_observations: int = 4
    mode_surface_adaptive_minority: bool = False
    mode_surface_minority_min_mean_weight: float = 5.0
    mode_surface_minority_max_area_m2: float = 0.50
    mode_conflict_consensus_enabled: bool = False
    mode_conflict_consensus_radius_m: float = 0.50
    mode_conflict_consensus_hellinger_max: float = 0.25
    mode_conflict_consensus_min_ratio: float = 2.0
    mode_conflict_consensus_min_view_bins: int = 2
    mode_tentative_max_age_frames: int = 10
    mode_retain_rolled_back: bool = True
    semantic_graph_refinement: bool = False
    semantic_global_balance_power: float = 0.0
    semantic_global_balance_max_gain: float = 4.0
    graph_neighbors: int = 8
    graph_iterations: int = 2
    graph_alpha: float = 0.35
    graph_normal_cosine: float = 0.80
    graph_support_scale: float = 1.25
    graph_max_plane_gap_m: float = 0.35
    graph_confidence_power: float = 1.0
    graph_update_rule: str = "legacy"
    semantic_region_prototypes: bool = False
    region_secondary_evidence_modes: bool = False
    region_secondary_evidence_scale: float = 0.20
    region_retain_pruned_modes: bool = True
    region_neighbor_radius_m: float = 1.50
    region_max_neighbors: int = 16
    region_normal_cosine: float = 0.80
    region_max_plane_gap_m: float = 0.35
    region_min_modes: int = 2
    region_min_components: int = 2
    region_min_total_observations: int = 16
    region_min_view_bins: int = 2
    region_seed_max_per_component_class: int = 64
    region_surface_local_override: bool = False
    region_surface_override_sources: str = "seeds"
    region_surface_override_margin: float = 0.10
    region_surface_override_rule: str = "legacy_confidence"

    def __post_init__(self) -> None:
        if self.local_surface_publication not in {"legacy_persistence", "competitive_observed"}:
            raise ValueError("invalid local surface publication policy")
        if self.local_surface_publication == "competitive_observed" and (
            not self.adaptive_spatial_modes or self.surface_decode_strategy != "class_modes"
            or self.surface_protocol_projection != "raw_samples"
            or self.surface_dominant_support != "native_parent"
        ):
            raise ValueError("competitive observed support requires adaptive class_modes/native_parent/raw_samples")
        if self.entity_evidence_cache_policy not in {"legacy_semantic_subset", "complete_geometry"}:
            raise ValueError("invalid entity evidence cache policy")
        if self.semantic_stride <= 0 or self.candidate_components <= 0:
            raise ValueError("invalid Gaussian sampling configuration")
        if self.semantic_candidate_strategy not in {
            "mean_knn",
            "support_aabb",
            "support_ellipsoid",
            "support_ellipsoid_fallback",
        }:
            raise ValueError("invalid semantic candidate strategy")
        if (
            self.semantic_candidate_cell_m <= 0.0
            or self.semantic_candidate_max_cells_per_component <= 0
        ):
            raise ValueError("invalid semantic candidate spatial index")
        if self.support_sigma <= 0.0 or self.covariance_regularizer <= 0.0:
            raise ValueError("invalid Gaussian support configuration")
        if self.minimum_likelihood < 0.0 or self.top_k_classes <= 0:
            raise ValueError("invalid semantic evidence configuration")
        if any(int(value) <= 0 for value in self.instance_appearance_label_ids):
            raise ValueError("instance appearance label IDs must be positive")
        if not 0.0 < self.semantic_frame_evidence_power <= 1.0:
            raise ValueError("invalid per-frame semantic evidence power")
        if self.semantic_component_competition_power < 0.0:
            raise ValueError("invalid component competition power")
        if self.semantic_component_competition_scope not in {"all", "local_modes"}:
            raise ValueError("invalid component competition scope")
        if (
            self.semantic_assignment_components <= 0
            or self.semantic_assignment_temperature <= 0.0
            or not 0.0 <= self.semantic_assignment_min_responsibility < 1.0
        ):
            raise ValueError("invalid sparse semantic assignment configuration")
        if (
            self.semantic_candidate_strategy
            in {"support_ellipsoid", "support_ellipsoid_fallback"}
            and self.semantic_assignment_components != 1
        ):
            raise ValueError(
                "support ellipsoid strategies currently require one semantic assignment component"
            )
        if not 0.0 <= self.semantic_cosine_prototype_blend <= 1.0:
            raise ValueError("invalid cosine prototype blend")
        if not 0.0 <= self.semantic_cosine_prototype_view_power <= 1.0:
            raise ValueError("invalid cosine prototype view power")
        if self.semantic_cosine_prototype_min_views <= 0:
            raise ValueError("invalid cosine prototype minimum views")
        if self.semantic_view_consensus_power < 0.0:
            raise ValueError("invalid semantic view consensus power")
        if not 0.0 <= self.semantic_secondary_evidence_scale <= 1.0:
            raise ValueError("invalid secondary semantic evidence scale")
        if not 0.0 <= self.semantic_mode_min_relative_evidence <= 1.0:
            raise ValueError("invalid semantic mode evidence threshold")
        if self.surface_sample_spacing_m <= 0.0 or self.surface_extent_sigma <= 0.0:
            raise ValueError("invalid semantic surface sampling configuration")
        if self.surface_max_samples_per_mode <= 0:
            raise ValueError("invalid semantic surface sample limit")
        if self.surface_sampling_lattice not in {"legacy_capped_grid", "centered_anisotropic"}:
            raise ValueError("invalid semantic surface sampling lattice")
        if self.surface_decode_strategy not in {"class_modes", "native_partition"}:
            raise ValueError("invalid semantic surface decode strategy")
        if self.surface_dominant_support not in {"class_moment", "native_parent"}:
            raise ValueError("invalid dominant semantic surface support")
        if self.native_partition_override_margin < 0.0:
            raise ValueError("invalid native partition override margin")
        if self.surface_protocol_projection not in {
            "raw_samples",
            "hierarchical_density",
        }:
            raise ValueError("invalid semantic protocol surface projection")
        if self.surface_orientation_source not in {
            "parent_tangent",
            "local_mode",
            "semantic_mode",
        }:
            raise ValueError("invalid semantic surface orientation source")
        if self.mode_batch_cell_m <= 0.0 or self.mode_match_sigma <= 0.0:
            raise ValueError("invalid adaptive spatial mode grouping")
        if not 0.0 < self.mode_frame_evidence_power <= 1.0:
            raise ValueError("invalid local-mode per-frame evidence power")
        if not 0.0 <= self.mode_prior_observation_power <= 1.0:
            raise ValueError("invalid local-mode observation prior power")
        if not 0.0 <= self.mode_secondary_update_scale <= 1.0:
            raise ValueError("invalid local-mode secondary update scale")
        if (
            self.mode_match_max_distance_m <= 0.0
            or self.mode_covariance_floor_m <= 0.0
            or self.mode_support_sigma <= 0.0
        ):
            raise ValueError("invalid adaptive spatial mode support")
        if self.mode_min_likelihood < 0.0 or self.mode_prior_power < 0.0:
            raise ValueError("invalid adaptive spatial mode scoring")
        if (
            self.mode_activation_observations <= 0
            or self.mode_activation_view_bins <= 0
            or self.mode_azimuth_bins <= 0
            or self.mode_azimuth_bins > 64
            or self.mode_index_cell_m <= 0.0
            or self.mode_min_per_component_class <= 0
            or self.mode_max_per_component_class <= 0
            or self.mode_min_per_component_class > self.mode_max_per_component_class
            or self.mode_budget_area_m2 <= 0.0
            or self.mode_merge_max_distance_m <= 0.0
            or not 0.0 <= self.mode_merge_max_hellinger <= 1.0
            or not 0.0 <= self.mode_surface_min_parent_evidence <= 1.0
            or self.mode_surface_parent_prior_power < 0.0
            or self.mode_surface_min_observations <= 0
            or self.mode_surface_minority_min_observations <= 0
            or self.mode_surface_minority_min_mean_weight < 0.0
            or self.mode_surface_minority_max_area_m2 <= 0.0
            or self.mode_conflict_consensus_radius_m <= 0.0
            or not 0.0 <= self.mode_conflict_consensus_hellinger_max <= 1.0
            or self.mode_conflict_consensus_min_ratio < 1.0
            or self.mode_conflict_consensus_min_view_bins <= 0
            or self.mode_conflict_consensus_min_view_bins > self.mode_azimuth_bins
            or self.mode_activation_baseline_m < 0.0
            or self.mode_tentative_max_age_frames <= 0
        ):
            raise ValueError("invalid adaptive spatial mode lifecycle")
        if self.graph_neighbors <= 0 or self.graph_iterations <= 0:
            raise ValueError("invalid semantic graph topology")
        if (
            self.semantic_global_balance_power < 0.0
            or self.semantic_global_balance_max_gain < 1.0
        ):
            raise ValueError("invalid global semantic balance prior")
        if not 0.0 <= self.graph_alpha <= 1.0:
            raise ValueError("invalid semantic graph update rate")
        if self.graph_update_rule not in {"legacy", "anchored_bilateral"}:
            raise ValueError("invalid semantic graph update rule")
        if not 0.0 <= self.graph_normal_cosine <= 1.0:
            raise ValueError("invalid semantic graph normal gate")
        if (
            self.graph_support_scale <= 0.0
            or self.graph_max_plane_gap_m < 0.0
            or self.graph_confidence_power < 0.0
        ):
            raise ValueError("invalid semantic graph geometric gate")
        if (
            self.region_neighbor_radius_m <= 0.0
            or self.region_max_neighbors <= 0
            or not 0.0 <= self.region_secondary_evidence_scale <= 1.0
            or not 0.0 <= self.region_normal_cosine <= 1.0
            or self.region_max_plane_gap_m < 0.0
            or self.region_min_modes <= 0
            or self.region_min_components <= 0
            or self.region_min_total_observations <= 0
            or self.region_min_view_bins <= 0
            or self.region_min_view_bins > self.mode_azimuth_bins
            or self.region_seed_max_per_component_class <= 0
            or self.region_surface_override_margin < 0.0
            or self.region_surface_override_sources not in {"seeds", "committed_support"}
            or self.region_surface_override_rule not in {"legacy_confidence", "local_surface_density"}
            or (self.region_surface_override_rule == "local_surface_density" and self.region_surface_override_margin >= 1)
        ):
            raise ValueError("invalid semantic region prototype configuration")


@dataclass
class _LocalSemanticMode:
    """Low-dimensional, lineage-aware local support for one semantic class.

    The record contains spatial sufficient statistics and integer class IDs
    only.  It deliberately cannot hold an image/language embedding.  Keeping
    modes distinct across native Gaussian fusion makes a large geometric
    component compatible with several disconnected semantic surface patches.
    """

    mode_id: int
    parent_component_id: int
    class_id: int
    weight: float
    coordinate_sum: np.ndarray
    outer_sum: np.ndarray
    observations: int
    last_frame_id: int
    last_update_step: int
    view_mask: int
    camera_min: np.ndarray
    camera_max: np.ndarray
    state: str = "tentative"
    revision: int = 0
    rollback_reason: str = ""

    @property
    def center(self) -> np.ndarray:
        return self.coordinate_sum / max(self.weight, 1.0e-12)

    def covariance(self) -> np.ndarray:
        center = self.center
        covariance = self.outer_sum / max(self.weight, 1.0e-12) - np.outer(
            center, center
        )
        return 0.5 * (covariance + covariance.T)


@dataclass(frozen=True)
class _SemanticRegionPrototype:
    """A geometry-gated low-dimensional semantic region.

    Regions aggregate only class IDs, scalar evidence, spatial moments, and
    local-mode/component membership.  They are intentionally unable to store
    RADIO/SigLIP features.  A region can rescue a persistent minority class
    that is weak in each individual parent Gaussian, while same-class and
    surface-boundary gates prevent global label smoothing.
    """

    region_id: int
    class_id: int
    mode_ids: Tuple[int, ...]
    seed_ids: Tuple[int, ...]
    component_ids: Tuple[int, ...]
    weight: float
    observations: int
    view_mask: int
    center: np.ndarray
    covariance: np.ndarray
    committed: bool


@dataclass
class _SemanticRegionSeed:
    """Independent low-dimensional candidate support for a semantic region."""

    seed_id: int
    parent_component_id: int
    class_id: int
    weight: float
    coordinate_sum: np.ndarray
    outer_sum: np.ndarray
    observations: int
    last_frame_id: int
    view_mask: int
    camera_min: np.ndarray
    camera_max: np.ndarray
    revision: int = 0

    @property
    def center(self) -> np.ndarray:
        return self.coordinate_sum / max(self.weight, 1.0e-12)

    def covariance(self) -> np.ndarray:
        center = self.center
        covariance = self.outer_sum / max(self.weight, 1.0e-12) - np.outer(
            center, center
        )
        return 0.5 * (covariance + covariance.T)


class GaussianSemanticMap:
    """Native occupied/free GMMap plus sparse class evidence by component ID."""

    def __init__(self, native_map, config: GaussianSemanticConfig) -> None:
        self.native_map = native_map
        self.config = config
        self._entity_geometry_cache = None
        self._entity_geometry_queries = 0
        self._entity_geometry_cache_hits = 0
        self._entity_geometry_points = 0
        self._evidence: Dict[int, Dict[int, float]] = {}
        self._semantic_sums: Dict[int, Dict[int, np.ndarray]] = {}
        self._semantic_outer_sums: Dict[int, Dict[int, np.ndarray]] = {}
        # Optional three-dimensional RGB chromaticity moments for instance
        # association.  This is a bounded appearance statistic, not a visual
        # or language embedding.  It is keyed only by occupied stable IDs and
        # follows the same deterministic native lineage as semantic evidence.
        self._appearance_weights: Dict[int, float] = {}
        self._appearance_sums: Dict[int, np.ndarray] = {}
        self._appearance_outer_sums: Dict[int, np.ndarray] = {}
        # Low-dimensional class-score prototypes use VALA's streaming cosine
        # tangent update, but never store an image/language embedding.  They
        # are indexed only by occupied stable component IDs and participate
        # in decoding after a configurable number of independent frames.
        self._cosine_prototypes: Dict[int, Dict[int, float]] = {}
        self._cosine_prototype_weights: Dict[int, float] = {}
        self._cosine_prototype_views: Dict[int, int] = {}
        self._cosine_prototype_updates = 0
        self._cosine_prototype_lineage_merges = 0
        self._local_modes: Dict[int, _LocalSemanticMode] = {}
        self._parent_mode_ids: Dict[int, set] = {}
        # Deterministic parent/class-local spatial hash.  Native lineage can
        # re-parent many modes at once, so bulk changes invalidate the index
        # and the next query rebuilds it lazily.  Ordinary create/update/
        # rollback operations maintain it incrementally.
        self._mode_spatial_index: Dict[Tuple[int, int, int, int, int], set] = {}
        self._mode_index_key_by_id: Dict[int, Tuple[int, int, int, int, int]] = {}
        self._mode_index_dirty = False
        self._mode_index_rebuilds = 0
        self._mode_index_queries = 0
        self._mode_index_candidates = 0
        self._next_mode_id = 1
        self._mode_created = 0
        self._mode_activated = 0
        self._mode_updated = 0
        self._mode_secondary_updates = 0
        self._mode_merged = 0
        self._mode_rolled_back = 0
        self._mode_lineage_migrations = 0
        self._mode_decode_overrides = 0
        self._mode_match_candidates = 0
        self._mode_match_mahalanobis_tests = 0
        self._mode_rollback_events = []
        from .mode_validation_cache import ModeSupportValidationCache
        self._mode_support_validation_cache = ModeSupportValidationCache()
        self._selected_frame_step = -1
        self._graph_edges = 0
        self._graph_label_changes = 0
        self._semantic_regions: Dict[int, _SemanticRegionPrototype] = {}
        self._region_by_mode: Dict[int, int] = {}
        self._region_by_seed: Dict[int, int] = {}
        self._region_seeds: Dict[int, _SemanticRegionSeed] = {}
        self._region_seed_key_to_id: Dict[Tuple[int, int, int, int, int], int] = {}
        self._region_seed_ids_by_parent_class: Dict[Tuple[int, int], set] = {}
        self._region_seed_ids_by_parent: Dict[int, set] = {}
        self._next_region_seed_id = 1
        self._region_seed_created = 0
        self._region_seed_updated = 0
        self._region_seed_evicted = 0
        self._region_seed_lineage_migrations = 0
        self._region_seed_candidates = 0
        self._region_seed_prefiltered = 0
        self._region_surface_overrides = 0
        self._region_dirty = True
        self._region_rebuilds = 0
        self._region_edges = 0
        self._region_candidate_edges = 0
        self._region_committed = 0
        self._region_tentative = 0
        self._lineage_events = 0
        self._last_occupied_lineage_events: Tuple[
            Tuple[object, int, Tuple[int, ...]], ...
        ] = ()
        self._unassigned_points = 0
        self._candidate_support_queries = 0
        self._candidate_support_cells = 0
        self._candidate_support_tests = 0
        self._candidate_support_recovered = 0
        self._candidate_ellipsoid_queries = 0
        self._candidate_ellipsoid_components = 0
        self._candidate_ellipsoid_broad = 0
        self._candidate_ellipsoid_aabb = 0
        self._candidate_ellipsoid_exact = 0
        self._candidate_ellipsoid_accepted = 0
        self._candidate_ellipsoid_fallback_queries = 0
        self._candidate_ellipsoid_fallback_broad = 0
        self._candidate_ellipsoid_fallback_aabb = 0
        self._candidate_ellipsoid_fallback_exact = 0
        self._candidate_ellipsoid_fallback_accepted = 0
        self._candidate_ellipsoid_fallback_recovered = 0
        self._semantic_competition_points = 0
        self._semantic_competition_zero_responsibility = 0
        self._semantic_competition_responsibility_sum = 0.0
        self._map_min: Optional[np.ndarray] = None
        self._map_max: Optional[np.ndarray] = None
        self._last_assignment_frame_id: Optional[int] = None
        self._last_assignment_valid: Optional[np.ndarray] = None
        self._last_assignment_component_ids = np.empty(0, np.uint64)
        self._last_assignment_likelihood = np.empty(0, np.float64)

    def _invalidate_regions(self) -> None:
        if self.config.semantic_region_prototypes:
            self._region_dirty = True

    @staticmethod
    def _union_find_groups(items: Sequence[int], edges: Sequence[Tuple[int, int]]):
        parent = {int(item): int(item) for item in items}

        def find(item: int) -> int:
            root = int(item)
            while parent[root] != root:
                root = parent[root]
            while parent[int(item)] != int(item):
                next_item = parent[int(item)]
                parent[int(item)] = root
                item = next_item
            return root

        for first, second in sorted(edges):
            first_root = find(first)
            second_root = find(second)
            if first_root == second_root:
                continue
            retained = min(first_root, second_root)
            parent[max(first_root, second_root)] = retained
        groups: Dict[int, list] = {}
        for item in sorted(items):
            groups.setdefault(find(item), []).append(item)
        return [tuple(group) for _, group in sorted(groups.items())]

    def _build_semantic_regions(
        self, components: Sequence[Mapping]
    ) -> Dict[int, _SemanticRegionPrototype]:
        """Lazily publish deterministic same-class regions on occupied support."""
        if not self.config.semantic_region_prototypes:
            return {}
        if not self._region_dirty:
            return self._semantic_regions
        components_by_id = {
            int(component["component_id"]): component
            for component in components
            if not bool(component.get("is_free", False))
        }
        modes = [
            mode
            for mode in sorted(
                self._local_modes.values(), key=lambda item: item.mode_id
            )
            if mode.state == "active"
            and mode.observations >= self.config.mode_surface_min_observations
            and mode.parent_component_id in components_by_id
        ]
        seeds = [
            seed
            for seed in sorted(
                self._region_seeds.values(), key=lambda item: item.seed_id
            )
            if seed.observations >= self.config.mode_surface_minority_min_observations
            and bin(int(seed.view_mask)).count("1") >= self.config.region_min_view_bins
            and seed.parent_component_id in components_by_id
        ]
        normals: Dict[int, np.ndarray] = {}
        thickness: Dict[int, float] = {}
        for component_id, component in sorted(components_by_id.items()):
            covariance = np.asarray(component["covariance"], np.float64)
            values, vectors = np.linalg.eigh(covariance)
            normals[component_id] = vectors[:, int(np.argmin(values))]
            thickness[component_id] = float(
                np.sqrt(max(float(np.min(values)), self.config.covariance_regularizer))
            )
        groups_by_class: Dict[int, list] = {}
        for mode in modes:
            groups_by_class.setdefault(mode.class_id, []).append(
                (int(mode.mode_id) << 1, mode, False)
            )
        for seed in seeds:
            groups_by_class.setdefault(seed.class_id, []).append(
                ((int(seed.seed_id) << 1) | 1, seed, True)
            )
        regions: Dict[int, _SemanticRegionPrototype] = {}
        region_by_mode: Dict[int, int] = {}
        region_by_seed: Dict[int, int] = {}
        edge_count = 0
        candidate_edge_count = 0
        for class_id, nodes in sorted(groups_by_class.items()):
            nodes = sorted(nodes, key=lambda item: item[0])
            centers = np.asarray([item[1].center for item in nodes], np.float64)
            node_by_id = {item[0]: item for item in nodes}
            neighbor_count = min(len(nodes), self.config.region_max_neighbors + 1)
            distances, neighbor_indices = cKDTree(centers).query(
                centers,
                k=neighbor_count,
                distance_upper_bound=self.config.region_neighbor_radius_m,
                workers=1,
            )
            if neighbor_count == 1:
                distances = distances[:, None]
                neighbor_indices = neighbor_indices[:, None]
            candidate_pairs = set()
            for first_index in range(len(nodes)):
                for distance, second_index in zip(
                    distances[first_index], neighbor_indices[first_index]
                ):
                    second_index = int(second_index)
                    if (
                        not np.isfinite(distance)
                        or second_index >= len(nodes)
                        or second_index == first_index
                    ):
                        continue
                    candidate_pairs.add(tuple(sorted((first_index, second_index))))
            candidate_edge_count += len(candidate_pairs)
            edges = []
            for first_index, second_index in sorted(candidate_pairs):
                first_token, first, _ = nodes[int(first_index)]
                second_token, second, _ = nodes[int(second_index)]
                if first.parent_component_id == second.parent_component_id:
                    # Parent-local modes already share one bounded Gaussian;
                    # a region must obtain independent support across native
                    # components rather than amplify a single broad parent.
                    continue
                first_normal = normals[first.parent_component_id]
                second_normal = normals[second.parent_component_id]
                normal_alignment = abs(float(first_normal @ second_normal))
                if normal_alignment < self.config.region_normal_cosine:
                    continue
                delta = second.center - first.center
                plane_gap = max(
                    abs(float(delta @ first_normal)),
                    abs(float(delta @ second_normal)),
                )
                allowed_gap = (
                    self.config.region_max_plane_gap_m
                    + thickness[first.parent_component_id]
                    + thickness[second.parent_component_id]
                )
                if plane_gap > allowed_gap:
                    continue
                edges.append((first_token, second_token))
            edge_count += len(edges)
            for node_ids in self._union_find_groups(node_by_id, edges):
                member_records = [node_by_id[node_id] for node_id in node_ids]
                members = [record[1] for record in member_records]
                mode_ids = tuple(
                    sorted(
                        int(record[1].mode_id)
                        for record in member_records
                        if not record[2]
                    )
                )
                seed_ids = tuple(
                    sorted(
                        int(record[1].seed_id) for record in member_records if record[2]
                    )
                )
                component_ids = tuple(
                    sorted({mode.parent_component_id for mode in members})
                )
                weight = float(sum(mode.weight for mode in members))
                coordinate_sum = sum(
                    (mode.coordinate_sum for mode in members),
                    np.zeros(3, np.float64),
                )
                outer_sum = sum(
                    (mode.outer_sum for mode in members),
                    np.zeros((3, 3), np.float64),
                )
                center = coordinate_sum / max(weight, 1.0e-12)
                covariance = outer_sum / max(weight, 1.0e-12) - np.outer(center, center)
                covariance = 0.5 * (covariance + covariance.T)
                observations = int(sum(mode.observations for mode in members))
                view_mask = 0
                for mode in members:
                    view_mask |= int(mode.view_mask)
                committed = (
                    len(members) >= self.config.region_min_modes
                    and len(component_ids) >= self.config.region_min_components
                    and observations >= self.config.region_min_total_observations
                    and bin(int(view_mask)).count("1")
                    >= self.config.region_min_view_bins
                )
                region_id = int(min(node_ids))
                region = _SemanticRegionPrototype(
                    region_id=region_id,
                    class_id=int(class_id),
                    mode_ids=mode_ids,
                    seed_ids=seed_ids,
                    component_ids=component_ids,
                    weight=weight,
                    observations=observations,
                    view_mask=view_mask,
                    center=center,
                    covariance=covariance,
                    committed=bool(committed),
                )
                regions[region_id] = region
                if committed:
                    for mode_id in region.mode_ids:
                        region_by_mode[mode_id] = region_id
                    for seed_id in region.seed_ids:
                        region_by_seed[seed_id] = region_id
        self._semantic_regions = regions
        self._region_by_mode = region_by_mode
        self._region_by_seed = region_by_seed
        self._region_edges = int(edge_count)
        self._region_candidate_edges = int(candidate_edge_count)
        self._region_committed = sum(region.committed for region in regions.values())
        self._region_tentative = len(regions) - self._region_committed
        self._region_rebuilds += 1
        self._region_dirty = False
        return regions

    def _committed_region_seeds(self, parent_component_id: int) -> list:
        return [
            seed
            for seed_id in sorted(
                self._region_seed_ids_by_parent.get(int(parent_component_id), set())
            )
            if seed_id in self._region_seeds
            for seed in (self._region_seeds[seed_id],)
            if seed.parent_component_id == int(parent_component_id)
            and seed.seed_id in self._region_by_seed
        ]

    def _override_parent_surface_with_regions(
        self,
        component_id: int,
        points: np.ndarray,
        dominant_class: int,
        native_confidence: float,
        decoded_mode_classes: Optional[Mapping[int, int]] = None,
        parent_component=None,
        parent_table=None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply committed local residuals only to a parent's coarse class.

        The large occupied Gaussian remains the geometry/coverage backbone.
        A region seed can relabel only samples emitted by that parent's
        dominant class, and only where its geometry-aligned likelihood beats
        the native semantic ratio by an explicit margin.  Established
        minority-mode samples are never overwritten.
        """
        points = np.asarray(points, np.float64).reshape(-1, 3)
        labels = np.full(len(points), int(dominant_class), np.uint16)
        confidence = np.full(len(points), float(native_confidence), np.float32)
        if not self.config.region_surface_local_override or not len(points):
            return labels, confidence
        candidates = [
            ((0, seed.seed_id), seed, int(seed.class_id), self._region_by_seed[seed.seed_id])
            for seed in self._committed_region_seeds(component_id)
            if seed.class_id != int(dominant_class)
        ]
        if self.config.region_surface_override_sources == "committed_support":
            for mode_id in sorted(self._parent_mode_ids.get(component_id, set())):
                mode = self._local_modes[mode_id]
                region_id = self._region_by_mode.get(mode_id)
                region = self._semantic_regions.get(region_id)
                if (mode.parent_component_id != component_id or mode.state != "active"
                        or region is None or not region.committed
                        or mode_id not in region.mode_ids
                        or component_id not in region.component_ids
                        or not self._mode_surface_eligible(mode, dominant_class)):
                    continue
                class_id = int((decoded_mode_classes or {}).get(mode_id, mode.class_id))
                # A consensus-relabeled mode is not evidence for the old region
                # class. Reject that mismatch instead of mixing evidence stages.
                if class_id == dominant_class or class_id != region.class_id:
                    continue
                candidates.append(((1, mode_id), mode, class_id, region_id))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            return labels, confidence
        if self.config.region_surface_override_rule == "local_surface_density":
            from .local_surface_competition import compete_parent_surface
            if parent_component is None or parent_table is None:
                raise ValueError('local surface competition requires the actual occupied parent and evidence')
            records=[dict(key=key,parent_id=seed.parent_component_id,class_id=class_id,
                          mean=seed.center,covariance=seed.covariance(),weight=seed.weight)
                     for key,seed,class_id,_ in candidates]
            labels,confidence=compete_parent_surface(
                points,parent_component,dominant_class,parent_table,records,
                floor_m=self.config.mode_covariance_floor_m,sigma=self.config.mode_support_sigma,
                margin=self.config.region_surface_override_margin,native_confidence=native_confidence)
            self._region_surface_overrides+=int(np.count_nonzero(labels!=dominant_class))
            return labels,confidence
        floor = self.config.mode_covariance_floor_m**2
        best_score = np.asarray(confidence, np.float64)
        best_support_rank = np.full(len(points), np.iinfo(np.int64).max, np.int64)
        for rank, (_, seed, class_id, region_id) in enumerate(candidates):
            covariance = seed.covariance() + np.eye(3) * floor
            values, vectors = np.linalg.eigh(covariance)
            covariance = (vectors * np.maximum(values, floor)[None, :]) @ vectors.T
            delta = points - seed.center
            distance = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(covariance), delta)
            spatial = np.exp(-0.5 * distance)
            region = self._semantic_regions[region_id]
            consensus = min(
                1.0,
                region.observations / max(self.config.region_min_total_observations, 1),
            )
            score = spatial * consensus
            accepted = (
                (distance <= self.config.mode_support_sigma**2)
                & (spatial >= self.config.mode_min_likelihood)
                & (
                    score
                    >= float(native_confidence)
                    + self.config.region_surface_override_margin
                )
            )
            better = accepted & (
                (score > best_score)
                | ((score == best_score) & (rank < best_support_rank))
            )
            labels[better] = class_id
            confidence[better] = score[better].astype(np.float32)
            best_score[better] = score[better]
            best_support_rank[better] = rank
        changed = labels != int(dominant_class)
        self._region_surface_overrides += int(np.count_nonzero(changed))
        return labels, confidence

    @staticmethod
    def _event_ids(event) -> Tuple[int, Tuple[int, ...]]:
        sources = []
        for source in event.get("sources", ()):
            if isinstance(source, Mapping):
                sources.append(int(source.get("component_id", source.get("id", 0))))
            elif isinstance(source, (tuple, list, np.ndarray)):
                sources.append(int(source[0]))
            else:
                sources.append(int(source))
        return int(event.get("result_id", 0)), tuple(
            value for value in sources if value
        )

    @staticmethod
    def _normalize_sparse_scores(
        scores: Mapping[int, float], top_k: int
    ) -> Dict[int, float]:
        positive = {
            int(class_id): float(value)
            for class_id, value in scores.items()
            if int(class_id) > 0 and float(value) > 0.0
        }
        if not positive:
            return {}
        retained = sorted(
            positive, key=lambda class_id: (-positive[class_id], class_id)
        )[:top_k]
        norm = float(np.sqrt(sum(positive[class_id] ** 2 for class_id in retained)))
        if norm <= 1.0e-12:
            return {}
        return {class_id: positive[class_id] / norm for class_id in retained}

    def _update_cosine_prototype(
        self,
        component_id: int,
        observation: Mapping[int, float],
        observation_weight: float,
        observation_views: int = 1,
        lineage_merge: bool = False,
    ) -> None:
        """Apply VALA's deterministic streaming cosine tangent update.

        ``observation`` is a sparse vector of class probabilities, not a
        visual or language feature.  A native lineage fusion invokes the same
        weighted update in stable source-ID order, making the approximation
        deterministic without retaining frame-sized history.
        """
        component_id = int(component_id)
        incoming = self._normalize_sparse_scores(observation, self.config.top_k_classes)
        weight = float(observation_weight)
        if not incoming or weight <= 0.0:
            return
        current = self._cosine_prototypes.get(component_id)
        previous_weight = self._cosine_prototype_weights.get(component_id, 0.0)
        if not current or previous_weight <= 0.0:
            updated = incoming
        else:
            current = self._normalize_sparse_scores(current, self.config.top_k_classes)
            dot = float(
                sum(
                    current.get(class_id, 0.0) * value
                    for class_id, value in incoming.items()
                )
            )
            step = weight / (previous_weight + weight)
            classes = sorted(set(current) | set(incoming))
            tangent_update = {
                class_id: current.get(class_id, 0.0)
                + step
                * (incoming.get(class_id, 0.0) - dot * current.get(class_id, 0.0))
                for class_id in classes
            }
            updated = self._normalize_sparse_scores(
                tangent_update, self.config.top_k_classes
            )
        if not updated:
            return
        self._cosine_prototypes[component_id] = updated
        self._cosine_prototype_weights[component_id] = previous_weight + weight
        previous_views = self._cosine_prototype_views.get(component_id, 0)
        self._cosine_prototype_views[component_id] = (
            max(previous_views, int(observation_views))
            if lineage_merge
            else previous_views + int(observation_views)
        )
        self._cosine_prototype_updates += 1
        if lineage_merge:
            self._cosine_prototype_lineage_merges += 1

    def _integrate_cosine_prototypes(
        self, component_class_ids: np.ndarray, weights: np.ndarray
    ) -> None:
        if self.config.semantic_cosine_prototype_blend <= 0.0:
            return
        component_class_ids = np.asarray(component_class_ids, np.int64).reshape(-1, 2)
        weights = np.asarray(weights, np.float64).reshape(-1)
        for component_id in sorted(set(component_class_ids[:, 0].tolist())):
            select = component_class_ids[:, 0] == int(component_id)
            observation = {
                int(class_id): float(weight)
                for class_id, weight in zip(
                    component_class_ids[select, 1], weights[select]
                )
                if int(class_id) > 0 and float(weight) > 0.0
            }
            total = sum(observation.values())
            if total <= 0.0:
                continue
            view_weight = total**self.config.semantic_cosine_prototype_view_power
            self._update_cosine_prototype(int(component_id), observation, view_weight)

    def _prototype_adjusted_evidence(
        self, evidence: Mapping[int, Mapping[int, float]]
    ) -> Dict[int, Dict[int, float]]:
        blend = self.config.semantic_cosine_prototype_blend
        if blend <= 0.0:
            return evidence
        adjusted = {}
        for component_id, table in evidence.items():
            prototype = self._cosine_prototypes.get(int(component_id), {})
            if (
                self._cosine_prototype_views.get(int(component_id), 0)
                < self.config.semantic_cosine_prototype_min_views
                or not prototype
            ):
                adjusted[int(component_id)] = dict(table)
                continue
            maximum = max(prototype.values(), default=0.0)
            if maximum <= 0.0:
                adjusted[int(component_id)] = dict(table)
                continue
            adjusted[int(component_id)] = {
                int(class_id): float(
                    value
                    * (
                        (1.0 - blend)
                        + blend * prototype.get(int(class_id), 0.0) / maximum
                    )
                )
                for class_id, value in table.items()
            }
        return adjusted

    def _consume_lineage(self) -> None:
        # Identity support must never survive a geometry revision. This also
        # covers explicit fuse/remove events consumed outside integrate().
        self._entity_geometry_cache = None
        drain_occupied = getattr(self.native_map, "drain_occupied_lineage_events", None)
        if drain_occupied is not None:
            occupied, total_drained = drain_occupied()
            events = tuple(occupied)
            self._lineage_events += int(total_drained)
        else:
            drain = getattr(self.native_map, "drain_lineage_events", None)
            if drain is None:
                self._last_occupied_lineage_events = ()
                return
            events = tuple(drain())
            self._lineage_events += len(events)
        occupied_events = []
        for event in events:
            if event.get("kind", 0) not in (0, "occupied", "Occupied"):
                continue
            operation = event.get("op", event.get("operation", 0))
            result_id, source_ids = self._event_ids(event)
            occupied_events.append((operation, result_id, tuple(source_ids)))
            if operation in (1, "fuse", "Fuse") and result_id:
                target = self._evidence.setdefault(result_id, {})
                target_sums = self._semantic_sums.setdefault(result_id, {})
                target_outer_sums = self._semantic_outer_sums.setdefault(result_id, {})
                for source_id in sorted(set(source_ids)):
                    if source_id == result_id:
                        continue
                    source_appearance_weight = self._appearance_weights.pop(
                        source_id, 0.0
                    )
                    if source_appearance_weight > 0.0:
                        self._appearance_weights[result_id] = (
                            self._appearance_weights.get(result_id, 0.0)
                            + source_appearance_weight
                        )
                        self._appearance_sums[result_id] = self._appearance_sums.get(
                            result_id, np.zeros(3, np.float64)
                        ) + self._appearance_sums.pop(source_id)
                        self._appearance_outer_sums[result_id] = (
                            self._appearance_outer_sums.get(
                                result_id, np.zeros(3, np.float64)
                            )
                            + self._appearance_outer_sums.pop(source_id)
                        )
                    source_prototype = self._cosine_prototypes.pop(source_id, {})
                    source_prototype_weight = self._cosine_prototype_weights.pop(
                        source_id, 0.0
                    )
                    source_prototype_views = self._cosine_prototype_views.pop(
                        source_id, 0
                    )
                    self._update_cosine_prototype(
                        result_id,
                        source_prototype,
                        source_prototype_weight,
                        source_prototype_views,
                        lineage_merge=True,
                    )
                    for class_id, weight in self._evidence.pop(source_id, {}).items():
                        target[class_id] = target.get(class_id, 0.0) + weight
                    for class_id, value in self._semantic_sums.pop(
                        source_id, {}
                    ).items():
                        target_sums[class_id] = (
                            target_sums.get(class_id, np.zeros(3, np.float64)) + value
                        )
                    for class_id, value in self._semantic_outer_sums.pop(
                        source_id, {}
                    ).items():
                        target_outer_sums[class_id] = (
                            target_outer_sums.get(
                                class_id, np.zeros((3, 3), np.float64)
                            )
                            + value
                        )
                    if source_id != result_id:
                        source_modes = sorted(
                            self._parent_mode_ids.pop(source_id, set())
                        )
                        if source_modes:
                            target_modes = self._parent_mode_ids.setdefault(
                                result_id, set()
                            )
                            for mode_id in source_modes:
                                mode = self._local_modes.get(mode_id)
                                if mode is None or mode.state == "rolled_back":
                                    continue
                                # Re-parent the few lineage-touched modes in
                                # place.  Marking the whole index dirty made
                                # the next observation scan every active mode,
                                # which becomes super-linear on long outdoor
                                # trajectories even though only local parents
                                # changed.
                                self._reparent_local_mode(mode, result_id)
                                target_modes.add(mode_id)
                                self._mode_lineage_migrations += 1
                            self._invalidate_regions()
                        if self._region_seed_ids_by_parent:
                            self._migrate_region_seeds(source_id, result_id)
            elif operation in (2, "remove", "Remove"):
                for source_id in source_ids:
                    self._evidence.pop(source_id, None)
                    self._semantic_sums.pop(source_id, None)
                    self._semantic_outer_sums.pop(source_id, None)
                    self._appearance_weights.pop(source_id, None)
                    self._appearance_sums.pop(source_id, None)
                    self._appearance_outer_sums.pop(source_id, None)
                    self._cosine_prototypes.pop(source_id, None)
                    self._cosine_prototype_weights.pop(source_id, None)
                    self._cosine_prototype_views.pop(source_id, None)
                    for mode_id in sorted(self._parent_mode_ids.pop(source_id, set())):
                        self._rollback_mode(mode_id, "native_parent_removed")
                    for seed_id in sorted(
                        self._region_seed_ids_by_parent.get(int(source_id), set())
                    ):
                        self._remove_region_seed(seed_id)
        self._last_occupied_lineage_events = tuple(occupied_events)

    def last_occupied_lineage_events(
        self,
    ) -> Tuple[Tuple[object, int, Tuple[int, ...]], ...]:
        """Return native events already consumed during the last integration.

        This read-only mirror lets an external instance graph migrate sparse
        identity evidence in the same deterministic order as semantic evidence
        without draining the native queue a second time.
        """

        return self._last_occupied_lineage_events

    def _complete_entity_geometry_assignment(self, frame, entities):
        """One occupied-only assignment shared by both identity consumers.

        No semantic validity mask, class confidence or language vector enters
        this cache. Content keys detect in-place mask/depth/pose changes even
        if a caller reuses a frame ID. Native integration/lineage invalidates it.
        """
        digest = hashlib.blake2b(digest_size=16)
        for value in (entities, frame.depth_m, frame.intrinsics, frame.world_from_camera):
            array = np.ascontiguousarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.view(np.uint8))
        key = (int(frame.frame_id), self._selected_frame_step, digest.digest())
        if self._entity_geometry_cache is not None and self._entity_geometry_cache[0] == key:
            self._entity_geometry_cache_hits += 1
            return self._entity_geometry_cache[1]
        valid = np.isfinite(frame.depth_m) & (np.asarray(frame.depth_m) > 0) & (entities > 0)
        points = depth_to_world(frame)[valid].astype(np.float64)
        point_entities = entities[valid].astype(np.int64, copy=True)
        component_ids = np.zeros(len(points), np.uint64)
        likelihood = np.zeros(len(points), np.float64)
        if len(points):
            margin = self.config.support_sigma
            components = self.native_map.query_components(
                (points.min(axis=0)-margin).astype(np.float32),
                (points.max(axis=0)+margin).astype(np.float32), True)
            components = [c for c in components if not c.get('is_free', False)]
            self._entity_geometry_queries += 1
            component_ids, likelihood = self._assign(points, components)
        self._entity_geometry_points += len(points)
        result = (points, point_entities, component_ids, likelihood)
        for value in result:
            value.flags.writeable = False
        self._entity_geometry_cache = (key, result)
        return result

    def component_entity_evidence(
        self,
        frame: SemanticFrame,
        entity_ids: np.ndarray,
        *,
        maximum_components_per_entity: int = 512,
    ):
        """Lift category-agnostic entity pixels to occupied component evidence.

        The return type is imported lazily to keep the semantic map independent
        of any particular instance frontend.  Scores are summed Gaussian
        likelihoods; no semantic class or image/language embedding is used.
        """

        from .ellipsoid_instances import ComponentEntityEvidence

        entities = np.asarray(entity_ids)
        if entities.shape != np.asarray(frame.depth_m).shape:
            raise ValueError("entity labels and depth must align")
        if maximum_components_per_entity <= 0:
            raise ValueError("component evidence budget must be positive")
        if self.config.entity_evidence_cache_policy == "complete_geometry":
            _, point_entities, component_ids, likelihood = self._complete_entity_geometry_assignment(frame, entities)
        elif (
            self._last_assignment_frame_id == int(frame.frame_id)
            and self._last_assignment_valid is not None
            and self._last_assignment_valid.shape == entities.shape
        ):
            entity_selected = entities[self._last_assignment_valid] > 0
            component_ids = self._last_assignment_component_ids[entity_selected]
            likelihood = self._last_assignment_likelihood[entity_selected]
            point_entities = entities[self._last_assignment_valid][
                entity_selected
            ].astype(np.int64, copy=False)
        else:
            valid = np.isfinite(frame.depth_m) & (np.asarray(frame.depth_m) > 0.0)
            valid &= entities > 0
            if not np.any(valid):
                return (), ()
            points = depth_to_world(frame)[valid].astype(np.float64)
            margin = self.config.support_sigma
            components = self.native_map.query_components(
                (points.min(axis=0) - margin).astype(np.float32),
                (points.max(axis=0) + margin).astype(np.float32),
                True,
            )
            if not components:
                return (), ()
            component_ids, likelihood = self._assign(points, components)
            point_entities = entities[valid].astype(np.int64, copy=False)
        if not len(component_ids):
            return (), ()
        from .entity_reduction import entity_component_sums
        output = []
        for entity_id, unique_ids, sums in entity_component_sums(point_entities, component_ids, likelihood):
            order = sorted(
                range(len(unique_ids)),
                key=lambda index: (-float(sums[index]), int(unique_ids[index])),
            )[:maximum_components_per_entity]
            output.append(
                ComponentEntityEvidence(
                    entity_id,
                    tuple(
                        (int(unique_ids[index]), float(sums[index]))
                        for index in order
                        if sums[index] > 0.0
                    ),
                )
            )
        occupied_ids = tuple(
            sorted(int(value) for value in np.unique(component_ids) if value > 0)
        )
        return tuple(output), occupied_ids

    def component_entity_spatial_evidence(
        self,
        frame: SemanticFrame,
        entity_ids: np.ndarray,
        *,
        maximum_points_per_pair: int = 128,
    ):
        """Lift real proposal points into component/entity spatial modes.

        This is category agnostic and uses the same occupied-only assignment as
        :meth:`component_entity_evidence`.  It intentionally returns bounded
        real point samples rather than semantic or language features.
        """

        from .instance_spatial_modes import ComponentEntitySpatialEvidence

        entities = np.asarray(entity_ids)
        if entities.shape != np.asarray(frame.depth_m).shape:
            raise ValueError("entity labels and depth must align")
        if maximum_points_per_pair <= 0:
            raise ValueError("spatial evidence point budget must be positive")
        if self.config.entity_evidence_cache_policy == "complete_geometry":
            points, point_entities, component_ids, _ = self._complete_entity_geometry_assignment(frame, entities)
        elif (
            self._last_assignment_frame_id == int(frame.frame_id)
            and self._last_assignment_valid is not None
            and self._last_assignment_valid.shape == entities.shape
        ):
            valid = self._last_assignment_valid
            point_entities = entities[valid].astype(np.int64, copy=False)
            component_ids = self._last_assignment_component_ids
            points = depth_to_world(frame)[valid].astype(np.float64, copy=False)
        else:
            valid = np.isfinite(frame.depth_m) & (np.asarray(frame.depth_m) > 0.0)
            valid &= entities > 0
            if not np.any(valid):
                return ()
            points = depth_to_world(frame)[valid].astype(np.float64, copy=False)
            margin = self.config.support_sigma
            components = self.native_map.query_components(
                (points.min(axis=0) - margin).astype(np.float32),
                (points.max(axis=0) + margin).astype(np.float32),
                True,
            )
            if not components:
                return ()
            component_ids, _ = self._assign(points, components)
            point_entities = entities[valid].astype(np.int64, copy=False)
        selected = (point_entities > 0) & (component_ids > 0)
        if not np.any(selected):
            return ()
        points = points[selected]
        point_entities = point_entities[selected]
        component_ids = component_ids[selected]
        output = []
        # Sort once by pair and original point position. This is exactly the
        # prior per-pair boolean selection order without rescanning every point
        # for every pair (important for thousands of sparse proposal pairs).
        original = np.arange(len(points), dtype=np.int64)
        order = np.lexsort((original, point_entities, component_ids))
        sorted_components = component_ids[order]
        sorted_entities = point_entities[order]
        boundaries = np.r_[
            0,
            1 + np.flatnonzero(
                (sorted_components[1:] != sorted_components[:-1])
                | (sorted_entities[1:] != sorted_entities[:-1])
            ),
            len(order),
        ]
        for lower, upper in zip(boundaries[:-1], boundaries[1:]):
            pair_indices = order[lower:upper]
            if len(pair_indices) > maximum_points_per_pair:
                chosen = np.linspace(
                    0, len(pair_indices) - 1,
                    maximum_points_per_pair, dtype=np.int64,
                )
                pair_indices = pair_indices[chosen]
            output.append(
                ComponentEntitySpatialEvidence(
                    int(sorted_components[lower]),
                    int(sorted_entities[lower]),
                    points[pair_indices].copy(),
                )
            )
        return tuple(output)

    def assign_occupied_component_ids(self, points: np.ndarray) -> np.ndarray:
        """Assign query points to stable occupied IDs without semantic decode."""

        points = np.asarray(points, np.float64).reshape(-1, 3)
        if not len(points):
            return np.empty(0, np.uint64)
        margin = self.config.support_sigma
        components = self.native_map.query_components(
            (points.min(axis=0) - margin).astype(np.float32),
            (points.max(axis=0) + margin).astype(np.float32),
            True,
        )
        component_ids, _ = self._assign(points, components)
        return component_ids

    @staticmethod
    def _component_arrays(components):
        ordered = sorted(components, key=lambda item: int(item["component_id"]))
        ids = np.asarray([item["component_id"] for item in ordered], np.uint64)
        means = np.asarray([item["mean"] for item in ordered], np.float64)
        covariance = np.asarray([item["covariance"] for item in ordered], np.float64)
        return ids, means, covariance

    def _rollback_mode(self, mode_id: int, reason: str) -> None:
        mode = self._local_modes.get(int(mode_id))
        if mode is None or mode.state == "rolled_back":
            return
        self._deindex_mode(mode.mode_id)
        parent_modes = self._parent_mode_ids.get(mode.parent_component_id)
        if parent_modes is not None:
            parent_modes.discard(mode.mode_id)
            if not parent_modes:
                self._parent_mode_ids.pop(mode.parent_component_id, None)
        mode.state = "rolled_back"
        mode.rollback_reason = str(reason)
        mode.revision += 1
        self._mode_rollback_events.append(
            (
                mode.mode_id,
                mode.parent_component_id,
                mode.class_id,
                mode.revision,
                mode.last_frame_id,
                mode.rollback_reason,
            )
        )
        self._mode_rolled_back += 1
        self._invalidate_regions()
        if not self.config.mode_retain_rolled_back:
            self._local_modes.pop(mode.mode_id, None)

    def _mode_index_key(
        self, mode: _LocalSemanticMode
    ) -> Tuple[int, int, int, int, int]:
        center = mode.center
        size = self.config.mode_index_cell_m
        return (
            int(mode.parent_component_id),
            int(mode.class_id),
            math.floor(float(center[0]) / size),
            math.floor(float(center[1]) / size),
            math.floor(float(center[2]) / size),
        )

    def _invalidate_mode_index(self) -> None:
        self._mode_index_dirty = True

    def _ensure_mode_index(self) -> None:
        if not self._mode_index_dirty:
            return
        self._mode_spatial_index.clear()
        self._mode_index_key_by_id.clear()
        self._mode_index_dirty = False
        for mode_id in sorted(self._local_modes):
            mode = self._local_modes[mode_id]
            if mode.state != "rolled_back":
                self._index_mode(mode)
        self._mode_index_rebuilds += 1

    def _index_mode(self, mode: _LocalSemanticMode) -> None:
        if self._mode_index_dirty or mode.state == "rolled_back":
            return
        key = self._mode_index_key(mode)
        previous = self._mode_index_key_by_id.get(mode.mode_id)
        if previous == key:
            return
        if previous is not None:
            bucket = self._mode_spatial_index.get(previous)
            if bucket is not None:
                bucket.discard(mode.mode_id)
                if not bucket:
                    self._mode_spatial_index.pop(previous, None)
        self._mode_spatial_index.setdefault(key, set()).add(mode.mode_id)
        self._mode_index_key_by_id[mode.mode_id] = key

    def _deindex_mode(self, mode_id: int) -> None:
        if self._mode_index_dirty:
            return
        key = self._mode_index_key_by_id.pop(int(mode_id), None)
        if key is None:
            return
        bucket = self._mode_spatial_index.get(key)
        if bucket is not None:
            bucket.discard(int(mode_id))
            if not bucket:
                self._mode_spatial_index.pop(key, None)

    def _reparent_local_mode(
        self, mode: _LocalSemanticMode, parent_component_id: int
    ) -> None:
        """Move an indexed mode to a lineage result without recomputing its cell."""
        parent_component_id = int(parent_component_id)
        if self._mode_index_dirty:
            mode.parent_component_id = parent_component_id
            mode.revision += 1
            return
        previous = self._mode_index_key_by_id.get(mode.mode_id)
        if previous is None:
            mode.parent_component_id = parent_component_id
            mode.revision += 1
            self._index_mode(mode)
            return
        bucket = self._mode_spatial_index.get(previous)
        if bucket is not None:
            bucket.discard(mode.mode_id)
            if not bucket:
                self._mode_spatial_index.pop(previous, None)
        mode.parent_component_id = parent_component_id
        mode.revision += 1
        updated = (parent_component_id, previous[1], *previous[2:])
        self._mode_spatial_index.setdefault(updated, set()).add(mode.mode_id)
        self._mode_index_key_by_id[mode.mode_id] = updated

    def _candidate_local_modes(
        self,
        parent_component_id: int,
        class_id: int,
        center: np.ndarray,
        radius_m: Optional[float] = None,
        mode_moment_cache=None,
    ) -> list:
        """Return every mode inside the Euclidean gate, ordered by mode ID."""
        return [
            mode
            for mode, _ in self._candidate_local_mode_distances(
                parent_component_id,
                class_id,
                center,
                radius_m,
                mode_moment_cache,
            )
        ]

    def _candidate_local_mode_distances(
        self,
        parent_component_id: int,
        class_id: int,
        center: np.ndarray,
        radius_m: Optional[float] = None,
        mode_moment_cache=None,
    ) -> list:
        """Return gated modes and their already-computed Euclidean distances."""
        self._ensure_mode_index()
        center = np.asarray(center, np.float64)
        maximum_distance = float(
            self.config.mode_match_max_distance_m if radius_m is None else radius_m
        )
        # Tiny per-cell arrays and ufunc dispatch dominated this broad phase.
        # Scalar floor/ceil retain the same IEEE division and integer cells.
        cell_m = self.config.mode_index_cell_m
        base = tuple(math.floor(float(value) / cell_m) for value in center)
        radius = math.ceil(maximum_distance / cell_m)
        mode_ids = set()
        parent_modes = self._parent_mode_ids.get(int(parent_component_id), ())
        if parent_modes and len(parent_modes) <= (2 * radius + 1) ** 3:
            # Most outdoor parents own only a few modes. Inspecting those
            # indexed keys is cheaper than visiting 27+ mostly empty buckets.
            # Apply the EXACT original cell box before the unchanged Euclidean
            # gate, preserving candidate counters, mode-ID order and all ties.
            low = tuple(int(value) - radius for value in base)
            high = tuple(int(value) + radius for value in base)
            for mode_id in parent_modes:
                key = self._mode_index_key_by_id.get(mode_id)
                if (key is not None and key[0] == int(parent_component_id)
                        and key[1] == int(class_id)
                        and low[0] <= key[2] <= high[0]
                        and low[1] <= key[3] <= high[1]
                        and low[2] <= key[4] <= high[2]):
                    mode_ids.add(mode_id)
        else:
            for x in range(int(base[0]) - radius, int(base[0]) + radius + 1):
                for y in range(int(base[1]) - radius, int(base[1]) + radius + 1):
                    for z in range(int(base[2]) - radius, int(base[2]) + radius + 1):
                        mode_ids.update(
                            self._mode_spatial_index.get(
                                (int(parent_component_id), int(class_id), x, y, z),
                                (),
                            )
                        )
        self._mode_index_queries += 1
        self._mode_index_candidates += len(mode_ids)
        candidates = []
        for mode_id in sorted(mode_ids):
            mode = self._local_modes[mode_id]
            if mode.state == "rolled_back":
                continue
            mode_center = self._cached_mode_center(mode, mode_moment_cache)
            delta = mode_center - center
            # np.linalg.norm for a real 1-D vector is sqrt(dot(x, x)).
            # Keep the dot reduction (rather than sum/einsum) for exact ties.
            distance = math.sqrt(float(delta.dot(delta)))
            if distance <= maximum_distance:
                candidates.append((mode, distance))
        return candidates

    def _expire_tentative_modes(self, current_step: int) -> None:
        threshold = int(current_step) - self.config.mode_tentative_max_age_frames
        expired = sorted(
            mode.mode_id
            for mode in self._local_modes.values()
            if mode.state == "tentative" and mode.last_update_step < threshold
        )
        for mode_id in expired:
            self._rollback_mode(mode_id, "tentative_window_expired")

    def _view_bit(self, camera: np.ndarray, center: np.ndarray) -> int:
        direction = np.asarray(camera, np.float64) - np.asarray(center, np.float64)
        if np.linalg.norm(direction[:2]) <= 1.0e-12:
            index = 0
        else:
            angle = np.arctan2(direction[1], direction[0]) + np.pi
            index = min(
                self.config.mode_azimuth_bins - 1,
                int(angle / (2.0 * np.pi) * self.config.mode_azimuth_bins),
            )
        return 1 << index

    def _region_seed_key(
        self, parent_component_id: int, class_id: int, center: np.ndarray
    ) -> Tuple[int, int, int, int, int]:
        cell = np.floor(
            np.asarray(center, np.float64) / self.config.mode_batch_cell_m
        ).astype(np.int64)
        return (
            int(parent_component_id),
            int(class_id),
            int(cell[0]),
            int(cell[1]),
            int(cell[2]),
        )

    def _remove_region_seed(self, seed_id: int) -> None:
        seed = self._region_seeds.pop(int(seed_id), None)
        if seed is None:
            return
        key = self._region_seed_key(
            seed.parent_component_id, seed.class_id, seed.center
        )
        if self._region_seed_key_to_id.get(key) == seed.seed_id:
            self._region_seed_key_to_id.pop(key, None)
        group = self._region_seed_ids_by_parent_class.get(
            (seed.parent_component_id, seed.class_id)
        )
        if group is not None:
            group.discard(seed.seed_id)
            if not group:
                self._region_seed_ids_by_parent_class.pop(
                    (seed.parent_component_id, seed.class_id), None
                )
        parent_group = self._region_seed_ids_by_parent.get(seed.parent_component_id)
        if parent_group is not None:
            parent_group.discard(seed.seed_id)
            if not parent_group:
                self._region_seed_ids_by_parent.pop(seed.parent_component_id, None)
        self._invalidate_regions()

    def _enforce_region_seed_budget(
        self, parent_component_id: int, class_id: int
    ) -> None:
        key = (int(parent_component_id), int(class_id))
        candidates = [
            self._region_seeds[seed_id]
            for seed_id in sorted(self._region_seed_ids_by_parent_class.get(key, set()))
            if seed_id in self._region_seeds
        ]
        excess = len(candidates) - self.config.region_seed_max_per_component_class
        if excess <= 0:
            return
        weakest = sorted(
            candidates,
            key=lambda seed: (
                seed.observations,
                seed.weight,
                seed.last_frame_id,
                seed.seed_id,
            ),
        )[:excess]
        for seed in weakest:
            self._remove_region_seed(seed.seed_id)
            self._region_seed_evicted += 1

    def _upsert_region_seed(
        self,
        parent_component_id: int,
        class_id: int,
        weight: float,
        coordinate_sum: np.ndarray,
        outer_sum: np.ndarray,
        observations: int,
        frame_id: int,
        view_mask: int,
        camera_min: np.ndarray,
        camera_max: np.ndarray,
        enforce_budget: bool = True,
    ) -> _SemanticRegionSeed:
        if weight <= 0.0:
            raise ValueError("region seed weight must be positive")
        center = np.asarray(coordinate_sum, np.float64) / float(weight)
        key = self._region_seed_key(parent_component_id, class_id, center)
        seed_id = self._region_seed_key_to_id.get(key)
        if seed_id is None:
            seed_id = self._next_region_seed_id
            self._next_region_seed_id += 1
            seed = _SemanticRegionSeed(
                seed_id=seed_id,
                parent_component_id=int(parent_component_id),
                class_id=int(class_id),
                weight=float(weight),
                coordinate_sum=np.asarray(coordinate_sum, np.float64).copy(),
                outer_sum=np.asarray(outer_sum, np.float64).copy(),
                observations=int(observations),
                last_frame_id=int(frame_id),
                view_mask=int(view_mask),
                camera_min=np.asarray(camera_min, np.float64).copy(),
                camera_max=np.asarray(camera_max, np.float64).copy(),
            )
            self._region_seeds[seed_id] = seed
            self._region_seed_key_to_id[key] = seed_id
            self._region_seed_ids_by_parent_class.setdefault(
                (seed.parent_component_id, seed.class_id), set()
            ).add(seed.seed_id)
            self._region_seed_ids_by_parent.setdefault(
                seed.parent_component_id, set()
            ).add(seed.seed_id)
            self._region_seed_created += 1
        else:
            seed = self._region_seeds[seed_id]
            seed.weight += float(weight)
            seed.coordinate_sum += coordinate_sum
            seed.outer_sum += outer_sum
            if seed.last_frame_id != int(frame_id):
                seed.observations += int(observations)
                seed.last_frame_id = int(frame_id)
            seed.view_mask |= int(view_mask)
            seed.camera_min = np.minimum(seed.camera_min, camera_min)
            seed.camera_max = np.maximum(seed.camera_max, camera_max)
            seed.revision += 1
            self._region_seed_updated += 1
        self._invalidate_regions()
        if enforce_budget:
            self._enforce_region_seed_budget(parent_component_id, class_id)
        return seed

    def _archive_pruned_mode_as_region_seed(self, mode: _LocalSemanticMode) -> None:
        self._upsert_region_seed(
            mode.parent_component_id,
            mode.class_id,
            mode.weight,
            mode.coordinate_sum,
            mode.outer_sum,
            mode.observations,
            mode.last_frame_id,
            mode.view_mask,
            mode.camera_min,
            mode.camera_max,
        )

    def _integrate_region_seeds(
        self,
        frame: SemanticFrame,
        points: np.ndarray,
        component_ids: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        keep = (component_ids != 0) & (labels > 0) & (weights > 0.0)
        if not np.any(keep):
            return
        points = np.asarray(points[keep], np.float64)
        component_ids = np.asarray(component_ids[keep], np.uint64)
        labels = np.asarray(labels[keep], np.uint64)
        weights = np.asarray(weights[keep], np.float64)
        cells = np.floor(points / self.config.mode_batch_cell_m).astype(np.int64)
        records = np.column_stack(
            (component_ids.astype(np.int64), labels.astype(np.int64), cells)
        )
        unique, inverse = np.unique(records, axis=0, return_inverse=True)
        cell_weights = np.bincount(inverse, weights=weights, minlength=len(unique))
        coordinate_sums = np.stack(
            [
                np.bincount(
                    inverse, weights=points[:, axis] * weights, minlength=len(unique)
                )
                for axis in range(3)
            ],
            axis=1,
        )
        outer_sums = np.zeros((len(unique), 3, 3), np.float64)
        for row in range(3):
            for column in range(row, 3):
                values = np.bincount(
                    inverse,
                    weights=points[:, row] * points[:, column] * weights,
                    minlength=len(unique),
                )
                outer_sums[:, row, column] = values
                outer_sums[:, column, row] = values
        if self.config.mode_frame_evidence_power != 1.0:
            scale = np.power(
                np.maximum(cell_weights, 1.0e-12),
                self.config.mode_frame_evidence_power - 1.0,
            )
            cell_weights *= scale
            coordinate_sums *= scale[:, None]
            outer_sums *= scale[:, None, None]
        selected_indices = []
        parent_classes, starts, counts = np.unique(
            unique[:, :2], axis=0, return_index=True, return_counts=True
        )
        budget = self.config.region_seed_max_per_component_class
        for parent_class, start, count in zip(parent_classes, starts, counts):
            indices = np.arange(int(start), int(start + count), dtype=np.int64)
            keys = [
                (
                    int(parent_class[0]),
                    int(parent_class[1]),
                    int(unique[index, 2]),
                    int(unique[index, 3]),
                    int(unique[index, 4]),
                )
                for index in indices
            ]
            existing = [
                int(index)
                for index, key in zip(indices, keys)
                if key in self._region_seed_key_to_id
            ]
            novel = np.asarray(
                [
                    int(index)
                    for index, key in zip(indices, keys)
                    if key not in self._region_seed_key_to_id
                ],
                np.int64,
            )
            if len(novel) > budget:
                # New candidates all carry one independent-frame vote.  At
                # most ``budget`` of them can survive the bounded coreset, so
                # select the strongest cells before allocating Python seed
                # objects.  Cell coordinates provide deterministic ties.
                order = np.lexsort(
                    (
                        unique[novel, 4],
                        unique[novel, 3],
                        unique[novel, 2],
                        -cell_weights[novel],
                    )
                )
                novel = novel[order[:budget]]
            selected_indices.extend(existing)
            selected_indices.extend(novel.tolist())
        selected_indices = np.asarray(sorted(set(selected_indices)), np.int64)
        self._region_seed_candidates += int(len(unique))
        self._region_seed_prefiltered += int(len(unique) - len(selected_indices))
        camera = np.asarray(frame.world_from_camera[:3, 3], np.float64)
        touched_parent_classes = set()
        for index in selected_indices:
            record = unique[index]
            weight = cell_weights[index]
            coordinate_sum = coordinate_sums[index]
            outer_sum = outer_sums[index]
            center = coordinate_sum / max(weight, 1.0e-12)
            self._upsert_region_seed(
                int(record[0]),
                int(record[1]),
                float(weight),
                coordinate_sum,
                outer_sum,
                1,
                frame.frame_id,
                self._view_bit(camera, center),
                camera,
                camera,
                enforce_budget=False,
            )
            touched_parent_classes.add((int(record[0]), int(record[1])))
        # Enforce a parent/class budget once per frame rather than once per
        # occupied cell.  The latter turned top-2 evidence integration into
        # O(number_of_seeds^2) dictionary scans without changing semantics.
        for parent_component_id, class_id in sorted(touched_parent_classes):
            self._enforce_region_seed_budget(parent_component_id, class_id)

    def _migrate_region_seeds(
        self, source_component_id: int, result_component_id: int
    ) -> None:
        migrating = [
            self._region_seeds[seed_id]
            for seed_id in sorted(
                self._region_seed_ids_by_parent.get(int(source_component_id), set())
            )
            if seed_id in self._region_seeds
        ]
        for seed in migrating:
            old_group_key = (seed.parent_component_id, seed.class_id)
            old_group = self._region_seed_ids_by_parent_class.get(old_group_key)
            if old_group is not None:
                old_group.discard(seed.seed_id)
                if not old_group:
                    self._region_seed_ids_by_parent_class.pop(old_group_key, None)
            old_parent_group = self._region_seed_ids_by_parent.get(
                seed.parent_component_id
            )
            if old_parent_group is not None:
                old_parent_group.discard(seed.seed_id)
                if not old_parent_group:
                    self._region_seed_ids_by_parent.pop(seed.parent_component_id, None)
            old_key = self._region_seed_key(
                seed.parent_component_id, seed.class_id, seed.center
            )
            if self._region_seed_key_to_id.get(old_key) == seed.seed_id:
                self._region_seed_key_to_id.pop(old_key, None)
            seed.parent_component_id = int(result_component_id)
            seed.revision += 1
            new_key = self._region_seed_key(
                seed.parent_component_id, seed.class_id, seed.center
            )
            existing_id = self._region_seed_key_to_id.get(new_key)
            if existing_id is None or existing_id == seed.seed_id:
                self._region_seed_key_to_id[new_key] = seed.seed_id
                self._region_seed_ids_by_parent_class.setdefault(
                    (seed.parent_component_id, seed.class_id), set()
                ).add(seed.seed_id)
                self._region_seed_ids_by_parent.setdefault(
                    seed.parent_component_id, set()
                ).add(seed.seed_id)
            else:
                existing = self._region_seeds[existing_id]
                existing.weight += seed.weight
                existing.coordinate_sum += seed.coordinate_sum
                existing.outer_sum += seed.outer_sum
                existing.observations = max(existing.observations, seed.observations)
                existing.last_frame_id = max(existing.last_frame_id, seed.last_frame_id)
                existing.view_mask |= seed.view_mask
                existing.camera_min = np.minimum(existing.camera_min, seed.camera_min)
                existing.camera_max = np.maximum(existing.camera_max, seed.camera_max)
                existing.revision += 1
                self._region_seeds.pop(seed.seed_id, None)
            self._region_seed_lineage_migrations += 1
        if migrating:
            for class_id in sorted({seed.class_id for seed in migrating}):
                self._enforce_region_seed_budget(result_component_id, class_id)
            self._invalidate_regions()

    @staticmethod
    def _cached_mode_center(mode: _LocalSemanticMode, mode_moment_cache=None):
        if mode_moment_cache is None:
            return mode.center
        key = (int(mode.mode_id), int(mode.revision))
        cached = mode_moment_cache.get(key)
        if cached is None:
            center = mode.center
            mode_moment_cache[key] = (center, None)
            return center
        return cached[0]

    @staticmethod
    def _cached_mode_moments(mode: _LocalSemanticMode, mode_moment_cache=None):
        if mode_moment_cache is None:
            return mode.center, mode.covariance()
        key = (int(mode.mode_id), int(mode.revision))
        cached = mode_moment_cache.get(key)
        if cached is None:
            center = mode.center
            covariance = mode.outer_sum / max(mode.weight, 1.0e-12) - np.outer(
                center, center
            )
            covariance = 0.5 * (covariance + covariance.T)
            cached = (center, covariance)
            mode_moment_cache[key] = cached
        elif cached[1] is None:
            center = cached[0]
            covariance = mode.outer_sum / max(mode.weight, 1.0e-12) - np.outer(
                center, center
            )
            covariance = 0.5 * (covariance + covariance.T)
            cached = (center, covariance)
            mode_moment_cache[key] = cached
        return cached

    @staticmethod
    def _incoming_mode_moments(
        weight: float,
        coordinate_sum: np.ndarray,
        outer_sum: np.ndarray,
        center: Optional[np.ndarray] = None,
    ):
        if center is None:
            center = coordinate_sum / max(weight, 1.0e-12)
        covariance = outer_sum / max(weight, 1.0e-12) - np.outer(center, center)
        covariance = 0.5 * (covariance + covariance.T)
        return center, covariance

    def _mode_match_distance(
        self,
        mode: _LocalSemanticMode,
        weight: float,
        coordinate_sum: np.ndarray,
        outer_sum: np.ndarray,
        *,
        incoming_moments=None,
        mode_moment_cache=None,
    ) -> Tuple[float, float]:
        self._mode_match_candidates += 1
        if incoming_moments is None:
            center = coordinate_sum / max(weight, 1.0e-12)
            covariance = None
        else:
            center, covariance = incoming_moments
        mode_center = self._cached_mode_center(mode, mode_moment_cache)
        delta = center - mode_center
        distance = float(np.linalg.norm(delta))
        if distance > self.config.mode_match_max_distance_m:
            return float("inf"), distance
        self._mode_match_mahalanobis_tests += 1
        if covariance is None:
            _, covariance = self._incoming_mode_moments(
                weight, coordinate_sum, outer_sum, center
            )
        _, mode_covariance = self._cached_mode_moments(mode, mode_moment_cache)
        floor = self.config.mode_covariance_floor_m**2
        joint = mode_covariance + covariance + np.eye(3) * (2.0 * floor)
        mahalanobis = float(delta @ np.linalg.solve(joint, delta))
        return mahalanobis, distance

    def _best_local_mode_match(
        self,
        parent_component_id: int,
        class_id: int,
        weight: float,
        coordinate_sum: np.ndarray,
        outer_sum: np.ndarray,
        center: np.ndarray,
        mode_moment_cache=None,
    ):
        """Return the unchanged best match while solving one candidate batch.

        Candidate discovery already evaluates the Euclidean gate.  Reusing those
        distances avoids a second norm per candidate, and NumPy's stacked solve
        removes the Python dispatch around each independent 3x3 system.  The
        final key is still evaluated in mode-ID order with the original scalar
        arithmetic so ties and threshold decisions remain unchanged.
        """
        candidates = self._candidate_local_mode_distances(
            parent_component_id,
            class_id,
            center,
            mode_moment_cache=mode_moment_cache,
        )
        if not candidates:
            return None
        _, covariance = self._incoming_mode_moments(
            weight, coordinate_sum, outer_sum, center
        )
        floor_term = np.eye(3) * (2.0 * self.config.mode_covariance_floor_m**2)
        deltas = []
        joints = []
        for mode, _ in candidates:
            mode_center, mode_covariance = self._cached_mode_moments(
                mode, mode_moment_cache
            )
            deltas.append(center - mode_center)
            joints.append(mode_covariance + covariance + floor_term)
        delta_array = np.asarray(deltas, np.float64)
        solutions = np.linalg.solve(
            np.asarray(joints, np.float64), delta_array[..., None]
        )[..., 0]
        self._mode_match_candidates += len(candidates)
        self._mode_match_mahalanobis_tests += len(candidates)
        best = None
        threshold = self.config.mode_match_sigma**2
        for (mode, distance), delta, solution in zip(
            candidates, delta_array, solutions
        ):
            mahalanobis = float(delta @ solution)
            if (
                mahalanobis <= threshold
                and distance <= self.config.mode_match_max_distance_m
            ):
                key = (mahalanobis, distance, mode.mode_id)
                if best is None or key < best[0]:
                    best = (key, mode)
        return None if best is None else best[1]

    def _activate_mode_if_supported(self, mode: _LocalSemanticMode) -> None:
        if mode.state != "tentative":
            return
        if mode.observations >= self.config.mode_activation_observations and (
            bin(int(mode.view_mask)).count("1") >= self.config.mode_activation_view_bins
            or (
                self.config.mode_activation_use_baseline
                and np.linalg.norm(mode.camera_max - mode.camera_min)
                >= self.config.mode_activation_baseline_m
            )
        ):
            mode.state = "active"
            mode.revision += 1
            self._mode_activated += 1

    def _create_local_mode(
        self,
        parent_component_id: int,
        class_id: int,
        weight: float,
        coordinate_sum: np.ndarray,
        outer_sum: np.ndarray,
        frame_id: int,
        camera: np.ndarray,
    ) -> _LocalSemanticMode:
        mode_id = self._next_mode_id
        self._next_mode_id += 1
        center = coordinate_sum / max(weight, 1.0e-12)
        mode = _LocalSemanticMode(
            mode_id=mode_id,
            parent_component_id=int(parent_component_id),
            class_id=int(class_id),
            weight=float(weight),
            coordinate_sum=np.asarray(coordinate_sum, np.float64).copy(),
            outer_sum=np.asarray(outer_sum, np.float64).copy(),
            observations=1,
            last_frame_id=int(frame_id),
            last_update_step=self._selected_frame_step,
            view_mask=self._view_bit(camera, center),
            camera_min=np.asarray(camera, np.float64).copy(),
            camera_max=np.asarray(camera, np.float64).copy(),
        )
        self._local_modes[mode_id] = mode
        self._parent_mode_ids.setdefault(int(parent_component_id), set()).add(mode_id)
        self._index_mode(mode)
        self._mode_created += 1
        self._invalidate_regions()
        self._activate_mode_if_supported(mode)
        return mode

    def _update_local_mode(
        self,
        mode: _LocalSemanticMode,
        weight: float,
        coordinate_sum: np.ndarray,
        outer_sum: np.ndarray,
        frame_id: int,
        camera: np.ndarray,
    ) -> None:
        # _index_mode below compares against the old key and relocates only
        # when the center crosses a cell. Removing first needlessly deletes
        # and recreates an identical bucket on most repeated observations.
        mode.weight += float(weight)
        mode.coordinate_sum += coordinate_sum
        mode.outer_sum += outer_sum
        if mode.last_frame_id != int(frame_id):
            mode.observations += 1
            mode.last_frame_id = int(frame_id)
        mode.last_update_step = self._selected_frame_step
        mode.view_mask |= self._view_bit(camera, mode.center)
        mode.camera_min = np.minimum(mode.camera_min, camera)
        mode.camera_max = np.maximum(mode.camera_max, camera)
        mode.revision += 1
        self._mode_updated += 1
        self._invalidate_regions()
        self._activate_mode_if_supported(mode)
        self._index_mode(mode)

    def _merge_local_modes(
        self, first: _LocalSemanticMode, second: _LocalSemanticMode
    ) -> None:
        if second.mode_id < first.mode_id:
            first, second = second, first
        self._deindex_mode(first.mode_id)
        self._deindex_mode(second.mode_id)
        first.weight += second.weight
        first.coordinate_sum += second.coordinate_sum
        first.outer_sum += second.outer_sum
        # A native fuse can bring modes observed in the same frames together;
        # max is the conservative deterministic count without retaining a
        # frame-sized bitset in every map element.
        first.observations = max(first.observations, second.observations)
        first.last_frame_id = max(first.last_frame_id, second.last_frame_id)
        first.last_update_step = max(first.last_update_step, second.last_update_step)
        first.view_mask |= second.view_mask
        first.camera_min = np.minimum(first.camera_min, second.camera_min)
        first.camera_max = np.maximum(first.camera_max, second.camera_max)
        first.revision += 1
        if first.state != "active" and second.state == "active":
            first.state = "active"
        self._rollback_mode(second.mode_id, f"budget_merge_into:{first.mode_id}")
        self._mode_merged += 1
        self._invalidate_regions()
        self._activate_mode_if_supported(first)
        self._index_mode(first)

    def _mode_hellinger_squared(
        self,
        first: _LocalSemanticMode,
        second: _LocalSemanticMode,
        mode_moment_cache=None,
    ) -> float:
        floor = self.config.mode_covariance_floor_m**2
        first_center, first_covariance = self._cached_mode_moments(
            first, mode_moment_cache
        )
        second_center, second_covariance = self._cached_mode_moments(
            second, mode_moment_cache
        )
        first_covariance = first_covariance + np.eye(3) * floor
        second_covariance = second_covariance + np.eye(3) * floor
        mean_covariance = 0.5 * (first_covariance + second_covariance)
        delta = first_center - second_center
        first_sign, first_logdet = np.linalg.slogdet(first_covariance)
        second_sign, second_logdet = np.linalg.slogdet(second_covariance)
        mean_sign, mean_logdet = np.linalg.slogdet(mean_covariance)
        if min(first_sign, second_sign, mean_sign) <= 0:
            return 1.0
        distance = 0.125 * float(
            delta @ np.linalg.solve(mean_covariance, delta)
        ) + 0.5 * float(mean_logdet - 0.5 * (first_logdet + second_logdet))
        return float(np.clip(1.0 - np.exp(-max(distance, 0.0)), 0.0, 1.0))

    def _local_mode_budget(self, component) -> int:
        if component is None:
            return self.config.mode_max_per_component_class
        covariance = np.asarray(component["covariance"], np.float64)
        values = np.maximum(
            np.linalg.eigvalsh(covariance)[-2:],
            self.config.covariance_regularizer,
        )
        tangent_area = (
            np.pi
            * self.config.surface_extent_sigma**2
            * float(np.sqrt(values[0] * values[1]))
        )
        adaptive = int(np.ceil(tangent_area / self.config.mode_budget_area_m2))
        return min(
            self.config.mode_max_per_component_class,
            max(self.config.mode_min_per_component_class, adaptive),
        )

    def _enforce_local_mode_budget(
        self,
        parent_component_id: int,
        class_id: int,
        component=None,
        mode_moment_cache=None,
    ) -> None:
        budget = self._local_mode_budget(component)
        while True:
            modes = [
                self._local_modes[mode_id]
                for mode_id in sorted(
                    self._parent_mode_ids.get(int(parent_component_id), set())
                )
                if self._local_modes[mode_id].class_id == int(class_id)
                and self._local_modes[mode_id].state != "rolled_back"
            ]
            if len(modes) <= budget:
                return
            pair = None
            for first in modes:
                first_center = self._cached_mode_center(first, mode_moment_cache)
                for second in self._candidate_local_modes(
                    parent_component_id,
                    class_id,
                    first_center,
                    self.config.mode_merge_max_distance_m,
                    mode_moment_cache,
                ):
                    if second.mode_id <= first.mode_id:
                        continue
                    second_center = self._cached_mode_center(second, mode_moment_cache)
                    delta = first_center - second_center
                    distance = float(np.linalg.norm(delta))
                    if distance > self.config.mode_merge_max_distance_m:
                        continue
                    hellinger = self._mode_hellinger_squared(
                        first, second, mode_moment_cache
                    )
                    if hellinger > self.config.mode_merge_max_hellinger:
                        continue
                    key = (hellinger, distance, first.mode_id, second.mode_id)
                    if pair is None or key < pair[0]:
                        pair = (key, first, second)
            if pair is None:
                # Do not manufacture a broad ellipse across an unsupported
                # gap merely to satisfy a memory budget.  Discard the least
                # supported mode with a reversible journal event instead.
                weakest = min(
                    modes,
                    key=lambda mode: (
                        mode.state == "active",
                        mode.observations,
                        mode.weight,
                        mode.last_update_step,
                        mode.mode_id,
                    ),
                )
                self._rollback_mode(weakest.mode_id, "adaptive_budget_evict")
                continue
            self._merge_local_modes(pair[1], pair[2])

    def _integrate_local_modes(
        self,
        frame: SemanticFrame,
        points: np.ndarray,
        component_ids: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray,
        components_by_id: Optional[Mapping[int, Mapping]] = None,
        allow_create: bool = True,
    ) -> None:
        """Update bounded adaptive micro-Gaussians from transient batch cells."""
        keep = (component_ids != 0) & (weights > 0.0)
        if not np.any(keep):
            return
        selected_points = np.asarray(points[keep], np.float64)
        selected_ids = np.asarray(component_ids[keep], np.uint64)
        selected_labels = np.asarray(labels[keep], np.uint64)
        selected_weights = np.asarray(weights[keep], np.float64)
        cells = np.floor(selected_points / self.config.mode_batch_cell_m).astype(
            np.int64
        )
        order = np.lexsort(
            (
                selected_weights,
                selected_points[:, 2],
                selected_points[:, 1],
                selected_points[:, 0],
                cells[:, 2],
                cells[:, 1],
                cells[:, 0],
                selected_labels,
                selected_ids,
            )
        )
        selected_points = selected_points[order]
        selected_ids = selected_ids[order]
        selected_labels = selected_labels[order]
        selected_weights = selected_weights[order]
        cells = cells[order]
        if np.any(selected_ids > np.iinfo(np.int64).max):
            raise OverflowError("component ID exceeds deterministic coreset key range")
        records = np.column_stack(
            (
                selected_ids.astype(np.int64),
                selected_labels.astype(np.int64),
                cells,
            )
        )
        unique, inverse = _unique_sorted_rows(records)
        cell_weights = np.bincount(
            inverse, weights=selected_weights, minlength=len(unique)
        )
        weighted_points = selected_points * selected_weights[:, None]
        coordinate_sums = np.stack(
            [
                np.bincount(
                    inverse,
                    weights=weighted_points[:, axis],
                    minlength=len(unique),
                )
                for axis in range(3)
            ],
            axis=1,
        )
        outer_sums = np.zeros((len(unique), 3, 3), np.float64)
        for row in range(3):
            for column in range(row, 3):
                values = np.bincount(
                    inverse,
                    weights=(
                        selected_points[:, row]
                        * selected_points[:, column]
                        * selected_weights
                    ),
                    minlength=len(unique),
                )
                outer_sums[:, row, column] = values
                outer_sums[:, column, row] = values
        if self.config.mode_frame_evidence_power != 1.0:
            # Pixels in one projected cell and frame are correlated evidence,
            # not independent views.  Apply the same bounded power-law
            # coreset principle as the parent component table while scaling
            # all sufficient statistics together so centers/covariances stay
            # exactly unchanged.
            scale = np.power(
                np.maximum(cell_weights, 1.0e-12),
                self.config.mode_frame_evidence_power - 1.0,
            )
            cell_weights *= scale
            coordinate_sums *= scale[:, None]
            outer_sums *= scale[:, None, None]
        camera = np.asarray(frame.world_from_camera[:3, 3], np.float64)
        touched = set()
        mode_moment_cache = {}
        for record, weight, coordinate_sum, outer_sum in zip(
            unique, cell_weights, coordinate_sums, outer_sums
        ):
            parent_component_id = int(record[0])
            class_id = int(record[1])
            center = coordinate_sum / max(weight, 1.0e-12)
            mode = self._best_local_mode_match(
                parent_component_id,
                class_id,
                weight,
                coordinate_sum,
                outer_sum,
                center,
                mode_moment_cache,
            )
            if mode is not None:
                self._update_local_mode(
                    mode,
                    weight,
                    coordinate_sum,
                    outer_sum,
                    frame.frame_id,
                    camera,
                )
            elif not allow_create:
                # A rank-2 hypothesis may corroborate a local semantic mode
                # that was born from causal top-1 evidence, but can never
                # manufacture spatial support by itself.
                continue
            else:
                self._create_local_mode(
                    parent_component_id,
                    class_id,
                    weight,
                    coordinate_sum,
                    outer_sum,
                    frame.frame_id,
                    camera,
                )
            touched.add((parent_component_id, class_id))
        for parent_component_id, class_id in sorted(touched):
            self._enforce_local_mode_budget(
                parent_component_id,
                class_id,
                (
                    None
                    if components_by_id is None
                    else components_by_id.get(parent_component_id)
                ),
                mode_moment_cache,
            )

    def _validate_local_modes(self, components) -> None:
        if not self.config.adaptive_spatial_modes:
            return
        floor = self.config.covariance_regularizer
        gate = self.config.support_sigma**2
        invalid = self._mode_support_validation_cache.invalid_modes(
            components, self._parent_mode_ids, self._local_modes, floor=floor, gate=gate)
        for mode_id in invalid:
            self._rollback_mode(mode_id, "outside_fused_parent_support")

    def _globally_balanced_evidence(self) -> Dict[int, Dict[int, float]]:
        """Return bounded prediction-frequency-balanced decode evidence.

        The prior is derived only from accumulated low-dimensional map
        evidence, never GT. Median-relative symmetric clipping avoids the
        unbounded inverse-frequency amplification that would turn isolated
        hallucinations into rare-class surfaces.
        """
        base_evidence = self._prototype_adjusted_evidence(self._evidence)
        base_evidence = self._view_consensus_adjusted_evidence(base_evidence)
        power = self.config.semantic_global_balance_power
        if power <= 0.0 or not base_evidence:
            return base_evidence
        class_mass: Dict[int, float] = {}
        for table in base_evidence.values():
            for class_id, value in table.items():
                if class_id > 0 and value > 0.0:
                    class_mass[class_id] = class_mass.get(class_id, 0.0) + value
        if not class_mass:
            return base_evidence
        reference = float(np.median(np.asarray(list(class_mass.values()), np.float64)))
        maximum = self.config.semantic_global_balance_max_gain
        gains = {
            class_id: float(
                np.clip(
                    (reference / max(value, 1.0e-12)) ** power,
                    1.0 / maximum,
                    maximum,
                )
            )
            for class_id, value in class_mass.items()
        }
        return {
            component_id: {
                class_id: float(value * gains.get(class_id, 1.0))
                for class_id, value in table.items()
            }
            for component_id, table in base_evidence.items()
        }

    def _view_consensus_adjusted_evidence(
        self, evidence: Mapping[int, Mapping[int, float]]
    ) -> Dict[int, Dict[int, float]]:
        """Discount class evidence concentrated in fewer independent views.

        Active local modes already carry a causal azimuth-view bit mask.  The
        adjustment uses only those low-dimensional masks and parent class
        scores: no image/language features or ground truth enter the map.  A
        component's best-supported class is unchanged in scale; alternatives
        observed from fewer independent directions receive a bounded relative
        discount.  ``power=0`` returns the original mapping object verbatim.
        """
        power = self.config.semantic_view_consensus_power
        if power <= 0.0 or not evidence:
            return evidence
        adjusted: Dict[int, Dict[int, float]] = {}
        for component_id, table in evidence.items():
            view_masks: Dict[int, int] = {}
            for mode_id in sorted(self._parent_mode_ids.get(int(component_id), set())):
                mode = self._local_modes.get(mode_id)
                if mode is None or mode.state != "active":
                    continue
                view_masks[mode.class_id] = view_masks.get(mode.class_id, 0) | int(
                    mode.view_mask
                )
            view_counts = {
                int(class_id): max(bin(view_masks.get(int(class_id), 0)).count("1"), 1)
                for class_id in table
            }
            maximum_views = max(view_counts.values(), default=1)
            adjusted[int(component_id)] = {
                int(class_id): float(
                    value * (view_counts[int(class_id)] / maximum_views) ** power
                )
                for class_id, value in table.items()
            }
        return adjusted

    def _context_evidence(self, components) -> Dict[int, Dict[int, float]]:
        """Boundary-preserving low-dimensional propagation on occupied GMMs."""
        base_evidence = self._globally_balanced_evidence()
        if not self.config.semantic_graph_refinement or len(components) < 2:
            return base_evidence
        ordered = sorted(components, key=lambda item: int(item["component_id"]))
        component_ids = np.asarray(
            [item["component_id"] for item in ordered], np.uint64
        )
        means = np.asarray([item["mean"] for item in ordered], np.float64)
        covariance = np.asarray([item["covariance"] for item in ordered], np.float64)
        class_count = 1 + max(
            (
                class_id
                for component_id in component_ids
                for class_id in base_evidence.get(int(component_id), {})
            ),
            default=0,
        )
        if class_count <= 1:
            return base_evidence
        probabilities = np.zeros((len(ordered), class_count), np.float64)
        totals = np.zeros(len(ordered), np.float64)
        for index, component_id in enumerate(component_ids):
            table = base_evidence.get(int(component_id), {})
            totals[index] = sum(table.values())
            if totals[index] > 0.0:
                for class_id, value in table.items():
                    probabilities[index, int(class_id)] = value / totals[index]
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, self.config.covariance_regularizer)
        normals = vectors[:, :, 0]
        k = min(self.config.graph_neighbors + 1, len(ordered))
        neighbors = cKDTree(means).query(means, k=k)[1]
        if k == 1:
            neighbors = neighbors[:, None]
        edge_candidates = set()
        for first in range(len(ordered)):
            for second in np.atleast_1d(neighbors[first]):
                second = int(second)
                if first != second:
                    edge_candidates.add((min(first, second), max(first, second)))
        adjacency = [[] for _ in ordered]
        for first, second in sorted(edge_candidates):
            if totals[first] <= 0.0 or totals[second] <= 0.0:
                continue
            delta = means[second] - means[first]
            distance = float(np.linalg.norm(delta))
            if distance <= 1.0e-12:
                direction = np.zeros(3, np.float64)
            else:
                direction = delta / distance
            first_radius = float(
                np.sqrt(max(direction @ covariance[first] @ direction, 0.0))
            )
            second_radius = float(
                np.sqrt(max(direction @ covariance[second] @ direction, 0.0))
            )
            if (
                distance
                > self.config.graph_support_scale * (first_radius + second_radius)
                + self.config.graph_max_plane_gap_m
            ):
                continue
            normal_alignment = abs(float(normals[first] @ normals[second]))
            if normal_alignment < self.config.graph_normal_cosine:
                continue
            plane_gap = max(
                abs(float(delta @ normals[first])),
                abs(float(delta @ normals[second])),
            )
            thickness = np.sqrt(values[first, 0]) + np.sqrt(values[second, 0])
            if plane_gap > (
                self.config.graph_max_plane_gap_m
                + self.config.graph_support_scale * thickness
            ):
                continue
            normalized_distance = distance / max(first_radius + second_radius, 1.0e-6)
            weight = float(
                np.exp(-0.5 * normalized_distance * normalized_distance)
                * normal_alignment
            )
            if self.config.graph_update_rule == "anchored_bilateral":
                # Bhattacharyya affinity of ORIGINAL sparse class evidence.
                # Never infer semantic compatibility merely from a shared
                # broad tangent plane.  No class-specific prior/embedding.
                affinity = float(np.sqrt(probabilities[first] * probabilities[second]).sum())
                weight *= min(max(affinity, 0.0), 1.0)
                if weight <= 0.0:
                    continue
            adjacency[first].append((second, weight))
            adjacency[second].append((first, weight))
        self._graph_edges = sum(len(items) for items in adjacency) // 2
        original = probabilities.copy()
        for _ in range(self.config.graph_iterations):
            updated = probabilities.copy()
            anchored = self.config.graph_update_rule == "anchored_bilateral"
            # Fixed observation confidence makes the anchored update a
            # bounded restart diffusion rather than recurrent self-belief.
            sorted_probability = np.sort(original if anchored else probabilities, axis=1)
            margin = sorted_probability[:, -1] - (
                sorted_probability[:, -2] if class_count > 1 else 0.0
            )
            confidence = np.maximum(margin, 0.0) ** self.config.graph_confidence_power
            for index, items in enumerate(adjacency):
                if not items or totals[index] <= 0.0:
                    continue
                indices = np.asarray([item[0] for item in items], np.int64)
                weights = np.asarray([item[1] for item in items], np.float64)
                weights *= np.maximum(confidence[indices], 0.05)
                denominator = float(weights.sum())
                if denominator <= 0.0:
                    continue
                message = (
                    np.sum(probabilities[indices] * weights[:, None], axis=0)
                    / denominator
                )
                # Only uncertain components move appreciably.  High-margin
                # small objects and real discontinuities remain fixed.
                alpha = self.config.graph_alpha * (1.0 - confidence[index])
                unary = original[index] if anchored else probabilities[index]
                updated[index] = (1.0 - alpha) * unary + alpha * message
                updated[index] /= max(updated[index].sum(), 1.0e-12)
            probabilities = updated
        original_labels = np.argmax(original, axis=1)
        refined_labels = np.argmax(probabilities, axis=1)
        self._graph_label_changes = int(
            np.count_nonzero((original_labels != refined_labels) & (totals > 0.0))
        )
        refined = {}
        for index, component_id in enumerate(component_ids):
            if totals[index] <= 0.0:
                continue
            classes = [
                class_id
                for class_id in range(1, class_count)
                if probabilities[index, class_id] > 0.0
            ]
            classes = sorted(
                classes,
                key=lambda class_id: (-probabilities[index, class_id], class_id),
            )[: self.config.top_k_classes]
            refined[int(component_id)] = {
                class_id: float(probabilities[index, class_id]) for class_id in classes
            }
        return refined

    def _assign(self, points: np.ndarray, components, return_second: bool = False):
        if not components or len(points) == 0:
            empty_ids = np.zeros(len(points), np.uint64)
            empty_scores = np.zeros(len(points), np.float64)
            return (
                (empty_ids, empty_scores, empty_scores.copy())
                if return_second
                else (empty_ids, empty_scores)
            )
        ordered = sorted(components, key=lambda item: int(item["component_id"]))
        if self.config.semantic_candidate_strategy in {
            "support_ellipsoid",
            "support_ellipsoid_fallback",
        }:
            ordered = [item for item in ordered if not bool(item.get("is_free", False))]
            if not ordered:
                empty_ids = np.zeros(len(points), np.uint64)
                empty_scores = np.zeros(len(points), np.float64)
                return (
                    (empty_ids, empty_scores, empty_scores.copy())
                    if return_second
                    else (empty_ids, empty_scores)
                )
        if self.config.semantic_candidate_strategy == "support_ellipsoid":
            result = query_occupied_ellipsoid_support(
                points,
                ordered,
                support_sigma=self.config.support_sigma,
                covariance_regularizer=self.config.covariance_regularizer,
                minimum_likelihood=self.config.minimum_likelihood,
            )
            diagnostics = result.diagnostics
            self._candidate_ellipsoid_queries += diagnostics.query_points
            self._candidate_ellipsoid_components += diagnostics.occupied_components
            self._candidate_ellipsoid_broad += diagnostics.broad_phase_candidates
            self._candidate_ellipsoid_aabb += diagnostics.aabb_candidates
            self._candidate_ellipsoid_exact += diagnostics.exact_tests
            self._candidate_ellipsoid_accepted += diagnostics.accepted_candidates
            if return_second:
                return (
                    result.component_ids,
                    result.likelihoods,
                    result.second_likelihoods,
                )
            return result.component_ids, result.likelihoods
        ids, means, covariance = self._component_arrays(ordered)
        tree = cKDTree(means)
        k = min(self.config.candidate_components, len(means))
        _, candidates = tree.query(points, k=k)
        if k == 1:
            candidates = candidates[:, None]
        best_ids = np.zeros(len(points), np.uint64)
        best_scores = np.zeros(len(points), np.float64)
        second_scores = np.zeros(len(points), np.float64) if return_second else None
        gate = self.config.support_sigma**2
        eye = np.eye(3, dtype=np.float64) * self.config.covariance_regularizer
        # Invert each visible component once.  Indexing covariance[indices]
        # inside the candidate loop used to repeat the same 3x3 inversion for
        # every point/rank pair (hundreds of thousands of inversions/frame).
        inverse_covariance = np.linalg.inv(covariance + eye[None])
        for rank in range(k):
            indices = candidates[:, rank]
            delta = points - means[indices]
            mahalanobis = np.einsum(
                "ni,nij,nj->n", delta, inverse_covariance[indices], delta
            )
            score = np.exp(-0.5 * mahalanobis)
            accepted = (mahalanobis <= gate) & (score >= self.config.minimum_likelihood)
            better = accepted & (
                (score > best_scores)
                | ((score == best_scores) & (ids[indices] < best_ids))
            )
            if return_second:
                previous_best = best_scores.copy()
                second_scores[better] = np.maximum(
                    second_scores[better], previous_best[better]
                )
                runner_up = accepted & ~better
                second_scores[runner_up] = np.maximum(
                    second_scores[runner_up], score[runner_up]
                )
            best_ids[better] = ids[indices[better]]
            best_scores[better] = score[better]
        if self.config.semantic_candidate_strategy == "support_ellipsoid_fallback":
            missing_rows = np.flatnonzero(best_ids == 0)
            if len(missing_rows):
                result = query_occupied_ellipsoid_support(
                    points[missing_rows],
                    ordered,
                    support_sigma=self.config.support_sigma,
                    covariance_regularizer=self.config.covariance_regularizer,
                    minimum_likelihood=self.config.minimum_likelihood,
                )
                diagnostics = result.diagnostics
                self._candidate_ellipsoid_queries += diagnostics.query_points
                self._candidate_ellipsoid_components += diagnostics.occupied_components
                self._candidate_ellipsoid_broad += diagnostics.broad_phase_candidates
                self._candidate_ellipsoid_aabb += diagnostics.aabb_candidates
                self._candidate_ellipsoid_exact += diagnostics.exact_tests
                self._candidate_ellipsoid_accepted += diagnostics.accepted_candidates
                self._candidate_ellipsoid_fallback_queries += diagnostics.query_points
                self._candidate_ellipsoid_fallback_broad += (
                    diagnostics.broad_phase_candidates
                )
                self._candidate_ellipsoid_fallback_aabb += diagnostics.aabb_candidates
                self._candidate_ellipsoid_fallback_exact += diagnostics.exact_tests
                self._candidate_ellipsoid_fallback_accepted += (
                    diagnostics.accepted_candidates
                )
                recovered = result.component_ids != 0
                recovered_rows = missing_rows[recovered]
                best_ids[recovered_rows] = result.component_ids[recovered]
                best_scores[recovered_rows] = result.likelihoods[recovered]
                if second_scores is not None:
                    second_scores[recovered_rows] = result.second_likelihoods[recovered]
                self._candidate_ellipsoid_fallback_recovered += int(
                    np.count_nonzero(recovered)
                )
        if self.config.semantic_candidate_strategy == "support_aabb":
            bounds_available = all(
                "bounds_min" in item and "bounds_max" in item for item in ordered
            )
            if bounds_available:
                bounds_min = np.asarray(
                    [item["bounds_min"] for item in ordered], np.float64
                )
                bounds_max = np.asarray(
                    [item["bounds_max"] for item in ordered], np.float64
                )
                self._assign_support_aabb_candidates(
                    points,
                    ids,
                    means,
                    inverse_covariance,
                    bounds_min,
                    bounds_max,
                    best_ids,
                    best_scores,
                    second_scores,
                )
        if return_second:
            return best_ids, best_scores, second_scores
        return best_ids, best_scores

    def _assign_support_aabb_candidates(
        self,
        points: np.ndarray,
        ids: np.ndarray,
        means: np.ndarray,
        inverse_covariance: np.ndarray,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        best_ids: np.ndarray,
        best_scores: np.ndarray,
        second_scores: Optional[np.ndarray],
    ) -> None:
        """Augment mean-kNN with exact native support-AABB candidates.

        Long, anisotropic Gaussians can cover a point even when their mean is
        not one of the nearest means.  Native R-tree snapshots already expose
        the support bounds used by GMMap.  A frame-local uniform hash retrieves
        every component whose support AABB intersects the point cell; the
        original mean-kNN result remains as a deterministic fallback.
        """

        cell_m = self.config.semantic_candidate_cell_m
        point_cells = np.floor(points / cell_m).astype(np.int64)
        occupied_cells = {tuple(int(value) for value in row) for row in point_cells}
        buckets: Dict[Tuple[int, int, int], list] = {}
        global_candidates = []
        for component_index in range(len(ids)):
            lower = np.floor(bounds_min[component_index] / cell_m).astype(np.int64)
            upper = np.floor(bounds_max[component_index] / cell_m).astype(np.int64)
            extents = upper - lower + 1
            cell_count = int(np.prod(extents, dtype=np.int64))
            if cell_count > self.config.semantic_candidate_max_cells_per_component:
                global_candidates.append(component_index)
                continue
            for x in range(int(lower[0]), int(upper[0]) + 1):
                for y in range(int(lower[1]), int(upper[1]) + 1):
                    for z in range(int(lower[2]), int(upper[2]) + 1):
                        key = (x, y, z)
                        if key in occupied_cells:
                            buckets.setdefault(key, []).append(component_index)
        rows_by_cell: Dict[Tuple[int, int, int], list] = {}
        for row, cell in enumerate(point_cells):
            rows_by_cell.setdefault(tuple(int(value) for value in cell), []).append(row)
        gate = self.config.support_sigma**2
        recovered_before = best_ids == 0
        for key in sorted(rows_by_cell):
            rows = np.asarray(rows_by_cell[key], np.int64)
            candidate_indices = sorted(
                set(buckets.get(key, ())) | set(global_candidates)
            )
            if not candidate_indices:
                continue
            self._candidate_support_cells += 1
            self._candidate_support_tests += len(rows) * len(candidate_indices)
            for component_index in candidate_indices:
                inside = np.all(points[rows] >= bounds_min[component_index], axis=1)
                inside &= np.all(points[rows] <= bounds_max[component_index], axis=1)
                if not np.any(inside):
                    continue
                selected_rows = rows[inside]
                delta = points[selected_rows] - means[component_index]
                mahalanobis = np.einsum(
                    "ni,ij,nj->n",
                    delta,
                    inverse_covariance[component_index],
                    delta,
                )
                score = np.exp(-0.5 * mahalanobis)
                accepted = (mahalanobis <= gate) & (
                    score >= self.config.minimum_likelihood
                )
                if not np.any(accepted):
                    continue
                accepted_rows = selected_rows[accepted]
                accepted_score = score[accepted]
                better = (accepted_score > best_scores[accepted_rows]) | (
                    (accepted_score == best_scores[accepted_rows])
                    & (ids[component_index] < best_ids[accepted_rows])
                )
                if second_scores is not None:
                    previous = best_scores[accepted_rows].copy()
                    second_scores[accepted_rows[better]] = np.maximum(
                        second_scores[accepted_rows[better]], previous[better]
                    )
                    runner_rows = accepted_rows[~better]
                    second_scores[runner_rows] = np.maximum(
                        second_scores[runner_rows], accepted_score[~better]
                    )
                update_rows = accepted_rows[better]
                best_ids[update_rows] = ids[component_index]
                best_scores[update_rows] = accepted_score[better]
        self._candidate_support_queries += len(points)
        self._candidate_support_recovered += int(
            np.count_nonzero(recovered_before & (best_ids != 0))
        )

    def _assign_sparse_responsibilities(
        self, points: np.ndarray, components
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return conservative top-M occupied-component mixture support.

        The per-point mass equals the original best-component likelihood, so
        increasing M never manufactures semantic evidence.  Only the parent
        sparse class table consumes these responsibilities; boundary-local
        modes continue to use deterministic top-1 assignment.
        """
        count = min(
            self.config.semantic_assignment_components,
            self.config.candidate_components,
            len(components),
        )
        if count <= 1 or len(points) == 0 or not components:
            ids, score = self._assign(points, components)
            return ids[:, None], score[:, None]
        ids, means, covariance = self._component_arrays(components)
        tree = cKDTree(means)
        candidate_count = min(self.config.candidate_components, len(means))
        _, candidates = tree.query(points, k=candidate_count)
        if candidate_count == 1:
            candidates = candidates[:, None]
        inverse_covariance = np.linalg.inv(
            covariance
            + np.eye(3, dtype=np.float64)[None] * self.config.covariance_regularizer
        )
        scores = np.zeros((len(points), candidate_count), np.float64)
        gate = self.config.support_sigma**2
        for rank in range(candidate_count):
            indices = candidates[:, rank]
            delta = points - means[indices]
            mahalanobis = np.einsum(
                "ni,nij,nj->n", delta, inverse_covariance[indices], delta
            )
            likelihood = np.exp(-0.5 * mahalanobis)
            accepted = (mahalanobis <= gate) & (
                likelihood >= self.config.minimum_likelihood
            )
            scores[:, rank] = np.where(accepted, likelihood, 0.0)
        selected_ids = np.zeros((len(points), count), np.uint64)
        selected_scores = np.zeros((len(points), count), np.float64)
        remaining = scores.copy()
        candidate_ids = ids[candidates]
        maximum_id = np.iinfo(np.uint64).max
        for output_rank in range(count):
            best = np.max(remaining, axis=1)
            tied_ids = np.where(
                (remaining == best[:, None]) & (best[:, None] > 0.0),
                candidate_ids,
                maximum_id,
            )
            chosen_id = np.min(tied_ids, axis=1)
            chosen_column = np.argmin(tied_ids, axis=1)
            valid = chosen_id != maximum_id
            rows = np.flatnonzero(valid)
            selected_ids[rows, output_rank] = chosen_id[rows]
            selected_scores[rows, output_rank] = best[rows]
            remaining[rows, chosen_column[rows]] = 0.0
        best_support = selected_scores[:, :1].copy()
        posterior = np.power(
            selected_scores,
            1.0 / self.config.semantic_assignment_temperature,
        )
        posterior_sum = posterior.sum(axis=1, keepdims=True)
        posterior = np.divide(
            posterior,
            np.maximum(posterior_sum, 1.0e-12),
            out=np.zeros_like(posterior),
            where=posterior_sum > 0.0,
        )
        keep = posterior >= self.config.semantic_assignment_min_responsibility
        keep[:, 0] |= best_support[:, 0] > 0.0
        posterior *= keep
        posterior /= np.maximum(posterior.sum(axis=1, keepdims=True), 1.0e-12)
        return selected_ids, posterior * best_support

    def integrate(self, frame: SemanticFrame, prediction: SemanticPrediction) -> None:
        self._entity_geometry_cache = None
        self._selected_frame_step += 1
        self._last_assignment_frame_id = None
        self._last_assignment_valid = None
        self._last_assignment_component_ids = np.empty(0, np.uint64)
        self._last_assignment_likelihood = np.empty(0, np.float64)
        geometry_views = frame.geometry_views or (
            GeometryView(
                depth_m=frame.depth_m,
                world_from_camera=frame.world_from_camera,
                intrinsics=frame.intrinsics,
            ),
        )
        batch_integrator = getattr(self.native_map, "integrate_depth_batch", None)
        if (
            self.config.geometry_view_batch_fusion
            and len(geometry_views) > 1
            and batch_integrator is not None
        ):
            depths = np.stack(
                [np.asarray(view.depth_m, np.float32) for view in geometry_views]
            )
            depths = np.ascontiguousarray(depths)
            depths[~np.isfinite(depths)] = 0.0
            poses = np.ascontiguousarray(
                np.stack(
                    [
                        np.asarray(view.world_from_camera, np.float32)
                        for view in geometry_views
                    ]
                )
            )
            batch_integrator(depths, poses)
        else:
            for geometry_view in geometry_views:
                depth = np.ascontiguousarray(
                    geometry_view.depth_m, np.float32
                ).copy()
                depth[~np.isfinite(depth)] = 0.0
                self.native_map.integrate_depth(
                    depth,
                    np.ascontiguousarray(
                        geometry_view.world_from_camera, np.float32
                    ),
                )
        if self.config.geometry_bounds_from_depth:
            # Geometry export must not disappear when the language frontend
            # abstains. Include every geometry view, not just the RGB frustum.
            for view in geometry_views:
                valid_depth = np.isfinite(view.depth_m) & (view.depth_m > 0)
                points_geometry = depth_to_world(view)[valid_depth]
                points_geometry = points_geometry[np.all(np.isfinite(points_geometry), axis=1)]
                if len(points_geometry):
                    low, high = points_geometry.min(axis=0), points_geometry.max(axis=0)
                    self._map_min = low if self._map_min is None else np.minimum(self._map_min, low)
                    self._map_max = high if self._map_max is None else np.maximum(self._map_max, high)
        self._consume_lineage()
        self._invalidate_regions()
        stride = self.config.semantic_stride
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
        valid &= np.asarray(prediction.labels) > 0
        selected = np.zeros(valid.shape, bool)
        selected[::stride, ::stride] = True
        valid &= selected
        points = depth_to_world(frame)[valid].astype(np.float64)
        if len(points) == 0:
            if self.config.adaptive_spatial_modes:
                self._expire_tentative_modes(self._selected_frame_step)
            return
        current_min = points.min(axis=0)
        current_max = points.max(axis=0)
        self._map_min = (
            current_min
            if self._map_min is None
            else np.minimum(self._map_min, current_min)
        )
        self._map_max = (
            current_max
            if self._map_max is None
            else np.maximum(self._map_max, current_max)
        )
        lower = points.min(axis=0) - self.config.support_sigma
        upper = points.max(axis=0) + self.config.support_sigma
        components = self.native_map.query_components(
            lower.astype(np.float32), upper.astype(np.float32), True
        )
        self._validate_local_modes(components)
        sparse_parent_ids = None
        sparse_parent_support = None
        if (
            self.config.semantic_assignment_components > 1
            and self.config.semantic_component_competition_power <= 0.0
        ):
            sparse_parent_ids, sparse_parent_support = (
                self._assign_sparse_responsibilities(points, components)
            )
            component_ids = sparse_parent_ids[:, 0]
            likelihood = sparse_parent_support.sum(axis=1)
            responsibility = np.ones(len(points), np.float64)
        elif self.config.semantic_component_competition_power > 0.0:
            component_ids, likelihood, second_likelihood = self._assign(
                points, components, return_second=True
            )
            responsibility = np.zeros(len(points), np.float64)
            assigned = likelihood > 0.0
            responsibility[assigned] = np.clip(
                1.0 - second_likelihood[assigned] / likelihood[assigned],
                0.0,
                1.0,
            )
            responsibility = np.power(
                responsibility,
                self.config.semantic_component_competition_power,
            )
            self._semantic_competition_points += int(np.count_nonzero(assigned))
            self._semantic_competition_zero_responsibility += int(
                np.count_nonzero(assigned & (responsibility == 0.0))
            )
            self._semantic_competition_responsibility_sum += float(
                responsibility[assigned].sum()
            )
        else:
            component_ids, likelihood = self._assign(points, components)
            responsibility = np.ones(len(points), np.float64)
        local_mode_likelihood = likelihood * responsibility
        self._last_assignment_frame_id = int(frame.frame_id)
        self._last_assignment_valid = valid.copy()
        self._last_assignment_component_ids = component_ids.copy()
        self._last_assignment_likelihood = likelihood.copy()
        semantic_likelihood = (
            likelihood
            if self.config.semantic_component_competition_scope == "local_modes"
            else local_mode_likelihood
        )
        primary_labels = np.asarray(prediction.labels)[valid]
        primary_confidence = np.asarray(prediction.confidence, np.float64)[valid]
        if self.config.instance_appearance_evidence:
            # Normalized chromaticity is much less sensitive to outdoor
            # exposure/shadow changes than raw intensity.  A diagonal second
            # moment is sufficient for a conservative bridge gate and costs
            # only seven scalars per occupied component including weight.
            rgb = np.asarray(frame.rgb, np.float64)[valid] / 255.0
            chromaticity = rgb / np.maximum(rgb.sum(axis=1, keepdims=True), 1.0e-6)
            appearance_valid = (component_ids > 0) & (likelihood > 0.0)
            if self.config.instance_appearance_label_ids:
                appearance_valid &= np.isin(
                    primary_labels, self.config.instance_appearance_label_ids
                )
            if np.any(appearance_valid):
                ids = component_ids[appearance_valid].astype(np.int64, copy=False)
                values = chromaticity[appearance_valid]
                appearance_weights = likelihood[appearance_valid]
                unique_ids, inverse_ids = np.unique(ids, return_inverse=True)
                grouped_weights = np.bincount(
                    inverse_ids, weights=appearance_weights, minlength=len(unique_ids)
                )
                grouped_sums = np.stack(
                    [
                        np.bincount(
                            inverse_ids,
                            weights=appearance_weights * values[:, channel],
                            minlength=len(unique_ids),
                        )
                        for channel in range(3)
                    ],
                    axis=1,
                )
                grouped_outer_sums = np.stack(
                    [
                        np.bincount(
                            inverse_ids,
                            weights=appearance_weights * values[:, channel] ** 2,
                            minlength=len(unique_ids),
                        )
                        for channel in range(3)
                    ],
                    axis=1,
                )
                for component_id, weight, value_sum, outer_sum in zip(
                    unique_ids, grouped_weights, grouped_sums, grouped_outer_sums
                ):
                    component_id = int(component_id)
                    self._appearance_weights[component_id] = (
                        self._appearance_weights.get(component_id, 0.0) + float(weight)
                    )
                    self._appearance_sums[component_id] = (
                        self._appearance_sums.get(component_id, np.zeros(3, np.float64))
                        + value_sum
                    )
                    self._appearance_outer_sums[component_id] = (
                        self._appearance_outer_sums.get(
                            component_id, np.zeros(3, np.float64)
                        )
                        + outer_sum
                    )
        evidence_labels, evidence_confidence = prediction.evidence(valid)
        self._unassigned_points += int(np.count_nonzero(component_ids == 0))
        evidence_count = evidence_labels.shape[1]
        evidence_component_ids = np.repeat(component_ids, evidence_count)
        evidence_likelihood = np.repeat(semantic_likelihood, evidence_count)
        local_evidence_likelihood = np.repeat(local_mode_likelihood, evidence_count)
        evidence_points = np.repeat(points, evidence_count, axis=0)
        flat_labels = evidence_labels.reshape(-1)
        flat_confidence = evidence_confidence.reshape(-1)
        rank_scale = np.ones(evidence_count, np.float64)
        rank_scale[1:] = self.config.semantic_secondary_evidence_scale
        evidence_rank_scale = np.tile(rank_scale, len(component_ids))
        if self.config.semantic_assignment_components > 1:
            if sparse_parent_ids is None or sparse_parent_support is None:
                parent_ids, parent_support = self._assign_sparse_responsibilities(
                    points, components
                )
            else:
                parent_ids = sparse_parent_ids
                parent_support = sparse_parent_support
            if self.config.semantic_component_competition_scope != "local_modes":
                parent_support *= responsibility[:, None]
            assignment_count = parent_ids.shape[1]
            parent_component_ids = np.repeat(
                parent_ids[:, :, None], evidence_count, axis=2
            ).reshape(-1)
            parent_likelihood = np.repeat(
                parent_support[:, :, None], evidence_count, axis=2
            ).reshape(-1)
            parent_points = np.broadcast_to(
                points[:, None, None, :],
                (len(points), assignment_count, evidence_count, 3),
            ).reshape(-1, 3)
            parent_labels = np.broadcast_to(
                evidence_labels[:, None, :],
                (len(points), assignment_count, evidence_count),
            ).reshape(-1)
            parent_confidence = np.broadcast_to(
                evidence_confidence[:, None, :],
                (len(points), assignment_count, evidence_count),
            ).reshape(-1)
            parent_rank_scale = np.tile(rank_scale, len(points) * assignment_count)
        else:
            parent_component_ids = evidence_component_ids
            parent_likelihood = evidence_likelihood
            parent_points = evidence_points
            parent_labels = flat_labels
            parent_confidence = flat_confidence
            parent_rank_scale = evidence_rank_scale
        pairs = np.stack(
            (parent_component_ids, parent_labels.astype(np.uint64)), axis=1
        )
        keep = (
            (parent_component_ids != 0)
            & (parent_labels > 0)
            & (parent_confidence > 0.0)
            & (parent_rank_scale > 0.0)
            & (parent_likelihood > 0.0)
        )
        if not np.any(keep):
            if self.config.adaptive_spatial_modes:
                self._expire_tentative_modes(self._selected_frame_step)
            return
        unique, inverse = np.unique(pairs[keep], axis=0, return_inverse=True)
        kept_weights = (
            parent_confidence[keep] * parent_likelihood[keep] * parent_rank_scale[keep]
        )
        weights = np.bincount(
            inverse,
            weights=kept_weights,
            minlength=len(unique),
        )
        kept_points = parent_points[keep]
        weighted_points = kept_points * kept_weights[:, None]
        coordinate_sums = np.stack(
            [
                np.bincount(
                    inverse,
                    weights=weighted_points[:, axis],
                    minlength=len(unique),
                )
                for axis in range(3)
            ],
            axis=1,
        )
        if self.config.adaptive_spatial_modes:
            components_by_id = {
                int(component["component_id"]): component for component in components
            }
            # Only causal top-1 evidence may birth a local semantic mode.
            self._integrate_local_modes(
                frame,
                points,
                component_ids,
                primary_labels,
                primary_confidence * local_mode_likelihood,
                components_by_id,
            )
            if self.config.mode_secondary_update_scale > 0.0 and evidence_count > 1:
                secondary_slice = slice(1, evidence_count)
                secondary_points = evidence_points.reshape(
                    len(points), evidence_count, 3
                )[:, secondary_slice].reshape(-1, 3)
                secondary_component_ids = evidence_component_ids.reshape(
                    len(points), evidence_count
                )[:, secondary_slice].reshape(-1)
                secondary_likelihood = local_evidence_likelihood.reshape(
                    len(points), evidence_count
                )[:, secondary_slice].reshape(-1)
                secondary_labels = evidence_labels[:, secondary_slice].reshape(-1)
                secondary_weights = (
                    evidence_confidence[:, secondary_slice].reshape(-1)
                    * secondary_likelihood
                    * self.config.mode_secondary_update_scale
                )
                updated_before = self._mode_updated
                self._integrate_local_modes(
                    frame,
                    secondary_points,
                    secondary_component_ids,
                    secondary_labels,
                    secondary_weights,
                    components_by_id,
                    allow_create=False,
                )
                self._mode_secondary_updates += self._mode_updated - updated_before
            if (
                self.config.semantic_region_prototypes
                and self.config.region_secondary_evidence_modes
                and evidence_count > 1
                and self.config.region_secondary_evidence_scale > 0.0
            ):
                seed_rank_scale = np.zeros(evidence_count, np.float64)
                seed_rank_scale[1:] = self.config.region_secondary_evidence_scale
                self._integrate_region_seeds(
                    frame,
                    evidence_points,
                    evidence_component_ids,
                    flat_labels,
                    flat_confidence
                    * local_evidence_likelihood
                    * np.tile(seed_rank_scale, len(component_ids)),
                )
        upper_products = np.stack(
            (
                kept_points[:, 0] * kept_points[:, 0],
                kept_points[:, 0] * kept_points[:, 1],
                kept_points[:, 0] * kept_points[:, 2],
                kept_points[:, 1] * kept_points[:, 1],
                kept_points[:, 1] * kept_points[:, 2],
                kept_points[:, 2] * kept_points[:, 2],
            ),
            axis=1,
        )
        upper_products *= kept_weights[:, None]
        upper_sums = np.stack(
            [
                np.bincount(
                    inverse,
                    weights=upper_products[:, term],
                    minlength=len(unique),
                )
                for term in range(6)
            ],
            axis=1,
        )
        outer_sums = np.empty((len(unique), 3, 3), np.float64)
        outer_sums[:, 0, 0] = upper_sums[:, 0]
        outer_sums[:, 0, 1] = outer_sums[:, 1, 0] = upper_sums[:, 1]
        outer_sums[:, 0, 2] = outer_sums[:, 2, 0] = upper_sums[:, 2]
        outer_sums[:, 1, 1] = upper_sums[:, 3]
        outer_sums[:, 1, 2] = outer_sums[:, 2, 1] = upper_sums[:, 4]
        outer_sums[:, 2, 2] = upper_sums[:, 5]
        if self.config.semantic_frame_evidence_power != 1.0:
            scale = np.power(
                np.maximum(weights, 1.0e-12),
                self.config.semantic_frame_evidence_power - 1.0,
            )
            weights *= scale
            coordinate_sums *= scale[:, None]
            outer_sums *= scale[:, None, None]
        self._integrate_cosine_prototypes(unique, weights)
        touched = set()
        for (component_id, class_id), weight, coordinate_sum, outer_sum in zip(
            unique, weights, coordinate_sums, outer_sums
        ):
            table = self._evidence.setdefault(int(component_id), {})
            table[int(class_id)] = table.get(int(class_id), 0.0) + float(weight)
            sum_table = self._semantic_sums.setdefault(int(component_id), {})
            sum_table[int(class_id)] = (
                sum_table.get(int(class_id), np.zeros(3, np.float64)) + coordinate_sum
            )
            outer_table = self._semantic_outer_sums.setdefault(int(component_id), {})
            outer_table[int(class_id)] = (
                outer_table.get(int(class_id), np.zeros((3, 3), np.float64)) + outer_sum
            )
            touched.add(int(component_id))
        for component_id in touched:
            table = self._evidence[component_id]
            if len(table) > self.config.top_k_classes:
                retained = sorted(table, key=lambda key: (-table[key], key))[
                    : self.config.top_k_classes
                ]
                self._evidence[component_id] = {key: table[key] for key in retained}
                self._semantic_sums[component_id] = {
                    key: self._semantic_sums[component_id][key] for key in retained
                }
                self._semantic_outer_sums[component_id] = {
                    key: self._semantic_outer_sums[component_id][key]
                    for key in retained
                }
                if component_id in self._cosine_prototypes:
                    self._cosine_prototypes[component_id] = (
                        self._normalize_sparse_scores(
                            {
                                key: self._cosine_prototypes[component_id].get(key, 0.0)
                                for key in retained
                            },
                            self.config.top_k_classes,
                        )
                    )
                for mode_id in sorted(self._parent_mode_ids.get(component_id, set())):
                    if self._local_modes[mode_id].class_id not in retained:
                        if (
                            self.config.semantic_region_prototypes
                            and self.config.region_retain_pruned_modes
                        ):
                            self._archive_pruned_mode_as_region_seed(
                                self._local_modes[mode_id]
                            )
                        self._rollback_mode(mode_id, "class_pruned_from_parent_top_k")
        if self.config.adaptive_spatial_modes:
            self._expire_tentative_modes(self._selected_frame_step)

    def predict(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, np.float64).reshape(-1, 3)
        if len(points) == 0:
            return np.empty(0, np.uint16), np.empty(0, np.float32)
        margin = self.config.support_sigma
        components = self.native_map.query_components(
            (points.min(axis=0) - margin).astype(np.float32),
            (points.max(axis=0) + margin).astype(np.float32),
            True,
        )
        component_ids, likelihood = self._assign(points, components)
        evidence = self._context_evidence(components)
        self._build_semantic_regions(components)
        labels = np.zeros(len(points), np.uint16)
        confidence = np.zeros(len(points), np.float32)
        for index, (component_id, support) in enumerate(zip(component_ids, likelihood)):
            table = evidence.get(int(component_id), {})
            if not table:
                continue
            class_id = min(table, key=lambda key: (-table[key], key))
            total = sum(table.values())
            labels[index] = int(class_id)
            confidence[index] = float(support * table[class_id] / max(total, 1.0e-12))
        if self.config.adaptive_spatial_modes:
            floor = self.config.mode_covariance_floor_m**2
            for component_id in sorted(
                set(int(value) for value in component_ids if value)
            ):
                point_indices = np.flatnonzero(component_ids == component_id)
                candidates = [
                    (int(mode_id) << 1, self._local_modes[mode_id])
                    for mode_id in sorted(
                        self._parent_mode_ids.get(component_id, set())
                    )
                    if self._local_modes[mode_id].state == "active"
                    and (
                        self._local_modes[mode_id].class_id
                        in evidence.get(component_id, {})
                        or mode_id in self._region_by_mode
                    )
                ]
                candidates.extend(
                    ((int(seed.seed_id) << 1) | 1, seed)
                    for seed in self._committed_region_seeds(component_id)
                )
                candidates.sort(key=lambda item: item[0])
                if not candidates or len(point_indices) == 0:
                    continue
                effective_weights = {
                    candidate_id: self._mode_effective_weight(mode)
                    for candidate_id, mode in candidates
                }
                maximum_weight = max(effective_weights.values())
                best_score = np.asarray(confidence[point_indices], np.float64).copy()
                best_label = labels[point_indices].copy()
                best_mode_id = np.full(len(point_indices), np.iinfo(np.int64).max)
                local_points = points[point_indices]
                for candidate_id, mode in candidates:
                    covariance = mode.covariance() + np.eye(3) * floor
                    values, vectors = np.linalg.eigh(covariance)
                    covariance = (
                        vectors * np.maximum(values, floor)[None, :]
                    ) @ vectors.T
                    inverse = np.linalg.inv(covariance)
                    delta = local_points - mode.center
                    distance = np.einsum("ni,ij,nj->n", delta, inverse, delta)
                    spatial = np.exp(-0.5 * distance)
                    prior = (
                        effective_weights[candidate_id] / max(maximum_weight, 1.0e-12)
                    ) ** self.config.mode_prior_power
                    score = likelihood[point_indices] * spatial * prior
                    accepted = (distance <= self.config.mode_support_sigma**2) & (
                        spatial >= self.config.mode_min_likelihood
                    )
                    better = accepted & (
                        (score > best_score)
                        | ((score == best_score) & (candidate_id < best_mode_id))
                    )
                    best_score[better] = score[better]
                    best_label[better] = mode.class_id
                    best_mode_id[better] = candidate_id
                changed = best_label != labels[point_indices]
                self._mode_decode_overrides += int(np.count_nonzero(changed))
                labels[point_indices] = best_label
                confidence[point_indices] = best_score.astype(np.float32)
        return labels, confidence

    def _mode_effective_weight(self, mode) -> float:
        """Return area-normalized, view-consistency-aware decode mass.

        ``mode.weight`` remains the exact spatial sufficient-statistic mass.
        Only its decode prior is normalized: power=1 preserves the historical
        total mass, while power=0 compares mean support per independent frame.
        Intermediate powers retain a sub-linear reward for repeated causal
        observations without letting a large single-view mask dominate.
        """
        observations = max(int(mode.observations), 1)
        return float(
            mode.weight
            * observations ** (self.config.mode_prior_observation_power - 1.0)
        )

    def _sample_semantic_mode(
        self, component, class_id: int, weight: float
    ) -> np.ndarray:
        """Deterministically sample a class mode on its parent tangent plane.

        The persistent map stores only weighted first/second moments.  Samples
        are a protocol-resolution export and are not retained or counted as
        map bytes.
        """
        center = np.asarray(component["mean"], np.float64)
        coordinate_sum = self._semantic_sums.get(
            int(component["component_id"]), {}
        ).get(class_id)
        if coordinate_sum is not None and weight > 0.0:
            center = coordinate_sum / weight
        outer_sum = self._semantic_outer_sums.get(
            int(component["component_id"]), {}
        ).get(class_id)
        if outer_sum is None or weight <= 0.0:
            return center[None]
        class_covariance = outer_sum / weight - np.outer(center, center)
        class_covariance = 0.5 * (class_covariance + class_covariance.T)
        parent_covariance = np.asarray(component["covariance"], np.float64)
        parent_values, parent_vectors = np.linalg.eigh(parent_covariance)
        parent_order = np.argsort(parent_values)[::-1]
        if self.config.surface_orientation_source == "semantic_mode":
            mode_values, mode_vectors = np.linalg.eigh(class_covariance)
            mode_order = np.argsort(mode_values)[::-1]
            axes = mode_vectors[:, mode_order[:2]]
            projected_values = np.maximum(mode_values[mode_order[:2]], 0.0)
        else:
            axes = parent_vectors[:, parent_order[:2]]
            parent_values = np.maximum(parent_values[parent_order[:2]], 0.0)
            projected_values = np.asarray(
                [axes[:, axis] @ class_covariance @ axes[:, axis] for axis in range(2)]
            )
            projected_values = np.minimum(
                np.maximum(projected_values, 0.0), parent_values
            )
        radii = self.config.surface_extent_sigma * np.sqrt(projected_values)
        if self.config.surface_sampling_lattice == "centered_anisotropic":
            from .surface_sampling import centered_tangent_offsets
            offsets = centered_tangent_offsets(radii, self.config.surface_sample_spacing_m,
                                               self.config.surface_max_samples_per_mode)
            return center[None] + offsets @ axes.T
        spacing = self.config.surface_sample_spacing_m
        max_axis = max(1, int(np.sqrt(self.config.surface_max_samples_per_mode)))
        coordinates = []
        for radius in radii:
            count = min(max_axis, max(1, int(np.ceil(2.0 * radius / spacing)) + 1))
            coordinates.append(
                np.asarray([0.0]) if count == 1 else np.linspace(-radius, radius, count)
            )
        grid_u, grid_v = np.meshgrid(coordinates[0], coordinates[1], indexing="ij")
        offsets = np.stack((grid_u.reshape(-1), grid_v.reshape(-1)), axis=1)
        normalized = np.zeros_like(offsets)
        for axis, radius in enumerate(radii):
            if radius > 1.0e-12:
                normalized[:, axis] = offsets[:, axis] / radius
            else:
                normalized[:, axis] = np.where(
                    np.abs(offsets[:, axis]) <= 1.0e-12, 0.0, np.inf
                )
        inside = np.sum(normalized * normalized, axis=1) <= 1.0 + 1.0e-12
        offsets = offsets[inside]
        if not np.any(np.all(np.isclose(offsets, 0.0), axis=1)):
            offsets = np.concatenate((np.zeros((1, 2)), offsets), axis=0)
        return center[None] + offsets @ axes.T

    def _sample_local_mode(self, component, mode: _LocalSemanticMode) -> np.ndarray:
        center = mode.center
        class_covariance = mode.covariance()
        parent_covariance = np.asarray(component["covariance"], np.float64)
        parent_values, parent_vectors = np.linalg.eigh(parent_covariance)
        parent_order = np.argsort(parent_values)[::-1]
        if self.config.surface_orientation_source in {"local_mode", "semantic_mode"}:
            mode_values, mode_vectors = np.linalg.eigh(class_covariance)
            mode_order = np.argsort(mode_values)[::-1]
            axes = mode_vectors[:, mode_order[:2]]
            projected_values = np.maximum(mode_values[mode_order[:2]], 0.0)
        else:
            axes = parent_vectors[:, parent_order[:2]]
            parent_values = np.maximum(parent_values[parent_order[:2]], 0.0)
            projected_values = np.asarray(
                [axes[:, axis] @ class_covariance @ axes[:, axis] for axis in range(2)]
            )
            projected_values = np.minimum(
                np.maximum(projected_values, 0.0), parent_values
            )
        radii = self.config.surface_extent_sigma * np.sqrt(projected_values)
        if self.config.surface_sampling_lattice == "centered_anisotropic":
            from .surface_sampling import centered_tangent_offsets
            offsets = centered_tangent_offsets(radii, self.config.surface_sample_spacing_m,
                                               self.config.surface_max_samples_per_mode)
            return center[None] + offsets @ axes.T
        spacing = self.config.surface_sample_spacing_m
        max_axis = max(1, int(np.sqrt(self.config.surface_max_samples_per_mode)))
        coordinates = []
        for radius in radii:
            count = min(max_axis, max(1, int(np.ceil(2.0 * radius / spacing)) + 1))
            coordinates.append(
                np.asarray([0.0]) if count == 1 else np.linspace(-radius, radius, count)
            )
        grid_u, grid_v = np.meshgrid(coordinates[0], coordinates[1], indexing="ij")
        offsets = np.stack((grid_u.reshape(-1), grid_v.reshape(-1)), axis=1)
        normalized = np.zeros_like(offsets)
        for axis, radius in enumerate(radii):
            if radius > 1.0e-12:
                normalized[:, axis] = offsets[:, axis] / radius
        inside = np.sum(normalized * normalized, axis=1) <= 1.0 + 1.0e-12
        offsets = offsets[inside]
        if not np.any(np.all(np.isclose(offsets, 0.0), axis=1)):
            offsets = np.concatenate((np.zeros((1, 2)), offsets), axis=0)
        return center[None] + offsets @ axes.T

    def _sample_native_component(self, component) -> np.ndarray:
        """Sample the native occupied Gaussian's tangent ellipse once.

        This preserves GMMap's adaptive outdoor surface support.  Semantic
        modes partition these samples; they do not create a second geometry
        layer or duplicate votes in the protocol kNN decoder.
        """
        center = np.asarray(component["mean"], np.float64)
        covariance = np.asarray(component["covariance"], np.float64)
        values, vectors = np.linalg.eigh(covariance)
        order = np.argsort(values)[::-1]
        axes = vectors[:, order[:2]]
        radii = self.config.surface_extent_sigma * np.sqrt(
            np.maximum(values[order[:2]], 0.0)
        )
        if self.config.surface_sampling_lattice == "centered_anisotropic":
            from .surface_sampling import centered_tangent_offsets
            offsets = centered_tangent_offsets(radii, self.config.surface_sample_spacing_m,
                                               self.config.surface_max_samples_per_mode)
            return center[None] + offsets @ axes.T
        spacing = self.config.surface_sample_spacing_m
        max_axis = max(1, int(np.sqrt(self.config.surface_max_samples_per_mode)))
        coordinates = []
        for radius in radii:
            count = min(max_axis, max(1, int(np.ceil(2.0 * radius / spacing)) + 1))
            coordinates.append(
                np.asarray([0.0]) if count == 1 else np.linspace(-radius, radius, count)
            )
        grid_u, grid_v = np.meshgrid(coordinates[0], coordinates[1], indexing="ij")
        offsets = np.stack((grid_u.reshape(-1), grid_v.reshape(-1)), axis=1)
        normalized = np.zeros_like(offsets)
        for axis, radius in enumerate(radii):
            if radius > 1.0e-12:
                normalized[:, axis] = offsets[:, axis] / radius
        offsets = offsets[np.sum(normalized * normalized, axis=1) <= 1.0 + 1.0e-12]
        if not np.any(np.all(np.isclose(offsets, 0.0), axis=1)):
            offsets = np.concatenate((np.zeros((1, 2)), offsets), axis=0)
        return center[None] + offsets @ axes.T

    def _mode_surface_eligible(
        self, mode: _LocalSemanticMode, dominant_class: int
    ) -> bool:
        """Gate minority support by persistence or compact evidential strength.

        The adaptive path is class agnostic and prediction only.  A compact
        mode with strong mean evidence can be published before the conservative
        global minority observation threshold; broad or weak modes still need
        the full temporal support.  This mirrors uncertainty-aware kernel-map
        practice without introducing a learned or GT-derived class prior.
        """
        if mode.class_id == int(dominant_class):
            return mode.observations >= self.config.mode_surface_min_observations
        if mode.observations >= self.config.mode_surface_minority_min_observations:
            return True
        if not self.config.mode_surface_adaptive_minority or mode.observations <= 0:
            return False
        mean_weight = mode.weight / mode.observations
        if mean_weight < self.config.mode_surface_minority_min_mean_weight:
            return False
        values = np.maximum(np.linalg.eigvalsh(mode.covariance())[-2:], 0.0)
        tangent_area = (
            np.pi
            * self.config.surface_extent_sigma**2
            * float(np.sqrt(values[0] * values[1]))
        )
        return tangent_area <= self.config.mode_surface_minority_max_area_m2

    def _local_mode_consensus_labels(
        self, modes: Sequence[_LocalSemanticMode]
    ) -> Dict[int, int]:
        """Resolve only co-located cross-class temporal label conflicts.

        Every active mode keeps its spatial support.  A mode may borrow a
        class only from Hellinger-overlapping modes inside the same native
        occupied parent, and only with independent-view support plus a strict
        evidence ratio.  Persistent state remains untouched, so decoding is
        deterministic and reversible and stores no image/language feature.
        """
        ordered = sorted(modes, key=lambda item: item.mode_id)
        result = {mode.mode_id: int(mode.class_id) for mode in ordered}
        if not self.config.mode_conflict_consensus_enabled or len(ordered) < 2:
            return result
        by_parent: Dict[int, list] = {}
        for mode in ordered:
            if mode.state == "active":
                by_parent.setdefault(int(mode.parent_component_id), []).append(mode)
        radius = self.config.mode_conflict_consensus_radius_m
        for parent_id in sorted(by_parent):
            parent_modes = sorted(by_parent[parent_id], key=lambda item: item.mode_id)
            if len(parent_modes) < 2:
                continue
            centers = np.asarray([mode.center for mode in parent_modes], np.float64)
            tree = cKDTree(centers)
            for index, mode in enumerate(parent_modes):
                candidates = []
                for candidate_index in sorted(
                    tree.query_ball_point(centers[index], radius)
                ):
                    candidate = parent_modes[int(candidate_index)]
                    if self._mode_hellinger_squared(mode, candidate) > (
                        self.config.mode_conflict_consensus_hellinger_max
                    ):
                        continue
                    candidates.append(candidate)
                scores: Dict[int, float] = {}
                view_masks: Dict[int, int] = {}
                for candidate in candidates:
                    class_id = int(candidate.class_id)
                    scores[class_id] = scores.get(class_id, 0.0) + (
                        self._mode_effective_weight(candidate)
                    )
                    view_masks[class_id] = view_masks.get(class_id, 0) | int(
                        candidate.view_mask
                    )
                if not scores:
                    continue
                winner = min(scores, key=lambda key: (-scores[key], key))
                if winner == int(mode.class_id):
                    continue
                if (
                    bin(view_masks[winner]).count("1")
                    < self.config.mode_conflict_consensus_min_view_bins
                ):
                    continue
                own_score = scores.get(int(mode.class_id), 0.0)
                if scores[winner] < (
                    self.config.mode_conflict_consensus_min_ratio
                    * max(own_score, 1.0e-12)
                ):
                    continue
                result[mode.mode_id] = int(winner)
        return result

    def _partition_native_surface(
        self,
        component,
        table: Mapping[int, float],
        active_modes_by_class: Mapping[int, list],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = self._sample_native_component(component)
        total = max(sum(table.values()), 1.0e-12)
        dominant_class = min(table, key=lambda key: (-table[key], key))
        labels = np.full(len(points), dominant_class, np.uint16)
        confidence = np.full(len(points), table[dominant_class] / total, np.float64)
        eligible_modes = [
            mode
            for class_id, modes in sorted(active_modes_by_class.items())
            if table.get(class_id, 0.0) / total
            >= self.config.mode_surface_min_parent_evidence
            for mode in modes
            if self._mode_surface_eligible(mode, dominant_class)
        ]
        if not eligible_modes or not len(points):
            return points, labels, confidence.astype(np.float32)
        effective_weights = {
            mode.mode_id: self._mode_effective_weight(mode) for mode in eligible_modes
        }
        maximum_weight = max(effective_weights.values())
        parent_score = float(table[dominant_class] / total)
        best_score = np.full(
            len(points),
            (
                parent_score
                if self.config.native_partition_compete_with_parent
                else -np.inf
            ),
            np.float64,
        )
        best_mode_id = np.full(len(points), np.iinfo(np.int64).max, np.int64)
        floor = self.config.mode_covariance_floor_m**2
        for mode in sorted(eligible_modes, key=lambda item: item.mode_id):
            covariance = mode.covariance() + np.eye(3) * floor
            values, vectors = np.linalg.eigh(covariance)
            covariance = (vectors * np.maximum(values, floor)[None, :]) @ vectors.T
            delta = points - mode.center
            distance = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(covariance), delta)
            spatial = np.exp(-0.5 * distance)
            score = spatial
            score *= (
                effective_weights[mode.mode_id] / max(maximum_weight, 1.0e-12)
            ) ** self.config.mode_prior_power
            score *= (
                table.get(mode.class_id, 0.0) / total
            ) ** self.config.mode_surface_parent_prior_power
            accepted = (distance <= self.config.mode_support_sigma**2) & (
                spatial >= self.config.mode_min_likelihood
            )
            changes_class = labels != int(mode.class_id)
            required_score = best_score + (
                changes_class.astype(np.float64)
                * self.config.native_partition_override_margin
            )
            better = accepted & (
                (score > required_score)
                | (
                    (score == required_score)
                    & ~changes_class
                    & (mode.mode_id < best_mode_id)
                )
            )
            labels[better] = mode.class_id
            confidence[better] = score[better]
            best_score[better] = score[better]
            best_mode_id[better] = mode.mode_id
        return points, labels, confidence.astype(np.float32)

    def _competitive_observed_surface(self, component, table):
        """Keep native coverage; publish only locally winning observed detail.

        Active modes have already passed the causal multi-view activation gate.
        Eight observations remain the saturation scale, not a hard veto.  A
        young mode has proportionally discounted *class mass*, never a larger
        covariance or duplicated language feature.  This decoder is read-only.
        """
        from .local_surface_competition import compete_parent_surface

        if component.get("is_free", False):
            raise ValueError("free Gaussian cannot publish semantic detail")
        parent_id = int(component["component_id"])
        total = sum(table.values())
        dominant = min(table, key=lambda c: (-table[c], c))
        base = self._sample_native_component(component)
        parts = [base]
        owners = [np.full(len(base), dominant, np.uint16)]
        records = []
        for mode_id in sorted(self._parent_mode_ids.get(parent_id, ())):
            mode = self._local_modes[mode_id]
            if (mode.state != "active" or mode.parent_component_id != parent_id
                    or mode.observations < self.config.mode_surface_min_observations
                    or mode.class_id not in table):
                continue
            if (mode.class_id != dominant and table[mode.class_id] / total
                    < self.config.mode_surface_min_parent_evidence):
                continue
            local = self._sample_local_mode(component, mode)
            if not len(local):
                continue
            parts.append(local)
            owners.append(np.full(len(local), mode.class_id, np.uint16))
            if mode.class_id != dominant:
                records.append(dict(
                    key=(1, mode.mode_id), parent_id=parent_id, class_id=mode.class_id,
                    mean=mode.center, covariance=mode.covariance(), weight=mode.weight,
                    reliability=min(1., mode.observations /
                                    self.config.mode_surface_minority_min_observations)))
        points = np.concatenate(parts, axis=0).reshape(-1, 3)
        owner = np.concatenate(owners)
        labels, confidence = compete_parent_surface(
            points, component, dominant, table, records,
            floor_m=self.config.mode_covariance_floor_m, sigma=self.config.mode_support_sigma,
            margin=self.config.region_surface_override_margin,
            native_confidence=table[dominant] / total)
        # Rejected minority supports must not densify the parent or another
        # minority. Keep original parent/dominant coverage and only winning
        # samples of each independently observed local class.
        keep = (owner == dominant) | (labels == owner)
        self._region_surface_overrides += int(np.count_nonzero(labels[:len(base)] != dominant))
        return points[keep], labels[keep], confidence[keep]

    def surface(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Export class-conditioned samples from occupied Gaussian support."""
        if self._map_min is None or self._map_max is None:
            return (
                np.empty((0, 3), np.float32),
                np.empty(0, np.uint16),
                np.empty(0, np.float32),
            )
        margin = self.config.support_sigma
        components = self.native_map.query_components(
            (self._map_min - margin).astype(np.float32),
            (self._map_max + margin).astype(np.float32),
            True,
        )
        evidence = self._context_evidence(components)
        self._build_semantic_regions(components)
        xyz = []
        labels = []
        confidence = []
        for component in sorted(components, key=lambda item: int(item["component_id"])):
            component_id = int(component["component_id"])
            table = evidence.get(component_id, {})
            if not table:
                continue
            if self.config.local_surface_publication == "competitive_observed":
                p, l, c = self._competitive_observed_surface(component, table)
                xyz.extend(p)
                labels.extend(l.tolist())
                confidence.extend(c.tolist())
                continue
            total = sum(table.values())
            ordered_classes = sorted(table, key=lambda key: (-table[key], key))
            active_modes_by_class = {}
            if self.config.adaptive_spatial_modes:
                for mode_id in sorted(self._parent_mode_ids.get(component_id, set())):
                    mode = self._local_modes[mode_id]
                    if mode.state == "active" and self._mode_surface_eligible(
                        mode, ordered_classes[0]
                    ):
                        active_modes_by_class.setdefault(mode.class_id, []).append(mode)
            decoded_mode_classes = self._local_mode_consensus_labels(
                [
                    mode
                    for class_modes in active_modes_by_class.values()
                    for mode in class_modes
                ]
            )
            if self.config.surface_decode_strategy == "native_partition":
                mode_points, mode_labels, mode_confidence = (
                    self._partition_native_surface(
                        component, table, active_modes_by_class
                    )
                )
                xyz.extend(mode_points)
                labels.extend(mode_labels.tolist())
                confidence.extend(mode_confidence.tolist())
                if (
                    self.config.native_partition_export_local_modes
                    and self.config.adaptive_spatial_modes
                ):
                    dominant_class = ordered_classes[0]
                    active_modes = [
                        mode
                        for class_id, class_modes in sorted(
                            active_modes_by_class.items()
                        )
                        if (
                            class_id == dominant_class
                            or table.get(class_id, 0.0) / max(total, 1.0e-12)
                            >= self.config.mode_surface_min_parent_evidence
                            or any(
                                mode.mode_id in self._region_by_mode
                                for mode in class_modes
                            )
                        )
                        for mode in class_modes
                        if (
                            mode.class_id in table
                            or mode.mode_id in self._region_by_mode
                        )
                    ]
                    for mode in active_modes:
                        local_points = self._sample_local_mode(component, mode)
                        if not len(local_points):
                            continue
                        xyz.extend(local_points)
                        decoded_class = decoded_mode_classes.get(
                            mode.mode_id, mode.class_id
                        )
                        labels.extend([decoded_class] * len(local_points))
                        region = self._semantic_regions.get(
                            self._region_by_mode.get(mode.mode_id, 0)
                        )
                        region_confidence = (
                            min(
                                1.0,
                                region.observations
                                / max(
                                    self.config.region_min_total_observations,
                                    1,
                                ),
                            )
                            if region is not None and region.committed
                            else 0.0
                        )
                        confidence.extend(
                            [
                                max(
                                    table.get(decoded_class, 0.0) / max(total, 1.0e-12),
                                    region_confidence,
                                )
                            ]
                            * len(local_points)
                        )
                    for seed in self._committed_region_seeds(component_id):
                        seed_points = self._sample_local_mode(component, seed)
                        if not len(seed_points):
                            continue
                        xyz.extend(seed_points)
                        labels.extend([seed.class_id] * len(seed_points))
                        region = self._semantic_regions[
                            self._region_by_seed[seed.seed_id]
                        ]
                        confidence.extend(
                            [
                                min(
                                    1.0,
                                    region.observations
                                    / max(
                                        self.config.region_min_total_observations,
                                        1,
                                    ),
                                )
                            ]
                            * len(seed_points)
                        )
                continue
            for rank, class_id in enumerate(ordered_classes):
                if rank > 0 and active_modes_by_class.get(class_id):
                    # A stable local alternative exists: avoid publishing the
                    # old single broad minority ellipse across unsupported
                    # gaps.  The dominant class remains represented by the
                    # adaptive parent-scale Gaussian below.
                    continue
                if (
                    rank > 0
                    and table[class_id] / max(total, 1.0e-12)
                    < self.config.semantic_mode_min_relative_evidence
                ):
                    continue
                if (
                    rank == 0
                    and self.config.surface_dominant_support == "native_parent"
                ):
                    # Context may change the dominant low-dimensional label,
                    # but class-specific moments only contain points that were
                    # directly assigned before graph refinement.  Publishing
                    # the native occupied parent keeps label and geometry
                    # support consistent; persistent minority modes below are
                    # still local and may represent real boundaries.
                    mode_points = self._sample_native_component(component)
                else:
                    mode_points = self._sample_semantic_mode(
                        component,
                        class_id,
                        self._evidence.get(component_id, {}).get(class_id, 0.0),
                    )
                xyz.extend(mode_points)
                class_confidence = table[class_id] / max(total, 1.0e-12)
                if rank == 0 and self.config.region_surface_local_override:
                    mode_labels, mode_confidence = (
                        self._override_parent_surface_with_regions(
                            component_id,
                            mode_points,
                            class_id,
                            class_confidence,
                            decoded_mode_classes,
                            parent_component=component,
                            parent_table=table,
                        )
                    )
                    labels.extend(mode_labels.tolist())
                    confidence.extend(mode_confidence.tolist())
                else:
                    labels.extend([class_id] * len(mode_points))
                    confidence.extend([class_confidence] * len(mode_points))
            if self.config.adaptive_spatial_modes:
                dominant_class = ordered_classes[0]
                # The large parent/class moments remain the coverage backbone.
                # Local modes only add spatial support for persistent minority
                # evidence, so an incomplete tentative coreset cannot erase an
                # already supported road/building/vegetation surface.
                active_modes = [
                    mode
                    for class_id, class_modes in sorted(active_modes_by_class.items())
                    if (
                        class_id == dominant_class
                        or table.get(class_id, 0.0) / max(total, 1.0e-12)
                        >= self.config.mode_surface_min_parent_evidence
                        or any(
                            mode.mode_id in self._region_by_mode for mode in class_modes
                        )
                    )
                    for mode in class_modes
                    if (mode.class_id in table or mode.mode_id in self._region_by_mode)
                ]
                for mode in active_modes:
                    mode_points = self._sample_local_mode(component, mode)
                    xyz.extend(mode_points)
                    decoded_class = decoded_mode_classes.get(
                        mode.mode_id, mode.class_id
                    )
                    labels.extend([decoded_class] * len(mode_points))
                    region = self._semantic_regions.get(
                        self._region_by_mode.get(mode.mode_id, 0)
                    )
                    region_confidence = (
                        min(
                            1.0,
                            region.observations
                            / max(self.config.region_min_total_observations, 1),
                        )
                        if region is not None and region.committed
                        else 0.0
                    )
                    confidence.extend(
                        [
                            max(
                                table.get(decoded_class, 0.0) / max(total, 1.0e-12),
                                region_confidence,
                            )
                        ]
                        * len(mode_points)
                    )
                for seed in self._committed_region_seeds(component_id):
                    seed_points = self._sample_local_mode(component, seed)
                    xyz.extend(seed_points)
                    labels.extend([seed.class_id] * len(seed_points))
                    region = self._semantic_regions[self._region_by_seed[seed.seed_id]]
                    region_confidence = min(
                        1.0,
                        region.observations
                        / max(self.config.region_min_total_observations, 1),
                    )
                    confidence.extend([region_confidence] * len(seed_points))
        return (
            np.asarray(xyz, np.float32).reshape(-1, 3),
            np.asarray(labels, np.uint16),
            np.asarray(confidence, np.float32),
        )

    def occupied_surface(
        self, component_ids: Optional[Sequence[int]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample native occupied support independently of semantic evidence.

        The returned identity key is the stable native ``component_id``.  The
        method never queries free Gaussians and does not attach an instance or
        language feature to a Gaussian; callers may transiently decode an
        external track distribution on this support.
        """
        if self._map_min is None or self._map_max is None:
            return (
                np.empty((0, 3), np.float32),
                np.empty(0, np.uint64),
            )
        selected_ids = (
            None
            if component_ids is None
            else {int(value) for value in component_ids}
        )
        margin = self.config.support_sigma
        components = self.native_map.query_components(
            (self._map_min - margin).astype(np.float32),
            (self._map_max + margin).astype(np.float32),
            True,
        )
        points = []
        parent_ids = []
        for component in sorted(
            components, key=lambda item: int(item["component_id"])
        ):
            component_id = int(component["component_id"])
            if selected_ids is not None and component_id not in selected_ids:
                continue
            samples = self._sample_native_component(component)
            points.extend(samples)
            parent_ids.extend([component_id] * len(samples))
        return (
            np.asarray(points, np.float32).reshape(-1, 3),
            np.asarray(parent_ids, np.uint64),
        )

    def protocol_surface(
        self, voxel_m: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project continuous GMM support into the official evaluation grid.

        ``raw_samples`` exactly models RayFronts' unit-vote re-voxelization.
        ``hierarchical_density`` treats broad parent modes as a coverage prior
        and distributes each local-mode mixture mass over its sampled support.
        Compact persistent modes therefore retain high local density instead
        of being out-voted merely because a large parent ellipse emitted more
        visualization samples.  The projection is transient: no voxel labels
        are stored in the map and free Gaussians are never queried.
        """
        if self.config.surface_protocol_projection == "raw_samples":
            xyz, labels, _ = self.surface()
            return aggregate_rayfronts_voxel_labels(
                xyz, labels, np.ones(len(labels), np.float64), voxel_m
            )
        if self._map_min is None or self._map_max is None:
            return (
                np.empty((0, 3), np.float32),
                np.empty(0, np.uint16),
                np.empty(0, np.float32),
            )
        margin = self.config.support_sigma
        components = self.native_map.query_components(
            (self._map_min - margin).astype(np.float32),
            (self._map_max + margin).astype(np.float32),
            True,
        )
        evidence = self._context_evidence(components)
        self._build_semantic_regions(components)
        base_points = []
        base_labels = []
        base_weights = []
        local_points = []
        local_labels = []
        local_weights = []
        for component in sorted(components, key=lambda item: int(item["component_id"])):
            component_id = int(component["component_id"])
            table = evidence.get(component_id, {})
            if not table:
                continue
            total = max(sum(table.values()), 1.0e-12)
            ordered_classes = sorted(table, key=lambda key: (-table[key], key))
            dominant_class = ordered_classes[0]
            active_modes_by_class = {}
            if self.config.adaptive_spatial_modes:
                for mode_id in sorted(self._parent_mode_ids.get(component_id, set())):
                    mode = self._local_modes[mode_id]
                    if mode.state == "active" and self._mode_surface_eligible(
                        mode, dominant_class
                    ):
                        active_modes_by_class.setdefault(mode.class_id, []).append(mode)
            decoded_mode_classes = self._local_mode_consensus_labels(
                [
                    mode
                    for class_modes in active_modes_by_class.values()
                    for mode in class_modes
                ]
            )

            for rank, class_id in enumerate(ordered_classes):
                class_ratio = table[class_id] / total
                if (
                    rank > 0
                    and class_ratio < self.config.semantic_mode_min_relative_evidence
                ):
                    continue
                points = self._sample_semantic_mode(
                    component,
                    class_id,
                    self._evidence.get(component_id, {}).get(class_id, 0.0),
                )
                if len(points):
                    base_points.append(points)
                    base_labels.append(np.full(len(points), class_id, np.uint16))
                    base_weights.append(
                        np.full(len(points), class_ratio / len(points), np.float64)
                    )

            for class_id, modes in sorted(active_modes_by_class.items()):
                class_ratio = table.get(class_id, 0.0) / total
                if (
                    class_id != dominant_class
                    and class_ratio < self.config.mode_surface_min_parent_evidence
                    and not any(mode.mode_id in self._region_by_mode for mode in modes)
                ):
                    continue
                mode_total = max(
                    sum(self._mode_effective_weight(mode) for mode in modes),
                    1.0e-12,
                )
                for mode in sorted(modes, key=lambda item: item.mode_id):
                    decoded_class = decoded_mode_classes.get(
                        mode.mode_id, mode.class_id
                    )
                    if (
                        mode.class_id not in table
                        and mode.mode_id not in self._region_by_mode
                    ):
                        continue
                    points = self._sample_local_mode(component, mode)
                    if not len(points):
                        continue
                    region = self._semantic_regions.get(
                        self._region_by_mode.get(mode.mode_id, 0)
                    )
                    region_ratio = (
                        min(
                            1.0,
                            region.observations
                            / max(self.config.region_min_total_observations, 1),
                        )
                        if region is not None and region.committed
                        else 0.0
                    )
                    mode_mass = (
                        max(table.get(decoded_class, 0.0) / total, region_ratio)
                        * self._mode_effective_weight(mode)
                        / mode_total
                    )
                    local_points.append(points)
                    local_labels.append(np.full(len(points), decoded_class, np.uint16))
                    local_weights.append(
                        np.full(len(points), mode_mass / len(points), np.float64)
                    )
            for seed in self._committed_region_seeds(component_id):
                points = self._sample_local_mode(component, seed)
                if not len(points):
                    continue
                region = self._semantic_regions[self._region_by_seed[seed.seed_id]]
                region_ratio = min(
                    1.0,
                    region.observations
                    / max(self.config.region_min_total_observations, 1),
                )
                seed_mass = region_ratio * seed.weight / max(region.weight, 1.0e-12)
                local_points.append(points)
                local_labels.append(np.full(len(points), seed.class_id, np.uint16))
                local_weights.append(
                    np.full(len(points), seed_mass / len(points), np.float64)
                )

        def pair_scores(points, labels, weights):
            if not points:
                return (
                    np.empty((0, 3), np.int64),
                    np.empty(0, np.uint16),
                    np.empty(0, np.float64),
                )
            return _rayfronts_pair_scores(
                np.concatenate(points, axis=0),
                np.concatenate(labels, axis=0),
                np.concatenate(weights, axis=0),
                voxel_m,
            )

        base = pair_scores(base_points, base_labels, base_weights)
        local = pair_scores(local_points, local_labels, local_weights)
        all_keys = np.concatenate((base[0], local[0]), axis=0)
        all_labels = np.concatenate((base[1], local[1]), axis=0)
        all_scores = np.concatenate((base[2], local[2]), axis=0)
        if not len(all_keys):
            return (
                np.empty((0, 3), np.float32),
                np.empty(0, np.uint16),
                np.empty(0, np.float32),
            )
        # Base coverage and local detail are alternative estimates of the
        # same class density.  Max-composition avoids double-counting a local
        # mode while still letting compact support override a broad parent.
        all_pairs = np.column_stack((all_keys, all_labels.astype(np.int64)))
        unique_pairs, inverse = np.unique(all_pairs, axis=0, return_inverse=True)
        pair_density = np.zeros(len(unique_pairs), np.float64)
        np.maximum.at(pair_density, inverse, all_scores)
        return aggregate_rayfronts_voxel_labels(
            unique_pairs[:, :3].astype(np.float64) * float(voxel_m),
            unique_pairs[:, 3].astype(np.uint16),
            pair_density,
            voxel_m,
        )

    def ellipsoids(self) -> Dict[str, np.ndarray]:
        if self._map_min is None or self._map_max is None:
            return {
                "component_ids": np.empty(0, np.uint64),
                "means": np.empty((0, 3), np.float32),
                "covariances": np.empty((0, 3, 3), np.float32),
                "is_free": np.empty(0, bool),
                "semantic_labels": np.empty(0, np.uint16),
                "appearance_mean": np.empty((0, 3), np.float32),
                "appearance_variance": np.empty((0, 3), np.float32),
                "appearance_weight": np.empty(0, np.float32),
            }
        records = []
        margin = self.config.support_sigma
        lower = (self._map_min - margin).astype(np.float32)
        upper = (self._map_max + margin).astype(np.float32)
        for occupied in (True, False):
            for component in self.native_map.query_components(lower, upper, occupied):
                records.append(component)
        records.sort(
            key=lambda item: (bool(item["is_free"]), int(item["component_id"]))
        )
        labels = []
        appearance_mean = []
        appearance_variance = []
        appearance_weight = []
        for item in records:
            component_id = int(item["component_id"])
            table = self._evidence.get(component_id, {})
            labels.append(
                min(table, key=lambda key: (-table[key], key)) if table else 0
            )
            weight = self._appearance_weights.get(component_id, 0.0)
            mean = self._appearance_sums.get(
                component_id, np.zeros(3, np.float64)
            ) / max(weight, 1.0e-12)
            variance = (
                self._appearance_outer_sums.get(component_id, np.zeros(3, np.float64))
                / max(weight, 1.0e-12)
                - mean * mean
            )
            appearance_mean.append(mean)
            appearance_variance.append(np.maximum(variance, 0.0))
            appearance_weight.append(weight)
        return {
            "component_ids": np.asarray(
                [item["component_id"] for item in records], np.uint64
            ),
            "means": np.asarray([item["mean"] for item in records], np.float32),
            "covariances": np.asarray(
                [item["covariance"] for item in records], np.float32
            ),
            "is_free": np.asarray([item["is_free"] for item in records], bool),
            "semantic_labels": np.asarray(labels, np.uint16),
            "appearance_mean": np.asarray(appearance_mean, np.float32).reshape(-1, 3),
            "appearance_variance": np.asarray(appearance_variance, np.float32).reshape(
                -1, 3
            ),
            "appearance_weight": np.asarray(appearance_weight, np.float32),
        }

    def _refresh_regions_for_map(self) -> None:
        if (
            not self.config.semantic_region_prototypes
            or self._map_min is None
            or self._map_max is None
        ):
            return
        margin = self.config.support_sigma
        components = self.native_map.query_components(
            (self._map_min - margin).astype(np.float32),
            (self._map_max + margin).astype(np.float32),
            True,
        )
        self._build_semantic_regions(components)

    def statistics(self) -> Dict[str, int]:
        self._refresh_regions_for_map()
        stats = dict(self.native_map.component_statistics())
        mode_states = {"tentative": 0, "active": 0, "rolled_back": 0}
        for mode in self._local_modes.values():
            mode_states[mode.state] = mode_states.get(mode.state, 0) + 1
        stats.update(
            semantic_components=len(self._evidence),
            semantic_entries=sum(len(item) for item in self._evidence.values()),
            instance_appearance_components=len(self._appearance_weights),
            semantic_spatial_modes=sum(
                len(item) for item in self._semantic_sums.values()
            ),
            semantic_spatial_second_moments=sum(
                len(item) for item in self._semantic_outer_sums.values()
            ),
            semantic_cosine_prototype_components=len(self._cosine_prototypes),
            semantic_cosine_prototype_entries=sum(
                len(item) for item in self._cosine_prototypes.values()
            ),
            semantic_cosine_prototype_updates=self._cosine_prototype_updates,
            semantic_cosine_prototype_lineage_merges=(
                self._cosine_prototype_lineage_merges
            ),
            semantic_lineage_events=self._lineage_events,
            semantic_unassigned_points=self._unassigned_points,
            semantic_candidate_support_queries=self._candidate_support_queries,
            semantic_candidate_support_cells=self._candidate_support_cells,
            semantic_candidate_support_tests=self._candidate_support_tests,
            semantic_candidate_support_recovered=(self._candidate_support_recovered),
            semantic_candidate_ellipsoid_queries=self._candidate_ellipsoid_queries,
            semantic_candidate_ellipsoid_components=(
                self._candidate_ellipsoid_components
            ),
            semantic_candidate_ellipsoid_broad_candidates=(
                self._candidate_ellipsoid_broad
            ),
            semantic_candidate_ellipsoid_aabb_candidates=(
                self._candidate_ellipsoid_aabb
            ),
            semantic_candidate_ellipsoid_exact_tests=self._candidate_ellipsoid_exact,
            semantic_candidate_ellipsoid_accepted=(
                self._candidate_ellipsoid_accepted
            ),
            semantic_candidate_ellipsoid_fallback_queries=(
                self._candidate_ellipsoid_fallback_queries
            ),
            semantic_candidate_ellipsoid_fallback_broad_candidates=(
                self._candidate_ellipsoid_fallback_broad
            ),
            semantic_candidate_ellipsoid_fallback_aabb_candidates=(
                self._candidate_ellipsoid_fallback_aabb
            ),
            semantic_candidate_ellipsoid_fallback_exact_tests=(
                self._candidate_ellipsoid_fallback_exact
            ),
            semantic_candidate_ellipsoid_fallback_accepted=(
                self._candidate_ellipsoid_fallback_accepted
            ),
            semantic_candidate_ellipsoid_fallback_recovered=(
                self._candidate_ellipsoid_fallback_recovered
            ),
            semantic_component_competition_points=(self._semantic_competition_points),
            semantic_component_competition_zero_responsibility=(
                self._semantic_competition_zero_responsibility
            ),
            semantic_component_competition_mean_responsibility=(
                self._semantic_competition_responsibility_sum
                / max(self._semantic_competition_points, 1)
            ),
            entity_geometry_queries=self._entity_geometry_queries,
            entity_geometry_cache_hits=self._entity_geometry_cache_hits,
            entity_geometry_points=self._entity_geometry_points,
            semantic_local_modes=len(self._local_modes),
            semantic_local_modes_active=mode_states["active"],
            semantic_local_modes_tentative=mode_states["tentative"],
            semantic_local_modes_rolled_back=self._mode_rolled_back,
            semantic_local_modes_rolled_back_retained=mode_states["rolled_back"],
            semantic_local_mode_rollback_events=len(self._mode_rollback_events),
            semantic_local_modes_created=self._mode_created,
            semantic_local_modes_activated=self._mode_activated,
            semantic_local_modes_updated=self._mode_updated,
            semantic_local_mode_secondary_updates=self._mode_secondary_updates,
            semantic_local_modes_merged=self._mode_merged,
            semantic_local_modes_lineage_migrations=self._mode_lineage_migrations,
            semantic_local_mode_decode_overrides=self._mode_decode_overrides,
            semantic_local_mode_match_candidates=self._mode_match_candidates,
            semantic_local_mode_mahalanobis_tests=(self._mode_match_mahalanobis_tests),
            semantic_local_mode_index_queries=self._mode_index_queries,
            semantic_local_mode_index_candidates=self._mode_index_candidates,
            semantic_local_mode_index_rebuilds=self._mode_index_rebuilds,
            semantic_local_support_validation_tests=self._mode_support_validation_cache.tests,
            semantic_local_support_validation_hits=self._mode_support_validation_cache.hits,
            semantic_graph_edges=self._graph_edges,
            semantic_graph_label_changes=self._graph_label_changes,
            semantic_regions=len(self._semantic_regions),
            semantic_regions_committed=self._region_committed,
            semantic_regions_tentative=self._region_tentative,
            semantic_region_edges=self._region_edges,
            semantic_region_candidate_edges=self._region_candidate_edges,
            semantic_region_rebuilds=self._region_rebuilds,
            semantic_region_mode_memberships=sum(
                len(region.mode_ids) for region in self._semantic_regions.values()
            ),
            semantic_region_seed_memberships=sum(
                len(region.seed_ids) for region in self._semantic_regions.values()
            ),
            semantic_region_rescued_modes=sum(
                1
                for mode_id in self._region_by_mode
                if self._local_modes[mode_id].class_id
                not in self._evidence.get(
                    self._local_modes[mode_id].parent_component_id, {}
                )
            ),
            semantic_region_rescued_seeds=len(self._region_by_seed),
            semantic_region_seeds=len(self._region_seeds),
            semantic_region_seeds_created=self._region_seed_created,
            semantic_region_seeds_updated=self._region_seed_updated,
            semantic_region_seeds_evicted=self._region_seed_evicted,
            semantic_region_seed_candidates=self._region_seed_candidates,
            semantic_region_seed_candidates_prefiltered=(self._region_seed_prefiltered),
            semantic_region_seed_lineage_migrations=(
                self._region_seed_lineage_migrations
            ),
            semantic_region_surface_overrides=self._region_surface_overrides,
        )
        return stats

    def memory_bytes(self) -> Dict[str, int]:
        self._refresh_regions_for_map()
        native = dict(self.native_map.byte_accounting())
        native_total = sum(
            int(value) for key, value in native.items() if key != "serialized"
        )
        semantic = len(self._evidence) * 16 + sum(
            len(table) * (12 + (3 + 6) * np.dtype(np.float32).itemsize)
            for table in self._evidence.values()
        )
        cosine_prototypes = len(self._cosine_prototypes) * 24 + sum(
            len(table) * 6 for table in self._cosine_prototypes.values()
        )
        appearance = len(self._appearance_weights) * (8 + 7 * 4)
        # Stable IDs/metadata (40 bytes), spatial sufficient statistics
        # (13 float32 values), compact lifecycle/view evidence (16 bytes), and
        # a 3-D camera-baseline box (6 float32 values).
        local_modes = len(self._local_modes) * (40 + 13 * 4 + 16 + 6 * 4)
        rollback_journal = len(self._mode_rollback_events) * (8 + 8 + 2 + 4 + 4 + 1 + 8)
        # Stable seed/parent IDs and scalar metadata (42 bytes), spatial
        # sufficient statistics (13 float32 values), plus a compact camera
        # baseline box (6 float32 values).  These records contain no language
        # or image embedding.
        region_seeds = len(self._region_seeds) * (42 + 13 * 4 + 6 * 4)
        semantic_regions = sum(
            8
            + 2
            + 8
            + 4
            + 8
            + 3 * 4
            + 6 * 4
            + 1
            + 8 * len(region.mode_ids)
            + 8 * len(region.seed_ids)
            + 8 * len(region.component_ids)
            for region in self._semantic_regions.values()
        )
        entity_geometry_cache = (sum(a.nbytes for a in self._entity_geometry_cache[1])
                                 if self._entity_geometry_cache is not None else 0)
        mode_validation_cache = self._mode_support_validation_cache.logical_bytes()
        return {
            "native_total": int(native_total),
            "entity_geometry_transient_cache": int(entity_geometry_cache),
            "mode_validation_transient_cache_logical": int(mode_validation_cache),
            "semantic_table": int(semantic),
            "semantic_cosine_prototypes": int(cosine_prototypes),
            "semantic_local_modes": int(local_modes),
            "semantic_mode_rollback_journal": int(rollback_journal),
            "semantic_region_seeds": int(region_seeds),
            "semantic_regions": int(semantic_regions),
            "total_accounted": int(
                native_total
                + semantic
                + cosine_prototypes
                + appearance
                + local_modes
                + rollback_journal
                + region_seeds
                + semantic_regions
                + entity_geometry_cache
                + mode_validation_cache
            ),
            "instance_appearance": int(appearance),
        }

    def save(self, directory: Path) -> Dict[str, int]:
        self._refresh_regions_for_map()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        native_path = directory / "map.gmmap"
        self.native_map.save(str(native_path))
        component_ids = []
        class_ids = []
        weights = []
        means = []
        covariance_upper = []
        for component_id in sorted(self._evidence):
            for class_id in sorted(self._evidence[component_id]):
                component_ids.append(component_id)
                class_ids.append(class_id)
                weight = self._evidence[component_id][class_id]
                weights.append(weight)
                means.append(
                    self._semantic_sums[component_id][class_id] / max(weight, 1.0e-12)
                )
                mean = means[-1]
                covariance = self._semantic_outer_sums[component_id][class_id] / max(
                    weight, 1.0e-12
                ) - np.outer(mean, mean)
                covariance = 0.5 * (covariance + covariance.T)
                covariance_upper.append(
                    covariance[(0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
                )
        table_path = directory / "semantic_table.npz"
        np.savez(
            table_path,
            component_ids=np.asarray(component_ids, np.uint64),
            class_ids=np.asarray(class_ids, np.uint16),
            weights=np.asarray(weights, np.float32),
            spatial_mode_means=np.asarray(means, np.float32).reshape(-1, 3),
            spatial_mode_covariance_upper=np.asarray(
                covariance_upper, np.float32
            ).reshape(-1, 6),
        )
        appearance_path = directory / "instance_appearance.npz"
        if self._appearance_weights:
            appearance_component_ids = np.asarray(
                sorted(self._appearance_weights), np.uint64
            )
            appearance_weights = np.asarray(
                [
                    self._appearance_weights[int(key)]
                    for key in appearance_component_ids
                ],
                np.float32,
            )
            appearance_means = np.asarray(
                [
                    self._appearance_sums[int(key)]
                    / max(self._appearance_weights[int(key)], 1.0e-12)
                    for key in appearance_component_ids
                ],
                np.float32,
            )
            appearance_variance = np.asarray(
                [
                    np.maximum(
                        self._appearance_outer_sums[int(key)]
                        / max(self._appearance_weights[int(key)], 1.0e-12)
                        - appearance_means[index] ** 2,
                        0.0,
                    )
                    for index, key in enumerate(appearance_component_ids)
                ],
                np.float32,
            )
            np.savez_compressed(
                appearance_path,
                component_ids=appearance_component_ids,
                weights=appearance_weights,
                chromaticity_mean=appearance_means,
                chromaticity_variance=appearance_variance,
            )
        elif appearance_path.is_file():
            appearance_path.unlink()
        appearance_bytes = (
            appearance_path.stat().st_size if appearance_path.is_file() else 0
        )
        prototype_path = directory / "semantic_cosine_prototypes.npz"
        if self._cosine_prototypes:
            prototype_component_ids = []
            prototype_class_ids = []
            prototype_scores = []
            prototype_weights = []
            prototype_views = []
            for component_id in sorted(self._cosine_prototypes):
                for class_id in sorted(self._cosine_prototypes[component_id]):
                    prototype_component_ids.append(component_id)
                    prototype_class_ids.append(class_id)
                    prototype_scores.append(
                        self._cosine_prototypes[component_id][class_id]
                    )
                    prototype_weights.append(
                        self._cosine_prototype_weights.get(component_id, 0.0)
                    )
                    prototype_views.append(
                        self._cosine_prototype_views.get(component_id, 0)
                    )
            np.savez_compressed(
                prototype_path,
                component_ids=np.asarray(prototype_component_ids, np.uint64),
                class_ids=np.asarray(prototype_class_ids, np.uint16),
                scores=np.asarray(prototype_scores, np.float32),
                cumulative_weights=np.asarray(prototype_weights, np.float32),
                independent_views=np.asarray(prototype_views, np.uint32),
            )
        elif prototype_path.is_file():
            prototype_path.unlink()
        prototype_bytes = (
            prototype_path.stat().st_size if prototype_path.is_file() else 0
        )
        mode_path = directory / "semantic_local_modes.npz"
        if self.config.adaptive_spatial_modes:
            modes = [self._local_modes[key] for key in sorted(self._local_modes)]
            mode_covariance_upper = []
            for mode in modes:
                covariance = mode.covariance()
                mode_covariance_upper.append(
                    covariance[(0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
                )
            state_code = {"tentative": 0, "active": 1, "rolled_back": 2}
            rollback_events = list(self._mode_rollback_events)
            reason_codes = {
                "native_parent_removed": 1,
                "outside_fused_parent_support": 2,
                "class_pruned_from_parent_top_k": 3,
                "tentative_window_expired": 4,
            }
            rollback_reason_code = []
            rollback_merge_target = []
            for event in rollback_events:
                reason = event[5]
                if reason.startswith("budget_merge_into:"):
                    rollback_reason_code.append(5)
                    rollback_merge_target.append(int(reason.split(":", 1)[1]))
                else:
                    rollback_reason_code.append(reason_codes.get(reason, 255))
                    rollback_merge_target.append(0)
            np.savez_compressed(
                mode_path,
                mode_ids=np.asarray([mode.mode_id for mode in modes], np.uint64),
                parent_component_ids=np.asarray(
                    [mode.parent_component_id for mode in modes], np.uint64
                ),
                class_ids=np.asarray([mode.class_id for mode in modes], np.uint16),
                weights=np.asarray([mode.weight for mode in modes], np.float32),
                spatial_mode_means=np.asarray(
                    [mode.center for mode in modes], np.float32
                ).reshape(-1, 3),
                spatial_mode_covariance_upper=np.asarray(
                    mode_covariance_upper, np.float32
                ).reshape(-1, 6),
                observations=np.asarray(
                    [mode.observations for mode in modes], np.uint16
                ),
                last_update_steps=np.asarray(
                    [mode.last_update_step for mode in modes], np.int32
                ),
                view_masks=np.asarray([mode.view_mask for mode in modes], np.uint64),
                camera_min=np.asarray(
                    [mode.camera_min for mode in modes], np.float32
                ).reshape(-1, 3),
                camera_max=np.asarray(
                    [mode.camera_max for mode in modes], np.float32
                ).reshape(-1, 3),
                revisions=np.asarray([mode.revision for mode in modes], np.uint32),
                states=np.asarray([state_code[mode.state] for mode in modes], np.uint8),
                rollback_reasons=np.asarray(
                    [mode.rollback_reason for mode in modes], dtype="U64"
                ),
                rollback_mode_ids=np.asarray(
                    [event[0] for event in rollback_events], np.uint64
                ),
                rollback_parent_component_ids=np.asarray(
                    [event[1] for event in rollback_events], np.uint64
                ),
                rollback_class_ids=np.asarray(
                    [event[2] for event in rollback_events], np.uint16
                ),
                rollback_revisions=np.asarray(
                    [event[3] for event in rollback_events], np.uint32
                ),
                rollback_last_frame_ids=np.asarray(
                    [event[4] for event in rollback_events], np.int32
                ),
                rollback_reason_codes=np.asarray(rollback_reason_code, np.uint8),
                rollback_merge_targets=np.asarray(rollback_merge_target, np.uint64),
            )
        mode_bytes = mode_path.stat().st_size if mode_path.is_file() else 0
        seed_path = directory / "semantic_region_seeds.npz"
        if self.config.semantic_region_prototypes:
            seeds = [self._region_seeds[key] for key in sorted(self._region_seeds)]
            seed_covariance_upper = []
            for seed in seeds:
                covariance = seed.covariance()
                seed_covariance_upper.append(
                    covariance[(0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
                )
            np.savez_compressed(
                seed_path,
                seed_ids=np.asarray([seed.seed_id for seed in seeds], np.uint64),
                parent_component_ids=np.asarray(
                    [seed.parent_component_id for seed in seeds], np.uint64
                ),
                class_ids=np.asarray([seed.class_id for seed in seeds], np.uint16),
                weights=np.asarray([seed.weight for seed in seeds], np.float32),
                spatial_mode_means=np.asarray(
                    [seed.center for seed in seeds], np.float32
                ).reshape(-1, 3),
                spatial_mode_covariance_upper=np.asarray(
                    seed_covariance_upper, np.float32
                ).reshape(-1, 6),
                observations=np.asarray(
                    [seed.observations for seed in seeds], np.uint32
                ),
                last_frame_ids=np.asarray(
                    [seed.last_frame_id for seed in seeds], np.int32
                ),
                view_masks=np.asarray([seed.view_mask for seed in seeds], np.uint64),
                camera_min=np.asarray(
                    [seed.camera_min for seed in seeds], np.float32
                ).reshape(-1, 3),
                camera_max=np.asarray(
                    [seed.camera_max for seed in seeds], np.float32
                ).reshape(-1, 3),
                revisions=np.asarray([seed.revision for seed in seeds], np.uint32),
            )
        seed_bytes = seed_path.stat().st_size if seed_path.is_file() else 0
        region_path = directory / "semantic_regions.npz"
        if self.config.semantic_region_prototypes:
            regions = [
                self._semantic_regions[key] for key in sorted(self._semantic_regions)
            ]
            covariance_upper = [
                region.covariance[(0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
                for region in regions
            ]
            mode_offsets = [0]
            seed_offsets = [0]
            component_offsets = [0]
            flat_mode_ids = []
            flat_seed_ids = []
            flat_component_ids = []
            for region in regions:
                flat_mode_ids.extend(region.mode_ids)
                flat_seed_ids.extend(region.seed_ids)
                flat_component_ids.extend(region.component_ids)
                mode_offsets.append(len(flat_mode_ids))
                seed_offsets.append(len(flat_seed_ids))
                component_offsets.append(len(flat_component_ids))
            np.savez_compressed(
                region_path,
                region_ids=np.asarray(
                    [region.region_id for region in regions], np.uint64
                ),
                class_ids=np.asarray(
                    [region.class_id for region in regions], np.uint16
                ),
                weights=np.asarray([region.weight for region in regions], np.float32),
                observations=np.asarray(
                    [region.observations for region in regions], np.uint32
                ),
                view_masks=np.asarray(
                    [region.view_mask for region in regions], np.uint64
                ),
                centers=np.asarray(
                    [region.center for region in regions], np.float32
                ).reshape(-1, 3),
                covariance_upper=np.asarray(covariance_upper, np.float32).reshape(
                    -1, 6
                ),
                committed=np.asarray([region.committed for region in regions], bool),
                mode_offsets=np.asarray(mode_offsets, np.uint64),
                mode_ids=np.asarray(flat_mode_ids, np.uint64),
                seed_offsets=np.asarray(seed_offsets, np.uint64),
                seed_ids=np.asarray(flat_seed_ids, np.uint64),
                component_offsets=np.asarray(component_offsets, np.uint64),
                component_ids=np.asarray(flat_component_ids, np.uint64),
            )
        region_bytes = region_path.stat().st_size if region_path.is_file() else 0
        return {
            "native_map_serialized": native_path.stat().st_size,
            "semantic_table_serialized": table_path.stat().st_size,
            "instance_appearance_serialized": appearance_bytes,
            "semantic_cosine_prototypes_serialized": prototype_bytes,
            "semantic_local_modes_serialized": mode_bytes,
            "semantic_region_seeds_serialized": seed_bytes,
            "semantic_regions_serialized": region_bytes,
            "total_serialized": (
                native_path.stat().st_size
                + table_path.stat().st_size
                + appearance_bytes
                + prototype_bytes
                + mode_bytes
                + seed_bytes
                + region_bytes
            ),
        }


def semantic_metrics(
    ground_truth: np.ndarray, prediction: np.ndarray, class_count: int
) -> Dict[str, object]:
    ground_truth = np.asarray(ground_truth, np.int64).reshape(-1)
    prediction = np.asarray(prediction, np.int64).reshape(-1)
    if ground_truth.shape != prediction.shape:
        raise ValueError("ground truth and prediction differ in shape")
    valid = ground_truth > 0
    per_class_iou = np.full(class_count - 1, np.nan, np.float64)
    per_class_accuracy = np.full(class_count - 1, np.nan, np.float64)
    for class_id in range(1, class_count):
        gt = ground_truth == class_id
        pred = prediction == class_id
        union = np.count_nonzero((gt | pred) & valid)
        positives = np.count_nonzero(gt)
        if union:
            per_class_iou[class_id - 1] = np.count_nonzero(gt & pred) / union
        if positives:
            per_class_accuracy[class_id - 1] = np.count_nonzero(gt & pred) / positives
    return {
        "miou": float(np.nanmean(per_class_iou)),
        "macc": float(np.nanmean(per_class_accuracy)),
        "accuracy": (
            float(np.mean(prediction[valid] == ground_truth[valid]))
            if np.any(valid)
            else float("nan")
        ),
        "unlabeled_fraction": (
            float(np.mean(prediction[valid] == 0)) if np.any(valid) else float("nan")
        ),
        "per_class_iou": per_class_iou.tolist(),
        "per_class_accuracy": per_class_accuracy.tolist(),
    }


def align_prediction_knn(
    ground_truth_xyz: np.ndarray,
    prediction_xyz: np.ndarray,
    prediction_labels: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """RayFronts-exact deterministic BallTree kNN majority alignment."""
    ground_truth_xyz = np.asarray(ground_truth_xyz, np.float64).reshape(-1, 3)
    prediction_xyz = np.asarray(prediction_xyz, np.float64).reshape(-1, 3)
    prediction_labels = np.asarray(prediction_labels, np.uint16).reshape(-1)
    if len(prediction_xyz) != len(prediction_labels):
        raise ValueError("prediction coordinates and labels differ in length")
    if k <= 0:
        raise ValueError("k must be positive")
    if len(prediction_xyz) == 0:
        return np.zeros(len(ground_truth_xyz), np.uint16)
    # The official evaluator uses sklearn BallTree.  Grid-center predictions
    # create many exactly equidistant neighbors, for which cKDTree can return a
    # different valid subset and measurably change mIoU.  This is a final
    # evaluation operation, not a per-frame mapping hot path.
    from sklearn.neighbors import BallTree

    neighbors = BallTree(prediction_xyz).query(
        ground_truth_xyz, k=min(k, len(prediction_xyz))
    )[1]
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    # Sorting makes equal labels contiguous.  Updating only for a strictly
    # larger run preserves the reference tie rule (smallest label) without a
    # Python/np.unique call for every queried point.
    labels = np.sort(prediction_labels[neighbors], axis=1)
    best_label = labels[:, 0].copy()
    best_count = np.ones(len(labels), np.uint16)
    current_label = labels[:, 0].copy()
    current_count = np.ones(len(labels), np.uint16)
    for column in range(1, labels.shape[1]):
        same = labels[:, column] == current_label
        current_count = np.where(same, current_count + 1, 1)
        current_label = np.where(same, current_label, labels[:, column])
        better = current_count > best_count
        best_count[better] = current_count[better]
        best_label[better] = current_label[better]
    return best_label.astype(np.uint16, copy=False)
