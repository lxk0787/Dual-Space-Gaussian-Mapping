from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
import os
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from gmmapro.contracts import (
    AssociationResult,
    EvidencePartitionChild,
    FrameInput,
    GaussianComponent,
    InstanceSpatialAnchor,
    InstanceState,
    LiftedEntity,
)


FULL_SURFACE_SAMPLES_PER_COMPONENT = 4096
FULL_SURFACE_SIGMA_SCALE = 3.0


@dataclass(frozen=True)
class AssociationConfig:
    top_k: int = 4
    lock_threshold: float = 0.20
    max_mahalanobis_squared: float = 9.0
    candidate_margin_m: float = 0.05
    max_points_per_entity: int = 4096
    minimum_component_weight: float = 1.0e-6
    relative_component_support: float = 0.10
    component_ambiguity_ratio: float = 1.25
    component_competition: bool = True
    global_one_to_one: bool = True
    strong_many_to_one_threshold: float = 0.50
    boundary_conditioned_reuse: bool = True
    reuse_max_aabb_gap_m: float = 0.08
    conflict_anchor_max_target_ratio: float = 0.50
    online_track_stabilization: bool = False
    online_track_min_positive_frames: int = 5
    online_track_raw_boundary_constraints: bool = False
    merge_min_score: float = 0.20
    merge_min_combined_score: float = 0.60
    merge_observations: int = 0
    merge_consensus_ratio: float = 0.75
    # Zero derives the conservative 2-D box from the actual Mahalanobis gate.
    projection_sigma: float = 0.0
    projection_sigma_margin: float = 0.05
    raycast_frustum_margin_m: float = 0.05
    # Experimental only: sparse evaluation changes floating tie order in the
    # online loop even though the depth test is mathematically necessary.
    # Keep disabled until the entire original reduction moves to native code.
    raycast_depth_gate: bool = False
    reuse_raycast_likelihoods: bool = False
    covariance_regularizer: float = 1.0e-6
    graph_iterations: int = 0
    graph_k_neighbors: int = 8
    graph_radius_scale: float = 2.5
    graph_smoothness: float = 0.50
    graph_normal_cosine: float = 0.85
    graph_max_scale_ratio: float = 4.0
    graph_boundary_evidence: float = 2.0
    boundary_adaptive: bool = False
    boundary_depth_absolute_m: float = 0.04
    boundary_depth_relative: float = 0.02
    boundary_normal_cosine: float = 0.90
    boundary_mark_radius_px: int = 3
    boundary_depth_tolerance_m: float = 0.10
    boundary_detail_voxel_m: float = 0.12
    boundary_detail_min_points: int = 4
    boundary_detail_max_components: int = 512
    boundary_detail_max_total_components: int = 4096
    boundary_detail_covariance_floor: float = 4.0e-4
    boundary_large_sigma_m: float = 0.12
    boundary_support_sigma_scale: float = 0.75
    # Association/raycast stay conservative at object boundaries, while the
    # final common-surface decoder may use a wider support to avoid holes.
    surface_label_boundary_support_sigma_scale: float = 0.75
    # Preserve the adaptive occupied GMM as the geometry/body representation,
    # and add tiny instance-only supports solely where one Gaussian is claimed
    # by multiple current entities.  These anchors never carry semantics.
    spatial_anchors_enabled: bool = False
    spatial_anchor_voxel_m: float = 0.06
    spatial_anchor_support_sigma: float = 2.0
    spatial_anchor_min_points: int = 4
    spatial_anchor_min_decode_observations: int = 2
    spatial_anchor_max_per_frame: int = 256
    spatial_anchor_max_total: int = 8192
    spatial_anchor_variance_floor: float = 1.0e-4
    spatial_anchor_association_weight: float = 1.0
    # Adaptive native refinement for contested large occupied Gaussians.  In
    # contrast to spatial anchors, these children enter the normal GMMap
    # R-tree, fusion and lineage paths.
    conflict_detail_enabled: bool = False
    conflict_detail_min_points: int = 8
    conflict_detail_max_children_per_parent: int = 4
    conflict_detail_max_components_per_frame: int = 64
    conflict_detail_max_total_components: int = 4096
    conflict_detail_covariance_floor: float = 1.0e-4
    conflict_detail_max_sigma_m: float = 0.08
    # A transient 2-D mask disagreement must not immediately become permanent
    # map geometry.  Confirm the same parent/object conflict across frames and
    # refine each pair at most once.
    conflict_detail_min_confirmations: int = 1
    conflict_detail_min_instance_observations: int = 1
    contested_parent_cannot_link: bool = False
    # Reversible instance-only partition of contested occupied Gaussians.  The
    # large adaptive Gaussian remains intact; only its sparse top-K evidence is
    # given local child likelihoods after repeated agreement.  Repeated
    # contradiction rolls the child back without mutating geometry.
    reversible_partitions_enabled: bool = False
    partition_min_points: int = 4
    partition_activation_observations: int = 3
    partition_rollback_contradictions: int = 3
    partition_max_children_per_parent: int = 4
    partition_max_total_children: int = 4096
    partition_covariance_floor: float = 1.0e-4
    partition_max_sigma_m: float = 0.08
    partition_support_sigma: float = 2.0
    partition_association_weight: float = 1.0
    # Partition children are an optional local correction, not an unconditional
    # replacement for the native component evidence.  These conservative
    # decoder gates are deliberately independent of association/creation.
    partition_decode_min_likelihood: float = 0.35
    partition_override_margin: float = 0.05
    partition_mode_hellinger_max: float = 0.35
    partition_mode_gap_m: float = 0.04
    partition_activation_likelihood_ratio: float = 1.25
    partition_world_reparent: bool = False
    # Low-dimensional instance responsibility in whitened coordinates of an
    # occupied parent Gaussian. Geometry and object-level language embeddings
    # remain unchanged; the gate is inactive until multi-view Bayes evidence
    # beats a constant top-K decoder.
    responsibility_field_enabled: bool = False
    responsibility_maximum_instances: int = 4
    responsibility_minimum_points: int = 16
    responsibility_minimum_views: int = 3
    responsibility_minimum_depth_consistency: float = 0.70
    responsibility_entropy_gate: float = 0.45
    responsibility_minimum_separation: float = 1.0
    responsibility_activation_log_bayes_factor: float = 6.0
    responsibility_split_log_bayes_factor: float = 14.0
    responsibility_split_separation: float = 2.5
    responsibility_rollback_contradictions: int = 3
    responsibility_ridge: float = 1.0e-3
    responsibility_maximum_linear_norm: float = 6.0
    responsibility_decode_temperature: float = 1.0
    responsibility_decode_tentative: bool = False
    responsibility_tentative_minimum_modes: int = 2
    responsibility_tentative_minimum_views: int = 2
    responsibility_execute_splits: bool = False
    responsibility_split_covariance_floor: float = 1.0e-4
    responsibility_split_max_sigma_m: float = 0.08
    responsibility_split_max_per_frame: int = 32
    responsibility_split_max_total: int = 2048
    # Controlled representation replacement: OVI owns online object identity,
    # while stable superpoint lineages are accumulated into an independently
    # fitted per-object GMM bank.  No component may cross a resolved object
    # boundary, unlike native shared-GMMap top-K evidence.
    identity_conditioned_lineage_gmm: bool = False
    lineage_gmm_coreset_voxel_m: float = 0.01
    lineage_gmm_incremental_model_voxel_m: float = 0.0
    lineage_gmm_component_budget: int = 2048
    lineage_gmm_covariance_floor_m: float = 0.01
    lineage_gmm_support_sigma: float = 3.0
    lineage_gmm_minimum_points_per_component: int = 8
    lineage_gmm_split_refinement_steps: int = 3
    lineage_gmm_size_exponent: float = 0.5
    lineage_gmm_candidate_components: int = 2048
    lineage_gmm_chunk_size: int = 2048
    lineage_gmm_workers: int = -1
    lineage_gmm_device: str = "cpu"
    lineage_gmm_resolved_cell_deduplication: bool = False
    lineage_gmm_external_surface_observations: bool = False
    lineage_gmm_weighted_cells: bool = False
    lineage_gmm_effective_view_cap: int = 8
    lineage_gmm_incremental: bool = False
    lineage_gmm_budget_rebalance_interval: int = 10
    lineage_gmm_budget_maintenance_operations: int = 16
    lineage_gmm_budget_fill_updates: int = 0
    lineage_gmm_conflict_consensus_ratio: float = 0.0
    lineage_gmm_conflict_fractional_responsibility: bool = False
    lineage_gmm_conflict_responsibility_power: float = 1.0
    lineage_gmm_conflict_minimum_probability: float = 0.0
    lineage_gmm_component_weight_mode: str = "object_mixture"
    lineage_gmm_decode_score_mode: str = "mahalanobis_support"
    lineage_gmm_minimum_cell_views: int = 1
    lineage_gmm_minimum_cell_views_conflicts_only: bool = False
    lineage_gmm_retain_raw_cells: bool = True
    lineage_gmm_external_validity_resolver: bool = False
    lineage_gmm_boundary_topology: bool = False
    lineage_gmm_boundary_voxel_m: float = 0.04
    lineage_gmm_boundary_radius_m: float = 0.06
    lineage_gmm_boundary_minimum_views: int = 2
    lineage_gmm_boundary_window_frames: int = 10
    lineage_gmm_boundary_oriented_planes: bool = False
    lineage_gmm_boundary_orientation_consistency: float = 0.70
    lineage_gmm_boundary_plane_side_epsilon_m: float = 0.01
    lineage_gmm_boundary_crossing_penalty: float = 0.0
    lineage_gmm_shape_merge_weight: float = 0.0
    lineage_gmm_boundary_oriented_splits: bool = False
    lineage_gmm_boundary_soft_assignments: bool = True
    # Optional RADSeg/RayFronts-inspired local class evidence.  Only class IDs,
    # scalar scores and 3-D moments are retained; identity and the object-level
    # language embedding remain owned by the unchanged OVI path.
    sparse_semantic_modes: bool = False
    sparse_semantic_voxel_m: float = 0.04
    sparse_semantic_minimum_confidence: float = 0.25
    sparse_semantic_minimum_views: int = 2
    sparse_semantic_maximum_modes_per_object_class: int = 8
    sparse_semantic_override_minimum_score: float = 0.55
    sparse_semantic_override_margin: float = 0.15
    sparse_semantic_decode_policy: str = "legacy_max"
    sparse_semantic_override_minimum_posterior: float = 0.50
    sparse_semantic_override_bayes_factor: float = 5.0
    # Track-first identity is intentionally independent from decode-only
    # anchors/partitions.  It is a bounded causal observation graph.
    track_first_enabled: bool = False
    track_first_assignment_threshold: Optional[float] = None
    track_first_window: int = 5
    track_first_component_weight: float = 0.35
    track_first_reprojection_weight: float = 0.35
    track_first_native_weight: float = 0.20
    track_first_aabb_weight: float = 0.10
    track_first_minimum_cues: int = 2
    track_first_strong_reprojection: float = 0.50
    track_first_aabb_gap_m: float = 0.08
    track_first_observation_history: bool = False
    track_first_min_confirmed_observations: int = 3
    track_first_tentative_max_age: int = 10
    track_first_commit_consensus_ratio: float = 0.60
    track_first_history_points: int = 256
    track_first_depth_tolerance_m: float = 0.05
    track_first_depth_tolerance_relative: float = 0.02
    track_first_robust_history: bool = False
    track_first_support_points_total: int = 2048
    track_first_support_voxel_m: float = 0.04
    track_first_projection_splat_radius_px: int = 2
    track_first_projection_min_support: int = 16
    track_first_tentative_max_misses: int = 10
    track_first_group_source_observations: bool = False
    track_first_native_continuity_guard: bool = False
    track_first_confirmed_match_cascade: bool = False
    track_first_visibility_conditioned_affinity: bool = False
    track_first_visible_contradiction_gate: bool = False
    track_first_visible_contradiction_min_fraction: float = 0.10
    track_first_visible_contradiction_max_overlap: float = 0.02
    track_first_visible_contradiction_min_depth_consistency: float = 0.50
    track_first_retired_tentative_alias: bool = False
    track_first_sparse_transport: bool = False
    track_first_transport_temperature: float = 0.05
    track_first_transport_iterations: int = 40
    track_first_projection_cuda: bool = False
    # Trace3D-style reverse responsibility over the continuous occupied-GMM
    # support.  This is a bounded identity cue only: it stores neither a hard
    # component label nor appearance/language features.
    gaussian_instance_trace: bool = False
    gaussian_instance_trace_window: int = 5
    gaussian_instance_trace_purity_exponent: float = 1.0
    gaussian_instance_trace_maximum_instances: int = 4
    gaussian_instance_trace_max_points_per_entity: int = 512
    observation_replay_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0.0 <= self.lock_threshold <= 1.0:
            raise ValueError("lock_threshold must be in [0, 1]")
        if self.max_mahalanobis_squared <= 0.0:
            raise ValueError("max_mahalanobis_squared must be positive")
        if self.candidate_margin_m < 0.0 or self.max_points_per_entity <= 0:
            raise ValueError("invalid candidate sampling configuration")
        if not 0.0 <= self.relative_component_support <= 1.0:
            raise ValueError("relative_component_support must be in [0, 1]")
        if self.component_ambiguity_ratio < 1.0:
            raise ValueError("component_ambiguity_ratio must be at least one")
        if not 0.0 <= self.strong_many_to_one_threshold <= 1.0:
            raise ValueError("strong_many_to_one_threshold must be in [0, 1]")
        if self.reuse_max_aabb_gap_m < 0.0:
            raise ValueError("reuse_max_aabb_gap_m must be non-negative")
        if not 0.0 <= self.conflict_anchor_max_target_ratio <= 1.0:
            raise ValueError("conflict_anchor_max_target_ratio must be in [0, 1]")
        if self.online_track_min_positive_frames <= 0:
            raise ValueError("online_track_min_positive_frames must be positive")
        if (
            not 0.0 <= self.merge_min_score <= 1.0
            or not 0.0 <= self.merge_min_combined_score <= 2.0
            or self.merge_observations < 0
            or not 0.0 <= self.merge_consensus_ratio <= 1.0
        ):
            raise ValueError("invalid delayed instance merge configuration")
        if (
            self.projection_sigma < 0.0
            or self.projection_sigma_margin < 0.0
            or self.raycast_frustum_margin_m < 0.0
        ):
            raise ValueError("invalid raycast projection configuration")
        if self.graph_iterations < 0 or self.graph_k_neighbors <= 0:
            raise ValueError("invalid graph iteration configuration")
        if self.graph_radius_scale <= 0.0 or self.graph_max_scale_ratio < 1.0:
            raise ValueError("invalid graph geometry configuration")
        if not 0.0 <= self.graph_smoothness <= 1.0:
            raise ValueError("graph_smoothness must be in [0, 1]")
        if not 0.0 <= self.graph_normal_cosine <= 1.0:
            raise ValueError("graph_normal_cosine must be in [0, 1]")
        if self.graph_boundary_evidence < 0.0:
            raise ValueError("graph_boundary_evidence must be non-negative")
        if self.boundary_depth_absolute_m < 0.0 or self.boundary_depth_relative < 0.0:
            raise ValueError("boundary depth thresholds must be non-negative")
        if not 0.0 <= self.boundary_normal_cosine <= 1.0:
            raise ValueError("boundary_normal_cosine must be in [0, 1]")
        if self.boundary_mark_radius_px < 0 or self.boundary_depth_tolerance_m <= 0.0:
            raise ValueError("invalid boundary component marking configuration")
        if (
            self.boundary_detail_voxel_m <= 0.0
            or self.boundary_detail_min_points < 3
            or self.boundary_detail_max_components <= 0
            or self.boundary_detail_max_total_components <= 0
            or self.boundary_detail_covariance_floor <= 0.0
        ):
            raise ValueError("invalid boundary detail Gaussian configuration")
        if (
            self.boundary_large_sigma_m <= 0.0
            or not 0.0 < self.boundary_support_sigma_scale <= 1.0
            or not 0.0 < self.surface_label_boundary_support_sigma_scale <= 1.5
        ):
            raise ValueError("invalid boundary support configuration")
        if (
            self.spatial_anchor_voxel_m <= 0.0
            or self.spatial_anchor_support_sigma <= 0.0
            or self.spatial_anchor_min_points < 2
            or self.spatial_anchor_min_decode_observations <= 0
            or self.spatial_anchor_max_per_frame <= 0
            or self.spatial_anchor_max_total <= 0
            or self.spatial_anchor_variance_floor <= 0.0
            or self.spatial_anchor_association_weight < 0.0
        ):
            raise ValueError("invalid spatial anchor configuration")
        if (
            self.conflict_detail_min_points < 4
            or self.conflict_detail_max_children_per_parent <= 0
            or self.conflict_detail_max_components_per_frame <= 0
            or self.conflict_detail_max_total_components <= 0
            or self.conflict_detail_covariance_floor <= 0.0
            or self.conflict_detail_max_sigma_m <= 0.0
            or self.conflict_detail_min_confirmations <= 0
            or self.conflict_detail_min_instance_observations <= 0
        ):
            raise ValueError("invalid conflict detail Gaussian configuration")
        if (
            self.partition_min_points < 3
            or self.partition_activation_observations <= 0
            or self.partition_rollback_contradictions <= 0
            or self.partition_max_children_per_parent <= 0
            or self.partition_max_total_children <= 0
            or self.partition_covariance_floor <= 0.0
            or self.partition_max_sigma_m <= 0.0
            or self.partition_support_sigma <= 0.0
            or self.partition_association_weight < 0.0
            or not 0.0 <= self.partition_decode_min_likelihood <= 1.0
            or self.partition_override_margin < 0.0
            or not 0.0 <= self.partition_mode_hellinger_max <= 1.0
            or self.partition_mode_gap_m < 0.0
            or self.partition_activation_likelihood_ratio <= 1.0
        ):
            raise ValueError("invalid reversible evidence partition configuration")
        from gmmapro.representation import ResponsibilityConfig
        ResponsibilityConfig(
            enabled=self.responsibility_field_enabled,
            maximum_instances=self.responsibility_maximum_instances,
            minimum_points_per_instance=self.responsibility_minimum_points,
            minimum_independent_views=self.responsibility_minimum_views,
            minimum_depth_consistency=self.responsibility_minimum_depth_consistency,
            entropy_gate=self.responsibility_entropy_gate,
            minimum_mode_separation=self.responsibility_minimum_separation,
            activation_log_bayes_factor=(
                self.responsibility_activation_log_bayes_factor
            ),
            split_log_bayes_factor=self.responsibility_split_log_bayes_factor,
            split_mode_separation=self.responsibility_split_separation,
            rollback_contradictions=self.responsibility_rollback_contradictions,
            ridge=self.responsibility_ridge,
            maximum_linear_norm=self.responsibility_maximum_linear_norm,
            decode_temperature=self.responsibility_decode_temperature,
            tentative_minimum_modes=self.responsibility_tentative_minimum_modes,
            tentative_minimum_independent_views=(
                self.responsibility_tentative_minimum_views
            ),
        )
        if (
            self.responsibility_split_covariance_floor <= 0.0
            or self.responsibility_split_max_sigma_m <= 0.0
            or self.responsibility_split_max_per_frame <= 0
            or self.responsibility_split_max_total <= 0
        ):
            raise ValueError("invalid responsibility split configuration")
        from gmmapro.representation import LineageGMMConfig
        LineageGMMConfig(
            enabled=self.identity_conditioned_lineage_gmm,
            coreset_voxel_m=self.lineage_gmm_coreset_voxel_m,
            incremental_model_voxel_m=(
                self.lineage_gmm_incremental_model_voxel_m
            ),
            component_budget=self.lineage_gmm_component_budget,
            covariance_floor_m=self.lineage_gmm_covariance_floor_m,
            support_sigma=self.lineage_gmm_support_sigma,
            minimum_points_per_component=(
                self.lineage_gmm_minimum_points_per_component
            ),
            split_refinement_steps=self.lineage_gmm_split_refinement_steps,
            size_exponent=self.lineage_gmm_size_exponent,
            candidate_components=self.lineage_gmm_candidate_components,
            chunk_size=self.lineage_gmm_chunk_size,
            workers=self.lineage_gmm_workers,
            device=self.lineage_gmm_device,
            deduplicate_resolved_cells=(
                self.lineage_gmm_resolved_cell_deduplication
            ),
            weighted_cells=self.lineage_gmm_weighted_cells,
            effective_view_cap=self.lineage_gmm_effective_view_cap,
            conflict_consensus_ratio=(
                self.lineage_gmm_conflict_consensus_ratio
            ),
            conflict_fractional_responsibility=(
                self.lineage_gmm_conflict_fractional_responsibility
            ),
            conflict_responsibility_power=(
                self.lineage_gmm_conflict_responsibility_power
            ),
            conflict_minimum_probability=(
                self.lineage_gmm_conflict_minimum_probability
            ),
            component_weight_mode=self.lineage_gmm_component_weight_mode,
            decode_score_mode=self.lineage_gmm_decode_score_mode,
            incremental=self.lineage_gmm_incremental,
            budget_rebalance_interval=(
                self.lineage_gmm_budget_rebalance_interval
            ),
            budget_maintenance_operations=(
                self.lineage_gmm_budget_maintenance_operations
            ),
            budget_fill_updates=self.lineage_gmm_budget_fill_updates,
            boundary_topology=self.lineage_gmm_boundary_topology,
            boundary_voxel_m=self.lineage_gmm_boundary_voxel_m,
            boundary_radius_m=self.lineage_gmm_boundary_radius_m,
            boundary_minimum_views=(
                self.lineage_gmm_boundary_minimum_views
            ),
            boundary_window_frames=self.lineage_gmm_boundary_window_frames,
            boundary_oriented_planes=(
                self.lineage_gmm_boundary_oriented_planes
            ),
            boundary_orientation_consistency=(
                self.lineage_gmm_boundary_orientation_consistency
            ),
            boundary_plane_side_epsilon_m=(
                self.lineage_gmm_boundary_plane_side_epsilon_m
            ),
            boundary_crossing_penalty=(
                self.lineage_gmm_boundary_crossing_penalty
            ),
            shape_merge_weight=self.lineage_gmm_shape_merge_weight,
            boundary_oriented_splits=(
                self.lineage_gmm_boundary_oriented_splits
            ),
            boundary_soft_assignments=(
                self.lineage_gmm_boundary_soft_assignments
            ),
        )
        from gmmapro.semantics import SparseRADSegModeConfig
        SparseRADSegModeConfig(
            enabled=self.sparse_semantic_modes,
            voxel_m=self.sparse_semantic_voxel_m,
            minimum_confidence=self.sparse_semantic_minimum_confidence,
            minimum_views=self.sparse_semantic_minimum_views,
            maximum_modes_per_object_class=(
                self.sparse_semantic_maximum_modes_per_object_class
            ),
            override_minimum_score=(
                self.sparse_semantic_override_minimum_score
            ),
            override_margin=self.sparse_semantic_override_margin,
            decode_policy=self.sparse_semantic_decode_policy,
            override_minimum_posterior=(
                self.sparse_semantic_override_minimum_posterior
            ),
            override_bayes_factor=(
                self.sparse_semantic_override_bayes_factor
            ),
        )
        if self.lineage_gmm_incremental and not (
            self.identity_conditioned_lineage_gmm
            and self.lineage_gmm_external_surface_observations
        ):
            raise ValueError(
                "incremental lineage GMM requires external surface observations"
            )
        if (
            self.lineage_gmm_external_validity_resolver
            and not self.lineage_gmm_incremental
        ):
            raise ValueError(
                "external lineage validity resolver requires incremental GMM"
            )
        if self.track_first_window <= 0:
            raise ValueError("track_first_window must be positive")
        if self.gaussian_instance_trace and not (
            self.track_first_enabled or self.identity_conditioned_lineage_gmm
        ):
            raise ValueError(
                "Gaussian instance trace requires TrackFirst or external lineage GMM"
            )
        if (
            self.gaussian_instance_trace_window <= 0
            or self.gaussian_instance_trace_purity_exponent <= 0.0
            or self.gaussian_instance_trace_maximum_instances <= 0
            or self.gaussian_instance_trace_max_points_per_entity <= 0
        ):
            raise ValueError("invalid Gaussian instance trace configuration")
        if (
            self.track_first_assignment_threshold is not None
            and not 0.0 <= self.track_first_assignment_threshold <= 1.0
        ):
            raise ValueError("invalid track-first assignment threshold")
        track_weights = (
            self.track_first_component_weight,
            self.track_first_reprojection_weight,
            self.track_first_native_weight,
            self.track_first_aabb_weight,
        )
        if any(value < 0.0 for value in track_weights) or not np.isclose(sum(track_weights), 1.0):
            raise ValueError("track-first affinity weights must sum to one")
        if (
            self.track_first_minimum_cues <= 0
            or not 0.0 <= self.track_first_strong_reprojection <= 1.0
            or self.track_first_aabb_gap_m <= 0.0
        ):
            raise ValueError("invalid track-first affinity gates")
        if self.track_first_observation_history and (
            not 1 <= self.track_first_min_confirmed_observations <= self.track_first_window
            or self.track_first_tentative_max_age < self.track_first_window
            or not 0.0 <= self.track_first_commit_consensus_ratio <= 1.0
            or self.track_first_history_points <= 0
            or self.track_first_depth_tolerance_m < 0.0
            or self.track_first_depth_tolerance_relative < 0.0
        ):
            raise ValueError("invalid track-first observation-history configuration")
        if self.track_first_robust_history and (
            not self.track_first_observation_history
            or self.track_first_support_points_total < self.track_first_history_points
            or self.track_first_support_voxel_m <= 0.0
            or self.track_first_projection_splat_radius_px < 0
            or self.track_first_projection_min_support <= 0
            or self.track_first_tentative_max_misses <= 0
        ):
            raise ValueError("invalid robust track-first history configuration")
        if self.track_first_sparse_transport and (
            not self.track_first_observation_history
            or self.track_first_transport_temperature <= 0.0
            or self.track_first_transport_iterations <= 0
        ):
            raise ValueError("invalid track-first sparse transport configuration")


def load_native_module():
    try:
        return importlib.import_module("gmmap_cpp")
    except ImportError as original_error:
        repository_root = Path(__file__).resolve().parents[3]
        build_module = repository_root / "third_party" / "GMMap" / "build-cpu" / "python"
        if build_module.is_dir():
            sys.path.insert(0, str(build_module))
            try:
                return importlib.import_module("gmmap_cpp")
            except ImportError:
                pass
        raise ImportError(
            "gmmap_cpp is unavailable; build GMMap with GMMAP_BUILD_PYTHON=ON "
            "and add build-cpu/python to PYTHONPATH"
        ) from original_error


def native_config_from_camera(
    height: int,
    width: int,
    intrinsics: np.ndarray,
    max_depth_m: float,
    num_threads: int,
    use_cuda: bool = False,
    hellinger_occupied_scale: float = 5.0,
    hellinger_free: float = 0.4,
    hellinger_oversized: float = 0.4,
    min_gaussian_length: float = 0.5,
    frame_max_scale: float = 4.0,
    fusion_max_scale: float = 10.0,
    minimum_pixels: int = 200,
    minimum_lines: int = 8,
    preserve_details_far_objects: bool = False,
    preserve_details_min_range_m: float = 0.0,
    adaptive_threshold_scale: float = 0.70,
    noise_threshold: float = 0.2,
    boundary_adaptive: bool = False,
    boundary_max_scale: float = 3.0,
    boundary_hellinger_scale: float = 0.25,
    instance_conflict_min_confidence: float = 0.75,
    instance_conflict_min_weight: float = 2.0,
    native_module=None,
):
    module = native_module or load_native_module()
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    if intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must be 3x3")
    config = module.MapConfig()
    config.width = int(width)
    config.height = int(height)
    config.fx = float(intrinsics[0, 0])
    config.fy = float(intrinsics[1, 1])
    config.cx = float(intrinsics[0, 2])
    config.cy = float(intrinsics[1, 2])
    config.max_depth = float(max_depth_m)
    config.num_threads = int(num_threads)
    config.use_cuda = bool(use_cuda)
    config.hellinger_occupied_scale = float(hellinger_occupied_scale)
    config.hellinger_free = float(hellinger_free)
    config.hellinger_oversized = float(hellinger_oversized)
    config.min_gaussian_length = float(min_gaussian_length)
    config.frame_max_scale = float(frame_max_scale)
    config.fusion_max_scale = float(fusion_max_scale)
    config.minimum_pixels = int(minimum_pixels)
    config.minimum_lines = int(minimum_lines)
    config.preserve_details_far_objects = bool(preserve_details_far_objects)
    config.preserve_details_min_range = float(preserve_details_min_range_m)
    config.adaptive_threshold_scale = float(adaptive_threshold_scale)
    config.noise_threshold = float(noise_threshold)
    config.boundary_adaptive = bool(boundary_adaptive)
    config.boundary_max_scale = float(boundary_max_scale)
    config.boundary_hellinger_scale = float(boundary_hellinger_scale)
    config.instance_conflict_min_confidence = float(
        instance_conflict_min_confidence
    )
    config.instance_conflict_min_weight = float(instance_conflict_min_weight)
    return config


class GMMapInstanceBackend:
    """Occupied-Gaussian instance association with object-level semantics.

    The native map accepts only sparse instance evidence. Semantic embeddings and
    view coverage remain in ``InstanceState`` and can never reach free-space or
    occupied Gaussian storage.
    """

    def __init__(
        self,
        native_map,
        config: AssociationConfig = AssociationConfig(),
        evaluation_surface_exporter=None,
    ) -> None:
        self._map = native_map
        self.config = config
        from gmmapro.segmentation import GMMapStructureCache
        self._structure_cache = GMMapStructureCache()
        self._evaluation_surface_exporter = evaluation_surface_exporter
        self._instances: Dict[int, InstanceState] = {}
        # Object geometry is derived from native sparse evidence.  Rebuilding it
        # scans every occupied Gaussian, so keep it lazy unless an online
        # consumer explicitly needs current centroids/bounds.
        self._object_geometry_dirty = False
        self._object_geometry_refreshes = 0
        self._object_geometry_deferred_frames = 0
        self._evidence_batch_calls = 0
        self._evidence_records_written = 0
        self._last_stage_timing_us: Dict[str, int] = {}
        self._semantic_sums: Dict[int, np.ndarray] = {}
        self._next_instance_id = 1
        self._map_min: Optional[np.ndarray] = None
        self._map_max: Optional[np.ndarray] = None
        self._last_associations: Tuple[AssociationResult, ...] = ()
        self._association_scores: List[float] = []
        self._new_instance_associations = 0
        self._graph_instance_evidence: Dict[int, Dict[int, float]] = {}
        # In the OVI label-lineage control, native sparse evidence is keyed by
        # stable OVI superpoint labels rather than by the mutable global object
        # ID.  The current label->object resolver is deliberately object-table
        # state: it contains no geometry, semantics, or language embedding.
        self._external_evidence_label_mode = False
        self._external_evidence_label_to_instance: Dict[int, int] = {}
        self._external_evidence_label_updates = 0
        self._external_evidence_label_reassignments = 0
        self._graph_edges = 0
        self._graph_filled_components = 0
        self._graph_relabeled_components = 0
        self._lineage_events_consumed = 0
        self._boundary_pixels_total = 0
        self._boundary_separator_pixels_total = 0
        self._boundary_component_marks = 0
        self._boundary_detail_components_added = 0
        self._boundary_detail_cells = set()
        self._ambiguous_component_rejections = 0
        self._geometry_frame_id = None
        self._relative_support_rejections = 0
        self._strong_many_to_one_reuses = 0
        self._boundary_reuse_rejections = 0
        self._cannot_link_events = 0
        self._cannot_link_merge_rejections = 0
        self._conflict_component_write_rejections = 0
        self._conflict_anchor_components = 0
        self._instance_cannot_links: Dict[Tuple[int, int], int] = {}
        self._boundary_reuse_audit: List[Dict[str, object]] = []
        self._online_track_graph = None
        self._online_track_accepted_merges = 0
        self._instance_parent: Dict[int, int] = {}
        self._merge_pair_counts: Dict[Tuple[int, int], int] = {}
        self._merge_pair_conflicts: Dict[Tuple[int, int], int] = {}
        self._merge_consensus_rejections = 0
        self._instance_merges = 0
        self._pending_instance_aliases: List[Tuple[int, int]] = []
        self._pruned_orphan_instances = 0
        self._raycast_queries = 0
        self._raycast_candidates = 0
        self._raycast_labeled_candidates = 0
        self._raycast_bbox_pixels = 0
        self._raycast_depth_gated_pixels = 0
        self._raycast_mahalanobis_pixels = 0
        self._raycast_likelihood_cache_frame_id = None
        self._raycast_likelihood_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._raycast_likelihood_cache_hits = 0
        self._spatial_anchors: Dict[Tuple[int, int, int, int], InstanceSpatialAnchor] = {}
        self._next_spatial_anchor_id = 1
        self._spatial_anchor_tree = None
        self._spatial_anchor_tree_records: Tuple[InstanceSpatialAnchor, ...] = ()
        self._spatial_anchor_updates = 0
        self._spatial_anchor_ambiguous_components = 0
        self._spatial_anchor_overrides = 0
        self._conflict_detail_ambiguous_components = 0
        self._conflict_detail_components_added = 0
        self._conflict_detail_frames = 0
        self._conflict_detail_pair_observations: Dict[Tuple[int, int], int] = {}
        self._conflict_detail_refined_pairs = set()
        self._instance_association_observations: Dict[int, int] = {}
        self._contested_parent_reuse_rejections = 0
        self._evidence_partition_children: Dict[int, EvidencePartitionChild] = {}
        self._active_partition_pairs: Dict[Tuple[int, int], int] = {}
        # Pair -> all local modes.  The legacy primary mapping remains for
        # backward-compatible artifact loading, but is never used to collapse
        # spatially disjoint supports.
        self._partition_modes: Dict[Tuple[int, int], List[int]] = {}
        self._partition_child_view_keys: Dict[int, set] = {}
        self._partition_latest_revision: Dict[Tuple[int, int], int] = {}
        self._next_partition_child_id = 1
        self._partition_created = 0
        self._partition_activated = 0
        self._partition_updated = 0
        self._partition_rolled_back = 0
        self._partition_overrides = 0
        self._partition_lineage_migrations = 0
        self._partition_lineage_rollbacks = 0
        self._partition_lineage_reparents = 0
        self._partition_lineage_unresolved = 0
        self._partition_audit: List[Dict[str, object]] = []
        # The index contains active children only.  It is deliberately derived
        # state: lifecycle and lineage mutations invalidate it, and the first
        # spatial query rebuilds it in stable child-id order.
        self._partition_tree = None
        self._partition_tree_records: Tuple[EvidencePartitionChild, ...] = ()
        self._partition_tree_radii = np.empty(0, dtype=np.float64)
        self._partition_tree_max_radius = 0.0
        self._current_partition_view_key = -1
        from gmmapro.representation import ResponsibilityConfig, ResponsibilityField
        self._responsibility_field = ResponsibilityField(ResponsibilityConfig(
            enabled=self.config.responsibility_field_enabled,
            maximum_instances=self.config.responsibility_maximum_instances,
            minimum_points_per_instance=self.config.responsibility_minimum_points,
            minimum_independent_views=self.config.responsibility_minimum_views,
            minimum_depth_consistency=(
                self.config.responsibility_minimum_depth_consistency
            ),
            entropy_gate=self.config.responsibility_entropy_gate,
            minimum_mode_separation=self.config.responsibility_minimum_separation,
            activation_log_bayes_factor=(
                self.config.responsibility_activation_log_bayes_factor
            ),
            split_log_bayes_factor=(
                self.config.responsibility_split_log_bayes_factor
            ),
            split_mode_separation=self.config.responsibility_split_separation,
            rollback_contradictions=(
                self.config.responsibility_rollback_contradictions
            ),
            ridge=self.config.responsibility_ridge,
            maximum_linear_norm=self.config.responsibility_maximum_linear_norm,
            decode_temperature=self.config.responsibility_decode_temperature,
            tentative_minimum_modes=(
                self.config.responsibility_tentative_minimum_modes
            ),
            tentative_minimum_independent_views=(
                self.config.responsibility_tentative_minimum_views
            ),
        ))
        self._responsibility_split_parents = set()
        self._responsibility_splits_inserted = 0
        self._responsibility_split_frames = 0
        from gmmapro.representation import LineageGaussianBank, LineageGMMConfig
        self._lineage_gmm = LineageGaussianBank(LineageGMMConfig(
            enabled=self.config.identity_conditioned_lineage_gmm,
            coreset_voxel_m=self.config.lineage_gmm_coreset_voxel_m,
            incremental_model_voxel_m=(
                self.config.lineage_gmm_incremental_model_voxel_m
            ),
            component_budget=self.config.lineage_gmm_component_budget,
            covariance_floor_m=self.config.lineage_gmm_covariance_floor_m,
            support_sigma=self.config.lineage_gmm_support_sigma,
            minimum_points_per_component=(
                self.config.lineage_gmm_minimum_points_per_component
            ),
            split_refinement_steps=self.config.lineage_gmm_split_refinement_steps,
            size_exponent=self.config.lineage_gmm_size_exponent,
            candidate_components=self.config.lineage_gmm_candidate_components,
            chunk_size=self.config.lineage_gmm_chunk_size,
            workers=self.config.lineage_gmm_workers,
            device=self.config.lineage_gmm_device,
            deduplicate_resolved_cells=(
                self.config.lineage_gmm_resolved_cell_deduplication
            ),
            weighted_cells=self.config.lineage_gmm_weighted_cells,
            effective_view_cap=self.config.lineage_gmm_effective_view_cap,
            incremental=self.config.lineage_gmm_incremental,
            budget_rebalance_interval=(
                self.config.lineage_gmm_budget_rebalance_interval
            ),
            budget_maintenance_operations=(
                self.config.lineage_gmm_budget_maintenance_operations
            ),
            budget_fill_updates=(
                self.config.lineage_gmm_budget_fill_updates
            ),
            conflict_consensus_ratio=(
                self.config.lineage_gmm_conflict_consensus_ratio
            ),
            conflict_fractional_responsibility=(
                self.config.lineage_gmm_conflict_fractional_responsibility
            ),
            conflict_responsibility_power=(
                self.config.lineage_gmm_conflict_responsibility_power
            ),
            conflict_minimum_probability=(
                self.config.lineage_gmm_conflict_minimum_probability
            ),
            component_weight_mode=(
                self.config.lineage_gmm_component_weight_mode
            ),
            decode_score_mode=self.config.lineage_gmm_decode_score_mode,
            minimum_cell_views=self.config.lineage_gmm_minimum_cell_views,
            minimum_cell_views_conflicts_only=(
                self.config.lineage_gmm_minimum_cell_views_conflicts_only
            ),
            retain_raw_cells=self.config.lineage_gmm_retain_raw_cells,
            boundary_topology=self.config.lineage_gmm_boundary_topology,
            boundary_voxel_m=self.config.lineage_gmm_boundary_voxel_m,
            boundary_radius_m=self.config.lineage_gmm_boundary_radius_m,
            boundary_minimum_views=(
                self.config.lineage_gmm_boundary_minimum_views
            ),
            boundary_window_frames=(
                self.config.lineage_gmm_boundary_window_frames
            ),
            boundary_oriented_planes=(
                self.config.lineage_gmm_boundary_oriented_planes
            ),
            boundary_orientation_consistency=(
                self.config.lineage_gmm_boundary_orientation_consistency
            ),
            boundary_plane_side_epsilon_m=(
                self.config.lineage_gmm_boundary_plane_side_epsilon_m
            ),
            boundary_crossing_penalty=(
                self.config.lineage_gmm_boundary_crossing_penalty
            ),
            shape_merge_weight=self.config.lineage_gmm_shape_merge_weight,
            boundary_oriented_splits=(
                self.config.lineage_gmm_boundary_oriented_splits
            ),
            boundary_soft_assignments=(
                self.config.lineage_gmm_boundary_soft_assignments
            ),
        ))
        from gmmapro.semantics import SparseRADSegModeBank, SparseRADSegModeConfig
        self._sparse_semantic_modes = SparseRADSegModeBank(SparseRADSegModeConfig(
            enabled=self.config.sparse_semantic_modes,
            voxel_m=self.config.sparse_semantic_voxel_m,
            minimum_confidence=self.config.sparse_semantic_minimum_confidence,
            minimum_views=self.config.sparse_semantic_minimum_views,
            maximum_modes_per_object_class=(
                self.config.sparse_semantic_maximum_modes_per_object_class
            ),
            override_minimum_score=(
                self.config.sparse_semantic_override_minimum_score
            ),
            override_margin=self.config.sparse_semantic_override_margin,
            decode_policy=self.config.sparse_semantic_decode_policy,
            override_minimum_posterior=(
                self.config.sparse_semantic_override_minimum_posterior
            ),
            override_bayes_factor=(
                self.config.sparse_semantic_override_bayes_factor
            ),
        ))
        self._track_first = None
        from gmmapro.tracking import (
            GaussianInstanceTrace, GaussianInstanceTraceConfig,
        )
        self._gaussian_instance_trace = GaussianInstanceTrace(
            GaussianInstanceTraceConfig(
                enabled=self.config.gaussian_instance_trace,
                window=self.config.gaussian_instance_trace_window,
                purity_exponent=(
                    self.config.gaussian_instance_trace_purity_exponent
                ),
                maximum_instances=(
                    self.config.gaussian_instance_trace_maximum_instances
                ),
            )
        )
        if self.config.track_first_enabled:
            from gmmapro.tracking import TrackFirstAssociation, TrackFirstConfig
            self._track_first = TrackFirstAssociation(
                config=TrackFirstConfig(
                    window=self.config.track_first_window,
                    lock_threshold=(
                        self.config.track_first_assignment_threshold
                        if self.config.track_first_assignment_threshold is not None
                        else self.config.lock_threshold
                    ),
                    component_weight=self.config.track_first_component_weight,
                    reprojection_weight=self.config.track_first_reprojection_weight,
                    native_weight=self.config.track_first_native_weight,
                    aabb_weight=self.config.track_first_aabb_weight,
                    minimum_cues=self.config.track_first_minimum_cues,
                    strong_reprojection=self.config.track_first_strong_reprojection,
                    aabb_gap_m=self.config.track_first_aabb_gap_m,
                    observation_history_enabled=self.config.track_first_observation_history,
                    minimum_confirmed_observations=(
                        self.config.track_first_min_confirmed_observations
                    ),
                    tentative_max_age=self.config.track_first_tentative_max_age,
                    commit_consensus_ratio=self.config.track_first_commit_consensus_ratio,
                    history_points_per_observation=self.config.track_first_history_points,
                    depth_tolerance_m=self.config.track_first_depth_tolerance_m,
                    depth_tolerance_relative=(
                        self.config.track_first_depth_tolerance_relative
                    ),
                    robust_history_enabled=self.config.track_first_robust_history,
                    support_points_total=self.config.track_first_support_points_total,
                    support_voxel_m=self.config.track_first_support_voxel_m,
                    projection_splat_radius_px=(
                        self.config.track_first_projection_splat_radius_px
                    ),
                    projection_min_support=(
                        self.config.track_first_projection_min_support
                    ),
                    tentative_max_misses=(
                        self.config.track_first_tentative_max_misses
                    ),
                    native_continuity_guard=(
                        self.config.track_first_native_continuity_guard
                    ),
                    confirmed_match_cascade=(
                        self.config.track_first_confirmed_match_cascade
                    ),
                    visibility_conditioned_affinity=(
                        self.config.track_first_visibility_conditioned_affinity
                    ),
                    visible_contradiction_gate=(
                        self.config.track_first_visible_contradiction_gate
                    ),
                    visible_contradiction_min_fraction=(
                        self.config.track_first_visible_contradiction_min_fraction
                    ),
                    visible_contradiction_max_overlap=(
                        self.config.track_first_visible_contradiction_max_overlap
                    ),
                    visible_contradiction_min_depth_consistency=(
                        self.config
                        .track_first_visible_contradiction_min_depth_consistency
                    ),
                    retired_tentative_alias=(
                        self.config.track_first_retired_tentative_alias
                    ),
                    sparse_transport_enabled=(
                        self.config.track_first_sparse_transport
                    ),
                    sparse_transport_temperature=(
                        self.config.track_first_transport_temperature
                    ),
                    sparse_transport_iterations=(
                        self.config.track_first_transport_iterations
                    ),
                    projection_cuda_enabled=(
                        self.config.track_first_projection_cuda
                    ),
                )
            )
        self._replay_cache = None
        self._association_native_raycast = None
        self._association_prediction_frame_id = None
        self._pending_track_evidence: Dict[int, List[Tuple[int, float, int]]] = {}
        self._track_evidence_commits = 0
        self._track_evidence_buffered = 0
        self._track_evidence_discarded = 0
        self._track_projection_frame = None
        self._track_first_audit: List[Dict[str, object]] = []
        self._pending_replay_packet = None
        if self.config.observation_replay_dir:
            from gmmapro.tracking import ObservationReplayCache
            self._replay_cache = ObservationReplayCache(self.config.observation_replay_dir)

    @classmethod
    def from_camera(
        cls,
        height: int,
        width: int,
        intrinsics: np.ndarray,
        max_depth_m: float = 20.0,
        num_threads: int = 4,
        use_cuda: bool = False,
        hellinger_occupied_scale: float = 5.0,
        hellinger_free: float = 0.4,
        hellinger_oversized: float = 0.4,
        min_gaussian_length: float = 0.5,
        frame_max_scale: float = 4.0,
        fusion_max_scale: float = 10.0,
        minimum_pixels: int = 200,
        minimum_lines: int = 8,
        preserve_details_far_objects: bool = False,
        adaptive_threshold_scale: float = 0.70,
        noise_threshold: float = 0.2,
        boundary_adaptive: bool = False,
        boundary_max_scale: float = 3.0,
        boundary_hellinger_scale: float = 0.25,
        instance_conflict_min_confidence: float = 0.75,
        instance_conflict_min_weight: float = 2.0,
        config: AssociationConfig = AssociationConfig(),
        native_module=None,
        evaluation_surface_exporter=None,
    ) -> "GMMapInstanceBackend":
        module = native_module or load_native_module()
        native_config = native_config_from_camera(
            height=height,
            width=width,
            intrinsics=intrinsics,
            max_depth_m=max_depth_m,
            num_threads=num_threads,
            use_cuda=use_cuda,
            hellinger_occupied_scale=hellinger_occupied_scale,
            hellinger_free=hellinger_free,
            hellinger_oversized=hellinger_oversized,
            min_gaussian_length=min_gaussian_length,
            frame_max_scale=frame_max_scale,
            fusion_max_scale=fusion_max_scale,
            minimum_pixels=minimum_pixels,
            minimum_lines=minimum_lines,
            preserve_details_far_objects=preserve_details_far_objects,
            # This backend retains the indoor camera policy.  Outdoor runners
            # that opt into range-aware detail call native_config_from_camera
            # directly with an explicit minimum range.
            preserve_details_min_range_m=0.0,
            adaptive_threshold_scale=adaptive_threshold_scale,
            noise_threshold=noise_threshold,
            boundary_adaptive=boundary_adaptive,
            boundary_max_scale=boundary_max_scale,
            boundary_hellinger_scale=boundary_hellinger_scale,
            instance_conflict_min_confidence=instance_conflict_min_confidence,
            instance_conflict_min_weight=instance_conflict_min_weight,
            native_module=module,
        )
        return cls(
            module.InstanceMap(native_config),
            config=config,
            evaluation_surface_exporter=evaluation_surface_exporter,
        )

    @classmethod
    def from_saved_native_map(
        cls,
        native_map_path: str,
        config: AssociationConfig = AssociationConfig(),
        native_module=None,
    ) -> "GMMapInstanceBackend":
        """Load geometry and sparse evidence for deterministic offline export."""
        module = native_module or load_native_module()
        native_config = module.MapConfig()
        native_config.use_cuda = False
        native_map = module.InstanceMap(native_config)
        native_map.load(os.fspath(native_map_path))
        object_table_path = Path(native_map_path).with_name("object_table.npz")
        if object_table_path.is_file():
            with np.load(object_table_path) as metadata:
                if {
                    "semantic_mode_enabled", "semantic_mode_config_floats",
                    "semantic_mode_config_ints",
                }.issubset(metadata.files):
                    floats = np.asarray(
                        metadata["semantic_mode_config_floats"], np.float64
                    ).reshape(-1)
                    integers = np.asarray(
                        metadata["semantic_mode_config_ints"], np.int64
                    ).reshape(-1)
                    if len(floats) not in (6, 8) or len(integers) not in (4, 5):
                        raise ValueError("invalid serialized semantic-mode config")
                    config = replace(
                        config,
                        sparse_semantic_modes=bool(np.asarray(
                            metadata["semantic_mode_enabled"]
                        ).reshape(-1)[0]),
                        sparse_semantic_voxel_m=float(floats[0]),
                        sparse_semantic_minimum_confidence=float(floats[1]),
                        sparse_semantic_minimum_views=int(integers[0]),
                        sparse_semantic_maximum_modes_per_object_class=int(
                            integers[3]
                        ),
                        sparse_semantic_override_minimum_score=float(floats[4]),
                        sparse_semantic_override_margin=float(floats[5]),
                        sparse_semantic_override_minimum_posterior=(
                            float(floats[6]) if len(floats) >= 8 else
                            config.sparse_semantic_override_minimum_posterior
                        ),
                        sparse_semantic_override_bayes_factor=(
                            float(floats[7]) if len(floats) >= 8 else
                            config.sparse_semantic_override_bayes_factor
                        ),
                        sparse_semantic_decode_policy=(
                            "confidence_bayes"
                            if len(integers) >= 5 and int(integers[4]) else
                            (
                                "legacy_max" if len(integers) >= 5 else
                                config.sparse_semantic_decode_policy
                            )
                        ),
                    )
        backend = cls(native_map, config=config)
        if object_table_path.is_file():
            table = np.load(object_table_path)
            if "alias_ids" in table and "alias_targets" in table:
                alias_ids = np.asarray(table["alias_ids"], dtype=np.uint32)
                alias_targets = np.asarray(table["alias_targets"], dtype=np.uint32)
                if alias_ids.shape != alias_targets.shape:
                    raise ValueError("serialized instance alias arrays differ in shape")
                backend._instance_parent.update(
                    {
                        int(source): int(target)
                        for source, target in zip(alias_ids, alias_targets)
                    }
                )
            if "cannot_link_pairs" in table and "cannot_link_counts" in table:
                pairs = np.asarray(table["cannot_link_pairs"], dtype=np.uint32).reshape(
                    -1, 2
                )
                counts = np.asarray(table["cannot_link_counts"], dtype=np.uint32)
                if len(pairs) != len(counts):
                    raise ValueError("serialized cannot-link arrays differ in length")
                backend._instance_cannot_links.update(
                    {
                        tuple(sorted((int(pair[0]), int(pair[1])))): int(count)
                        for pair, count in zip(pairs, counts)
                    }
                )
            if (
                "evidence_label_ids" in table
                and "evidence_label_instance_ids" in table
            ):
                label_ids = np.asarray(
                    table["evidence_label_ids"], dtype=np.uint64
                )
                label_instances = np.asarray(
                    table["evidence_label_instance_ids"], dtype=np.uint32
                )
                if label_ids.shape != label_instances.shape:
                    raise ValueError(
                        "serialized evidence label resolver arrays differ in shape"
                    )
                backend._external_evidence_label_mode = bool(
                    np.asarray(
                        table["evidence_label_mode"]
                        if "evidence_label_mode" in table.files
                        else np.array([1], np.uint8)
                    ).reshape(-1)[0]
                )
                backend._external_evidence_label_to_instance = {
                    int(label): int(instance)
                    for label, instance in zip(label_ids, label_instances)
                    if int(label) > 0 and int(instance) > 0
                }
                backend._lineage_gmm.set_label_resolver(
                    backend._external_evidence_label_to_instance
                )
            backend._lineage_gmm.load_arrays(table)
            backend._sparse_semantic_modes.load_arrays(table)
            lineage_state_path = object_table_path.with_name(
                "lineage_gmm_observation_state.npz"
            )
            if lineage_state_path.is_file():
                with np.load(lineage_state_path) as lineage_state:
                    backend._lineage_gmm.load_arrays(lineage_state)
            anchor_fields = {
                "anchor_ids", "anchor_instance_ids", "anchor_cells",
                "anchor_means", "anchor_variances", "anchor_evidence_weights",
                "anchor_observations", "anchor_last_frames",
                "anchor_source_component_ids",
            }
            if anchor_fields.issubset(table.files):
                anchor_ids = np.asarray(table["anchor_ids"], dtype=np.uint64)
                anchor_instances = np.asarray(
                    table["anchor_instance_ids"], dtype=np.uint32
                )
                anchor_cells = np.asarray(table["anchor_cells"], dtype=np.int64).reshape(
                    -1, 3
                )
                anchor_means = np.asarray(
                    table["anchor_means"], dtype=np.float64
                ).reshape(-1, 3)
                anchor_variances = np.asarray(
                    table["anchor_variances"], dtype=np.float64
                ).reshape(-1, 3)
                anchor_weights = np.asarray(
                    table["anchor_evidence_weights"], dtype=np.float64
                )
                anchor_observations = np.asarray(
                    table["anchor_observations"], dtype=np.uint32
                )
                anchor_frames = np.asarray(
                    table["anchor_last_frames"], dtype=np.int64
                )
                anchor_sources = np.asarray(
                    table["anchor_source_component_ids"], dtype=np.uint64
                )
                lengths = {
                    len(anchor_ids), len(anchor_instances), len(anchor_cells),
                    len(anchor_means), len(anchor_variances), len(anchor_weights),
                    len(anchor_observations), len(anchor_frames), len(anchor_sources),
                }
                if len(lengths) != 1:
                    raise ValueError("serialized spatial anchor arrays differ in length")
                for values in zip(
                    anchor_ids, anchor_instances, anchor_cells, anchor_means,
                    anchor_variances, anchor_weights, anchor_observations,
                    anchor_frames, anchor_sources,
                ):
                    (anchor_id, instance_id, cell, mean, variance, weight,
                     observations, last_frame, source_id) = values
                    key = (int(instance_id),) + tuple(int(value) for value in cell)
                    backend._spatial_anchors[key] = InstanceSpatialAnchor(
                        anchor_id=int(anchor_id),
                        instance_id=int(instance_id),
                        mean_xyz=np.asarray(mean, dtype=np.float64),
                        variance_xyz=np.asarray(variance, dtype=np.float64),
                        evidence_weight=float(weight),
                        observations=int(observations),
                        last_observed_frame=int(last_frame),
                        source_component_id=int(source_id),
                    )
                if len(anchor_ids):
                    backend._next_spatial_anchor_id = int(np.max(anchor_ids)) + 1
            partition_fields = {
                "partition_child_ids", "partition_parent_component_ids",
                "partition_instance_ids", "partition_means",
                "partition_covariances", "partition_evidence_weights",
                "partition_positive_observations",
                "partition_contradiction_observations",
                "partition_consecutive_positive",
                "partition_consecutive_contradictions", "partition_revisions",
                "partition_states", "partition_last_frames",
            }
            if partition_fields.issubset(table.files):
                arrays = {
                    key: np.asarray(table[key]) for key in partition_fields
                }
                lengths = {len(value) for value in arrays.values()}
                if len(lengths) != 1:
                    raise ValueError(
                        "serialized evidence partition arrays differ in length"
                    )
                state_names = ("tentative", "active", "rolled_back")
                for index in range(len(arrays["partition_child_ids"])):
                    state_code = int(arrays["partition_states"][index])
                    if state_code < 0 or state_code >= len(state_names):
                        raise ValueError("invalid serialized partition state")
                    child = EvidencePartitionChild(
                        child_id=int(arrays["partition_child_ids"][index]),
                        parent_component_id=int(
                            arrays["partition_parent_component_ids"][index]
                        ),
                        instance_id=int(arrays["partition_instance_ids"][index]),
                        mean_xyz=np.asarray(
                            arrays["partition_means"][index], dtype=np.float64
                        ).reshape(3),
                        covariance_xyz=np.asarray(
                            arrays["partition_covariances"][index], dtype=np.float64
                        ).reshape(3, 3),
                        evidence_weight=float(
                            arrays["partition_evidence_weights"][index]
                        ),
                        positive_observations=int(
                            arrays["partition_positive_observations"][index]
                        ),
                        contradiction_observations=int(
                            arrays["partition_contradiction_observations"][index]
                        ),
                        consecutive_positive=int(
                            arrays["partition_consecutive_positive"][index]
                        ),
                        consecutive_contradictions=int(
                            arrays["partition_consecutive_contradictions"][index]
                        ),
                        revision=int(arrays["partition_revisions"][index]),
                        state=state_names[state_code],
                        last_observed_frame=int(
                            arrays["partition_last_frames"][index]
                        ),
                        independent_view_observations=(
                            int(table["partition_independent_views"][index])
                            if "partition_independent_views" in table.files else 0
                        ),
                        depth_consistent_observations=(
                            int(table["partition_depth_consistent_observations"][index])
                            if "partition_depth_consistent_observations" in table.files else 0
                        ),
                        likelihood_ratio_sum=(
                            float(table["partition_likelihood_ratio_sums"][index])
                            if "partition_likelihood_ratio_sums" in table.files else 0.0
                        ),
                    )
                    backend._evidence_partition_children[child.child_id] = child
                    backend._partition_child_view_keys[child.child_id] = set(
                        range(child.independent_view_observations)
                    )
                if backend._evidence_partition_children:
                    backend._next_partition_child_id = (
                        max(backend._evidence_partition_children) + 1
                    )
                    backend._rebuild_partition_pair_index()
            backend._responsibility_field.load_arrays(table)
            backend._gaussian_instance_trace.load_arrays(table)
        backend._consume_lineage_events(migrate_partitions=False)
        broad_min = np.full(3, -1.0e6, dtype=np.float32)
        broad_max = np.full(3, 1.0e6, dtype=np.float32)
        components = native_map.query_components(broad_min, broad_max, True)
        if components:
            backend._map_min = np.min(
                np.stack([np.asarray(item["bounds_min"]) for item in components]), axis=0
            ).astype(np.float32)
            backend._map_max = np.max(
                np.stack([np.asarray(item["bounds_max"]) for item in components]), axis=0
            ).astype(np.float32)
            backend._refresh_graph_evidence()
            backend._refresh_object_geometry()
            if backend._instances:
                backend._next_instance_id = max(
                    set(backend._instances).union(backend._instance_parent)
                ) + 1
        return backend

    def integrate(self, frame: FrameInput) -> Tuple[AssociationResult, ...]:
        self.integrate_geometry(frame)
        return self.integrate_instance_evidence(frame)

    def integrate_geometry(self, frame: FrameInput) -> None:
        """Integrate depth before entity fusion without writing label evidence.

        Splitting geometry integration from instance evidence lets the current
        occupied GMM generate structural regions for the same frame.  The
        existing ``integrate`` method remains behaviorally identical.
        """
        self._validate_frame(frame)
        if self._geometry_frame_id is not None:
            raise RuntimeError(
                "geometry for frame {} is still awaiting instance evidence".format(
                    self._geometry_frame_id
                )
            )
        depth = np.ascontiguousarray(frame.depth_m, dtype=np.float32)
        pose = np.ascontiguousarray(frame.world_from_camera, dtype=np.float32)
        boundary_mask = None
        native_depth = depth
        if self.config.boundary_adaptive:
            boundary_mask, separator_mask = self._compute_boundary_masks(frame)
            self._boundary_pixels_total += int(np.count_nonzero(boundary_mask))
            self._boundary_separator_pixels_total += int(
                np.count_nonzero(separator_mask)
            )
            # Only category-agnostic entity transitions cut SPGF connectivity.
            # Native SPGF already handles depth/normal discontinuities, which are
            # retained here and used solely for cross-frame fusion protection.
            native_depth = depth.copy()
            native_depth[separator_mask] = 0.0
        stage_start = time.perf_counter()
        self._last_stage_timing_us["evidence_write"] = 0
        self._map.integrate_depth(native_depth, pose)
        self._last_stage_timing_us["native_depth"] = int(
            (time.perf_counter() - stage_start) * 1.0e6
        )
        self._object_geometry_dirty = True
        stage_start = time.perf_counter()
        self._consume_lineage_events()
        self._last_stage_timing_us["lineage"] = int(
            (time.perf_counter() - stage_start) * 1.0e6
        )
        boundary_start = time.perf_counter()
        if boundary_mask is not None and np.any(boundary_mask):
            self._add_boundary_detail_components(frame, separator_mask)
            self._consume_lineage_events()
            self._mark_boundary_components(frame, boundary_mask)
            self._object_geometry_dirty = True
        self._last_stage_timing_us["boundary"] = int(
            (time.perf_counter() - boundary_start) * 1.0e6
        )
        self._geometry_frame_id = int(frame.frame_id)

    def integrate_instance_evidence(
        self, frame: FrameInput
    ) -> Tuple[AssociationResult, ...]:
        """Associate fused entities after depth geometry has been integrated."""
        self._validate_frame(frame)
        if self._geometry_frame_id != int(frame.frame_id):
            raise RuntimeError(
                "instance evidence for frame {} has no matching geometry phase".format(
                    frame.frame_id
                )
            )

        entities = frame.entities or tuple(self._lift_entities(frame))
        camera_position = np.asarray(frame.world_from_camera[:3, 3], np.float64)
        viewing_axis = np.asarray(frame.world_from_camera[:3, 2], np.float64)
        quantized = np.concatenate((np.rint(camera_position / 0.10), np.rint(viewing_axis * 4.0))).astype(np.int64)
        self._current_partition_view_key = int(
            sum((int(value) + 1000003) * prime for value, prime in zip(
                quantized, (73856093, 19349663, 83492791, 2654435761, 97531, 314159)
            ))
        )
        prediction_start = time.perf_counter()
        if self._track_first is not None or self._replay_cache is not None:
            if self._association_prediction_frame_id != int(frame.frame_id):
                self.prepare_association_prediction(frame)
        else:
            self._association_native_raycast = None
        self._last_stage_timing_us["association_prediction"] = int(
            (time.perf_counter() - prediction_start) * 1.0e6
        )
        association_inputs = []
        for entity in sorted(entities, key=lambda item: item.entity_id):
            if not entity.is_thing:
                continue
            points = np.asarray(entity.points_world, dtype=np.float32).reshape(-1, 3)
            points = points[np.all(np.isfinite(points), axis=1)]
            if points.size == 0:
                continue
            self._extend_map_bounds(points)
            association_inputs.append((int(entity.entity_id), points, entity))
        association_start = time.perf_counter()
        self._track_projection_frame = frame
        try:
            associations = list(self._associate_entities(association_inputs))
        finally:
            self._track_projection_frame = None
        for association in associations:
            self._association_scores.append(float(association.score))
            self._new_instance_associations += int(association.is_new_instance)
        self._last_stage_timing_us["association"] = int(
            (time.perf_counter() - association_start) * 1.0e6
        )
        refresh_start = time.perf_counter()
        self._refresh_graph_evidence()
        if self.config.online_track_stabilization:
            self._ensure_object_geometry()
        else:
            self._object_geometry_deferred_frames += int(
                self._object_geometry_dirty
            )
        self._last_stage_timing_us["derived_refresh"] = int(
            (time.perf_counter() - refresh_start) * 1.0e6
        )
        self._last_associations = tuple(associations)
        if self._replay_cache is not None:
            # This is deliberately recorded *after* online association.  The
            # replay packet is an audit input and never calls CropFormer, TSDF,
            # GMMap integration, or SigLIP when it is read back.
            from gmmapro.tracking import ObservationReplayPacket
            component_ids = np.asarray(
                [component_id for item in associations for component_id, _ in item.component_votes],
                dtype=np.uint64,
            )
            component_scores = np.asarray(
                [score for item in associations for _, score in item.component_votes],
                dtype=np.float32,
            )
            component_offsets = np.cumsum(
                [0] + [len(item.component_votes) for item in associations],
                dtype=np.uint64,
            )
            self._pending_replay_packet = ObservationReplayPacket(
                frame, component_ids, component_scores,
                np.asarray(self._association_native_raycast, dtype=np.uint32),
                component_offsets=component_offsets,
                association_instance_ids=np.asarray(
                    [item.instance_id for item in associations], np.uint32
                ),
                association_scores=np.asarray(
                    [item.score for item in associations], np.float32
                ),
                association_is_new=np.asarray(
                    [item.is_new_instance for item in associations], np.uint8
                ),
                depth_consistency=np.asarray(
                    self._track_first.last_depth_consistency
                    if self._track_first is not None
                    else np.ones(len(associations)),
                    np.float32,
                ),
                visible_fraction=np.asarray(
                    self._track_first.last_visible_fraction
                    if self._track_first is not None
                    else np.ones(len(associations)),
                    np.float32,
                ),
            )
        self._geometry_frame_id = None
        self._association_prediction_frame_id = None
        return self._last_associations

    def integrate_instance_evidence_assigned(
        self, frame: FrameInput, assigned_instance_ids: Sequence[int]
    ) -> Tuple[AssociationResult, ...]:
        """Write GMMap evidence for identities fixed by an external tracker.

        This is the controlled representation-ablation entry point.  It bypasses
        every native/TrackFirst identity score, but retains GMMap continuous
        support, top-K evidence, boundary detail, responsibility decoding,
        lineage migration, and object-level semantics.  Both thing and stuff
        entities are retained because the official OVI global map assigns IDs
        to both.  Final labels are still decoded exclusively from GMMap.
        """
        return self._integrate_instance_evidence_external(
            frame, assigned_instance_ids, assigned_instance_ids
        )

    def integrate_instance_evidence_labeled(
        self, frame: FrameInput, assigned_instance_ids: Sequence[int],
        evidence_label_ids: Sequence[int],
    ) -> Tuple[AssociationResult, ...]:
        """Write stable superpoint evidence while returning current object IDs.

        ``evidence_label_ids`` are low-dimensional lineage keys.  They are
        resolved through :meth:`set_external_evidence_label_map` during every
        decode, so an OVI-local reassignment never requires destructive edits
        to already fused Gaussian evidence.
        """
        if not self._external_evidence_label_mode:
            raise RuntimeError("external evidence label resolver is not enabled")
        return self._integrate_instance_evidence_external(
            frame, assigned_instance_ids, evidence_label_ids
        )

    def _integrate_instance_evidence_external(
        self, frame: FrameInput, assigned_instance_ids: Sequence[int],
        evidence_label_ids: Sequence[int],
    ) -> Tuple[AssociationResult, ...]:
        self._validate_frame(frame)
        if self._geometry_frame_id != int(frame.frame_id):
            raise RuntimeError(
                "assigned evidence for frame {} has no matching geometry phase".format(
                    frame.frame_id
                )
            )
        entities = tuple(frame.entities or tuple(self._lift_entities(frame)))
        assigned = tuple(int(value) for value in assigned_instance_ids)
        evidence_labels = tuple(int(value) for value in evidence_label_ids)
        if len(assigned) != len(entities):
            raise ValueError(
                "assigned instance IDs must align one-to-one with lifted entities"
            )
        if len(evidence_labels) != len(entities):
            raise ValueError(
                "evidence labels must align one-to-one with lifted entities"
            )
        if self._track_first is not None:
            raise AssertionError("external OVI association cannot run TrackFirst")

        if self._lineage_gmm.enabled:
            if not self._external_evidence_label_mode:
                raise AssertionError(
                    "identity-conditioned lineage GMM requires the stable "
                    "external label resolver"
                )
            started = time.perf_counter()
            results = []
            trace_supports = []
            trace_labels = []
            for entity, instance_id, evidence_label in sorted(
                zip(entities, assigned, evidence_labels),
                key=lambda item: item[0].entity_id,
            ):
                if instance_id <= 0:
                    continue
                if evidence_label <= 0:
                    raise ValueError(
                        "positive assigned object requires evidence label"
                    )
                points = np.asarray(entity.points_world, np.float32).reshape(-1, 3)
                points = points[np.all(np.isfinite(points), axis=1)]
                if not len(points):
                    continue
                instance_id = self._resolve_instance(instance_id)
                is_new = instance_id not in self._instances
                self._instances.setdefault(instance_id, InstanceState(instance_id))
                self._instance_association_observations[instance_id] = (
                    self._instance_association_observations.get(instance_id, 0) + 1
                )
                if not self.config.lineage_gmm_external_surface_observations:
                    self._lineage_gmm.observe(evidence_label, points)
                if self.config.gaussian_instance_trace:
                    trace_points = points
                    limit = self.config.gaussian_instance_trace_max_points_per_entity
                    if len(trace_points) > limit:
                        trace_points = trace_points[np.linspace(
                            0, len(trace_points) - 1, limit, dtype=np.int64
                        )]
                    weighted = self._prepare_entity_candidates(trace_points)
                    trace_supports.append(tuple(
                        (int(component.component_id), float(weight))
                        for component, weight in weighted
                    ))
                    trace_labels.append(int(evidence_label))
                results.append(AssociationResult(
                    instance_id=int(instance_id),
                    score=1.0,
                    is_new_instance=is_new,
                    component_votes=(),
                ))
            if self.config.gaussian_instance_trace:
                self._gaussian_instance_trace.observe_frame(
                    int(frame.frame_id), trace_supports, trace_labels
                )
            self._object_geometry_dirty = True
            self._last_stage_timing_us["association_prediction"] = 0
            self._last_stage_timing_us["association"] = int(
                (time.perf_counter() - started) * 1.0e6
            )
            self._last_stage_timing_us["derived_refresh"] = 0
            self._last_associations = tuple(results)
            self._geometry_frame_id = None
            self._association_prediction_frame_id = None
            return self._last_associations

        camera_position = np.asarray(frame.world_from_camera[:3, 3], np.float64)
        viewing_axis = np.asarray(frame.world_from_camera[:3, 2], np.float64)
        quantized = np.concatenate((
            np.rint(camera_position / 0.10), np.rint(viewing_axis * 4.0)
        )).astype(np.int64)
        self._current_partition_view_key = int(sum(
            (int(value) + 1000003) * prime
            for value, prime in zip(
                quantized,
                (73856093, 19349663, 83492791, 2654435761, 97531, 314159),
            )
        ))

        prepared = []
        contexts = []
        ids = []
        labels = []
        for entity, instance_id, evidence_label in sorted(
            zip(entities, assigned, evidence_labels),
            key=lambda item: item[0].entity_id,
        ):
            if instance_id <= 0:
                continue
            if evidence_label <= 0:
                raise ValueError("positive assigned object requires evidence label")
            points = np.asarray(entity.points_world, np.float32).reshape(-1, 3)
            points = points[np.all(np.isfinite(points), axis=1)]
            if not len(points):
                continue
            self._extend_map_bounds(points)
            context = self._entity_association_context(
                (int(entity.entity_id), points, entity)
            )
            contexts.append(context)
            prepared.append(self._prepare_entity_candidates(points))
            ids.append(self._resolve_instance(instance_id))
            labels.append(int(evidence_label))

        component_instances: Dict[int, set] = {}
        component_lookup: Dict[int, GaussianComponent] = {}
        for instance_id, weighted in zip(ids, prepared):
            for component, _ in weighted:
                if component.is_free:
                    raise AssertionError("free component reached assigned evidence")
                component_lookup[int(component.component_id)] = component
                component_instances.setdefault(int(component.component_id), set()).add(
                    int(instance_id)
                )

        results = []
        pending_splits = []
        for instance_id, evidence_label, context, weighted in zip(
            ids, labels, contexts, prepared
        ):
            is_new = instance_id not in self._instances
            self._instances.setdefault(instance_id, InstanceState(instance_id))
            self._instance_association_observations[instance_id] = (
                self._instance_association_observations.get(instance_id, 0) + 1
            )
            records = [
                (int(component.component_id), float(weight), 1)
                for component, weight in weighted
            ]
            self._write_component_evidence(evidence_label, records)
            contested = [
                component
                for component, _ in weighted
                if self._is_spatial_anchor_parent(component)
                and (
                    self._external_evidence_label_mode
                    and self.config.responsibility_decode_tentative
                    or len(component_instances[int(component.component_id)]) > 1
                )
            ]
            if contested:
                pending_splits.extend(self._observe_responsibility_field(
                    evidence_label,
                    context["points"],
                    contested,
                    depth_consistency=1.0,
                ))
            results.append(AssociationResult(
                instance_id=int(instance_id),
                score=1.0,
                is_new_instance=is_new,
                component_votes=tuple(
                    (int(component.component_id), float(weight))
                    for component, weight in weighted
                ),
            ))

        self._insert_responsibility_splits(pending_splits)
        refresh_start = time.perf_counter()
        self._refresh_graph_evidence()
        self._last_stage_timing_us["derived_refresh"] = int(
            (time.perf_counter() - refresh_start) * 1.0e6
        )
        self._last_stage_timing_us["association_prediction"] = 0
        self._last_stage_timing_us["association"] = 0
        self._last_associations = tuple(results)
        self._geometry_frame_id = None
        self._association_prediction_frame_id = None
        return self._last_associations

    def set_external_evidence_label_map(
        self, label_to_instance: Mapping[int, int]
    ) -> None:
        """Atomically replace the dynamic lineage-label resolver.

        The mapping is intentionally sparse and contains only integer identity
        state.  Free Gaussians and semantic embeddings cannot enter this API.
        """
        if self.config.graph_iterations:
            raise ValueError(
                "label-lineage evidence requires graph propagation to be disabled"
            )
        normalized = {
            int(label): self._resolve_instance(int(instance))
            for label, instance in label_to_instance.items()
            if int(label) > 0 and int(instance) > 0
        }
        previous = self._external_evidence_label_to_instance
        self._external_evidence_label_reassignments += sum(
            label in previous and previous[label] != instance
            for label, instance in normalized.items()
        )
        self._external_evidence_label_to_instance = dict(sorted(normalized.items()))
        self._external_evidence_label_mode = True
        self._external_evidence_label_updates += 1
        if not self.config.lineage_gmm_external_validity_resolver:
            self._lineage_gmm.set_label_resolver(
                self._external_evidence_label_to_instance
            )
        self._object_geometry_dirty = True

    def external_lineage_component_signature(
        self, evidence_label: int
    ) -> Dict[int, float]:
        """Expose bounded occupied-Gaussian responsibility for merge audit.

        The returned map contains stable component IDs and scalar weights only.
        It cannot expose free components or language/appearance features.
        """
        if not self.config.gaussian_instance_trace:
            return {}
        return self._gaussian_instance_trace.instance_signature(
            int(evidence_label)
        )

    def external_lineage_spatial_reconnect_scores(
        self,
        evidence_labels: Sequence[int],
        label_to_instance: Mapping[int, int],
    ) -> Dict[int, float]:
        """Find an existing object supporting a reversibly detached lineage.

        This is deliberately implemented by the identity-conditioned occupied
        surface coreset, not by TSDF labels or semantics.  It lets the merge
        auditor reconnect a wrongly merged part to an already tracked object
        instead of always birthing a duplicate fragment.
        """
        return self._lineage_gmm.spatial_reconnect_scores(
            tuple(sorted({int(value) for value in evidence_labels if int(value) > 0})),
            label_to_instance,
        )

    def set_identity_gmm_valid_label_map(
        self, label_to_instance: Mapping[int, int]
    ) -> None:
        """Publish the currently valid OVI lineage identities to the GMM.

        This resolver is deliberately separate from the complete OVI identity
        map used by online association.  Removing a lineage withdraws its
        spatial model but retains its raw sufficient statistics, so a later
        OVI validity recovery is causal and reversible.
        """
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        if not self.config.lineage_gmm_external_validity_resolver:
            raise RuntimeError("external GMM validity resolver is disabled")
        normalized = {
            int(label): self._resolve_instance(int(instance))
            for label, instance in label_to_instance.items()
            if int(label) > 0 and int(instance) > 0
        }
        self._lineage_gmm.set_label_resolver(normalized)
        self._object_geometry_dirty = True

    def compact_identity_gmm_surface(
        self, points_world: np.ndarray, instance_labels: np.ndarray
    ) -> None:
        """Replace causal observations by a frozen OVI-labeled final surface.

        This exists only for the complete-OVI controlled representation
        replacement. Autonomous GMMap methods have no call path to this API.
        """
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        labels = np.asarray(instance_labels, np.uint32).reshape(-1)
        for instance_id in sorted(int(value) for value in np.unique(labels) if int(value)):
            self._instances.setdefault(instance_id, InstanceState(instance_id))
        self._lineage_gmm.replace_with_resolved_surface(points_world, labels)
        self._object_geometry_dirty = True

    def observe_identity_gmm_surface(
        self,
        points_world: np.ndarray,
        lineage_labels: np.ndarray,
        view_key: Optional[int] = None,
    ) -> int:
        """Append an online, stable-OVI-labeled depth surface observation.

        Labels are stable low-dimensional superpoint lineage keys, not object
        IDs.  The dynamic resolver remains the sole owner of later OVI
        reassignment, and no observation can enter native/free Gaussians.
        """
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        if not self.config.lineage_gmm_external_surface_observations:
            raise RuntimeError("external lineage surface observations are disabled")
        points = np.asarray(points_world, np.float32).reshape(-1, 3)
        labels = np.asarray(lineage_labels, np.uint32).reshape(-1)
        if len(points) != len(labels):
            raise ValueError("surface points and lineage labels differ in length")
        valid = (labels > 0) & np.all(np.isfinite(points), axis=1)
        cells = 0
        for label in sorted(int(value) for value in np.unique(labels[valid])):
            selected = valid & (labels == label)
            cells += self._lineage_gmm.observe(
                label, points[selected], view_key=view_key
            )
        self._object_geometry_dirty = True
        return int(cells)

    def observe_identity_gmm_surface_cells(
        self,
        lineage_labels: np.ndarray,
        raw_coordinates: np.ndarray,
        sums_xyz: np.ndarray,
        outer_sums: np.ndarray,
        counts: np.ndarray,
        view_key: Optional[int] = None,
    ) -> int:
        """Append exact pre-aggregated 1 cm surface-cell statistics.

        The API remains identity-only geometry: it cannot address native free
        Gaussians and contains neither semantic classes nor language features.
        """
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        if not self.config.lineage_gmm_external_surface_observations:
            raise RuntimeError("external lineage surface observations are disabled")
        cells = self._lineage_gmm.observe_cells(
            lineage_labels,
            raw_coordinates,
            sums_xyz,
            outer_sums,
            counts,
            view_key=view_key,
        )
        self._object_geometry_dirty = True
        return int(cells)

    def observe_identity_gmm_boundaries(
        self,
        points_world: np.ndarray,
        view_key: int,
        normals_world: Optional[np.ndarray] = None,
    ) -> int:
        """Update CropFormer negative topology without touching native GMMap.

        Boundary samples carry no object or semantic label and are consumed
        only as object-local split/merge barriers.  In particular, this API
        cannot create or annotate free-space Gaussians.
        """
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        return int(self._lineage_gmm.observe_boundary_points(
            points_world, int(view_key), normals_xyz=normals_world
        ))

    def update_identity_gmm_incremental(
        self, frame_index: int, force_rebalance: bool = False
    ) -> int:
        """Apply dirty cell deltas and atomically publish this frame's model."""
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        components = self._lineage_gmm.update_incremental_model(
            frame_index=int(frame_index), force_rebalance=bool(force_rebalance)
        )
        self._object_geometry_dirty = True
        return int(components)

    def fit_identity_gmm_snapshot(self) -> int:
        """Materialize the current online GMM without final-surface replacement."""
        if not self._lineage_gmm.enabled:
            raise RuntimeError("identity-conditioned lineage GMM is disabled")
        model = self._lineage_gmm.model()
        self._object_geometry_dirty = True
        return 0 if model is None else int(model.component_count)

    def merge_external_instances(self, instance_ids: Sequence[int]) -> int:
        """Coalesce externally equivalent IDs without imposing their numbers."""
        canonical_ids = sorted({
            self._resolve_instance(int(value))
            for value in instance_ids if int(value) > 0
        })
        if not canonical_ids:
            raise ValueError("external instance merge requires a positive ID")
        canonical = canonical_ids[0]
        for other in canonical_ids[1:]:
            canonical = self._merge_instances(canonical, other)
        return int(canonical)

    def allocate_external_instance(self) -> int:
        """Allocate an opaque internal ID for an externally tracked object."""
        return int(self._allocate_instance())

    def clone_external_instance_state(self, parent_id: int, child_id: int) -> bool:
        """Seed a resolver child from its parent's object-level semantic prior.

        Spatial support is intentionally not copied: the lineage GMM resolver
        independently determines the child's geometry.  This method transfers
        only the already aggregated semantic vector, its scalar weight, and
        view coverage.  It therefore cannot place language features on either
        occupied or free Gaussians and does not issue a new VLM query.
        """
        parent_id = self._resolve_instance(int(parent_id))
        child_id = self._resolve_instance(int(child_id))
        if parent_id == child_id:
            return False
        parent = self._instances.get(parent_id)
        child = self._instances.get(child_id)
        if parent is None or child is None:
            raise KeyError("instance-state clone requires allocated objects")
        parent_sum = self._semantic_sums.get(parent_id)
        if parent_sum is None or parent.semantic_weight <= 0.0:
            return False
        if child_id in self._semantic_sums or child.semantic_weight > 0.0:
            # A split event is one-shot.  Never overwrite independently
            # accumulated child observations if a caller retries it.
            return False
        self._semantic_sums[child_id] = parent_sum.copy()
        child.semantic_weight = float(parent.semantic_weight)
        child.semantic_embedding = (
            None
            if parent.semantic_embedding is None
            else np.asarray(parent.semantic_embedding, np.float32).copy()
        )
        child.view_coverage = (
            None
            if parent.view_coverage is None
            else np.asarray(parent.view_coverage, np.uint8).copy()
        )
        return True

    def prepare_association_prediction(self, frame: FrameInput) -> np.ndarray:
        """Cache the depth-consistent native map projection before evidence write."""
        self._validate_frame(frame)
        prediction = self.raycast_instances(
            frame, stabilize_tracks=False, include_decode=False
        )
        self._association_native_raycast = np.asarray(prediction, np.uint32)
        self._association_prediction_frame_id = int(frame.frame_id)
        return self._association_native_raycast.copy()

    def structural_regions(self, frame: FrameInput, config=None):
        """Return geometry-only GMMap regions in the current camera view."""
        self._validate_frame(frame)
        if self._geometry_frame_id != int(frame.frame_id):
            raise RuntimeError(
                "structural projection must follow geometry integration for the frame"
            )
        from gmmapro.segmentation.gmmap_structure import (
            GMMapStructureConfig,
            project_gaussian_structure,
        )

        if config is None:
            config = GMMapStructureConfig()
        points_world = self._depth_to_world(frame)
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
        if not np.any(valid):
            candidates = []
        else:
            visible = points_world[valid]
            margin = max(
                self.config.raycast_frustum_margin_m,
                float(config.graph_plane_distance_m),
            )
            candidates = self._map.query_components(
                (np.min(visible, axis=0) - margin).astype(np.float32),
                (np.max(visible, axis=0) + margin).astype(np.float32),
                True,
            )
        return project_gaussian_structure(
            frame.depth_m,
            frame.intrinsics,
            frame.world_from_camera,
            candidates,
            config,
            self._structure_cache,
        )

    def _compute_boundary_masks(
        self, frame: FrameInput
    ) -> Tuple[np.ndarray, np.ndarray]:
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0.0)
        label_boundary = np.zeros(depth.shape, dtype=bool)

        labels = np.asarray(frame.entity_masks)
        if labels.shape == depth.shape:
            horizontal = (
                valid[:, 1:] & valid[:, :-1] &
                (labels[:, 1:] != labels[:, :-1])
            )
            vertical = (
                valid[1:, :] & valid[:-1, :] &
                (labels[1:, :] != labels[:-1, :])
            )
            label_boundary[:, 1:] |= horizontal
            label_boundary[:, :-1] |= horizontal
            label_boundary[1:, :] |= vertical
            label_boundary[:-1, :] |= vertical

        boundary = label_boundary.copy()

        def add_depth_edges(first, second, first_slice, second_slice):
            pair_valid = np.isfinite(first) & np.isfinite(second) & (first > 0) & (second > 0)
            threshold = np.maximum(
                self.config.boundary_depth_absolute_m,
                self.config.boundary_depth_relative * np.minimum(first, second),
            )
            edge = pair_valid & (np.abs(first - second) > threshold)
            boundary[first_slice] |= edge
            boundary[second_slice] |= edge

        add_depth_edges(depth[:, 1:], depth[:, :-1],
                        (slice(None), slice(1, None)),
                        (slice(None), slice(None, -1)))
        add_depth_edges(depth[1:, :], depth[:-1, :],
                        (slice(1, None), slice(None)),
                        (slice(None, -1), slice(None)))

        # Perspective-correct finite-difference normals. Normal discontinuities
        # preserve coplanar-looking thin structures that have little depth jump.
        points = self._depth_to_camera(frame)
        dx = points[:, 2:, :] - points[:, :-2, :]
        dy = points[2:, :, :] - points[:-2, :, :]
        dx_mid = dx[1:-1, :, :]
        dy_mid = dy[:, 1:-1, :]
        normals = np.cross(dx_mid, dy_mid)
        norms = np.linalg.norm(normals, axis=-1)
        normal_valid = (
            valid[1:-1, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:] &
            valid[:-2, 1:-1] & valid[2:, 1:-1] & (norms > 1.0e-8)
        )
        normals /= np.maximum(norms[..., None], 1.0e-8)
        normal_boundary = np.zeros(depth.shape, dtype=bool)
        dot_horizontal = np.sum(normals[:, 1:, :] * normals[:, :-1, :], axis=-1)
        edge_horizontal = (
            normal_valid[:, 1:] & normal_valid[:, :-1] &
            (np.abs(dot_horizontal) < self.config.boundary_normal_cosine)
        )
        normal_boundary[1:-1, 2:-1] |= edge_horizontal
        normal_boundary[1:-1, 1:-2] |= edge_horizontal
        dot_vertical = np.sum(normals[1:, :, :] * normals[:-1, :, :], axis=-1)
        edge_vertical = (
            normal_valid[1:, :] & normal_valid[:-1, :] &
            (np.abs(dot_vertical) < self.config.boundary_normal_cosine)
        )
        normal_boundary[2:-1, 1:-1] |= edge_vertical
        normal_boundary[1:-2, 1:-1] |= edge_vertical
        boundary |= normal_boundary
        return boundary & valid, label_boundary & valid

    @staticmethod
    def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
        result = np.asarray(mask, dtype=bool).copy()
        for _ in range(radius):
            padded = np.pad(result, 1, mode="constant", constant_values=False)
            result = np.logical_or.reduce(
                [
                    padded[1 + dy:1 + dy + result.shape[0],
                           1 + dx:1 + dx + result.shape[1]]
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                ]
            )
        return result

    def _mark_boundary_components(
        self, frame: FrameInput, boundary_mask: np.ndarray
    ) -> None:
        setter = getattr(self._map, "set_boundary_strength", None)
        if setter is None:
            raise RuntimeError(
                "boundary-adaptive GMMap requires native boundary metadata support"
            )
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        valid_boundary = boundary_mask & np.isfinite(depth) & (depth > 0.0)
        if not np.any(valid_boundary):
            return
        points_world = self._depth_to_world(frame)[valid_boundary]
        margin = max(
            self.config.candidate_margin_m,
            self.config.boundary_depth_tolerance_m,
        )
        candidates = self._map.query_components(
            (np.min(points_world, axis=0) - margin).astype(np.float32),
            (np.max(points_world, axis=0) + margin).astype(np.float32),
            True,
        )
        near_boundary = self._dilate_binary(
            boundary_mask, self.config.boundary_mark_radius_px
        )
        camera_from_world = np.linalg.inv(frame.world_from_camera)
        rotation = camera_from_world[:3, :3]
        translation = camera_from_world[:3, 3]
        height, width = depth.shape
        for raw in candidates:
            mean_world = np.asarray(raw["mean"], dtype=np.float64)
            mean_camera = rotation @ mean_world + translation
            if mean_camera[2] <= 0.0:
                continue
            u = int(np.rint(frame.intrinsics[0, 0] * mean_camera[0] /
                            mean_camera[2] + frame.intrinsics[0, 2]))
            v = int(np.rint(frame.intrinsics[1, 1] * mean_camera[1] /
                            mean_camera[2] + frame.intrinsics[1, 2]))
            if not (0 <= u < width and 0 <= v < height and near_boundary[v, u]):
                continue
            observed_depth = float(depth[v, u])
            if not np.isfinite(observed_depth) or observed_depth <= 0.0:
                continue
            covariance_world = np.asarray(raw["covariance"], dtype=np.float64)
            covariance_camera = rotation @ covariance_world @ rotation.T
            depth_tolerance = self.config.boundary_depth_tolerance_m + 2.0 * np.sqrt(
                max(float(covariance_camera[2, 2]), 0.0)
            )
            if abs(float(mean_camera[2]) - observed_depth) <= depth_tolerance:
                setter(int(raw["component_id"]), 1.0)
                self._boundary_component_marks += 1

    def _add_boundary_detail_components(
        self, frame: FrameInput, separator_mask: np.ndarray
    ) -> None:
        add_components = getattr(self._map, "add_boundary_components", None)
        if add_components is None:
            raise RuntimeError(
                "boundary-adaptive GMMap requires native detail-component support"
            )
        labels = np.asarray(frame.entity_masks)
        if labels.shape != frame.depth_m.shape:
            return
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        selected = (
            separator_mask & np.isfinite(depth) & (depth > 0.0) & (labels > 0)
        )
        if np.count_nonzero(selected) < self.config.boundary_detail_min_points:
            return
        points = self._depth_to_world(frame)[selected].astype(np.float64)
        point_labels = labels[selected].astype(np.int64)
        cells = np.floor(points / self.config.boundary_detail_voxel_m).astype(np.int64)
        order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0], point_labels))
        points = points[order]
        point_labels = point_labels[order]
        cells = cells[order]
        changes = np.ones(len(points), dtype=bool)
        changes[1:] = (
            (point_labels[1:] != point_labels[:-1])
            | np.any(cells[1:] != cells[:-1], axis=1)
        )
        starts = np.flatnonzero(changes)
        ends = np.r_[starts[1:], len(points)]
        groups = []
        for start, end in zip(starts, ends):
            count = int(end - start)
            if count < self.config.boundary_detail_min_points:
                continue
            group = points[start:end]
            mean = np.mean(group, axis=0)
            centered = group - mean
            covariance = centered.T @ centered / max(count - 1, 1)
            covariance += np.eye(3) * self.config.boundary_detail_covariance_floor
            sort_key = (
                int(point_labels[start]),
                int(cells[start, 0]), int(cells[start, 1]), int(cells[start, 2]),
            )
            cell = cells[start]
            cell_center = (
                cell.astype(np.float64) + 0.5
            ) * self.config.boundary_detail_voxel_m
            octant = tuple(int(value) for value in (mean >= cell_center))
            spatial_key = (
                int(cell[0]), int(cell[1]), int(cell[2]), *octant
            )
            groups.append((count, sort_key, spatial_key, mean, covariance))
        groups.sort(key=lambda item: (-item[0], item[1]))
        unique_groups = []
        remaining_total = max(
            0,
            self.config.boundary_detail_max_total_components
            - len(self._boundary_detail_cells),
        )
        if remaining_total == 0:
            return
        per_frame_limit = min(
            self.config.boundary_detail_max_components, remaining_total
        )
        selected_spatial_keys = set()
        for group in groups:
            if (
                group[2] in self._boundary_detail_cells
                or group[2] in selected_spatial_keys
            ):
                continue
            unique_groups.append(group)
            selected_spatial_keys.add(group[2])
            if len(unique_groups) >= per_frame_limit:
                break
        groups = unique_groups
        if not groups:
            return
        means = np.ascontiguousarray(
            np.stack([item[3] for item in groups]), dtype=np.float32
        )
        covariances = np.ascontiguousarray(
            np.stack([item[4] for item in groups]), dtype=np.float32
        )
        counts = np.ascontiguousarray(
            np.asarray([item[0] for item in groups]), dtype=np.int32
        )
        add_components(means, covariances, counts)
        self._boundary_detail_cells.update(selected_spatial_keys)
        self._boundary_detail_components_added += len(groups)

    def _consume_lineage_events(self, migrate_partitions: bool = True) -> None:
        """Consume native lineage and migrate logical evidence partitions.

        Native sparse evidence already follows add/fuse/remove events in C++.
        Reversible children are deliberately outside native geometry, so they
        must follow the same stable component IDs here.  Historical events are
        discarded while loading a serialized object table to avoid replay.
        """
        needs_partition_events = (
            self.config.reversible_partitions_enabled and migrate_partitions
        )
        needs_responsibility_events = self.config.responsibility_field_enabled
        needs_track_events = self._track_first is not None
        needs_trace_events = self.config.gaussian_instance_trace
        if not (
            needs_partition_events or needs_track_events
            or needs_responsibility_events or needs_trace_events
        ):
            discard = getattr(self._map, "discard_lineage_events", None)
            if discard is not None:
                self._lineage_events_consumed += int(discard())
                return
        drain = getattr(self._map, "drain_lineage_events", None)
        if drain is not None:
            events = tuple(drain())
            self._lineage_events_consumed += len(events)
            if needs_track_events:
                migrations = []
                for event in events:
                    kind = event.get("kind", 0)
                    if kind not in (0, "occupied", "Occupied"):
                        continue
                    operation = event.get("op", event.get("operation", 0))
                    result_id, source_ids = self._lineage_event_ids(event)
                    if operation in (1, "fuse", "Fuse"):
                        migrations.append((result_id, source_ids))
                    elif operation in (2, "remove", "Remove"):
                        migrations.append((0, source_ids))
                self._track_first.migrate_component_events(migrations)
                self._migrate_pending_track_evidence_events(migrations)
            if needs_trace_events:
                migrations = []
                for event in events:
                    kind = event.get("kind", 0)
                    if kind not in (0, "occupied", "Occupied"):
                        continue
                    operation = event.get("op", event.get("operation", 0))
                    result_id, source_ids = self._lineage_event_ids(event)
                    if operation in (1, "fuse", "Fuse"):
                        migrations.append((result_id, source_ids))
                    elif operation in (2, "remove", "Remove"):
                        migrations.append((0, source_ids))
                self._gaussian_instance_trace.migrate_component_events(migrations)
            if needs_responsibility_events:
                for event in events:
                    kind = event.get("kind", 0)
                    if kind not in (0, "occupied", "Occupied"):
                        continue
                    operation = event.get("op", event.get("operation", 0))
                    result_id, source_ids = self._lineage_event_ids(event)
                    if operation in (1, "fuse", "Fuse"):
                        self._responsibility_field.migrate_lineage(
                            result_id, source_ids
                        )
                        if self._responsibility_split_parents.intersection(source_ids):
                            self._responsibility_split_parents.difference_update(source_ids)
                            if result_id:
                                self._responsibility_split_parents.add(result_id)
                    elif operation in (2, "remove", "Remove"):
                        self._responsibility_field.migrate_lineage(
                            0, source_ids, removed=True
                        )
                        self._responsibility_split_parents.difference_update(source_ids)
            if needs_partition_events:
                self._apply_partition_lineage_events(events)

    def _migrate_pending_track_evidence(self, result_id, source_ids) -> None:
        self._migrate_pending_track_evidence_events(((result_id, source_ids),))

    def _migrate_pending_track_evidence_events(self, events) -> None:
        redirect: Dict[int, int] = {}

        def resolve(component_id):
            path = []
            current = int(component_id)
            while current in redirect:
                path.append(current)
                current = redirect[current]
            for value in path:
                redirect[value] = current
            return current

        for result_id, source_ids in events:
            target = int(result_id) if result_id else 0
            for source in sorted({int(value) for value in source_ids}):
                if source == target or source in redirect:
                    continue
                redirect[source] = target
        if not redirect:
            return
        for instance_id, records in self._pending_track_evidence.items():
            combined: Dict[int, Tuple[float, int]] = {}
            for component_id, weight, observations in records:
                target = resolve(component_id)
                if not target:
                    continue
                old_weight, old_observations = combined.get(target, (0.0, 0))
                combined[target] = (
                    old_weight + weight, old_observations + observations
                )
            self._pending_track_evidence[instance_id] = [
                (component_id, values[0], values[1])
                for component_id, values in sorted(combined.items())
            ]

    @staticmethod
    def _lineage_event_ids(event):
        sources = event.get("sources", ())
        source_ids = []
        for source in sources:
            if isinstance(source, dict):
                source_ids.append(
                    int(source.get("component_id", source.get("id", 0)))
                )
            elif isinstance(source, (tuple, list, np.ndarray)):
                source_ids.append(int(source[0]))
            else:
                source_ids.append(int(source))
        return int(event.get("result_id", 0)), tuple(
            value for value in source_ids if value
        )

    def _rollback_partition_child(
        self, child: EvidencePartitionChild, reason: str
    ) -> None:
        if child.state == "rolled_back":
            return
        pair = (int(child.parent_component_id), self._resolve_instance(child.instance_id))
        if self._active_partition_pairs.get(pair) == child.child_id:
            self._active_partition_pairs.pop(pair, None)
        if pair in self._partition_modes:
            self._partition_modes[pair] = [
                item for item in self._partition_modes[pair] if item != child.child_id
            ]
            if not self._partition_modes[pair]:
                self._partition_modes.pop(pair, None)
        child.state = "rolled_back"
        child.consecutive_positive = 0
        self._invalidate_partition_index()
        self._partition_rolled_back += 1
        self._partition_audit.append(
            {"event": "rollback", "child_id": child.child_id, "reason": reason}
        )

    def _regularize_partition_covariance(self, covariance):
        covariance = np.asarray(covariance, dtype=np.float64)
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.clip(
            eigenvalues,
            self.config.partition_covariance_floor,
            self.config.partition_max_sigma_m ** 2,
        )
        return (eigenvectors * eigenvalues) @ eigenvectors.T

    def _merge_partition_pair(
        self, first: EvidencePartitionChild, second: EvidencePartitionChild
    ):
        canonical, absorbed = sorted((first, second), key=lambda item: item.child_id)
        left = max(float(canonical.evidence_weight), 1.0e-12)
        right = max(float(absorbed.evidence_weight), 1.0e-12)
        total = left + right
        difference = absorbed.mean_xyz - canonical.mean_xyz
        canonical.covariance_xyz = self._regularize_partition_covariance(
            (
                left * canonical.covariance_xyz
                + right * absorbed.covariance_xyz
                + (left * right / total) * np.outer(difference, difference)
            ) / total
        )
        canonical.mean_xyz = (
            left * canonical.mean_xyz + right * absorbed.mean_xyz
        ) / total
        canonical.evidence_weight = total
        canonical.positive_observations += absorbed.positive_observations
        canonical.contradiction_observations += absorbed.contradiction_observations
        canonical.consecutive_positive = max(
            canonical.consecutive_positive, absorbed.consecutive_positive
        )
        canonical.consecutive_contradictions = max(
            canonical.consecutive_contradictions, absorbed.consecutive_contradictions
        )
        canonical.revision = max(canonical.revision, absorbed.revision)
        if "active" in (canonical.state, absorbed.state):
            canonical.state = "active"
        self._rollback_partition_child(absorbed, "native-fuse-absorbed")
        return canonical

    def _rebuild_partition_pair_index(self) -> None:
        self._active_partition_pairs.clear()
        self._partition_modes.clear()
        grouped: Dict[Tuple[int, int], List[EvidencePartitionChild]] = {}
        for child in self._evidence_partition_children.values():
            child.instance_id = self._resolve_instance(child.instance_id)
            pair = (int(child.parent_component_id), int(child.instance_id))
            self._partition_latest_revision[pair] = max(
                self._partition_latest_revision.get(pair, 0), child.revision
            )
            if child.state == "rolled_back":
                continue
            grouped.setdefault(pair, []).append(child)
        for pair, children in sorted(grouped.items()):
            children.sort(key=lambda item: item.child_id)
            # A parent/instance may be genuinely multi-modal across views.
            # Do not moment-match modes here: broadening is precisely the
            # failure mode this representation avoids.
            self._active_partition_pairs[pair] = children[0].child_id
            self._partition_modes[pair] = [child.child_id for child in children]
            self._partition_latest_revision[pair] = max(
                self._partition_latest_revision.get(pair, 0),
                max(child.revision for child in children),
            )
        self._invalidate_partition_index()

    def _apply_partition_lineage_events(self, events) -> None:
        for event in events:
            kind = event.get("kind", 0)
            if kind not in (0, "occupied", "Occupied"):
                continue
            operation = event.get("op", event.get("operation", 0))
            result_id, source_ids = self._lineage_event_ids(event)
            if not self.config.partition_world_reparent:
                if operation in (1, "fuse", "Fuse") and result_id:
                    moved = 0
                    for child in self._evidence_partition_children.values():
                        if (
                            child.state != "rolled_back"
                            and child.parent_component_id in source_ids
                        ):
                            child.parent_component_id = result_id
                            if self._partition_parent_supports_child(result_id, child):
                                moved += 1
                            else:
                                self._rollback_partition_child(
                                    child, "native-fuse-parent-support-invalid"
                                )
                                self._partition_lineage_rollbacks += 1
                    self._partition_lineage_migrations += moved
                elif operation in (2, "remove", "Remove"):
                    for child in self._evidence_partition_children.values():
                        if (
                            child.state != "rolled_back"
                            and child.parent_component_id in source_ids
                        ):
                            self._rollback_partition_child(
                                child, "native-parent-remove"
                            )
                            self._partition_lineage_rollbacks += 1
                continue
            if operation in (1, "fuse", "Fuse") and result_id:
                for child in self._evidence_partition_children.values():
                    if child.state != "rolled_back" and child.parent_component_id in source_ids:
                        parent_id = self._partition_reparent_child(
                            child, preferred_ids=(result_id,), excluded_ids=source_ids
                        )
                        if parent_id:
                            child.parent_component_id = parent_id
                            self._partition_lineage_migrations += 1
                            self._partition_lineage_reparents += int(
                                parent_id != result_id
                            )
                            self._partition_audit.append({
                                "event": "reparent",
                                "child_id": child.child_id,
                                "native_result_id": int(result_id),
                                "parent_component_id": int(parent_id),
                            })
                        else:
                            self._rollback_partition_child(
                                child, "native-fuse-world-support-missing"
                            )
                            self._partition_lineage_rollbacks += 1
                            self._partition_lineage_unresolved += 1
            elif operation in (2, "remove", "Remove"):
                for child in self._evidence_partition_children.values():
                    if child.state != "rolled_back" and child.parent_component_id in source_ids:
                        parent_id = self._partition_reparent_child(
                            child, excluded_ids=source_ids
                        )
                        if parent_id:
                            child.parent_component_id = parent_id
                            self._partition_lineage_migrations += 1
                            self._partition_lineage_reparents += 1
                            self._partition_audit.append({
                                "event": "reparent",
                                "child_id": child.child_id,
                                "native_result_id": 0,
                                "parent_component_id": int(parent_id),
                            })
                        else:
                            self._rollback_partition_child(
                                child, "native-remove-world-support-missing"
                            )
                            self._partition_lineage_rollbacks += 1
                            self._partition_lineage_unresolved += 1
        self._rebuild_partition_pair_index()

    def _partition_reparent_child(
        self, child, preferred_ids=(), excluded_ids=()
    ) -> int:
        """Bind a decode child to current world support after native lineage.

        A child is a world-space object support, not an owned sub-object of one
        transient Gaussian.  Native fuse/remove may therefore reparent it to a
        nearby occupied component whose continuous support still contains the
        child mean.  This avoids treating ordinary GMMap compression as
        contradictory instance evidence.
        """
        radius = max(
            self._partition_support_radius(child), self.config.candidate_margin_m
        )
        lower = np.asarray(child.mean_xyz - radius, np.float32)
        upper = np.asarray(child.mean_xyz + radius, np.float32)
        preferred = {int(value) for value in preferred_ids}
        excluded = {int(value) for value in excluded_ids}
        candidates = []
        for raw_component in self._map.query_components(lower, upper, True):
            component = self._component_from_native(raw_component)
            if component.is_free or int(component.component_id) in excluded:
                continue
            covariance = component.covariance_xyz.astype(np.float64, copy=True)
            covariance.flat[::4] += self.config.covariance_regularizer
            try:
                delta = child.mean_xyz - component.mean_xyz
                distance = float(delta @ np.linalg.solve(covariance, delta))
            except np.linalg.LinAlgError:
                continue
            if distance <= self._support_mahalanobis_squared(component):
                candidates.append((
                    int(component.component_id) not in preferred,
                    distance,
                    int(component.component_id),
                ))
        return min(candidates)[2] if candidates else 0

    def _partition_parent_supports_child(self, parent_id, child) -> bool:
        return self._partition_reparent_child(child, (parent_id,)) == int(parent_id)

    def _associate_entity(self, points_world: np.ndarray) -> AssociationResult:
        """Compatibility wrapper for callers that associate one lifted mask."""
        return self._associate_entities(((0, points_world),))[0]

    def _prepare_entity_candidates(self, points_world: np.ndarray):
        sampled_points = self._deterministic_sample(points_world)
        margin = self.config.candidate_margin_m
        lower = np.min(sampled_points, axis=0) - margin
        upper = np.max(sampled_points, axis=0) + margin
        raw_candidates = self._map.query_components(
            lower.astype(np.float32), upper.astype(np.float32), True
        )
        components = [self._component_from_native(item) for item in raw_candidates]

        weighted_components: List[Tuple[GaussianComponent, float]] = []
        for component in components:
            component_weight = self._component_support(component, sampled_points)
            if component_weight < self.config.minimum_component_weight:
                continue
            weighted_components.append((component, component_weight))

        if weighted_components and self.config.relative_component_support > 0.0:
            peak = max(weight for _, weight in weighted_components)
            relative_cutoff = peak * self.config.relative_component_support
            retained = [
                item for item in weighted_components if item[1] >= relative_cutoff
            ]
            self._relative_support_rejections += (
                len(weighted_components) - len(retained)
            )
            weighted_components = retained
        return weighted_components

    def _score_weighted_components(self, weighted_components):
        instance_votes: Dict[int, float] = {}
        total_candidate_weight = sum(weight for _, weight in weighted_components)
        for component, component_weight in weighted_components:
            component_evidence = self._component_evidence(component)
            evidence_total = sum(component_evidence.values())
            if evidence_total <= 0.0:
                continue
            for instance_id, evidence_weight in component_evidence.items():
                instance_votes[instance_id] = instance_votes.get(instance_id, 0.0) + (
                    component_weight * evidence_weight / evidence_total
                )
        if total_candidate_weight <= 0.0:
            return {}, 0.0
        return {
            instance_id: vote / total_candidate_weight
            for instance_id, vote in instance_votes.items()
        }, total_candidate_weight

    def _invalidate_spatial_anchor_index(self) -> None:
        self._spatial_anchor_tree = None
        self._spatial_anchor_tree_records = ()

    def _ensure_spatial_anchor_index(self):
        if self._spatial_anchor_tree is not None:
            return self._spatial_anchor_tree, self._spatial_anchor_tree_records
        if not self._spatial_anchors:
            return None, ()
        from scipy.spatial import cKDTree

        records = tuple(
            sorted(self._spatial_anchors.values(), key=lambda item: item.anchor_id)
        )
        means = np.stack([item.mean_xyz for item in records]).astype(np.float64)
        self._spatial_anchor_tree = cKDTree(means)
        self._spatial_anchor_tree_records = records
        return self._spatial_anchor_tree, records

    def _score_spatial_anchors(
        self, points_world: np.ndarray
    ) -> Tuple[Dict[int, float], float]:
        """Return compact-anchor votes without changing occupancy geometry."""
        if not self.config.spatial_anchors_enabled or not self._spatial_anchors:
            return {}, 0.0
        points = self._deterministic_sample(
            np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        )
        if len(points) == 0:
            return {}, 0.0
        anchor_tree, records = self._ensure_spatial_anchor_index()
        if anchor_tree is None:
            return {}, 0.0
        from scipy.spatial import cKDTree

        point_tree = cKDTree(points)
        maximum_radius = max(
            self.config.spatial_anchor_support_sigma
            * np.sqrt(float(np.max(anchor.variance_xyz)))
            for anchor in records
        )
        nearby = anchor_tree.query_ball_point(points, maximum_radius)
        candidate_indices = sorted({index for values in nearby for index in values})
        votes: Dict[int, float] = {}
        total = 0.0
        for index in candidate_indices:
            anchor = records[index]
            radius = self.config.spatial_anchor_support_sigma * np.sqrt(
                float(np.max(anchor.variance_xyz))
            )
            point_ids = point_tree.query_ball_point(anchor.mean_xyz, radius)
            if len(point_ids) < self.config.spatial_anchor_min_points:
                continue
            differences = points[np.asarray(point_ids, dtype=np.int64)] - anchor.mean_xyz
            distances_squared = np.sum(
                differences * differences / anchor.variance_xyz.reshape(1, 3), axis=1
            )
            supported = distances_squared <= (
                self.config.spatial_anchor_support_sigma ** 2
            )
            support_count = int(np.count_nonzero(supported))
            if support_count < self.config.spatial_anchor_min_points:
                continue
            spatial = float(np.mean(np.exp(-0.5 * distances_squared[supported])))
            sample_support = min(
                1.0, support_count / float(2 * self.config.spatial_anchor_min_points)
            )
            observation_reliability = min(
                2.0, float(np.log1p(max(1, anchor.observations)))
            )
            weight = spatial * sample_support * observation_reliability
            instance_id = self._resolve_instance(anchor.instance_id)
            votes[instance_id] = votes.get(instance_id, 0.0) + weight
            total += weight
        if total <= 0.0:
            return {}, 0.0
        return {key: value / total for key, value in votes.items()}, total

    def _active_partition_children(self):
        return self._ensure_partition_index()[0]

    def _invalidate_partition_index(self) -> None:
        """Drop derived active-child spatial state after a lifecycle change."""
        self._partition_tree = None
        self._partition_tree_records = ()
        self._partition_tree_radii = np.empty(0, dtype=np.float64)
        self._partition_tree_max_radius = 0.0

    def _partition_support_radius(self, child: EvidencePartitionChild) -> float:
        covariance = np.asarray(child.covariance_xyz, dtype=np.float64).copy()
        covariance.flat[::4] += self.config.covariance_regularizer
        try:
            maximum_variance = float(np.max(np.linalg.eigvalsh(covariance)))
        except np.linalg.LinAlgError:
            return 0.0
        return self.config.partition_support_sigma * np.sqrt(
            max(0.0, maximum_variance)
        )

    def _ensure_partition_index(self):
        """Build a lazy cKDTree over active, occupied-only child means."""
        if self._partition_tree is not None:
            return self._partition_tree_records, self._partition_tree_radii
        children = tuple(
            sorted(
                (
                    child
                    for child in self._evidence_partition_children.values()
                    if child.state == "active"
                ),
                key=lambda item: item.child_id,
            )
        )
        self._partition_tree_records = children
        self._partition_tree_radii = np.asarray(
            [self._partition_support_radius(child) for child in children],
            dtype=np.float64,
        )
        self._partition_tree_max_radius = float(
            np.max(self._partition_tree_radii, initial=0.0)
        )
        if children:
            from scipy.spatial import cKDTree

            self._partition_tree = cKDTree(
                np.asarray([child.mean_xyz for child in children], dtype=np.float64)
            )
        # A non-None sentinel avoids rebuilding an empty index every query.
        else:
            self._partition_tree = False
        return self._partition_tree_records, self._partition_tree_radii

    def _partition_candidate_indices(self, points: np.ndarray) -> Tuple[int, ...]:
        """Return active child indices local to sampled points, deterministically."""
        children, _ = self._ensure_partition_index()
        if not children or self._partition_tree is False or len(points) == 0:
            return ()
        neighborhoods = self._partition_tree.query_ball_point(
            np.asarray(points, dtype=np.float64), self._partition_tree_max_radius
        )
        return tuple(sorted({index for group in neighborhoods for index in group}))

    def _partition_likelihood(self, child, points):
        covariance = np.asarray(child.covariance_xyz, dtype=np.float64).copy()
        covariance.flat[::4] += self.config.covariance_regularizer
        try:
            inverse = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            return np.zeros(len(points), dtype=np.float64)
        difference = np.asarray(points, dtype=np.float64) - child.mean_xyz
        distance = np.einsum(
            "ni,ij,nj->n", difference, inverse, difference, optimize=True
        )
        score = np.zeros(len(points), dtype=np.float64)
        supported = distance <= self.config.partition_support_sigma ** 2
        score[supported] = np.exp(-0.5 * distance[supported])
        return score

    def _score_evidence_partitions(self, points_world):
        children, _ = self._ensure_partition_index()
        if not self.config.reversible_partitions_enabled or not children:
            return {}, 0.0
        points = self._deterministic_sample(
            np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        )
        candidate_indices = self._partition_candidate_indices(points)
        votes: Dict[int, float] = {}
        total = 0.0
        for index in candidate_indices:
            child = children[index]
            likelihood = self._partition_likelihood(child, points)
            supported = likelihood > 0.0
            if np.count_nonzero(supported) < self.config.partition_min_points:
                continue
            reliability = min(
                2.0, np.log1p(max(1, child.positive_observations))
            )
            weight = float(np.mean(likelihood[supported]) * reliability)
            instance_id = self._resolve_instance(child.instance_id)
            votes[instance_id] = votes.get(instance_id, 0.0) + weight
            total += weight
        if total <= 0.0:
            return {}, 0.0
        return {key: value / total for key, value in votes.items()}, total

    def _partition_support_points(self, component, points_world):
        points = self._deterministic_sample(
            np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        )
        covariance = component.covariance_xyz.astype(np.float64, copy=True)
        covariance.flat[::4] += self.config.covariance_regularizer
        try:
            inverse = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            return np.empty((0, 3), dtype=np.float64)
        difference = points - component.mean_xyz
        distance = np.einsum(
            "ni,ij,nj->n", difference, inverse, difference, optimize=True
        )
        return points[distance <= self._support_mahalanobis_squared(component)]

    def _fit_partition_support(self, points):
        mean = np.mean(points, axis=0)
        centered = points - mean
        covariance = centered.T @ centered / max(len(points) - 1, 1)
        return mean, self._regularize_partition_covariance(covariance)

    def _partition_hellinger(self, first_mean, first_covariance, second_mean, second_covariance):
        first = self._regularize_partition_covariance(first_covariance)
        second = self._regularize_partition_covariance(second_covariance)
        average = 0.5 * (first + second)
        try:
            sign_a, logdet_a = np.linalg.slogdet(first)
            sign_b, logdet_b = np.linalg.slogdet(second)
            sign_m, logdet_m = np.linalg.slogdet(average)
            if min(sign_a, sign_b, sign_m) <= 0:
                return 1.0
            delta = np.asarray(first_mean) - np.asarray(second_mean)
            exponent = -0.125 * float(delta @ np.linalg.solve(average, delta))
            coefficient = np.exp(0.25 * (logdet_a + logdet_b) - 0.5 * logdet_m + exponent)
        except np.linalg.LinAlgError:
            return 1.0
        return float(np.sqrt(max(0.0, 1.0 - min(1.0, coefficient))))

    def _partition_mode_gap(self, first_mean, first_covariance, second_mean, second_covariance):
        distance = float(np.linalg.norm(np.asarray(first_mean) - np.asarray(second_mean)))
        first_radius = float(np.sqrt(np.max(np.linalg.eigvalsh(first_covariance))))
        second_radius = float(np.sqrt(np.max(np.linalg.eigvalsh(second_covariance))))
        return max(0.0, distance - self.config.partition_support_sigma * (first_radius + second_radius))

    def _partition_fit_likelihood(self, mean, covariance, points):
        covariance = np.asarray(covariance, np.float64).copy()
        covariance.flat[::4] += self.config.covariance_regularizer
        try:
            inverse = np.linalg.inv(covariance)
            determinant = float(np.linalg.det(covariance))
        except np.linalg.LinAlgError:
            return 0.0
        delta = np.asarray(points, np.float64) - mean
        distance = np.einsum("ni,ij,nj->n", delta, inverse, delta, optimize=True)
        normalization = max(np.sqrt(max(determinant, 1.0e-18)), 1.0e-9)
        return (
            float(np.mean(np.exp(-0.5 * distance)) / normalization)
            if len(distance) else 0.0
        )

    def _observe_evidence_partition(
        self, instance_id, points_world, ambiguous_components, frame_id, observations
    ) -> None:
        if not self.config.reversible_partitions_enabled:
            return
        instance_id = self._resolve_instance(int(instance_id))
        for component in sorted(ambiguous_components, key=lambda item: item.component_id):
            if component.is_free:
                raise RuntimeError("free Gaussian cannot own an evidence partition")
            parent_id = int(component.component_id)
            supported = self._partition_support_points(component, points_world)
            if len(supported) < self.config.partition_min_points:
                continue
            observations.setdefault(parent_id, set()).add(instance_id)
            pair = (parent_id, instance_id)
            mean, covariance = self._fit_partition_support(supported)
            child = None
            # Select only a local existing mode.  Hellinger-like local gating
            # is approximated by symmetric Mahalanobis distance, deterministic
            # and robust for these regularised tiny covariances.
            for candidate_id in sorted(self._partition_modes.get(pair, ())):
                candidate = self._evidence_partition_children.get(candidate_id)
                if candidate is None or candidate.state == "rolled_back":
                    continue
                hellinger = self._partition_hellinger(
                    mean, covariance, candidate.mean_xyz, candidate.covariance_xyz
                )
                gap = self._partition_mode_gap(
                    mean, covariance, candidate.mean_xyz, candidate.covariance_xyz
                )
                if (
                    hellinger <= self.config.partition_mode_hellinger_max
                    and gap <= self.config.partition_mode_gap_m
                ):
                    child = candidate
                    break
            own_likelihood = self._partition_fit_likelihood(mean, covariance, supported)
            competing_likelihood = 0.0
            for other in self._evidence_partition_children.values():
                if (
                    other.state != "rolled_back"
                    and other.parent_component_id == parent_id
                    and self._resolve_instance(other.instance_id) != instance_id
                ):
                    competing_likelihood = max(competing_likelihood,
                        self._partition_fit_likelihood(
                            other.mean_xyz, other.covariance_xyz, supported
                        ))
            if competing_likelihood <= 0.0:
                native_evidence = self._component_evidence(component)
                foreign = sum(
                    weight for candidate_id, weight in native_evidence.items()
                    if self._resolve_instance(candidate_id) != instance_id
                )
                total_native = sum(native_evidence.values())
                if foreign > 0.0 and total_native > 0.0:
                    competing_likelihood = self._partition_fit_likelihood(
                        component.mean_xyz, component.covariance_xyz, supported
                    ) * (foreign / total_native)
            likelihood_ratio = (
                own_likelihood / max(competing_likelihood, 1.0e-6)
                if competing_likelihood > 0.0 else 1.0
            )
            if child is None:
                current = sum(
                    item.state != "rolled_back"
                    and item.parent_component_id == parent_id
                    for item in self._evidence_partition_children.values()
                )
                current_total = sum(
                    item.state != "rolled_back"
                    for item in self._evidence_partition_children.values()
                )
                if (
                    current >= self.config.partition_max_children_per_parent
                    or current_total >= self.config.partition_max_total_children
                ):
                    continue
                revision = self._partition_latest_revision.get(pair, 0) + 1
                child = EvidencePartitionChild(
                    child_id=self._next_partition_child_id,
                    parent_component_id=parent_id,
                    instance_id=instance_id,
                    mean_xyz=mean,
                    covariance_xyz=covariance,
                    evidence_weight=float(len(supported)),
                    positive_observations=1,
                    contradiction_observations=0,
                    consecutive_positive=1,
                    consecutive_contradictions=0,
                    revision=revision,
                    state="tentative",
                    last_observed_frame=int(frame_id),
                    independent_view_observations=1,
                    depth_consistent_observations=1,
                    likelihood_ratio_sum=float(likelihood_ratio),
                )
                self._next_partition_child_id += 1
                self._evidence_partition_children[child.child_id] = child
                self._partition_modes.setdefault(pair, []).append(child.child_id)
                self._partition_child_view_keys[child.child_id] = {
                    self._current_partition_view_key
                }
                self._partition_modes[pair].sort()
                self._active_partition_pairs.setdefault(pair, child.child_id)
                self._partition_latest_revision[pair] = revision
                self._partition_created += 1
                self._partition_audit.append(
                    {"event": "create", "child_id": child.child_id, "pair": pair}
                )
                self._invalidate_partition_index()
            elif child.last_observed_frame != int(frame_id):
                left = max(child.evidence_weight, 1.0e-12)
                right = float(len(supported))
                total = left + right
                difference = mean - child.mean_xyz
                child.covariance_xyz = self._regularize_partition_covariance(
                    (
                        left * child.covariance_xyz
                        + right * covariance
                        + (left * right / total) * np.outer(difference, difference)
                    ) / total
                )
                child.mean_xyz = (left * child.mean_xyz + right * mean) / total
                child.evidence_weight = total
                child.positive_observations += 1
                child.consecutive_positive += 1
                child.consecutive_contradictions = 0
                child.last_observed_frame = int(frame_id)
                views = self._partition_child_view_keys.setdefault(child.child_id, set())
                views.add(self._current_partition_view_key)
                child.independent_view_observations = len(views)
                child.depth_consistent_observations += 1
                child.likelihood_ratio_sum += float(likelihood_ratio)
                self._partition_updated += 1
                self._invalidate_partition_index()
            if (
                child.state == "tentative"
                and child.independent_view_observations
                >= self.config.partition_activation_observations
                and child.depth_consistent_observations
                >= self.config.partition_activation_observations
                and child.likelihood_ratio_sum / max(1, child.positive_observations)
                >= self.config.partition_activation_likelihood_ratio
            ):
                child.state = "active"
                self._partition_activated += 1
                self._partition_audit.append(
                    {"event": "activate", "child_id": child.child_id}
                )
                self._invalidate_partition_index()

    def _finalize_partition_observations(self, frame_id, observations) -> None:
        if not self.config.reversible_partitions_enabled:
            return
        for child in self._evidence_partition_children.values():
            if child.state == "rolled_back" or child.parent_component_id not in observations:
                continue
            if child.instance_id in observations[child.parent_component_id]:
                continue
            if child.last_observed_frame == int(frame_id):
                continue
            child.contradiction_observations += 1
            child.consecutive_contradictions += 1
            child.consecutive_positive = 0
            if (
                child.consecutive_contradictions
                >= self.config.partition_rollback_contradictions
            ):
                self._rollback_partition_child(child, "persistent-conflict")

    def _observe_existing_partition_support(
        self, instance_id, points_world, weighted_components, observations
    ) -> None:
        """Count a contradiction only when another ID sees the child's locale.

        Merely seeing another part of a large parent is not negative evidence:
        the child may be occluded.  This local gate permits rollback after an
        ambiguity disappears without penalizing ordinary partial views.
        """
        if not self.config.reversible_partitions_enabled:
            return
        instance_id = self._resolve_instance(int(instance_id))
        points = self._deterministic_sample(
            np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        )
        parent_ids = {
            int(component.component_id) for component, _ in weighted_components
        }
        children, _ = self._ensure_partition_index()
        candidate_indices = self._partition_candidate_indices(points)
        for index in candidate_indices:
            child = children[index]
            if (
                child.parent_component_id not in parent_ids
            ):
                continue
            supported = self._partition_likelihood(child, points) > 0.0
            if np.count_nonzero(supported) >= self.config.partition_min_points:
                observations.setdefault(child.parent_component_id, set()).add(
                    instance_id
                )

    def _label_with_evidence_partitions(
        self, points_world, initial_labels, initial_scores=None
    ):
        labels = np.asarray(initial_labels, dtype=np.uint32).copy()
        children, radii = self._ensure_partition_index()
        if not self.config.reversible_partitions_enabled or not children:
            return labels
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if len(points) != len(labels):
            raise ValueError("partition labeling points and labels differ in length")
        if initial_scores is None:
            base_scores = np.zeros(len(points), dtype=np.float64)
        else:
            base_scores = np.asarray(initial_scores, dtype=np.float64).reshape(-1)
            if len(base_scores) != len(points):
                raise ValueError("partition labeling scores and points differ in length")
        best_score = np.zeros(len(points), dtype=np.float64)
        best_label = np.zeros(len(points), dtype=np.uint32)
        from scipy.spatial import cKDTree

        point_tree = cKDTree(points)
        for child, radius in zip(children, radii):
            point_ids = point_tree.query_ball_point(child.mean_xyz, float(radius))
            if not point_ids:
                continue
            point_ids = np.asarray(sorted(point_ids), dtype=np.int64)
            score = self._partition_likelihood(child, points[point_ids])
            update = score > best_score[point_ids]
            if not np.any(update):
                continue
            updated_ids = point_ids[update]
            best_score[updated_ids] = score[update]
            best_label[updated_ids] = self._resolve_instance(child.instance_id)
        # The no-margin/no-threshold configuration is retained for the exact
        # indexed-vs-brute-force regression test.  Normal presets require both
        # local partition confidence and a margin over native evidence before a
        # different instance can replace the native top-1 label.
        update = best_label != 0
        update &= best_score >= self.config.partition_decode_min_likelihood
        different = labels != best_label
        update &= (~different) | (
            best_score >= base_scores + self.config.partition_override_margin
        )
        self._partition_overrides += int(
            np.count_nonzero(update & different)
        )
        labels[update] = best_label[update]
        return labels

    def _upsert_spatial_anchors(
        self,
        instance_id: int,
        points_world: np.ndarray,
        ambiguous_components: Sequence[GaussianComponent],
        frame_id: int,
    ) -> None:
        """Split only an ambiguous large support into instance-specific cells."""
        if not self.config.spatial_anchors_enabled or not ambiguous_components:
            return
        points = self._deterministic_sample(
            np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        )
        supported = np.zeros(len(points), dtype=bool)
        source_ids = np.zeros(len(points), dtype=np.uint64)
        best_distance = np.full(len(points), np.inf, dtype=np.float64)
        for component in sorted(
            ambiguous_components, key=lambda item: item.component_id
        ):
            covariance = component.covariance_xyz.astype(np.float64, copy=True)
            covariance.flat[::4] += self.config.covariance_regularizer
            try:
                inverse = np.linalg.inv(covariance)
            except np.linalg.LinAlgError:
                continue
            differences = points - component.mean_xyz
            distances_squared = np.einsum(
                "ni,ij,nj->n", differences, inverse, differences, optimize=True
            )
            inside = distances_squared <= self._support_mahalanobis_squared(component)
            better = inside & (distances_squared < best_distance)
            source_ids[better] = int(component.component_id)
            best_distance[better] = distances_squared[better]
            supported |= inside
        points = points[supported]
        source_ids = source_ids[supported]
        if len(points) < self.config.spatial_anchor_min_points:
            return

        cells = np.floor(points / self.config.spatial_anchor_voxel_m).astype(np.int64)
        order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
        points, cells, source_ids = points[order], cells[order], source_ids[order]
        changes = np.ones(len(points), dtype=bool)
        changes[1:] = np.any(cells[1:] != cells[:-1], axis=1)
        starts = np.flatnonzero(changes)
        ends = np.r_[starts[1:], len(points)]
        groups = []
        maximum_variance = (0.75 * self.config.spatial_anchor_voxel_m) ** 2
        for start, end in zip(starts, ends):
            count = int(end - start)
            if count < self.config.spatial_anchor_min_points:
                continue
            group = points[start:end]
            mean = np.mean(group, axis=0)
            variance = np.var(group, axis=0)
            variance = np.clip(
                variance + self.config.spatial_anchor_variance_floor,
                self.config.spatial_anchor_variance_floor,
                maximum_variance,
            )
            unique_sources, source_counts = np.unique(
                source_ids[start:end], return_counts=True
            )
            source_id = int(
                unique_sources[np.lexsort((unique_sources, -source_counts))[0]]
            )
            groups.append((count, tuple(int(value) for value in cells[start]), mean,
                           variance, source_id))
        groups.sort(key=lambda item: (-item[0], item[1]))
        groups = groups[: self.config.spatial_anchor_max_per_frame]
        canonical = self._resolve_instance(int(instance_id))
        changed = False
        for count, cell, mean, variance, source_id in groups:
            key = (canonical,) + cell
            anchor = self._spatial_anchors.get(key)
            if anchor is None:
                if len(self._spatial_anchors) >= self.config.spatial_anchor_max_total:
                    continue
                anchor = InstanceSpatialAnchor(
                    anchor_id=self._next_spatial_anchor_id,
                    instance_id=canonical,
                    mean_xyz=np.asarray(mean, dtype=np.float64),
                    variance_xyz=np.asarray(variance, dtype=np.float64),
                    evidence_weight=float(count),
                    observations=1,
                    last_observed_frame=int(frame_id),
                    source_component_id=int(source_id),
                )
                self._next_spatial_anchor_id += 1
                self._spatial_anchors[key] = anchor
            else:
                old_weight = max(float(anchor.evidence_weight), 1.0e-9)
                new_weight = old_weight + float(count)
                delta = np.asarray(mean, dtype=np.float64) - anchor.mean_xyz
                updated_mean = anchor.mean_xyz + delta * (float(count) / new_weight)
                updated_variance = (
                    old_weight * anchor.variance_xyz
                    + float(count) * np.asarray(variance, dtype=np.float64)
                    + delta * delta * old_weight * float(count) / new_weight
                ) / new_weight
                anchor.mean_xyz = updated_mean
                anchor.variance_xyz = np.clip(
                    updated_variance,
                    self.config.spatial_anchor_variance_floor,
                    maximum_variance,
                )
                anchor.evidence_weight = new_weight
                anchor.observations += 1
                anchor.last_observed_frame = int(frame_id)
                if anchor.source_component_id == 0:
                    anchor.source_component_id = int(source_id)
            self._spatial_anchor_updates += 1
            changed = True
        if changed:
            self._invalidate_spatial_anchor_index()

    def _prepare_conflict_detail_components(
        self,
        instance_id: int,
        points_world: np.ndarray,
        ambiguous_components: Sequence[GaussianComponent],
    ) -> List[Tuple[
        int, np.ndarray, np.ndarray, int, float, Tuple[int, int]
    ]]:
        """Fit a few adaptive native children inside contested large support."""
        if (
            not self.config.conflict_detail_enabled
            or not ambiguous_components
            or self._conflict_detail_components_added
            >= self.config.conflict_detail_max_total_components
        ):
            return []
        points = self._deterministic_sample(
            np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        )
        records = []
        minimum = self.config.conflict_detail_min_points
        unique_components = {
            item.component_id: item for item in ambiguous_components
        }
        canonical_instance = self._resolve_instance(int(instance_id))
        if (
            self._instance_association_observations.get(canonical_instance, 0)
            < self.config.conflict_detail_min_instance_observations
        ):
            return []
        for component in sorted(
            unique_components.values(), key=lambda item: item.component_id
        ):
            pair = (int(component.component_id), canonical_instance)
            if pair in self._conflict_detail_refined_pairs:
                continue
            confirmations = self._conflict_detail_pair_observations.get(pair, 0) + 1
            self._conflict_detail_pair_observations[pair] = confirmations
            if confirmations < self.config.conflict_detail_min_confirmations:
                continue
            covariance = component.covariance_xyz.astype(np.float64, copy=True)
            covariance.flat[::4] += self.config.covariance_regularizer
            try:
                inverse = np.linalg.inv(covariance)
            except np.linalg.LinAlgError:
                continue
            differences = points - component.mean_xyz
            distance2 = np.einsum(
                "ni,ij,nj->n", differences, inverse, differences, optimize=True
            )
            supported = np.flatnonzero(
                distance2 <= self._support_mahalanobis_squared(component)
            )
            if len(supported) < minimum:
                continue
            groups = [supported]
            while len(groups) < self.config.conflict_detail_max_children_per_parent:
                splittable = []
                for group_index, indices in enumerate(groups):
                    if len(indices) < 2 * minimum:
                        continue
                    group_covariance = np.cov(
                        points[indices], rowvar=False, bias=False
                    )
                    largest = float(max(np.linalg.eigvalsh(group_covariance)[-1], 0.0))
                    if np.sqrt(largest) > self.config.conflict_detail_max_sigma_m:
                        splittable.append((largest * len(indices), group_index))
                if not splittable:
                    break
                _, group_index = max(
                    splittable, key=lambda item: (item[0], -item[1])
                )
                indices = groups.pop(group_index)
                group = points[indices]
                group_covariance = np.cov(group, rowvar=False, bias=False)
                eigenvalues, eigenvectors = np.linalg.eigh(group_covariance)
                axis = eigenvectors[:, int(np.argmax(eigenvalues))]
                dominant_axis = int(np.argmax(np.abs(axis)))
                if axis[dominant_axis] < 0.0:
                    axis = -axis
                projection = group @ axis
                order = np.lexsort((indices, projection))
                middle = len(indices) // 2
                left, right = indices[order[:middle]], indices[order[middle:]]
                if len(left) < minimum or len(right) < minimum:
                    groups.insert(group_index, indices)
                    break
                groups.insert(group_index, right)
                groups.insert(group_index, left)
            for indices in groups:
                group = points[indices]
                mean = np.mean(group, axis=0)
                centered = group - mean
                child_covariance = centered.T @ centered / max(len(group) - 1, 1)
                eigenvalues, eigenvectors = np.linalg.eigh(child_covariance)
                eigenvalues = np.clip(
                    eigenvalues,
                    self.config.conflict_detail_covariance_floor,
                    self.config.conflict_detail_max_sigma_m ** 2,
                )
                child_covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
                records.append(
                    (
                        canonical_instance, mean, child_covariance, int(len(group)),
                        float(np.log1p(len(group))), pair,
                    )
                )
        return records

    def _insert_conflict_detail_components(self, records) -> None:
        if not records:
            return
        remaining = max(
            0,
            self.config.conflict_detail_max_total_components
            - self._conflict_detail_components_added,
        )
        limit = min(
            remaining, self.config.conflict_detail_max_components_per_frame
        )
        records = sorted(
            records,
            key=lambda item: (-item[3], item[0], *np.asarray(item[1]).tolist()),
        )[:limit]
        if not records:
            return
        insertion = getattr(self._map, "add_instance_detail_components", None)
        if insertion is None:
            raise RuntimeError(
                "conflict-detail refinement requires native instance-detail support"
            )
        insertion(
            np.ascontiguousarray([item[1] for item in records], dtype=np.float32),
            np.ascontiguousarray([item[2] for item in records], dtype=np.float32),
            np.ascontiguousarray([item[3] for item in records], dtype=np.int32),
            np.ascontiguousarray([item[0] for item in records], dtype=np.uint64),
            np.ascontiguousarray([item[4] for item in records], dtype=np.float32),
            np.ones(len(records), dtype=np.uint64),
            self.config.top_k,
        )
        for record in records:
            pair = record[5]
            self._conflict_detail_refined_pairs.add(pair)
            self._conflict_detail_pair_observations.pop(pair, None)
        self._conflict_detail_components_added += len(records)
        self._conflict_detail_frames += 1
        self._consume_lineage_events()

    def _label_with_spatial_anchors(
        self, points_world: np.ndarray, initial_labels: np.ndarray
    ) -> np.ndarray:
        """Locally override a body's top-1 label where split anchors exist."""
        labels = np.asarray(initial_labels, dtype=np.uint32).copy()
        if not self.config.spatial_anchors_enabled or not self._spatial_anchors:
            return labels
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if len(points) != len(labels):
            raise ValueError("anchor labeling points and labels differ in length")
        from scipy.spatial import cKDTree

        point_tree = cKDTree(points)
        best_score = np.zeros(len(points), dtype=np.float32)
        best_label = np.zeros(len(points), dtype=np.uint32)
        _, records = self._ensure_spatial_anchor_index()
        for anchor in records:
            if anchor.observations < self.config.spatial_anchor_min_decode_observations:
                continue
            radius = self.config.spatial_anchor_support_sigma * np.sqrt(
                float(np.max(anchor.variance_xyz))
            )
            point_ids = point_tree.query_ball_point(anchor.mean_xyz, radius)
            if not point_ids:
                continue
            point_ids = np.asarray(point_ids, dtype=np.int64)
            differences = points[point_ids] - anchor.mean_xyz
            distances_squared = np.sum(
                differences * differences / anchor.variance_xyz.reshape(1, 3), axis=1
            )
            supported = distances_squared <= (
                self.config.spatial_anchor_support_sigma ** 2
            )
            point_ids = point_ids[supported]
            if len(point_ids) == 0:
                continue
            confidence = min(
                1.0, float(np.log1p(max(1, anchor.observations)) / np.log(4.0))
            )
            score = (
                np.exp(-0.5 * distances_squared[supported]) * confidence
            ).astype(np.float32)
            update = score > best_score[point_ids]
            best_score[point_ids[update]] = score[update]
            best_label[point_ids[update]] = self._resolve_instance(anchor.instance_id)
        update = best_label != 0
        self._spatial_anchor_overrides += int(
            np.count_nonzero(update & (labels != best_label))
        )
        labels[update] = best_label[update]
        return labels

    @staticmethod
    def _entity_association_context(entity_input):
        entity_id = int(entity_input[0])
        points = np.asarray(entity_input[1], dtype=np.float32).reshape(-1, 3)
        context = entity_input[2] if len(entity_input) > 2 else None
        upstream = getattr(context, "upstream_segment", None)
        if upstream is None:
            upstream = context
        source_cropformer_id = int(
            getattr(upstream, "source_cropformer_id", 0) or 0
        )
        structural_region_ids = tuple(
            sorted(
                {
                    int(value)
                    for value in getattr(upstream, "structural_region_ids", ())
                    if int(value) != 0
                }
            )
        )
        return {
            "entity_id": entity_id,
            "points": points,
            "mask": (
                np.asarray(context.mask, dtype=bool)
                if context is not None and getattr(context, "mask", None) is not None
                else None
            ),
            "source_cropformer_id": source_cropformer_id,
            "structural_region_ids": structural_region_ids,
            "has_boundary_context": bool(
                context is not None
                and (
                    hasattr(upstream, "source_cropformer_id")
                    or hasattr(upstream, "structural_region_ids")
                )
            ),
            "bounds_min": np.min(points, axis=0),
            "bounds_max": np.max(points, axis=0),
        }

    @staticmethod
    def _aabb_gap(first, second) -> float:
        separation = np.maximum(
            np.maximum(
                first["bounds_min"] - second["bounds_max"],
                second["bounds_min"] - first["bounds_max"],
            ),
            0.0,
        )
        return float(np.linalg.norm(separation))

    def _same_frame_reuse_is_compatible(self, candidate, owner) -> bool:
        """Keep CropFormer cannot-links while allowing true mask fragments.

        Distinct category-agnostic CropFormer IDs are positive boundary evidence,
        but not absolute object identities: CropFormer may split one object.  A
        same-frame reuse is therefore allowed either for pieces from one source
        mask or when the independent GMMap structure agrees that the two lifted
        supports belong to a shared, spatially adjacent surface region.  Legacy
        callers without fusion metadata retain the old strong-reuse behaviour.
        """
        if not self.config.boundary_conditioned_reuse:
            return True
        first_source = candidate["source_cropformer_id"]
        second_source = owner["source_cropformer_id"]
        if first_source > 0 and first_source == second_source:
            return True
        if not candidate["has_boundary_context"] or not owner["has_boundary_context"]:
            return True
        shared_regions = set(candidate["structural_region_ids"]).intersection(
            owner["structural_region_ids"]
        )
        gap_is_local = self._aabb_gap(candidate, owner) <= (
            self.config.reuse_max_aabb_gap_m
        )
        if shared_regions:
            return gap_is_local
        if candidate["structural_region_ids"] and owner["structural_region_ids"]:
            return False
        return gap_is_local

    def _contested_parent_reuse_is_compatible(
        self, candidate, owner, candidate_components, owner_components
    ) -> bool:
        """Treat distinct 2-D regions on one contested large body as cannot-link."""
        if not self.config.contested_parent_cannot_link:
            return True
        first_source = candidate["source_cropformer_id"]
        second_source = owner["source_cropformer_id"]
        if first_source <= 0 or second_source <= 0 or first_source == second_source:
            return True
        return not bool(set(candidate_components).intersection(owner_components))

    def _record_cannot_link(self, first: int, second: int) -> None:
        first = self._resolve_instance(int(first))
        second = self._resolve_instance(int(second))
        if first == second:
            return
        pair = tuple(sorted((first, second)))
        self._instance_cannot_links[pair] = (
            self._instance_cannot_links.get(pair, 0) + 1
        )
        self._cannot_link_events += 1

    def _cannot_link_count(self, first: int, second: int) -> int:
        first = self._resolve_instance(int(first))
        second = self._resolve_instance(int(second))
        if first == second:
            return 0
        total = 0
        for pair, count in self._instance_cannot_links.items():
            canonical = tuple(sorted(self._resolve_instance(item) for item in pair))
            if canonical == (first, second) or canonical == (second, first):
                total += int(count)
        return total

    def _observe_responsibility_field(
        self, instance_id: int, points_world: np.ndarray,
        components: Sequence[GaussianComponent], depth_consistency: float,
    ) -> List[Tuple[int, np.ndarray, np.ndarray, int, float, int]]:
        """Update contested occupied parents from a committed, semantic-free track."""
        if not self.config.responsibility_field_enabled:
            return []
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        points = points[np.all(np.isfinite(points), axis=1)]
        if len(points) == 0:
            return []
        split_records = []
        for component in sorted(components, key=lambda item: item.component_id):
            if component.is_free:
                raise AssertionError("free component reached instance responsibility")
            covariance = np.asarray(component.covariance_xyz, np.float64).copy()
            covariance.flat[::4] += self.config.covariance_regularizer
            try:
                inverse = np.linalg.inv(covariance)
            except np.linalg.LinAlgError:
                continue
            differences = points - np.asarray(component.mean_xyz, np.float64)
            distances = np.einsum(
                "ni,ij,nj->n", differences, inverse, differences, optimize=True
            )
            local = points[distances <= self._support_mahalanobis_squared(component)]
            if len(local) < self.config.responsibility_minimum_points:
                continue
            local = self._deterministic_sample(local)
            existing_field = self._responsibility_field.components.get(
                int(component.component_id)
            )
            if existing_field is not None and int(existing_field.state) in (2, 3):
                predicted, confidence = self._responsibility_field.decode(
                    component.component_id, local,
                    (
                        self._raw_component_evidence(component)
                        if self._external_evidence_label_mode
                        else self._component_evidence(component)
                    ),
                )
                predicted = self._resolve_evidence_labels(predicted)
                reliable = confidence >= self.config.responsibility_minimum_depth_consistency
                contradiction_ratio = float(np.mean(
                    reliable & (predicted != self._resolve_evidence_id(instance_id))
                )) if len(predicted) else 0.0
                if contradiction_ratio >= 0.70:
                    self._responsibility_field.contradict(component.component_id)
                    continue
            state = self._responsibility_field.observe(
                component_id=component.component_id,
                mean_xyz=component.mean_xyz,
                covariance_xyz=component.covariance_xyz,
                instance_id=(
                    int(instance_id)
                    if self._external_evidence_label_mode
                    else self._resolve_instance(instance_id)
                ),
                points_xyz=local,
                view_key=self._current_partition_view_key,
                depth_consistency=float(depth_consistency),
                weight=float(len(local)),
                is_free=component.is_free,
            )
            if (
                self.config.responsibility_execute_splits
                and int(component.component_id) not in self._responsibility_split_parents
                and int(state) == 3
            ):
                for record in self._responsibility_field.split_modes(
                    component.component_id,
                    self.config.responsibility_split_covariance_floor,
                    self.config.responsibility_split_max_sigma_m,
                ):
                    split_records.append((*record, int(component.component_id)))
        return split_records

    def _insert_responsibility_splits(self, records) -> None:
        if not records:
            return
        remaining = max(
            0, self.config.responsibility_split_max_total
            - self._responsibility_splits_inserted,
        )
        records = sorted(
            records,
            key=lambda item: (-item[3], item[0], item[5], *item[1].tolist()),
        )[:min(remaining, self.config.responsibility_split_max_per_frame)]
        if not records:
            return
        insertion = getattr(self._map, "add_instance_detail_components", None)
        if insertion is None:
            raise RuntimeError("responsibility split requires native detail support")
        insertion(
            np.ascontiguousarray([item[1] for item in records], np.float32),
            np.ascontiguousarray([item[2] for item in records], np.float32),
            np.ascontiguousarray([item[3] for item in records], np.int32),
            np.ascontiguousarray([item[0] for item in records], np.uint64),
            np.ascontiguousarray([item[4] for item in records], np.float32),
            np.ones(len(records), np.uint64), self.config.top_k,
        )
        self._responsibility_split_parents.update(item[5] for item in records)
        self._responsibility_splits_inserted += len(records)
        self._responsibility_split_frames += 1
        self._consume_lineage_events()

    def _associate_entities(self, entity_points) -> Tuple[AssociationResult, ...]:
        """Jointly associate one frame and write only unambiguous evidence.

        The current masks compete for every occupied component before any
        evidence mutation.  A component that supports two masks without the
        configured dominance ratio is deliberately left unlabeled; boundary
        detail components can still carry the small-object observation.  The
        remaining entity/object scores are globally one-to-one, preventing two
        disjoint current masks from collapsing into one historical object.
        """
        entity_points = tuple(entity_points)
        if not entity_points:
            return ()
        contexts = [self._entity_association_context(item) for item in entity_points]
        prepared = [
            self._prepare_entity_candidates(context["points"])
            for context in contexts
        ]
        original_prepared = [list(weighted) for weighted in prepared]
        ambiguous_components: List[List[GaussianComponent]] = [
            [] for _ in prepared
        ]
        contested_component_ids = [set() for _ in prepared]

        if self.config.component_competition:
            by_component: Dict[int, List[Tuple[int, float]]] = {}
            component_lookup: Dict[int, GaussianComponent] = {}
            for entity_index, weighted in enumerate(prepared):
                for component, weight in weighted:
                    component_lookup[component.component_id] = component
                    by_component.setdefault(component.component_id, []).append(
                        (entity_index, weight)
                    )
            keep = [set() for _ in prepared]
            for component_id, entries in by_component.items():
                entries.sort(
                    key=lambda item: (-item[1], contexts[item[0]]["entity_id"])
                )
                if len(entries) == 1:
                    keep[entries[0][0]].add(component_id)
                    continue
                component = component_lookup[component_id]
                if self._is_spatial_anchor_parent(component):
                    for entity_index, _ in entries:
                        contested_component_ids[entity_index].add(component_id)
                dominant = entries[0][1] >= (
                    self.config.component_ambiguity_ratio * entries[1][1]
                )
                if dominant:
                    keep[entries[0][0]].add(component_id)
                    self._ambiguous_component_rejections += len(entries) - 1
                    if (
                        (self.config.spatial_anchors_enabled
                         or self.config.conflict_detail_enabled
                         or self.config.reversible_partitions_enabled
                         or self.config.responsibility_field_enabled)
                        and self._is_spatial_anchor_parent(component)
                    ):
                        responsibility_indices = (
                            entries if self.config.responsibility_field_enabled
                            else entries[1:]
                        )
                        for entity_index, _ in responsibility_indices:
                            ambiguous_components[entity_index].append(component)
                        if self.config.spatial_anchors_enabled:
                            self._spatial_anchor_ambiguous_components += 1
                        if self.config.conflict_detail_enabled:
                            self._conflict_detail_ambiguous_components += 1
                else:
                    self._ambiguous_component_rejections += len(entries)
                    if (
                        (self.config.spatial_anchors_enabled
                         or self.config.conflict_detail_enabled
                         or self.config.reversible_partitions_enabled
                         or self.config.responsibility_field_enabled)
                        and self._is_spatial_anchor_parent(component)
                    ):
                        for entity_index, _ in entries:
                            ambiguous_components[entity_index].append(component)
                        if self.config.spatial_anchors_enabled:
                            self._spatial_anchor_ambiguous_components += 1
                        if self.config.conflict_detail_enabled:
                            self._conflict_detail_ambiguous_components += 1
            prepared = [
                [item for item in weighted if item[0].component_id in keep[index]]
                for index, weighted in enumerate(prepared)
            ]

        score_maps = []
        for context, weighted in zip(contexts, prepared):
            component_scores, component_total = self._score_weighted_components(
                weighted
            )
            anchor_scores, anchor_total = self._score_spatial_anchors(
                context["points"]
            )
            anchor_total *= self.config.spatial_anchor_association_weight
            # Reversible child likelihoods are decode-only.  Feeding them back
            # into identity association caused self-reinforcing wrong tracks.
            combined_total = component_total + anchor_total
            if combined_total <= 0.0:
                score_maps.append({})
                continue
            combined: Dict[int, float] = {}
            for instance_id, score in component_scores.items():
                combined[instance_id] = combined.get(instance_id, 0.0) + (
                    score * component_total / combined_total
                )
            for instance_id, score in anchor_scores.items():
                combined[instance_id] = combined.get(instance_id, 0.0) + (
                    score * anchor_total / combined_total
                )
            score_maps.append(combined)
        if self._track_first is None:
            self._observe_merge_candidates(score_maps)
        score_maps = [self._collapse_instance_scores(scores) for scores in score_maps]
        existing_ids = sorted(
            {instance_id for scores in score_maps for instance_id in scores}
        )
        selected = [0] * len(prepared)
        if self._track_first is None and existing_ids and self.config.global_one_to_one:
            from scipy.optimize import linear_sum_assignment

            score_matrix = np.asarray(
                [
                    [scores.get(instance_id, 0.0) for instance_id in existing_ids]
                    for scores in score_maps
                ],
                dtype=np.float64,
            )
            rows, columns = linear_sum_assignment(-score_matrix)
            for row, column in zip(rows, columns):
                if score_matrix[row, column] >= self.config.lock_threshold:
                    selected[row] = existing_ids[column]
            rejected_reuses: Dict[int, int] = {}
            if self.config.strong_many_to_one_threshold > 0.0:
                for index, scores in enumerate(score_maps):
                    if selected[index] or not scores:
                        continue
                    instance_id, score = min(
                        scores.items(), key=lambda item: (-item[1], item[0])
                    )
                    if score >= self.config.strong_many_to_one_threshold:
                        owners = [
                            other_index
                            for other_index, selected_id in enumerate(selected)
                            if selected_id == instance_id
                        ]
                        compatible = all(
                            self._same_frame_reuse_is_compatible(
                                contexts[index], contexts[owner_index]
                            )
                            for owner_index in owners
                        )
                        if compatible and self.config.contested_parent_cannot_link:
                            for owner_index in owners:
                                if not self._contested_parent_reuse_is_compatible(
                                    contexts[index],
                                    contexts[owner_index],
                                    contested_component_ids[index],
                                    contested_component_ids[owner_index],
                                ):
                                    compatible = False
                                    self._contested_parent_reuse_rejections += 1
                                    break
                        audit_record = {
                            "frame_id": int(self._geometry_frame_id)
                            if self._geometry_frame_id is not None
                            else -1,
                            "entity_id": int(contexts[index]["entity_id"]),
                            "source_cropformer_id": int(
                                contexts[index]["source_cropformer_id"]
                            ),
                            "structural_region_ids": list(
                                contexts[index]["structural_region_ids"]
                            ),
                            "target_instance_id": int(instance_id),
                            "score": float(score),
                            "compatible": bool(compatible),
                            "owners": [
                                {
                                    "entity_id": int(contexts[owner]["entity_id"]),
                                    "source_cropformer_id": int(
                                        contexts[owner]["source_cropformer_id"]
                                    ),
                                    "structural_region_ids": list(
                                        contexts[owner]["structural_region_ids"]
                                    ),
                                    "aabb_gap_m": self._aabb_gap(
                                        contexts[index], contexts[owner]
                                    ),
                                }
                                for owner in owners
                            ],
                        }
                        self._boundary_reuse_audit.append(audit_record)
                        if compatible:
                            selected[index] = instance_id
                            self._strong_many_to_one_reuses += 1
                        else:
                            rejected_reuses[index] = instance_id
                            self._boundary_reuse_rejections += 1
        else:
            rejected_reuses = {}
        if self._track_first is None and existing_ids and not self.config.global_one_to_one:
            for index, scores in enumerate(score_maps):
                if not scores:
                    continue
                instance_id, score = min(
                    scores.items(), key=lambda item: (-item[1], item[0])
                )
                if score >= self.config.lock_threshold:
                    selected[index] = instance_id

        trace_entity_supports = tuple(
            tuple(
                (int(component.component_id), float(weight))
                for component, weight in weighted
            )
            for weighted in original_prepared
        )
        trace_conditioned_supports = None
        if self.config.gaussian_instance_trace:
            trace_conditioned_supports = (
                self._gaussian_instance_trace.condition_frame(
                    trace_entity_supports
                )
            )

        if self._track_first is not None:
            from gmmapro.tracking import ProjectionContext, TrackObservation
            prediction = np.asarray(self._association_native_raycast)
            frame_id = (
                int(self._geometry_frame_id)
                if self._geometry_frame_id is not None else -1
            )
            track_observations = []
            for index, (context, scores) in enumerate(zip(contexts, score_maps)):
                mask = context["mask"]
                reprojection_scores = []
                if (
                    not self.config.track_first_observation_history
                    and mask is not None and prediction.shape == mask.shape
                ):
                    area = int(np.count_nonzero(mask))
                    for instance_id in sorted(int(value) for value in np.unique(prediction[mask]) if int(value)):
                        predicted = prediction == instance_id
                        intersection = int(np.count_nonzero(mask & predicted))
                        union = area + int(np.count_nonzero(predicted)) - intersection
                        if union > 0:
                            reprojection_scores.append((instance_id, intersection / union))
                if trace_conditioned_supports is not None:
                    identity_components = trace_conditioned_supports[index]
                    if self.config.track_first_robust_history:
                        allowed = {
                            int(component.component_id)
                            for component, _ in prepared[index]
                        }
                        identity_components = tuple(
                            (component_id, weight)
                            for component_id, weight in identity_components
                            if component_id in allowed
                        )
                    identity_component_values = identity_components
                else:
                    identity_components = (
                        prepared[index]
                        if self.config.track_first_robust_history
                        else original_prepared[index]
                    )
                    identity_component_values = tuple(
                        (int(component.component_id), float(weight))
                        for component, weight in identity_components
                    )
                histogram_total = sum(
                    weight for _, weight in identity_component_values
                )
                component_histogram = tuple(
                    (int(component_id), float(weight / histogram_total))
                    for component_id, weight in identity_component_values
                    if histogram_total > 0.0
                )
                track_observations.append(TrackObservation(
                    frame_id=frame_id,
                    entity_id=int(context["entity_id"]),
                    native_scores=tuple(sorted(scores.items())),
                    component_histogram=component_histogram,
                    reprojection_scores=tuple(reprojection_scores),
                    bounds_min_xyz=tuple(float(value) for value in context["bounds_min"]),
                    bounds_max_xyz=tuple(float(value) for value in context["bounds_max"]),
                    depth_consistency=1.0,
                    visible_fraction=1.0,
                    mask=(
                        np.asarray(mask, dtype=bool).copy()
                        if mask is not None else None
                    ),
                    surface_points_world=np.asarray(
                        context["points"], dtype=np.float32
                    ),
                    source_group_id=int(context["source_cropformer_id"]),
                    structural_region_ids=tuple(context["structural_region_ids"]),
                ))
            if self.config.track_first_group_source_observations:
                # Structural refinement may split one category-agnostic
                # CropFormer region into several entities.  Build one identity
                # observation from their union before assignment, then retain
                # the original entities for evidence writing and evaluation.
                by_source: Dict[int, List[int]] = {}
                for index, observation in enumerate(track_observations):
                    if observation.source_group_id > 0:
                        by_source.setdefault(observation.source_group_id, []).append(index)
                for indices in by_source.values():
                    if len(indices) < 2:
                        continue
                    members = [track_observations[index] for index in indices]
                    masks = [item.mask for item in members if item.mask is not None]
                    union_mask = (
                        np.logical_or.reduce(masks) if masks else None
                    )
                    union_points = np.concatenate([
                        np.asarray(item.surface_points_world, np.float32).reshape(-1, 3)
                        for item in members
                        if item.surface_points_world is not None
                    ], axis=0)
                    histogram: Dict[int, float] = {}
                    for item in members:
                        for component_id, weight in item.component_histogram:
                            histogram[int(component_id)] = (
                                histogram.get(int(component_id), 0.0) + float(weight)
                            )
                    total = sum(histogram.values())
                    normalized = tuple(
                        (component_id, weight / total)
                        for component_id, weight in sorted(histogram.items())
                        if total > 0.0
                    )
                    lower = tuple(np.min([
                        item.bounds_min_xyz for item in members
                    ], axis=0))
                    upper = tuple(np.max([
                        item.bounds_max_xyz for item in members
                    ], axis=0))
                    regions = tuple(sorted({
                        region
                        for item in members
                        for region in item.structural_region_ids
                    }))
                    for index in indices:
                        track_observations[index] = replace(
                            track_observations[index],
                            component_histogram=normalized,
                            bounds_min_xyz=lower,
                            bounds_max_xyz=upper,
                            mask=union_mask,
                            surface_points_world=union_points,
                            structural_region_ids=regions,
                        )
            observations = tuple(track_observations)
            # Distinct current category-agnostic entities are hard cannot-link
            # nodes. Historical instance-ID cannot-links are a different type.
            cannot_link = tuple(
                (left.entity_id, right.entity_id)
                for offset, left in enumerate(observations)
                for right in observations[offset + 1:]
                if (
                    not self.config.track_first_robust_history
                    or left.source_group_id <= 0
                    or right.source_group_id <= 0
                    or left.source_group_id != right.source_group_id
                )
            )
            selected = list(self._track_first.choose(
                frame_id, observations, cannot_link,
                ProjectionContext(
                    frame_id=frame_id,
                    depth_m=np.asarray(self._track_projection_frame.depth_m, np.float32),
                    world_from_camera=np.asarray(
                        self._track_projection_frame.world_from_camera, np.float32
                    ),
                    intrinsics=np.asarray(
                        self._track_projection_frame.intrinsics, np.float32
                    ),
                ) if (
                    self.config.track_first_observation_history
                    and self._track_projection_frame is not None
                ) else None,
            ))
            retired_aliases = self._track_first.consume_retired_aliases()
            for retired_id, canonical_id in retired_aliases:
                self._merge_instances(retired_id, canonical_id)
            aliased_ids = {source for source, _ in retired_aliases}
            for retired_id in self._track_first.consume_retired_ids():
                if retired_id in aliased_ids:
                    continue
                if self.config.gaussian_instance_trace:
                    self._gaussian_instance_trace.withdraw_instance(retired_id)
                pending = self._pending_track_evidence.pop(retired_id, [])
                self._track_evidence_discarded += len(pending)
                self._instances.pop(retired_id, None)
                self._instance_association_observations.pop(retired_id, None)
                self._pruned_orphan_instances += 1

        if self._track_first is None:
            self._observe_merge_conflicts(selected)
            self._apply_consensus_merges()
        selected = [self._resolve_instance(instance_id) for instance_id in selected]

        results = []
        pending_conflict_details = []
        pending_responsibility_splits = []
        partition_observations: Dict[int, set] = {}
        for index, weighted in enumerate(prepared):
            best_score = (
                self._track_first.last_scores[index]
                if self._track_first is not None
                else max(score_maps[index].values(), default=0.0)
            )
            is_new = selected[index] == 0
            if is_new:
                selected[index] = self._allocate_instance()
                if self._track_first is not None:
                    self._track_first.register_birth(
                        selected[index], observations[index]
                    )
            selected[index] = self._resolve_instance(selected[index])
            self._instance_association_observations[selected[index]] = (
                self._instance_association_observations.get(selected[index], 0) + 1
            )
            rejected_target = rejected_reuses.get(index)
            if rejected_target is not None:
                self._record_cannot_link(selected[index], rejected_target)
                conflict_safe = []
                for component, component_weight in weighted:
                    evidence = self._component_evidence(component)
                    evidence_total = sum(evidence.values())
                    target_ratio = (
                        evidence.get(self._resolve_instance(rejected_target), 0.0)
                        / evidence_total
                        if evidence_total > 0.0
                        else 0.0
                    )
                    if target_ratio <= self.config.conflict_anchor_max_target_ratio:
                        conflict_safe.append((component, component_weight))
                    else:
                        self._conflict_component_write_rejections += 1
                weighted = conflict_safe
                self._conflict_anchor_components += len(weighted)
            self._instances.setdefault(
                selected[index], InstanceState(selected[index])
            )
            track_committed = self._track_first is None or self._track_first.is_committed(selected[index])
            if track_committed:
                self._observe_existing_partition_support(
                    selected[index],
                    contexts[index]["points"],
                    original_prepared[index],
                    partition_observations,
                )
            if ambiguous_components[index] and track_committed:
                pending_responsibility_splits.extend(self._observe_responsibility_field(
                    selected[index], contexts[index]["points"],
                    ambiguous_components[index],
                    depth_consistency=(
                        self._track_first.last_depth_consistency[index]
                        if self._track_first is not None else 1.0
                    ),
                ))
                self._observe_evidence_partition(
                    selected[index],
                    contexts[index]["points"],
                    ambiguous_components[index],
                    int(self._geometry_frame_id)
                    if self._geometry_frame_id is not None
                    else -1,
                    partition_observations,
                )
                self._upsert_spatial_anchors(
                    selected[index],
                    contexts[index]["points"],
                    ambiguous_components[index],
                    int(self._geometry_frame_id)
                    if self._geometry_frame_id is not None
                    else -1,
                )
                pending_conflict_details.extend(
                    self._prepare_conflict_detail_components(
                        selected[index],
                        contexts[index]["points"],
                        ambiguous_components[index],
                    )
                )
            evidence_records = [
                (int(component.component_id), float(component_weight), 1)
                for component, component_weight in weighted
            ]
            if self._track_first is None:
                self._write_component_evidence(selected[index], evidence_records)
            elif self._track_first.is_committed(selected[index]):
                pending = self._pending_track_evidence.pop(selected[index], [])
                self._write_component_evidence(
                    selected[index], pending + evidence_records
                )
                self._track_evidence_commits += len(pending) + len(evidence_records)
            else:
                self._pending_track_evidence.setdefault(selected[index], []).extend(
                    evidence_records
                )
                self._track_evidence_buffered += len(evidence_records)
            results.append(
                AssociationResult(
                    instance_id=int(selected[index]),
                    score=float(best_score),
                    is_new_instance=is_new,
                    component_votes=tuple(
                        (int(component.component_id), float(weight))
                        for component, weight in weighted
                    ),
                )
            )
        if self.config.gaussian_instance_trace:
            self._gaussian_instance_trace.observe_frame(
                int(self._geometry_frame_id)
                if self._geometry_frame_id is not None else -1,
                trace_entity_supports,
                selected,
            )
        # Delay native insertion until every candidate component from the
        # pre-insertion snapshot has received its evidence.  Inserting sooner
        # could fuse/replace a component ID still referenced by a later entity.
        self._insert_conflict_detail_components(pending_conflict_details)
        self._insert_responsibility_splits(pending_responsibility_splits)
        self._finalize_partition_observations(
            int(self._geometry_frame_id)
            if self._geometry_frame_id is not None
            else -1,
            partition_observations,
        )
        if self._track_first is not None:
            for index, result in enumerate(results):
                ordered_cues = sorted(
                    self._track_first.last_candidate_cues[index],
                    key=lambda item: (-float(item[1][-1]), int(item[0])),
                )[:4]
                self._track_first_audit.append({
                    "event": "track-first-assignment",
                    "frame_id": int(self._geometry_frame_id)
                    if self._geometry_frame_id is not None else -1,
                    "entity_id": int(contexts[index]["entity_id"]),
                    "instance_id": int(result.instance_id),
                    "is_new_instance": bool(result.is_new_instance),
                    "committed": bool(
                        self._track_first.is_committed(result.instance_id)
                    ),
                    "candidates": [
                        {
                            "instance_id": int(instance_id),
                            "component": float(values[0]),
                            "history_reprojection": float(values[1]),
                            "native": float(values[2]),
                            "aabb": float(values[3]),
                            "depth_consistency": float(values[4]),
                            "visible_fraction": float(values[5]),
                            "score": float(values[6]),
                        }
                        for instance_id, values in ordered_cues
                    ],
                })
        return tuple(results)

    def _write_component_evidence(self, instance_id, records) -> None:
        records = tuple(records)
        if not records:
            return
        write_start = time.perf_counter()
        batch_writer = getattr(self._map, "add_instance_evidence_batch", None)
        if batch_writer is not None:
            batch_writer(
                np.asarray([item[0] for item in records], dtype=np.uint64),
                np.full(len(records), int(instance_id), dtype=np.uint64),
                np.asarray([item[1] for item in records], dtype=np.float64),
                np.asarray([item[2] for item in records], dtype=np.uint64),
                self.config.top_k,
            )
            self._evidence_batch_calls += 1
        else:
            # Backward compatibility for old native builds and lightweight test
            # doubles.  Production builds expose the batch API.
            for component_id, weight, observations in records:
                self._map.add_instance_evidence(
                    int(component_id), int(instance_id), float(weight),
                    int(observations), self.config.top_k,
                )
        self._evidence_records_written += len(records)
        self._object_geometry_dirty = True
        self._last_stage_timing_us["evidence_write"] = (
            self._last_stage_timing_us.get("evidence_write", 0)
            + int((time.perf_counter() - write_start) * 1.0e6)
        )

    def association_audit_events(self) -> Tuple[Dict[str, object], ...]:
        return tuple(self._boundary_reuse_audit + self._track_first_audit)

    def partition_audit_events(self) -> Tuple[Dict[str, object], ...]:
        return tuple(self._partition_audit)

    def _component_support(
        self, component: GaussianComponent, points_world: np.ndarray
    ) -> float:
        covariance = component.covariance_xyz.astype(np.float64, copy=True)
        covariance.flat[::4] += self.config.covariance_regularizer
        try:
            inverse = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            return 0.0
        differences = points_world.astype(np.float64) - component.mean_xyz
        distances_squared = np.einsum(
            "ni,ij,nj->n", differences, inverse, differences, optimize=True
        )
        close = distances_squared <= self._support_mahalanobis_squared(component)
        close_count = int(np.count_nonzero(close))
        if close_count == 0:
            return 0.0
        spatial = float(np.mean(np.exp(-0.5 * distances_squared[close])))
        sample_support = min(1.0, close_count / 8.0)
        occupancy_reliability = max(0.0, component.occupancy_mean) / (
            1.0 + max(0.0, component.occupancy_variance)
        )
        observation_reliability = np.log1p(max(0, component.measurement_count))
        return float(
            spatial
            * sample_support
            * occupancy_reliability
            * observation_reliability
        )

    def _support_mahalanobis_squared(
        self,
        component: GaussianComponent,
        boundary_sigma_scale: Optional[float] = None,
    ) -> float:
        """Shrink only large, boundary-marked Gaussians, never all Gaussians."""
        if component.boundary_strength <= 0.0:
            return self.config.max_mahalanobis_squared
        eigenvalues = np.linalg.eigvalsh(component.covariance_xyz)
        largest_sigma = float(np.sqrt(max(float(eigenvalues[-1]), 0.0)))
        if largest_sigma <= self.config.boundary_large_sigma_m:
            return self.config.max_mahalanobis_squared
        target_scale = (
            self.config.boundary_support_sigma_scale
            if boundary_sigma_scale is None
            else float(boundary_sigma_scale)
        )
        scale = 1.0 - min(1.0, component.boundary_strength) * (1.0 - target_scale)
        return self.config.max_mahalanobis_squared * scale * scale

    def _is_spatial_anchor_parent(self, component: GaussianComponent) -> bool:
        """Do not voxelize already-small adaptive Gaussians a second time."""
        eigenvalues = np.linalg.eigvalsh(component.covariance_xyz)
        largest_sigma = float(np.sqrt(max(float(eigenvalues[-1]), 0.0)))
        return largest_sigma >= self.config.boundary_large_sigma_m

    def _component_evidence(self, component: GaussianComponent) -> Dict[int, float]:
        evidence = self._raw_component_evidence(component)
        if self._external_evidence_label_mode:
            collapsed: Dict[int, float] = {}
            for evidence_label, value in evidence.items():
                instance_id = self._resolve_evidence_id(int(evidence_label))
                if instance_id <= 0:
                    continue
                collapsed[instance_id] = (
                    collapsed.get(instance_id, 0.0) + float(value)
                )
            return collapsed
        return self._collapse_instance_scores(evidence)

    def _raw_component_evidence(
        self, component: GaussianComponent
    ) -> Dict[int, float]:
        return self._graph_instance_evidence.get(
            component.component_id, component.instance_evidence
        )

    def _resolve_evidence_id(self, evidence_id: int) -> int:
        if self._external_evidence_label_mode:
            instance_id = self._external_evidence_label_to_instance.get(
                int(evidence_id), 0
            )
            return self._resolve_instance(instance_id) if instance_id > 0 else 0
        return self._resolve_instance(int(evidence_id))

    def _resolve_evidence_labels(self, labels: np.ndarray) -> np.ndarray:
        values = np.asarray(labels, dtype=np.uint32)
        if not self._external_evidence_label_mode:
            return values
        unique, inverse = np.unique(values, return_inverse=True)
        resolved = np.asarray(
            [self._resolve_evidence_id(int(value)) for value in unique],
            dtype=np.uint32,
        )
        return resolved[inverse].reshape(values.shape)

    def _decode_responsibility(
        self, component: GaussianComponent, points: np.ndarray,
        resolved_evidence: Mapping[int, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        evidence = (
            self._raw_component_evidence(component)
            if self._external_evidence_label_mode
            else resolved_evidence
        )
        labels, scores = self._responsibility_field.decode(
            component.component_id, points, evidence,
            active_only=not self.config.responsibility_decode_tentative,
        )
        return self._resolve_evidence_labels(labels), scores

    def _collapse_instance_scores(self, scores) -> Dict[int, float]:
        collapsed: Dict[int, float] = {}
        for instance_id, value in scores.items():
            canonical = self._resolve_instance(int(instance_id))
            collapsed[canonical] = collapsed.get(canonical, 0.0) + float(value)
        return collapsed

    def _observe_merge_candidates(self, score_maps) -> None:
        if self.config.merge_observations == 0:
            return
        for scores in score_maps:
            ordered = sorted(
                self._collapse_instance_scores(scores).items(),
                key=lambda item: (-item[1], item[0]),
            )
            if len(ordered) < 2:
                continue
            top_id, top_score = ordered[0]
            for other_id, other_score in ordered[1:]:
                if other_score < self.config.merge_min_score:
                    break
                if top_score + other_score < self.config.merge_min_combined_score:
                    continue
                pair = tuple(sorted((top_id, other_id)))
                count = self._merge_pair_counts.get(pair, 0) + 1
                self._merge_pair_counts[pair] = count

    def _observe_merge_conflicts(self, selected) -> None:
        """Record negative co-view evidence only for proposed merge pairs."""
        if self.config.merge_observations == 0 or not self._merge_pair_counts:
            return
        visible = sorted(
            {self._resolve_instance(int(item)) for item in selected if int(item) != 0}
        )
        for left_index, left in enumerate(visible):
            for right in visible[left_index + 1 :]:
                pair = (left, right)
                if pair in self._merge_pair_counts:
                    self._merge_pair_conflicts[pair] = (
                        self._merge_pair_conflicts.get(pair, 0) + 1
                    )

    def _apply_consensus_merges(self) -> None:
        if self.config.merge_observations == 0:
            return
        for pair, positive in sorted(self._merge_pair_counts.items()):
            left, right = (self._resolve_instance(item) for item in pair)
            if left == right or positive < self.config.merge_observations:
                continue
            canonical_pair = tuple(sorted((left, right)))
            negative = self._merge_pair_conflicts.get(pair, 0)
            consensus = positive / max(1, positive + negative)
            if consensus < self.config.merge_consensus_ratio:
                self._merge_consensus_rejections += 1
                continue
            self._merge_instances(*canonical_pair)

    def _resolve_instance(self, instance_id: int) -> int:
        parent = self._instance_parent.setdefault(instance_id, instance_id)
        while parent != self._instance_parent.setdefault(parent, parent):
            parent = self._instance_parent[parent]
        current = instance_id
        while self._instance_parent[current] != parent:
            following = self._instance_parent[current]
            self._instance_parent[current] = parent
            current = following
        return parent

    def _merge_instances(self, first: int, second: int) -> int:
        first = self._resolve_instance(first)
        second = self._resolve_instance(second)
        if first == second:
            return first
        if self._cannot_link_count(first, second) > 0:
            self._cannot_link_merge_rejections += 1
            return first
        canonical, absorbed = sorted((first, second))
        if self._track_first is not None:
            self._track_first.migrate_instance(absorbed, canonical)
            self._pending_track_evidence.setdefault(canonical, []).extend(
                self._pending_track_evidence.pop(absorbed, [])
            )
            if self._track_first.is_committed(canonical):
                pending = self._pending_track_evidence.pop(canonical, [])
                self._write_component_evidence(canonical, pending)
                self._track_evidence_commits += len(pending)
        self._instance_parent[absorbed] = canonical
        self._pending_instance_aliases.append((absorbed, canonical))
        target = self._instances.setdefault(canonical, InstanceState(canonical))
        source = self._instances.pop(absorbed, None)
        if source is not None:
            target.component_ids = sorted(
                set(target.component_ids).union(source.component_ids)
            )
            for attribute, reducer in (
                ("bounds_min_xyz", np.minimum),
                ("bounds_max_xyz", np.maximum),
            ):
                left = getattr(target, attribute)
                right = getattr(source, attribute)
                if left is None:
                    setattr(target, attribute, right)
                elif right is not None:
                    setattr(target, attribute, reducer(left, right))
            target.view_coverage = self._merge_view_coverage(
                target.view_coverage, source.view_coverage
            )
            target.semantic_weight += source.semantic_weight
        target_sum = self._semantic_sums.get(canonical)
        source_sum = self._semantic_sums.pop(absorbed, None)
        if target_sum is None:
            target_sum = source_sum
        elif source_sum is not None:
            if target_sum.shape != source_sum.shape:
                raise ValueError("cannot merge objects with different embedding dimensions")
            target_sum = target_sum + source_sum
        if target_sum is not None:
            self._semantic_sums[canonical] = target_sum
            target.semantic_embedding = (
                target_sum / max(float(np.linalg.norm(target_sum)), 1.0e-12)
            ).astype(np.float32)
        remapped_cannot_links: Dict[Tuple[int, int], int] = {}
        for pair, count in self._instance_cannot_links.items():
            remapped = tuple(
                canonical
                if int(value) == absorbed
                else self._resolve_instance(int(value))
                for value in pair
            )
            if remapped[0] == remapped[1]:
                continue
            remapped_pair = tuple(sorted(remapped))
            remapped_cannot_links[remapped_pair] = (
                remapped_cannot_links.get(remapped_pair, 0) + int(count)
            )
        self._instance_cannot_links = remapped_cannot_links
        if self.config.reversible_partitions_enabled:
            self._rebuild_partition_pair_index()
        if (
            self.config.responsibility_field_enabled
            and not self._external_evidence_label_mode
        ):
            self._responsibility_field.merge_instances(absorbed, canonical)
        # TrackFirst trace keys are object IDs and must follow an alias.  In
        # external-lineage mode they are stable raw superpoint labels; keeping
        # them separate is precisely what permits a later reversible audit.
        if (
            self.config.gaussian_instance_trace
            and not self._external_evidence_label_mode
        ):
            self._gaussian_instance_trace.merge_instances(absorbed, canonical)
        self._instance_merges += 1
        return canonical

    def drain_instance_aliases(self) -> Tuple[Tuple[int, int], ...]:
        aliases = tuple(self._pending_instance_aliases)
        self._pending_instance_aliases.clear()
        return aliases

    @staticmethod
    def _merge_view_coverage(left, right):
        if left is None:
            return right
        if right is None:
            return left
        if left.shape != right.shape:
            raise ValueError("cannot merge objects with different view coverage shapes")
        return np.maximum(left, right)

    def _refresh_graph_evidence(self) -> None:
        """Boundary-aware label propagation on the occupied-Gaussian graph.

        Only sparse instance IDs are propagated. Free components and semantic
        embeddings never enter this graph. Strong, disagreeing unary evidence
        cuts an edge; scale and normal gates prevent a large wall Gaussian from
        voting into a small object across a real boundary.
        """
        self._graph_instance_evidence = {}
        self._graph_edges = 0
        self._graph_filled_components = 0
        self._graph_relabeled_components = 0
        if (
            self.config.graph_iterations == 0
            or self._map_min is None
            or self._map_max is None
        ):
            return

        from scipy.spatial import cKDTree

        raw = self._map.query_components(
            self._map_min.astype(np.float32), self._map_max.astype(np.float32), True
        )
        components = [self._component_from_native(item) for item in raw]
        if len(components) < 2:
            return
        means = np.stack([component.mean_xyz for component in components])
        normals = []
        scales = []
        for component in components:
            eigenvalues, eigenvectors = np.linalg.eigh(component.covariance_xyz)
            eigenvalues = np.maximum(eigenvalues, self.config.covariance_regularizer)
            normals.append(eigenvectors[:, 0])
            scales.append(float(np.sqrt(eigenvalues[-1])))
        normals = np.stack(normals)
        scales = np.asarray(scales, dtype=np.float64)

        unary = []
        totals = []
        top_labels = []
        for component in components:
            raw_evidence = {
                int(key): max(0.0, float(value))
                for key, value in component.instance_evidence.items()
                if float(value) > 0.0
            }
            evidence = (
                raw_evidence
                if self._external_evidence_label_mode
                else self._collapse_instance_scores(raw_evidence)
            )
            total = sum(evidence.values())
            unary.append(
                {key: value / total for key, value in evidence.items()}
                if total > 0.0
                else {}
            )
            totals.append(total)
            top_labels.append(
                min(evidence.items(), key=lambda item: (-item[1], item[0]))[0]
                if evidence
                else 0
            )

        tree = cKDTree(means)
        neighbor_count = min(len(components), self.config.graph_k_neighbors + 1)
        distances, indices = tree.query(means, k=neighbor_count)
        if neighbor_count == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        adjacency: List[List[Tuple[int, float]]] = [
            [] for _ in range(len(components))
        ]
        seen_edges = set()
        for source in range(len(components)):
            for distance, target in zip(distances[source, 1:], indices[source, 1:]):
                target = int(target)
                edge = (min(source, target), max(source, target))
                if source == target or edge in seen_edges:
                    continue
                seen_edges.add(edge)
                local_scale = max(
                    0.01, min(float(scales[source]), float(scales[target]))
                )
                radius = self.config.graph_radius_scale * local_scale
                if not np.isfinite(distance) or distance > radius:
                    continue
                scale_ratio = max(scales[source], scales[target]) / max(
                    min(scales[source], scales[target]), 1.0e-9
                )
                if scale_ratio > self.config.graph_max_scale_ratio:
                    continue
                normal_similarity = abs(float(normals[source] @ normals[target]))
                if normal_similarity < self.config.graph_normal_cosine:
                    continue
                if (
                    top_labels[source]
                    and top_labels[target]
                    and top_labels[source] != top_labels[target]
                    and totals[source] >= self.config.graph_boundary_evidence
                    and totals[target] >= self.config.graph_boundary_evidence
                ):
                    continue
                spatial = np.exp(-0.5 * (float(distance) / radius) ** 2)
                scale_weight = 1.0 / np.sqrt(scale_ratio)
                weight = float(spatial * normal_similarity * normal_similarity * scale_weight)
                if weight <= 1.0e-6:
                    continue
                adjacency[source].append((target, weight))
                adjacency[target].append((source, weight))
                self._graph_edges += 1

        posterior = [dict(values) for values in unary]
        for _ in range(self.config.graph_iterations):
            updated = []
            for index, neighbors in enumerate(adjacency):
                scores: Dict[int, float] = {}
                unary_strength = min(4.0, float(np.log1p(totals[index])))
                for label, probability in unary[index].items():
                    scores[label] = unary_strength * probability
                neighbor_weight = sum(weight for _, weight in neighbors)
                if neighbor_weight > 0.0:
                    for neighbor, weight in neighbors:
                        for label, probability in posterior[neighbor].items():
                            scores[label] = scores.get(label, 0.0) + (
                                self.config.graph_smoothness
                                * weight
                                * probability
                                / neighbor_weight
                            )
                total_score = sum(scores.values())
                updated.append(
                    {label: score / total_score for label, score in scores.items()}
                    if total_score > 0.0
                    else {}
                )
            posterior = updated

        for component, native_label, distribution in zip(
            components, top_labels, posterior
        ):
            if not distribution:
                continue
            ordered = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))
            sparse = dict(ordered[: self.config.top_k])
            self._graph_instance_evidence[component.component_id] = sparse
            optimized_label = ordered[0][0]
            self._graph_filled_components += int(native_label == 0)
            self._graph_relabeled_components += int(
                native_label != 0 and optimized_label != native_label
            )

    def raycast_instances(
        self, frame: FrameInput, stabilize_tracks: bool = True,
        include_decode: bool = True,
    ) -> np.ndarray:
        self._validate_frame(frame)
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0.0)
        result = np.zeros(depth.shape, dtype=np.uint32)
        if not np.any(valid):
            if stabilize_tracks:
                self._finalize_replay_packet(frame, result)
            return result

        points_world = self._depth_to_world(frame)
        visible_points = points_world[valid]
        if include_decode and self._lineage_gmm.enabled:
            result[valid] = self._lineage_gmm.decode(visible_points)
            if stabilize_tracks:
                result = self._stabilize_raycast_tracks(frame, result)
                self._finalize_replay_packet(frame, result)
            return result
        if self._map_min is None or self._map_max is None:
            if stabilize_tracks:
                self._finalize_replay_packet(frame, result)
            return result
        frustum_margin = self.config.raycast_frustum_margin_m
        query_min = np.min(visible_points, axis=0) - frustum_margin
        query_max = np.max(visible_points, axis=0) + frustum_margin
        candidates = self._map.query_components(
            query_min.astype(np.float32), query_max.astype(np.float32), True
        )
        self._raycast_queries += 1
        self._raycast_candidates += len(candidates)
        best_score = np.zeros(depth.shape, dtype=np.float32)
        camera_from_world = np.linalg.inv(frame.world_from_camera)
        rotation = camera_from_world[:3, :3]
        translation = camera_from_world[:3, 3]
        intrinsics = frame.intrinsics
        height, width = depth.shape
        capture_likelihoods = (
            self.config.reuse_raycast_likelihoods and not include_decode
        )
        reuse_likelihoods = (
            self.config.reuse_raycast_likelihoods and include_decode
            and self._raycast_likelihood_cache_frame_id == int(frame.frame_id)
        )
        captured_likelihoods: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        flat_points = points_world.reshape(-1, 3)
        flat_best = best_score.reshape(-1)
        flat_result = result.reshape(-1)

        for raw_component in candidates:
            component = self._component_from_native(raw_component)
            component_evidence = self._component_evidence(component)
            cached = (
                self._raycast_likelihood_cache.get(component.component_id)
                if reuse_likelihoods else None
            )
            if cached is not None:
                self._raycast_likelihood_cache_hits += 1
                if not component_evidence:
                    continue
                self._raycast_labeled_candidates += 1
                pixel_ids, spatial_likelihood = cached
                instance_id, evidence_weight = min(
                    component_evidence.items(), key=lambda item: (-item[1], item[0])
                )
                evidence_total = sum(component_evidence.values())
                if evidence_total <= 0.0:
                    continue
                point_labels = np.full(len(pixel_ids), int(instance_id), np.uint32)
                responsibility_score = np.full(
                    len(pixel_ids), float(evidence_weight / evidence_total), np.float32
                )
                if (
                    self.config.responsibility_field_enabled
                    and component.component_id in self._responsibility_field.components
                ):
                    point_labels, responsibility_score = self._decode_responsibility(
                        component, flat_points[pixel_ids], component_evidence
                    )
                score = spatial_likelihood * responsibility_score
                update = score > flat_best[pixel_ids]
                flat_best[pixel_ids[update]] = score[update]
                flat_result[pixel_ids[update]] = point_labels[update]
                continue
            if not component_evidence and not capture_likelihoods:
                continue
            if component_evidence:
                self._raycast_labeled_candidates += 1
                instance_id, evidence_weight = min(
                    component_evidence.items(), key=lambda item: (-item[1], item[0])
                )
                evidence_total = sum(component_evidence.values())
                if evidence_total <= 0.0:
                    continue
            mean_camera = rotation @ component.mean_xyz + translation
            if mean_camera[2] <= 0.0:
                continue
            covariance_camera = rotation @ component.covariance_xyz @ rotation.T
            x, y, z = mean_camera
            projection_jacobian = np.array(
                [
                    [intrinsics[0, 0] / z, 0.0, -intrinsics[0, 0] * x / (z * z)],
                    [0.0, intrinsics[1, 1] / z, -intrinsics[1, 1] * y / (z * z)],
                ],
                dtype=np.float64,
            )
            projected_covariance = (
                projection_jacobian @ covariance_camera @ projection_jacobian.T
            )
            projection_sigma = self.config.projection_sigma
            if projection_sigma == 0.0:
                projection_sigma = (
                    np.sqrt(self._support_mahalanobis_squared(component))
                    + self.config.projection_sigma_margin
                )
            radii = projection_sigma * np.sqrt(
                np.maximum(np.diag(projected_covariance), 1.0)
            )
            center_u = intrinsics[0, 0] * x / z + intrinsics[0, 2]
            center_v = intrinsics[1, 1] * y / z + intrinsics[1, 2]
            x0 = max(0, int(np.floor(center_u - radii[0])))
            x1 = min(width, int(np.ceil(center_u + radii[0])) + 1)
            y0 = max(0, int(np.floor(center_v - radii[1])))
            y1 = min(height, int(np.ceil(center_v + radii[1])) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            self._raycast_bbox_pixels += (x1 - x0) * (y1 - y0)

            region_points = points_world[y0:y1, x0:x1]
            region_valid = valid[y0:y1, x0:x1]
            support_m2 = self._support_mahalanobis_squared(component)
            covariance = component.covariance_xyz.astype(np.float64, copy=True)
            covariance.flat[::4] += self.config.covariance_regularizer
            possible = region_valid
            if self.config.raycast_depth_gate:
                # For any positive-definite covariance C,
                # d_M(x)^2 >= (a' dx)^2 / (a' C a).  Use the camera-depth
                # direction expressed in world coordinates.  Computing the
                # projection from the same float32 world points as the full
                # test avoids pose-inversion/depth rounding changing labels.
                depth_axis = np.asarray(
                    frame.world_from_camera[:3, 2], dtype=np.float64
                )
                depth_variance = max(
                    float(depth_axis @ covariance @ depth_axis),
                    0.0,
                )
                depth_radius = np.sqrt(support_m2 * depth_variance) + 1.0e-5
                depth_offset = np.einsum(
                    "...i,i->...",
                    region_points.astype(np.float64) - component.mean_xyz,
                    depth_axis,
                    optimize=True,
                )
                possible = possible & (
                    np.abs(depth_offset) <= depth_radius
                )
            possible_count = int(np.count_nonzero(possible))
            self._raycast_depth_gated_pixels += possible_count
            if possible_count == 0:
                continue
            rows, columns = np.nonzero(possible)
            differences = (
                region_points[rows, columns].astype(np.float64)
                - component.mean_xyz
            )
            try:
                inverse = np.linalg.inv(covariance)
            except np.linalg.LinAlgError:
                continue
            distances_squared = np.einsum(
                "ni,ij,nj->n", differences, inverse, differences, optimize=True
            )
            self._raycast_mahalanobis_pixels += len(distances_squared)
            supported = distances_squared <= support_m2
            supported_rows = rows[supported]
            supported_columns = columns[supported]
            pixel_ids = (
                (supported_rows + y0) * width + supported_columns + x0
            ).astype(np.int64, copy=False)
            spatial_likelihood = np.exp(
                -0.5 * distances_squared[supported]
            ).astype(np.float32)
            if capture_likelihoods:
                captured_likelihoods[component.component_id] = (
                    pixel_ids.copy(), spatial_likelihood.copy()
                )
            if not component_evidence:
                continue
            point_labels = np.full(len(distances_squared), int(instance_id), np.uint32)
            responsibility_score = np.full(
                len(distances_squared), float(evidence_weight / evidence_total),
                np.float32,
            )
            if (
                include_decode and self.config.responsibility_field_enabled
                and component.component_id in self._responsibility_field.components
            ):
                point_labels, responsibility_score = self._decode_responsibility(
                    component,
                    region_points[rows, columns],
                    component_evidence,
                )
            score = (
                np.exp(-0.5 * distances_squared) * responsibility_score
            ).astype(np.float32)
            region_best = best_score[y0:y1, x0:x1]
            update = supported & (score > region_best[rows, columns])
            update_rows = rows[update]
            update_columns = columns[update]
            region_best[update_rows, update_columns] = score[update]
            result[y0:y1, x0:x1][update_rows, update_columns] = point_labels[update]
        if capture_likelihoods:
            self._raycast_likelihood_cache_frame_id = int(frame.frame_id)
            self._raycast_likelihood_cache = captured_likelihoods
        if include_decode and self.config.spatial_anchors_enabled and self._spatial_anchors:
            result[valid] = self._label_with_spatial_anchors(
                visible_points, result[valid]
            )
        if include_decode and self.config.reversible_partitions_enabled:
            result[valid] = self._label_with_evidence_partitions(
                visible_points, result[valid], best_score[valid]
            )
        if stabilize_tracks:
            result = self._stabilize_raycast_tracks(frame, result)
            self._finalize_replay_packet(frame, result)
        if include_decode and reuse_likelihoods:
            self._raycast_likelihood_cache_frame_id = None
            self._raycast_likelihood_cache = {}
        return result

    def _finalize_replay_packet(self, frame, labels) -> None:
        if (
            self._replay_cache is None
            or self._pending_replay_packet is None
            or self._pending_replay_packet.frame.frame_id != frame.frame_id
        ):
            return
        from dataclasses import replace
        packet = replace(
            self._pending_replay_packet,
            decoded_raycast=np.asarray(labels, np.uint32).copy(),
        )
        self._replay_cache.write(packet)
        self._pending_replay_packet = None

    def _stabilize_raycast_tracks(
        self, frame: FrameInput, result: np.ndarray
    ) -> np.ndarray:
        """Causally merge fragmented tracks from evidence seen up to this frame."""
        if not self.config.online_track_stabilization:
            return result
        self._ensure_object_geometry()
        from gmmapro.tracking import (
            ObservationGraphConfig,
            TrackGeometry,
            TrackObservationGraph,
        )

        if self._online_track_graph is None:
            self._online_track_graph = TrackObservationGraph(
                ObservationGraphConfig(
                    min_positive_frames=self.config.online_track_min_positive_frames
                )
            )
        self._online_track_graph.observe_frame(
            int(frame.frame_id),
            result,
            np.asarray(frame.entity_masks),
            constraint_labels=(
                np.asarray(getattr(frame, "constraint_masks", None))
                if self.config.online_track_raw_boundary_constraints
                and getattr(frame, "constraint_masks", None) is not None
                else None
            ),
        )
        visible_ids = sorted(int(value) for value in np.unique(result) if int(value))
        geometry = {}
        for instance_id, state in self._instances.items():
            canonical = self._resolve_instance(int(instance_id))
            if (
                state.centroid_xyz is None
                or state.bounds_min_xyz is None
                or state.bounds_max_xyz is None
            ):
                continue
            geometry[canonical] = TrackGeometry(
                centroid_xyz=np.asarray(state.centroid_xyz, dtype=np.float64),
                bounds_min_xyz=np.asarray(state.bounds_min_xyz, dtype=np.float64),
                bounds_max_xyz=np.asarray(state.bounds_max_xyz, dtype=np.float64),
                vertices=max(1, len(state.component_ids)),
            )
        active_track_ids = sorted(
            set(self._online_track_graph.track_visible_frames).intersection(geometry)
        )
        optimization = self._online_track_graph.optimize(active_track_ids, geometry)
        for source, target in sorted(optimization.aliases.items()):
            source = self._resolve_instance(int(source))
            target = self._resolve_instance(int(target))
            if source == target:
                continue
            before = self._instance_merges
            canonical = self._merge_instances(source, target)
            self._online_track_accepted_merges += int(
                self._instance_merges > before and canonical in (source, target)
            )
        stabilized = np.asarray(result).copy()
        for instance_id in visible_ids:
            stabilized[result == instance_id] = self._resolve_instance(instance_id)
        return stabilized

    def label_points(self, points_world: np.ndarray) -> np.ndarray:
        """Assign GMMap instance evidence to an arbitrary evaluation surface."""
        from scipy.spatial import cKDTree

        points = np.asarray(points_world, dtype=np.float32).reshape(-1, 3)
        labels = np.zeros(len(points), dtype=np.uint32)
        if len(points) == 0:
            return labels
        if not np.all(np.isfinite(points)):
            raise ValueError("evaluation surface contains non-finite vertices")
        if self._lineage_gmm.enabled:
            return self._lineage_gmm.decode(points)
        lower = np.min(points, axis=0)
        upper = np.max(points, axis=0)
        candidates = self._map.query_components(lower, upper, True)
        best_score = np.zeros(len(points), dtype=np.float32)
        point_index = cKDTree(points)
        for raw_component in candidates:
            component = self._component_from_native(raw_component)
            component_evidence = self._component_evidence(component)
            if not component_evidence:
                continue
            instance_id, evidence_weight = min(
                component_evidence.items(), key=lambda item: (-item[1], item[0])
            )
            evidence_total = sum(component_evidence.values())
            if evidence_total <= 0.0:
                continue
            bounds_min, bounds_max = self._component_bounds(component)
            radius = float(np.linalg.norm(bounds_max - bounds_min) * 0.5)
            point_ids = point_index.query_ball_point(component.mean_xyz, radius)
            if not point_ids:
                continue
            point_ids = np.asarray(point_ids, dtype=np.int64)
            differences = points[point_ids].astype(np.float64) - component.mean_xyz
            covariance = component.covariance_xyz.astype(np.float64, copy=True)
            covariance.flat[::4] += self.config.covariance_regularizer
            try:
                inverse = np.linalg.inv(covariance)
            except np.linalg.LinAlgError:
                continue
            distances_squared = np.einsum(
                "ni,ij,nj->n", differences, inverse, differences, optimize=True
            )
            supported = distances_squared <= self._support_mahalanobis_squared(
                component,
                self.config.surface_label_boundary_support_sigma_scale,
            )
            point_ids = point_ids[supported]
            if len(point_ids) == 0:
                continue
            point_labels = np.full(len(point_ids), int(instance_id), np.uint32)
            responsibility_score = np.full(
                len(point_ids), float(evidence_weight / evidence_total), np.float32
            )
            if (
                self.config.responsibility_field_enabled
                and component.component_id in self._responsibility_field.components
            ):
                point_labels, responsibility_score = self._decode_responsibility(
                    component, points[point_ids], component_evidence
                )
            score = (
                np.exp(-0.5 * distances_squared[supported])
                * responsibility_score
            ).astype(np.float32)
            update = score > best_score[point_ids]
            best_score[point_ids[update]] = score[update]
            labels[point_ids[update]] = point_labels[update]
        labels = self._label_with_spatial_anchors(points, labels)
        return self._label_with_evidence_partitions(points, labels, best_score)

    def sample_occupied_surface(
        self,
        samples_per_component: int = FULL_SURFACE_SAMPLES_PER_COMPONENT,
        sigma_scale: float = FULL_SURFACE_SIGMA_SCALE,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministically sample tangent patches of labeled occupied GMMs."""
        if samples_per_component <= 0 or sigma_scale <= 0.0:
            raise ValueError("invalid occupied-surface sampling protocol")
        if self._map_min is None or self._map_max is None:
            return np.empty((0, 3), np.float32), np.empty(0, np.uint32)
        candidates = self._map.query_components(
            self._map_min.astype(np.float32), self._map_max.astype(np.float32), True
        )
        points: List[np.ndarray] = []
        labels: List[np.ndarray] = []
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        sample_index = np.arange(samples_per_component, dtype=np.float64)
        radii = np.sqrt((sample_index + 0.5) / samples_per_component)
        angles = sample_index * golden_angle
        unit_disk = np.stack(
            (radii * np.cos(angles), radii * np.sin(angles)), axis=-1
        )
        for raw_component in candidates:
            component = self._component_from_native(raw_component)
            component_evidence = self._component_evidence(component)
            if not component_evidence:
                continue
            instance_id = min(
                component_evidence.items(), key=lambda item: (-item[1], item[0])
            )[0]
            eigenvalues, eigenvectors = np.linalg.eigh(component.covariance_xyz)
            if not np.all(np.isfinite(eigenvalues)) or eigenvalues[-1] <= 0.0:
                continue
            # The smallest occupied-Gaussian axis is the surface normal. Sample
            # only the two tangent axes so the full condition does not thicken
            # the surface into a volumetric ellipsoid.
            tangent_axes = eigenvectors[:, 1:3]
            tangent_scales = sigma_scale * np.sqrt(np.maximum(eigenvalues[1:3], 0.0))
            component_points = (
                component.mean_xyz
                + (unit_disk * tangent_scales.reshape(1, 2)) @ tangent_axes.T
            )
            points.append(component_points.astype(np.float32))
            labels.append(
                np.full(samples_per_component, int(instance_id), dtype=np.uint32)
            )
        if not points:
            return np.empty((0, 3), np.float32), np.empty(0, np.uint32)
        sampled_points = np.concatenate(points, axis=0)
        sampled_labels = np.concatenate(labels, axis=0)
        sampled_labels = self._label_with_spatial_anchors(
            sampled_points, sampled_labels
        )
        sampled_labels = self._label_with_evidence_partitions(
            sampled_points, sampled_labels
        )
        return sampled_points, sampled_labels

    def export_occupied_surface(
        self,
        output_path: str,
        samples_per_component: int = FULL_SURFACE_SAMPLES_PER_COMPONENT,
        sigma_scale: float = FULL_SURFACE_SIGMA_SCALE,
    ) -> None:
        from plyfile import PlyData, PlyElement

        points, labels = self.sample_occupied_surface(
            samples_per_component=samples_per_component, sigma_scale=sigma_scale
        )
        if np.any(labels > np.iinfo(np.uint16).max):
            raise RuntimeError("instance ID exceeds official uint16 evaluation format")
        vertices = np.empty(
            len(points),
            dtype=[
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
                ("label", "u2"),
            ],
        )
        if len(points):
            vertices["x"], vertices["y"], vertices["z"] = points.T
            vertices["label"] = labels.astype(np.uint16)
        output_path = os.fspath(output_path)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        output = PlyData([PlyElement.describe(vertices, "vertex")], text=False)
        output.comments.append(
            "full-GMMap tangent-disk protocol: {} points/component, {} sigma".format(
                samples_per_component, sigma_scale
            )
        )
        output.write(output_path)

    def instances(self) -> Dict[int, InstanceState]:
        self._ensure_object_geometry()
        return self._instances

    def update_semantics(
        self,
        instance_id: int,
        embedding: np.ndarray,
        weight: float,
        view_coverage: Optional[np.ndarray] = None,
    ) -> None:
        instance_id = self._resolve_instance(int(instance_id))
        if instance_id not in self._instances:
            raise KeyError(f"unknown instance {instance_id}")
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if embedding.size == 0 or not np.all(np.isfinite(embedding)) or weight <= 0.0:
            raise ValueError("semantic observation must be finite and positively weighted")
        state = self._instances[instance_id]
        if state.semantic_embedding is not None and state.semantic_embedding.shape != embedding.shape:
            raise ValueError("semantic embedding dimension changed for an object")
        semantic_sum = self._semantic_sums.get(instance_id)
        if semantic_sum is None:
            semantic_sum = np.zeros_like(embedding, dtype=np.float64)
        semantic_sum += embedding.astype(np.float64) * float(weight)
        self._semantic_sums[instance_id] = semantic_sum
        state.semantic_weight += float(weight)
        norm = np.linalg.norm(semantic_sum)
        state.semantic_embedding = (semantic_sum / max(norm, 1.0e-12)).astype(np.float32)
        if view_coverage is not None:
            coverage = np.asarray(view_coverage, dtype=np.uint8)
            if state.view_coverage is None:
                state.view_coverage = coverage.copy()
            elif state.view_coverage.shape != coverage.shape:
                raise ValueError("view coverage shape changed for an object")
            else:
                np.maximum(state.view_coverage, coverage, out=state.view_coverage)

    def observe_sparse_semantic_modes(
        self,
        points_xyz: np.ndarray,
        object_ids: np.ndarray,
        class_ids: np.ndarray,
        confidences: np.ndarray,
        occupied_support: np.ndarray,
        view_key: int,
        detail_mask: Optional[np.ndarray] = None,
    ) -> int:
        """Consume local top-k semantics without changing object identity."""
        objects = np.asarray(object_ids, np.uint32).reshape(-1)
        canonical = np.asarray([
            self._resolve_instance(int(value)) if int(value) > 0 else 0
            for value in objects
        ], np.uint32)
        return self._sparse_semantic_modes.observe(
            points_xyz, canonical, class_ids, confidences, occupied_support,
            view_key=int(view_key), detail_mask=detail_mask,
        )

    def decode_sparse_semantic_modes(
        self,
        points_xyz: np.ndarray,
        object_ids: np.ndarray,
        object_class_labels: Mapping[int, int],
    ) -> np.ndarray:
        """Decode local class repairs over a fixed instance surface."""
        objects = np.asarray(object_ids, np.uint32).reshape(-1)
        canonical = np.asarray([
            self._resolve_instance(int(value)) if int(value) > 0 else 0
            for value in objects
        ], np.uint32)
        labels = {
            self._resolve_instance(int(object_id)): int(class_id)
            for object_id, class_id in object_class_labels.items()
            if int(object_id) > 0
        }
        return self._sparse_semantic_modes.decode(points_xyz, canonical, labels)

    def memory_breakdown(self) -> Dict[str, int]:
        self._ensure_object_geometry()
        native = {key: int(value) for key, value in self._map.byte_accounting().items()}
        object_table = 0
        for state in self._instances.values():
            object_table += len(state.component_ids) * np.dtype(np.uint64).itemsize
            for value in (
                state.centroid_xyz,
                state.bounds_min_xyz,
                state.bounds_max_xyz,
                state.semantic_embedding,
                state.view_coverage,
            ):
                if value is not None:
                    object_table += int(value.nbytes)
        object_table += 2 * len(self._instance_parent) * np.dtype(np.uint32).itemsize
        object_table += 3 * len(self._instance_cannot_links) * np.dtype(np.uint32).itemsize
        evidence_label_resolver_bytes = len(
            self._external_evidence_label_to_instance
        ) * (np.dtype(np.uint64).itemsize + np.dtype(np.uint32).itemsize)
        spatial_anchor_bytes = len(self._spatial_anchors) * (
            np.dtype(np.uint64).itemsize
            + np.dtype(np.uint32).itemsize
            + 6 * np.dtype(np.float32).itemsize
            + np.dtype(np.float32).itemsize
            + 2 * np.dtype(np.uint32).itemsize
            + np.dtype(np.uint64).itemsize
        )
        partition_bytes = len(self._evidence_partition_children) * (
            3 * np.dtype(np.uint64).itemsize
            + 12 * np.dtype(np.float32).itemsize
            + 7 * np.dtype(np.uint32).itemsize
        )
        native["object_table"] = object_table
        native["evidence_label_resolver"] = evidence_label_resolver_bytes
        native["spatial_instance_anchors"] = spatial_anchor_bytes
        native["reversible_evidence_partitions"] = partition_bytes
        native["instance_responsibility_field"] = (
            self._responsibility_field.byte_accounting()
        )
        native["gaussian_instance_trace"] = (
            self._gaussian_instance_trace.byte_accounting()
        )
        native["sparse_semantic_modes"] = (
            self._sparse_semantic_modes.byte_accounting()
        )
        native["identity_conditioned_lineage_gmm"] = (
            self._lineage_gmm.byte_accounting()
        )
        native["total_accounted"] = sum(native.values()) - native.get("serialized", 0)
        return native

    def memory_bytes(self) -> int:
        return self.memory_breakdown()["total_accounted"]

    def export_evaluation_surface(self, output_path: str) -> None:
        if self._evaluation_surface_exporter is None:
            raise RuntimeError(
                "no geometry-only evaluation surface exporter configured; "
                "use full-GMMap export or inject the common-surface TSDF exporter"
            )
        self._evaluation_surface_exporter.export_evaluation_surface(output_path)

    def save_native_map(self, output_path: str) -> None:
        output_path = os.fspath(output_path)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._map.save(output_path)

    def save_artifacts(self, output_directory: str) -> Dict[str, int]:
        self._ensure_object_geometry()
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        native_path = output_directory / "map.gmmap"
        object_path = output_directory / "object_table.npz"
        lineage_model_path = output_directory / "lineage_instance_gmm.bin"
        lineage_state_path = output_directory / "lineage_gmm_observation_state.npz"
        self._map.save(str(native_path))

        instance_ids = np.array(sorted(self._instances), dtype=np.uint32)
        component_offsets = [0]
        component_ids: List[int] = []
        centroids, bounds_min, bounds_max, semantic_weights = [], [], [], []
        embeddings = []
        coverages = []
        embedding_dimension = max(
            (
                state.semantic_embedding.size
                for state in self._instances.values()
                if state.semantic_embedding is not None
            ),
            default=0,
        )
        coverage_shape = next(
            (
                state.view_coverage.shape
                for state in self._instances.values()
                if state.view_coverage is not None
            ),
            (0, 0),
        )
        for instance_id in instance_ids:
            state = self._instances[int(instance_id)]
            component_ids.extend(state.component_ids)
            component_offsets.append(len(component_ids))
            centroids.append(
                np.full(3, np.nan, np.float32)
                if state.centroid_xyz is None
                else state.centroid_xyz
            )
            bounds_min.append(
                np.full(3, np.nan, np.float32)
                if state.bounds_min_xyz is None
                else state.bounds_min_xyz
            )
            bounds_max.append(
                np.full(3, np.nan, np.float32)
                if state.bounds_max_xyz is None
                else state.bounds_max_xyz
            )
            semantic_weights.append(state.semantic_weight)
            embedding = np.zeros(embedding_dimension, np.float32)
            if state.semantic_embedding is not None:
                embedding[:] = state.semantic_embedding
            embeddings.append(embedding)
            coverage = np.zeros(coverage_shape, np.uint8)
            if state.view_coverage is not None:
                if state.view_coverage.shape != coverage_shape:
                    raise ValueError("object view coverage shapes differ at serialization")
                coverage[:] = state.view_coverage
            coverages.append(coverage)
        alias_ids = np.asarray(sorted(self._instance_parent), dtype=np.uint32)
        alias_targets = np.asarray(
            [self._resolve_instance(int(value)) for value in alias_ids],
            dtype=np.uint32,
        )
        cannot_link_pairs = np.asarray(
            sorted(self._instance_cannot_links), dtype=np.uint32
        ).reshape(-1, 2)
        cannot_link_counts = np.asarray(
            [self._instance_cannot_links[pair] for pair in sorted(self._instance_cannot_links)],
            dtype=np.uint32,
        )
        anchors = tuple(
            sorted(self._spatial_anchors.items(), key=lambda item: item[1].anchor_id)
        )
        partitions = tuple(
            sorted(
                self._evidence_partition_children.values(),
                key=lambda item: item.child_id,
            )
        )
        partition_state_codes = {"tentative": 0, "active": 1, "rolled_back": 2}
        responsibility_arrays = self._responsibility_field.to_arrays()
        trace_arrays = self._gaussian_instance_trace.to_arrays()
        lineage_gmm_arrays = self._lineage_gmm.to_arrays()
        sparse_semantic_arrays = self._sparse_semantic_modes.to_arrays()
        evidence_label_ids = np.asarray(
            sorted(self._external_evidence_label_to_instance), dtype=np.uint64
        )
        evidence_label_instance_ids = np.asarray(
            [
                self._resolve_instance(
                    self._external_evidence_label_to_instance[int(label)]
                )
                for label in evidence_label_ids
            ],
            dtype=np.uint32,
        )
        np.savez(
            object_path,
            format_version=np.array([9], dtype=np.uint32),
            instance_ids=instance_ids,
            component_offsets=np.asarray(component_offsets, dtype=np.uint64),
            component_ids=np.asarray(component_ids, dtype=np.uint64),
            centroids=np.asarray(centroids, dtype=np.float32).reshape(-1, 3),
            bounds_min=np.asarray(bounds_min, dtype=np.float32).reshape(-1, 3),
            bounds_max=np.asarray(bounds_max, dtype=np.float32).reshape(-1, 3),
            semantic_weights=np.asarray(semantic_weights, dtype=np.float64),
            semantic_embeddings=np.asarray(embeddings, dtype=np.float32).reshape(
                len(instance_ids), embedding_dimension
            ),
            view_coverage=np.asarray(coverages, dtype=np.uint8).reshape(
                (len(instance_ids),) + tuple(coverage_shape)
            ),
            alias_ids=alias_ids,
            alias_targets=alias_targets,
            cannot_link_pairs=cannot_link_pairs,
            cannot_link_counts=cannot_link_counts,
            evidence_label_mode=np.asarray(
                [self._external_evidence_label_mode], dtype=np.uint8
            ),
            evidence_label_ids=evidence_label_ids,
            evidence_label_instance_ids=evidence_label_instance_ids,
            **trace_arrays,
            anchor_ids=np.asarray(
                [item.anchor_id for _, item in anchors], dtype=np.uint64
            ),
            anchor_instance_ids=np.asarray(
                [self._resolve_instance(item.instance_id) for _, item in anchors],
                dtype=np.uint32,
            ),
            anchor_cells=np.asarray(
                [key[1:] for key, _ in anchors], dtype=np.int64
            ).reshape(-1, 3),
            anchor_means=np.asarray(
                [item.mean_xyz for _, item in anchors], dtype=np.float32
            ).reshape(-1, 3),
            anchor_variances=np.asarray(
                [item.variance_xyz for _, item in anchors], dtype=np.float32
            ).reshape(-1, 3),
            anchor_evidence_weights=np.asarray(
                [item.evidence_weight for _, item in anchors], dtype=np.float32
            ),
            anchor_observations=np.asarray(
                [item.observations for _, item in anchors], dtype=np.uint32
            ),
            anchor_last_frames=np.asarray(
                [item.last_observed_frame for _, item in anchors], dtype=np.int64
            ),
            anchor_source_component_ids=np.asarray(
                [item.source_component_id for _, item in anchors], dtype=np.uint64
            ),
            partition_child_ids=np.asarray(
                [item.child_id for item in partitions], dtype=np.uint64
            ),
            partition_parent_component_ids=np.asarray(
                [item.parent_component_id for item in partitions], dtype=np.uint64
            ),
            partition_instance_ids=np.asarray(
                [self._resolve_instance(item.instance_id) for item in partitions],
                dtype=np.uint32,
            ),
            partition_means=np.asarray(
                [item.mean_xyz for item in partitions], dtype=np.float32
            ).reshape(-1, 3),
            partition_covariances=np.asarray(
                [item.covariance_xyz for item in partitions], dtype=np.float32
            ).reshape(-1, 3, 3),
            partition_evidence_weights=np.asarray(
                [item.evidence_weight for item in partitions], dtype=np.float32
            ),
            partition_positive_observations=np.asarray(
                [item.positive_observations for item in partitions], dtype=np.uint32
            ),
            partition_contradiction_observations=np.asarray(
                [item.contradiction_observations for item in partitions],
                dtype=np.uint32,
            ),
            partition_consecutive_positive=np.asarray(
                [item.consecutive_positive for item in partitions], dtype=np.uint32
            ),
            partition_consecutive_contradictions=np.asarray(
                [item.consecutive_contradictions for item in partitions],
                dtype=np.uint32,
            ),
            partition_revisions=np.asarray(
                [item.revision for item in partitions], dtype=np.uint32
            ),
            partition_states=np.asarray(
                [partition_state_codes[item.state] for item in partitions],
                dtype=np.uint8,
            ),
            partition_last_frames=np.asarray(
                [item.last_observed_frame for item in partitions], dtype=np.int64
            ),
            partition_independent_views=np.asarray(
                [item.independent_view_observations for item in partitions],
                dtype=np.uint32,
            ),
            partition_depth_consistent_observations=np.asarray(
                [item.depth_consistent_observations for item in partitions],
                dtype=np.uint32,
            ),
            partition_likelihood_ratio_sums=np.asarray(
                [item.likelihood_ratio_sum for item in partitions],
                dtype=np.float32,
            ),
            **responsibility_arrays,
            **sparse_semantic_arrays,
        )
        lineage_model_bytes = 0
        lineage_state_bytes = 0
        has_lineage_gmm_state = bool(
            len(lineage_gmm_arrays["lineage_gmm_cell_keys"])
            or len(lineage_gmm_arrays.get(
                "lineage_gmm_model_cell_keys",
                np.empty((0, 4), np.int64),
            ))
            or len(lineage_gmm_arrays.get(
                "lineage_gmm_surface_points", np.empty((0, 3), np.float32)
            ))
        )
        if self._lineage_gmm.enabled and has_lineage_gmm_state:
            model_manifest = self._lineage_gmm.save_compact_model(
                lineage_model_path
            )
            lineage_model_bytes = int(model_manifest["actual_serialized_bytes"])
            np.savez(lineage_state_path, **lineage_gmm_arrays)
            lineage_state_bytes = int(lineage_state_path.stat().st_size)
        native_bytes = native_path.stat().st_size
        object_bytes = object_path.stat().st_size
        return {
            "native_map_serialized": native_bytes,
            "object_table_serialized": object_bytes,
            "lineage_gmm_model_serialized": lineage_model_bytes,
            "lineage_gmm_observation_state_serialized": lineage_state_bytes,
            "compact_map_serialized": (
                native_bytes + object_bytes + lineage_model_bytes
            ),
            "total_serialized": (
                native_bytes + object_bytes + lineage_model_bytes
                + lineage_state_bytes
            ),
        }

    def statistics(self) -> Dict[str, int]:
        statistics = {
            key: int(value) for key, value in self._map.component_statistics().items()
        }
        statistics.update(self._structure_cache.statistics())
        statistics.update(self._responsibility_field.statistics())
        statistics.update({
            "gaussian_trace_{}".format(key): value
            for key, value in self._gaussian_instance_trace.statistics().items()
        })
        statistics.update(self._lineage_gmm.statistics())
        statistics.update(self._sparse_semantic_modes.statistics())
        statistics["responsibility_splits_inserted"] = (
            self._responsibility_splits_inserted
        )
        statistics["responsibility_split_frames"] = self._responsibility_split_frames
        statistics["objects"] = len(self._instances)
        statistics["object_geometry_dirty"] = int(self._object_geometry_dirty)
        statistics["object_geometry_refreshes"] = self._object_geometry_refreshes
        statistics["object_geometry_deferred_frames"] = (
            self._object_geometry_deferred_frames
        )
        statistics["evidence_batch_calls"] = self._evidence_batch_calls
        statistics["evidence_records_written"] = self._evidence_records_written
        statistics.update({
            "timing_{}_us".format(stage): int(value)
            for stage, value in self._last_stage_timing_us.items()
        })
        statistics["associations"] = len(self._association_scores)
        statistics["new_instance_associations"] = self._new_instance_associations
        statistics["graph_iterations"] = self.config.graph_iterations
        statistics["graph_edges"] = self._graph_edges
        statistics["graph_filled_components"] = self._graph_filled_components
        statistics["graph_relabeled_components"] = self._graph_relabeled_components
        statistics["boundary_adaptive"] = int(self.config.boundary_adaptive)
        statistics["boundary_pixels_total"] = self._boundary_pixels_total
        statistics["boundary_separator_pixels_total"] = (
            self._boundary_separator_pixels_total
        )
        statistics["boundary_component_marks"] = self._boundary_component_marks
        statistics["boundary_detail_components_added"] = (
            self._boundary_detail_components_added
        )
        statistics["ambiguous_component_rejections"] = (
            self._ambiguous_component_rejections
        )
        statistics["relative_support_rejections"] = self._relative_support_rejections
        statistics["global_one_to_one"] = int(self.config.global_one_to_one)
        statistics["component_competition"] = int(self.config.component_competition)
        statistics["strong_many_to_one_reuses"] = self._strong_many_to_one_reuses
        statistics["boundary_conditioned_reuse"] = int(
            self.config.boundary_conditioned_reuse
        )
        statistics["boundary_reuse_rejections"] = self._boundary_reuse_rejections
        statistics["cannot_link_pairs"] = len(self._instance_cannot_links)
        statistics["cannot_link_events"] = self._cannot_link_events
        statistics["cannot_link_merge_rejections"] = (
            self._cannot_link_merge_rejections
        )
        statistics["conflict_component_write_rejections"] = (
            self._conflict_component_write_rejections
        )
        statistics["conflict_anchor_components"] = self._conflict_anchor_components
        statistics["spatial_anchors_enabled"] = int(
            self.config.spatial_anchors_enabled
        )
        statistics["spatial_anchor_count"] = len(self._spatial_anchors)
        statistics["spatial_anchor_updates"] = self._spatial_anchor_updates
        statistics["spatial_anchor_ambiguous_components"] = (
            self._spatial_anchor_ambiguous_components
        )
        statistics["spatial_anchor_overrides"] = self._spatial_anchor_overrides
        statistics["conflict_detail_enabled"] = int(
            self.config.conflict_detail_enabled
        )
        statistics["conflict_detail_ambiguous_components"] = (
            self._conflict_detail_ambiguous_components
        )
        statistics["conflict_detail_components_added"] = (
            self._conflict_detail_components_added
        )
        statistics["conflict_detail_frames"] = self._conflict_detail_frames
        statistics["conflict_detail_confirmed_pairs"] = len(
            self._conflict_detail_refined_pairs
        )
        statistics["conflict_detail_pending_pairs"] = len(
            self._conflict_detail_pair_observations
        )
        statistics["contested_parent_cannot_link"] = int(
            self.config.contested_parent_cannot_link
        )
        statistics["contested_parent_reuse_rejections"] = (
            self._contested_parent_reuse_rejections
        )
        statistics["reversible_partitions_enabled"] = int(
            self.config.reversible_partitions_enabled
        )
        statistics["partition_children_total"] = len(
            self._evidence_partition_children
        )
        statistics["partition_children_active"] = sum(
            child.state == "active"
            for child in self._evidence_partition_children.values()
        )
        statistics["partition_children_tentative"] = sum(
            child.state == "tentative"
            for child in self._evidence_partition_children.values()
        )
        statistics["partition_children_rolled_back"] = sum(
            child.state == "rolled_back"
            for child in self._evidence_partition_children.values()
        )
        statistics["partition_created"] = self._partition_created
        statistics["partition_activated"] = self._partition_activated
        statistics["partition_updated"] = self._partition_updated
        statistics["partition_rolled_back"] = self._partition_rolled_back
        statistics["partition_overrides"] = self._partition_overrides
        statistics["partition_lineage_migrations"] = (
            self._partition_lineage_migrations
        )
        statistics["partition_lineage_rollbacks"] = (
            self._partition_lineage_rollbacks
        )
        statistics["partition_lineage_reparents"] = (
            self._partition_lineage_reparents
        )
        statistics["partition_lineage_unresolved"] = (
            self._partition_lineage_unresolved
        )
        statistics["partition_local_modes"] = sum(
            len(modes) for modes in self._partition_modes.values()
        )
        if self._track_first is not None:
            statistics.update(self._track_first.statistics())
        statistics["online_track_stabilization"] = int(
            self.config.online_track_stabilization
        )
        statistics["track_evidence_pending"] = sum(
            len(records) for records in self._pending_track_evidence.values()
        )
        statistics["track_evidence_buffered"] = self._track_evidence_buffered
        statistics["track_evidence_commits"] = self._track_evidence_commits
        statistics["track_evidence_discarded"] = self._track_evidence_discarded
        statistics["online_track_accepted_merges"] = (
            self._online_track_accepted_merges
        )
        if self._online_track_graph is not None:
            statistics["online_track_frames"] = self._online_track_graph.frames
            statistics["online_track_positive_pairs"] = len(
                self._online_track_graph.positive_frames
            )
            statistics["online_track_conflict_pairs"] = len(
                self._online_track_graph.conflict_frames
            )
        statistics["instance_merges"] = self._instance_merges
        statistics["merge_candidate_pairs"] = len(self._merge_pair_counts)
        statistics["merge_conflict_pairs"] = len(self._merge_pair_conflicts)
        statistics["merge_consensus_rejections"] = self._merge_consensus_rejections
        statistics["pruned_orphan_instances"] = self._pruned_orphan_instances
        statistics["external_evidence_label_mode"] = int(
            self._external_evidence_label_mode
        )
        statistics["external_evidence_labels"] = len(
            self._external_evidence_label_to_instance
        )
        statistics["external_evidence_label_updates"] = (
            self._external_evidence_label_updates
        )
        statistics["external_evidence_label_reassignments"] = (
            self._external_evidence_label_reassignments
        )
        statistics["responsibility_decode_tentative"] = int(
            self.config.responsibility_decode_tentative
        )
        statistics["responsibility_tentative_minimum_modes"] = int(
            self.config.responsibility_tentative_minimum_modes
        )
        statistics["responsibility_tentative_minimum_views"] = int(
            self.config.responsibility_tentative_minimum_views
        )
        statistics["raycast_queries"] = self._raycast_queries
        statistics["raycast_candidates"] = self._raycast_candidates
        statistics["raycast_labeled_candidates"] = self._raycast_labeled_candidates
        statistics["raycast_bbox_pixels"] = self._raycast_bbox_pixels
        statistics["raycast_depth_gate"] = int(self.config.raycast_depth_gate)
        statistics["raycast_depth_gated_pixels"] = (
            self._raycast_depth_gated_pixels
        )
        statistics["raycast_mahalanobis_pixels"] = (
            self._raycast_mahalanobis_pixels
        )
        statistics["raycast_likelihood_cache_hits"] = (
            self._raycast_likelihood_cache_hits
        )
        statistics["raycast_likelihood_cache_entries"] = len(
            self._raycast_likelihood_cache
        )
        statistics["lineage_events"] = (
            self._lineage_events_consumed + int(statistics.get("lineage_events", 0))
        )
        if self._association_scores:
            scores = np.asarray(self._association_scores, dtype=np.float64)
            statistics["association_score_p50_milli"] = int(
                np.rint(np.percentile(scores, 50) * 1000)
            )
            statistics["association_score_p95_milli"] = int(
                np.rint(np.percentile(scores, 95) * 1000)
            )
        statistics["full_surface_samples_per_component"] = (
            FULL_SURFACE_SAMPLES_PER_COMPONENT
        )
        statistics["full_surface_sigma_scale_milli"] = int(
            FULL_SURFACE_SIGMA_SCALE * 1000
        )
        return statistics

    @property
    def last_associations(self) -> Tuple[AssociationResult, ...]:
        return self._last_associations

    def _ensure_object_geometry(self) -> None:
        if self._object_geometry_dirty:
            self._refresh_object_geometry()

    def _refresh_object_geometry(self) -> None:
        self._object_geometry_refreshes += 1
        if self._lineage_gmm.enabled:
            grouped = self._lineage_gmm.object_geometry()
            active_ids = set(grouped)
            # Do not erase OVI objects which have semantic/view state but no
            # spatial observation yet.  Their geometry remains unset until a
            # resolved lineage is observed.
            for instance_id, geometry in grouped.items():
                state = self._instances.setdefault(
                    int(instance_id), InstanceState(int(instance_id))
                )
                state.component_ids = [
                    int(value) for value in geometry["component_ids"]
                ]
                state.centroid_xyz = geometry["centroid"]
                state.bounds_min_xyz = geometry["bounds_min"]
                state.bounds_max_xyz = geometry["bounds_max"]
            for instance_id, state in self._instances.items():
                if self._resolve_instance(instance_id) not in active_ids:
                    state.component_ids = []
                    state.centroid_xyz = None
                    state.bounds_min_xyz = None
                    state.bounds_max_xyz = None
            self._object_geometry_dirty = False
            return
        if self._map_min is None or self._map_max is None:
            self._object_geometry_dirty = False
            return
        candidates = self._map.query_components(
            self._map_min.astype(np.float32), self._map_max.astype(np.float32), True
        )
        grouped: Dict[int, List[GaussianComponent]] = {}
        for candidate in candidates:
            component = self._component_from_native(candidate)
            component_evidence = self._component_evidence(component)
            if not component_evidence:
                continue
            instance_id = self._resolve_instance(min(
                component_evidence.items(), key=lambda item: (-item[1], item[0])
            )[0])
            grouped.setdefault(instance_id, []).append(component)

        anchor_grouped: Dict[int, List[InstanceSpatialAnchor]] = {}
        for anchor in self._spatial_anchors.values():
            anchor_grouped.setdefault(
                self._resolve_instance(anchor.instance_id), []
            ).append(anchor)

        active_ids = set(grouped).union(anchor_grouped)
        for instance_id in list(self._instances):
            if self._resolve_instance(instance_id) not in active_ids:
                self._instances.pop(instance_id, None)
                self._semantic_sums.pop(instance_id, None)
                self._pruned_orphan_instances += 1

        for instance_id in sorted(active_ids):
            components = grouped.get(instance_id, [])
            anchors = anchor_grouped.get(instance_id, [])
            state = self._instances.setdefault(instance_id, InstanceState(instance_id))
            state.component_ids = sorted(component.component_id for component in components)
            component_weights = np.array(
                [max(1, component.measurement_count) for component in components],
                dtype=np.float64,
            )
            anchor_weights = np.array(
                [max(1.0, anchor.evidence_weight) for anchor in anchors],
                dtype=np.float64,
            )
            weights = np.concatenate((component_weights, anchor_weights))
            means = np.stack(
                [component.mean_xyz for component in components]
                + [anchor.mean_xyz for anchor in anchors]
            )
            state.centroid_xyz = np.average(means, axis=0, weights=weights).astype(np.float32)
            bounds = [self._component_bounds(component) for component in components]
            bounds.extend(
                (
                    anchor.mean_xyz
                    - self.config.spatial_anchor_support_sigma
                    * np.sqrt(anchor.variance_xyz),
                    anchor.mean_xyz
                    + self.config.spatial_anchor_support_sigma
                    * np.sqrt(anchor.variance_xyz),
                )
                for anchor in anchors
            )
            state.bounds_min_xyz = np.min(np.stack([item[0] for item in bounds]), axis=0)
            state.bounds_max_xyz = np.max(np.stack([item[1] for item in bounds]), axis=0)
        self._object_geometry_dirty = False

    def _allocate_instance(self) -> int:
        instance_id = self._next_instance_id
        self._next_instance_id += 1
        self._instance_parent[instance_id] = instance_id
        self._instances[instance_id] = InstanceState(instance_id)
        return instance_id

    def _component_from_native(self, item) -> GaussianComponent:
        evidence = {
            int(instance_id): float(value[0])
            for instance_id, value in item["instance_evidence"].items()
        }
        return GaussianComponent(
            component_id=int(item["component_id"]),
            mean_xyz=np.asarray(item["mean"], dtype=np.float64),
            covariance_xyz=np.asarray(item["covariance"], dtype=np.float64),
            occupancy_mean=float(item["occupancy_mean"]),
            occupancy_variance=float(item["occupancy_variance"]),
            is_free=bool(item["is_free"]),
            instance_evidence=evidence,
            measurement_count=int(item["measurement_count"]),
            mixture_weight=float(item["mixture_weight"]),
            boundary_strength=float(item.get("boundary_strength", 0.0)),
            bounds_min_xyz=np.asarray(item["bounds_min"], dtype=np.float32),
            bounds_max_xyz=np.asarray(item["bounds_max"], dtype=np.float32),
        )

    @staticmethod
    def _component_bounds(component: GaussianComponent) -> Tuple[np.ndarray, np.ndarray]:
        return component.bounds_min_xyz, component.bounds_max_xyz

    def _deterministic_sample(self, points: np.ndarray) -> np.ndarray:
        if len(points) <= self.config.max_points_per_entity:
            return points
        indices = np.linspace(
            0, len(points) - 1, self.config.max_points_per_entity, dtype=np.int64
        )
        return points[indices]

    def _extend_map_bounds(self, points: np.ndarray) -> None:
        lower = np.min(points, axis=0) - self.config.candidate_margin_m
        upper = np.max(points, axis=0) + self.config.candidate_margin_m
        self._map_min = lower if self._map_min is None else np.minimum(self._map_min, lower)
        self._map_max = upper if self._map_max is None else np.maximum(self._map_max, upper)

    def _lift_entities(self, frame: FrameInput) -> Iterable[LiftedEntity]:
        masks = np.asarray(frame.entity_masks)
        if masks.shape == frame.depth_m.shape:
            entities = [
                (int(entity_id), masks == entity_id)
                for entity_id in np.unique(masks)
                if int(entity_id) != 0
            ]
        elif masks.ndim == 3 and masks.shape[1:] == frame.depth_m.shape:
            entities = [(index + 1, mask.astype(bool)) for index, mask in enumerate(masks)]
        else:
            raise ValueError("entity_masks must be HxW labels or NxHxW masks")
        points_world = self._depth_to_world(frame)
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0.0)
        for entity_id, mask in entities:
            selected = np.asarray(mask, dtype=bool) & valid
            yield LiftedEntity(entity_id, selected, points_world[selected], True)

    @staticmethod
    def _depth_to_camera(frame: FrameInput) -> np.ndarray:
        depth = np.asarray(frame.depth_m, dtype=np.float32)
        height, width = depth.shape
        ys, xs = np.indices((height, width), dtype=np.float32)
        return np.stack(
            (
                (xs - frame.intrinsics[0, 2]) * depth / frame.intrinsics[0, 0],
                (ys - frame.intrinsics[1, 2]) * depth / frame.intrinsics[1, 1],
                depth,
            ),
            axis=-1,
        )

    @staticmethod
    def _depth_to_world(frame: FrameInput) -> np.ndarray:
        camera_points = GMMapInstanceBackend._depth_to_camera(frame)
        return (
            camera_points @ frame.world_from_camera[:3, :3].T
            + frame.world_from_camera[:3, 3]
        ).astype(np.float32)

    @staticmethod
    def _validate_frame(frame: FrameInput) -> None:
        depth = np.asarray(frame.depth_m)
        if depth.ndim != 2 or not np.all(np.isfinite(depth)) or np.any(depth < 0.0):
            raise ValueError("depth_m must be a finite non-negative HxW array")
        if np.asarray(frame.rgb).shape[:2] != depth.shape:
            raise ValueError("RGB and depth dimensions differ")
        if np.asarray(frame.intrinsics).shape != (3, 3):
            raise ValueError("intrinsics must be 3x3")
        if np.asarray(frame.world_from_camera).shape != (4, 4):
            raise ValueError("world_from_camera must be 4x4")
