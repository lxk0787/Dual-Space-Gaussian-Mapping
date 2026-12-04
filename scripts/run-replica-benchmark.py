#!/usr/bin/env python3
"""Resumable frozen-input Replica/ScanNet mapping and evaluation."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVI_ROOT = PROJECT_ROOT / "third_party" / "OVI-MAP"
REPLICA_SCENES = [
    "office0", "office1", "office2", "office3", "office4",
    "room0", "room1", "room2",
]
SCANNET_OVI18_SCENES = [
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
]
DATASET_SCENES = {
    "replica": REPLICA_SCENES,
    "scannet_nyu": SCANNET_OVI18_SCENES,
}
DATASET_CACHE_NAMES = {"replica": "replica", "scannet_nyu": "scannet"}
METHODS = {
    "ovi_tsdf": ("ovi_tsdf", "common_surface", "ovi_depth", None),
    "gmmap_common": ("gmmap_instance", "common_surface", "ovi_depth", None),
    "gmmap_ovi_assoc": (
        "gmmap_instance", "common_surface", "ovi_depth", None
    ),
    "gmmap_ovi_lineage": (
        "gmmap_instance", "common_surface", "ovi_depth", None
    ),
    "gmmap_ovi_instance_gmm": (
        "gmmap_instance", "common_surface", "ovi_depth", None
    ),
    "gmmap_full": ("gmmap_instance", "full_gmmap", "ovi_depth", None),
    "gmmap_struct_crop": (
        "gmmap_instance", "common_surface", "gmmap_structure", "cropformer"
    ),
    "gmmap_struct_intersection": (
        "gmmap_instance", "common_surface", "gmmap_structure", "intersection"
    ),
    "gmmap_struct_union": (
        "gmmap_instance", "common_surface", "gmmap_structure", "union"
    ),
    "gmmap_struct_adaptive": (
        "gmmap_instance", "common_surface", "gmmap_structure", "adaptive"
    ),
    "gmmap_struct_confidence": (
        "gmmap_instance", "common_surface", "gmmap_structure", "confidence_gated"
    ),
}
ASSOCIATION_SOURCES = {
    "gmmap_ovi_assoc": "ovi_shadow",
    "gmmap_ovi_lineage": "ovi_label_lineage",
    "gmmap_ovi_instance_gmm": "ovi_label_lineage",
}
STAGE_RANK = {"mapping": 0, "postprocess": 1, "evaluate": 2}
GMMAP_PRESETS = {
    "indoor_locked_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
    },
    "indoor_online_track_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_conflict_anchor_max_target_ratio": 0.50,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_online_track_raw_boundary_constraints": False,
        "gmmap_merge_observations": 0,
    },
    "indoor_online_track_v2": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_conflict_anchor_max_target_ratio": 0.50,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_online_track_raw_boundary_constraints": True,
        "gmmap_merge_observations": 0,
    },
    "indoor_online_anchor_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_conflict_anchor_max_target_ratio": 0.50,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_online_track_raw_boundary_constraints": False,
        "gmmap_merge_observations": 0,
        "gmmap_spatial_anchors": True,
        "gmmap_spatial_anchor_voxel_m": 0.06,
        "gmmap_spatial_anchor_support_sigma": 2.0,
        "gmmap_spatial_anchor_min_points": 4,
        "gmmap_spatial_anchor_min_decode_observations": 2,
        "gmmap_spatial_anchor_max_per_frame": 256,
        "gmmap_spatial_anchor_max_total": 32768,
        "gmmap_spatial_anchor_variance_floor": 1.0e-4,
        "gmmap_spatial_anchor_association_weight": 1.0,
    },
    "indoor_conflict_detail_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_conflict_anchor_max_target_ratio": 0.50,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_online_track_raw_boundary_constraints": False,
        "gmmap_merge_observations": 0,
        "gmmap_spatial_anchors": False,
        "gmmap_conflict_detail": True,
        "gmmap_conflict_detail_min_points": 8,
        "gmmap_conflict_detail_max_children_per_parent": 4,
        "gmmap_conflict_detail_max_components_per_frame": 64,
        "gmmap_conflict_detail_max_total_components": 4096,
        "gmmap_conflict_detail_covariance_floor": 1.0e-4,
        "gmmap_conflict_detail_max_sigma_m": 0.08,
        "gmmap_conflict_detail_min_confirmations": 3,
        "gmmap_conflict_detail_min_instance_observations": 3,
    },
    "indoor_conflict_detail_v2": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_conflict_anchor_max_target_ratio": 0.50,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_online_track_raw_boundary_constraints": False,
        "gmmap_merge_observations": 0,
        "gmmap_spatial_anchors": False,
        "gmmap_conflict_detail": True,
        "gmmap_conflict_detail_min_points": 8,
        "gmmap_conflict_detail_max_children_per_parent": 4,
        "gmmap_conflict_detail_max_components_per_frame": 64,
        "gmmap_conflict_detail_max_total_components": 4096,
        "gmmap_conflict_detail_covariance_floor": 1.0e-4,
        "gmmap_conflict_detail_max_sigma_m": 0.08,
        "gmmap_conflict_detail_min_confirmations": 3,
        "gmmap_conflict_detail_min_instance_observations": 3,
        "gmmap_contested_parent_cannot_link": True,
    },
    "indoor_reversible_partition_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_merge_observations": 0,
        "gmmap_spatial_anchors": False,
        "gmmap_conflict_detail": False,
        "gmmap_reversible_partitions": True,
        "gmmap_partition_min_points": 4,
        "gmmap_partition_activation_observations": 3,
        "gmmap_partition_rollback_contradictions": 3,
        "gmmap_partition_max_children_per_parent": 4,
        "gmmap_partition_max_total_children": 4096,
        "gmmap_partition_covariance_floor": 1.0e-4,
        "gmmap_partition_max_sigma_m": 0.08,
        "gmmap_partition_support_sigma": 2.0,
        "gmmap_partition_association_weight": 1.0,
        "gmmap_partition_decode_min_likelihood": 0.35,
        "gmmap_partition_override_margin": 0.05,
        "gmmap_partition_mode_hellinger_max": 0.35,
        "gmmap_partition_mode_gap_m": 0.04,
        "gmmap_partition_activation_likelihood_ratio": 1.25,
        "gmmap_fusion_confidence_min_support": 0.25,
        "gmmap_fusion_confidence_min_joint": 0.45,
        "gmmap_fusion_confidence_split_joint": 0.55,
        "gmmap_fusion_confidence_split_coverage": 0.70,
        "gmmap_fusion_confidence_boundary_band_pixels": 3,
        "gmmap_fusion_confidence_expansion_support": 0.45,
        "gmmap_fusion_confidence_max_expansion": 1.20,
    },
    # Controlled four-cell reference: identical online association settings,
    # but explicitly no reversible child decoder/association contribution.
    "indoor_reversible_base_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_disable_boundary_conditioned_reuse": False,
        "gmmap_reuse_max_aabb_gap_m": 0.08,
        "gmmap_online_track_stabilization": True,
        "gmmap_online_track_min_positive_frames": 5,
        "gmmap_merge_observations": 0,
        "gmmap_spatial_anchors": False,
        "gmmap_conflict_detail": False,
        "gmmap_reversible_partitions": False,
        "gmmap_fusion_confidence_min_support": 0.25,
        "gmmap_fusion_confidence_min_joint": 0.45,
        "gmmap_fusion_confidence_split_joint": 0.55,
        "gmmap_fusion_confidence_split_coverage": 0.70,
        "gmmap_fusion_confidence_boundary_band_pixels": 3,
        "gmmap_fusion_confidence_expansion_support": 0.45,
        "gmmap_fusion_confidence_max_expansion": 1.20,
    },
    # Identity is selected from bounded causal geometric observations.  Child
    # modes are decode-only, so this is a clean successor to the v1 partition.
    "indoor_track_first_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_online_track_stabilization": False,
        "gmmap_track_first": True,
        "gmmap_track_first_window": 5,
        "gmmap_track_first_component_weight": 0.35,
        "gmmap_track_first_reprojection_weight": 0.35,
        "gmmap_track_first_native_weight": 0.20,
        "gmmap_track_first_aabb_weight": 0.10,
        "gmmap_track_first_minimum_cues": 2,
        "gmmap_track_first_strong_reprojection": 0.50,
        "gmmap_track_first_aabb_gap_m": 0.08,
        "gmmap_spatial_anchors": False,
        "gmmap_reversible_partitions": False,
    },
    "indoor_track_first_partition_v1": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_online_track_stabilization": False,
        "gmmap_track_first": True,
        "gmmap_track_first_window": 5,
        "gmmap_track_first_component_weight": 0.35,
        "gmmap_track_first_reprojection_weight": 0.35,
        "gmmap_track_first_native_weight": 0.20,
        "gmmap_track_first_aabb_weight": 0.10,
        "gmmap_track_first_minimum_cues": 2,
        "gmmap_track_first_strong_reprojection": 0.50,
        "gmmap_track_first_aabb_gap_m": 0.08,
        "gmmap_spatial_anchors": False,
        "gmmap_reversible_partitions": True,
        "gmmap_partition_min_points": 4,
        "gmmap_partition_activation_observations": 3,
        "gmmap_partition_rollback_contradictions": 3,
        "gmmap_partition_max_children_per_parent": 4,
        "gmmap_partition_max_total_children": 4096,
        "gmmap_partition_covariance_floor": 1.0e-4,
        "gmmap_partition_max_sigma_m": 0.08,
        "gmmap_partition_support_sigma": 2.0,
        "gmmap_partition_decode_min_likelihood": 0.35,
        "gmmap_partition_override_margin": 0.05,
        "gmmap_partition_mode_hellinger_max": 0.35,
        "gmmap_partition_mode_gap_m": 0.04,
        "gmmap_partition_activation_likelihood_ratio": 1.25,
    },
    # True bounded observation memory: tentative tracks are reprojected from
    # their own posed RGB-D surfaces, globally assigned, then committed only
    # after multi-frame consensus.  All v1 presets above remain reproducible.
    "indoor_track_first_history_v3": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_online_track_stabilization": False,
        "gmmap_track_first": True,
        "gmmap_track_first_window": 5,
        "gmmap_track_first_component_weight": 0.35,
        "gmmap_track_first_reprojection_weight": 0.35,
        "gmmap_track_first_native_weight": 0.20,
        "gmmap_track_first_aabb_weight": 0.10,
        "gmmap_track_first_minimum_cues": 2,
        "gmmap_track_first_strong_reprojection": 0.50,
        "gmmap_track_first_aabb_gap_m": 0.08,
        "gmmap_track_first_observation_history": True,
        "gmmap_track_first_min_confirmed_observations": 3,
        "gmmap_track_first_tentative_max_age": 10,
        "gmmap_track_first_commit_consensus_ratio": 0.60,
        "gmmap_track_first_history_points": 256,
        "gmmap_track_first_depth_tolerance_m": 0.05,
        "gmmap_track_first_depth_tolerance_relative": 0.02,
        "gmmap_spatial_anchors": False,
        "gmmap_reversible_partitions": False,
    },
    "indoor_track_first_history_partition_v3": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_online_track_stabilization": False,
        "gmmap_track_first": True,
        "gmmap_track_first_window": 5,
        "gmmap_track_first_component_weight": 0.35,
        "gmmap_track_first_reprojection_weight": 0.35,
        "gmmap_track_first_native_weight": 0.20,
        "gmmap_track_first_aabb_weight": 0.10,
        "gmmap_track_first_minimum_cues": 2,
        "gmmap_track_first_strong_reprojection": 0.50,
        "gmmap_track_first_aabb_gap_m": 0.08,
        "gmmap_track_first_observation_history": True,
        "gmmap_track_first_min_confirmed_observations": 3,
        "gmmap_track_first_tentative_max_age": 10,
        "gmmap_track_first_commit_consensus_ratio": 0.60,
        "gmmap_track_first_history_points": 256,
        "gmmap_track_first_depth_tolerance_m": 0.05,
        "gmmap_track_first_depth_tolerance_relative": 0.02,
        "gmmap_spatial_anchors": False,
        "gmmap_reversible_partitions": True,
        "gmmap_partition_min_points": 4,
        "gmmap_partition_activation_observations": 3,
        "gmmap_partition_rollback_contradictions": 3,
        "gmmap_partition_max_children_per_parent": 4,
        "gmmap_partition_max_total_children": 4096,
        "gmmap_partition_covariance_floor": 1.0e-4,
        "gmmap_partition_max_sigma_m": 0.08,
        "gmmap_partition_support_sigma": 2.0,
        "gmmap_partition_decode_min_likelihood": 0.35,
        "gmmap_partition_override_margin": 0.05,
        "gmmap_partition_mode_hellinger_max": 0.35,
        "gmmap_partition_mode_gap_m": 0.04,
        "gmmap_partition_activation_likelihood_ratio": 1.25,
        "gmmap_partition_world_reparent": True,
    },
    # D4/E4 repair the structural failure modes exposed by the frozen v3 gate:
    # symmetric projected coverage, persistent bounded object support, typed
    # same-frame constraints, miss-based retirement and no native-label
    # feedback into identity.
    "indoor_track_first_robust_v4": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_online_track_stabilization": False,
        "gmmap_track_first": True,
        "gmmap_track_first_window": 5,
        "gmmap_track_first_component_weight": 0.45,
        "gmmap_track_first_reprojection_weight": 0.45,
        "gmmap_track_first_native_weight": 0.0,
        "gmmap_track_first_aabb_weight": 0.10,
        "gmmap_track_first_minimum_cues": 1,
        "gmmap_track_first_strong_reprojection": 0.50,
        "gmmap_track_first_aabb_gap_m": 0.08,
        "gmmap_track_first_observation_history": True,
        "gmmap_track_first_robust_history": True,
        "gmmap_track_first_min_confirmed_observations": 3,
        "gmmap_track_first_tentative_max_age": 10,
        "gmmap_track_first_tentative_max_misses": 10,
        "gmmap_track_first_commit_consensus_ratio": 0.60,
        "gmmap_track_first_history_points": 256,
        "gmmap_track_first_support_points_total": 2048,
        "gmmap_track_first_support_voxel_m": 0.04,
        "gmmap_track_first_projection_splat_radius_px": 2,
        "gmmap_track_first_projection_min_support": 16,
        "gmmap_track_first_depth_tolerance_m": 0.05,
        "gmmap_track_first_depth_tolerance_relative": 0.02,
        "gmmap_spatial_anchors": False,
        "gmmap_reversible_partitions": False,
    },
    "indoor_track_first_robust_partition_v4": {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
        "gmmap_online_track_stabilization": False,
        "gmmap_track_first": True,
        "gmmap_track_first_window": 5,
        "gmmap_track_first_component_weight": 0.45,
        "gmmap_track_first_reprojection_weight": 0.45,
        "gmmap_track_first_native_weight": 0.0,
        "gmmap_track_first_aabb_weight": 0.10,
        "gmmap_track_first_minimum_cues": 1,
        "gmmap_track_first_strong_reprojection": 0.50,
        "gmmap_track_first_aabb_gap_m": 0.08,
        "gmmap_track_first_observation_history": True,
        "gmmap_track_first_robust_history": True,
        "gmmap_track_first_min_confirmed_observations": 3,
        "gmmap_track_first_tentative_max_age": 10,
        "gmmap_track_first_tentative_max_misses": 10,
        "gmmap_track_first_commit_consensus_ratio": 0.60,
        "gmmap_track_first_history_points": 256,
        "gmmap_track_first_support_points_total": 2048,
        "gmmap_track_first_support_voxel_m": 0.04,
        "gmmap_track_first_projection_splat_radius_px": 2,
        "gmmap_track_first_projection_min_support": 16,
        "gmmap_track_first_depth_tolerance_m": 0.05,
        "gmmap_track_first_depth_tolerance_relative": 0.02,
        "gmmap_spatial_anchors": False,
        "gmmap_reversible_partitions": True,
        "gmmap_partition_min_points": 4,
        "gmmap_partition_activation_observations": 3,
        "gmmap_partition_rollback_contradictions": 3,
        "gmmap_partition_max_children_per_parent": 4,
        "gmmap_partition_max_total_children": 4096,
        "gmmap_partition_covariance_floor": 1.0e-4,
        "gmmap_partition_max_sigma_m": 0.08,
        "gmmap_partition_support_sigma": 2.0,
        "gmmap_partition_decode_min_likelihood": 0.35,
        "gmmap_partition_override_margin": 0.05,
        "gmmap_partition_mode_hellinger_max": 0.35,
        "gmmap_partition_mode_gap_m": 0.04,
        "gmmap_partition_activation_likelihood_ratio": 1.25,
        "gmmap_partition_world_reparent": True,
    },
}

GMMAP_PRESETS["indoor_track_first_consensus_v5"] = {
    **GMMAP_PRESETS["indoor_track_first_robust_v4"],
    "gmmap_track_first_assignment_threshold": 0.18,
    "gmmap_track_first_group_source_observations": True,
}
GMMAP_PRESETS["indoor_track_first_consensus_partition_v5"] = {
    **GMMAP_PRESETS["indoor_track_first_robust_partition_v4"],
    "gmmap_track_first_assignment_threshold": 0.18,
    "gmmap_track_first_group_source_observations": True,
}
GMMAP_PRESETS["indoor_track_first_committed_prior_v6"] = {
    **GMMAP_PRESETS["indoor_track_first_consensus_v5"],
    "gmmap_track_first_component_weight": 0.375,
    "gmmap_track_first_reprojection_weight": 0.375,
    "gmmap_track_first_native_weight": 0.15,
    "gmmap_track_first_aabb_weight": 0.10,
}
GMMAP_PRESETS["indoor_track_first_committed_prior_partition_v6"] = {
    **GMMAP_PRESETS["indoor_track_first_consensus_partition_v5"],
    "gmmap_track_first_component_weight": 0.375,
    "gmmap_track_first_reprojection_weight": 0.375,
    "gmmap_track_first_native_weight": 0.15,
    "gmmap_track_first_aabb_weight": 0.10,
}
GMMAP_PRESETS["indoor_track_first_continuity_guard_v7"] = {
    **GMMAP_PRESETS["indoor_track_first_committed_prior_v6"],
    "gmmap_track_first_native_continuity_guard": True,
}
GMMAP_PRESETS["indoor_track_first_continuity_guard_partition_v7"] = {
    **GMMAP_PRESETS["indoor_track_first_committed_prior_partition_v6"],
    "gmmap_track_first_native_continuity_guard": True,
}
GMMAP_PRESETS["indoor_track_first_visibility_cascade_v8"] = {
    **GMMAP_PRESETS["indoor_track_first_continuity_guard_v7"],
    "gmmap_track_first_confirmed_match_cascade": True,
    "gmmap_track_first_visibility_conditioned_affinity": True,
    "gmmap_track_first_visible_contradiction_gate": True,
    "gmmap_track_first_visible_contradiction_min_fraction": 0.10,
    "gmmap_track_first_visible_contradiction_max_overlap": 0.02,
    "gmmap_track_first_visible_contradiction_min_depth_consistency": 0.50,
}
GMMAP_PRESETS["indoor_track_first_visibility_cascade_partition_v8"] = {
    **GMMAP_PRESETS["indoor_track_first_continuity_guard_partition_v7"],
    "gmmap_track_first_confirmed_match_cascade": True,
    "gmmap_track_first_visibility_conditioned_affinity": True,
    "gmmap_track_first_visible_contradiction_gate": True,
    "gmmap_track_first_visible_contradiction_min_fraction": 0.10,
    "gmmap_track_first_visible_contradiction_max_overlap": 0.02,
    "gmmap_track_first_visible_contradiction_min_depth_consistency": 0.50,
}
GMMAP_PRESETS["indoor_track_first_consensus_alias_v9"] = {
    **GMMAP_PRESETS["indoor_track_first_visibility_cascade_v8"],
    "gmmap_track_first_retired_tentative_alias": True,
}
GMMAP_PRESETS["indoor_track_first_consensus_alias_partition_v9"] = {
    **GMMAP_PRESETS["indoor_track_first_visibility_cascade_partition_v8"],
    "gmmap_track_first_retired_tentative_alias": True,
}
GMMAP_PRESETS["indoor_responsibility_ot_v10"] = {
    **GMMAP_PRESETS["indoor_track_first_consensus_alias_v9"],
    "gmmap_reversible_partitions": False,
    "gmmap_spatial_anchors": False,
    "gmmap_conflict_detail": False,
    "gmmap_responsibility_field": True,
    "gmmap_responsibility_maximum_instances": 4,
    "gmmap_responsibility_minimum_points": 16,
    "gmmap_responsibility_minimum_views": 3,
    "gmmap_responsibility_minimum_depth_consistency": 0.70,
    "gmmap_responsibility_entropy_gate": 0.45,
    "gmmap_responsibility_minimum_separation": 1.0,
    "gmmap_responsibility_activation_log_bayes_factor": 6.0,
    "gmmap_responsibility_split_log_bayes_factor": 14.0,
    "gmmap_responsibility_split_separation": 2.5,
    "gmmap_responsibility_rollback_contradictions": 3,
    "gmmap_responsibility_ridge": 1.0e-3,
    "gmmap_responsibility_maximum_linear_norm": 6.0,
    "gmmap_responsibility_decode_temperature": 1.0,
    "gmmap_responsibility_execute_splits": True,
    "gmmap_responsibility_split_covariance_floor": 1.0e-4,
    "gmmap_responsibility_split_max_sigma_m": 0.08,
    "gmmap_responsibility_split_max_per_frame": 32,
    "gmmap_responsibility_split_max_total": 2048,
    "gmmap_track_first_sparse_transport": True,
    "gmmap_track_first_transport_temperature": 0.05,
    "gmmap_track_first_transport_iterations": 40,
    "gmmap_track_first_projection_cuda": True,
    "async_artifact_writes": True,
    "gmmap_reuse_raycast_likelihoods": True,
}
GMMAP_PRESETS["indoor_ovi_association_responsibility_v1"] = {
    **GMMAP_PRESETS["indoor_responsibility_ot_v10"],
    # OVI owns category-agnostic online identity.  TrackFirst/OT and native
    # object merges are therefore disabled; the continuous responsibility field
    # remains decode-only inside contested occupied Gaussians.
    "gmmap_track_first": False,
    "gmmap_track_first_sparse_transport": False,
    "gmmap_track_first_projection_cuda": False,
    "gmmap_online_track_stabilization": False,
    "gmmap_merge_observations": 0,
}
GMMAP_PRESETS["indoor_ovi_label_lineage_v2"] = {
    **GMMAP_PRESETS["indoor_ovi_association_responsibility_v1"],
    # OVI LabelVoxel reserves 40 label-vote slots.  Mirroring that capacity
    # would erase the compression control, so this predeclared sparse budget
    # doubles v10's top-4 to admit several local lineages while remaining 5x
    # smaller than the dense LabelVoxel capacity.
    "gmmap_top_k": 8,
    "gmmap_graph_iterations": 0,
}
GMMAP_PRESETS["indoor_ovi_label_lineage_local_modes_v3"] = {
    **GMMAP_PRESETS["indoor_ovi_label_lineage_v2"],
    # OVI supplies trusted identity.  Every sufficiently supported large
    # parent accumulates label-local moments, and the deterministic tentative
    # decoder is allowed before the autonomous multi-view identity gate.
    "gmmap_responsibility_maximum_instances": 8,
    "gmmap_responsibility_decode_tentative": True,
}
GMMAP_PRESETS["indoor_ovi_label_lineage_conservative_modes_v4"] = {
    **GMMAP_PRESETS["indoor_ovi_label_lineage_local_modes_v3"],
    # Tentative spatial decode is meaningful only as competition between
    # multiple persistent local supports.  A single local observation must not
    # overwrite an entire parent Gaussian's native top-1 label.
    "gmmap_responsibility_tentative_minimum_modes": 2,
    "gmmap_responsibility_tentative_minimum_views": 2,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_v1"] = {
    **GMMAP_PRESETS["indoor_ovi_label_lineage_v2"],
    # OVI owns the complete online instance identity. Stable superpoint
    # lineages are fitted only inside their currently resolved object, making
    # cross-instance Gaussian fusion structurally impossible.
    "gmmap_identity_conditioned_lineage_gmm": True,
    "gmmap_responsibility_field": False,
    "gmmap_responsibility_execute_splits": False,
    "gmmap_responsibility_decode_tentative": False,
    "gmmap_reversible_partitions": False,
    "gmmap_spatial_anchors": False,
    "gmmap_conflict_detail": False,
    "gmmap_track_first": False,
    "gmmap_online_track_stabilization": False,
    "gmmap_graph_iterations": 0,
    "gmmap_lineage_gmm_coreset_voxel_m": 0.01,
    "gmmap_lineage_gmm_component_budget": 2048,
    "gmmap_lineage_gmm_covariance_floor_m": 0.01,
    "gmmap_lineage_gmm_support_sigma": 3.0,
    "gmmap_lineage_gmm_minimum_points_per_component": 8,
    "gmmap_lineage_gmm_split_refinement_steps": 3,
    "gmmap_lineage_gmm_size_exponent": 0.5,
    "gmmap_lineage_gmm_candidate_components": 2048,
    "gmmap_lineage_gmm_chunk_size": 2048,
    "gmmap_lineage_gmm_workers": -1,
    "gmmap_preserve_ovi_semantic_raycast": True,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_surface_v2"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_v1"],
    # Development diagnosis: v1's causal lifted-depth coreset retained OVI
    # identity but fragmented at depth-to-final-mesh transfer. Compact the
    # frozen final OVI-labeled common surface before the same GMM-2048 fit.
    "gmmap_final_ovi_surface_compaction": True,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_surface_v3"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_surface_v2"],
    # The resolved launcher parameters are intentionally identical to v2.
    # v3 is pinned to the OVI source revision whose point-label query exactly
    # matches MeshLabelIntegrator: 0.1 frame-count threshold and no additional
    # LabelVoxel-confidence gate.  A distinct preset keeps old v2 runs
    # auditable instead of silently changing their meaning.
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_surface_v4"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_surface_v3"],
    # Launcher parameters stay frozen.  The pinned integration revision makes
    # final compaction fit the exact surface vertices, matching the strict
    # oracle instead of fitting unweighted 1 cm cell centroids.
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_online_stable_v1"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_v1"],
    # Causal representation test: consume the current integrated LabelVoxel
    # superpoint surface only after a three-frame stable assignment, retain
    # reversible lineage-local 1 cm cells, and materialize a compact GMM every
    # 50 selected frames.  Final OVI surface replacement is forbidden.
    "gmmap_final_ovi_surface_compaction": False,
    "gmmap_online_ovi_surface_gmm": True,
    "gmmap_online_ovi_surface_min_stable_frames": 3,
    "gmmap_online_ovi_surface_fit_interval": 50,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v2"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_v1"],
    # True causal online representation: every selected frame updates
    # lineage-local sufficient statistics and publishes an immutable GMM.
    # OVI's own frame-count validity can withdraw/reactivate support without
    # replaying RGB-D.  There is no periodic whole-scene hierarchy refit.
    "gmmap_final_ovi_surface_compaction": False,
    "gmmap_online_ovi_surface_gmm": True,
    "gmmap_online_ovi_surface_incremental": True,
    "gmmap_online_ovi_surface_validity_threshold": 0.1,
    "gmmap_lineage_gmm_effective_view_cap": 8,
    "gmmap_lineage_gmm_incremental_model_voxel_m": 0.04,
    "gmmap_lineage_gmm_budget_rebalance_interval": 10,
    "gmmap_lineage_gmm_budget_maintenance_operations": 16,
    "gmmap_lineage_gmm_budget_fill_updates": 0,
    "gmmap_lineage_gmm_boundary_oriented_splits": False,
    "gmmap_lineage_gmm_boundary_hard_assignments": False,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v3"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v2"],
    # v3 keeps OVI as the complete identity/semantic owner.  The existing
    # three-frame setting now gates publication using actual observed surface
    # views (occlusion-aware and reversible), and the existing three split
    # refinement steps are also applied by the incremental mixture. Sixteen
    # queried surface points is the frozen structural minimum borrowed from
    # v10's projection-support gate, not tuned on a scene aggregate.
    "gmmap_online_ovi_surface_causal_commit": True,
    "gmmap_online_ovi_surface_min_observed_points": 16,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v4"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v3"],
    # A model-cell shared by several current OVI identities is filtered only
    # when independent-view support has a unique 75% winner. Ambiguous top-2
    # boundaries remain reversible. The ratio reuses the frozen v10 consensus
    # gate and was selected on office0 only.
    "gmmap_lineage_gmm_conflict_consensus_ratio": 0.75,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v4_fast"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v4"],
    # Performance-equivalent ingestion: LabelVoxel and the raw sufficient
    # statistics share the exact 1 cm grid, so query each occupied cell once.
    "gmmap_online_ovi_surface_cell_query": True,
    "gmmap_online_ovi_surface_query_threads": 10,
    "gmmap_parallel_ovi_gmmap_integration": True,
    "gmmap_lineage_gmm_minimum_cell_views": 1,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v5"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v4_fast"],
    # Geometry is published only after two independent views, following the
    # active-window consensus/reprojection principle without changing OVI ID.
    "gmmap_lineage_gmm_minimum_cell_views": 2,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v6"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v4_fast"],
    # Cross-view evidence is required only where two object identities claim
    # the same 4 cm model cell. Unique support (especially small/thin objects)
    # remains causal after one view. Raw 1 cm cells are redundant because the
    # 4 cm lineage cells already retain exact count/first/second moments.
    "gmmap_lineage_gmm_minimum_cell_views": 2,
    "gmmap_lineage_gmm_minimum_cell_views_conflicts_only": True,
    "gmmap_lineage_gmm_drop_raw_cells": True,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v7"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v4_fast"],
    # Accepted performance path: preserve v4's complete causal support and
    # local .75 conflict consensus, while retaining only the exact 4 cm
    # lineage moments used by the continuously published mixture.
    "gmmap_lineage_gmm_minimum_cell_views": 1,
    "gmmap_lineage_gmm_minimum_cell_views_conflicts_only": False,
    "gmmap_lineage_gmm_drop_raw_cells": True,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v8_boundary"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v7"],
    # Development-only topology condition.  A persistent CropFormer boundary
    # is a reversible negative coreset that constrains object-local GMM merge;
    # native occupied/free geometry continues to integrate complete depth.
    "gmmap_lineage_gmm_boundary_topology": True,
    "gmmap_lineage_gmm_boundary_voxel_m": 0.04,
    "gmmap_lineage_gmm_boundary_radius_m": 0.06,
    "gmmap_lineage_gmm_boundary_minimum_views": 2,
    "gmmap_lineage_gmm_boundary_window_frames": 10,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v9_oriented_boundary"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v8_boundary"],
    # A sign-invariant local cut plane distinguishes a true crossing from a
    # segment travelling alongside a visual seam.  The finite Ward penalty
    # preserves the exact global/per-object component budget instead of
    # forcing boundary-created components to steal capacity from other objects.
    "gmmap_lineage_gmm_boundary_oriented_planes": True,
    "gmmap_lineage_gmm_boundary_orientation_consistency": 0.70,
    "gmmap_lineage_gmm_boundary_plane_side_epsilon_m": 0.01,
    "gmmap_lineage_gmm_boundary_crossing_penalty": 3.0,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v10_budgeted_boundary"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v9_oriented_boundary"],
    # Reach the declared 2048-component allocation within the 50 selected
    # office0 development frames.  The scheduler raises work only by the
    # deterministic deficit/deadline amount and never changes the budget.
    "gmmap_lineage_gmm_budget_fill_updates": 50,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v11_boundary_split"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v10_budgeted_boundary"],
    # Allocate new detail modes along persistent, finite CropFormer cut planes
    # before falling back to an unconstrained PCA split.
    "gmmap_lineage_gmm_boundary_oriented_splits": True,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v10_budgeted_boundary"],
    # Preserve v8's topology-safe birth/assignment, but allow the exact Ward
    # budget solver to cross only the weakest plane when no legal merge can
    # satisfy the declared per-object/global allocation.
    "gmmap_lineage_gmm_boundary_hard_assignments": True,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v23_prompt_ensemble"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ],
    # Same selected views and same SigLIP image queries as OVI/v12.  A generic
    # indoor text ensemble may replace the bare-label hypothesis only when its
    # top score and runner-up margin both improve.  No class/scene special case
    # and no GT signal enters this gate.
    "semantic_text_prompt_policy": "indoor_confidence_gate",
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v24_fractional_responsibility"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v23_prompt_ensemble"
    ],
    # A contested surface cell carries one conserved unit of geometric mass.
    # Its bounded top-K object posterior is derived from independent-view
    # counts and remains reversible through the lineage resolver.
    "gmmap_lineage_gmm_conflict_fractional_responsibility": True,
    "gmmap_lineage_gmm_conflict_responsibility_power": 1.0,
    "gmmap_lineage_gmm_conflict_minimum_probability": 0.0,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v24_fractional_responsibility"
    ],
    # Decode the joint geometric/identity evidence carried by each local mode.
    # The scalar is mean categorical responsibility, not object area, so a
    # large Gaussian receives no automatic prior over a nearby thin object.
    "gmmap_lineage_gmm_component_weight_mode": "responsibility_confidence",
    "gmmap_lineage_gmm_decode_score_mode": "occupancy_support",
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v26_responsibility_max"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder"
    ],
    # q_k is a component-local categorical confidence rather than a normalized
    # within-object mixture mass.  Max aggregation implements the documented
    # component decision without rewarding duplicate/overlapping modes.
    "gmmap_lineage_gmm_decode_score_mode": "max_occupancy_support",
}
GMMAP_PRESETS['three_branch_indoor_v1'] = {
    **GMMAP_PRESETS['indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder'],
    'gmmap_lineage_gmm_decode_score_mode': 'unified_responsibility',
}
GMMAP_PRESETS['three_branch_shape_merge_dev_v1'] = {
    **GMMAP_PRESETS['three_branch_indoor_v1'],
    # Single-factor development candidate. Not the accepted indoor default.
    'gmmap_lineage_gmm_shape_merge_weight': 0.25,
}
GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v8_boundary_radseg"] = {
    **GMMAP_PRESETS["indoor_ovi_instance_gmm_2048_incremental_v8_boundary"],
    # Cross-frontend hybrid. The runner still requires an explicit cache root;
    # the preset only freezes the sparse low-dimensional decoder parameters.
    "gmmap_sparse_semantic_voxel_m": 0.04,
    "gmmap_sparse_semantic_minimum_confidence": 0.25,
    "gmmap_sparse_semantic_minimum_views": 2,
    "gmmap_sparse_semantic_maximum_modes_per_object_class": 8,
    "gmmap_sparse_semantic_override_minimum_score": 0.55,
    "gmmap_sparse_semantic_override_margin": 0.15,
    "gmmap_sparse_semantic_boundary_band_px": 3,
    "gmmap_sparse_semantic_small_region_pixels": 5000,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v13_boundary_semantic_bayes"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ],
    # Cross-frontend semantic condition: retain v12 geometry/identity exactly,
    # but compare confidence-weighted local RADSeg mixture evidence against the
    # unchanged OVI object-level SigLIP class before permitting an override.
    "gmmap_sparse_semantic_voxel_m": 0.04,
    "gmmap_sparse_semantic_minimum_confidence": 0.25,
    "gmmap_sparse_semantic_minimum_views": 2,
    "gmmap_sparse_semantic_maximum_modes_per_object_class": 8,
    "gmmap_sparse_semantic_override_minimum_score": 0.55,
    "gmmap_sparse_semantic_override_margin": 0.15,
    "gmmap_sparse_semantic_decode_policy": "confidence_bayes",
    "gmmap_sparse_semantic_override_minimum_posterior": 0.50,
    "gmmap_sparse_semantic_override_bayes_factor": 5.0,
    "gmmap_sparse_semantic_boundary_band_px": 3,
    "gmmap_sparse_semantic_small_region_pixels": 5000,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v14_reversible_merge_audit"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ],
    # OVI remains the online identity proposal and semantic frontend.  GMMap's
    # bounded top-K reverse responsibility only audits persistent OVI merges;
    # no RADSeg cache or per-Gaussian language feature is used.
    "gmmap_gaussian_instance_trace": True,
    "gmmap_gaussian_instance_trace_window": 5,
    "gmmap_gaussian_instance_trace_maximum_instances": 4,
    "gmmap_gaussian_instance_trace_max_points_per_entity": 512,
    "gmmap_ovi_merge_auditor": True,
    "gmmap_ovi_merge_auditor_minimum_confirmations": 3,
    "gmmap_ovi_merge_auditor_rollback_contradictions": 3,
    "gmmap_ovi_merge_auditor_window": 10,
    "gmmap_ovi_merge_auditor_minimum_bhattacharyya": 0.15,
    "gmmap_ovi_merge_auditor_minimum_rgb_contrast": 0.08,
    "gmmap_ovi_merge_auditor_minimum_depth_jump_m": 0.03,
    "gmmap_ovi_merge_auditor_minimum_aabb_gap_m": 0.03,
    "gmmap_ovi_merge_auditor_minimum_trace_overlap": 0.02,
    "gmmap_ovi_merge_auditor_maximum_children": 256,
    "gmmap_ovi_merge_auditor_maximum_pairs": 4096,
    "gmmap_ovi_merge_auditor_maximum_points_per_observation": 512,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v15_cropformer_cannot_link"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v14_reversible_merge_audit"
    ],
    # Persistent independent CropFormer entities are already a categorical
    # boundary observation.  Shared high-entropy Gaussian support plus 3-D
    # separability and three independent views remain mandatory.
    "gmmap_ovi_merge_auditor_allow_cropformer_only_boundary": True,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v16_two_view_cannot_link"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v15_cropformer_cannot_link"
    ],
    "gmmap_ovi_merge_auditor_minimum_confirmations": 2,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v17_split_state_transfer"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v16_two_view_cannot_link"
    ],
    "gmmap_ovi_merge_auditor_transfer_object_history": True,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v18_root_partition"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v17_split_state_transfer"
    ],
    # Algorithm-only revision: audit current authoritative OVI roots, carry a
    # cannot-link through reversible superpoint aliases, and allocate one child
    # per compatible graph partition instead of one child per raw lineage.
    # No numerical gate or frontend parameter changes from v17.
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v18_root_partition"
    ],
    "gmmap_ovi_merge_auditor_minimum_reconnect_support": 0.08,
    "gmmap_ovi_merge_auditor_minimum_reconnect_margin": 0.05,
    # A genuinely new child must acquire its own unchanged OVI view/SigLIP
    # evidence. Copying the parent's semantic prior mislabeled the office0
    # detached cloth support as sofa in v17/v18. A reconnect uses the target
    # object's existing object-level semantic history without a new query.
    "gmmap_ovi_merge_auditor_transfer_object_history": False,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v20_fine_reprojection"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect"
    ],
    # FindAnything-style fine-preserving proposal partition, but projected
    # GMMap IDs are audit metadata only: every part is re-associated by OVI.
    "gmmap_fine_segment_reprojection": True,
    "gmmap_fine_reprojection_minimum_prior_coverage": 0.80,
    "gmmap_fine_reprojection_maximum_prior_area_ratio": 1.20,
    "gmmap_fine_reprojection_minimum_part_pixels": 100,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v21_multi_prior_reprojection"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v20_fine_reprojection"
    ],
    # Strict instance AP penalizes FindAnything-style semantic
    # over-segmentation. Split only when one current entity jointly encloses
    # at least two independently published prior object supports.
    "gmmap_fine_reprojection_minimum_distinct_prior_parts": 2,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v22a_fine_coreset"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ],
    # Representation-only failure-set ablation.  A 2 cm sufficient-statistic
    # grid preserves thin/local surface modes before the same adaptive 2048
    # Gaussian budget is applied; it does not impose a fixed Gaussian size.
    "gmmap_lineage_gmm_incremental_model_voxel_m": 0.02,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v22b_small_mode_capacity"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ],
    # Permit an object with only eight 4 cm surface cells to use two modes.
    # The global component budget and all OVI inputs remain unchanged.
    "gmmap_lineage_gmm_minimum_points_per_component": 4,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v22c_fine_small_modes"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v22a_fine_coreset"
    ],
    "gmmap_lineage_gmm_minimum_points_per_component": 4,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v22d_fair_fine_modes"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v22c_fine_small_modes"
    ],
    # Sub-linear allocation is an object-fairness prior: component capacity
    # grows with surface area, but large walls cannot starve compact objects.
    "gmmap_lineage_gmm_size_exponent": 0.35,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v18_root_partition"
    ],
    "gmmap_ovi_merge_auditor_minimum_reconnect_support": 0.08,
    "gmmap_ovi_merge_auditor_minimum_reconnect_margin": 0.05,
    # A genuinely new child must acquire its own unchanged OVI view/SigLIP
    # evidence. Copying the parent's semantic prior mislabeled the office0
    # detached cloth support as sofa in v17/v18. A reconnect uses the target
    # object's existing object-level semantic history without a new query.
    "gmmap_ovi_merge_auditor_transfer_object_history": False,
}
GMMAP_PRESETS[
    "indoor_ovi_instance_gmm_2048_incremental_v18_root_partition"
] = {
    **GMMAP_PRESETS[
        "indoor_ovi_instance_gmm_2048_incremental_v17_split_state_transfer"
    ],
    # Algorithm-only revision: audit current authoritative OVI roots, carry a
    # cannot-link through reversible superpoint aliases, and allocate one child
    # per compatible graph partition instead of one child per raw lineage.
    # No numerical gate or frontend parameter changes from v17.
}


def gpu_state(index):
    output = subprocess.check_output(
        [
            "nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if int(fields[0]) == index:
            return {
                "index": index,
                "name": fields[1],
                "memory_used_mib": int(fields[2]),
                "memory_total_mib": int(fields[3]),
                "utilization_percent": int(fields[4]),
            }
    raise ValueError("GPU {} is not visible to nvidia-smi".format(index))


def cuda_execution_probe(environment):
    """Verify that the frozen PyTorch binary can execute on the selected GPU."""
    probe = (
        "import json, torch; "
        "x=torch.ones((16,16),device='cuda'); "
        "y=x@x; torch.cuda.synchronize(); "
        "print(json.dumps({'torch':torch.__version__,"
        "'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),"
        "'capability':list(torch.cuda.get_device_capability(0)),"
        "'compiled_arches':torch.cuda.get_arch_list(),"
        "'checksum':float(y.sum().item())}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT),
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "selected GPU cannot execute the frozen PyTorch CUDA binary: {}".format(
                completed.stderr.strip()
            )
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def run_logged(command, log_path, environment, dry_run):
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def locate_one(directory, patterns):
    matches = []
    for pattern in patterns:
        matches.extend(directory.glob(pattern))
    matches = sorted(set(matches))
    if len(matches) != 1:
        raise RuntimeError(
            "expected exactly one of {} in {}, found {}".format(
                patterns, directory, [str(path) for path in matches]
            )
        )
    return matches[0]


def validate_frozen_cache(
    mask_directory,
    geometry_directory,
    start,
    end,
    step,
    require_depth=True,
):
    """Validate the exact selected-frame cache for either indoor dataset."""
    expected = list(range(start, end, step))
    failures = []
    manifests = [(mask_directory / "cropformer_manifest.json", "cropformer")]
    if require_depth:
        manifests.append(
            (geometry_directory / "depth_segments_manifest.json", "depth")
        )
    loaded = {}
    for path, name in manifests:
        if not path.is_file():
            failures.append("missing {} manifest: {}".format(name, path))
            continue
        try:
            with path.open() as source:
                loaded[name] = json.load(source)
        except (OSError, ValueError) as error:
            failures.append("invalid {} manifest {}: {!r}".format(name, path, error))
    cropformer = loaded.get("cropformer")
    if cropformer is not None:
        if [cropformer.get(key) for key in ("start", "end", "step")] != [
            start, end, step
        ]:
            failures.append(
                "CropFormer frame protocol does not match selected frame range"
            )
        crop_ids = []
        for record in cropformer.get("records", []):
            stem = Path(record.get("output", "")).stem
            digits = "".join(character for character in stem if character.isdigit())
            if not digits or not Path(record.get("output", "")).is_file():
                failures.append("invalid CropFormer record: {}".format(record))
                break
            crop_ids.append(int(digits))
        if crop_ids != expected:
            failures.append("CropFormer cache does not contain selected frame IDs")
    depth = loaded.get("depth")
    if depth is not None:
        if [depth.get(key) for key in ("start", "end", "step")] != [
            start, end, step
        ]:
            failures.append("depth frame protocol does not match selected frame range")
        depth_records = depth.get("records", [])
        depth_ids = [record.get("frame_id") for record in depth_records]
        if depth_ids != expected:
            failures.append("depth cache manifest does not cover the selected frame IDs")
        for record in depth_records:
            if record.get("status") == "success":
                if not Path(record.get("file", "")).is_file():
                    failures.append("depth cache record has no mask: {}".format(record))
                    break
            elif record.get("status") != "skipped_invalid_pose":
                failures.append("invalid depth cache record: {}".format(record))
                break
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=tuple(DATASET_SCENES), default="replica",
        help="frozen indoor protocol frontend",
    )
    parser.add_argument("--data-root", default="/data/Replica")
    parser.add_argument("--cache-root", default="/data/ovi_cache")
    parser.add_argument("--gt-root", default="/data/ovi_cache/gt/replica")
    parser.add_argument("--runs-root", default="/runs/replica-controlled")
    parser.add_argument("--scenes", default="office0,room0")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--methods", default="ovi_tsdf,gmmap_common,gmmap_full")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=2000)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--allow-shared-gpu", action="store_true",
        help="permit a non-idle GPU when it still has the requested free-memory reserve",
    )
    parser.add_argument(
        "--minimum-free-gpu-mib", type=int, default=8192,
        help="minimum free memory required when --allow-shared-gpu is selected",
    )
    parser.add_argument(
        "--postprocess-device", choices=("cpu", "cuda"), default="cpu",
        help="device used by kNN-to-GT postprocessing; mapping always uses --gpu",
    )
    parser.add_argument(
        "--gmmap-semantic-decode",
        choices=("instance", "compact_winner"),
        default="instance",
        help=(
            "keep OVI object-level SigLIP but optionally transport its class "
            "evidence through occupied-Gaussian top-K support"
        ),
    )
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--gmmap-cuda", action="store_true")
    parser.add_argument("--gmmap-native-build-dir", type=Path, default=None,
                        help="explicit GMMap build root; preserves historical binaries without overwriting them")
    parser.add_argument(
        "--gmmap-common-surface-template",
        default=None,
        help=(
            "optional read-only PLY template for GMMap common-surface runs; "
            "supports {scene}, {frames}, {start}, {end}, and {step}"
        ),
    )
    parser.add_argument(
        "--gmmap-config-preset",
        choices=("none",) + tuple(GMMAP_PRESETS),
        default="none",
        help="apply a named, audit-visible GMMap parameter lock",
    )
    parser.add_argument("--gmmap-top-k", type=int, default=4)
    parser.add_argument("--gmmap-lock-threshold", type=float, default=0.20)
    parser.add_argument("--gmmap-max-mahalanobis-squared", type=float, default=9.0)
    parser.add_argument("--gmmap-relative-component-support", type=float, default=0.10)
    parser.add_argument("--gmmap-component-ambiguity-ratio", type=float, default=1.25)
    parser.add_argument("--gmmap-disable-component-competition", action="store_true")
    parser.add_argument("--gmmap-disable-global-one-to-one", action="store_true")
    parser.add_argument("--gmmap-strong-many-to-one-threshold", type=float, default=0.50)
    parser.add_argument("--gmmap-disable-boundary-conditioned-reuse", action="store_true")
    parser.add_argument("--gmmap-reuse-max-aabb-gap-m", type=float, default=0.08)
    parser.add_argument(
        "--gmmap-conflict-anchor-max-target-ratio", type=float, default=0.50
    )
    parser.add_argument("--gmmap-spatial-anchors", action="store_true")
    parser.add_argument("--gmmap-spatial-anchor-voxel-m", type=float, default=0.06)
    parser.add_argument("--gmmap-spatial-anchor-support-sigma", type=float, default=2.0)
    parser.add_argument("--gmmap-spatial-anchor-min-points", type=int, default=4)
    parser.add_argument(
        "--gmmap-spatial-anchor-min-decode-observations", type=int, default=2
    )
    parser.add_argument("--gmmap-spatial-anchor-max-per-frame", type=int, default=256)
    parser.add_argument("--gmmap-spatial-anchor-max-total", type=int, default=8192)
    parser.add_argument(
        "--gmmap-spatial-anchor-variance-floor", type=float, default=1.0e-4
    )
    parser.add_argument(
        "--gmmap-spatial-anchor-association-weight", type=float, default=1.0
    )
    parser.add_argument("--gmmap-conflict-detail", action="store_true")
    parser.add_argument("--gmmap-conflict-detail-min-points", type=int, default=8)
    parser.add_argument(
        "--gmmap-conflict-detail-max-children-per-parent", type=int, default=4
    )
    parser.add_argument(
        "--gmmap-conflict-detail-max-components-per-frame", type=int, default=64
    )
    parser.add_argument(
        "--gmmap-conflict-detail-max-total-components", type=int, default=4096
    )
    parser.add_argument(
        "--gmmap-conflict-detail-covariance-floor", type=float, default=1.0e-4
    )
    parser.add_argument(
        "--gmmap-conflict-detail-max-sigma-m", type=float, default=0.08
    )
    parser.add_argument(
        "--gmmap-conflict-detail-min-confirmations", type=int, default=1
    )
    parser.add_argument(
        "--gmmap-conflict-detail-min-instance-observations", type=int, default=1
    )
    parser.add_argument("--gmmap-contested-parent-cannot-link", action="store_true")
    parser.add_argument("--gmmap-reversible-partitions", action="store_true")
    parser.add_argument("--gmmap-partition-min-points", type=int, default=4)
    parser.add_argument("--gmmap-partition-activation-observations", type=int, default=3)
    parser.add_argument("--gmmap-partition-rollback-contradictions", type=int, default=3)
    parser.add_argument("--gmmap-partition-max-children-per-parent", type=int, default=4)
    parser.add_argument("--gmmap-partition-max-total-children", type=int, default=4096)
    parser.add_argument("--gmmap-partition-covariance-floor", type=float, default=1.0e-4)
    parser.add_argument("--gmmap-partition-max-sigma-m", type=float, default=0.08)
    parser.add_argument("--gmmap-partition-support-sigma", type=float, default=2.0)
    parser.add_argument("--gmmap-partition-association-weight", type=float, default=1.0)
    parser.add_argument("--gmmap-partition-decode-min-likelihood", type=float, default=0.35)
    parser.add_argument("--gmmap-partition-override-margin", type=float, default=0.05)
    parser.add_argument("--gmmap-partition-mode-hellinger-max", type=float, default=0.35)
    parser.add_argument("--gmmap-partition-mode-gap-m", type=float, default=0.04)
    parser.add_argument("--gmmap-partition-activation-likelihood-ratio", type=float, default=1.25)
    parser.add_argument("--gmmap-partition-world-reparent", action="store_true")
    parser.add_argument("--gmmap-responsibility-field", action="store_true")
    parser.add_argument("--gmmap-responsibility-maximum-instances", type=int, default=4)
    parser.add_argument("--gmmap-responsibility-minimum-points", type=int, default=16)
    parser.add_argument("--gmmap-responsibility-minimum-views", type=int, default=3)
    parser.add_argument("--gmmap-responsibility-minimum-depth-consistency", type=float, default=.70)
    parser.add_argument("--gmmap-responsibility-entropy-gate", type=float, default=.45)
    parser.add_argument("--gmmap-responsibility-minimum-separation", type=float, default=1.0)
    parser.add_argument("--gmmap-responsibility-activation-log-bayes-factor", type=float, default=6.0)
    parser.add_argument("--gmmap-responsibility-split-log-bayes-factor", type=float, default=14.0)
    parser.add_argument("--gmmap-responsibility-split-separation", type=float, default=2.5)
    parser.add_argument("--gmmap-responsibility-rollback-contradictions", type=int, default=3)
    parser.add_argument("--gmmap-responsibility-ridge", type=float, default=1.0e-3)
    parser.add_argument("--gmmap-responsibility-maximum-linear-norm", type=float, default=6.0)
    parser.add_argument("--gmmap-responsibility-decode-temperature", type=float, default=1.0)
    parser.add_argument("--gmmap-responsibility-decode-tentative", action="store_true")
    parser.add_argument("--gmmap-responsibility-tentative-minimum-modes", type=int, default=2)
    parser.add_argument("--gmmap-responsibility-tentative-minimum-views", type=int, default=2)
    parser.add_argument("--gmmap-responsibility-execute-splits", action="store_true")
    parser.add_argument("--gmmap-responsibility-split-covariance-floor", type=float, default=1.0e-4)
    parser.add_argument("--gmmap-responsibility-split-max-sigma-m", type=float, default=.08)
    parser.add_argument("--gmmap-responsibility-split-max-per-frame", type=int, default=32)
    parser.add_argument("--gmmap-responsibility-split-max-total", type=int, default=2048)
    parser.add_argument("--gmmap-identity-conditioned-lineage-gmm", action="store_true")
    parser.add_argument("--gmmap-lineage-gmm-coreset-voxel-m", type=float, default=.01)
    parser.add_argument(
        "--gmmap-lineage-gmm-incremental-model-voxel-m", type=float,
        default=0.0,
    )
    parser.add_argument("--gmmap-lineage-gmm-component-budget", type=int, default=2048)
    parser.add_argument("--gmmap-lineage-gmm-covariance-floor-m", type=float, default=.01)
    parser.add_argument("--gmmap-lineage-gmm-support-sigma", type=float, default=3.0)
    parser.add_argument("--gmmap-lineage-gmm-minimum-points-per-component", type=int, default=8)
    parser.add_argument("--gmmap-lineage-gmm-split-refinement-steps", type=int, default=3)
    parser.add_argument("--gmmap-lineage-gmm-size-exponent", type=float, default=.5)
    parser.add_argument("--gmmap-lineage-gmm-candidate-components", type=int, default=2048)
    parser.add_argument("--gmmap-lineage-gmm-chunk-size", type=int, default=2048)
    parser.add_argument("--gmmap-lineage-gmm-workers", type=int, default=-1)
    parser.add_argument("--gmmap-lineage-gmm-effective-view-cap", type=int, default=8)
    parser.add_argument(
        "--gmmap-lineage-gmm-budget-rebalance-interval", type=int, default=10
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-budget-maintenance-operations", type=int,
        default=16,
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-budget-fill-updates", type=int, default=0,
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-conflict-consensus-ratio", type=float, default=0.0
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-conflict-fractional-responsibility",
        action="store_true",
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-conflict-responsibility-power", type=float,
        default=1.0,
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-conflict-minimum-probability", type=float,
        default=0.0,
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-component-weight-mode",
        choices=("object_mixture", "responsibility_confidence"),
        default="object_mixture",
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-decode-score-mode",
        choices=("normalized_likelihood", "occupancy_support",
                 "max_occupancy_support", "unified_responsibility",
                 "mahalanobis_support", "max_mahalanobis_support"),
        default="mahalanobis_support",
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-minimum-cell-views", type=int, default=1
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-minimum-cell-views-conflicts-only",
        action="store_true",
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-drop-raw-cells", action="store_true"
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-topology", action="store_true"
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-voxel-m", type=float, default=0.04
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-radius-m", type=float, default=0.06
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-minimum-views", type=int, default=2
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-window-frames", type=int, default=10
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-oriented-planes", action="store_true"
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-orientation-consistency",
        type=float, default=0.70,
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-plane-side-epsilon-m",
        type=float, default=0.01,
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-crossing-penalty",
        type=float, default=0.0,
    )
    parser.add_argument("--gmmap-lineage-gmm-shape-merge-weight", type=float, default=0.0)
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-oriented-splits", action="store_true"
    )
    parser.add_argument(
        "--gmmap-lineage-gmm-boundary-hard-assignments", action="store_true"
    )
    parser.add_argument("--gmmap-gaussian-instance-trace", action="store_true")
    parser.add_argument(
        "--gmmap-gaussian-instance-trace-window", type=int, default=5
    )
    parser.add_argument(
        "--gmmap-gaussian-instance-trace-maximum-instances", type=int, default=4
    )
    parser.add_argument(
        "--gmmap-gaussian-instance-trace-max-points-per-entity", type=int,
        default=512,
    )
    parser.add_argument("--gmmap-ovi-merge-auditor", action="store_true")
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-confirmations", type=int, default=3
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-rollback-contradictions", type=int, default=3
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-window", type=int, default=10
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-bhattacharyya", type=float, default=0.15
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-rgb-contrast", type=float, default=0.08
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-depth-jump-m", type=float, default=0.03
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-aabb-gap-m", type=float, default=0.03
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-trace-overlap", type=float, default=0.02
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-maximum-children", type=int, default=256
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-maximum-pairs", type=int, default=4096
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-maximum-points-per-observation", type=int,
        default=512,
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-allow-cropformer-only-boundary",
        action="store_true",
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-reconnect-support",
        type=float, default=0.0,
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-minimum-reconnect-margin",
        type=float, default=0.0,
    )
    parser.add_argument(
        "--gmmap-ovi-merge-auditor-transfer-object-history",
        action="store_true",
    )
    parser.add_argument("--gmmap-sparse-semantic-cache-root", type=Path, default=None)
    parser.add_argument("--gmmap-sparse-semantic-voxel-m", type=float, default=0.04)
    parser.add_argument(
        "--gmmap-sparse-semantic-minimum-confidence", type=float, default=0.25
    )
    parser.add_argument("--gmmap-sparse-semantic-minimum-views", type=int, default=2)
    parser.add_argument(
        "--gmmap-sparse-semantic-maximum-modes-per-object-class", type=int,
        default=8,
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-override-minimum-score", type=float, default=0.55
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-override-margin", type=float, default=0.15
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-decode-policy",
        choices=("legacy_max", "confidence_bayes"), default="legacy_max",
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-override-minimum-posterior",
        type=float, default=0.50,
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-override-bayes-factor", type=float, default=5.0
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-boundary-band-px", type=int, default=3
    )
    parser.add_argument(
        "--gmmap-sparse-semantic-small-region-pixels", type=int, default=5000
    )
    parser.add_argument("--gmmap-online-ovi-surface-incremental", action="store_true")
    parser.add_argument("--gmmap-online-ovi-surface-causal-commit", action="store_true")
    parser.add_argument(
        "--gmmap-online-ovi-surface-min-observed-points", type=int, default=16
    )
    parser.add_argument(
        "--gmmap-online-ovi-surface-validity-threshold", type=float, default=0.1
    )
    parser.add_argument("--gmmap-online-ovi-surface-cell-query", action="store_true")
    parser.add_argument(
        "--gmmap-online-ovi-surface-query-threads", type=int, default=1
    )
    parser.add_argument("--gmmap-parallel-ovi-gmmap-integration", action="store_true")
    parser.add_argument("--gmmap-preserve-ovi-semantic-raycast", action="store_true")
    parser.add_argument("--gmmap-final-ovi-surface-compaction", action="store_true")
    parser.add_argument("--gmmap-online-ovi-surface-gmm", action="store_true")
    parser.add_argument(
        "--gmmap-online-ovi-surface-min-stable-frames", type=int, default=3
    )
    parser.add_argument(
        "--gmmap-online-ovi-surface-fit-interval", type=int, default=50
    )
    parser.add_argument("--gmmap-track-first", action="store_true")
    parser.add_argument("--gmmap-track-first-assignment-threshold", type=float, default=None)
    parser.add_argument("--gmmap-track-first-window", type=int, default=5)
    parser.add_argument("--gmmap-track-first-component-weight", type=float, default=0.35)
    parser.add_argument("--gmmap-track-first-reprojection-weight", type=float, default=0.35)
    parser.add_argument("--gmmap-track-first-native-weight", type=float, default=0.20)
    parser.add_argument("--gmmap-track-first-aabb-weight", type=float, default=0.10)
    parser.add_argument("--gmmap-track-first-minimum-cues", type=int, default=2)
    parser.add_argument("--gmmap-track-first-strong-reprojection", type=float, default=0.50)
    parser.add_argument("--gmmap-track-first-aabb-gap-m", type=float, default=0.08)
    parser.add_argument("--gmmap-track-first-observation-history", action="store_true")
    parser.add_argument("--gmmap-track-first-min-confirmed-observations", type=int, default=3)
    parser.add_argument("--gmmap-track-first-tentative-max-age", type=int, default=10)
    parser.add_argument("--gmmap-track-first-commit-consensus-ratio", type=float, default=0.60)
    parser.add_argument("--gmmap-track-first-history-points", type=int, default=256)
    parser.add_argument("--gmmap-track-first-depth-tolerance-m", type=float, default=0.05)
    parser.add_argument("--gmmap-track-first-depth-tolerance-relative", type=float, default=0.02)
    parser.add_argument("--gmmap-track-first-robust-history", action="store_true")
    parser.add_argument("--gmmap-track-first-support-points-total", type=int, default=2048)
    parser.add_argument("--gmmap-track-first-support-voxel-m", type=float, default=0.04)
    parser.add_argument("--gmmap-track-first-projection-splat-radius-px", type=int, default=2)
    parser.add_argument("--gmmap-track-first-projection-min-support", type=int, default=16)
    parser.add_argument("--gmmap-track-first-tentative-max-misses", type=int, default=10)
    parser.add_argument("--gmmap-track-first-group-source-observations", action="store_true")
    parser.add_argument("--gmmap-track-first-native-continuity-guard", action="store_true")
    parser.add_argument("--gmmap-track-first-confirmed-match-cascade", action="store_true")
    parser.add_argument("--gmmap-track-first-visibility-conditioned-affinity", action="store_true")
    parser.add_argument("--gmmap-track-first-visible-contradiction-gate", action="store_true")
    parser.add_argument("--gmmap-track-first-visible-contradiction-min-fraction", type=float, default=0.10)
    parser.add_argument("--gmmap-track-first-visible-contradiction-max-overlap", type=float, default=0.02)
    parser.add_argument("--gmmap-track-first-visible-contradiction-min-depth-consistency", type=float, default=0.50)
    parser.add_argument("--gmmap-track-first-retired-tentative-alias", action="store_true")
    parser.add_argument("--gmmap-track-first-sparse-transport", action="store_true")
    parser.add_argument("--gmmap-track-first-transport-temperature", type=float, default=.05)
    parser.add_argument("--gmmap-track-first-transport-iterations", type=int, default=40)
    parser.add_argument("--gmmap-track-first-projection-cuda", action="store_true")
    parser.add_argument("--async-artifact-writes", action="store_true")
    parser.add_argument("--gmmap-observation-replay-dir", type=str, default=None)
    parser.add_argument("--gmmap-online-track-stabilization", action="store_true")
    parser.add_argument("--gmmap-online-track-min-positive-frames", type=int, default=5)
    parser.add_argument(
        "--gmmap-online-track-raw-boundary-constraints", action="store_true"
    )
    parser.add_argument("--gmmap-merge-min-score", type=float, default=0.20)
    parser.add_argument("--gmmap-merge-min-combined-score", type=float, default=0.60)
    parser.add_argument("--gmmap-merge-observations", type=int, default=0)
    parser.add_argument("--gmmap-merge-consensus-ratio", type=float, default=0.75)
    parser.add_argument("--gmmap-projection-sigma", type=float, default=0.0)
    parser.add_argument("--gmmap-projection-sigma-margin", type=float, default=0.05)
    parser.add_argument("--gmmap-raycast-frustum-margin-m", type=float, default=0.05)
    parser.add_argument("--gmmap-reuse-raycast-likelihoods", action="store_true")
    parser.add_argument("--gmmap-hellinger-occupied-scale", type=float, default=5.0)
    parser.add_argument("--gmmap-hellinger-free", type=float, default=0.4)
    parser.add_argument("--gmmap-hellinger-oversized", type=float, default=0.4)
    parser.add_argument("--gmmap-min-gaussian-length", type=float, default=0.5)
    parser.add_argument("--gmmap-frame-max-scale", type=float, default=4.0)
    parser.add_argument("--gmmap-fusion-max-scale", type=float, default=10.0)
    parser.add_argument("--gmmap-minimum-pixels", type=int, default=200)
    parser.add_argument("--gmmap-minimum-lines", type=int, default=8)
    parser.add_argument("--gmmap-preserve-details-far-objects", action="store_true")
    parser.add_argument("--gmmap-adaptive-threshold-scale", type=float, default=0.70)
    parser.add_argument("--gmmap-noise-threshold", type=float, default=0.2)
    parser.add_argument("--gmmap-boundary-adaptive", action="store_true")
    parser.add_argument("--gmmap-fine-segment-reprojection", action="store_true")
    parser.add_argument(
        "--gmmap-fine-reprojection-minimum-prior-coverage",
        type=float, default=0.80,
    )
    parser.add_argument(
        "--gmmap-fine-reprojection-maximum-prior-area-ratio",
        type=float, default=1.20,
    )
    parser.add_argument(
        "--gmmap-fine-reprojection-minimum-part-pixels",
        type=int, default=100,
    )
    parser.add_argument(
        "--gmmap-fine-reprojection-minimum-distinct-prior-parts",
        type=int, default=1,
    )
    parser.add_argument("--gmmap-boundary-max-scale", type=float, default=3.0)
    parser.add_argument("--gmmap-boundary-hellinger-scale", type=float, default=0.25)
    parser.add_argument("--gmmap-instance-conflict-min-confidence", type=float, default=0.75)
    parser.add_argument("--gmmap-instance-conflict-min-weight", type=float, default=2.0)
    parser.add_argument("--gmmap-boundary-depth-absolute-m", type=float, default=0.04)
    parser.add_argument("--gmmap-boundary-depth-relative", type=float, default=0.02)
    parser.add_argument("--gmmap-boundary-normal-cosine", type=float, default=0.90)
    parser.add_argument("--gmmap-boundary-mark-radius-px", type=int, default=3)
    parser.add_argument("--gmmap-boundary-depth-tolerance-m", type=float, default=0.10)
    parser.add_argument("--gmmap-boundary-detail-voxel-m", type=float, default=0.12)
    parser.add_argument("--gmmap-boundary-detail-min-points", type=int, default=4)
    parser.add_argument("--gmmap-boundary-detail-max-components", type=int, default=512)
    parser.add_argument("--gmmap-boundary-detail-max-total-components", type=int, default=4096)
    parser.add_argument("--gmmap-boundary-detail-covariance-floor", type=float, default=4.0e-4)
    parser.add_argument("--gmmap-boundary-large-sigma-m", type=float, default=0.12)
    parser.add_argument("--gmmap-boundary-support-sigma-scale", type=float, default=0.75)
    parser.add_argument(
        "--gmmap-surface-label-boundary-support-sigma-scale",
        type=float,
        default=0.75,
    )
    parser.add_argument("--gmmap-graph-iterations", type=int, default=0)
    parser.add_argument("--gmmap-graph-k-neighbors", type=int, default=8)
    parser.add_argument("--gmmap-graph-radius-scale", type=float, default=2.5)
    parser.add_argument("--gmmap-graph-smoothness", type=float, default=0.5)
    parser.add_argument("--gmmap-graph-normal-cosine", type=float, default=0.85)
    parser.add_argument("--gmmap-graph-max-scale-ratio", type=float, default=4.0)
    parser.add_argument("--gmmap-graph-boundary-evidence", type=float, default=2.0)
    parser.add_argument("--gmmap-structure-support-m2", type=float, default=9.0)
    parser.add_argument("--gmmap-structure-graph-k", type=int, default=8)
    parser.add_argument("--gmmap-structure-graph-radius-scale", type=float, default=2.5)
    parser.add_argument("--gmmap-structure-graph-normal-cosine", type=float, default=0.88)
    parser.add_argument("--gmmap-structure-graph-max-scale-ratio", type=float, default=6.0)
    parser.add_argument("--gmmap-structure-graph-plane-distance-m", type=float, default=0.08)
    parser.add_argument("--gmmap-structure-graph-m2", type=float, default=6.0)
    parser.add_argument("--gmmap-structure-boundary-cut", type=float, default=0.75)
    parser.add_argument("--gmmap-structure-min-region-pixels", type=int, default=100)
    parser.add_argument("--gmmap-fusion-min-entity-pixels", type=int, default=100)
    parser.add_argument("--gmmap-fusion-min-intersection-pixels", type=int, default=64)
    parser.add_argument("--gmmap-fusion-min-crop-fraction", type=float, default=0.05)
    parser.add_argument("--gmmap-fusion-min-region-purity", type=float, default=0.30)
    parser.add_argument("--gmmap-fusion-split-crop-fraction", type=float, default=0.18)
    parser.add_argument("--gmmap-fusion-split-region-purity", type=float, default=0.45)
    parser.add_argument("--gmmap-fusion-split-coverage", type=float, default=0.70)
    parser.add_argument("--gmmap-fusion-boundary-band-pixels", type=int, default=3)
    parser.add_argument("--gmmap-fusion-union-crop-coverage", type=float, default=0.50)
    parser.add_argument("--gmmap-fusion-union-region-purity", type=float, default=0.60)
    parser.add_argument("--gmmap-fusion-union-max-expansion", type=float, default=1.35)
    parser.add_argument("--gmmap-fusion-confidence-min-support", type=float, default=0.25)
    parser.add_argument("--gmmap-fusion-confidence-min-joint", type=float, default=0.45)
    parser.add_argument("--gmmap-fusion-confidence-split-joint", type=float, default=0.55)
    parser.add_argument("--gmmap-fusion-confidence-split-coverage", type=float, default=0.70)
    parser.add_argument("--gmmap-fusion-confidence-boundary-band-pixels", type=int, default=3)
    parser.add_argument("--gmmap-fusion-confidence-expansion-support", type=float, default=0.45)
    parser.add_argument("--gmmap-fusion-confidence-max-expansion", type=float, default=1.20)
    parser.add_argument("--gmmap-fusion-drop-unsupported-crop", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--semantic-aggregation-policy",
        choices=("visibility", "consensus_medoid"), default="visibility",
    )
    parser.add_argument(
        "--semantic-text-prompt-policy",
        choices=("bare", "indoor_confidence_gate"), default="bare",
    )
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--rerun-from", choices=tuple(STAGE_RANK), default=None,
        help="resume earlier artifacts but recompute this stage and all later stages",
    )
    parser.add_argument(
        "--stop-after", choices=tuple(STAGE_RANK), default="evaluate",
        help="permit mapping/cache development before evaluation GT is available",
    )
    parser.add_argument('--sensor-only-scene-manifest',type=Path,
                        help='Explicit real-capture sensor adapter; mapping only, never an official benchmark scene')
    args = parser.parse_args()
    if args.gmmap_config_preset != "none":
        for name, value in GMMAP_PRESETS[args.gmmap_config_preset].items():
            setattr(args, name, value)
    if args.gmmap_top_k <= 0:
        raise ValueError("--gmmap-top-k must be positive")
    if (
        args.gmmap_gaussian_instance_trace_window <= 0
        or args.gmmap_gaussian_instance_trace_maximum_instances <= 0
        or args.gmmap_gaussian_instance_trace_max_points_per_entity <= 0
    ):
        raise ValueError("invalid Gaussian instance-trace configuration")
    if (
        args.gmmap_ovi_merge_auditor_minimum_confirmations <= 0
        or args.gmmap_ovi_merge_auditor_rollback_contradictions <= 0
        or args.gmmap_ovi_merge_auditor_window <= 0
        or args.gmmap_ovi_merge_auditor_minimum_bhattacharyya < 0.0
        or not 0.0 <= args.gmmap_ovi_merge_auditor_minimum_rgb_contrast <= 1.0
        or args.gmmap_ovi_merge_auditor_minimum_depth_jump_m < 0.0
        or args.gmmap_ovi_merge_auditor_minimum_aabb_gap_m < 0.0
        or args.gmmap_ovi_merge_auditor_minimum_trace_overlap < 0.0
        or args.gmmap_ovi_merge_auditor_minimum_reconnect_support < 0.0
        or args.gmmap_ovi_merge_auditor_minimum_reconnect_margin < 0.0
        or args.gmmap_ovi_merge_auditor_maximum_children <= 0
        or args.gmmap_ovi_merge_auditor_maximum_pairs <= 0
        or args.gmmap_ovi_merge_auditor_maximum_points_per_observation <= 0
    ):
        raise ValueError("invalid OVI merge-auditor configuration")
    if args.gmmap_ovi_merge_auditor and not (
        args.gmmap_gaussian_instance_trace
        and args.gmmap_identity_conditioned_lineage_gmm
    ):
        raise ValueError(
            "OVI merge auditor requires Gaussian trace and lineage GMM"
        )
    if (
        not 0.0 <= args.gmmap_fine_reprojection_minimum_prior_coverage <= 1.0
        or args.gmmap_fine_reprojection_maximum_prior_area_ratio <= 0.0
        or args.gmmap_fine_reprojection_minimum_part_pixels <= 0
        or args.gmmap_fine_reprojection_minimum_distinct_prior_parts <= 0
    ):
        raise ValueError("invalid fine-reprojection configuration")
    if args.gmmap_online_track_min_positive_frames <= 0:
        raise ValueError("--gmmap-online-track-min-positive-frames must be positive")
    if not 0.0 <= args.gmmap_conflict_anchor_max_target_ratio <= 1.0:
        raise ValueError("--gmmap-conflict-anchor-max-target-ratio must be in [0, 1]")
    if (
        args.gmmap_spatial_anchor_voxel_m <= 0.0
        or args.gmmap_spatial_anchor_support_sigma <= 0.0
        or args.gmmap_spatial_anchor_min_points < 2
        or args.gmmap_spatial_anchor_min_decode_observations <= 0
        or args.gmmap_spatial_anchor_max_per_frame <= 0
        or args.gmmap_spatial_anchor_max_total <= 0
        or args.gmmap_spatial_anchor_variance_floor <= 0.0
        or args.gmmap_spatial_anchor_association_weight < 0.0
    ):
        raise ValueError("invalid GMMap spatial-anchor configuration")
    if (
        args.gmmap_conflict_detail_min_points < 4
        or args.gmmap_conflict_detail_max_children_per_parent <= 0
        or args.gmmap_conflict_detail_max_components_per_frame <= 0
        or args.gmmap_conflict_detail_max_total_components <= 0
        or args.gmmap_conflict_detail_covariance_floor <= 0.0
        or args.gmmap_conflict_detail_max_sigma_m <= 0.0
        or args.gmmap_conflict_detail_min_confirmations <= 0
        or args.gmmap_conflict_detail_min_instance_observations <= 0
    ):
        raise ValueError("invalid GMMap conflict-detail configuration")
    if (
        args.gmmap_partition_min_points < 3
        or args.gmmap_partition_activation_observations <= 0
        or args.gmmap_partition_rollback_contradictions <= 0
        or args.gmmap_partition_max_children_per_parent <= 0
        or args.gmmap_partition_max_total_children <= 0
        or args.gmmap_partition_covariance_floor <= 0.0
        or args.gmmap_partition_max_sigma_m <= 0.0
        or args.gmmap_partition_support_sigma <= 0.0
        or args.gmmap_partition_association_weight < 0.0
        or not 0.0 <= args.gmmap_partition_decode_min_likelihood <= 1.0
        or args.gmmap_partition_override_margin < 0.0
    ):
        raise ValueError("invalid GMMap reversible-partition configuration")
    if not 0.0 <= args.gmmap_lock_threshold <= 1.0:
        raise ValueError("--gmmap-lock-threshold must be in [0, 1]")
    if (
        args.gmmap_online_ovi_surface_min_stable_frames <= 0
        or args.gmmap_online_ovi_surface_min_observed_points <= 0
        or args.gmmap_online_ovi_surface_fit_interval <= 0
        or args.gmmap_lineage_gmm_effective_view_cap <= 0
        or args.gmmap_lineage_gmm_budget_rebalance_interval <= 0
        or args.gmmap_lineage_gmm_budget_maintenance_operations <= 0
        or args.gmmap_lineage_gmm_budget_fill_updates < 0
        or args.gmmap_lineage_gmm_minimum_cell_views <= 0
        or args.gmmap_lineage_gmm_boundary_voxel_m <= 0.0
        or args.gmmap_lineage_gmm_boundary_radius_m < 0.0
        or args.gmmap_lineage_gmm_boundary_minimum_views <= 0
        or args.gmmap_lineage_gmm_boundary_window_frames <= 0
        or not 0.0 <= args.gmmap_lineage_gmm_boundary_orientation_consistency <= 1.0
        or args.gmmap_lineage_gmm_boundary_plane_side_epsilon_m < 0.0
        or args.gmmap_lineage_gmm_boundary_crossing_penalty < 0.0
        or not math.isfinite(args.gmmap_lineage_gmm_shape_merge_weight)
        or args.gmmap_lineage_gmm_shape_merge_weight < 0.0
        or args.gmmap_sparse_semantic_voxel_m <= 0.0
        or not 0.0 <= args.gmmap_sparse_semantic_minimum_confidence <= 1.0
        or args.gmmap_sparse_semantic_minimum_views <= 0
        or args.gmmap_sparse_semantic_maximum_modes_per_object_class <= 0
        or args.gmmap_sparse_semantic_override_minimum_score < 0.0
        or args.gmmap_sparse_semantic_override_margin < 0.0
        or not 0.0 <= args.gmmap_sparse_semantic_override_minimum_posterior <= 1.0
        or args.gmmap_sparse_semantic_override_bayes_factor < 1.0
        or args.gmmap_sparse_semantic_boundary_band_px < 0
        or args.gmmap_sparse_semantic_small_region_pixels <= 0
        or args.gmmap_online_ovi_surface_query_threads <= 0
        or not 0.0 <= args.gmmap_lineage_gmm_conflict_consensus_ratio <= 1.0
        or args.gmmap_lineage_gmm_conflict_responsibility_power <= 0.0
        or not 0.0 <= args.gmmap_lineage_gmm_conflict_minimum_probability < 1.0
        or (
            args.gmmap_lineage_gmm_component_weight_mode
            == "responsibility_confidence"
            and args.gmmap_lineage_gmm_decode_score_mode not in {
                "occupancy_support", "max_occupancy_support", "unified_responsibility"
            }
        )
        or args.gmmap_lineage_gmm_incremental_model_voxel_m < 0.0
        or args.gmmap_online_ovi_surface_validity_threshold < 0.0
        or args.gmmap_online_ovi_surface_incremental
        and not args.gmmap_online_ovi_surface_gmm
        or args.gmmap_online_ovi_surface_causal_commit
        and not args.gmmap_online_ovi_surface_incremental
        or args.gmmap_online_ovi_surface_gmm
        and (
            not args.gmmap_identity_conditioned_lineage_gmm
            or args.gmmap_final_ovi_surface_compaction
        )
    ):
        raise ValueError("invalid online OVI stable-surface GMM configuration")
    if (
        not 1 <= args.gmmap_track_first_min_confirmed_observations <= args.gmmap_track_first_window
        or args.gmmap_track_first_tentative_max_age < args.gmmap_track_first_window
        or not 0.0 <= args.gmmap_track_first_commit_consensus_ratio <= 1.0
        or args.gmmap_track_first_history_points <= 0
        or args.gmmap_track_first_depth_tolerance_m < 0.0
        or args.gmmap_track_first_depth_tolerance_relative < 0.0
    ):
        raise ValueError("invalid GMMap track-first observation-history configuration")
    if args.gmmap_track_first_robust_history and (
        not args.gmmap_track_first_observation_history
        or args.gmmap_track_first_support_points_total < args.gmmap_track_first_history_points
        or args.gmmap_track_first_support_voxel_m <= 0.0
        or args.gmmap_track_first_projection_splat_radius_px < 0
        or args.gmmap_track_first_projection_min_support <= 0
        or args.gmmap_track_first_tentative_max_misses <= 0
    ):
        raise ValueError("invalid robust GMMap track-first configuration")
    if (
        args.gmmap_track_first_assignment_threshold is not None
        and not 0.0 <= args.gmmap_track_first_assignment_threshold <= 1.0
    ):
        raise ValueError("invalid GMMap track-first assignment threshold")
    if (
        not 0.0 <= args.gmmap_track_first_visible_contradiction_min_fraction <= 1.0
        or not 0.0 <= args.gmmap_track_first_visible_contradiction_max_overlap <= 1.0
        or not 0.0
        <= args.gmmap_track_first_visible_contradiction_min_depth_consistency
        <= 1.0
    ):
        raise ValueError("invalid GMMap visible-contradiction configuration")
    if args.gmmap_max_mahalanobis_squared <= 0.0:
        raise ValueError("--gmmap-max-mahalanobis-squared must be positive")
    if (
        not 0.0 <= args.gmmap_relative_component_support <= 1.0
        or args.gmmap_component_ambiguity_ratio < 1.0
        or not 0.0 <= args.gmmap_strong_many_to_one_threshold <= 1.0
        or args.gmmap_reuse_max_aabb_gap_m < 0.0
        or not 0.0 <= args.gmmap_merge_min_score <= 1.0
        or not 0.0 <= args.gmmap_merge_min_combined_score <= 2.0
        or args.gmmap_merge_observations < 0
        or args.gmmap_projection_sigma < 0.0
        or args.gmmap_projection_sigma_margin < 0.0
        or args.gmmap_raycast_frustum_margin_m < 0.0
    ):
        raise ValueError("invalid GMMap association or raycast configuration")
    if (
        args.gmmap_hellinger_occupied_scale <= 0.0
        or args.gmmap_hellinger_free <= 0.0
        or args.gmmap_hellinger_oversized <= 0.0
        or args.gmmap_adaptive_threshold_scale <= 0.0
        or args.gmmap_noise_threshold <= 0.0
    ):
        raise ValueError("invalid GMMap fusion or adaptive-clustering threshold")
    if (
        args.gmmap_min_gaussian_length <= 0.0
        or args.gmmap_frame_max_scale <= 0.0
        or args.gmmap_fusion_max_scale <= 0.0
        or args.gmmap_minimum_pixels <= 0
        or args.gmmap_minimum_lines <= 0
    ):
        raise ValueError("invalid GMMap geometry-detail configuration")
    if args.gmmap_graph_iterations < 0 or args.gmmap_graph_k_neighbors <= 0:
        raise ValueError("invalid GMMap graph configuration")
    if (
        args.gmmap_boundary_max_scale <= 0.0
        or not 0.0 < args.gmmap_boundary_hellinger_scale <= 1.0
        or not 0.5 <= args.gmmap_instance_conflict_min_confidence <= 1.0
        or args.gmmap_instance_conflict_min_weight < 0.0
        or args.gmmap_boundary_depth_absolute_m < 0.0
        or args.gmmap_boundary_depth_relative < 0.0
        or not 0.0 <= args.gmmap_boundary_normal_cosine <= 1.0
        or args.gmmap_boundary_mark_radius_px < 0
        or args.gmmap_boundary_depth_tolerance_m <= 0.0
        or args.gmmap_boundary_detail_voxel_m <= 0.0
        or args.gmmap_boundary_detail_min_points < 3
        or args.gmmap_boundary_detail_max_components <= 0
        or args.gmmap_boundary_detail_max_total_components <= 0
        or args.gmmap_boundary_detail_covariance_floor <= 0.0
        or args.gmmap_boundary_large_sigma_m <= 0.0
        or not 0.0 < args.gmmap_boundary_support_sigma_scale <= 1.0
    ):
        raise ValueError("invalid GMMap boundary-adaptive configuration")
    if args.minimum_free_gpu_mib <= 0:
        raise ValueError("--minimum-free-gpu-mib must be positive")
    if args.start < 0 or args.end <= args.start or args.step <= 0:
        raise ValueError("invalid frame range")

    scenes = [scene for scene in args.scenes.split(",") if scene]
    seeds = [int(seed) for seed in args.seeds.split(",") if seed]
    methods = [method for method in args.methods.split(",") if method]
    unknown = set(scenes) - set(DATASET_SCENES[args.dataset])
    sensor_scope=None
    if args.sensor_only_scene_manifest is not None:
        if args.dataset!='scannet_nyu' or set(scenes)&set(DATASET_SCENES[args.dataset]):
            raise ValueError('Sensor-only adapter must not be labelled as an official benchmark scene')
        from gmmapro.real_capture.mapping import validate_sensor_mapping_manifest
        sensor_scope=validate_sensor_mapping_manifest(args.sensor_only_scene_manifest,scenes=scenes,data_root=args.data_root,
            start=args.start,end=args.end,step=args.step,stop_after=args.stop_after)
    elif unknown:
        raise ValueError(
            "unknown {} scenes: {}".format(args.dataset, sorted(unknown))
        )
    unknown_methods = set(methods) - set(METHODS)
    if unknown_methods:
        raise ValueError("unknown methods: {}".format(sorted(unknown_methods)))
    if args.gmmap_semantic_decode != "instance" and any(
        METHODS[method][0] != "gmmap_instance" for method in methods
    ):
        raise ValueError("compact GMMap semantics is valid only for GMMap methods")
    state = gpu_state(args.gpu)
    free_gpu_mib = state["memory_total_mib"] - state["memory_used_mib"]
    if not args.dry_run:
        if args.allow_shared_gpu:
            if free_gpu_mib < args.minimum_free_gpu_mib:
                raise RuntimeError(
                    "selected shared GPU has only {} MiB free (requires {}): {}".format(
                        free_gpu_mib, args.minimum_free_gpu_mib, state
                    )
                )
        elif state["memory_used_mib"] > 2048 or state["utilization_percent"] > 10:
            raise RuntimeError("selected GPU is not idle: {}".format(state))

    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "OVI_CHECKPOINT_ROOT": "/checkpoints/huggingface",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    native_build = (args.gmmap_native_build_dir or
                    PROJECT_ROOT / "third_party" / "GMMap" /
                    ("build-cuda" if args.gmmap_cuda else "build-cpu")).resolve()
    native_bindings = sorted((native_build / "python").glob("gmmap_cpp*.so"))
    native_binding_manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in native_bindings}
    python_paths = [
        str(PROJECT_ROOT / "src"),
        str(OVI_ROOT / "scripts"),
        str(OVI_ROOT / "mapping_ros_ws" / "devel" / "lib"),
        str(native_build / "python"),
    ]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    cuda_probe = None if args.dry_run else cuda_execution_probe(environment)
    devel_lib = str(OVI_ROOT / "mapping_ros_ws" / "devel" / "lib")
    environment["LD_LIBRARY_PATH"] = devel_lib + os.pathsep + environment.get(
        "LD_LIBRARY_PATH", ""
    )

    runs_root = Path(args.runs_root).resolve()
    records = []
    for method in methods:
        backend, condition, geometry_source, fusion_policy = METHODS[method]
        association_source = ASSOCIATION_SOURCES.get(method, "native")
        for scene in scenes:
            evaluation_task = "Replica" if args.dataset == "replica" else "NYU40"
            cache_dataset = DATASET_CACHE_NAMES[args.dataset]
            masks = Path(args.cache_root) / "cropformer" / cache_dataset / scene
            geometry = Path(args.cache_root) / "depth_segments" / cache_dataset / scene
            gt_scene = Path(args.gt_root) / scene
            gt_instance = gt_scene / "gt_instance_mesh.ply"
            gt_semantic = gt_scene / (
                "gt_semantic_mesh.ply"
                if args.dataset == "replica"
                else "gt_semantic_mesh_nyu40.ply"
            )
            common_surface_cache = None
            if (
                args.gmmap_common_surface_template is not None
                and backend == "gmmap_instance"
                and condition == "common_surface"
            ):
                common_surface_cache = Path(
                    args.gmmap_common_surface_template.format(
                        scene=scene,
                        frames=len(range(args.start, args.end, args.step)),
                        start=args.start,
                        end=args.end,
                        step=args.step,
                    )
                ).resolve()
            required = [Path(args.data_root) / scene, masks]
            if geometry_source == "ovi_depth":
                required.append(geometry)
            if STAGE_RANK[args.stop_after] >= STAGE_RANK["postprocess"]:
                required.append(gt_instance)
            if STAGE_RANK[args.stop_after] >= STAGE_RANK["evaluate"]:
                required.append(gt_semantic)
            if common_surface_cache is not None:
                required.append(common_surface_cache)
            missing = [str(path) for path in required if not path.exists()]
            cache_failures = [] if missing else validate_frozen_cache(
                masks,
                geometry,
                args.start,
                args.end,
                args.step,
                require_depth=geometry_source == "ovi_depth",
            )
            for seed in seeds:
                run_dir = runs_root / method / scene / "seed-{}".format(seed)
                metrics_path = run_dir / "metrics_per_scene.json"
                prior_stage = None
                if metrics_path.is_file() and not args.rerun:
                    with metrics_path.open() as source:
                        prior_records = json.load(source)["records"]
                    if prior_records and prior_records[0].get("status") == "success":
                        prior_stage = prior_records[0].get("completed_stage")
                    if (
                        args.rerun_from is None
                        and prior_stage in STAGE_RANK
                        and STAGE_RANK[prior_stage] >= STAGE_RANK[args.stop_after]
                    ):
                        records.extend(prior_records)
                        continue
                record = {"scene": scene, "seed": seed, "method": method}
                if sensor_scope is not None:record['sensor_only_scope']=sensor_scope
                if missing or cache_failures:
                    record.update(
                        {
                            "status": "failed",
                            "failure": {
                                "stage": "preflight",
                                "reason": "missing or invalid frozen inputs",
                                "paths": missing,
                                "cache_failures": cache_failures,
                            },
                        }
                    )
                    records.append(record)
                    if not args.dry_run:
                        run_dir.mkdir(parents=True, exist_ok=True)
                        with metrics_path.open("w") as destination:
                            json.dump({"records": [record]}, destination, indent=2)
                    continue

                mapping_command = [
                    sys.executable,
                    str(OVI_ROOT / "scripts" / "panoptic_mapping_.py"),
                    "--dataset", args.dataset, "--task", "Nyu40",
                    "--scene_num", scene,
                    "--data_folder", str(Path(args.data_root).resolve()),
                    "--result_folder", str(run_dir),
                    "--start", str(args.start), "--end", str(args.end),
                    "--step", str(args.step),
                    "--data_association", "2", "--inst_association", "4",
                    "--seg_graph_confidence", "3",
                    "--temp_panoptics_folder", str(masks),
                    "--num_threads", str(args.num_threads),
                    "--map_backend", backend, "--gmmap_condition", condition,
                    "--gmmap_association_source", association_source,
                    "--entity_geometry_source", geometry_source,
                    "--gmmap_top_k", str(args.gmmap_top_k),
                    "--gmmap_lock_threshold", str(args.gmmap_lock_threshold),
                    "--gmmap_max_mahalanobis_squared",
                    str(args.gmmap_max_mahalanobis_squared),
                    "--gmmap_relative_component_support",
                    str(args.gmmap_relative_component_support),
                    "--gmmap_component_ambiguity_ratio",
                    str(args.gmmap_component_ambiguity_ratio),
                    "--gmmap_strong_many_to_one_threshold",
                    str(args.gmmap_strong_many_to_one_threshold),
                    "--gmmap_reuse_max_aabb_gap_m",
                    str(args.gmmap_reuse_max_aabb_gap_m),
                    "--gmmap_conflict_anchor_max_target_ratio",
                    str(args.gmmap_conflict_anchor_max_target_ratio),
                    "--gmmap_spatial_anchor_voxel_m",
                    str(args.gmmap_spatial_anchor_voxel_m),
                    "--gmmap_spatial_anchor_support_sigma",
                    str(args.gmmap_spatial_anchor_support_sigma),
                    "--gmmap_spatial_anchor_min_points",
                    str(args.gmmap_spatial_anchor_min_points),
                    "--gmmap_spatial_anchor_min_decode_observations",
                    str(args.gmmap_spatial_anchor_min_decode_observations),
                    "--gmmap_spatial_anchor_max_per_frame",
                    str(args.gmmap_spatial_anchor_max_per_frame),
                    "--gmmap_spatial_anchor_max_total",
                    str(args.gmmap_spatial_anchor_max_total),
                    "--gmmap_spatial_anchor_variance_floor",
                    str(args.gmmap_spatial_anchor_variance_floor),
                    "--gmmap_spatial_anchor_association_weight",
                    str(args.gmmap_spatial_anchor_association_weight),
                    "--gmmap_online_track_min_positive_frames",
                    str(args.gmmap_online_track_min_positive_frames),
                    "--gmmap_merge_min_score", str(args.gmmap_merge_min_score),
                    "--gmmap_merge_min_combined_score",
                    str(args.gmmap_merge_min_combined_score),
            "--gmmap_merge_observations", str(args.gmmap_merge_observations),
            "--gmmap_merge_consensus_ratio", str(args.gmmap_merge_consensus_ratio),
                    "--gmmap_projection_sigma", str(args.gmmap_projection_sigma),
                    "--gmmap_projection_sigma_margin",
                    str(args.gmmap_projection_sigma_margin),
                    "--gmmap_raycast_frustum_margin_m",
                    str(args.gmmap_raycast_frustum_margin_m),
                    "--gmmap_hellinger_occupied_scale",
                    str(args.gmmap_hellinger_occupied_scale),
                    "--gmmap_hellinger_free", str(args.gmmap_hellinger_free),
                    "--gmmap_hellinger_oversized",
                    str(args.gmmap_hellinger_oversized),
                    "--gmmap_min_gaussian_length",
                    str(args.gmmap_min_gaussian_length),
                    "--gmmap_frame_max_scale", str(args.gmmap_frame_max_scale),
                    "--gmmap_fusion_max_scale", str(args.gmmap_fusion_max_scale),
                    "--gmmap_minimum_pixels", str(args.gmmap_minimum_pixels),
                    "--gmmap_minimum_lines", str(args.gmmap_minimum_lines),
                    "--gmmap_adaptive_threshold_scale",
                    str(args.gmmap_adaptive_threshold_scale),
                    "--gmmap_noise_threshold", str(args.gmmap_noise_threshold),
                    "--gmmap_boundary_max_scale", str(args.gmmap_boundary_max_scale),
                    "--gmmap_boundary_hellinger_scale",
                    str(args.gmmap_boundary_hellinger_scale),
                    "--gmmap_instance_conflict_min_confidence",
                    str(args.gmmap_instance_conflict_min_confidence),
                    "--gmmap_instance_conflict_min_weight",
                    str(args.gmmap_instance_conflict_min_weight),
                    "--gmmap_boundary_depth_absolute_m",
                    str(args.gmmap_boundary_depth_absolute_m),
                    "--gmmap_boundary_depth_relative",
                    str(args.gmmap_boundary_depth_relative),
                    "--gmmap_boundary_normal_cosine",
                    str(args.gmmap_boundary_normal_cosine),
                    "--gmmap_boundary_mark_radius_px",
                    str(args.gmmap_boundary_mark_radius_px),
                    "--gmmap_boundary_depth_tolerance_m",
                    str(args.gmmap_boundary_depth_tolerance_m),
                    "--gmmap_boundary_detail_voxel_m",
                    str(args.gmmap_boundary_detail_voxel_m),
                    "--gmmap_boundary_detail_min_points",
                    str(args.gmmap_boundary_detail_min_points),
                    "--gmmap_boundary_detail_max_components",
                    str(args.gmmap_boundary_detail_max_components),
                    "--gmmap_boundary_detail_max_total_components",
                    str(args.gmmap_boundary_detail_max_total_components),
                    "--gmmap_boundary_detail_covariance_floor",
                    str(args.gmmap_boundary_detail_covariance_floor),
                    "--gmmap_boundary_large_sigma_m",
                    str(args.gmmap_boundary_large_sigma_m),
            "--gmmap_boundary_support_sigma_scale",
            str(args.gmmap_boundary_support_sigma_scale),
                    "--gmmap_surface_label_boundary_support_sigma_scale",
                    str(args.gmmap_surface_label_boundary_support_sigma_scale),
                    "--gmmap_conflict_detail_min_points",
                    str(args.gmmap_conflict_detail_min_points),
                    "--gmmap_conflict_detail_max_children_per_parent",
                    str(args.gmmap_conflict_detail_max_children_per_parent),
                    "--gmmap_conflict_detail_max_components_per_frame",
                    str(args.gmmap_conflict_detail_max_components_per_frame),
                    "--gmmap_conflict_detail_max_total_components",
                    str(args.gmmap_conflict_detail_max_total_components),
                    "--gmmap_conflict_detail_covariance_floor",
                    str(args.gmmap_conflict_detail_covariance_floor),
                    "--gmmap_conflict_detail_max_sigma_m",
                    str(args.gmmap_conflict_detail_max_sigma_m),
                    "--gmmap_conflict_detail_min_confirmations",
                    str(args.gmmap_conflict_detail_min_confirmations),
                    "--gmmap_conflict_detail_min_instance_observations",
                    str(args.gmmap_conflict_detail_min_instance_observations),
                    "--gmmap_partition_min_points",
                    str(args.gmmap_partition_min_points),
                    "--gmmap_partition_activation_observations",
                    str(args.gmmap_partition_activation_observations),
                    "--gmmap_partition_rollback_contradictions",
                    str(args.gmmap_partition_rollback_contradictions),
                    "--gmmap_partition_max_children_per_parent",
                    str(args.gmmap_partition_max_children_per_parent),
                    "--gmmap_partition_max_total_children",
                    str(args.gmmap_partition_max_total_children),
                    "--gmmap_partition_covariance_floor",
                    str(args.gmmap_partition_covariance_floor),
                    "--gmmap_partition_max_sigma_m",
                    str(args.gmmap_partition_max_sigma_m),
                    "--gmmap_partition_support_sigma",
                    str(args.gmmap_partition_support_sigma),
                    "--gmmap_partition_association_weight",
                    str(args.gmmap_partition_association_weight),
                    "--gmmap_partition_decode_min_likelihood",
                    str(args.gmmap_partition_decode_min_likelihood),
                    "--gmmap_partition_override_margin",
                    str(args.gmmap_partition_override_margin),
                    "--gmmap_partition_mode_hellinger_max", str(args.gmmap_partition_mode_hellinger_max),
                    "--gmmap_partition_mode_gap_m", str(args.gmmap_partition_mode_gap_m),
                    "--gmmap_partition_activation_likelihood_ratio", str(args.gmmap_partition_activation_likelihood_ratio),
                    "--gmmap_responsibility_maximum_instances", str(args.gmmap_responsibility_maximum_instances),
                    "--gmmap_responsibility_minimum_points", str(args.gmmap_responsibility_minimum_points),
                    "--gmmap_responsibility_minimum_views", str(args.gmmap_responsibility_minimum_views),
                    "--gmmap_responsibility_minimum_depth_consistency", str(args.gmmap_responsibility_minimum_depth_consistency),
                    "--gmmap_responsibility_entropy_gate", str(args.gmmap_responsibility_entropy_gate),
                    "--gmmap_responsibility_minimum_separation", str(args.gmmap_responsibility_minimum_separation),
                    "--gmmap_responsibility_activation_log_bayes_factor", str(args.gmmap_responsibility_activation_log_bayes_factor),
                    "--gmmap_responsibility_split_log_bayes_factor", str(args.gmmap_responsibility_split_log_bayes_factor),
                    "--gmmap_responsibility_split_separation", str(args.gmmap_responsibility_split_separation),
                    "--gmmap_responsibility_rollback_contradictions", str(args.gmmap_responsibility_rollback_contradictions),
                    "--gmmap_responsibility_ridge", str(args.gmmap_responsibility_ridge),
                    "--gmmap_responsibility_maximum_linear_norm", str(args.gmmap_responsibility_maximum_linear_norm),
                    "--gmmap_responsibility_decode_temperature", str(args.gmmap_responsibility_decode_temperature),
                    "--gmmap_responsibility_tentative_minimum_modes", str(args.gmmap_responsibility_tentative_minimum_modes),
                    "--gmmap_responsibility_tentative_minimum_views", str(args.gmmap_responsibility_tentative_minimum_views),
                    "--gmmap_responsibility_split_covariance_floor", str(args.gmmap_responsibility_split_covariance_floor),
                    "--gmmap_responsibility_split_max_sigma_m", str(args.gmmap_responsibility_split_max_sigma_m),
                    "--gmmap_responsibility_split_max_per_frame", str(args.gmmap_responsibility_split_max_per_frame),
                    "--gmmap_responsibility_split_max_total", str(args.gmmap_responsibility_split_max_total),
                    "--gmmap_lineage_gmm_coreset_voxel_m", str(args.gmmap_lineage_gmm_coreset_voxel_m),
                    "--gmmap_lineage_gmm_incremental_model_voxel_m", str(args.gmmap_lineage_gmm_incremental_model_voxel_m),
                    "--gmmap_lineage_gmm_component_budget", str(args.gmmap_lineage_gmm_component_budget),
                    "--gmmap_lineage_gmm_covariance_floor_m", str(args.gmmap_lineage_gmm_covariance_floor_m),
                    "--gmmap_lineage_gmm_support_sigma", str(args.gmmap_lineage_gmm_support_sigma),
                    "--gmmap_lineage_gmm_minimum_points_per_component", str(args.gmmap_lineage_gmm_minimum_points_per_component),
                    "--gmmap_lineage_gmm_split_refinement_steps", str(args.gmmap_lineage_gmm_split_refinement_steps),
                    "--gmmap_lineage_gmm_size_exponent", str(args.gmmap_lineage_gmm_size_exponent),
                    "--gmmap_lineage_gmm_candidate_components", str(args.gmmap_lineage_gmm_candidate_components),
                    "--gmmap_lineage_gmm_chunk_size", str(args.gmmap_lineage_gmm_chunk_size),
                    "--gmmap_lineage_gmm_workers", str(args.gmmap_lineage_gmm_workers),
                    "--gmmap_lineage_gmm_effective_view_cap", str(args.gmmap_lineage_gmm_effective_view_cap),
                    "--gmmap_lineage_gmm_budget_rebalance_interval", str(args.gmmap_lineage_gmm_budget_rebalance_interval),
                    "--gmmap_lineage_gmm_budget_maintenance_operations", str(args.gmmap_lineage_gmm_budget_maintenance_operations),
                    "--gmmap_lineage_gmm_budget_fill_updates", str(args.gmmap_lineage_gmm_budget_fill_updates),
                    "--gmmap_lineage_gmm_conflict_consensus_ratio", str(args.gmmap_lineage_gmm_conflict_consensus_ratio),
                    "--gmmap_lineage_gmm_conflict_responsibility_power", str(args.gmmap_lineage_gmm_conflict_responsibility_power),
                    "--gmmap_lineage_gmm_conflict_minimum_probability", str(args.gmmap_lineage_gmm_conflict_minimum_probability),
                    "--gmmap_lineage_gmm_component_weight_mode", str(args.gmmap_lineage_gmm_component_weight_mode),
                    "--gmmap_lineage_gmm_decode_score_mode", str(args.gmmap_lineage_gmm_decode_score_mode),
                    "--gmmap_lineage_gmm_minimum_cell_views", str(args.gmmap_lineage_gmm_minimum_cell_views),
                    "--gmmap_lineage_gmm_boundary_voxel_m", str(args.gmmap_lineage_gmm_boundary_voxel_m),
                    "--gmmap_lineage_gmm_boundary_radius_m", str(args.gmmap_lineage_gmm_boundary_radius_m),
                    "--gmmap_lineage_gmm_boundary_minimum_views", str(args.gmmap_lineage_gmm_boundary_minimum_views),
                    "--gmmap_lineage_gmm_boundary_window_frames", str(args.gmmap_lineage_gmm_boundary_window_frames),
                    "--gmmap_lineage_gmm_boundary_orientation_consistency", str(args.gmmap_lineage_gmm_boundary_orientation_consistency),
                    "--gmmap_lineage_gmm_boundary_plane_side_epsilon_m", str(args.gmmap_lineage_gmm_boundary_plane_side_epsilon_m),
                    "--gmmap_lineage_gmm_boundary_crossing_penalty", str(args.gmmap_lineage_gmm_boundary_crossing_penalty),
                    "--gmmap_lineage_gmm_shape_merge_weight", str(args.gmmap_lineage_gmm_shape_merge_weight),
                    "--gmmap_sparse_semantic_voxel_m", str(args.gmmap_sparse_semantic_voxel_m),
                    "--gmmap_sparse_semantic_minimum_confidence", str(args.gmmap_sparse_semantic_minimum_confidence),
                    "--gmmap_sparse_semantic_minimum_views", str(args.gmmap_sparse_semantic_minimum_views),
                    "--gmmap_sparse_semantic_maximum_modes_per_object_class", str(args.gmmap_sparse_semantic_maximum_modes_per_object_class),
                    "--gmmap_sparse_semantic_override_minimum_score", str(args.gmmap_sparse_semantic_override_minimum_score),
                    "--gmmap_sparse_semantic_override_margin", str(args.gmmap_sparse_semantic_override_margin),
                    "--gmmap_sparse_semantic_decode_policy", str(args.gmmap_sparse_semantic_decode_policy),
                    "--gmmap_sparse_semantic_override_minimum_posterior", str(args.gmmap_sparse_semantic_override_minimum_posterior),
                    "--gmmap_sparse_semantic_override_bayes_factor", str(args.gmmap_sparse_semantic_override_bayes_factor),
                    "--gmmap_sparse_semantic_boundary_band_px", str(args.gmmap_sparse_semantic_boundary_band_px),
                    "--gmmap_sparse_semantic_small_region_pixels", str(args.gmmap_sparse_semantic_small_region_pixels),
                    "--gmmap_online_ovi_surface_min_stable_frames", str(args.gmmap_online_ovi_surface_min_stable_frames),
                    "--gmmap_online_ovi_surface_fit_interval", str(args.gmmap_online_ovi_surface_fit_interval),
                    "--gmmap_online_ovi_surface_validity_threshold", str(args.gmmap_online_ovi_surface_validity_threshold),
                    "--gmmap_online_ovi_surface_min_observed_points", str(args.gmmap_online_ovi_surface_min_observed_points),
                    "--gmmap_online_ovi_surface_query_threads", str(args.gmmap_online_ovi_surface_query_threads),
                    "--gmmap_track_first_window", str(args.gmmap_track_first_window),
                    "--gmmap_track_first_component_weight", str(args.gmmap_track_first_component_weight),
                    "--gmmap_track_first_reprojection_weight", str(args.gmmap_track_first_reprojection_weight),
                    "--gmmap_track_first_native_weight", str(args.gmmap_track_first_native_weight),
                    "--gmmap_track_first_aabb_weight", str(args.gmmap_track_first_aabb_weight),
                    "--gmmap_track_first_minimum_cues", str(args.gmmap_track_first_minimum_cues),
                    "--gmmap_track_first_strong_reprojection", str(args.gmmap_track_first_strong_reprojection),
                    "--gmmap_track_first_aabb_gap_m", str(args.gmmap_track_first_aabb_gap_m),
                    "--gmmap_track_first_min_confirmed_observations", str(args.gmmap_track_first_min_confirmed_observations),
                    "--gmmap_track_first_tentative_max_age", str(args.gmmap_track_first_tentative_max_age),
                    "--gmmap_track_first_commit_consensus_ratio", str(args.gmmap_track_first_commit_consensus_ratio),
                    "--gmmap_track_first_history_points", str(args.gmmap_track_first_history_points),
                    "--gmmap_track_first_depth_tolerance_m", str(args.gmmap_track_first_depth_tolerance_m),
                    "--gmmap_track_first_depth_tolerance_relative", str(args.gmmap_track_first_depth_tolerance_relative),
                    "--gmmap_track_first_support_points_total", str(args.gmmap_track_first_support_points_total),
                    "--gmmap_track_first_support_voxel_m", str(args.gmmap_track_first_support_voxel_m),
                    "--gmmap_track_first_projection_splat_radius_px", str(args.gmmap_track_first_projection_splat_radius_px),
                    "--gmmap_track_first_projection_min_support", str(args.gmmap_track_first_projection_min_support),
                    "--gmmap_track_first_tentative_max_misses", str(args.gmmap_track_first_tentative_max_misses),
                    "--gmmap_track_first_visible_contradiction_min_fraction", str(args.gmmap_track_first_visible_contradiction_min_fraction),
                    "--gmmap_track_first_visible_contradiction_max_overlap", str(args.gmmap_track_first_visible_contradiction_max_overlap),
                    "--gmmap_track_first_visible_contradiction_min_depth_consistency", str(args.gmmap_track_first_visible_contradiction_min_depth_consistency),
                    "--gmmap_track_first_transport_temperature", str(args.gmmap_track_first_transport_temperature),
                    "--gmmap_track_first_transport_iterations", str(args.gmmap_track_first_transport_iterations),
                    "--gmmap_graph_iterations", str(args.gmmap_graph_iterations),
                    "--gmmap_graph_k_neighbors", str(args.gmmap_graph_k_neighbors),
                    "--gmmap_graph_radius_scale", str(args.gmmap_graph_radius_scale),
                    "--gmmap_graph_smoothness", str(args.gmmap_graph_smoothness),
                    "--gmmap_graph_normal_cosine", str(args.gmmap_graph_normal_cosine),
                    "--gmmap_graph_max_scale_ratio", str(args.gmmap_graph_max_scale_ratio),
                    "--gmmap_graph_boundary_evidence",
                    str(args.gmmap_graph_boundary_evidence),
                    "--gmmap_structure_support_m2", str(args.gmmap_structure_support_m2),
                    "--gmmap_structure_graph_k", str(args.gmmap_structure_graph_k),
                    "--gmmap_structure_graph_radius_scale", str(args.gmmap_structure_graph_radius_scale),
                    "--gmmap_structure_graph_normal_cosine", str(args.gmmap_structure_graph_normal_cosine),
                    "--gmmap_structure_graph_max_scale_ratio", str(args.gmmap_structure_graph_max_scale_ratio),
                    "--gmmap_structure_graph_plane_distance_m", str(args.gmmap_structure_graph_plane_distance_m),
                    "--gmmap_structure_graph_m2", str(args.gmmap_structure_graph_m2),
                    "--gmmap_structure_boundary_cut", str(args.gmmap_structure_boundary_cut),
                    "--gmmap_structure_min_region_pixels", str(args.gmmap_structure_min_region_pixels),
                    "--gmmap_fusion_min_entity_pixels", str(args.gmmap_fusion_min_entity_pixels),
                    "--gmmap_fusion_min_intersection_pixels", str(args.gmmap_fusion_min_intersection_pixels),
                    "--gmmap_fusion_min_crop_fraction", str(args.gmmap_fusion_min_crop_fraction),
                    "--gmmap_fusion_min_region_purity", str(args.gmmap_fusion_min_region_purity),
                    "--gmmap_fusion_split_crop_fraction", str(args.gmmap_fusion_split_crop_fraction),
                    "--gmmap_fusion_split_region_purity", str(args.gmmap_fusion_split_region_purity),
                    "--gmmap_fusion_split_coverage", str(args.gmmap_fusion_split_coverage),
                    "--gmmap_fusion_boundary_band_pixels", str(args.gmmap_fusion_boundary_band_pixels),
                    "--gmmap_fusion_union_crop_coverage", str(args.gmmap_fusion_union_crop_coverage),
                    "--gmmap_fusion_union_region_purity", str(args.gmmap_fusion_union_region_purity),
                    "--gmmap_fusion_union_max_expansion", str(args.gmmap_fusion_union_max_expansion),
                    "--gmmap_fusion_confidence_min_support", str(args.gmmap_fusion_confidence_min_support),
                    "--gmmap_fusion_confidence_min_joint", str(args.gmmap_fusion_confidence_min_joint),
                    "--gmmap_fusion_confidence_split_joint", str(args.gmmap_fusion_confidence_split_joint),
                    "--gmmap_fusion_confidence_split_coverage", str(args.gmmap_fusion_confidence_split_coverage),
                    "--gmmap_fusion_confidence_boundary_band_pixels", str(args.gmmap_fusion_confidence_boundary_band_pixels),
                    "--gmmap_fusion_confidence_expansion_support", str(args.gmmap_fusion_confidence_expansion_support),
                    "--gmmap_fusion_confidence_max_expansion", str(args.gmmap_fusion_confidence_max_expansion),
                    "--gmmap_gaussian_instance_trace_window",
                    str(args.gmmap_gaussian_instance_trace_window),
                    "--gmmap_gaussian_instance_trace_maximum_instances",
                    str(args.gmmap_gaussian_instance_trace_maximum_instances),
                    "--gmmap_gaussian_instance_trace_max_points_per_entity",
                    str(args.gmmap_gaussian_instance_trace_max_points_per_entity),
                    "--gmmap_ovi_merge_auditor_minimum_confirmations",
                    str(args.gmmap_ovi_merge_auditor_minimum_confirmations),
                    "--gmmap_ovi_merge_auditor_rollback_contradictions",
                    str(args.gmmap_ovi_merge_auditor_rollback_contradictions),
                    "--gmmap_ovi_merge_auditor_window",
                    str(args.gmmap_ovi_merge_auditor_window),
                    "--gmmap_ovi_merge_auditor_minimum_bhattacharyya",
                    str(args.gmmap_ovi_merge_auditor_minimum_bhattacharyya),
                    "--gmmap_ovi_merge_auditor_minimum_rgb_contrast",
                    str(args.gmmap_ovi_merge_auditor_minimum_rgb_contrast),
                    "--gmmap_ovi_merge_auditor_minimum_depth_jump_m",
                    str(args.gmmap_ovi_merge_auditor_minimum_depth_jump_m),
                    "--gmmap_ovi_merge_auditor_minimum_aabb_gap_m",
                    str(args.gmmap_ovi_merge_auditor_minimum_aabb_gap_m),
                    "--gmmap_ovi_merge_auditor_minimum_trace_overlap",
                    str(args.gmmap_ovi_merge_auditor_minimum_trace_overlap),
                    "--gmmap_ovi_merge_auditor_minimum_reconnect_support",
                    str(args.gmmap_ovi_merge_auditor_minimum_reconnect_support),
                    "--gmmap_ovi_merge_auditor_minimum_reconnect_margin",
                    str(args.gmmap_ovi_merge_auditor_minimum_reconnect_margin),
                    "--gmmap_ovi_merge_auditor_maximum_children",
                    str(args.gmmap_ovi_merge_auditor_maximum_children),
                    "--gmmap_ovi_merge_auditor_maximum_pairs",
                    str(args.gmmap_ovi_merge_auditor_maximum_pairs),
                    "--gmmap_ovi_merge_auditor_maximum_points_per_observation",
                    str(args.gmmap_ovi_merge_auditor_maximum_points_per_observation),
                    "--gmmap_fine_reprojection_minimum_prior_coverage",
                    str(args.gmmap_fine_reprojection_minimum_prior_coverage),
                    "--gmmap_fine_reprojection_maximum_prior_area_ratio",
                    str(args.gmmap_fine_reprojection_maximum_prior_area_ratio),
                    "--gmmap_fine_reprojection_minimum_part_pixels",
                    str(args.gmmap_fine_reprojection_minimum_part_pixels),
                    "--gmmap_fine_reprojection_minimum_distinct_prior_parts",
                    str(args.gmmap_fine_reprojection_minimum_distinct_prior_parts),
                    "--vlm_name", "siglip-l-16-384",
                    "--seed", str(seed), "--deterministic",
                    "--log", "frozen-{}-controlled".format(args.dataset),
                ]
                if geometry_source == "ovi_depth":
                    mapping_command.extend(
                        ["--use_temp_geometrics", "--temp_geometrics_folder", str(geometry)]
                    )
                else:
                    mapping_command.extend(
                        ["--gmmap_entity_fusion", str(fusion_policy)]
                    )
                    if args.gmmap_fusion_drop_unsupported_crop:
                        mapping_command.append("--gmmap_fusion_drop_unsupported_crop")
                if args.gmmap_cuda and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_cuda")
                if args.gmmap_reuse_raycast_likelihoods and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_reuse_raycast_likelihoods")
                if args.async_artifact_writes:
                    mapping_command.append("--async_artifact_writes")
                if args.gmmap_boundary_adaptive and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_boundary_adaptive")
                if args.gmmap_spatial_anchors and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_spatial_anchors")
                if args.gmmap_conflict_detail and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_conflict_detail")
                if args.gmmap_reversible_partitions and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_reversible_partitions")
                if args.gmmap_partition_world_reparent and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_partition_world_reparent")
                if args.gmmap_responsibility_field and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_responsibility_field")
                if args.gmmap_responsibility_execute_splits and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_responsibility_execute_splits")
                if args.gmmap_responsibility_decode_tentative and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_responsibility_decode_tentative")
                if args.gmmap_identity_conditioned_lineage_gmm and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_identity_conditioned_lineage_gmm")
                if args.gmmap_preserve_ovi_semantic_raycast and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_preserve_ovi_semantic_raycast")
                if args.gmmap_final_ovi_surface_compaction and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_final_ovi_surface_compaction")
                if args.gmmap_online_ovi_surface_gmm and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_online_ovi_surface_gmm")
                if args.gmmap_online_ovi_surface_incremental and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_online_ovi_surface_incremental")
                if args.gmmap_online_ovi_surface_causal_commit and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_online_ovi_surface_causal_commit")
                if args.gmmap_online_ovi_surface_cell_query and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_online_ovi_surface_cell_query")
                if args.gmmap_parallel_ovi_gmmap_integration and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_parallel_ovi_gmmap_integration")
                if args.gmmap_lineage_gmm_minimum_cell_views_conflicts_only and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_minimum_cell_views_conflicts_only")
                if args.gmmap_lineage_gmm_conflict_fractional_responsibility and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_conflict_fractional_responsibility")
                if args.gmmap_lineage_gmm_drop_raw_cells and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_drop_raw_cells")
                if args.gmmap_lineage_gmm_boundary_topology and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_boundary_topology")
                if args.gmmap_lineage_gmm_boundary_oriented_planes and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_boundary_oriented_planes")
                if args.gmmap_lineage_gmm_boundary_oriented_splits and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_boundary_oriented_splits")
                if args.gmmap_lineage_gmm_boundary_hard_assignments and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_lineage_gmm_boundary_hard_assignments")
                if args.gmmap_gaussian_instance_trace and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_gaussian_instance_trace")
                if args.gmmap_ovi_merge_auditor and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_ovi_merge_auditor")
                if (
                    args.gmmap_fine_segment_reprojection
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_fine_segment_reprojection")
                if (
                    args.gmmap_ovi_merge_auditor_allow_cropformer_only_boundary
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_ovi_merge_auditor_allow_cropformer_only_boundary"
                    )
                if (
                    args.gmmap_ovi_merge_auditor_transfer_object_history
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_ovi_merge_auditor_transfer_object_history"
                    )
                if args.gmmap_sparse_semantic_cache_root is not None and backend == "gmmap_instance":
                    semantic_cache = args.gmmap_sparse_semantic_cache_root / scene
                    if not semantic_cache.is_dir():
                        raise FileNotFoundError(
                            "missing scene RADSeg cache: {}".format(semantic_cache)
                        )
                    mapping_command.extend([
                        "--gmmap_sparse_semantic_cache", str(semantic_cache.resolve())
                    ])
                if args.gmmap_track_first and backend == "gmmap_instance":
                    mapping_command.append("--gmmap_track_first")
                if (
                    args.gmmap_track_first_assignment_threshold is not None
                    and backend == "gmmap_instance"
                ):
                    mapping_command.extend([
                        "--gmmap_track_first_assignment_threshold",
                        str(args.gmmap_track_first_assignment_threshold),
                    ])
                if (
                    args.gmmap_track_first_observation_history
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_observation_history"
                    )
                if (
                    args.gmmap_track_first_robust_history
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_track_first_robust_history")
                if (
                    args.gmmap_track_first_group_source_observations
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_group_source_observations"
                    )
                if (
                    args.gmmap_track_first_native_continuity_guard
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_native_continuity_guard"
                    )
                if (
                    args.gmmap_track_first_confirmed_match_cascade
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_confirmed_match_cascade"
                    )
                if (
                    args.gmmap_track_first_visibility_conditioned_affinity
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_visibility_conditioned_affinity"
                    )
                if (
                    args.gmmap_track_first_visible_contradiction_gate
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_visible_contradiction_gate"
                    )
                if (
                    args.gmmap_track_first_retired_tentative_alias
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_track_first_retired_tentative_alias"
                    )
                if (
                    args.gmmap_track_first_sparse_transport
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_track_first_sparse_transport")
                if (
                    args.gmmap_track_first_projection_cuda
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_track_first_projection_cuda")
                if args.gmmap_observation_replay_dir and backend == "gmmap_instance":
                    mapping_command.extend(["--gmmap_observation_replay_dir", args.gmmap_observation_replay_dir])
                if (
                    args.gmmap_contested_parent_cannot_link
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_contested_parent_cannot_link")
                if (
                    args.gmmap_disable_global_one_to_one
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_disable_global_one_to_one")
                if (
                    args.gmmap_disable_boundary_conditioned_reuse
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_disable_boundary_conditioned_reuse"
                    )
                if (
                    args.gmmap_online_track_stabilization
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_online_track_stabilization")
                if (
                    args.gmmap_online_track_raw_boundary_constraints
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append(
                        "--gmmap_online_track_raw_boundary_constraints"
                    )
                if (
                    args.gmmap_disable_component_competition
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_disable_component_competition")
                if (
                    args.gmmap_preserve_details_far_objects
                    and backend == "gmmap_instance"
                ):
                    mapping_command.append("--gmmap_preserve_details_far_objects")
                if common_surface_cache is not None:
                    mapping_command.extend([
                        "--gmmap_common_surface_cache",
                        str(common_surface_cache),
                    ])
                common_surface_manifest = None
                if common_surface_cache is not None and common_surface_cache.is_file():
                    digest = hashlib.sha256()
                    with common_surface_cache.open("rb") as source:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            digest.update(chunk)
                    common_surface_manifest = {
                        "path": str(common_surface_cache),
                        "bytes": common_surface_cache.stat().st_size,
                        "sha256": digest.hexdigest(),
                    }
                sparse_semantic_manifest = None
                if args.gmmap_sparse_semantic_cache_root is not None:
                    semantic_cache = args.gmmap_sparse_semantic_cache_root / scene
                    provider_manifest = semantic_cache / "manifest.json"
                    if not provider_manifest.is_file():
                        raise FileNotFoundError(
                            "missing RADSeg cache manifest: {}".format(
                                provider_manifest
                            )
                        )
                    provider = json.loads(provider_manifest.read_text())
                    expected_frames = list(range(args.start, args.end, args.step))
                    if provider.get("selected_frames") != expected_frames:
                        raise ValueError(
                            "RADSeg cache frame protocol differs for {}".format(scene)
                        )
                    digest = hashlib.sha256(provider_manifest.read_bytes()).hexdigest()
                    sparse_semantic_manifest = {
                        "path": str(provider_manifest.resolve()),
                        "sha256": digest,
                        "provider": provider,
                    }
                if sensor_scope is not None:
                    mapping_command = [mapping_command[0], str(PROJECT_ROOT/'scripts/run-real-panoptic.py'),
                        '--sensor-input-manifest', str(args.sensor_only_scene_manifest),
                        '--upstream-entrypoint', mapping_command[1]] + mapping_command[2:]
                command_manifest = {
                    "mapping": mapping_command,
                    "gmmap_config_preset": args.gmmap_config_preset,
                    "gmmap_native_build": str(native_build),
                    "gmmap_native_bindings": native_binding_manifest,
                    "gpu_preflight": state,
                    "cuda_execution_probe": cuda_probe,
                    "gpu_policy": {
                        "allow_shared": args.allow_shared_gpu,
                        "minimum_free_mib": args.minimum_free_gpu_mib,
                        "observed_free_mib": free_gpu_mib,
                    },
                    "postprocess_device": args.postprocess_device,
                    "sensor_only_scope": sensor_scope,
                    "semantic_aggregation_policy": args.semantic_aggregation_policy,
                    "semantic_text_prompt_policy": args.semantic_text_prompt_policy,
                    "gmmap_semantic_decode": args.gmmap_semantic_decode,
                    "gmmap_common_surface_cache": common_surface_manifest,
                    "gmmap_sparse_semantic_cache": sparse_semantic_manifest,
                    "environment": {
                        key: environment[key]
                        for key in (
                            "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
                            "OVI_CHECKPOINT_ROOT", "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE",
                        )
                    },
                }
                if not args.dry_run:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    with (run_dir / "launcher.resolved.json").open("w") as destination:
                        json.dump(command_manifest, destination, indent=2, sort_keys=True)
                try:
                    mapping_is_complete = (
                        not args.rerun
                        and args.rerun_from != "mapping"
                        and (run_dir / "performance.json").is_file()
                    )
                    if not mapping_is_complete:
                        run_logged(
                            mapping_command, run_dir / "logs" / "mapping.log",
                            environment, args.dry_run,
                        )
                    if args.dry_run:
                        record["status"] = "dry_run"
                        records.append(record)
                        continue
                    if args.stop_after == "mapping":
                        record.update(
                            {
                                "status": "success",
                                "completed_stage": "mapping",
                                "run_dir": str(run_dir),
                            }
                        )
                        records.append(record)
                        with metrics_path.open("w") as destination:
                            json.dump({"records": [record]}, destination, indent=2, sort_keys=True)
                        continue
                    surface_dir = run_dir / "cropformer_inst"
                    surface = locate_one(
                        surface_dir,
                        [
                            "instance_mesh_*.ply",
                            "instance_mesh_gmmap_common_surface_*.ply",
                            "instance_points_gmmap_full_*.ply",
                        ],
                    )
                    semantics = locate_one(surface_dir, ["inst_sem_siglip-l-16-384_*.pkl"])
                    postprocess_dir = run_dir / "postprocessed"
                    postprocess_command = [
                        sys.executable, str(PROJECT_ROOT / "scripts" / "postprocess-ovi-run.py"),
                        "--surface", str(surface), "--instance-semantics", str(semantics),
                        "--gt-instance", str(gt_instance), "--output-dir", str(postprocess_dir),
                        "--device", args.postprocess_device,
                        "--task", evaluation_task,
                        "--semantic-aggregation-policy",
                        args.semantic_aggregation_policy,
                        "--semantic-text-prompt-policy",
                        args.semantic_text_prompt_policy,
                    ]
                    if (
                        args.gmmap_sparse_semantic_cache_root is not None
                        and backend == "gmmap_instance"
                    ):
                        postprocess_command.extend([
                            "--sparse-semantic-map",
                            str(run_dir / "serialized_map" / "map.gmmap"),
                            "--sparse-semantic-decode-policy",
                            str(args.gmmap_sparse_semantic_decode_policy),
                            "--sparse-semantic-minimum-posterior",
                            str(args.gmmap_sparse_semantic_override_minimum_posterior),
                            "--sparse-semantic-bayes-factor",
                            str(args.gmmap_sparse_semantic_override_bayes_factor),
                        ])
                    postprocess_is_complete = (
                        not args.rerun
                        and args.rerun_from not in ("mapping", "postprocess")
                        and prior_stage in STAGE_RANK
                        and STAGE_RANK[prior_stage] >= STAGE_RANK["postprocess"]
                        and (postprocess_dir / "instance_map_gt.ply").is_file()
                        and (postprocess_dir / "semantic_map_gt.ply").is_file()
                    )
                    if not postprocess_is_complete:
                        run_logged(
                            postprocess_command, run_dir / "logs" / "postprocess.log",
                            environment, False,
                        )
                    semantic_prediction = postprocess_dir / "semantic_map_gt.ply"
                    if args.gmmap_semantic_decode == "compact_winner":
                        compact_dir = run_dir / "compact_semantics"
                        compact_prediction = (
                            compact_dir / "semantic_map_gt_compact_winner.ply"
                        )
                        compact_command = [
                            sys.executable,
                            str(
                                PROJECT_ROOT
                                / "scripts"
                                / "postprocess-gmmap-compact-semantics.py"
                            ),
                            "--map", str(run_dir / "serialized_map" / "map.gmmap"),
                            "--surface", str(surface),
                            "--instance-semantics", str(semantics),
                            "--gt-instance", str(gt_instance),
                            "--gt-semantic", str(gt_semantic),
                            "--output-dir", str(compact_dir),
                            "--device", args.postprocess_device,
                            "--top-k", str(args.gmmap_top_k),
                            # Development ablation selected the direct winner;
                            # graph output remains saved but is not cherry-picked.
                            "--graph-iterations", "1",
                        ]
                        compact_is_complete = (
                            postprocess_is_complete
                            and compact_prediction.is_file()
                            and (compact_dir / "metrics.json").is_file()
                        )
                        if not compact_is_complete:
                            run_logged(
                                compact_command,
                                run_dir / "logs" / "compact_semantics.log",
                                environment,
                                False,
                            )
                        semantic_prediction = compact_prediction
                    if args.stop_after == "postprocess":
                        record.update(
                            {
                                "status": "success",
                                "completed_stage": "postprocess",
                                "run_dir": str(run_dir),
                            }
                        )
                        records.append(record)
                        with metrics_path.open("w") as destination:
                            json.dump({"records": [record]}, destination, indent=2, sort_keys=True)
                        continue
                    evaluate_command = [
                        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate-ovi-scene.py"),
                        "--scene", scene, "--seed", str(seed),
                        "--gt-instance", str(gt_instance), "--gt-semantic", str(gt_semantic),
                        "--pred-instance", str(postprocess_dir / "instance_map_gt.ply"),
                        "--pred-semantic", str(semantic_prediction),
                        "--work-dir", str(run_dir / "evaluation"),
                        "--output", str(run_dir / "scene_metrics.json"),
                        "--task", evaluation_task,
                    ]
                    run_logged(
                        evaluate_command, run_dir / "logs" / "evaluation.log",
                        environment, False,
                    )
                    with (run_dir / "scene_metrics.json").open() as source:
                        evaluated = json.load(source)
                    evaluated["method"] = method
                    evaluated["semantic_decode"] = args.gmmap_semantic_decode
                    evaluated["status"] = "success"
                    evaluated["completed_stage"] = "evaluate"
                    record = evaluated
                except Exception as error:
                    record.update(
                        {
                            "status": "failed",
                            "failure": {
                                "stage": "mapping_postprocess_or_evaluation",
                                "reason": repr(error),
                                "traceback": traceback.format_exc(),
                            },
                        }
                    )
                records.append(record)
                with metrics_path.open("w") as destination:
                    json.dump({"records": [record]}, destination, indent=2, sort_keys=True)

    summary = {"records": records}
    runs_root.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        with (runs_root / "metrics_per_scene.json").open("w") as destination:
            json.dump(summary, destination, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
