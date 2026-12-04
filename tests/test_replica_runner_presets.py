from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def test_indoor_locked_preset_matches_structure_development_configuration():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    assert module["GMMAP_PRESETS"]["indoor_locked_v1"] == {
        "gmmap_lock_threshold": 0.25,
        "gmmap_max_mahalanobis_squared": 4.0,
        "gmmap_min_gaussian_length": 0.08,
        "gmmap_boundary_adaptive": True,
    }


def test_online_track_preset_freezes_causal_graph_and_geometry():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    preset = module["GMMAP_PRESETS"]["indoor_online_track_v1"]
    assert preset == {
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
    }


def test_online_track_v2_uses_raw_cropformer_only_for_cannot_link():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    v1 = module["GMMAP_PRESETS"]["indoor_online_track_v1"]
    v2 = module["GMMAP_PRESETS"]["indoor_online_track_v2"]
    assert {key: value for key, value in v2.items() if key != "gmmap_online_track_raw_boundary_constraints"} == {
        key: value for key, value in v1.items() if key != "gmmap_online_track_raw_boundary_constraints"
    }
    assert v1["gmmap_online_track_raw_boundary_constraints"] is False
    assert v2["gmmap_online_track_raw_boundary_constraints"] is True


def test_online_anchor_preset_changes_only_low_dimensional_instance_support():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    track = module["GMMAP_PRESETS"]["indoor_online_track_v1"]
    anchor = module["GMMAP_PRESETS"]["indoor_online_anchor_v1"]
    assert {key: anchor[key] for key in track} == track
    assert anchor["gmmap_spatial_anchors"] is True
    assert anchor["gmmap_spatial_anchor_voxel_m"] == 0.06
    assert anchor["gmmap_spatial_anchor_min_decode_observations"] == 2
    assert anchor["gmmap_spatial_anchor_max_total"] == 32768
    assert not any("semantic" in key or "siglip" in key for key in anchor)


def test_conflict_detail_preset_replaces_grid_anchors_with_native_children():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    track = module["GMMAP_PRESETS"]["indoor_online_track_v1"]
    detail = module["GMMAP_PRESETS"]["indoor_conflict_detail_v1"]
    assert {key: detail[key] for key in track} == track
    assert detail["gmmap_spatial_anchors"] is False
    assert detail["gmmap_conflict_detail"] is True
    assert detail["gmmap_conflict_detail_max_children_per_parent"] == 4
    assert detail["gmmap_conflict_detail_max_sigma_m"] == 0.08
    assert not any("semantic" in key or "siglip" in key for key in detail)


def test_conflict_detail_v2_adds_only_contested_parent_cannot_link():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    first = module["GMMAP_PRESETS"]["indoor_conflict_detail_v1"]
    second = module["GMMAP_PRESETS"]["indoor_conflict_detail_v2"]
    assert {
        key: value for key, value in second.items()
        if key != "gmmap_contested_parent_cannot_link"
    } == first
    assert second["gmmap_contested_parent_cannot_link"] is True


def test_reversible_partition_preset_keeps_geometry_adaptive_and_auditable():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    preset = module["GMMAP_PRESETS"]["indoor_reversible_partition_v1"]
    assert preset["gmmap_reversible_partitions"] is True
    assert preset["gmmap_spatial_anchors"] is False
    assert preset["gmmap_conflict_detail"] is False
    assert preset["gmmap_partition_activation_observations"] == 3
    assert preset["gmmap_partition_rollback_contradictions"] == 3
    assert preset["gmmap_partition_max_children_per_parent"] == 4
    assert preset["gmmap_fusion_confidence_max_expansion"] == 1.20
    assert not any("semantic" in key or "siglip" in key for key in preset)


def test_reversible_base_preset_is_an_explicit_no_partition_control():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    preset = module["GMMAP_PRESETS"]["indoor_reversible_base_v1"]
    assert preset["gmmap_reversible_partitions"] is False
    assert preset["gmmap_online_track_stabilization"] is True
    assert preset["gmmap_conflict_detail"] is False


def test_track_first_history_v3_preserves_v1_and_enables_bounded_rgbd_memory():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    legacy = module["GMMAP_PRESETS"]["indoor_track_first_v1"]
    history = module["GMMAP_PRESETS"]["indoor_track_first_history_v3"]
    for key, value in legacy.items():
        assert history[key] == value
    assert "gmmap_track_first_observation_history" not in legacy
    assert history["gmmap_track_first_observation_history"] is True
    assert history["gmmap_track_first_min_confirmed_observations"] == 3
    assert history["gmmap_track_first_tentative_max_age"] == 10
    assert history["gmmap_track_first_history_points"] == 256
    assert not any("semantic" in key or "siglip" in key for key in history)


def test_track_first_history_partition_v3_changes_decode_only():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    base = module["GMMAP_PRESETS"]["indoor_track_first_history_v3"]
    partition = module["GMMAP_PRESETS"][
        "indoor_track_first_history_partition_v3"
    ]
    for key, value in base.items():
        if key != "gmmap_reversible_partitions":
            assert partition[key] == value
    assert base["gmmap_reversible_partitions"] is False
    assert partition["gmmap_reversible_partitions"] is True
    assert partition["gmmap_partition_world_reparent"] is True


def test_track_first_robust_v4_removes_label_feedback_and_keeps_partition_decode_only():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    base = module["GMMAP_PRESETS"]["indoor_track_first_robust_v4"]
    partition = module["GMMAP_PRESETS"][
        "indoor_track_first_robust_partition_v4"
    ]
    assert base["gmmap_track_first_robust_history"] is True
    assert base["gmmap_track_first_native_weight"] == 0.0
    assert base["gmmap_track_first_support_points_total"] == 2048
    assert base["gmmap_track_first_tentative_max_misses"] == 10
    for key, value in base.items():
        if key != "gmmap_reversible_partitions":
            assert partition[key] == value
    assert base["gmmap_reversible_partitions"] is False
    assert partition["gmmap_reversible_partitions"] is True
    assert partition["gmmap_partition_world_reparent"] is True
    assert not any("semantic" in key or "siglip" in key for key in base)


def test_track_first_consensus_v5_separates_proposal_and_map_thresholds():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    v4 = module["GMMAP_PRESETS"]["indoor_track_first_robust_v4"]
    v5 = module["GMMAP_PRESETS"]["indoor_track_first_consensus_v5"]
    assert v5["gmmap_lock_threshold"] == v4["gmmap_lock_threshold"] == .25
    assert v5["gmmap_track_first_assignment_threshold"] == .18
    assert v5["gmmap_track_first_group_source_observations"] is True
    assert {
        key: value for key, value in v5.items()
        if key not in {
            "gmmap_track_first_assignment_threshold",
            "gmmap_track_first_group_source_observations",
        }
    } == v4


def test_track_first_v6_adds_only_a_committed_object_prior_weight():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    v5 = module["GMMAP_PRESETS"]["indoor_track_first_consensus_v5"]
    v6 = module["GMMAP_PRESETS"]["indoor_track_first_committed_prior_v6"]
    changed = {
        key for key in set(v5).union(v6) if v5.get(key) != v6.get(key)
    }
    assert changed == {
        "gmmap_track_first_component_weight",
        "gmmap_track_first_reprojection_weight",
        "gmmap_track_first_native_weight",
    }
    assert v6["gmmap_track_first_native_weight"] == .15
    assert v6["gmmap_track_first_assignment_threshold"] == .18


def test_track_first_v7_adds_only_observation_supported_native_continuity():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    presets = module["GMMAP_PRESETS"]
    for suffix in ("", "_partition"):
        v6 = presets[f"indoor_track_first_committed_prior{suffix}_v6"]
        v7 = presets[f"indoor_track_first_continuity_guard{suffix}_v7"]
        changed = {
            key for key in set(v6).union(v7) if v6.get(key) != v7.get(key)
        }
        assert changed == {"gmmap_track_first_native_continuity_guard"}
        assert v7["gmmap_track_first_native_continuity_guard"] is True


def test_track_first_v8_adds_only_visibility_conditioned_match_cascade():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    presets = module["GMMAP_PRESETS"]
    expected = {
        "gmmap_track_first_confirmed_match_cascade",
        "gmmap_track_first_visibility_conditioned_affinity",
        "gmmap_track_first_visible_contradiction_gate",
        "gmmap_track_first_visible_contradiction_min_fraction",
        "gmmap_track_first_visible_contradiction_max_overlap",
        "gmmap_track_first_visible_contradiction_min_depth_consistency",
    }
    for suffix in ("", "_partition"):
        v7 = presets[f"indoor_track_first_continuity_guard{suffix}_v7"]
        v8 = presets[f"indoor_track_first_visibility_cascade{suffix}_v8"]
        changed = {
            key for key in set(v7).union(v8) if v7.get(key) != v8.get(key)
        }
        assert changed == expected
        assert v8["gmmap_track_first_confirmed_match_cascade"] is True
        assert v8["gmmap_track_first_visibility_conditioned_affinity"] is True
        assert v8["gmmap_track_first_visible_contradiction_gate"] is True


def test_track_first_v9_adds_only_retired_tentative_consensus_alias():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    presets = module["GMMAP_PRESETS"]
    for suffix in ("", "_partition"):
        v8 = presets[f"indoor_track_first_visibility_cascade{suffix}_v8"]
        v9 = presets[f"indoor_track_first_consensus_alias{suffix}_v9"]
        changed = {
            key for key in set(v8).union(v9) if v8.get(key) != v9.get(key)
        }
        assert changed == {"gmmap_track_first_retired_tentative_alias"}
        assert v9["gmmap_track_first_retired_tentative_alias"] is True


def test_v10_adds_semantic_free_responsibility_ot_and_performance_io():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    presets = module["GMMAP_PRESETS"]
    v9 = presets["indoor_track_first_consensus_alias_v9"]
    v10 = presets["indoor_responsibility_ot_v10"]
    for key, value in v9.items():
        assert v10[key] == value
    assert v10["gmmap_responsibility_field"] is True
    assert v10["gmmap_track_first_sparse_transport"] is True
    assert v10["gmmap_reversible_partitions"] is False
    assert v10["gmmap_spatial_anchors"] is False
    assert v10["gmmap_conflict_detail"] is False
    assert v10["async_artifact_writes"] is True
    assert not any("semantic" in key or "siglip" in key for key in v10)


def test_ovi_association_ablation_reuses_v10_decode_without_trackfirst():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    method = module["METHODS"]["gmmap_ovi_assoc"]
    assert method == ("gmmap_instance", "common_surface", "ovi_depth", None)
    assert module["ASSOCIATION_SOURCES"]["gmmap_ovi_assoc"] == "ovi_shadow"
    preset = module["GMMAP_PRESETS"][
        "indoor_ovi_association_responsibility_v1"
    ]
    assert preset["gmmap_track_first"] is False
    assert preset["gmmap_track_first_sparse_transport"] is False
    assert preset["gmmap_responsibility_field"] is True
    assert preset["gmmap_boundary_adaptive"] is True
    assert not any("semantic" in key or "siglip" in key for key in preset)


def test_ovi_instance_gmm_is_identity_conditioned_representation_control():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    assert module["METHODS"]["gmmap_ovi_instance_gmm"] == (
        "gmmap_instance", "common_surface", "ovi_depth", None
    )
    assert module["ASSOCIATION_SOURCES"]["gmmap_ovi_instance_gmm"] == (
        "ovi_label_lineage"
    )
    preset = module["GMMAP_PRESETS"]["indoor_ovi_instance_gmm_2048_v1"]
    assert preset["gmmap_identity_conditioned_lineage_gmm"] is True
    assert preset["gmmap_lineage_gmm_component_budget"] == 2048
    assert preset["gmmap_lineage_gmm_coreset_voxel_m"] == .01
    assert preset["gmmap_preserve_ovi_semantic_raycast"] is True
    assert preset["gmmap_responsibility_field"] is False
    assert preset["gmmap_track_first"] is False
    assert preset["gmmap_reversible_partitions"] is False
    assert preset["gmmap_spatial_anchors"] is False
    assert "gmmap_final_ovi_surface_compaction" not in preset
    surface = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_surface_v2"
    ]
    changed = {
        key for key in set(preset).union(surface)
        if preset.get(key) != surface.get(key)
    }
    assert changed == {"gmmap_final_ovi_surface_compaction"}
    source_faithful = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_surface_v3"
    ]
    assert source_faithful == surface
    exact_surface = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_surface_v4"
    ]
    assert exact_surface == source_faithful
    online = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_online_stable_v1"
    ]
    changed = {
        key for key in set(preset).union(online)
        if preset.get(key) != online.get(key)
    }
    assert changed == {
        "gmmap_final_ovi_surface_compaction",
        "gmmap_online_ovi_surface_gmm",
        "gmmap_online_ovi_surface_min_stable_frames",
        "gmmap_online_ovi_surface_fit_interval",
    }
    assert online["gmmap_final_ovi_surface_compaction"] is False
    assert online["gmmap_online_ovi_surface_min_stable_frames"] == 3
    assert online["gmmap_online_ovi_surface_fit_interval"] == 50
    incremental = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v2"
    ]
    assert incremental["gmmap_online_ovi_surface_incremental"] is True
    assert incremental["gmmap_online_ovi_surface_validity_threshold"] == .1
    assert incremental["gmmap_lineage_gmm_effective_view_cap"] == 8
    assert incremental["gmmap_lineage_gmm_incremental_model_voxel_m"] == .04
    assert incremental["gmmap_lineage_gmm_budget_rebalance_interval"] == 10
    assert incremental["gmmap_lineage_gmm_budget_maintenance_operations"] == 16
    assert incremental["gmmap_final_ovi_surface_compaction"] is False
    assert incremental["gmmap_preserve_ovi_semantic_raycast"] is True
    causal_commit = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v3"
    ]
    changed = {
        key for key in set(incremental).union(causal_commit)
        if incremental.get(key) != causal_commit.get(key)
    }
    assert changed == {
        "gmmap_online_ovi_surface_causal_commit",
        "gmmap_online_ovi_surface_min_observed_points",
    }
    assert causal_commit["gmmap_online_ovi_surface_causal_commit"] is True
    assert causal_commit["gmmap_online_ovi_surface_min_observed_points"] == 16
    conflict_consensus = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v4"
    ]
    changed = {
        key for key in set(causal_commit).union(conflict_consensus)
        if causal_commit.get(key) != conflict_consensus.get(key)
    }
    assert changed == {"gmmap_lineage_gmm_conflict_consensus_ratio"}
    assert conflict_consensus["gmmap_lineage_gmm_conflict_consensus_ratio"] == .75


def test_v14_audits_ovi_merges_without_changing_semantic_frontend():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    base = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ]
    audited = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v14_reversible_merge_audit"
    ]
    changed = {
        key for key in set(base).union(audited)
        if base.get(key) != audited.get(key)
    }
    assert changed == {
        "gmmap_gaussian_instance_trace",
        "gmmap_gaussian_instance_trace_window",
        "gmmap_gaussian_instance_trace_maximum_instances",
        "gmmap_gaussian_instance_trace_max_points_per_entity",
        "gmmap_ovi_merge_auditor",
        "gmmap_ovi_merge_auditor_minimum_confirmations",
        "gmmap_ovi_merge_auditor_rollback_contradictions",
        "gmmap_ovi_merge_auditor_window",
        "gmmap_ovi_merge_auditor_minimum_bhattacharyya",
        "gmmap_ovi_merge_auditor_minimum_rgb_contrast",
        "gmmap_ovi_merge_auditor_minimum_depth_jump_m",
        "gmmap_ovi_merge_auditor_minimum_aabb_gap_m",
        "gmmap_ovi_merge_auditor_minimum_trace_overlap",
        "gmmap_ovi_merge_auditor_maximum_children",
        "gmmap_ovi_merge_auditor_maximum_pairs",
        "gmmap_ovi_merge_auditor_maximum_points_per_observation",
    }
    assert audited["gmmap_identity_conditioned_lineage_gmm"] is True
    assert audited["gmmap_gaussian_instance_trace"] is True
    assert audited["gmmap_ovi_merge_auditor"] is True
    assert not any(
        "sparse_semantic" in key or "radseg" in key
        for key in audited
    )
    cropformer = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v15_cropformer_cannot_link"
    ]
    assert {
        key for key in set(audited).union(cropformer)
        if audited.get(key) != cropformer.get(key)
    } == {"gmmap_ovi_merge_auditor_allow_cropformer_only_boundary"}
    two_view = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v16_two_view_cannot_link"
    ]
    assert {
        key for key in set(cropformer).union(two_view)
        if cropformer.get(key) != two_view.get(key)
    } == {"gmmap_ovi_merge_auditor_minimum_confirmations"}
    assert two_view["gmmap_ovi_merge_auditor_minimum_confirmations"] == 2
    transfer = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v17_split_state_transfer"
    ]
    assert {
        key for key in set(two_view).union(transfer)
        if two_view.get(key) != transfer.get(key)
    } == {"gmmap_ovi_merge_auditor_transfer_object_history"}
    assert transfer["gmmap_ovi_merge_auditor_transfer_object_history"] is True
    root_partition = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v18_root_partition"
    ]
    assert root_partition == transfer
    reconnect = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect"
    ]
    assert reconnect["gmmap_ovi_merge_auditor_minimum_reconnect_support"] == .08
    assert reconnect["gmmap_ovi_merge_auditor_minimum_reconnect_margin"] == .05
    assert reconnect["gmmap_ovi_merge_auditor_transfer_object_history"] is False


def test_fine_reprojection_v20_changes_only_causal_proposal_partition():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    v19 = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v19_split_reconnect"
    ]
    v20 = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v20_fine_reprojection"
    ]
    changed = {
        key for key in set(v19).union(v20)
        if v19.get(key) != v20.get(key)
    }
    assert changed == {
        "gmmap_fine_segment_reprojection",
        "gmmap_fine_reprojection_minimum_prior_coverage",
        "gmmap_fine_reprojection_maximum_prior_area_ratio",
        "gmmap_fine_reprojection_minimum_part_pixels",
    }
    assert v20["gmmap_fine_segment_reprojection"] is True
    assert v20["gmmap_fine_reprojection_minimum_prior_coverage"] == .8
    assert v20["gmmap_fine_reprojection_maximum_prior_area_ratio"] == 1.2
    assert v20["gmmap_fine_reprojection_minimum_part_pixels"] == 100
    assert not any("semantic" in key or "siglip" in key for key in changed)


def test_v22_detail_ablation_changes_only_spatial_resolution_and_allocation():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    presets = module["GMMAP_PRESETS"]
    base = presets[
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ]
    expected = {
        "indoor_ovi_instance_gmm_2048_incremental_v22a_fine_coreset": {
            "gmmap_lineage_gmm_incremental_model_voxel_m",
        },
        "indoor_ovi_instance_gmm_2048_incremental_v22b_small_mode_capacity": {
            "gmmap_lineage_gmm_minimum_points_per_component",
        },
        "indoor_ovi_instance_gmm_2048_incremental_v22c_fine_small_modes": {
            "gmmap_lineage_gmm_incremental_model_voxel_m",
            "gmmap_lineage_gmm_minimum_points_per_component",
        },
        "indoor_ovi_instance_gmm_2048_incremental_v22d_fair_fine_modes": {
            "gmmap_lineage_gmm_incremental_model_voxel_m",
            "gmmap_lineage_gmm_minimum_points_per_component",
            "gmmap_lineage_gmm_size_exponent",
        },
    }
    for name, keys in expected.items():
        candidate = presets[name]
        changed = {
            key for key in set(base).union(candidate)
            if base.get(key) != candidate.get(key)
        }
        assert changed == keys
        assert candidate["gmmap_lineage_gmm_component_budget"] == 2048
        assert candidate["gmmap_preserve_ovi_semantic_raycast"] is True
        assert candidate.get("gmmap_ovi_merge_auditor", False) is False


def test_multi_prior_v21_changes_only_the_instance_ap_split_guard():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    v20 = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v20_fine_reprojection"
    ]
    v21 = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v21_multi_prior_reprojection"
    ]
    assert {
        key for key in set(v20).union(v21)
        if v20.get(key) != v21.get(key)
    } == {"gmmap_fine_reprojection_minimum_distinct_prior_parts"}
    assert v21["gmmap_fine_reprojection_minimum_distinct_prior_parts"] == 2


def test_ovi_label_lineage_ablation_uses_sparse_dynamic_resolver():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    method = module["METHODS"]["gmmap_ovi_lineage"]
    assert method == ("gmmap_instance", "common_surface", "ovi_depth", None)
    assert (
        module["ASSOCIATION_SOURCES"]["gmmap_ovi_lineage"]
        == "ovi_label_lineage"
    )
    preset = module["GMMAP_PRESETS"]["indoor_ovi_label_lineage_v2"]
    assert preset["gmmap_track_first"] is False
    assert preset["gmmap_top_k"] == 8
    assert preset["gmmap_responsibility_field"] is True
    assert preset["gmmap_graph_iterations"] == 0
    assert not any("semantic" in key or "siglip" in key for key in preset)
    local = module["GMMAP_PRESETS"][
        "indoor_ovi_label_lineage_local_modes_v3"
    ]
    assert local["gmmap_responsibility_decode_tentative"] is True
    assert local["gmmap_responsibility_maximum_instances"] == 8
    conservative = module["GMMAP_PRESETS"][
        "indoor_ovi_label_lineage_conservative_modes_v4"
    ]
    assert conservative["gmmap_responsibility_tentative_minimum_modes"] == 2
    assert conservative["gmmap_responsibility_tentative_minimum_views"] == 2


def test_structural_methods_do_not_select_ovi_depth_geometry():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    for name in (
        "gmmap_struct_crop",
        "gmmap_struct_intersection",
        "gmmap_struct_union",
        "gmmap_struct_adaptive",
        "gmmap_struct_confidence",
    ):
        backend, condition, geometry_source, _ = module["METHODS"][name]
        assert backend == "gmmap_instance"
        assert condition == "common_surface"
        assert geometry_source == "gmmap_structure"


def test_v9_oriented_boundary_changes_only_boundary_decoder_contract():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    old = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v8_boundary"
    ]
    new = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v9_oriented_boundary"
    ]
    changed = {
        key for key in set(old).union(new) if old.get(key) != new.get(key)
    }
    assert changed == {
        "gmmap_lineage_gmm_boundary_oriented_planes",
        "gmmap_lineage_gmm_boundary_orientation_consistency",
        "gmmap_lineage_gmm_boundary_plane_side_epsilon_m",
        "gmmap_lineage_gmm_boundary_crossing_penalty",
    }
    assert new["gmmap_lineage_gmm_boundary_oriented_planes"] is True
    assert new["gmmap_lineage_gmm_boundary_crossing_penalty"] == 3.0


def test_v10_budgeted_boundary_changes_only_causal_budget_schedule():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    old = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v9_oriented_boundary"
    ]
    new = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v10_budgeted_boundary"
    ]
    changed = {
        key for key in set(old).union(new) if old.get(key) != new.get(key)
    }
    assert changed == {"gmmap_lineage_gmm_budget_fill_updates"}
    assert new["gmmap_lineage_gmm_budget_fill_updates"] == 50


def test_v11_boundary_split_changes_only_split_policy():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    old = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v10_budgeted_boundary"
    ]
    new = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v11_boundary_split"
    ]
    changed = {
        key for key in set(old).union(new) if old.get(key) != new.get(key)
    }
    assert changed == {"gmmap_lineage_gmm_boundary_oriented_splits"}
    assert new["gmmap_lineage_gmm_boundary_oriented_splits"] is True


def test_v12_hard_seed_changes_only_assignment_policy():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    old = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v10_budgeted_boundary"
    ]
    new = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ]
    changed = {
        key for key in set(old).union(new) if old.get(key) != new.get(key)
    }
    assert changed == {"gmmap_lineage_gmm_boundary_hard_assignments"}
    assert new["gmmap_lineage_gmm_boundary_hard_assignments"] is True


def test_v13_keeps_v12_identity_and_adds_calibrated_local_semantics():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    old = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ]
    new = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v13_boundary_semantic_bayes"
    ]
    assert all(new[key] == value for key, value in old.items())
    assert new["gmmap_sparse_semantic_decode_policy"] == "confidence_bayes"
    assert new["gmmap_sparse_semantic_override_bayes_factor"] == 5.0
    assert new["gmmap_sparse_semantic_override_minimum_posterior"] == .5


def test_v23_prompt_ensemble_changes_only_object_text_decision():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    base = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v12_hard_seed_soft_budget"
    ]
    candidate = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v23_prompt_ensemble"
    ]
    assert candidate["semantic_text_prompt_policy"] == "indoor_confidence_gate"
    assert {
        key: value for key, value in candidate.items()
        if key != "semantic_text_prompt_policy"
    } == base


def test_v26_changes_only_v25_same_instance_component_aggregation():
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    v25 = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder"
    ]
    v26 = module["GMMAP_PRESETS"][
        "indoor_ovi_instance_gmm_2048_incremental_v26_responsibility_max"
    ]
    changed = {
        key for key in set(v25).union(v26) if v25.get(key) != v26.get(key)
    }
    assert changed == {"gmmap_lineage_gmm_decode_score_mode"}
    assert v25["gmmap_lineage_gmm_decode_score_mode"] == "occupancy_support"
    assert v26["gmmap_lineage_gmm_decode_score_mode"] == "max_occupancy_support"
    assert v26["gmmap_lineage_gmm_component_weight_mode"] == (
        "responsibility_confidence"
    )


def test_launcher_manifest_records_object_semantic_policies():
    source = (ROOT / "scripts" / "run-replica-benchmark.py").read_text()
    assert '"semantic_aggregation_policy": args.semantic_aggregation_policy' in source
    assert '"semantic_text_prompt_policy": args.semantic_text_prompt_policy' in source


def test_structure_run_validator_rejects_implicit_or_wrong_values():
    module = runpy.run_path(
        str(ROOT / "scripts" / "validate-gmmap-structure-run.py")
    )
    command = [
        "mapping.py",
        "--gmmap_lock_threshold", "0.25",
        "--gmmap_boundary_adaptive",
        "--gmmap_entity_fusion", "union",
    ]
    assert module["command_value"](command, "--gmmap_lock_threshold") == "0.25"
    assert module["command_value"](command, "--gmmap_boundary_adaptive") is True
    assert module["command_value"](command, "--gmmap_max_mahalanobis_squared") is None
