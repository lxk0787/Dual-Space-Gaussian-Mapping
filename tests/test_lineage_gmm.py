import numpy as np
import pytest

from gmmapro.representation import LineageGaussianBank, LineageGMMConfig
from gmmapro.representation.incremental_instance_gmm import (
    IncrementalObjectMixture,
    WeightedSurfaceCell,
)


def _config(**overrides):
    values = dict(
        enabled=True,
        coreset_voxel_m=0.02,
        component_budget=16,
        covariance_floor_m=0.01,
        support_sigma=3.0,
        minimum_points_per_component=2,
        split_refinement_steps=1,
        candidate_components=16,
        chunk_size=32,
    )
    values.update(overrides)
    return LineageGMMConfig(**values)


def _cluster(center):
    offsets = np.asarray(
        [
            [-0.03, -0.03, 0.00], [-0.03, 0.03, 0.00],
            [0.03, -0.03, 0.00], [0.03, 0.03, 0.00],
            [-0.02, -0.02, 0.02], [-0.02, 0.02, 0.02],
            [0.02, -0.02, 0.02], [0.02, 0.02, 0.02],
        ],
        np.float32,
    )
    return offsets + np.asarray(center, np.float32)


def _weighted_cell(point):
    return WeightedSurfaceCell(
        np.asarray(point, np.float64), np.eye(3, dtype=np.float64) * 1.0e-6, 1.0
    )


def test_objects_are_fitted_independently_and_lineages_can_combine():
    bank = LineageGaussianBank(_config())
    bank.observe(101, _cluster((0.0, 0.0, 0.0)))
    bank.observe(102, _cluster((0.15, 0.0, 0.0)))
    bank.observe(201, _cluster((1.0, 0.0, 0.0)))
    bank.set_label_resolver({101: 7, 102: 7, 201: 8})

    model = bank.model()
    assert model is not None
    assert set(model.records["label"].tolist()) == {7, 8}
    assert model.component_count <= 16
    decoded = bank.decode(np.asarray([_cluster((0.0, 0.0, 0.0))[0], _cluster((1.0, 0.0, 0.0))[0]]))
    assert decoded.tolist() == [7, 8]


def test_resolver_reassignment_moves_historical_support_without_rewriting_cells():
    bank = LineageGaussianBank(_config())
    points = _cluster((0.0, 0.0, 0.0))
    bank.observe(101, points)
    before = bank.to_arrays()
    bank.set_label_resolver({101: 7})
    probe = points[[0]]
    assert bank.decode(probe).tolist() == [7]
    bank.set_label_resolver({101: 9})
    assert bank.decode(probe).tolist() == [9]
    after = bank.to_arrays()
    for key in (
        "lineage_gmm_cell_keys",
        "lineage_gmm_cell_sums",
        "lineage_gmm_cell_counts",
    ):
        np.testing.assert_array_equal(before[key], after[key])


def test_incremental_spatial_reconnect_score_is_directed_and_local():
    bank = LineageGaussianBank(_config(
        incremental=True,
        incremental_model_voxel_m=0.02,
        weighted_cells=True,
    ))
    target = np.asarray([
        [.01, .01, .01], [.03, .01, .01], [.05, .01, .01],
        [.07, .01, .01],
    ], np.float32)
    nearby_large = np.concatenate((
        target + np.asarray([.02, 0, 0], np.float32),
        _cluster((1.0, 0.0, 0.0)),
    ))
    far = _cluster((3.0, 0.0, 0.0))
    bank.observe(101, target, view_key=1)
    bank.observe(201, nearby_large, view_key=1)
    bank.observe(301, far, view_key=1)

    scores = bank.spatial_reconnect_scores(
        (101,), {101: 7, 201: 9, 301: 10}
    )
    assert scores[9] >= .50
    assert 10 not in scores


def test_resolved_cell_deduplication_removes_lineage_overlap_after_resolution():
    config = _config(
        coreset_voxel_m=0.10,
        component_budget=2,
        deduplicate_resolved_cells=True,
    )
    bank = LineageGaussianBank(config)
    first = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    second = np.asarray([[0.03, 0.01, 0.01], [0.04, 0.01, 0.01]], np.float32)
    bank.observe(101, first)
    bank.observe(102, second)
    bank.set_label_resolver({101: 7, 102: 7})

    points, labels = bank._resolved_coreset()
    assert labels.tolist() == [7]
    np.testing.assert_allclose(points, [[0.025, 0.01, 0.01]], atol=1.0e-7)

    # A later split restores two independent object-local cells without
    # rewriting either lineage's historical sufficient statistics.
    bank.set_label_resolver({101: 7, 102: 8})
    points, labels = bank._resolved_coreset()
    assert labels.tolist() == [7, 8]
    np.testing.assert_allclose(points[:, 0], [0.015, 0.035], atol=1.0e-7)


def test_deterministic_ingestion_and_serialization_roundtrip():
    points = np.concatenate((_cluster((0.0, 0.0, 0.0)), _cluster((0.5, 0.0, 0.0))))
    first = LineageGaussianBank(_config())
    second = LineageGaussianBank(_config())
    first.observe(101, points)
    second.observe(101, points[::-1])
    first.set_label_resolver({101: 7})
    second.set_label_resolver({101: 7})
    np.testing.assert_array_equal(first.model().records, second.model().records)

    restored = LineageGaussianBank(_config())
    restored.load_arrays(first.to_arrays())
    restored.set_label_resolver({101: 7})
    np.testing.assert_array_equal(first.model().records, restored.model().records)
    probes = np.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [4.0, 0.0, 0.0]])
    np.testing.assert_array_equal(first.decode(probes), restored.decode(probes))


def test_disabled_bank_stores_no_geometry():
    bank = LineageGaussianBank(LineageGMMConfig(enabled=False))
    assert bank.observe(1, _cluster((0.0, 0.0, 0.0))) == 0
    bank.set_label_resolver({1: 2})
    assert bank.model() is None
    assert bank.statistics()["lineage_gmm_cells"] == 0


def test_final_surface_compaction_prunes_transient_tracks_and_persists_resolver():
    bank = LineageGaussianBank(_config())
    bank.set_label_resolver({101: 7, 102: 8})
    bank.observe(101, _cluster((0.0, 0.0, 0.0)))
    bank.observe(102, _cluster((1.0, 0.0, 0.0)))
    surface = _cluster((0.0, 0.0, 0.0))
    bank.replace_with_resolved_surface(
        surface, np.full(len(surface), 7, np.uint32)
    )
    assert set(bank.model().records["label"].tolist()) == {7}
    assert bank.statistics()["lineage_gmm_final_surface_compactions"] == 1
    assert bank.statistics()["lineage_gmm_cells"] == 0
    assert bank.statistics()["lineage_gmm_surface_points"] == len(surface)
    arrays = bank.to_arrays()
    np.testing.assert_array_equal(arrays["lineage_gmm_surface_points"], surface)
    np.testing.assert_array_equal(
        arrays["lineage_gmm_surface_labels"],
        np.full(len(surface), 7, np.uint32),
    )

    restored = LineageGaussianBank(_config())
    restored.load_arrays(bank.to_arrays())
    assert set(restored.model().records["label"].tolist()) == {7}
    np.testing.assert_array_equal(bank.model().records, restored.model().records)


def test_final_surface_compaction_preserves_points_inside_one_coreset_cell():
    bank = LineageGaussianBank(_config(coreset_voxel_m=1.0, component_budget=2))
    points = np.asarray(
        [[0.01, 0.01, 0.01], [0.02, 0.01, 0.01],
         [0.03, 0.01, 0.01], [0.04, 0.01, 0.01]], np.float32,
    )
    bank.replace_with_resolved_surface(points, np.full(4, 3, np.uint32))
    arrays = bank.to_arrays()
    assert len(arrays["lineage_gmm_surface_points"]) == 4
    assert len(arrays["lineage_gmm_cell_keys"]) == 0
    assert int(bank.model().records["count"].sum()) == 4


def test_incremental_validity_is_reversible_without_rewriting_observations():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        budget_rebalance_interval=2,
    ))
    points = _cluster((0.0, 0.0, 0.0))
    bank.observe(101, points, view_key=0)
    raw = bank.to_arrays()

    bank.set_label_resolver({101: 7})
    assert bank.update_incremental_model(frame_index=1) > 0
    assert bank.decode(points[[0]]).tolist() == [7]

    # OVI validity can be withdrawn causally.  The published model must lose
    # the object while the raw lineage sufficient statistics remain intact.
    bank.set_label_resolver({})
    assert bank.update_incremental_model(frame_index=2) == 0
    assert bank.decode(points[[0]]).tolist() == [0]

    # Re-activation reuses the historical sufficient statistics rather than
    # replaying RGB-D or rewriting the coreset.
    bank.set_label_resolver({101: 7})
    assert bank.update_incremental_model(frame_index=3) > 0
    assert bank.decode(points[[0]]).tolist() == [7]
    restored = bank.to_arrays()
    for key in (
        "lineage_gmm_cell_keys",
        "lineage_gmm_cell_sums",
        "lineage_gmm_cell_counts",
        "lineage_gmm_cell_outer_sums",
    ):
        np.testing.assert_array_equal(raw[key], restored[key])
    stats = bank.statistics()
    assert stats["lineage_gmm_fits"] == 0
    assert stats["lineage_gmm_incremental_updates"] == 3


def test_incremental_weight_uses_independent_views_and_saturates():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        effective_view_cap=3,
        coreset_voxel_m=0.10,
        component_budget=2,
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    # Repeated pixels in one view increase geometric moments but not the
    # independent-view confidence weight.
    bank.observe(101, np.repeat(points, 4, axis=0), view_key=1)
    bank.set_label_resolver({101: 7})
    bank.update_incremental_model(frame_index=1)
    assert int(bank.model().records["count"].sum()) == 1
    bank.observe(101, points, view_key=2)
    bank.observe(101, points, view_key=3)
    bank.observe(101, points, view_key=4)
    bank.update_incremental_model(frame_index=4)
    assert int(bank.model().records["count"].sum()) == 3


def test_incremental_model_is_deterministic_and_respects_global_budget():
    config = _config(
        incremental=True,
        weighted_cells=True,
        component_budget=6,
        budget_rebalance_interval=1,
    )
    observations = [
        (101, _cluster((0.0, 0.0, 0.0))),
        (101, _cluster((0.4, 0.0, 0.0))),
        (201, _cluster((1.0, 0.0, 0.0))),
    ]
    first = LineageGaussianBank(config)
    second = LineageGaussianBank(config)
    for label, points in observations:
        first.observe(label, points, view_key=1)
    for label, points in reversed(observations):
        second.observe(label, points[::-1], view_key=1)
    resolver = {101: 7, 201: 8}
    first.set_label_resolver(resolver)
    second.set_label_resolver(resolver)
    first.update_incremental_model(frame_index=1)
    second.update_incremental_model(frame_index=1)
    assert first.model().component_count <= config.component_budget
    np.testing.assert_array_equal(first.model().records, second.model().records)

    restored = LineageGaussianBank(config)
    restored.load_arrays(first.to_arrays())
    restored.update_incremental_model(frame_index=2, force_rebalance=True)
    np.testing.assert_array_equal(first.model().records, restored.model().records)
    assert restored.statistics()["lineage_gmm_incremental_full_rebuilds"] == 1


def test_lineage_update_begins_new_component_index_batch():
    bank = LineageGaussianBank(_config(
        incremental=True,
        component_budget=16,
        budget_rebalance_interval=10,
    ))
    mixture = IncrementalObjectMixture(minimum_cells=2)
    for index in range(10):
        component = mixture._new_component()
        key = (index,)
        component.add(key, _weighted_cell((10.0 * index, 0.0, 0.0)))
        mixture._membership[key] = component.component_id
        mixture._components.append(component)
    mixture._target = 10
    assert mixture._nearest_component_id(np.zeros(3)) == 1
    mixture.upsert((9,), _weighted_cell((0.1, 0.0, 0.0)))
    assert mixture._component_tree_moments_dirty

    bank._incremental_objects = {7: mixture}
    bank._last_allocation = {7: 10}
    bank.update_incremental_model(frame_index=1)
    assert mixture._component_tree is None
    assert not mixture._component_tree_moments_dirty


def test_incremental_budget_deadline_fills_declared_budget_causally():
    points = np.asarray(
        [[0.03 * index, 0.0, 0.0] for index in range(24)], np.float32
    )
    bank = LineageGaussianBank(_config(
        incremental=True,
        coreset_voxel_m=0.02,
        incremental_model_voxel_m=0.02,
        component_budget=8,
        budget_rebalance_interval=1,
        budget_maintenance_operations=1,
        budget_fill_updates=2,
    ))
    bank.observe(101, points, view_key=0)
    bank.set_label_resolver({101: 7})

    first_count = bank.update_incremental_model(
        frame_index=0, force_rebalance=True
    )
    assert 1 < first_count < 8
    second_count = bank.update_incremental_model(
        frame_index=1, force_rebalance=True
    )
    assert second_count == 8
    stats = bank.statistics()
    assert stats["lineage_gmm_incremental_budget_fill_updates"] == 2
    assert stats["lineage_gmm_incremental_budget_catchup_operations"] > 0
    assert stats["lineage_gmm_incremental_budget_target_deficit"] > 0


def test_incremental_conflict_consensus_suppresses_only_unique_strong_winner():
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)

    def build(winner_views, loser_views):
        bank = LineageGaussianBank(_config(
            incremental=True,
            weighted_cells=True,
            coreset_voxel_m=0.10,
            incremental_model_voxel_m=0.10,
            component_budget=2,
            conflict_consensus_ratio=0.75,
        ))
        for view in range(winner_views):
            bank.observe(101, points, view_key=view)
        for view in range(loser_views):
            bank.observe(201, points, view_key=view)
        bank.set_label_resolver({101: 7, 201: 8})
        bank.update_incremental_model(frame_index=10)
        return bank

    decisive = build(3, 1)
    assert set(decisive.model().records["label"].tolist()) == {7}
    assert decisive.statistics()[
        "lineage_gmm_incremental_conflict_suppressions"
    ] == 1

    ambiguous = build(2, 1)
    assert set(ambiguous.model().records["label"].tolist()) == {7, 8}
    assert ambiguous.statistics()[
        "lineage_gmm_incremental_conflict_suppressions"
    ] == 0


def test_preaggregated_cells_are_exactly_equivalent_to_point_ingestion():
    config = _config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.01,
        incremental_model_voxel_m=0.04,
        component_budget=8,
    )
    points = np.asarray([
        [0.001, 0.002, 0.003], [0.004, 0.002, 0.003],
        [0.012, 0.002, 0.003], [0.015, 0.004, 0.003],
        [-0.011, 0.002, 0.003], [-0.014, 0.004, 0.003],
    ], np.float64)
    point_labels = np.asarray([101, 101, 101, 101, 201, 201], np.uint32)

    reference = LineageGaussianBank(config)
    for label in (101, 201):
        reference.observe(label, points[point_labels == label], view_key=7)

    coordinates = np.floor(points / config.coreset_voxel_m).astype(np.int64)
    joint = np.column_stack((point_labels.astype(np.int64), coordinates))
    unique, inverse = np.unique(joint, axis=0, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    sums = np.column_stack([
        np.bincount(inverse, weights=points[:, axis]) for axis in range(3)
    ])
    outer = np.column_stack((
        points[:, 0] ** 2, points[:, 0] * points[:, 1],
        points[:, 0] * points[:, 2], points[:, 1] ** 2,
        points[:, 1] * points[:, 2], points[:, 2] ** 2,
    ))
    outer_sums = np.column_stack([
        np.bincount(inverse, weights=outer[:, axis]) for axis in range(6)
    ])
    optimized = LineageGaussianBank(config)
    optimized.observe_cells(
        unique[:, 0].astype(np.uint32), unique[:, 1:], sums,
        outer_sums, counts, view_key=7,
    )
    resolver = {101: 7, 201: 8}
    reference.set_label_resolver(resolver)
    optimized.set_label_resolver(resolver)
    reference.update_incremental_model(frame_index=1)
    optimized.update_incremental_model(frame_index=1)
    for key in (
        "lineage_gmm_cell_keys", "lineage_gmm_cell_sums",
        "lineage_gmm_cell_counts", "lineage_gmm_cell_outer_sums",
        "lineage_gmm_model_cell_keys", "lineage_gmm_model_cell_sums",
        "lineage_gmm_model_cell_counts", "lineage_gmm_model_cell_outer_sums",
    ):
        np.testing.assert_allclose(reference.to_arrays()[key], optimized.to_arrays()[key])
    np.testing.assert_array_equal(reference.model().records, optimized.model().records)


def test_minimum_cell_views_is_causal_and_reversible():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.10,
        incremental_model_voxel_m=0.10,
        component_budget=2,
        minimum_cell_views=2,
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    bank.set_label_resolver({101: 7})
    bank.observe(101, points, view_key=1)
    assert bank.update_incremental_model(frame_index=1) == 0
    bank.observe(101, points, view_key=2)
    assert bank.update_incremental_model(frame_index=2) > 0
    assert bank.decode(points[[0]]).tolist() == [7]


def test_conflict_only_view_gate_preserves_unique_single_view_support():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.10,
        incremental_model_voxel_m=0.10,
        component_budget=2,
        minimum_cell_views=2,
        minimum_cell_views_conflicts_only=True,
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    bank.set_label_resolver({101: 7})
    bank.observe(101, points, view_key=1)
    assert bank.update_incremental_model(frame_index=1) > 0
    assert bank.decode(points[[0]]).tolist() == [7]


def test_conflict_only_view_gate_rejects_single_view_competitor():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.10,
        incremental_model_voxel_m=0.10,
        component_budget=2,
        minimum_cell_views=2,
        minimum_cell_views_conflicts_only=True,
        conflict_consensus_ratio=0.0,
    ))
    stable = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    competitor = np.asarray([[0.03, 0.01, 0.01], [0.04, 0.01, 0.01]], np.float32)
    bank.set_label_resolver({101: 7, 201: 8})
    bank.observe(101, stable, view_key=1)
    bank.observe(101, stable, view_key=2)
    bank.observe(201, competitor, view_key=2)
    bank.update_incremental_model(frame_index=2)
    assert set(bank.model().records["label"].tolist()) == {7}
    stats = bank.statistics()
    assert stats["lineage_gmm_incremental_conflict_view_suppressions"] == 1


def test_fractional_conflict_responsibility_conserves_surface_mass():
    """Two claimants share one cell's mass instead of duplicating it."""
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.10,
        incremental_model_voxel_m=0.10,
        component_budget=2,
        conflict_consensus_ratio=0.0,
        conflict_fractional_responsibility=True,
        conflict_responsibility_power=1.0,
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    bank.set_label_resolver({101: 7, 201: 8})
    for view in (1, 2, 3):
        bank.observe(101, points, view_key=view)
    bank.observe(201, points, view_key=3)
    bank.update_incremental_model(frame_index=3, force_rebalance=True)
    model = bank.model()
    assert model is not None
    # Published GMM weights are normalized independently per object; inspect
    # the reversible pre-fit sufficient statistics for cross-object mass.
    by_label = {
        int(label): float(sum(
            cell.weight for key, cell in bank._resolved_cell_state.items()
            if int(key[0]) == int(label)
        ))
        for label in np.unique(model.records["label"])
    }
    assert set(by_label) == {7, 8}
    assert by_label[7] == pytest.approx(2.25)
    assert by_label[8] == pytest.approx(0.75)
    assert sum(by_label.values()) == pytest.approx(3.0)
    stats = bank.statistics()
    assert stats["lineage_gmm_incremental_fractional_conflict_cells"] == 1
    assert stats["lineage_gmm_incremental_fractional_assignments"] == 2
    assert stats["lineage_gmm_incremental_fractional_mass"] == pytest.approx(1.0)


def test_fractional_conflict_responsibility_is_resolver_reversible():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.10,
        incremental_model_voxel_m=0.10,
        component_budget=2,
        conflict_consensus_ratio=0.0,
        conflict_fractional_responsibility=True,
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    bank.observe(101, points, view_key=1)
    bank.observe(201, points, view_key=1)
    bank.set_label_resolver({101: 7, 201: 8})
    bank.update_incremental_model(frame_index=1, force_rebalance=True)
    assert set(bank.model().records["label"].tolist()) == {7, 8}
    bank.set_label_resolver({101: 7, 201: 7})
    bank.update_incremental_model(frame_index=2, force_rebalance=True)
    assert set(bank.model().records["label"].tolist()) == {7}
    assert sum(
        cell.weight for cell in bank._resolved_cell_state.values()
    ) == pytest.approx(1.0)
    bank.set_label_resolver({101: 7, 201: 8})
    bank.update_incremental_model(frame_index=3, force_rebalance=True)
    assert set(bank.model().records["label"].tolist()) == {7, 8}
    assert sum(
        cell.weight for cell in bank._resolved_cell_state.values()
    ) == pytest.approx(1.0)


def test_responsibility_decoder_preserves_cross_object_posterior():
    bank = LineageGaussianBank(_config(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.10,
        incremental_model_voxel_m=0.10,
        component_budget=2,
        conflict_consensus_ratio=0.0,
        conflict_fractional_responsibility=True,
        component_weight_mode="responsibility_confidence",
        decode_score_mode="occupancy_support",
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]], np.float32)
    bank.set_label_resolver({101: 7, 201: 8})
    for view in (1, 2, 3):
        bank.observe(101, points, view_key=view)
    bank.observe(201, points, view_key=3)
    bank.update_incremental_model(frame_index=3, force_rebalance=True)
    model = bank.model()
    assert model is not None
    weights = {
        int(record["label"]): float(record["weight"])
        for record in model.records
    }
    assert weights[7] == pytest.approx(0.75)
    assert weights[8] == pytest.approx(0.25)
    assert bank.decode(points[:1]).tolist() == [7]


def test_responsibility_weight_mode_requires_comparable_decoder():
    compatible = _config(
        component_weight_mode="responsibility_confidence",
        decode_score_mode="max_occupancy_support",
    )
    assert compatible.decode_score_mode == "max_occupancy_support"
    with pytest.raises(ValueError, match="occupancy-support"):
        _config(
            component_weight_mode="responsibility_confidence",
            decode_score_mode="mahalanobis_support",
        )


def test_incremental_model_can_drop_redundant_raw_cells_without_model_change():
    common = dict(
        incremental=True,
        weighted_cells=True,
        coreset_voxel_m=0.01,
        incremental_model_voxel_m=0.04,
        component_budget=8,
    )
    reference = LineageGaussianBank(_config(**common, retain_raw_cells=True))
    compact = LineageGaussianBank(_config(**common, retain_raw_cells=False))
    rng = np.random.default_rng(19)
    points = rng.uniform(-0.1, 0.1, size=(500, 3)).astype(np.float32)
    for bank in (reference, compact):
        bank.set_label_resolver({101: 7})
        bank.observe(101, points, view_key=1)
        bank.update_incremental_model(frame_index=1)
    np.testing.assert_array_equal(reference.model().records, compact.model().records)
    assert compact.statistics()["lineage_gmm_cells"] == 0
    assert compact.statistics()["lineage_gmm_incremental_model_cells"] > 0
    assert compact.byte_accounting() < reference.byte_accounting()


def test_boundary_topology_requires_independent_views_and_expires():
    bank = LineageGaussianBank(_config(
        incremental=True,
        incremental_model_voxel_m=0.04,
        boundary_topology=True,
        boundary_voxel_m=0.04,
        boundary_radius_m=0.06,
        boundary_minimum_views=2,
        boundary_window_frames=3,
    ))
    points = np.asarray([[0.01, 0.01, 0.01], [0.02, 0.01, 0.01]])
    assert bank.observe_boundary_points(points, view_key=1) == 0
    assert bank.observe_boundary_points(points, view_key=2) == 1
    assert bank.statistics()["lineage_gmm_boundary_active"] == 1
    assert bank.observe_boundary_points(np.empty((0, 3)), view_key=5) == 0
    stats = bank.statistics()
    assert stats["lineage_gmm_boundary_active"] == 0
    assert stats["lineage_gmm_boundary_expirations"] == 1


def test_incremental_objects_are_constructed_only_at_birth(monkeypatch):
    import gmmapro.representation.lineage_gmm as module
    original = module.IncrementalObjectMixture
    constructions = []
    boundary_binds = []

    class CountingMixture(original):
        def __init__(self, *args, **kwargs):
            constructions.append(1)
            super().__init__(*args, **kwargs)

        def set_boundary_barriers(self, *args, **kwargs):
            boundary_binds.append(1)
            super().set_boundary_barriers(*args, **kwargs)

    monkeypatch.setattr(module, "IncrementalObjectMixture", CountingMixture)
    bank = module.LineageGaussianBank(_config(
        incremental=True, boundary_topology=True, boundary_oriented_planes=True,
        boundary_minimum_views=1, boundary_window_frames=2,
    ))
    bank.set_label_resolver({101: 7, 201: 9})
    bank.observe_boundary_points(np.asarray([[.01, .01, .01]]), view_key=1,
                                 normals_xyz=np.asarray([[1., 0., 0.]]))
    bank.observe(101, _cluster((0., 0., .5)), view_key=1)
    bank.update_incremental_model(frame_index=1)
    assert len(constructions) == 1
    assert len(boundary_binds) == 1
    first = bank._incremental_objects[7]
    assert len(first._boundary_normals) == 1
    bank.observe(101, _cluster((0., 0., .5)), view_key=2)
    bank.update_incremental_model(frame_index=2)
    assert len(constructions) == 1
    assert len(boundary_binds) == 1
    # Expiration refreshes existing objects even without any dirty geometry.
    bank.observe_boundary_points(np.empty((0, 3)), view_key=4,
                                 normals_xyz=np.empty((0, 3)))
    assert len(boundary_binds) == 2
    assert first._boundary_tree is None
    assert len(first._boundary_normals) == 0
    # A later object binds the current empty set, not the old boundary array.
    bank.observe(201, _cluster((1., 0., .5)), view_key=4)
    bank.update_incremental_model(frame_index=4)
    assert len(constructions) == 2
    assert len(boundary_binds) == 3
    assert bank._incremental_objects[9]._boundary_tree is None


def test_birth_only_binding_matches_repeated_boundary_validation():
    class RepeatedBindingBank(LineageGaussianBank):
        def _process_dirty_coordinate(self, coordinate):
            # The removed work was a pure rebind of the exact same raw input
            # arrays. Reintroduce it before every update for a reference path.
            for mixture in self._incremental_objects.values():
                mixture.set_boundary_barriers(
                    self._active_boundary_points, self._active_boundary_tree,
                    self._active_boundary_normals, self._active_boundary_strengths)
            return super()._process_dirty_coordinate(coordinate)

    config = _config(incremental=True, boundary_topology=True,
                     boundary_oriented_planes=True, boundary_minimum_views=1,
                     boundary_window_frames=2, boundary_crossing_penalty=3.)
    banks = [LineageGaussianBank(config), RepeatedBindingBank(config)]
    rng = np.random.default_rng(42)
    clouds = [rng.normal(0, .03, (70, 3)) + [center, 0, .5] for center in (0, .5)]
    for frame in range(1, 6):
        for bank in banks:
            bank.observe_boundary_points(np.asarray([[.25, 0, .5]]) if frame < 3 else np.empty((0, 3)),
                                         view_key=frame,
                                         normals_xyz=np.asarray([[1., .1, .1]]) if frame < 3 else np.empty((0, 3)))
            bank.set_label_resolver({101: 7, 201: 9 if frame < 4 else 7})
            bank.observe(101, clouds[0], view_key=frame)
            bank.observe(201, clouds[1], view_key=frame)
            bank.update_incremental_model(frame_index=frame)
        np.testing.assert_array_equal(banks[0].model().records, banks[1].model().records)
        np.testing.assert_array_equal(banks[0].decode(np.concatenate(clouds)), banks[1].decode(np.concatenate(clouds)))


def test_boundary_topology_serialization_round_trip():
    config = _config(
        incremental=True,
        incremental_model_voxel_m=0.04,
        boundary_topology=True,
        boundary_minimum_views=2,
    )
    bank = LineageGaussianBank(config)
    boundary = np.asarray([[0.01, 0.01, 0.01], [0.05, 0.01, 0.01]])
    bank.observe_boundary_points(boundary, view_key=4)
    bank.observe_boundary_points(boundary, view_key=7)
    restored = LineageGaussianBank(config)
    restored.load_arrays(bank.to_arrays())
    assert restored.statistics()["lineage_gmm_boundary_active"] == 2
    expected = bank.to_arrays()
    actual = restored.to_arrays()
    np.testing.assert_array_equal(
        actual["lineage_gmm_boundary_keys"],
        expected["lineage_gmm_boundary_keys"],
    )
    np.testing.assert_array_equal(
        actual["lineage_gmm_boundary_views"],
        expected["lineage_gmm_boundary_views"],
    )


def test_oriented_boundary_plane_consensus_and_serialization():
    config = _config(
        incremental=True,
        incremental_model_voxel_m=0.04,
        boundary_topology=True,
        boundary_oriented_planes=True,
        boundary_minimum_views=2,
        boundary_orientation_consistency=.7,
        boundary_crossing_penalty=3.0,
    )
    bank = LineageGaussianBank(config)
    point = np.asarray([[0.01, 0.01, 0.01]])
    bank.observe_boundary_points(
        point, view_key=1, normals_xyz=np.asarray([[1., 0., 0.]])
    )
    bank.observe_boundary_points(
        point, view_key=2, normals_xyz=np.asarray([[-1., 0., 0.]])
    )
    assert bank.statistics()["lineage_gmm_boundary_active"] == 1
    np.testing.assert_allclose(
        np.abs(bank._active_boundary_normals), [[1., 0., 0.]], atol=1.e-12
    )

    restored = LineageGaussianBank(config)
    restored.load_arrays(bank.to_arrays())
    np.testing.assert_allclose(
        restored._active_boundary_normals,
        bank._active_boundary_normals,
        rtol=0.0,
        atol=1.e-12,
    )
    np.testing.assert_allclose(
        restored._active_boundary_strengths,
        bank._active_boundary_strengths,
        rtol=0.0,
        atol=1.e-12,
    )


def test_oriented_boundary_rejects_inconsistent_view_normals():
    bank = LineageGaussianBank(_config(
        incremental=True,
        incremental_model_voxel_m=0.04,
        boundary_topology=True,
        boundary_oriented_planes=True,
        boundary_minimum_views=3,
        boundary_orientation_consistency=.6,
    ))
    point = np.asarray([[0.01, 0.01, 0.01]])
    for view, normal in enumerate(np.eye(3), start=1):
        bank.observe_boundary_points(
            point, view_key=view, normals_xyz=normal[None, :]
        )
    assert bank.statistics()["lineage_gmm_boundary_cells"] == 1
    assert bank.statistics()["lineage_gmm_boundary_active"] == 0


def test_rank_one_boundary_consistency_is_valid_despite_eigh_roundoff(monkeypatch):
    bank = LineageGaussianBank(_config(
        incremental=True, boundary_topology=True, boundary_oriented_planes=True,
        boundary_minimum_views=1, boundary_crossing_penalty=3.0,
    ))
    original_eigh = np.linalg.eigh

    def one_ulp_overshoot(matrix):
        values, vectors = original_eigh(matrix)
        # Platform-independent reproduction of the observed rank-one case.
        if np.linalg.matrix_rank(matrix) == 1:
            values[-1] = np.nextafter(float(np.trace(matrix)), np.inf)
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", one_ulp_overshoot)
    point = np.array([[.01, .01, .01]])
    for view in (1, 2):
        bank.observe_boundary_points(point, view_key=view, normals_xyz=np.array([[1., .1, .1]]))
    np.testing.assert_array_equal(bank._active_boundary_strengths, [1.])
    bank.set_label_resolver({101: 7})
    bank.observe(101, np.array([[0., 0., .5], [.01, 0., .5]]), view_key=2)
    bank.update_incremental_model(frame_index=2)  # downstream validation succeeds
