import numpy as np

from gmmapro.outdoor.ellipsoid_instances import (
    ComponentEntityEvidence,
    HierarchicalEllipsoidInstanceConfig,
    OnlineEllipsoidInstanceGraph,
    OnlineEllipsoidInstanceGraphConfig,
    aggregate_entity_ids_to_protocol_surface,
    cluster_surface_instances_hierarchical_ellipsoid,
    merge_instance_cores_by_entity_evidence,
)
from gmmapro.evaluation.kitti360 import cluster_surface_instances


def test_committed_identity_can_join_semantic_fragments_without_relabeling():
    cores = np.array([1, 1, 2, 2, 3, 3])
    labels = np.array([10, 10, 18, 18, 10, 10])
    entities = np.array([9, 9, 9, 9, 7, 7])
    before = labels.copy()
    legacy = merge_instance_cores_by_entity_evidence(cores, labels, entities)
    np.testing.assert_array_equal(legacy, cores)
    candidate = merge_instance_cores_by_entity_evidence(
        cores, labels, entities, require_same_semantic_label=False)
    np.testing.assert_array_equal(candidate, [1, 1, 1, 1, 3, 3])
    np.testing.assert_array_equal(labels, before)
    gated = merge_instance_cores_by_entity_evidence(
        cores, labels, entities, require_same_semantic_label=False,
        allowed_core_pairs=[])
    np.testing.assert_array_equal(gated, cores)


def test_cross_semantic_identity_merge_still_rejects_ambiguity():
    cores = np.array([1, 1, 2, 2])
    labels = np.array([10, 10, 18, 18])
    entities = np.array([9, 9, 9, 8])
    result = merge_instance_cores_by_entity_evidence(
        cores, labels, entities, require_same_semantic_label=False)
    np.testing.assert_array_equal(result, cores)


def _patch(center, label=11):
    grid = np.linspace(-0.12, 0.12, 4)
    points = np.asarray(
        [[center[0] + x, center[1] + y, center[2]] for x in grid for y in grid],
        np.float32,
    )
    return points, np.full(len(points), label, np.uint16)


def _support(centers, label=11):
    means = np.asarray(centers, np.float32)
    covariance = np.repeat(
        np.diag([0.25, 0.25, 0.0025])[None, :, :], len(means), axis=0
    ).astype(np.float32)
    labels = np.full(len(means), label, np.uint16)
    return means, covariance, labels


def _config(**values):
    defaults = dict(
        core_radius_by_label=((11, 0.3), (26, 0.3)),
        minimum_core_points=8,
        maximum_bridge_aabb_gap_m=1.0,
        maximum_bridge_centroid_distance_m=2.0,
        minimum_normal_cosine=0.95,
        maximum_bidirectional_plane_gap_m=0.1,
        minimum_bridge_score=0.2,
        minimum_best_margin=0.05,
        support_query_radius_m=0.6,
        minimum_support_components=1,
    )
    defaults.update(values)
    return HierarchicalEllipsoidInstanceConfig(**defaults)


def test_coplanar_structure_cores_use_one_instance():
    first, first_labels = _patch((0.0, 0.0, 0.0))
    second, second_labels = _patch((0.75, 0.0, 0.0))
    xyz = np.concatenate((first, second))
    labels = np.concatenate((first_labels, second_labels))
    means, covariances, support_labels = _support([(0.0, 0.0, 0.0), (0.75, 0.0, 0.0)])
    output, diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(),
        return_diagnostics=True,
    )
    assert len(np.unique(output[output > 0])) == 1
    assert diagnostics["cores"] == 2
    assert diagnostics["accepted_bridges"] == 1


def test_different_planes_do_not_merge():
    first, first_labels = _patch((0.0, 0.0, 0.0))
    second, second_labels = _patch((0.75, 0.0, 0.3))
    xyz = np.concatenate((first, second))
    labels = np.concatenate((first_labels, second_labels))
    means, covariances, support_labels = _support([(0.0, 0.0, 0.0), (0.75, 0.0, 0.3)])
    output = cluster_surface_instances_hierarchical_ellipsoid(
        xyz, labels, means, covariances, support_labels, config=_config()
    )
    assert len(np.unique(output[output > 0])) == 2


def test_appearance_gate_rejects_geometrically_valid_cross_object_bridge():
    first, first_labels = _patch((0.0, 0.0, 0.0))
    second, second_labels = _patch((0.75, 0.0, 0.0))
    xyz = np.concatenate((first, second))
    labels = np.concatenate((first_labels, second_labels))
    means, covariances, support_labels = _support([(0.0, 0.0, 0.0), (0.75, 0.0, 0.0)])
    appearance = np.asarray([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]], np.float32)
    output, diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        appearance,
        np.full((2, 3), 0.01, np.float32),
        np.ones(2, np.float32),
        config=_config(
            maximum_appearance_distance=0.2,
            minimum_appearance_weight=0.5,
        ),
        return_diagnostics=True,
    )
    assert len(np.unique(output[output > 0])) == 2
    assert diagnostics["accepted_bridges"] == 0


def test_missing_appearance_falls_back_to_geometry_unless_strictly_required():
    first, first_labels = _patch((0.0, 0.0, 0.0))
    second, second_labels = _patch((0.75, 0.0, 0.0))
    xyz = np.concatenate((first, second))
    labels = np.concatenate((first_labels, second_labels))
    means, covariances, support_labels = _support([(0.0, 0.0, 0.0), (0.75, 0.0, 0.0)])
    appearance = np.asarray([[0.8, 0.1, 0.1], [0.0, 0.0, 0.0]], np.float32)
    common = (
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        appearance,
        np.zeros((2, 3), np.float32),
        np.asarray([1.0, 0.0], np.float32),
    )
    fallback = cluster_surface_instances_hierarchical_ellipsoid(
        *common,
        config=_config(
            maximum_appearance_distance=0.2,
            minimum_appearance_weight=0.5,
        ),
    )
    strict = cluster_surface_instances_hierarchical_ellipsoid(
        *common,
        config=_config(
            maximum_appearance_distance=0.2,
            minimum_appearance_weight=0.5,
            require_appearance_support=True,
        ),
    )
    assert len(np.unique(fallback[fallback > 0])) == 1
    assert len(np.unique(strict[strict > 0])) == 2


def test_appearance_hellinger_uses_texture_variance_not_only_mean_color():
    first, first_labels = _patch((0.0, 0.0, 0.0))
    second, second_labels = _patch((0.75, 0.0, 0.0))
    xyz = np.concatenate((first, second))
    labels = np.concatenate((first_labels, second_labels))
    means, covariances, support_labels = _support([(0.0, 0.0, 0.0), (0.75, 0.0, 0.0)])
    output = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        np.asarray([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]], np.float32),
        np.asarray([[0.001, 0.001, 0.001], [0.1, 0.1, 0.1]], np.float32),
        np.ones(2, np.float32),
        config=_config(
            maximum_appearance_distance=1.0,
            maximum_appearance_hellinger=0.2,
            minimum_appearance_weight=0.5,
        ),
    )
    assert len(np.unique(output[output > 0])) == 2


def test_compact_thing_cores_never_use_structure_bridge():
    first, first_labels = _patch((0.0, 0.0, 0.0), label=26)
    second, second_labels = _patch((0.75, 0.0, 0.0), label=26)
    xyz = np.concatenate((first, second))
    labels = np.concatenate((first_labels, second_labels))
    means, covariances, support_labels = _support(
        [(0.0, 0.0, 0.0), (0.75, 0.0, 0.0)], label=26
    )
    output, diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(),
        return_diagnostics=True,
    )
    assert len(np.unique(output[output > 0])) == 2
    assert diagnostics["accepted_bridges"] == 0


def test_ambiguous_weak_chain_is_not_bridged():
    chunks = [_patch((offset, 0.0, 0.0)) for offset in (0.0, 0.75, 1.5)]
    xyz = np.concatenate([item[0] for item in chunks])
    labels = np.concatenate([item[1] for item in chunks])
    means, covariances, support_labels = _support(
        [(0.0, 0.0, 0.0), (0.75, 0.0, 0.0), (1.5, 0.0, 0.0)]
    )
    output, diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(minimum_best_margin=0.1),
        return_diagnostics=True,
    )
    assert len(np.unique(output[output > 0])) == 3
    assert diagnostics["accepted_bridges"] == 0


def test_second_round_refits_committed_group_before_growing():
    # The middle patch is the unique best match for both neighbours.  Round 1
    # may therefore commit only one edge; the aggregate ellipsoid must be
    # rebuilt before round 2 is allowed to attach the remaining fragment.
    chunks = [_patch((offset, 0.0, 0.0)) for offset in (0.0, 0.75, 1.5)]
    xyz = np.concatenate([item[0] for item in chunks])
    labels = np.concatenate([item[1] for item in chunks])
    means, covariances, support_labels = _support(
        [(0.0, 0.0, 0.0), (0.75, 0.0, 0.0), (1.5, 0.0, 0.0)]
    )
    one_round, one_diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(minimum_best_margin=0.0, maximum_bridge_rounds=1),
        return_diagnostics=True,
    )
    two_rounds, two_diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(minimum_best_margin=0.0, maximum_bridge_rounds=2),
        return_diagnostics=True,
    )
    assert len(np.unique(one_round[one_round > 0])) == 2
    assert one_diagnostics["accepted_bridges"] == 1
    assert len(np.unique(two_rounds[two_rounds > 0])) == 1
    assert [edge["round_index"] for edge in two_diagnostics["bridges"]] == [1, 2]


def test_second_round_rejects_non_coplanar_remaining_fragment():
    chunks = [
        _patch((0.0, 0.0, 0.0)),
        _patch((0.75, 0.0, 0.0)),
        _patch((1.5, 0.0, 0.3)),
    ]
    xyz = np.concatenate([item[0] for item in chunks])
    labels = np.concatenate([item[1] for item in chunks])
    means, covariances, support_labels = _support(
        [(0.0, 0.0, 0.0), (0.75, 0.0, 0.0), (1.5, 0.0, 0.3)]
    )
    output, diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(minimum_best_margin=0.0, maximum_bridge_rounds=3),
        return_diagnostics=True,
    )
    assert len(np.unique(output[output > 0])) == 2
    assert diagnostics["accepted_bridges"] == 1


def test_only_occupied_support_contract_has_no_free_assignment_channel():
    points, labels = _patch((0.0, 0.0, 0.0))
    output = cluster_surface_instances_hierarchical_ellipsoid(
        points,
        labels,
        np.empty((0, 3), np.float32),
        np.empty((0, 3, 3), np.float32),
        np.empty(0, np.uint16),
        config=_config(),
    )
    assert np.all(output > 0)


def test_disabled_bridges_exactly_reproduce_uniform_core_partition():
    first, first_labels = _patch((0.0, 0.0, 0.0))
    second, second_labels = _patch((0.75, 0.0, 0.0))
    car, car_labels = _patch((0.0, 1.0, 0.0), label=26)
    xyz = np.concatenate((first, second, car))
    labels = np.concatenate((first_labels, second_labels, car_labels))
    means, covariances, support_labels = _support([(0.0, 0.0, 0.0), (0.75, 0.0, 0.0)])
    reference = cluster_surface_instances(
        xyz,
        labels,
        radius_m=0.3,
        min_points=8,
        radius_by_label={11: 0.3, 26: 0.3},
    )
    decoded, diagnostics = cluster_surface_instances_hierarchical_ellipsoid(
        xyz,
        labels,
        means,
        covariances,
        support_labels,
        config=_config(minimum_bridge_score=1.0, minimum_best_margin=1.0),
        return_diagnostics=True,
    )
    # Numeric IDs need not match; the induced pairwise partition must.
    assert diagnostics["accepted_bridges"] == 0
    assert np.array_equal(
        reference[:, None] == reference[None, :],
        decoded[:, None] == decoded[None, :],
    )


def _graph():
    return OnlineEllipsoidInstanceGraph(
        OnlineEllipsoidInstanceGraphConfig(
            minimum_component_weight=0.01,
            minimum_committed_views=2,
            minimum_dominant_fraction=0.6,
            minimum_dominant_margin=0.1,
        )
    )


def test_online_graph_commits_only_after_independent_views():
    graph = _graph()
    evidence = [ComponentEntityEvidence(7, ((10, 0.9),))]
    graph.update(1, evidence, occupied_component_ids=(10,))
    assert graph.component_entity(10) == 0
    graph.update(2, evidence, occupied_component_ids=(10,))
    assert graph.component_entity(10) == 7


def test_same_frame_cannot_link_rejects_ambiguous_parent():
    graph = _graph()
    observations = [
        ComponentEntityEvidence(7, ((10, 0.9),)),
        ComponentEntityEvidence(8, ((10, 0.9),)),
    ]
    graph.update(1, observations, occupied_component_ids=(10,))
    graph.update(2, observations, occupied_component_ids=(10,))
    assert graph.component_entity(10) == 0
    assert graph.statistics()["negative_entries"] == 2


def test_online_graph_rollback_is_exact():
    graph = _graph()
    evidence = [ComponentEntityEvidence(7, ((10, 0.9),))]
    graph.update(1, evidence, occupied_component_ids=(10,))
    before = graph.statistics().copy()
    graph.update(2, evidence, occupied_component_ids=(10,))
    assert graph.component_entity(10) == 7
    graph.rollback(2)
    assert graph.component_entity(10) == 0
    after = graph.statistics()
    assert after["positive_entries"] == before["positive_entries"]


def test_online_graph_pruning_rollback_restores_previous_top_k():
    graph = OnlineEllipsoidInstanceGraph(
        OnlineEllipsoidInstanceGraphConfig(
            top_k_instances_per_component=1,
            minimum_component_weight=0.01,
            minimum_committed_views=1,
        )
    )
    graph.update(
        1,
        [ComponentEntityEvidence(7, ((10, 0.5),))],
        occupied_component_ids=(10,),
    )
    graph.update(
        2,
        [ComponentEntityEvidence(8, ((10, 0.9),))],
        occupied_component_ids=(10,),
    )
    assert graph.component_entity(10) == 8
    graph.rollback(2)
    assert graph.component_entity(10) == 7


def test_online_graph_rejects_out_of_order_rollback():
    graph = _graph()
    evidence = [ComponentEntityEvidence(7, ((10, 0.9),))]
    graph.update(1, evidence, occupied_component_ids=(10,))
    graph.update(2, evidence, occupied_component_ids=(10,))
    with np.testing.assert_raises(ValueError):
        graph.rollback(1)


def test_online_graph_lineage_migrates_and_remove_clears():
    graph = _graph()
    evidence = [ComponentEntityEvidence(7, ((10, 0.9),))]
    graph.update(1, evidence, occupied_component_ids=(10,))
    graph.update(2, evidence, occupied_component_ids=(10,))
    graph.migrate_lineage(20, (10,))
    assert graph.component_entity(10) == 0
    assert graph.component_entity(20) == 7
    assert graph.statistics()["lineage_commit_barriers"] == 1
    with np.testing.assert_raises(KeyError):
        graph.rollback(2)
    graph.migrate_lineage(0, (20,), removed=True)
    assert graph.component_entity(20) == 0


def test_batched_lineage_matches_ordered_single_event_application():
    graphs = [_graph(), _graph()]
    evidence = [ComponentEntityEvidence(7, ((10, 0.9), (11, 0.8)))]
    for graph in graphs:
        graph.update(1, evidence, occupied_component_ids=(10, 11))
        graph.update(2, evidence, occupied_component_ids=(10, 11))
    graphs[0].migrate_lineage(20, (10, 11))
    graphs[0].migrate_lineage(0, (20,), removed=True)
    graphs[1].migrate_lineage_events(
        ((0, 99, ()), (1, 20, (10, 11)), (2, 0, (20,)))
    )
    assert np.array_equal(graphs[0].decode([10, 11, 20]), graphs[1].decode([10, 11, 20]))
    for key in ("lineage_migrations", "lineage_removals", "lineage_commit_barriers"):
        assert graphs[0].statistics()[key] == graphs[1].statistics()[key]


def test_online_graph_deterministic_and_free_component_is_excluded():
    observations = [
        ComponentEntityEvidence(8, ((11, 0.7), (99, 1.0))),
        ComponentEntityEvidence(7, ((10, 0.8),)),
    ]
    first, second = _graph(), _graph()
    for frame in (1, 2):
        first.update(frame, observations, occupied_component_ids=(10, 11))
        second.update(
            frame, tuple(reversed(observations)), occupied_component_ids=(11, 10)
        )
    assert np.array_equal(first.decode([10, 11, 99]), second.decode([10, 11, 99]))
    assert first.component_entity(99) == 0


def test_touched_row_pruning_exactly_matches_full_table_reference():
    class FullTablePruneGraph(OnlineEllipsoidInstanceGraph):
        def _prune(self, component_ids=None):
            super()._prune(None)

    config = OnlineEllipsoidInstanceGraphConfig(
        top_k_instances_per_component=2,
        minimum_component_weight=0.01,
        minimum_committed_views=1,
        minimum_dominant_fraction=0.0,
        minimum_dominant_margin=0.0,
    )
    optimized = OnlineEllipsoidInstanceGraph(config)
    reference = FullTablePruneGraph(config)

    # No graph deserializer exists today: constructor + these mutation APIs
    # establish the top-K invariant.  Seed one over-K legacy-style row anyway
    # and touch it immediately, proving the localized path repairs a row a
    # future loader would identify as changed.  A future bulk loader must call
    # the retained ``_prune(None)`` full-table reference once after loading.
    for graph in (optimized, reference):
        graph._positive[10] = {4: 0.1, 5: 0.2, 6: 0.3}
        for entity in (4, 5, 6):
            graph._views[(10, entity)] = {0}

    def canonical(graph):
        return {
            "positive": tuple(
                (component, tuple(sorted(row.items())))
                for component, row in sorted(graph._positive.items())
            ),
            "negative": tuple(
                (component, tuple(sorted(row.items())))
                for component, row in sorted(graph._negative.items())
            ),
            "views": tuple(
                (key, tuple(sorted(frames)))
                for key, frames in sorted(graph._views.items())
            ),
            "journal": tuple(
                (
                    frame,
                    tuple(
                        (
                            component,
                            tuple(sorted(positive.items())),
                            tuple(sorted(negative.items())),
                            tuple(
                                (entity, tuple(sorted(frames)))
                                for entity, frames in sorted(views.items())
                            ),
                        )
                        for component, (positive, negative, views) in sorted(
                            snapshot.items()
                        )
                    ),
                )
                for frame, snapshot in sorted(graph._journal.items())
            ),
            "statistics": graph.statistics(),
            "decoded": graph.decode(np.arange(1, 42, dtype=np.uint64)).tolist(),
        }

    def apply(method, *args, **kwargs):
        getattr(optimized, method)(*args, **kwargs)
        getattr(reference, method)(*args, **kwargs)
        assert canonical(optimized) == canonical(reference)

    frame_one = [
        ComponentEntityEvidence(9, ((10, 0.8), (11, 0.4))),
        ComponentEntityEvidence(7, ((10, 0.9), (12, 0.7))),
        ComponentEntityEvidence(8, ((10, 0.6), (11, 0.8))),
    ]
    frame_two = [
        ComponentEntityEvidence(6, ((10, 1.0), (12, 0.5))),
        ComponentEntityEvidence(7, ((11, 0.6),)),
        ComponentEntityEvidence(8, ((10, 0.7), (12, 0.9))),
    ]
    apply("update", 1, frame_one, occupied_component_ids=(10, 11, 12, 99))
    apply("update", 2, frame_two, occupied_component_ids=(10, 11, 12, 99))
    apply("rollback", 2)
    apply("update", 2, frame_two, occupied_component_ids=(10, 11, 12, 99))
    apply(
        "migrate_lineage_events",
        (
            (0, 99, ()),
            (1, 20, (10, 11)),
            # Ordered dependency: this event must observe the just-created 20.
            (1, 21, (20,)),
            (2, 0, (12,)),
        ),
    )
    apply(
        "update",
        3,
        [
            ComponentEntityEvidence(6, ((21, 0.5), (30, 0.8))),
            ComponentEntityEvidence(9, ((21, 0.9), (30, 0.4))),
            ComponentEntityEvidence(5, ((21, 0.7),)),
        ],
        occupied_component_ids=(21, 30),
    )
    apply("migrate_lineage", 40, (21, 30))

    # Explicit cold-load fallback: a future deserializer may populate rows
    # that have not passed through a mutation API.  Calling the retained
    # full-table form once must deterministically restore the same invariant.
    for graph in (optimized, reference):
        graph._positive[41] = {1: 0.1, 2: 0.3, 3: 0.2}
        graph._negative[41] = {1: 0.01, 2: 0.02, 3: 0.03}
        for entity in (1, 2, 3):
            graph._views[(41, entity)] = {1, 2}
    optimized._prune(None)
    reference._prune(None)
    assert canonical(optimized) == canonical(reference)
    assert tuple(optimized._positive[41]) == (2, 3)
    assert (41, 1) not in optimized._views


def test_protocol_entity_transfer_never_crosses_voxel_boundary():
    raw = np.asarray([[0.1, 0.1, 0.1], [1.1, 0.1, 0.1]], np.float32)
    entities = np.asarray([7, 8])
    protocol = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert np.array_equal(
        aggregate_entity_ids_to_protocol_surface(raw, entities, protocol, 1.0),
        [7, 8, 0],
    )


def test_core_entity_merge_cannot_split_or_relabel_baseline():
    instances = np.asarray([1, 1, 2, 2, 3, 3], np.int64)
    labels = np.asarray([11, 11, 11, 11, 26, 26], np.uint16)
    entities = np.asarray([7, 7, 7, 7, 7, 7], np.int64)
    output, diagnostics = merge_instance_cores_by_entity_evidence(
        instances,
        labels,
        entities,
        minimum_core_support_fraction=0.5,
        return_diagnostics=True,
    )
    assert np.array_equal(output[:4], [1, 1, 1, 1])
    assert np.array_equal(output[4:], [3, 3])
    assert diagnostics["merged_groups"] == 1


def test_sparse_or_ambiguous_entity_evidence_is_exact_noop():
    instances = np.asarray([1, 1, 1, 1, 2, 2, 2, 2], np.int64)
    labels = np.full(8, 11, np.uint16)
    entities = np.asarray([7, 0, 0, 0, 7, 8, 0, 0], np.int64)
    output = merge_instance_cores_by_entity_evidence(
        instances,
        labels,
        entities,
        minimum_core_support_fraction=0.5,
        minimum_entity_purity=0.7,
    )
    assert np.array_equal(output, instances)


def test_core_entity_merge_respects_geometry_pair_gate():
    instances = np.repeat(np.asarray([1, 2, 3]), 4)
    labels = np.full(len(instances), 11, np.uint16)
    entities = np.full(len(instances), 7, np.int64)
    output, diagnostics = merge_instance_cores_by_entity_evidence(
        instances,
        labels,
        entities,
        minimum_core_support_fraction=0.5,
        allowed_core_pairs=((1, 2),),
        return_diagnostics=True,
    )
    assert np.array_equal(output, [1] * 8 + [3] * 4)
    assert diagnostics["merged_cores"] == 1
    assert diagnostics["geometry_pair_gate"]
