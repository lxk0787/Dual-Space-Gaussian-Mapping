import numpy as np

from gmmapro.tracking import (
    LineageAuditObservation,
    LineageMergeAuditConfig,
    ReversibleLineageMergeAuditor,
)


def observation(label, source, x, mask, signature=None, instance=5):
    points = np.asarray([
        [x - .02, -.02, 1.0], [x + .02, -.02, 1.0],
        [x - .02, .02, 1.0], [x + .02, .02, 1.0],
    ] * 4, np.float32)
    return LineageAuditObservation(
        lineage_id=label, proposed_instance_id=instance,
        source_group_id=source, points_world=points, mask=mask,
        component_signature=signature,
    )


def test_persistent_visual_cannot_link_creates_reversible_child():
    config = LineageMergeAuditConfig(
        enabled=True, minimum_confirmations=2, minimum_points=4,
        minimum_bhattacharyya=.01, minimum_rgb_contrast=.05,
        minimum_trace_overlap=.01, window=4,
    )
    auditor = ReversibleLineageMergeAuditor(config)
    left = np.zeros((4, 4), bool); left[:, :2] = True
    right = np.zeros((4, 4), bool); right[:, 2:] = True
    rgb = np.zeros((4, 4, 3), np.uint8); rgb[:, 2:] = 255
    depth = np.ones((4, 4), np.float32)
    values = (
        observation(10, 1, -.2, left, {7: .5}),
        observation(20, 2, .2, right, {7: .5}),
    )
    auditor.observe(0, values, rgb, depth)
    auditor.observe(1, values, rgb, depth)
    allocated = iter((100, 101))
    resolved = auditor.resolve({10: 5, 20: 5}, lambda: next(allocated))
    assert resolved == {10: 5, 20: 100}
    assert auditor.drain_split_events() == ((5, 100),)
    assert auditor.drain_split_events() == ()
    assert auditor.statistics()["active_pairs"] == 1

    # Three contradictory same-CropFormer observations roll the resolver back
    # without rewriting either lineage's historical sufficient statistics.
    contradiction = (
        observation(10, 1, -.2, left, {7: .5}),
        observation(20, 1, .2, right, {7: .5}),
    )
    for frame in range(2, 5):
        auditor.observe(frame, contradiction, rgb, depth)
    assert auditor.resolve({10: 5, 20: 5}, lambda: next(allocated)) == {10: 5, 20: 5}
    assert auditor.statistics()["rolled_back"] == 1
    assert auditor.drain_split_events() == ()


def test_no_edge_or_gaussian_overlap_does_not_split_oversegmentation():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(
        enabled=True, minimum_confirmations=1, minimum_points=4,
        minimum_bhattacharyya=.01, minimum_rgb_contrast=.2,
        minimum_depth_jump_m=.2, minimum_aabb_gap_m=1.0,
        minimum_trace_overlap=.5,
    ))
    left = np.zeros((4, 4), bool); left[:, :2] = True
    right = np.zeros((4, 4), bool); right[:, 2:] = True
    auditor.observe(
        0,
        (observation(10, 1, -.1, left), observation(20, 2, .1, right)),
        np.zeros((4, 4, 3), np.uint8), np.ones((4, 4), np.float32),
    )
    assert auditor.resolve({10: 5, 20: 5}, lambda: 100) == {10: 5, 20: 5}


def test_persistent_cropformer_boundary_can_protect_depth_continuous_objects():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(
        enabled=True, minimum_confirmations=2, minimum_points=4,
        minimum_bhattacharyya=.01, minimum_rgb_contrast=.2,
        minimum_depth_jump_m=.2, minimum_aabb_gap_m=1.0,
        minimum_trace_overlap=.01,
        require_explicit_rgb_depth_or_gap=False,
    ))
    left = np.zeros((4, 4), bool); left[:, :2] = True
    right = np.zeros((4, 4), bool); right[:, 2:] = True
    values = (
        observation(10, 1, -.1, left, {7: .5}),
        observation(20, 2, .1, right, {7: .5}),
    )
    for frame in range(2):
        auditor.observe(
            frame, values, np.zeros((4, 4, 3), np.uint8),
            np.ones((4, 4), np.float32),
        )
    assert auditor.resolve({10: 5, 20: 5}, lambda: 100) == {10: 5, 20: 100}


def test_deterministic_graph_coloring_preserves_nonconflicting_lineages():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(enabled=True))
    auditor._pairs[(1, 2)] = {"active": True, "positive_views": [1], "contradictions": 0, "last": 1}
    auditor._pairs[(2, 3)] = {"active": True, "positive_views": [1], "contradictions": 0, "last": 1}
    values = iter((11, 12))
    resolved = auditor.resolve({3: 7, 2: 7, 1: 7}, lambda: next(values))
    assert resolved[1] == resolved[3] == 7
    assert resolved[2] == 11


def test_compatible_lineages_in_one_partition_share_one_child():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(enabled=True))
    auditor._pairs[(1, 2)] = {
        "active": True, "positive_views": [1], "contradictions": 0, "last": 1,
    }
    auditor._pairs[(1, 3)] = {
        "active": True, "positive_views": [1], "contradictions": 0, "last": 1,
    }
    allocated = iter((11, 12))
    resolved = auditor.resolve(
        {1: 7, 2: 7, 3: 7}, lambda: next(allocated)
    )

    assert resolved == {1: 7, 2: 11, 3: 11}
    assert auditor.statistics()["children"] == 1
    assert auditor.drain_split_events() == ((7, 11),)


def test_historical_cannot_link_follows_reversible_current_root():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(enabled=True))
    auditor._pairs[(1, 2)] = {
        "active": True, "positive_views": [1], "contradictions": 0, "last": 1,
    }
    allocated = iter((11, 12))
    first = auditor.resolve(
        {1: 7, 2: 7}, lambda: next(allocated), lineage_roots={1: 1, 2: 2}
    )
    assert first == {1: 7, 2: 11}

    # OVI subsequently folds lineage 2 into the more complete root 3.  The
    # child follows that root instead of leaving lineage 2 as a duplicate
    # historical fragment, and it reuses the same object identity.
    merged = auditor.resolve(
        {1: 7, 3: 7}, lambda: next(allocated),
        lineage_roots={1: 1, 2: 3, 3: 3},
    )
    assert merged == {1: 7, 3: 11}
    assert auditor.statistics()["children"] == 1
    assert auditor.drain_split_events() == ((7, 11),)

    # Detaching the current root is reversible because raw audit evidence was
    # never destructively re-keyed.
    detached = auditor.resolve(
        {1: 7, 2: 7, 3: 8}, lambda: next(allocated),
        lineage_roots={1: 1, 2: 2, 3: 3},
    )
    assert detached == {1: 7, 2: 11, 3: 8}


def test_detached_partition_reconnects_to_unambiguous_existing_object():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(
        enabled=True, minimum_reconnect_support=.08,
        minimum_reconnect_margin=.05,
    ))
    auditor._pairs[(1, 2)] = {
        "active": True, "positive_views": [1], "contradictions": 0, "last": 1,
    }
    resolved = auditor.resolve(
        {1: 7, 2: 7, 3: 9}, lambda: 11,
        reconnect_scores=lambda labels, proposed: {7: .15, 9: .10},
    )

    assert resolved == {1: 7, 2: 9, 3: 9}
    assert auditor.statistics()["children"] == 0
    assert auditor.statistics()["reconnect_activations"] == 1
    assert auditor.statistics()["reconnect_overrides"] == 1
    assert auditor.reconnect_records() == ({
        "lineages": [2], "target_instance": 9,
    },)
    assert auditor.drain_split_events() == ()


def test_reconnect_margin_rejects_ambiguous_neighbor():
    auditor = ReversibleLineageMergeAuditor(LineageMergeAuditConfig(
        enabled=True, minimum_reconnect_support=.08,
        minimum_reconnect_margin=.05,
    ))
    auditor._pairs[(1, 2)] = {
        "active": True, "positive_views": [1], "contradictions": 0, "last": 1,
    }
    resolved = auditor.resolve(
        {1: 7, 2: 7, 3: 9, 4: 10}, lambda: 11,
        reconnect_scores=lambda labels, proposed: {9: .10, 10: .07},
    )
    assert resolved[2] == 11
    assert auditor.statistics()["children"] == 1
