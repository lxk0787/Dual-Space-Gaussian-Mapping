from dataclasses import replace
import copy
import os

import numpy as np
import pytest

from gmmapro.contracts import FrameInput, LiftedEntity
from gmmapro.tracking import (
    ObservationReplayCache, ObservationReplayPacket, ProjectionContext,
    TrackFirstAssociation, TrackFirstConfig, TrackObservation,
)


def observation(frame, entity, candidates):
    return TrackObservation(
        frame, entity, tuple(candidates), ((11, 1.0),),
        tuple((key, min(1.0, score)) for key, score in candidates),
        (-.1, -.1, 1.9), (.1, .1, 2.1), 1.0, 1.0,
    )


def test_track_first_birth_miss_occlusion_cannot_link_and_determinism():
    tracker = TrackFirstAssociation(window=3, lock_threshold=.2)
    tracker.register_birth(7, observation(0, 1, ()))
    assert tracker.choose(0, (observation(0, 1, ((7, .9),)),)) == (7,)
    assert tracker.choose(1, (observation(1, 1, ((7, .9),)),)) == (7,)
    # An occluded/missing frame creates no merge or identity mutation.
    assert tracker.choose(2, ()) == ()
    assert tracker.choose(3, (observation(3, 1, ((7, .9),)),)) == (7,)
    assert tracker.is_committed(7)
    # Same-frame candidate reuse is blocked, therefore a second entity births.
    assert tracker.choose(4, (observation(4, 1, ((7, .9),)), observation(4, 2, ((7, .8),)))) == (7, 0)


def test_track_first_component_and_instance_lineage_is_deterministic():
    tracker = TrackFirstAssociation(window=2, lock_threshold=.2)
    tracker.register_birth(8, observation(0, 1, ()))
    tracker.migrate_components(21, (11, 12))
    migrated = TrackObservation(1, 1, (), ((21, 1.0),), ((8, .8),),
                                (-.1, -.1, 1.9), (.1, .1, 2.1))
    assert tracker.choose(1, (migrated,)) == (8,)
    tracker.migrate_instance(8, 3)
    assert tracker.is_committed(3)


def test_batched_component_lineage_matches_sequential_migration():
    tracker = TrackFirstAssociation(config=_robust_config())
    tracker.choose(0, ())
    tracker.register_birth(8, observation(0, 1, ()))
    track = tracker._tracks[8]
    track.component_history = [
        (0, {11: .4, 12: .6, 30: .5}),
        (1, {21: .3, 30: .2}),
    ]
    track.component_histogram = {11: .4, 12: .6, 21: .3, 30: .7}
    track.support_component_histogram = {11: 2., 12: 3., 30: 1.}
    sequential = copy.deepcopy(tracker)
    batched = copy.deepcopy(tracker)
    events = (
        (21, (11, 12)), (0, (11,)), (21, (21,)),
        (41, (21, 30)), (0, (41,)),
    )
    for result, sources in events:
        sequential.migrate_components(result, sources)
    batched.migrate_component_events(events)
    first = sequential._tracks[8]
    second = batched._tracks[8]
    assert first.component_history == second.component_history
    assert first.component_histogram == second.component_histogram
    assert first.support_component_histogram == second.support_component_histogram
    assert sequential._component_to_tracks == batched._component_to_tracks


def test_replay_packet_round_trip_does_not_require_geometry(tmp_path):
    depth = np.ones((2, 2), np.float32)
    entity = LiftedEntity(3, np.ones((2, 2), bool), np.ones((4, 3), np.float32))
    frame = FrameInput(4, np.zeros((2, 2, 3), np.uint8), depth, np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32), np.ones((2, 2), np.int32), (entity,))
    cache = ObservationReplayCache(tmp_path)
    cache.write(ObservationReplayPacket(
        frame, np.array([11]), np.array([.7]), np.ones((2, 2), np.uint32),
        decoded_raycast=np.full((2, 2), 5, np.uint32),
        component_offsets=np.array([0, 1]), association_instance_ids=np.array([5]),
        association_scores=np.array([.8]), association_is_new=np.array([1]),
        depth_consistency=np.array([1.]), visible_fraction=np.array([1.]),
    ))
    replay = cache.read(4)
    assert replay.frame.frame_id == frame.frame_id
    np.testing.assert_array_equal(replay.frame.entities[0].points_world, entity.points_world)
    np.testing.assert_array_equal(replay.native_raycast, np.ones((2, 2), np.uint32))
    np.testing.assert_array_equal(replay.decoded_raycast, np.full((2, 2), 5, np.uint32))
    association = cache.associations(replay)[0]
    assert association.instance_id == 5 and association.is_new_instance


def _surface_observation(frame, entity, mask, points, candidates=(), component=11):
    return TrackObservation(
        frame_id=frame,
        entity_id=entity,
        native_scores=tuple(candidates),
        component_histogram=((component, 1.0),),
        bounds_min_xyz=(-.2, -.2, 1.9),
        bounds_max_xyz=(.2, .2, 2.1),
        mask=mask,
        surface_points_world=points,
    )


def _projection_fixture(depth_value=2.0):
    depth = np.full((32, 32), depth_value, np.float32)
    intrinsics = np.array([[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]])
    rows, columns = np.mgrid[12:20, 12:20]
    z = np.full(rows.size, 2.0)
    x = (columns.reshape(-1) - 16.) * z / 40.
    y = (rows.reshape(-1) - 16.) * z / 40.
    points = np.column_stack((x, y, z)).astype(np.float32)
    mask = np.zeros((32, 32), bool)
    mask[12:20, 12:20] = True
    context = ProjectionContext(1, depth, np.eye(4), intrinsics)
    return mask, points, context


def test_batched_cuda_projection_matches_cpu_when_cuda_is_available():
    if os.environ.get("GMMAP_TEST_CUDA_PROJECTION") != "1":
        pytest.skip("set GMMAP_TEST_CUDA_PROJECTION=1 on an explicitly selected GPU")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    mask, points, context = _projection_fixture()
    base = _robust_config()
    cpu = TrackFirstAssociation(config=base)
    cuda = TrackFirstAssociation(config=replace(base, projection_cuda_enabled=True))
    observation = _surface_observation(0, 1, mask, points)
    cpu.register_birth(4, observation)
    cuda.register_birth(4, observation)
    expected = cpu._project_tracks(context)[4]
    actual = cuda._project_tracks(context)[4]
    np.testing.assert_array_equal(actual.pixel_ids, expected.pixel_ids)
    np.testing.assert_array_equal(actual.footprint_pixel_ids, expected.footprint_pixel_ids)
    assert actual.comparable_support == expected.comparable_support
    assert actual.visible_fraction == pytest.approx(expected.visible_fraction)
    assert actual.depth_consistency == pytest.approx(expected.depth_consistency)


def test_history_reprojection_recovers_tentative_track_after_component_change():
    mask, points, context = _projection_fixture()
    tracker = TrackFirstAssociation(config=TrackFirstConfig(
        window=3, lock_threshold=.2, minimum_confirmed_observations=2,
        tentative_max_age=6, observation_history_enabled=True,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points))
    # No native evidence and a completely new component ID: only the posed
    # observation history can retain identity before map evidence commit.
    current = _surface_observation(1, 1, mask, points, component=99)
    assert tracker.choose(1, (current,), projection_context=context) == (7,)
    assert tracker.last_reprojection_scores[0] == 1.0
    assert tracker.statistics()["track_first_births"] == 1


def test_depth_occlusion_suppresses_missing_evidence():
    mask, points, _ = _projection_fixture()
    _, _, occluded_context = _projection_fixture(depth_value=1.0)
    tracker = TrackFirstAssociation(config=TrackFirstConfig(
        window=3, lock_threshold=.2, minimum_confirmed_observations=2,
        tentative_max_age=6, observation_history_enabled=True,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points))
    assert tracker.choose(1, (), projection_context=occluded_context) == ()
    statistics = tracker.statistics()
    assert statistics["track_first_misses"] == 0
    assert statistics["track_first_occlusion_misses_suppressed"] == 1


def test_window_consensus_commits_and_stale_tentative_retires():
    config = TrackFirstConfig(
        window=3, lock_threshold=.2, minimum_confirmed_observations=2,
        tentative_max_age=4, observation_history_enabled=True,
    )
    tracker = TrackFirstAssociation(config=config)
    tracker.choose(0, ())
    tracker.register_birth(7, observation(0, 1, ()))
    assert tracker.choose(1, (observation(1, 1, ((7, .9),)),)) == (7,)
    assert tracker.choose(2, (observation(2, 1, ((7, .9),)),)) == (7,)
    assert tracker.is_committed(7)
    tracker.register_birth(8, observation(2, 2, ()))
    tracker.choose(3, ())
    tracker.choose(4, ())
    tracker.choose(5, ())
    tracker.choose(6, ())
    assert tracker.consume_retired_ids() == (8,)
    assert tracker.statistics()["track_first_tentative"] == 0


def test_global_assignment_preserves_second_best_for_higher_total_affinity():
    tracker = TrackFirstAssociation(config=TrackFirstConfig(
        window=3, lock_threshold=.2, minimum_confirmed_observations=2,
        tentative_max_age=6, observation_history_enabled=True,
    ))
    tracker.choose(0, ())
    tracker.register_birth(1, observation(0, 1, ()))
    tracker.register_birth(2, observation(0, 2, ()))
    first = observation(1, 1, ((1, .90), (2, .80)))
    second = observation(1, 2, ((1, .85),))
    assert tracker.choose(1, (first, second)) == (2, 1)


def _robust_config(**overrides):
    values = dict(
        window=5,
        lock_threshold=.25,
        component_weight=.45,
        reprojection_weight=.45,
        native_weight=0.0,
        aabb_weight=.10,
        minimum_cues=1,
        minimum_confirmed_observations=3,
        tentative_max_age=10,
        tentative_max_misses=3,
        observation_history_enabled=True,
        robust_history_enabled=True,
        projection_splat_radius_px=0,
        projection_min_support=4,
    )
    values.update(overrides)
    return TrackFirstConfig(**values)


def test_robust_projection_is_bidirectional_not_containment_only():
    mask, points, context = _projection_fixture()
    tracker = TrackFirstAssociation(config=_robust_config())
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points))
    projection = tracker._project_tracks(context)[7]
    assert tracker._mask_overlap(
        _surface_observation(1, 1, mask, points), projection
    ) == 1.0
    containing = np.zeros_like(mask)
    containing[8:24, 8:24] = True
    score = tracker._mask_overlap(
        _surface_observation(1, 1, containing, points), projection
    )
    # The old one-sided score was 1.0 merely because all history points were
    # contained.  Symmetric coverage exposes that they explain only 1/4 of the
    # larger entity.
    assert .35 < score < .45


def test_robust_identity_ignores_native_label_feedback():
    mask, points, _ = _projection_fixture()
    tracker = TrackFirstAssociation(config=_robust_config())
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points, component=11))
    unrelated = _surface_observation(
        1, 1, np.zeros_like(mask), points + np.array([5., 0., 0.], np.float32),
        candidates=((7, 1.0),), component=99,
    )
    assert tracker.choose(1, (unrelated,)) == (0,)


def test_committed_native_prior_cannot_match_without_independent_geometry():
    mask, points, _ = _projection_fixture()
    tracker = TrackFirstAssociation(config=_robust_config(
        component_weight=.375, reprojection_weight=.375,
        native_weight=.15, aabb_weight=.10,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points, component=11))
    tracker._tracks[7].committed = True
    unrelated = _surface_observation(
        1, 1, np.zeros_like(mask), points + np.array([5., 0., 0.], np.float32),
        candidates=((7, 1.0),), component=99,
    )
    assert tracker.choose(1, (unrelated,)) == (0,)


def test_native_continuity_guard_recovers_tentative_only_with_independent_support():
    mask, points, _ = _projection_fixture()
    tracker = TrackFirstAssociation(config=_robust_config(
        component_weight=.375, reprojection_weight=.375,
        native_weight=.15, aabb_weight=.10,
        native_continuity_guard=True,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points, component=11))
    unsupported = _surface_observation(
        1, 1, np.zeros_like(mask), points + np.array([5., 0., 0.], np.float32),
        candidates=((7, .8),), component=99,
    )
    assert tracker.choose(1, (unsupported,)) == (0,)

    supported = replace(
        unsupported,
        frame_id=2,
        reprojection_scores=((7, .11),),
    )
    assert tracker.choose(2, (supported,)) == (7,)
    assert tracker.last_scores[0] == pytest.approx(.8)
    supported = _surface_observation(
        2, 1, np.zeros_like(mask), points,
        candidates=((7, 1.0),), component=11,
    )
    assert tracker.choose(2, (supported,)) == (7,)


def test_visibility_conditioned_affinity_does_not_double_penalize_partial_view():
    config = _robust_config(
        lock_threshold=.18,
        component_weight=.375,
        reprojection_weight=.375,
        native_weight=.15,
        aabb_weight=.10,
        native_continuity_guard=True,
        visibility_conditioned_affinity=True,
    )
    tracker = TrackFirstAssociation(config=config)
    tracker.choose(0, ())
    tracker.register_birth(7, observation(0, 1, ()))
    partial = replace(
        observation(1, 1, ((7, .8),)),
        visible_fraction=.05,
    )
    assert tracker.choose(1, (partial,)) == (7,)
    assert tracker.last_scores[0] == pytest.approx(.895)


def test_confirmed_match_cascade_prevents_tentative_track_stealing():
    tracker = TrackFirstAssociation(config=_robust_config(
        lock_threshold=.18,
        component_weight=.375,
        reprojection_weight=.375,
        native_weight=.15,
        aabb_weight=.10,
        native_continuity_guard=True,
        visibility_conditioned_affinity=True,
        confirmed_match_cascade=True,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, observation(0, 1, ()))
    tracker.register_birth(8, observation(0, 2, ()))
    tracker._tracks[7].committed = True
    current = observation(1, 1, ((7, .8), (8, .9)))
    assert tracker.choose(1, (current,)) == (7,)
    statistics = tracker.statistics()
    assert statistics["track_first_committed_cascade_matches"] == 1
    assert statistics["track_first_tentative_cascade_matches"] == 0


def test_visible_depth_consistent_non_overlap_rejects_large_component_alias():
    mask, points, context = _projection_fixture()
    tracker = TrackFirstAssociation(config=_robust_config(
        lock_threshold=.18,
        component_weight=.375,
        reprojection_weight=.375,
        native_weight=.15,
        aabb_weight=.10,
        native_continuity_guard=True,
        visibility_conditioned_affinity=True,
        visible_contradiction_gate=True,
        visible_contradiction_min_fraction=.10,
        visible_contradiction_max_overlap=.02,
        visible_contradiction_min_depth_consistency=.50,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, _surface_observation(0, 1, mask, points))
    disjoint = np.zeros_like(mask)
    disjoint[0:4, 0:4] = True
    current = _surface_observation(
        1, 2, disjoint, points, candidates=((7, 1.0),), component=11,
    )
    assert tracker.choose(1, (current,), projection_context=context) == (0,)
    assert tracker.statistics()[
        "track_first_visible_contradiction_rejections"
    ] == 1


def test_retired_tentative_alias_requires_multiview_committed_shadow():
    tracker = TrackFirstAssociation(config=_robust_config(
        lock_threshold=.18,
        component_weight=.375,
        reprojection_weight=.375,
        native_weight=.15,
        aabb_weight=.10,
        native_continuity_guard=True,
        visibility_conditioned_affinity=True,
        confirmed_match_cascade=True,
        retired_tentative_alias=True,
        tentative_max_misses=3,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, observation(0, 1, ()))
    tracker.register_birth(8, observation(0, 2, ()))
    tracker._tracks[7].committed = True
    for frame in range(1, 4):
        assert tracker.choose(
            frame, (observation(frame, 1, ((7, .8), (8, .8))),)
        ) == (7,)
    tracker.choose(4, ())
    assert tracker.consume_retired_aliases() == ((8, 7),)
    assert tracker.consume_retired_ids() == (8,)
    assert tracker.statistics()["track_first_retired_tentative_aliases"] == 1


def test_hard_same_frame_conflict_blocks_retired_tentative_alias():
    tracker = TrackFirstAssociation(config=_robust_config(
        lock_threshold=.18,
        component_weight=.375,
        reprojection_weight=.375,
        native_weight=.15,
        aabb_weight=.10,
        native_continuity_guard=True,
        visibility_conditioned_affinity=True,
        confirmed_match_cascade=True,
        retired_tentative_alias=True,
        tentative_max_misses=3,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, observation(0, 1, ()))
    tracker.register_birth(8, observation(0, 2, ()))
    tracker._tracks[7].committed = True
    # Both tracks win distinct category-agnostic entities in this frame.  That
    # cannot-link is permanent even if later views make 8 look like a duplicate.
    first = observation(1, 1, ((7, .9), (8, .8)))
    second = observation(1, 2, ((8, .9),))
    assert tracker.choose(1, (first, second), ((1, 2),)) == (7, 8)
    for frame in range(2, 5):
        tracker.choose(frame, (observation(frame, 1, ((7, .8), (8, .8))),))
    tracker.choose(5, ())
    assert tracker.consume_retired_aliases() == ()
    assert tracker.consume_retired_ids() == (8,)


def test_typed_same_source_fragments_can_share_one_track():
    mask, points, _ = _projection_fixture()
    tracker = TrackFirstAssociation(config=_robust_config())
    tracker.choose(0, ())
    birth = _surface_observation(0, 1, mask, points)
    birth = TrackObservation(**{**birth.__dict__, "source_group_id": 9})
    tracker.register_birth(7, birth)
    first = TrackObservation(**{
        **_surface_observation(1, 1, mask, points).__dict__,
        "source_group_id": 9,
    })
    second = TrackObservation(**{
        **_surface_observation(1, 2, mask, points).__dict__,
        "source_group_id": 9,
    })
    assert tracker.choose(1, (first, second), cannot_link_entities=()) == (7, 7)
    # Same-frame siblings contribute geometry, but only one temporal vote.
    assert tracker._tracks[7].total_observations == 2


def test_robust_tentative_retirement_uses_consecutive_misses_not_birth_age():
    tracker = TrackFirstAssociation(config=_robust_config(
        minimum_confirmed_observations=5, tentative_max_misses=2,
    ))
    tracker.choose(0, ())
    tracker.register_birth(7, observation(0, 1, ()))
    # Keep the track alive beyond the legacy maximum birth age with one-frame
    # gaps.  Component overlap is sufficient and native feedback is ignored.
    for frame in range(1, 13):
        current = () if frame % 2 == 0 else (observation(frame, 1, ((7, .9),)),)
        tracker.choose(frame, current)
    assert tracker.consume_retired_ids() == ()
    assert 7 in tracker._tracks


def test_robust_support_persists_beyond_short_window():
    tracker = TrackFirstAssociation(config=_robust_config(
        window=3, minimum_confirmed_observations=3,
        support_points_total=32, history_points_per_observation=4,
    ))
    tracker.choose(0, ())
    base = np.array([[0., 0., 2.], [.04, 0., 2.], [0., .04, 2.], [.04, .04, 2.]], np.float32)
    mask = np.ones((2, 2), bool)
    tracker.register_birth(7, _surface_observation(0, 1, mask, base))
    for frame in range(1, 6):
        shifted = base + np.array([frame * .2, 0., 0.], np.float32)
        tracker._update_track(
            tracker._tracks[7],
            _surface_observation(frame, 1, mask, shifted),
            ((7, 1.0),),
        )
    track = tracker._tracks[7]
    assert len(track.surface_history) == 3
    assert np.min(track.support_points_world[:, 0]) == 0.0
    assert np.max(track.support_points_world[:, 0]) > .8
