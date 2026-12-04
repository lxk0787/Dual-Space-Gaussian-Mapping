import numpy as np
import pytest

from gmmapro.outdoor.instance_tracks import (
    CausalOutdoorInstanceTracker,
    OutdoorProjectionContext,
    OutdoorTrackConfig,
    OutdoorTrackObservation,
)


def observation(entity_id, x):
    return OutdoorTrackObservation(
        entity_id,
        np.asarray([[x, 0.0, 0.0], [x + 0.1, 0.0, 0.0], [x, 0.1, 0.0]], np.float32),
    )


def config(**overrides):
    values = dict(
        support_radius_m=0.4,
        maximum_aabb_gap_m=1.0,
        maximum_centroid_distance_m=3.0,
        minimum_support_fraction=0.2,
        minimum_affinity=0.2,
        maximum_missed_frames=2,
        coreset_voxel_m=0.05,
        maximum_coreset_points=100,
        minimum_observation_points=3,
    )
    values.update(overrides)
    return OutdoorTrackConfig(**values)


def test_birth_match_miss_and_support_are_causal():
    tracker = CausalOutdoorInstanceTracker(config())
    first = tracker.update(0, [observation(1, 0.0)])
    assert first[0].is_birth
    tracker.update(1, [])
    second = tracker.update(2, [observation(7, 0.15)])
    assert not second[0].is_birth
    assert second[0].track_id == first[0].track_id
    xyz, ids, stats = tracker.support(minimum_observation_frames=2)
    assert len(xyz) == len(ids) > 0
    assert set(ids) == {first[0].track_id}
    assert stats["tracks_retained"] == 1
    lifecycle = tracker.statistics()
    assert lifecycle == {
        "tracks_total": 1,
        "tracks_active": 1,
        "tracks_multi_view": 1,
        "births": 1,
        "matches": 1,
        "rejections": 0,
    }


def test_same_frame_cannot_link_is_hard():
    tracker = CausalOutdoorInstanceTracker(config())
    original = tracker.update(0, [observation(1, 0.0)])[0].track_id
    assignments = tracker.update(1, [observation(1, 0.05), observation(2, 0.1)])
    assert len({item.track_id for item in assignments}) == 2
    assert original in {item.track_id for item in assignments}


def test_distant_observation_births_new_track():
    tracker = CausalOutdoorInstanceTracker(config())
    first = tracker.update(0, [observation(1, 0.0)])[0]
    second = tracker.update(1, [observation(1, 10.0)])[0]
    assert second.is_birth
    assert first.track_id != second.track_id


def test_deterministic_under_input_order():
    def run(order):
        tracker = CausalOutdoorInstanceTracker(config())
        tracker.update(0, [observation(1, 0.0), observation(2, 2.0)])
        result = tracker.update(1, [observation(entity, x) for entity, x in order])
        xyz, ids, stats = tracker.support(minimum_observation_frames=1)
        return [(item.entity_id, item.track_id) for item in result], xyz, ids, stats

    first = run([(9, 2.1), (7, 0.1)])
    second = run([(7, 0.1), (9, 2.1)])
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])
    assert np.array_equal(first[2], second[2])
    assert first[3] == second[3]


def test_rejects_non_monotonic_frames():
    tracker = CausalOutdoorInstanceTracker(config())
    tracker.update(0, [])
    with pytest.raises(ValueError):
        tracker.update(0, [])


def test_transient_spatial_cache_matches_reference_after_every_update():
    class ReferenceTracker(CausalOutdoorInstanceTracker):
        def _affinity(self, observation, track, context, spatial_bounds=None):
            return super()._affinity(observation, track, context)

    current, reference = CausalOutdoorInstanceTracker(config()), ReferenceTracker(config())
    rng = np.random.default_rng(37)
    for frame in range(12):
        observations = [OutdoorTrackObservation(i + 1, rng.normal(size=(70, 3)).astype(np.float32) * .05
                                               + np.asarray([i * 2 + frame * .03, 0, 2], np.float32))
                        for i in range(4) if (i + frame) % 5]
        assert current.update(frame, observations) == reference.update(frame, observations)
        actual = current.support(minimum_observation_frames=1)
        expected = reference.support(minimum_observation_frames=1)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        assert actual[2] == expected[2]


def projection_config(**overrides):
    values = dict(
        support_radius_m=0.1,
        maximum_aabb_gap_m=2.0,
        maximum_centroid_distance_m=3.0,
        minimum_support_fraction=0.5,
        minimum_affinity=0.3,
        maximum_missed_frames=2,
        coreset_voxel_m=0.05,
        maximum_coreset_points=100,
        minimum_observation_points=3,
        geometry_affinity_weight=0.1,
        projection_affinity_weight=0.7,
        aabb_affinity_weight=0.1,
        centroid_affinity_weight=0.1,
        minimum_projection_overlap=0.5,
        minimum_projected_points=3,
        projection_radius_pixels=1.5,
        projection_depth_tolerance_m=0.2,
    )
    values.update(overrides)
    return OutdoorTrackConfig(**values)


def projected_observation(entity_id, shift):
    points = np.asarray(
        [[shift, 0.0, 5.0], [shift + 0.1, 0.0, 5.0], [shift, 0.1, 5.0]],
        np.float32,
    )
    pixels = np.asarray([[10, 10], [10, 11], [11, 10]], np.float32)
    return OutdoorTrackObservation(entity_id, points, pixels)


def projection_context(depth=None):
    return OutdoorProjectionContext(
        intrinsics=np.asarray([[10.0, 0.0, 10.0], [0.0, 10.0, 10.0], [0.0, 0.0, 1.0]]),
        world_from_camera=np.eye(4),
        depth_m=np.zeros((24, 24), np.float32) if depth is None else depth,
    )


def test_reprojection_rescues_sparse_geometry_match():
    tracker = CausalOutdoorInstanceTracker(projection_config())
    first = tracker.update(0, [projected_observation(1, 0.0)])[0]
    second = tracker.update(
        1,
        [projected_observation(7, 0.6)],
        projection_context=projection_context(),
    )[0]
    assert second.track_id == first.track_id
    assert not second.is_birth
    assert second.geometry_support == 0.0
    assert second.projection_overlap >= 2.0 / 3.0


def test_occluded_projection_cannot_rescue_geometry_mismatch():
    tracker = CausalOutdoorInstanceTracker(projection_config())
    first = tracker.update(0, [projected_observation(1, 0.0)])[0]
    depth = np.zeros((24, 24), np.float32)
    depth[9:13, 9:13] = 1.0
    second = tracker.update(
        1,
        [projected_observation(7, 0.6)],
        projection_context=projection_context(depth),
    )[0]
    assert second.track_id != first.track_id
    assert second.is_birth


def test_projection_rescue_preserves_reliable_geometry_score():
    baseline = CausalOutdoorInstanceTracker(
        config(
            support_radius_m=0.4,
            geometry_affinity_weight=0.7,
            projection_affinity_weight=0.0,
            aabb_affinity_weight=0.2,
            centroid_affinity_weight=0.1,
        )
    )
    rescue = CausalOutdoorInstanceTracker(
        config(
            support_radius_m=0.4,
            geometry_affinity_weight=0.7,
            projection_affinity_weight=0.7,
            aabb_affinity_weight=0.2,
            centroid_affinity_weight=0.1,
            minimum_projection_overlap=0.5,
            projection_rescue_only=True,
        )
    )
    baseline.update(0, [observation(1, 0.0)])
    rescue.update(0, [observation(1, 0.0)])
    baseline_match = baseline.update(1, [observation(3, 0.05)])[0]
    rescue_match = rescue.update(1, [observation(3, 0.05)])[0]
    assert baseline_match.track_id == rescue_match.track_id
    assert baseline_match.affinity == pytest.approx(rescue_match.affinity)


def test_projection_rescue_runs_only_after_geometry_assignment():
    rescue = CausalOutdoorInstanceTracker(
        projection_config(
            geometry_affinity_weight=0.7,
            projection_affinity_weight=0.7,
            aabb_affinity_weight=0.2,
            centroid_affinity_weight=0.1,
            projection_rescue_only=True,
        )
    )
    first = rescue.update(0, [projected_observation(1, 0.0)])[0]
    second = rescue.update(
        1,
        [projected_observation(7, 0.6)],
        projection_context=projection_context(),
    )[0]
    assert not second.is_birth
    assert second.track_id == first.track_id
    assert second.geometry_support == 0.0
    assert second.projection_overlap >= 2.0 / 3.0


def test_zero_projection_weight_cannot_bypass_geometry_gate():
    tracker = CausalOutdoorInstanceTracker(
        projection_config(
            geometry_affinity_weight=0.7,
            projection_affinity_weight=0.0,
            aabb_affinity_weight=0.2,
            centroid_affinity_weight=0.1,
            minimum_projection_overlap=0.1,
        )
    )
    first = tracker.update(0, [projected_observation(1, 0.0)])[0]
    second = tracker.update(
        1,
        [projected_observation(7, 0.6)],
        projection_context=projection_context(),
    )[0]
    assert second.is_birth
    assert second.track_id != first.track_id
    assert second.geometry_support == 0.0


def test_zero_projection_weight_skips_projection_work(monkeypatch):
    tracker = CausalOutdoorInstanceTracker(config())
    tracker.update(0, [observation(1, 0.0)])

    def unexpected(*_args, **_kwargs):
        raise AssertionError("disabled reprojection must not be evaluated")

    monkeypatch.setattr(tracker, "_projection_overlap", unexpected)
    matched = tracker.update(
        1, [observation(2, 0.05)], projection_context=projection_context()
    )[0]
    assert not matched.is_birth
