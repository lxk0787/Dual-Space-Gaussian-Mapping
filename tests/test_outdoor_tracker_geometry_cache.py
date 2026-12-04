import numpy as np

from gmmapro.outdoor.instance_tracks import (
    CausalOutdoorInstanceTracker,
    OutdoorTrackConfig,
    OutdoorTrackObservation,
)


def _config() -> OutdoorTrackConfig:
    return OutdoorTrackConfig(
        support_radius_m=0.5,
        maximum_aabb_gap_m=1.0,
        maximum_centroid_distance_m=2.0,
        minimum_support_fraction=0.1,
        minimum_affinity=0.2,
        maximum_missed_frames=3,
        coreset_voxel_m=0.05,
        maximum_coreset_points=12,
        minimum_observation_points=3,
    )


def _observation(entity_id: int, center: float, seed: int) -> OutdoorTrackObservation:
    rng = np.random.default_rng(seed)
    points = rng.normal(0.0, 0.08, size=(40, 3)).astype(np.float32)
    points += np.asarray([center, 0.0, 2.0], np.float32)
    return OutdoorTrackObservation(entity_id, points)


def test_track_geometry_cache_survives_misses_and_invalidates_on_coreset_update():
    tracker = CausalOutdoorInstanceTracker(_config())
    track_id = tracker.update(0, [_observation(1, 0.0, 1)])[0].track_id
    track = tracker._tracks[track_id]

    assert track._geometry is None
    geometry = track.geometry
    assert tracker.geometry_cache_bytes() == sum(x.nbytes for x in (geometry.minimum, geometry.maximum, geometry.centroid))
    np.testing.assert_array_equal(geometry.minimum, np.min(track.points, axis=0))
    np.testing.assert_array_equal(geometry.maximum, np.max(track.points, axis=0))
    np.testing.assert_array_equal(geometry.centroid, np.mean(track.points, axis=0))
    assert track.geometry is geometry

    tracker.update(1, [])
    assert track.geometry is geometry

    distant = tracker.update(2, [_observation(2, 20.0, 2)])[0]
    assert distant.is_birth
    assert track.geometry is geometry

    matched = tracker.update(3, [_observation(3, 0.1, 3)])[0]
    assert not matched.is_birth
    assert matched.track_id == track_id
    assert track._geometry is None

    updated_geometry = track.geometry
    assert updated_geometry is not geometry
    np.testing.assert_array_equal(
        updated_geometry.minimum, np.min(track.points, axis=0)
    )
    np.testing.assert_array_equal(
        updated_geometry.maximum, np.max(track.points, axis=0)
    )
    np.testing.assert_array_equal(
        updated_geometry.centroid, np.mean(track.points, axis=0)
    )


def test_cached_geometry_preserves_pair_scores_assignments_and_coresets():
    class RecordingTracker(CausalOutdoorInstanceTracker):
        def __init__(self, config):
            super().__init__(config)
            self.pair_scores = []

        def _affinity(
            self, observation, track, context, spatial_bounds=None
        ):
            result = super()._affinity(
                observation, track, context, spatial_bounds=spatial_bounds
            )
            self.pair_scores.append(result)
            return result

    class BruteGeometryTracker(RecordingTracker):
        def _affinity(
            self, observation, track, context, spatial_bounds=None
        ):
            points = observation.points_world
            brute_bounds = (
                (
                    np.min(points, axis=0),
                    np.max(points, axis=0),
                    np.mean(points, axis=0),
                ),
                (
                    np.min(track.points, axis=0),
                    np.max(track.points, axis=0),
                    np.mean(track.points, axis=0),
                ),
            )
            return super()._affinity(
                observation, track, context, spatial_bounds=brute_bounds
            )

    cached = RecordingTracker(_config())
    brute = BruteGeometryTracker(_config())
    frames = (
        (
            _observation(3, 10.0, 3),
            _observation(1, 0.0, 1),
            _observation(2, 5.0, 2),
        ),
        (_observation(8, 10.1, 8), _observation(7, 0.1, 7)),
        (),
        (
            _observation(9, 20.0, 9),
            _observation(6, 5.1, 6),
            _observation(5, 0.2, 5),
        ),
        (_observation(11, 20.1, 11), _observation(10, 0.3, 10)),
        (_observation(12, 30.0, 12),),
    )

    for frame_index, observations in enumerate(frames):
        cached.pair_scores.clear()
        brute.pair_scores.clear()
        assert cached.update(frame_index, observations) == brute.update(
            frame_index, observations
        )
        assert cached.pair_scores == brute.pair_scores
        assert cached.statistics() == brute.statistics()
        assert tuple(cached._tracks) == tuple(brute._tracks)
        for track_id in cached._tracks:
            actual = cached._tracks[track_id]
            expected = brute._tracks[track_id]
            np.testing.assert_array_equal(actual.points, expected.points)
            assert actual.first_frame == expected.first_frame
            assert actual.last_frame == expected.last_frame
            assert actual.observation_frames == expected.observation_frames

        actual_support = cached.support(minimum_observation_frames=1)
        expected_support = brute.support(minimum_observation_frames=1)
        np.testing.assert_array_equal(actual_support[0], expected_support[0])
        np.testing.assert_array_equal(actual_support[1], expected_support[1])
        assert actual_support[2] == expected_support[2]
