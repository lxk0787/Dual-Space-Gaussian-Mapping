from types import SimpleNamespace

import numpy as np
import pytest

from gmmapro.outdoor.object_language_bank import (
    TrackLanguageBank,
    TrackLanguageObservation,
)
from gmmapro.outdoor.segmentation import (
    HybridLightweightSemanticProvider,
    KeyframeSemanticProvider,
    RegionLanguageFeature,
)
from gmmapro.outdoor.semantic_map import SemanticPrediction


def observation(track_id, feature, weight=1.0):
    return TrackLanguageObservation(track_id, np.asarray(feature, np.float32), weight)


def test_weighted_update_is_normalized_and_same_frame_deduplicated():
    bank = TrackLanguageBank(minimum_observations=1)
    summary = bank.update_frame(
        0,
        [observation(4, [1, 0], 1), observation(4, [0, 2], 3)],
    )
    assert summary["accepted_regions"] == 2
    assert summary["tracks_updated"] == 1
    record = bank.records()[0]
    assert record["observation_count"] == 1
    assert record["weight"] == pytest.approx(4.0)
    assert np.asarray(record["prototype"], np.float32) == pytest.approx(
        np.asarray([1.0, 3.0]) / np.sqrt(10.0), abs=5e-4
    )


def test_only_stable_tracks_are_queryable_and_ties_use_track_id():
    bank = TrackLanguageBank(minimum_observations=2)
    bank.update_frame(0, [observation(9, [1, 0]), observation(3, [1, 0])])
    assert bank.query([1, 0]) == []
    bank.update_frame(1, [observation(9, [1, 0]), observation(3, [1, 0])])
    assert [row["track_id"] for row in bank.query([1, 0])] == [3, 9]


def test_empty_zero_norm_and_replay_are_safe():
    bank = TrackLanguageBank(minimum_observations=1)
    summary = bank.update_frame(
        0,
        [observation(1, [0, 0]), observation(2, [np.nan, 0]), observation(0, [1, 0])],
    )
    assert summary == {
        "input_regions": 3,
        "accepted_regions": 0,
        "ignored_regions": 3,
        "tracks_updated": 0,
    }
    assert bank.records() == []
    with pytest.raises(ValueError):
        bank.update_frame(0, [])
    with pytest.raises(ValueError):
        bank.query([0, 0])


def test_merge_and_retract_preserve_distinct_frame_counts():
    bank = TrackLanguageBank(minimum_observations=1)
    bank.update_frame(0, [observation(1, [1, 0]), observation(2, [0, 1])])
    bank.update_frame(1, [observation(1, [1, 0])])
    bank.update_frame(2, [observation(2, [0, 1])])
    bank.merge_tracks(1, [2])
    record = bank.records()[0]
    assert record["track_id"] == 1
    assert record["observation_count"] == 3
    assert record["observation_count_is_lower_bound"] is True
    assert record["weight"] == pytest.approx(4.0)
    bank.retract_frame(0)
    record = bank.records()[0]
    assert record["observation_count"] == 2
    assert record["prototype"].astype(np.float32) == pytest.approx(
        [1 / np.sqrt(2), 1 / np.sqrt(2)], abs=5e-4
    )
    bank.remove_track(1)
    assert bank.records(stable_only=False) == []


def test_save_load_preserves_moments_queries_and_provenance(tmp_path):
    bank = TrackLanguageBank(
        minimum_observations=2,
        feature_provenance={"model_name": "mock", "pretrained": "frozen"},
    )
    bank.update_frame(0, [observation(5, [1, 2, 0], 0.25)])
    bank.update_frame(1, [observation(5, [2, 1, 0], 0.75)])
    bank.set_track_spatial_summary(
        5,
        centroid=np.asarray([1.0, 2.0, 3.0]),
        minimum=np.asarray([0.0, 1.0, 2.0]),
        maximum=np.asarray([2.0, 3.0, 4.0]),
        point_count=17,
    )
    before = bank.query([1, 0, 0])
    assert before[0]["centroid"] == [1.0, 2.0, 3.0]
    assert before[0]["aabb_min"] == [0.0, 1.0, 2.0]
    assert before[0]["aabb_max"] == [2.0, 3.0, 4.0]
    assert before[0]["coreset_points"] == 17
    saved = bank.save(tmp_path / "bank.npz")
    restored = TrackLanguageBank.load(tmp_path / "bank.npz")
    assert saved["serialized_bytes"] > 0
    assert restored.statistics() == bank.statistics()
    assert restored.query([1, 0, 0]) == before
    restored.retract_frame(1)
    assert restored.records(stable_only=True) == []


def test_save_load_preserves_empty_frames_and_resume_window(tmp_path):
    bank = TrackLanguageBank(minimum_observations=1, retraction_window_frames=8)
    for frame_index in range(8):
        observations = (
            [observation(5, [1, 0])] if frame_index % 2 == 0 else []
        )
        bank.update_frame(frame_index, observations)
    path = tmp_path / "schema2.npz"
    bank.save(path)

    restored = TrackLanguageBank.load(path)
    assert restored.statistics() == bank.statistics()
    assert restored.statistics()["buffered_retraction_frames"] == 8
    restored.retract_frame(1)  # Empty keyframes remain explicitly retractable.
    assert restored.statistics()["buffered_retraction_frames"] == 7
    assert restored.records()[0]["observation_count"] == 4

    resumed = TrackLanguageBank.load(path)
    resumed.update_frame(8, [observation(5, [1, 0])])
    assert resumed.statistics()["buffered_retraction_frames"] == 8
    with pytest.raises(ValueError, match="outside the bounded"):
        resumed.retract_frame(0)
    resumed.retract_frame(1)  # The next-oldest empty frame is still in-window.


def test_schema1_load_is_explicitly_query_only(tmp_path):
    bank = TrackLanguageBank(minimum_observations=1, retraction_window_frames=2)
    bank.update_frame(0, [observation(5, [1, 0])])
    bank.update_frame(1, [])
    schema2_path = tmp_path / "schema2.npz"
    bank.save(schema2_path)
    with np.load(schema2_path, allow_pickle=False) as payload:
        legacy = {
            key: np.asarray(payload[key])
            for key in payload.files
            if key != "buffered_frame_ids"
        }
    legacy["schema_version"] = np.asarray(1, np.int64)
    schema1_path = tmp_path / "schema1.npz"
    np.savez_compressed(schema1_path, **legacy)

    restored = TrackLanguageBank.load(schema1_path)
    assert restored.query([1, 0])[0]["track_id"] == 5
    assert restored.statistics()["query_only_legacy_schema"] is True
    assert restored.statistics()["resume_supported"] is False
    with pytest.raises(RuntimeError, match="query-only"):
        restored.update_frame(2, [])
    with pytest.raises(RuntimeError, match="query-only"):
        restored.retract_frame(0)
    with pytest.raises(RuntimeError, match="query-only"):
        restored.merge_tracks(5, [6])
    with pytest.raises(RuntimeError, match="query-only"):
        restored.save(tmp_path / "unsafe-upgrade.npz")


def test_merge_uses_conservative_committed_distinct_frame_lower_bound():
    bank = TrackLanguageBank(minimum_observations=2, retraction_window_frames=2)
    bank.update_frame(0, [observation(1, [1, 0]), observation(2, [0, 1])])
    bank.update_frame(1, [observation(1, [1, 0])])
    bank.update_frame(2, [observation(2, [0, 1])])
    bank.merge_tracks(1, [2])
    record = bank.records(stable_only=False)[0]
    assert record["observation_count"] == 3
    assert record["observation_count_is_lower_bound"] is True
    bank.retract_frame(1)
    assert bank.records(stable_only=False)[0]["observation_count"] == 2
    bank.retract_frame(2)
    assert bank.records(stable_only=False)[0]["observation_count"] == 1
    assert bank.records(stable_only=True) == []


def test_500_frames_keep_only_bounded_high_dimensional_retraction_state():
    dimension = 64
    window = 5
    bank = TrackLanguageBank(
        minimum_observations=2, retraction_window_frames=window
    )
    for frame_index in range(500):
        feature = np.zeros(dimension, np.float32)
        feature[frame_index % dimension] = 1.0
        bank.update_frame(frame_index, [observation(7, feature)])
    stats = bank.statistics()
    assert stats["processed_frames"] == 500
    assert stats["buffered_retraction_frames"] == window
    assert stats["buffered_track_frame_observations"] == window
    assert stats["fp32_moment_bytes"] == dimension * 4
    assert stats["bounded_retraction_feature_bytes"] == window * dimension * 4
    assert bank.records()[0]["observation_count"] == 500
    with pytest.raises(ValueError, match="outside the bounded"):
        bank.retract_frame(0)


class _Provider:
    def __init__(self):
        self.calls = 0
        self.last_region_features = ()
        self.feature_provenance = {"model_name": "mock", "pretrained": "mock"}

    def predict(self, frame):
        self.calls += 1
        self.last_region_features = (
            RegionLanguageFeature(1, np.asarray([1, 0], np.float32), 0.5),
        )
        shape = frame.depth_m.shape
        return SemanticPrediction(np.ones(shape, np.uint16), np.ones(shape, np.float32))


def test_keyframe_provider_forwards_then_clears_region_side_channel():
    provider = _Provider()
    keyframes = KeyframeSemanticProvider(provider, stride=2)
    frame = SimpleNamespace(depth_m=np.ones((2, 2), np.float32))
    keyframes.predict(frame)
    assert len(keyframes.last_region_features) == 1
    keyframes.predict(frame)
    assert keyframes.last_region_features == ()
    assert provider.calls == 1


def test_hybrid_provider_safely_forwards_proposal_features():
    structure = _Provider()
    proposal = _Provider()
    hybrid = HybridLightweightSemanticProvider(
        structure, proposal, proposal_label_ids=[1], override_margin=0.0
    )
    frame = SimpleNamespace(depth_m=np.ones((2, 2), np.float32))
    hybrid.predict(frame)
    assert hybrid.last_region_features == proposal.last_region_features
    assert hybrid.feature_provenance == proposal.feature_provenance
