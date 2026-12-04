import numpy as np

from gmmapro.tracking import (
    ObservationGraphConfig,
    TrackObservationGraph,
    merge_instance_semantics,
)


def test_same_entity_fragments_merge_but_covisible_objects_are_cannot_linked():
    graph = TrackObservationGraph(
        ObservationGraphConfig(
            min_intersection_pixels=1,
            reliable_intersection_pixels=1,
            min_positive_frames=2,
            min_shared_track_fraction=0.0,
            min_mean_coverage=0.0,
            hard_conflict_frames=2,
            max_aabb_gap_m=10.0,
        )
    )
    same_entity = np.array([[1, 1, 2, 2]], np.uint32)
    one_mask = np.array([[7, 7, 7, 7]], np.uint16)
    for frame in range(2):
        graph.observe_frame(frame, same_entity, one_mask)

    separate = np.array([[2, 2, 3, 3]], np.uint32)
    two_masks = np.array([[7, 7, 8, 8]], np.uint16)
    for frame in range(2, 4):
        graph.observe_frame(frame, separate, two_masks)

    result = graph.optimize([1, 2, 3])
    assert result.aliases[1] == result.aliases[2]
    assert result.aliases[3] != result.aliases[2]
    assert result.statistics["accepted_edges"] == 1


def test_transitive_union_cannot_bridge_an_observed_boundary():
    config = ObservationGraphConfig(
        min_intersection_pixels=1,
        reliable_intersection_pixels=1,
        min_positive_frames=1,
        min_shared_track_fraction=0.0,
        min_mean_coverage=0.0,
        hard_conflict_frames=1,
        max_aabb_gap_m=10.0,
    )
    graph = TrackObservationGraph(config)
    graph.track_visible_frames = {1: 3, 2: 3, 3: 3}
    graph.positive_frames = {(1, 2): 3, (2, 3): 2}
    graph.positive_coverage_sum = {(1, 2): 2.5, (2, 3): 1.8}
    graph.conflict_frames = {(1, 3): 1}
    result = graph.optimize([1, 2, 3])
    assert result.aliases[1] == result.aliases[2]
    assert result.aliases[3] != result.aliases[1]
    assert any(item["reason"] == "cluster_cannot_link" for item in result.rejected_edges)


def test_raw_partition_can_block_positive_edge_from_geometry_fused_entity():
    graph = TrackObservationGraph(
        ObservationGraphConfig(
            min_intersection_pixels=1,
            reliable_intersection_pixels=1,
            min_positive_frames=2,
            min_consensus_ratio=0.0,
            min_shared_track_fraction=0.0,
            min_mean_coverage=0.0,
            hard_conflict_frames=2,
            max_aabb_gap_m=10.0,
        )
    )
    prediction = np.array([[1, 1, 2, 2]], np.uint32)
    geometry_fused = np.array([[7, 7, 7, 7]], np.uint16)
    raw_cropformer = np.array([[10, 10, 11, 11]], np.uint16)
    for frame in range(2):
        graph.observe_frame(
            frame,
            prediction,
            geometry_fused,
            constraint_labels=raw_cropformer,
        )

    result = graph.optimize([1, 2])
    assert graph.positive_frames[(1, 2)] == 2
    assert graph.conflict_frames[(1, 2)] == 2
    assert result.aliases == {1: 1, 2: 2}
    assert result.rejected_edges[-1]["reason"] == "cluster_cannot_link"


def test_geometry_gate_rejects_distant_fragments():
    graph = TrackObservationGraph(
        ObservationGraphConfig(
            min_intersection_pixels=1,
            reliable_intersection_pixels=1,
            min_positive_frames=1,
            min_shared_track_fraction=0.0,
            min_mean_coverage=0.0,
            max_aabb_gap_m=0.2,
        )
    )
    graph.track_visible_frames = {1: 1, 2: 1}
    graph.positive_frames = {(1, 2): 1}
    graph.positive_coverage_sum = {(1, 2): 1.0}
    points = np.array([[0, 0, 0], [2, 0, 0]], np.float32)
    labels = np.array([1, 2], np.uint32)
    geometry = graph.geometry_from_surface(points, labels)
    result = graph.optimize([1, 2], geometry)
    assert result.aliases == {1: 1, 2: 2}
    assert result.rejected_edges[0]["prefilter_reasons"] == ["aabb_gap"]


def test_tracks_absent_from_final_surface_are_ignored():
    graph = TrackObservationGraph(
        ObservationGraphConfig(
            min_intersection_pixels=1,
            reliable_intersection_pixels=1,
            min_positive_frames=1,
            min_shared_track_fraction=0.0,
            min_mean_coverage=0.0,
        )
    )
    graph.track_visible_frames = {1: 1, 99: 1}
    graph.positive_frames = {(1, 99): 1}
    graph.positive_coverage_sum = {(1, 99): 1.0}
    result = graph.optimize([1])
    assert result.aliases == {1: 1}
    assert result.pair_records == ()


def test_semantic_merge_deduplicates_frame_and_reapplies_top_visible_rule():
    def record(frames, visibility, offset):
        return {
            "frame_id": frames,
            "feat": [np.array([value + offset], np.float32) for value in frames],
            "pose": [np.eye(4, dtype=np.float32) for _ in frames],
            "vis_area": visibility,
            "box_2d": [(value, 0, value + 1, 1) for value in frames],
            "color": np.zeros(3, np.uint8),
        }

    merged, audit = merge_instance_semantics(
        {
            4: record([1, 2], [10.0, 20.0], 0),
            9: record([2, 3], [30.0, 5.0], 10),
        },
        {4: 4, 9: 4},
        max_views=2,
    )
    assert list(merged) == [4]
    assert merged[4]["frame_id"] == [1, 2]
    np.testing.assert_array_equal(merged[4]["feat"][-1], [12.0])
    assert audit["new_vlm_queries"] == 0
    assert audit["input_selected_view_records"] == 4
    assert audit["deduplicated_view_records"] == 3


def test_semantic_merge_prunes_objects_absent_from_final_surface():
    record = {
        "frame_id": [1, 2],
        "feat": [np.ones(2, np.float32), np.ones(2, np.float32)],
        "pose": [np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)],
        "vis_area": [1.0, 2.0],
        "box_2d": [(0, 0, 1, 1), (0, 0, 1, 1)],
        "color": np.zeros(3, np.uint8),
    }
    merged, audit = merge_instance_semantics(
        {1: record, 2: record}, {1: 1, 2: 2}, active_instance_ids=[1]
    )
    assert list(merged) == [1]
    assert audit["inactive_instances_pruned"] == 1
