import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.kitti360 import (  # noqa: E402
    align_surface_to_window,
    align_surface_instances_to_window,
    cluster_surface_instances,
    cluster_surface_instances_adaptive,
    cluster_surface_instances_plane_aware,
    decode_track_cores_locally,
    discover_windows,
    merge_projected_instance_predictions,
    partition_surface_components_with_track_cores,
    propagate_track_cores_to_surface_instances,
    merge_surface_fragments_with_track_consensus,
    read_window_points,
    write_ground_truth_list,
    write_instance_predictions,
    write_semantic_predictions,
)


def _write_window(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(
        [
            (0.0, 0.0, 0.0, 10, 20, 30, 7, 0, 1, 1.0),
            (1.0, 0.0, 0.0, 10, 20, 30, 26, 1, 1, 0.5),
            (3.0, 0.0, 0.0, 10, 20, 30, 26, 2, 1, 1.0),
        ],
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("semantic", "i4"),
            ("instance", "i4"),
            ("visible", "u1"),
            ("confidence", "f4"),
        ],
    )
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(path)


def test_kitti360_window_discovery_and_ply_reading(tmp_path):
    path = (
        tmp_path
        / "data_3d_semantics/train/2013_05_28_drive_0000_sync/static/0000000002_0000000385.ply"
    )
    _write_window(path)
    windows = discover_windows(tmp_path, 0)
    assert len(windows) == 1
    assert windows[0].prediction_stem == "0000_0000000002_0000000385"
    assert windows[0].relative_path.endswith("static/0000000002_0000000385.ply")
    points = read_window_points(path)
    assert points["xyz"].shape == (3, 3)
    assert points["semantic"].tolist() == [7, 26, 26]
    assert points["instance"].tolist() == [0, 1, 2]
    assert np.allclose(points["confidence"], [1.0, 0.5, 1.0])


def test_kitti360_surface_alignment_uses_knn_majority_and_unlabeled_default():
    labels = align_surface_to_window(
        np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32),
        np.asarray([26, 7, 7], np.uint8),
        np.asarray([[0.05, 0.0, 0.0], [10.0, 0.0, 0.0]], np.float32),
        k=3,
        max_distance_m=0.5,
    )
    assert labels.tolist() == [7, 0]
    with pytest.raises(ValueError):
        align_surface_to_window(np.zeros((2, 2)), np.zeros(2), np.zeros((1, 3)))


def test_kitti360_vectorized_alignment_matches_reference_majority():
    rng = np.random.default_rng(41)
    prediction_xyz = rng.normal(size=(97, 3)).astype(np.float32)
    prediction_labels = rng.choice(np.asarray([0, 7, 8, 11, 21, 26], np.uint8), size=97)
    gt_xyz = rng.normal(size=(113, 3)).astype(np.float32)
    k = 5
    maximum_distance = 0.9

    from scipy.spatial import cKDTree

    distances, indices = cKDTree(prediction_xyz).query(gt_xyz, k=k)
    expected = np.zeros(len(gt_xyz), np.uint8)
    for row in range(len(gt_xyz)):
        valid = distances[row] <= maximum_distance
        if not np.any(valid):
            continue
        labels = prediction_labels[indices[row, valid]]
        values, counts = np.unique(labels, return_counts=True)
        expected[row] = values[np.lexsort((values, -counts))[0]]

    actual = align_surface_to_window(
        prediction_xyz,
        prediction_labels,
        gt_xyz,
        k=k,
        max_distance_m=maximum_distance,
    )
    assert np.array_equal(actual, expected)


def test_kitti360_vectorized_instance_alignment_matches_reference_majority():
    rng = np.random.default_rng(73)
    prediction_xyz = rng.normal(size=(103, 3)).astype(np.float32)
    prediction_instances = rng.choice(
        np.asarray([0, 11, 12, 41, 42], np.int64), size=103
    )
    prediction_labels = rng.choice(np.asarray([0, 11, 26], np.uint8), size=103)
    gt_xyz = rng.normal(size=(127, 3)).astype(np.float32)
    maximum_distance = 0.8

    from scipy.spatial import cKDTree

    distances, indices = cKDTree(prediction_xyz).query(gt_xyz, k=5)
    expected_ids = np.zeros(len(gt_xyz), np.int64)
    expected_labels = np.zeros(len(gt_xyz), np.uint8)
    for row in range(len(gt_xyz)):
        valid_indices = indices[row, distances[row] <= maximum_distance]
        ids = prediction_instances[valid_indices]
        ids = ids[ids > 0]
        if not len(ids):
            continue
        values, counts = np.unique(ids, return_counts=True)
        winner = int(values[np.lexsort((values, -counts))[0]])
        expected_ids[row] = winner
        candidates = prediction_labels[
            valid_indices[prediction_instances[valid_indices] == winner]
        ]
        label_values, label_counts = np.unique(candidates, return_counts=True)
        expected_labels[row] = label_values[
            np.lexsort((label_values, -label_counts))[0]
        ]

    # The public helper remaps raw IDs to compact mask IDs.  Reconstruct the
    # same deterministic remap and compare its label records as well.
    expected_masks = np.zeros(len(gt_xyz), np.uint16)
    expected_records = []
    for output_id, raw_id in enumerate(
        sorted(int(value) for value in np.unique(expected_ids) if value > 0),
        start=1,
    ):
        mask = expected_ids == raw_id
        labels = expected_labels[mask]
        labels = labels[labels > 0]
        if not len(labels):
            continue
        output_id = len(expected_records) + 1
        values, counts = np.unique(labels, return_counts=True)
        label_id = int(values[np.lexsort((values, -counts))[0]])
        expected_masks[mask] = output_id
        expected_records.append((raw_id, output_id, label_id))

    masks, records = align_surface_instances_to_window(
        prediction_xyz,
        prediction_instances,
        prediction_labels,
        gt_xyz,
        k=5,
        max_distance_m=maximum_distance,
    )
    assert np.array_equal(masks, expected_masks)
    assert [
        (item["raw_instance_id"], item["mask_id"], item["label_id"]) for item in records
    ] == expected_records


def test_kitti360_prediction_writer_outputs_official_semantic_npy(tmp_path):
    path = (
        tmp_path
        / "data_3d_semantics/train/2013_05_28_drive_0000_sync/static/0000000002_0000000385.ply"
    )
    _write_window(path)
    windows = discover_windows(tmp_path, 0)
    output = tmp_path / "pred"
    summary = write_semantic_predictions(
        windows,
        np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], np.float32),
        np.asarray([7, 26], np.uint8),
        output,
        k=1,
        max_distance_m=0.25,
    )
    prediction = output / "0000_0000000002_0000000385.npy"
    assert prediction.is_file()
    assert np.load(prediction).tolist() == [7, 0, 26]
    assert summary["windows"] == 1
    gt_list = write_ground_truth_list(windows, output / "gt.txt")
    assert "data_3d_semantics/train" in gt_list.read_text(encoding="utf-8")


def test_kitti360_instance_projection_writes_official_mask_and_info(tmp_path):
    path = (
        tmp_path
        / "data_3d_semantics/train/2013_05_28_drive_0000_sync/static/0000000002_0000000385.ply"
    )
    _write_window(path)
    windows = discover_windows(tmp_path, 0)
    surface_xyz = np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], np.float32)
    surface_instances = np.asarray([42, 99], np.int64)
    surface_labels = np.asarray([11, 26], np.uint8)
    mask_ids, instances = align_surface_instances_to_window(
        surface_xyz,
        surface_instances,
        surface_labels,
        read_window_points(path)["xyz"],
        k=1,
        max_distance_m=0.25,
    )
    assert mask_ids.tolist() == [1, 0, 2]
    assert [item["label_id"] for item in instances] == [11, 26]
    _, scored = align_surface_instances_to_window(
        surface_xyz,
        surface_instances,
        surface_labels,
        read_window_points(path)["xyz"],
        k=1,
        max_distance_m=0.25,
        instance_confidences={42: 0.625},
    )
    assert scored[0]["confidence"] == pytest.approx(0.625)
    assert scored[1]["confidence"] == pytest.approx(1.0)
    output = tmp_path / "instance_pred"
    summary = write_instance_predictions(
        windows,
        surface_xyz,
        surface_instances,
        surface_labels,
        output,
        k=1,
        max_distance_m=0.25,
    )
    assert summary["records"][0]["instances"] == 2
    assert np.load(output / "0000_0000000002_0000000385.npy").tolist() == [1, 0, 2]
    assert (output / "0000_0000000002_0000000385.txt").read_text(
        encoding="utf-8"
    ).splitlines() == [
        "11 1.000000",
        "26 1.000000",
    ]


def test_cluster_surface_instances_is_class_local_and_deterministic():
    xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.2, 0.0, 0.0],
            [4.4, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.2, 5.0, 0.0],
            [0.4, 5.0, 0.0],
            [0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    labels = np.asarray([26, 26, 26, 26, 26, 11, 11, 11, 7], dtype=np.uint8)
    first = cluster_surface_instances(
        xyz,
        labels,
        instance_label_ids=(11, 26),
        radius_m=0.6,
        min_points=2,
    )
    second = cluster_surface_instances(
        xyz,
        labels,
        instance_label_ids=(11, 26),
        radius_m=0.6,
        min_points=2,
    )
    assert np.array_equal(first, second)
    assert first[-1] == 0
    assert len(set(int(value) for value in first if value > 0)) == 3
    assert set(int(value) for value in first[labels == 11]) != set(
        int(value) for value in first[labels == 26]
    )


def test_cluster_surface_instances_supports_query_class_scale():
    xyz = np.asarray(
        [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 2.0, 0.0], [0.8, 2.0, 0.0]],
        np.float32,
    )
    labels = np.asarray([11, 11, 26, 26], np.uint8)
    decoded = cluster_surface_instances(
        xyz,
        labels,
        instance_label_ids=(11, 26),
        radius_m=0.5,
        radius_by_label={11: 1.0, 26: 0.5},
        min_points=1,
    )
    assert decoded[0] == decoded[1]
    assert decoded[2] != decoded[3]

    with pytest.raises(ValueError):
        cluster_surface_instances(xyz, labels, radius_by_label={11: 0.0}, min_points=1)


def test_adaptive_instance_decoder_uses_mutual_gaussian_scale():
    xyz = np.asarray(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [4.0, 0.0, 0.0]],
        np.float32,
    )
    labels = np.full(3, 11, np.uint8)
    means = xyz.copy()
    covariances = np.asarray(
        [np.eye(3) * 0.25, np.eye(3) * 0.25, np.eye(3) * 0.01],
        np.float32,
    )
    decoded = cluster_surface_instances_adaptive(
        xyz,
        labels,
        means,
        covariances,
        labels,
        base_radius_m=0.5,
        covariance_gain=3.0,
        minimum_radius_m=0.5,
        maximum_radius_m=2.0,
        min_points=1,
    )
    assert decoded[0] == decoded[1]
    assert decoded[2] != decoded[1]

    # A single broad endpoint cannot override a compact endpoint's support.
    close = xyz.copy()
    close[2] = [2.4, 0.0, 0.0]
    mutual = cluster_surface_instances_adaptive(
        close,
        labels,
        close,
        covariances,
        labels,
        base_radius_m=0.5,
        covariance_gain=3.0,
        minimum_radius_m=0.5,
        maximum_radius_m=2.0,
        min_points=1,
    )
    assert mutual[1] != mutual[2]


def test_plane_aware_decoder_connects_tangent_support_and_rejects_plane_gap():
    xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.9],
            [1.0, 0.0, 0.9],
        ],
        np.float32,
    )
    labels = np.full(len(xyz), 11, np.uint8)
    # Broad x/y support and tight z support describe two parallel facade
    # patches.  Euclidean balls would join the patches; tangent-plane gaps do
    # not.  Each patch remains internally connected.
    covariance = np.diag([0.25, 0.25, 0.0025]).astype(np.float32)
    decoded = cluster_surface_instances_plane_aware(
        xyz,
        labels,
        xyz,
        np.repeat(covariance[None], len(xyz), axis=0),
        labels,
        base_tangent_radius_m=0.5,
        tangent_sigma_gain=2.0,
        minimum_tangent_radius_m=0.5,
        maximum_tangent_radius_m=1.5,
        maximum_plane_gap_m=0.2,
        normal_sigma_gain=1.0,
        min_points=1,
    )
    assert decoded[0] == decoded[1]
    assert decoded[2] == decoded[3]
    assert decoded[0] != decoded[2]


def test_plane_aware_decoder_keeps_compact_thing_isotropic():
    xyz = np.asarray([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [2.5, 0.0, 0.0]], np.float32)
    labels = np.full(len(xyz), 26, np.uint8)
    covariance = np.repeat((np.eye(3) * 0.01)[None], len(xyz), axis=0)
    first = cluster_surface_instances_plane_aware(
        xyz,
        labels,
        xyz,
        covariance,
        labels,
        isotropic_labels=(26,),
        isotropic_radius_by_label={26: 1.0},
        min_points=1,
    )
    second = cluster_surface_instances_plane_aware(
        xyz[::-1],
        labels[::-1],
        xyz,
        covariance,
        labels,
        isotropic_labels=(26,),
        isotropic_radius_by_label={26: 1.0},
        min_points=1,
    )[::-1]
    assert first[0] == first[1]
    assert first[1] != first[2]
    assert np.array_equal(first > 0, second > 0)


def test_merge_projected_instance_control_reindexes_query_classes():
    merged, labels = merge_projected_instance_predictions(
        np.asarray([1, 1, 2, 2, 0], np.uint16),
        [11, 26],
        np.asarray([0, 0, 1, 1, 2], np.uint16),
        [26, 24],
        secondary_override_labels=(26,),
    )
    assert labels == [11, 26]
    assert merged.tolist() == [1, 1, 2, 2, 0]

    with pytest.raises(ValueError):
        merge_projected_instance_predictions(
            np.zeros(2), [], np.zeros(3), [], secondary_override_labels=(26,)
        )


def test_track_core_consensus_expands_over_complete_fallback_component():
    xyz = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [3.0, 0.0, 0.0]],
        np.float32,
    )
    fallback = np.asarray([10, 10, 10, 20], np.int64)
    propagated = propagate_track_cores_to_surface_instances(
        xyz,
        fallback,
        xyz[:2],
        np.asarray([7, 7]),
        support_radius_m=0.15,
        minimum_component_fraction=0.5,
        minimum_component_votes=2,
    )
    assert len(set(propagated[:3])) == 1
    assert propagated[0] != 10
    assert propagated[3] == 20

    rejected = propagate_track_cores_to_surface_instances(
        xyz,
        fallback,
        xyz[:1],
        np.asarray([7]),
        support_radius_m=0.15,
        minimum_component_fraction=0.5,
        minimum_component_votes=2,
    )
    assert np.array_equal(rejected, fallback)


def test_track_consensus_merges_only_multiple_supported_fragments():
    xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.1, 0.0, 0.0],
        ],
        np.float32,
    )
    fallback = np.asarray([10, 10, 20, 20, 30, 30], np.int64)
    cores = xyz.copy()
    tracks = np.asarray([7, 7, 7, 7, 9, 9], np.int64)
    decoded = merge_surface_fragments_with_track_consensus(
        xyz,
        fallback,
        cores,
        tracks,
        support_radius_m=0.15,
        minimum_component_fraction=0.5,
        minimum_independent_cores=2,
    )
    assert len(set(decoded[:4])) == 1
    assert np.array_equal(decoded[4:], fallback[4:])


def test_track_consensus_rejects_weak_or_ineligible_merge():
    xyz = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [1.1, 0.0, 0.0]],
        np.float32,
    )
    fallback = np.asarray([10, 10, 20, 20], np.int64)
    cores = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32)
    tracks = np.asarray([7, 7], np.int64)
    weak = merge_surface_fragments_with_track_consensus(
        xyz,
        fallback,
        cores,
        tracks,
        support_radius_m=0.15,
        minimum_component_fraction=0.4,
        minimum_independent_cores=2,
    )
    filtered = merge_surface_fragments_with_track_consensus(
        xyz,
        fallback,
        np.repeat(cores, 2, axis=0),
        np.repeat(tracks, 2),
        support_radius_m=0.15,
        minimum_component_fraction=0.4,
        minimum_independent_cores=2,
        eligible_track_ids=[9],
    )
    assert np.array_equal(weak, fallback)
    assert np.array_equal(filtered, fallback)


def test_track_core_local_decode_preserves_unsupported_fallback_and_splits_modes():
    xyz = np.asarray(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        np.float32,
    )
    fallback = np.asarray([10, 10, 10, 20], np.int64)
    decoded = decode_track_cores_locally(
        xyz,
        fallback,
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32),
        np.asarray([7, 8]),
        support_radius_m=0.25,
    )
    assert decoded[0] == decoded[1]
    assert decoded[0] != decoded[2]
    assert decoded[3] == fallback[3]


def test_track_core_partition_splits_supported_component_without_residual_shell():
    xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
        ],
        np.float32,
    )
    fallback = np.asarray([10, 10, 10, 10, 20], np.int64)
    decoded = partition_surface_components_with_track_cores(
        xyz,
        fallback,
        np.asarray(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.9, 0.0, 0.0], [2.0, 0.0, 0.0]],
            np.float32,
        ),
        np.asarray([7, 7, 8, 8]),
        support_radius_m=0.35,
        minimum_component_fraction=0.25,
        minimum_independent_cores=2,
    )
    assert decoded[0] == decoded[1]
    assert decoded[2] == decoded[3]
    assert decoded[0] != decoded[2]
    assert np.all(decoded[:4] != fallback[:4])
    assert decoded[4] == fallback[4]


def test_track_core_partition_rejects_cross_class_identity_support():
    xyz = np.asarray([[0.0, 0, 0], [0.2, 0, 0], [1.8, 0, 0], [2.0, 0, 0]], np.float32)
    fallback = np.asarray([10, 10, 10, 10], np.int64)
    decoded = partition_surface_components_with_track_cores(
        xyz, fallback,
        np.asarray([[0.0, 0, 0], [0.1, 0, 0], [1.9, 0, 0], [2.0, 0, 0]], np.float32),
        np.asarray([7, 7, 8, 8]), support_radius_m=0.35,
        minimum_component_fraction=0.25, minimum_independent_cores=2,
        surface_semantic=np.asarray([10, 10, 10, 10]),
        track_semantic=np.asarray([10, 10, 40, 40]),
    )
    assert np.unique(decoded).size == 1


def test_track_core_partition_cannot_merge_fallback_components():
    xyz = np.asarray(
        [[0.0, 0, 0], [0.1, 0, 0], [4.0, 0, 0], [4.1, 0, 0]],
        np.float32,
    )
    fallback = np.asarray([10, 10, 20, 20], np.int64)
    # The same erroneous track touches both fallback objects. Since neither
    # object has multiple local modes, the split-only decoder must be a no-op.
    decoded = partition_surface_components_with_track_cores(
        xyz, fallback, xyz, np.asarray([7, 7, 7, 7]),
        support_radius_m=0.2, minimum_component_fraction=0.25,
        minimum_independent_cores=2,
    )
    assert np.array_equal(decoded, fallback)
