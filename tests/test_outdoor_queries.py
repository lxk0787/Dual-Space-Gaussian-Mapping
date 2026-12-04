from types import SimpleNamespace

import numpy as np
import pytest

from gmmapro.evaluation.outdoor_queries import lidar_visible_mask, transform_points, kitti360_packet


def test_visibility_rejects_occlusion_missing_pixel_behind_camera_without_labels():
    k = np.eye(3)
    sensor = np.array([[0, 0, 2.], [0, 0, 4.]])
    query = np.array([[0, 0, 2.], [0, 0, 2.5], [0, 0, 2.5001],
                      [0, 0, 4.], [2, 0, 2.], [0, 0, -2.]])
    expected = [True, True, False, False, False, False]
    assert lidar_visible_mask(query, sensor, k, (3, 3)).tolist() == expected
    assert lidar_visible_mask(query, sensor[::-1], k, (3, 3)).tolist() == expected
    assert not lidar_visible_mask(query, np.empty((0, 3)), k, (3, 3)).any()


def test_rigid_transform_roundtrip_does_not_relabel_queries():
    pose = np.array([[0., -1, 0, 3], [1, 0, 0, 4], [0, 0, 1, 5], [0, 0, 0, 1]])
    points = np.array([[1., 2., 3.], [4., 5., 6.]])
    assert np.allclose(transform_points(transform_points(points, pose), np.linalg.inv(pose)), points)
    with pytest.raises(ValueError): transform_points([[float("nan"), 0, 0]], pose)


def test_missing_native_window_is_failure_not_another_gt_frame(tmp_path):
    dataset = SimpleNamespace(root=tmp_path, config=SimpleNamespace(sequence=0))
    with pytest.raises(ValueError, match="no native static GT window"):
        kitti360_packet(dataset, 0)


def test_visibility_threshold_and_coordinates_validated():
    with pytest.raises(ValueError):
        lidar_visible_mask([[0., 0., 2.]], [[0., 0., 2.]], np.eye(3), (3, 3), float("nan"))
    with pytest.raises(ValueError):
        lidar_visible_mask([[float("nan"), 0., 2.]], [[0., 0., 2.]], np.eye(3), (3, 3))
