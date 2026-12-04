import numpy as np
import pytest

from gmmapro.outdoor import (
    OrganizedLidarConfig,
    OrganizedLidarProjector,
    organized_lidar_config_from_mapping,
)


def _scan_from_spherical(samples):
    points = []
    for azimuth_deg, elevation_deg, distance in samples:
        azimuth = np.deg2rad(azimuth_deg)
        elevation = np.deg2rad(elevation_deg)
        points.append(
            [
                distance * np.cos(elevation) * np.cos(azimuth),
                distance * np.cos(elevation) * np.sin(azimuth),
                distance * np.sin(elevation),
                1.0,
            ]
        )
    return np.asarray(points, np.float32)


def test_organized_lidar_atlas_assigns_each_return_to_one_sector():
    projector = OrganizedLidarProjector(
        OrganizedLidarConfig(width=128, height=32, max_range_m=80.0)
    )
    scan = _scan_from_spherical(
        [
            (0.0, 0.0, 10.0),
            (44.0, -5.0, 15.0),
            (46.0, -10.0, 20.0),
            (90.0, 2.0, 12.0),
            (180.0, -20.0, 30.0),
            (270.0, -3.0, 8.0),
        ]
    )
    views = projector.project(scan, np.eye(4))
    assert len(views) == 4
    assert sum(np.count_nonzero(np.isfinite(view.depth_m)) for view in views) == len(scan)
    assert all(view.depth_m.shape == (32, 128) for view in views)


def test_organized_lidar_virtual_camera_reconstructs_metric_surface():
    projector = OrganizedLidarProjector(
        OrganizedLidarConfig(width=1024, height=128, max_range_m=80.0)
    )
    scan = _scan_from_spherical(
        [(0.0, -2.0, 10.0), (90.0, -10.0, 20.0), (180.0, 2.0, 30.0)]
    )
    transform = np.eye(4)
    transform[:3, 3] = [3.0, -4.0, 2.0]
    views = projector.project(scan, transform)
    reconstructed = []
    for view in views:
        rows, columns = np.nonzero(np.isfinite(view.depth_m))
        for row, column in zip(rows, columns):
            z = float(view.depth_m[row, column])
            camera = np.asarray(
                [
                    (column - view.intrinsics[0, 2]) * z / view.intrinsics[0, 0],
                    (row - view.intrinsics[1, 2]) * z / view.intrinsics[1, 1],
                    z,
                    1.0,
                ]
            )
            reconstructed.append((view.world_from_camera @ camera)[:3])
    expected = scan[:, :3] + transform[:3, 3]
    assert len(reconstructed) == len(expected)
    # Pixel-centre quantisation is bounded by half an angular pixel.
    distances = np.linalg.norm(
        np.asarray(reconstructed)[:, None, :] - expected[None, :, :], axis=2
    )
    assert np.max(np.min(distances, axis=1)) < 0.12


def test_organized_lidar_config_is_explicit_and_strict():
    assert organized_lidar_config_from_mapping(
        {}, default_max_range_m=80.0
    ) is None
    config = organized_lidar_config_from_mapping(
        {
            "geometry_source": "organized_lidar_atlas",
            "organized_lidar": {"width": 256, "height": 64},
        },
        default_max_range_m=42.0,
    )
    assert config.width == 256
    assert config.max_range_m == pytest.approx(42.0)
    with pytest.raises(KeyError):
        organized_lidar_config_from_mapping(
            {
                "geometry_source": "organized_lidar_atlas",
                "organized_lidar": {"typo": 1},
            },
            default_max_range_m=42.0,
        )


def test_range_adaptive_atlas_compacts_near_but_preserves_far_pixels():
    dense = OrganizedLidarProjector(
        OrganizedLidarConfig(width=512, height=64, max_range_m=80.0)
    )
    adaptive = OrganizedLidarProjector(
        OrganizedLidarConfig(
            width=512,
            height=64,
            max_range_m=80.0,
            near_width=128,
            near_max_range_m=20.0,
        )
    )
    near_scan = _scan_from_spherical(
        [(angle, 0.0, 10.0) for angle in np.linspace(-40.0, 40.0, 1000)]
    )
    dense_near = dense.project(near_scan, np.eye(4))
    adaptive_near = adaptive.project(near_scan, np.eye(4))
    dense_count = sum(
        np.count_nonzero(np.isfinite(view.depth_m)) for view in dense_near
    )
    adaptive_count = sum(
        np.count_nonzero(np.isfinite(view.depth_m)) for view in adaptive_near
    )
    assert adaptive_count < dense_count / 2

    far_scan = _scan_from_spherical(
        [(angle, -5.0, 40.0) for angle in np.linspace(-40.0, 40.0, 80)]
    )
    dense_far = dense.project(far_scan, np.eye(4))
    adaptive_far = adaptive.project(far_scan, np.eye(4))
    for dense_view, adaptive_view in zip(dense_far, adaptive_far):
        np.testing.assert_array_equal(
            np.isfinite(adaptive_view.depth_m), np.isfinite(dense_view.depth_m)
        )
        np.testing.assert_allclose(
            np.nan_to_num(adaptive_view.depth_m),
            np.nan_to_num(dense_view.depth_m),
        )
