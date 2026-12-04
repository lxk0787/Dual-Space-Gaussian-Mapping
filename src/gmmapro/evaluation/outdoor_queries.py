"""Evaluation-only native GT packets with method-independent LiDAR visibility.

Neither mapper nor semantic frontend imports this module. Native GT positions
are retained: in particular KITTI-360 PLY labels are NEVER transferred to LiDAR.
"""
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import SEMANTICKITTI_MOVING_RAW_IDS
from .kitti360 import discover_windows, read_window_points


def transform_points(xyz, transform):
    xyz, transform = np.asarray(xyz, dtype=np.float64), np.asarray(transform, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or transform.shape != (4, 4):
        raise ValueError("Nx3 points and 4x4 transform required")
    if not np.isfinite(xyz).all() or not np.isfinite(transform).all():
        raise ValueError("finite coordinates required")
    return xyz @ transform[:3, :3].T + transform[:3, 3]


def _pixels(camera_xyz, intrinsics, image_size):
    xyz = np.asarray(camera_xyz, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("finite camera Nx3 points required")
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("finite 3x3 intrinsics required")
    if len(image_size) != 2 or min(image_size) <= 0:
        raise ValueError("positive image size required")
    h, w = image_size
    positive = xyz[:, 2] > 0
    uv = np.zeros((len(xyz), 2), dtype=float)
    uv[positive] = (xyz[positive] @ intrinsics.T)[:, :2] / xyz[positive, 2, None]
    uv = np.rint(uv)
    inside = positive & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    flat = np.zeros(len(xyz), dtype=np.int64)
    flat[inside] = uv[inside, 1].astype(np.int64) * w + uv[inside, 0].astype(np.int64)
    return flat, inside


def lidar_visible_mask(query_camera_xyz, sensor_camera_xyz, intrinsics, image_size,
                       depth_tolerance_m=0.5):
    """Same nearest-pixel, camera-z test in both datasets, no interpolation.

    All actual LiDAR returns participate in occlusion before any GT/range/class
    filtering. A query with no LiDAR-supported pixel is unknown visibility, not
    inferred visible from a model's dense depth. No semantic inputs accepted.
    """
    if not np.isfinite(depth_tolerance_m) or depth_tolerance_m < 0:
        raise ValueError("finite nonnegative visibility tolerance required")
    pixels, inside = _pixels(sensor_camera_xyz, intrinsics, image_size)
    depth = np.full(int(np.prod(image_size)), np.inf, dtype=np.float64)
    np.minimum.at(depth, pixels[inside], np.asarray(sensor_camera_xyz)[inside, 2])
    q_pixels, q_inside = _pixels(query_camera_xyz, intrinsics, image_size)
    observed = np.zeros(len(q_inside), dtype=bool)
    observed[q_inside] = np.abs(depth[q_pixels[q_inside]] - np.asarray(query_camera_xyz)[q_inside, 2]) <= depth_tolerance_m
    return observed


def semantickitti_packet(dataset, frame_id, depth_tolerance_m=0.5):
    scan = dataset.read_scan(frame_id)
    camera = dataset.scan_camera_points(scan)
    # Visibility is frozen before labels are read. No prediction-dependent gate.
    observed = lidar_visible_mask(camera, camera, dataset.intrinsics, dataset.image_size, depth_tolerance_m)
    packed = dataset.read_packed_labels(frame_id)
    if packed.shape != (len(scan),):
        raise ValueError("native scan and GT label count mismatch")
    raw = (packed & 65535).astype(np.uint16)
    packet = dict(query_xyz=dataset.scan_world_points(frame_id, scan),
                  ranges_m=np.linalg.norm(scan[:, :3].astype(np.float64), axis=1),
                  gt_semantic_raw=raw, gt_instance=(packed >> 16).astype(np.uint32),
                  observed_mask=observed, static_mask=~np.isin(raw, SEMANTICKITTI_MOVING_RAW_IDS))
    metadata = dict(dataset="semantickitti", sequence=dataset.config.sequence, frame_id=int(frame_id),
                    gt_positions="native per-scan LiDAR", input_points=len(scan),
                    observed_points=int(observed.sum()), moving_points=int((~packet["static_mask"]).sum()),
                    depth_tolerance_m=depth_tolerance_m, visibility_source="same-frame raw LiDAR z-buffer, nearest pixel, no fill",
                    sources=[record(dataset.velodyne_path(frame_id)), record(dataset.label_path(frame_id)),
                             record(dataset.sequence_dir/"calib.txt"), record(dataset.sequence_dir/"poses.txt")])
    return packet, metadata


def kitti360_packet(dataset, frame_id, depth_tolerance_m=0.5, window_cache=None):
    windows = [w for w in discover_windows(dataset.root, dataset.config.sequence)
               if w.kind == "static" and w.start_frame <= frame_id <= w.end_frame]
    if not windows:
        raise ValueError("no native static GT window contains this frame; record missing, do not substitute another frame")
    # Overlapping official windows are NOT independent samples. Fixed earliest
    # containing window; never choose by scores or instance/semantic content.
    window = windows[0]
    key = str(window.path)
    if window_cache is not None and key in window_cache:
        gt = window_cache[key]
    else:
        gt = read_window_points(window.path)
        if window_cache is not None: window_cache[key] = gt
    pose = dataset._world_from_camera[frame_id]
    scan_path = dataset.velodyne_dir/f"{frame_id:010d}.bin"
    scan = np.fromfile(scan_path, dtype=np.float32).reshape(-1, 4)
    sensor_camera = transform_points(scan[:, :3], dataset._velo_to_camera)
    query_camera = transform_points(gt["xyz"], np.linalg.inv(pose))
    query_lidar = transform_points(query_camera, np.linalg.inv(dataset._velo_to_camera))
    observed = lidar_visible_mask(query_camera, sensor_camera, dataset.intrinsics, dataset.image_size, depth_tolerance_m)
    instance = np.asarray(gt["instance"])
    if np.any(instance < 0): raise ValueError("negative native PLY instance IDs")
    packet = dict(query_xyz=gt["xyz"], ranges_m=np.linalg.norm(query_lidar, axis=1),
                  gt_semantic_raw=gt["semantic"], gt_instance=instance.astype(np.uint32),
                  observed_mask=observed, static_mask=np.ones(len(query_camera), dtype=bool))
    metadata = dict(dataset="kitti360", sequence=dataset.config.sequence, frame_id=int(frame_id),
                    gt_positions="unchanged native static aggregate PLY; NOT nearest-labeled LiDAR",
                    input_points=len(query_camera), observed_points=int(observed.sum()),
                    static_source_only=True, moving_points=None,
                    dynamic_count_status="dynamic PLY not enumerated in this static-only diagnostic",
                    window_selection="earliest containing static window by start/end/path",
                    selected_window=[window.start_frame, window.end_frame],
                    overlapping_windows=[str(w.path) for w in windows], depth_tolerance_m=depth_tolerance_m,
                    visibility_source="same-frame raw LiDAR z-buffer, nearest pixel, no fill",
                    sources=[record(window.path), record(scan_path),
                             *[record(p) for p in sorted(dataset.calibration_dir.glob("*.txt"))],
                             *[record(p) for p in sorted(dataset.pose_dir.glob("*.txt"))]])
    return packet, metadata
