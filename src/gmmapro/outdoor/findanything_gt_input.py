"""Sensor-only SemanticKITTI input for the native FindAnything GT adapter.

No semantic/instance labels are opened. Source camera poses and z-buffer depth
are shared with our existing adapter, not reconstructed from evaluation labels.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import yaml

from .semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig


def record(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def template(path):
    return yaml.safe_load("\n".join(line for line in Path(path).read_text().splitlines()
                                     if not line.lstrip().startswith("%YAML")))


class OpenCvDumper(yaml.SafeDumper):
    """OpenCV 4.2 rejects PyYAML's valid-but-indentless sequence style."""
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

    def ignore_aliases(self, data):
        # OpenCV FileStorage does not resolve YAML anchors/aliases.
        return True


def opencv_yaml(value):
    return "%YAML:1.0\n---\n" + yaml.dump(value, Dumper=OpenCvDumper,
        sort_keys=False, default_flow_style=None, width=120)


def build_configs(camera_template, mapping_template, intrinsics, image_size, far_plane):
    camera, mapping = template(camera_template), template(mapping_template)
    height, width = image_size
    identity = np.eye(4).ravel().tolist()
    for entry in camera["cameras"]:
        entry.update(image_dimension=[int(width), int(height)],
                     distortion_coefficients=[0., 0., 0., 0.],
                     focal_length=[float(intrinsics[0, 0]), float(intrinsics[1, 1])],
                     principal_point=[float(intrinsics[0, 2]), float(intrinsics[1, 2])])
        if entry["mapping"]:
            entry["T_SC"] = identity
    if sum(bool(entry["mapping"]) for entry in camera["cameras"]) != 1:
        raise ValueError("one mapping camera required")
    camera["imu_parameters"].update(use=False, T_BS=identity)
    camera["camera_parameters"]["image_delay"] = 0.
    for key in ("do_extrinsics", "do_extrinsics_final_ba"):
        camera["camera_parameters"]["online_calibration"][key] = False
    camera["estimator_parameters"].update(do_loop_closures=False, do_final_ba=False)
    camera["output_parameters"].update(display_topview=False, display_matches=False,
                                         display_overhead=False, enable_submapping=True)
    mapping["general"].update(sensor_measurement_downsampling=1,
        depth_image_resolution_downsampling=1, depth_scaling_factor=1.,
        use_map_to_map_factors=False, use_map_to_live_factors=False,
        use_uncertainty=False, far_plane=float(far_plane), results_directory="runtime-required")
    # VBR driving resolution/noise/submap thresholds are retained. Enlarge ONLY
    # finite map extent to cover the explicitly matched sensor range (not sigma).
    resolution = float(mapping["map"]["res"])
    minimum_extent = 2 * float(far_plane) + 2 * resolution
    extent = resolution * 2 ** int(np.ceil(np.log2(minimum_extent / resolution)))
    mapping["map"]["dim"] = [max(float(d), extent) for d in mapping["map"]["dim"]]
    return camera, mapping


def export_gt_input(config: SemanticKittiDatasetConfig, output: Path, *,
                    camera_template: Path, mapping_template: Path, seed: int = 0):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if config.output_resolution is not None:
        raise ValueError("native-resolution registered depth is required")
    if not np.isfinite(config.max_depth_m):
        raise ValueError("finite maximum depth required")
    dataset = SemanticKittiDataset(config)
    selected = dataset.selected_indices()
    if not selected:
        raise ValueError("at least one selected frame required")
    expected = tuple(range(config.start, config.end if config.end is not None else selected[-1]+1, config.step))
    if selected != expected:
        raise ValueError("requested frames are missing poses; no silent truncation")
    cached = None
    cache_manifest_path = None
    if config.depth_source == "cache":
        cache_manifest_path = Path(config.depth_cache) / "manifest.json"
        cached = json.loads(cache_manifest_path.read_text())
        if (cached.get("schema") != "stereo-depth-cache-v1" or cached.get("status") != "complete" or
            cached.get("sequence") != config.sequence or cached.get("camera") != config.camera or
            cached.get("gt_semantics_instances_accessed") is not False):
            raise ValueError("complete sensor-only stereo cache provenance required")
        if (cached.get("depth_quantity") != "camera_z_metres" or
            cached.get("image_size") != list(dataset.image_size) or
            cached.get("calibration", {}).get("sha256") != record(dataset.sequence_dir / "calib.txt")["sha256"]):
            raise ValueError("stereo cache calibration, resolution or depth-unit mismatch")
        cache_frames = {row["frame_id"]: row for row in cached["frames"]}
        if len(cache_frames) != len(cached["frames"]) or any(frame not in cache_frames for frame in selected):
            raise ValueError("missing or duplicate stereo cache frame")
        for frame in selected:
            row = cache_frames[frame]
            path = Path(config.depth_cache) / f"{frame:06d}.npy"
            if (record(path)["sha256"] != row["depth"]["sha256"] or
                record(dataset.image_path(frame))["sha256"] != row["left_image"]["sha256"]):
                raise ValueError("stereo depth/RGB cache hash mismatch")
    timestamps_path = dataset.sequence_dir / "times.txt"
    timestamps = np.loadtxt(timestamps_path, dtype=np.float64, ndmin=1)
    if timestamps.ndim != 1 or len(timestamps) <= selected[-1] or not np.isfinite(timestamps).all():
        raise ValueError("missing/non-finite timestamps")
    ns = np.rint(timestamps[list(selected)] * 1e9).astype(np.int64)
    if np.any(ns < 0) or np.any(np.diff(ns) <= 0):
        raise ValueError("strictly increasing nonnegative timestamp required")
    manifest = {"schema": "findanything-gt-rgbd-v1", "status": "preparing", "seed": int(seed),
        "sequence": config.sequence, "depth_format": "float32-le-metric-z-invalid-zero",
        "coordinate_frame": "semantickitti_world", "pose_source": "dataset_camera_gt",
        "world_from_camera_contract": f"T_WC0 @ inverse(T_C{config.camera}_C0); identical to SemanticKittiDataset",
        "camera": config.camera, "max_depth_m": config.max_depth_m,
        "gt_semantics_instances_accessed": False, "frames": [], "failures": [],
        "adaptation": {"keyframe_candidates": "each selected observation; native submap decision retained",
                       "geometry_input": "front camera z-buffered sparse LiDAR, not full 360 atlas",
                       "slam_imu_alignment": False, "native_object_association": True,
                       "benchmark_status": "GT-input adaptation, not paper SLAM reproduction"},
        "sources": [record(dataset.sequence_dir / "calib.txt"), record(dataset.sequence_dir / "poses.txt"),
                    record(timestamps_path), record(camera_template), record(mapping_template)],
        "exporter": record(__file__)}
    if cached is not None:
        manifest["sources"].append(record(cache_manifest_path))
        # Native OpenCV 4.2 parses the entire input file and rejects JSON null
        # (including unused training fields in the stereo model configuration).
        # Retain the complete, unchanged provenance by hash-addressed reference,
        # rather than rewriting nulls or mixing training config into runtime I/O.
        manifest["stereo_cache_provenance"] = record(cache_manifest_path)
        manifest["adaptation"]["geometry_input"] = "frozen native-resolution stereo depth cache, not LiDAR z-buffer"
    output.mkdir(parents=True)
    (output / "depth").mkdir()
    try:
        for index, frame in enumerate(dataset):
            assert frame.ground_truth_labels is None
            pose = np.asarray(frame.world_from_camera, dtype=np.float64)
            if (not np.isfinite(pose).all() or not np.allclose(pose[3], [0,0,0,1], atol=1e-6) or
                not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5) or
                not np.isclose(np.linalg.det(pose[:3,:3]), 1, atol=1e-5)):
                raise ValueError("nonrigid camera pose")
            # The existing sensor iterator supplies precisely the same float32
            # pose as other matched-map runs. Do not secretly re-orthogonalize.
            depth = np.asarray(frame.depth_m, dtype="<f4").copy()
            depth[~np.isfinite(depth) | (depth <= 0) | (depth > config.max_depth_m)] = 0
            depth_path = output / "depth" / f"{frame.frame_id:06d}.f32"
            depth.tofile(depth_path)
            manifest["frames"].append({"frame_id": int(frame.frame_id),
                "timestamp_ns": str(int(ns[index])), "world_from_camera": pose.ravel().tolist(),
                "rgb_path": str(dataset.image_path(frame.frame_id).resolve()),
                "depth_path": str(depth_path), "valid_depth_pixels": int((depth>0).sum()),
                "rgb": record(dataset.image_path(frame.frame_id)),
                "lidar": record(dataset.velodyne_path(frame.frame_id)), "depth": record(depth_path)})
        camera, mapping = build_configs(camera_template, mapping_template, dataset.intrinsics,
                                         dataset.image_size, config.max_depth_m)
        for name, value in (("camera.yaml", camera), ("mapping.yaml", mapping)):
            (output / name).write_text(opencv_yaml(value))
        manifest.update(status="complete", selected_frame_count=len(selected),
                        camera_config=record(output/"camera.yaml"), mapping_config=record(output/"mapping.yaml"))
    except Exception as error:
        manifest.update(status="failed", failures=[{"type": type(error).__name__, "message": str(error)}])
        raise
    finally:
        (output / "input.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    return manifest
